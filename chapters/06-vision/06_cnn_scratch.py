# %% [markdown]
# # 06 · A CNN from scratch on CIFAR-10

# %%
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

from pts import autocast, data_dir, get_device, is_smoke, seed_everything, smoke

MEAN, STD = [0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]


def get_loaders(batch_size=256):
    norm = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
    train_tf = v2.Compose([v2.RandomCrop(32, padding=4), v2.RandomHorizontalFlip(), *norm])
    val_tf = v2.Compose(norm)
    if is_smoke():
        train = datasets.FakeData(256, (3, 32, 32), 10, transform=train_tf)
        val = datasets.FakeData(64, (3, 32, 32), 10, transform=val_tf)
    else:
        train = datasets.CIFAR10(data_dir(), train=True, download=True, transform=train_tf)
        val = datasets.CIFAR10(data_dir(), train=False, download=True, transform=val_tf)
    kw = dict(batch_size=batch_size, num_workers=smoke(6, 0), pin_memory=True)
    return DataLoader(train, shuffle=True, drop_last=True, **kw), DataLoader(val, **kw)


# %% The model: conv-bn-relu blocks, downsample, global pool, linear head
def block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


def make_cnn(n_classes=10):
    return nn.Sequential(
        block(3, 64), block(64, 64), nn.MaxPool2d(2),  # 32 -> 16
        block(64, 128), block(128, 128), nn.MaxPool2d(2),  # 16 -> 8
        block(128, 256), block(256, 256), nn.MaxPool2d(2),  # 8 -> 4
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(256, n_classes),
    )


# %% Train (same loop as ch05, compacted; bf16 autocast explained in ch08)
def run(model, train_dl, val_dl, epochs, lr, device):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(train_dl))
    for epoch in range(epochs):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with autocast(device):
                loss = nn.functional.cross_entropy(model(x), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        correct = n = 0
        with torch.inference_mode(), autocast(device):
            for x, y in val_dl:
                correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
                n += len(y)
        print(f"epoch {epoch}: loss {loss.item():.3f} | val acc {correct / n:.4f}")
    return correct / n


def main():
    seed_everything(0)
    device = get_device()
    model = make_cnn().to(device).to(memory_format=torch.channels_last)
    train_dl, val_dl = get_loaders()
    run(model, train_dl, val_dl, epochs=smoke(10, 1), lr=0.1, device=device)


if __name__ == "__main__":
    main()
