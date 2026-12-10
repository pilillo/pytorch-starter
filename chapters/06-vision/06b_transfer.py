# %% [markdown]
# # 06b · Transfer learning: pretrained ResNet18 -> CIFAR-10
# Phase 1: freeze the backbone, train the new head. Phase 2: unfreeze all, small LR.

# %%
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2

from pts import autocast, count_params, data_dir, get_device, is_smoke, seed_everything, smoke

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
SIZE = smoke(224, 64)  # pretrained nets like the resolution they were trained on


def get_loaders(batch_size=128):
    norm = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    train_tf = v2.Compose([v2.RandomResizedCrop(SIZE, scale=(0.6, 1.0), antialias=True),
                           v2.RandomHorizontalFlip(), *norm])
    val_tf = v2.Compose([v2.Resize(SIZE, antialias=True), *norm])
    if is_smoke():
        train = datasets.FakeData(128, (3, 32, 32), 10, transform=train_tf)
        val = datasets.FakeData(32, (3, 32, 32), 10, transform=val_tf)
    else:
        train = datasets.CIFAR10(data_dir(), train=True, download=True, transform=train_tf)
        val = datasets.CIFAR10(data_dir(), train=False, download=True, transform=val_tf)
    kw = dict(batch_size=batch_size, num_workers=smoke(8, 0), pin_memory=True)
    return DataLoader(train, shuffle=True, drop_last=True, **kw), DataLoader(val, **kw)


def make_model(n_classes=10):
    model = resnet18(weights=None if is_smoke() else ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, n_classes)  # new, randomly initialized head
    return model


def set_backbone_trainable(model, trainable: bool):
    for name, p in model.named_parameters():
        if not name.startswith("fc."):
            p.requires_grad_(trainable)


def train_mode(model):
    """model.train(), but frozen BatchNorm layers stay in eval mode.
    Freezing the weights is not enough: in train mode BN keeps updating its running mean/var,
    so the "frozen" backbone's features silently drift away from what the pretrained weights produce."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def fit(model, train_dl, val_dl, epochs, lr, device):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(train_dl), pct_start=0.1)
    for epoch in range(epochs):
        train_mode(model)
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with autocast(device):
                loss = nn.functional.cross_entropy(model(x), y)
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
        print(f"  epoch {epoch}: loss {loss.item():.3f} | val acc {correct / n:.4f}")


def main():
    seed_everything(0)
    device = get_device()
    model = make_model().to(device).to(memory_format=torch.channels_last)
    train_dl, val_dl = get_loaders()

    set_backbone_trainable(model, False)
    print(f"phase 1 - head only ({count_params(model, True):,} trainable params)")
    fit(model, train_dl, val_dl, epochs=1, lr=1e-3, device=device)

    set_backbone_trainable(model, True)
    print(f"phase 2 - full fine-tune ({count_params(model, True):,} trainable params)")
    fit(model, train_dl, val_dl, epochs=smoke(2, 1), lr=3e-4, device=device)


if __name__ == "__main__":
    main()
