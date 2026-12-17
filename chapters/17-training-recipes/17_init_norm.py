# %% [markdown]
# # 17 · Initialization and normalization layers
# 1. Activation scale through a 20-layer ReLU MLP under four inits, measured with forward hooks.
#    Expect N(0,1) to explode, N(0,0.01) and PyTorch's default to shrink, Kaiming to stay near 1.
# 2. BatchNorm vs GroupNorm with tiny batches (batch size 2 vs 128).

# %%
import torch
from torch import nn
from torchvision import datasets

from pts import data_dir, get_device, is_smoke, seed_everything, smoke

seed_everything(0)
device = get_device()


# %% 1. Initialization: does the signal survive depth?
def deep_mlp(init: str, depth=20, width=512) -> nn.Sequential:
    layers = []
    for _ in range(depth):
        lin = nn.Linear(width, width)
        if init == "normal(0, 1)":
            nn.init.normal_(lin.weight, 0, 1.0)
        elif init == "normal(0, 0.01)":
            nn.init.normal_(lin.weight, 0, 0.01)
        elif init == "kaiming":
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")  # std = sqrt(2 / fan_in)
        # "default": keep PyTorch's init, U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for Linear weights
        if init != "default":
            nn.init.zeros_(lin.bias)
        layers += [lin, nn.ReLU()]
    return nn.Sequential(*layers)


x = torch.randn(512, 512)
for init in ["normal(0, 1)", "normal(0, 0.01)", "default", "kaiming"]:
    model = deep_mlp(init)
    stds = []
    hooks = [m.register_forward_hook(lambda m, i, o, s=stds: s.append(o.std().item()))
             for m in model if isinstance(m, nn.Linear)]  # hooks see every layer's output (ch03)
    out = model(x)
    out.pow(2).mean().backward()
    for h in hooks:
        h.remove()
    g = model[0].weight.grad.norm().item()
    print(f"{init:16s} activation std  layer 1: {stds[0]:9.3g}  layer 10: {stds[9]:9.3g}  layer 20: {stds[-1]:9.3g}"
          f"  | first-layer grad norm {g:.3g}")
print("Kaiming keeps the scale for ReLU. The default suits shallow nets; norm layers or residuals fix deep ones.")

# %% 2. Normalization layers and batch size. MNIST, small CNN, 3 epochs on 10k images.
if is_smoke():
    xs, ys = torch.randn(512, 1, 28, 28), torch.randint(0, 10, (512,))
    xv, yv = xs[:256], ys[:256]
else:
    tr, te = (datasets.MNIST(data_dir(), train=t, download=True) for t in (True, False))
    norm = lambda d: ((d.data.float() / 255 - 0.1307) / 0.3081).unsqueeze(1)  # noqa: E731
    xs, ys, xv, yv = norm(tr)[:10_000], tr.targets[:10_000], norm(te), te.targets


def cnn(kind: str) -> nn.Module:
    def nrm(c):
        return nn.BatchNorm2d(c) if kind == "BatchNorm" else nn.GroupNorm(8, c)  # 8 groups of channels, per sample
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nrm(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nrm(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 7 * 7, 10))


for bs in [2, 128]:
    for kind in ["BatchNorm", "GroupNorm"]:
        torch.manual_seed(0)
        model = cnn(kind).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3 if bs == 128 else 3e-4)  # small batches need a smaller LR
        model.train()
        steps = [i for _ in range(smoke(3, 1)) for i in torch.randperm(len(xs)).split(bs)]
        for idx in steps[: smoke(len(steps), 20)]:
            loss = nn.functional.cross_entropy(model(xs[idx].to(device)), ys[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()  # BatchNorm now uses its running statistics, estimated from batches of `bs` images
        with torch.inference_mode():
            acc = (model(xv.to(device)).argmax(-1).cpu() == yv).float().mean().item()
        print(f"batch {bs:3d}  {kind:9s} val accuracy {acc:.4f}")
