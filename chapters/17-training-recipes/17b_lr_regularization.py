# %% [markdown]
# # 17b · Learning-rate range test, regularization, random search
# 1. LR range test: raise the LR exponentially for a few hundred steps and watch the loss. Plot in outputs/17/.
# 2. Overfit on purpose (1,000 MNIST images), then compare regularizers by the train/val gap.
# 3. Random search over lr, weight decay and dropout, chosen on validation only.

# %%
import math

import matplotlib.pyplot as plt
import torch
from torch import nn
from torchvision import datasets
from torchvision.transforms import v2

from pts import data_dir, get_device, is_smoke, out_dir, seed_everything, smoke

seed_everything(0)
device = get_device()

if is_smoke():
    X, Y = torch.randn(2000, 1, 28, 28), torch.randint(0, 10, (2000,))
    Xv, Yv = X[:500], Y[:500]
else:
    tr, te = (datasets.MNIST(data_dir(), train=t, download=True) for t in (True, False))
    norm = lambda d: ((d.data.float() / 255 - 0.1307) / 0.3081).unsqueeze(1)  # noqa: E731
    X, Y, Xv, Yv = norm(tr), tr.targets, norm(te), te.targets  # Xv: held out, used for every choice below
X, Y, Xv, Yv = X.to(device), Y.to(device), Xv.to(device), Yv.to(device)


def mlp(dropout=0.0) -> nn.Module:
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 512), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(512, 512), nn.ReLU(), nn.Dropout(dropout), nn.Linear(512, 10)).to(device)


# %% 1. LR range test
model, lrs, losses = mlp(), [], []
opt = torch.optim.AdamW(model.parameters(), lr=1e-6)
lo, hi, steps = 1e-6, 1.0, smoke(300, 30)
smooth, best = None, math.inf
for i, idx in enumerate(torch.randint(0, len(X), (steps, 128), device=device)):
    lr = lo * (hi / lo) ** (i / (steps - 1))
    for g in opt.param_groups:
        g["lr"] = lr
    loss = nn.functional.cross_entropy(model(X[idx]), Y[idx])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    smooth = loss.item() if smooth is None else 0.9 * smooth + 0.1 * loss.item()  # smooth the noisy loss
    lrs.append(lr)
    losses.append(smooth)
    best = min(best, smooth)
    if smooth > 4 * best:  # diverged: stop
        break
lr_min = lrs[losses.index(min(losses))]
print(f"loss is lowest at lr≈{lr_min:.1e}; a good starting LR is about 10× lower: {lr_min / 10:.1e}")
plt.semilogx(lrs, losses)
plt.xlabel("learning rate")
plt.ylabel("smoothed loss")
plt.savefig(out_dir("17") / "lr_finder.png", dpi=100)

# %% 2. Regularization on a tiny training set (easy to overfit)
x_small, y_small = X[:1000], Y[:1000]
augment = v2.RandomAffine(degrees=10, translate=(0.1, 0.1))  # applied per batch, train only


def fit(lr=1e-3, weight_decay=0.0, dropout=0.0, label_smoothing=0.0, aug=False, epochs=smoke(60, 2)):
    torch.manual_seed(0)
    model = mlp(dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(x_small), device=device).split(64):
            xb = augment(x_small[idx]) if aug else x_small[idx]
            loss = loss_fn(model(xb), y_small[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    with torch.inference_mode():
        acc = lambda x, y: (model(x).argmax(-1) == y).float().mean().item()  # noqa: E731
        return acc(x_small, y_small), acc(Xv, Yv)


print(f"\n{'':22s} {'train':>6s} {'val':>6s} {'gap':>6s}")
for name, kw in [("no regularization", {}), ("dropout 0.5", {"dropout": 0.5}),
                 ("weight decay 0.5", {"weight_decay": 0.5}), ("label smoothing 0.1", {"label_smoothing": 0.1}),
                 ("augmentation", {"aug": True})]:
    a_tr, a_va = fit(**kw)
    print(f"{name:22s} {a_tr:6.3f} {a_va:6.3f} {a_tr - a_va:6.3f}")
print("More real data beats every regularizer: 1,000 images can't reach what 60,000 do (ch05: ~98%).")

# %% 3. Random search: sample on a log scale, pick on validation, keep the run short
g = torch.Generator().manual_seed(0)
trials = []
for _ in range(smoke(12, 2)):
    u = torch.rand(3, generator=g).tolist()
    cfg = {"lr": 10 ** (-4 + 2 * u[0]), "weight_decay": 10 ** (-5 + 4 * u[1]), "dropout": 0.5 * u[2]}
    trials.append((fit(**cfg, epochs=smoke(30, 1))[1], cfg))
    print(f"val {trials[-1][0]:.3f}  lr {cfg['lr']:.1e}  wd {cfg['weight_decay']:.1e}  dropout {cfg['dropout']:.2f}")
best_acc, best_cfg = max(trials, key=lambda t: t[0])
print(f"best: val {best_acc:.3f} with {best_cfg}. Then confirm on a fresh test set (here the val set was reused).")
