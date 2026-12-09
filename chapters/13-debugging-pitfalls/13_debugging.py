# %% [markdown]
# # 13 · Reproduce (and fix) the classic mistakes
# Each cell triggers a real error, prints it, and shows the fix.

# %%
import math

import torch
import torch.nn.functional as F
from torch import nn


def show(title, fn):
    try:
        fn()
        print(f"[{title}] no error")
    except Exception as e:
        print(f"[{title}] {type(e).__name__}: {str(e).splitlines()[0][:150]}")


# %% Shape mismatch into Linear
layer = nn.Linear(784, 10)
img = torch.randn(8, 1, 28, 28)
show("shape", lambda: layer(img))
print("fix ->", layer(img.flatten(1)).shape)

# %% Wrong target dtype/shape for cross_entropy
logits = torch.randn(8, 10)
show("dtype", lambda: F.cross_entropy(logits, torch.randint(0, 10, (8,)).float()))
print("fix ->", F.cross_entropy(logits, torch.randint(0, 10, (8,))).item())

# %% Sanity check: initial loss ~ ln(num_classes)
print(f"initial CE {F.cross_entropy(torch.randn(1000, 10) * 0.01, torch.randint(0, 10, (1000,))):.3f}"
      f" vs ln(10) = {math.log(10):.3f}")

# %% In-place op breaks backward
def inplace_bug():
    x = torch.randn(3, requires_grad=True)
    y = x.sigmoid()
    y.mul_(2)  # sigmoid's backward needs its output -> it was overwritten
    y.sum().backward()


show("inplace", inplace_bug)

# %% Backward through a graph twice (e.g. a carried-over hidden state)
def twice_bug():
    w = torch.randn(3, requires_grad=True)
    h = torch.zeros(3)
    for _ in range(2):
        h = h + w  # h carries the previous step's graph
        h.sum().backward()  # fix: h = h.detach() at the start of each step


show("graph twice", twice_bug)

# %% Memory leak: accumulating the loss tensor keeps every graph alive
w = torch.randn(100, 100, requires_grad=True)
running = 0.0
for _ in range(3):
    loss = (w @ w).sum()
    running += loss  # BAD: running is a tensor with a growing graph
print("leaky running loss has grad_fn:", running.grad_fn is not None, "-> use loss.item()")

# %% Forgetting zero_grad: gradients pile up
w = torch.ones(1, requires_grad=True)
for _ in range(3):
    (2 * w).sum().backward()
print("grad after 3 steps without zero_grad:", w.grad.item(), "(expected 2.0)")

# %% Forgetting model.eval(): dropout/batchnorm stay in training mode
net = nn.Sequential(nn.Linear(10, 10), nn.Dropout(0.5))
x = torch.randn(1, 10)
print("train mode, same input twice equal?", torch.equal(net(x), net(x)))
net.eval()
print("eval mode,  same input twice equal?", torch.equal(net(x), net(x)))

# %% Finding the source of NaNs with anomaly detection (slow: debugging only)
def nan_bug():
    x = torch.tensor([0.0, 1.0], requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        (torch.sqrt(x) * 0).sum().backward()  # 0 * d/dx sqrt(0) = 0 * inf = nan -> blames SqrtBackward


show("nan", nan_bug)
print("check for NaN/inf quickly:", torch.isfinite(torch.tensor([1.0, float("nan")])).all().item())
print("13 OK")
