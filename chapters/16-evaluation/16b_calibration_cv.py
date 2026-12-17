# %% [markdown]
# # 16b · Calibration (temperature scaling) and cross-validation
# 1. An overfit classifier is overconfident. Fitting one temperature on validation logits fixes the probabilities
#    without changing any prediction. Expect ECE to drop several-fold and accuracy to stay identical.
# 2. With little data, one split is noisy: 5-fold stratified cross-validation gives a mean and a spread.

# %%
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn

from pts import get_device, seed_everything, smoke

seed_everything(0)
device = get_device()
C = 5

X, y = make_classification(n_samples=smoke(6_000, 1_500), n_features=30, n_informative=10, n_classes=C,
                           n_clusters_per_class=2, flip_y=0.05, random_state=0)


def tensors(Xa, ya, mu, sd):
    return (torch.tensor((Xa - mu) / sd, dtype=torch.float32, device=device),
            torch.tensor(ya, dtype=torch.long, device=device))


def train(x, t, epochs) -> nn.Module:
    """Big MLP, no regularization, many epochs: a recipe for overconfidence."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, C))
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        for idx in torch.randperm(len(x), device=device).split(128):
            loss = F.cross_entropy(model(x[idx]), t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


def ece(probs: torch.Tensor, t: torch.Tensor, bins: int = 15) -> float:
    """Expected calibration error: |confidence - accuracy| per confidence bin, weighted by the bin's size."""
    conf, pred = probs.max(1)
    edges = torch.linspace(0, 1, bins + 1, device=probs.device)
    err = torch.zeros((), device=probs.device)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.float().mean() * (conf[m].mean() - (pred[m] == t[m]).float().mean()).abs()
    return err.item()


# %% 1. Calibration
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=0)
mu, sd = X_tr.mean(0), X_tr.std(0)
pairs = [(X_tr, y_tr), (X_va, y_va), (X_te, y_te)]
(x_tr, t_tr), (x_va, t_va), (x_te, t_te) = (tensors(a, b, mu, sd) for a, b in pairs)
model = train(x_tr, t_tr, smoke(60, 3))

with torch.no_grad():  # not inference_mode: these logits feed the autograd fit of T below (ch02)
    logits_va, logits_te = model(x_va), model(x_te)

# Temperature scaling: one scalar T > 0 that minimizes the validation NLL of softmax(logits / T)
log_t = torch.zeros(1, device=device, requires_grad=True)  # optimize log T so T stays positive
opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)


def closure():
    opt.zero_grad()
    loss = F.cross_entropy(logits_va / log_t.exp(), t_va)
    loss.backward()
    return loss


opt.step(closure)
temp = log_t.exp().item()

for name, logits in [("before", logits_te), (f"after (T={temp:.2f})", logits_te / temp)]:
    p = logits.softmax(-1)
    acc = (p.argmax(-1) == t_te).float().mean().item()
    nll = F.cross_entropy(logits, t_te).item()
    conf = p.max(1).values.mean()
    print(f"{name:16s} accuracy {acc:.4f}  NLL {nll:.3f}  ECE {ece(p, t_te):.3f}  mean confidence {conf:.3f}")
print("T > 1 softens overconfident probabilities; dividing by T never changes the argmax, so accuracy is unchanged.")

# %% 2. Cross-validation: a mean and a spread instead of one lucky (or unlucky) split
accs = []
for fold, (i_tr, i_va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)):
    mu, sd = X[i_tr].mean(0), X[i_tr].std(0)  # refit preprocessing inside every fold
    (x_a, t_a), (x_b, t_b) = tensors(X[i_tr], y[i_tr], mu, sd), tensors(X[i_va], y[i_va], mu, sd)
    m = train(x_a, t_a, smoke(10, 1))
    with torch.inference_mode():
        accs.append((m(x_b).argmax(-1) == t_b).float().mean().item())
    print(f"fold {fold}: accuracy {accs[-1]:.4f}")
print(f"5-fold accuracy: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
