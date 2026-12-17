# %% [markdown]
# # 16 · Imbalanced classification: metrics, class weights, thresholds
# 5% positives. Compare accuracy, precision, recall, F1, ROC-AUC and PR-AUC for: plain BCE, pos_weight,
# and plain BCE with a threshold tuned on validation. Expect high accuracy everywhere, and big differences in recall/F1.

# %%
import numpy as np
import torch
from sklearn.datasets import make_classification
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch import nn

from pts import get_device, seed_everything, smoke

seed_everything(0)
device = get_device()

# %% Data: train / val / test, stratified so each split keeps the 5% positive rate
X, y = make_classification(n_samples=smoke(30_000, 3_000), n_features=20, n_informative=6, weights=[0.95],
                           flip_y=0.01, class_sep=0.8, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=0)
mu, sd = X_tr.mean(0), X_tr.std(0)  # fit scaling on train only
T = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32, device=device)  # noqa: E731
print(f"positive rate: train {y_tr.mean():.3f}  val {y_va.mean():.3f}  test {y_te.mean():.3f}")


# %% Train a small MLP, optionally with pos_weight = negatives / positives
def train(pos_weight=None) -> nn.Module:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)).to(device)
    pw = None if pos_weight is None else torch.tensor([pos_weight], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, t = T(X_tr), torch.tensor(y_tr, dtype=torch.float32, device=device)
    for _ in range(smoke(30, 2)):
        for idx in torch.randperm(len(x), device=device).split(256):
            loss = loss_fn(model(x[idx]).squeeze(-1), t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


@torch.inference_mode()
def proba(model, X) -> np.ndarray:
    return torch.sigmoid(model(T(X)).squeeze(-1)).cpu().numpy()


def best_f1_threshold(y, p) -> float:
    """Choose the threshold on VALIDATION data. Never on test: that would be tuning on the test set."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[f1[:-1].argmax()])


plain = train()
weighted = train(pos_weight=(y_tr == 0).sum() / (y_tr == 1).sum())
runs = {
    "always negative": (np.zeros(len(y_te)), 0.5),
    "plain BCE @0.5": (proba(plain, X_te), 0.5),
    "pos_weight @0.5": (proba(weighted, X_te), 0.5),
    "plain BCE @tuned": (proba(plain, X_te), best_f1_threshold(y_va, proba(plain, X_va))),
}

# %% Report: accuracy hides everything; recall, F1 and PR-AUC tell the story
print(f"\n{'':18s} {'thr':>5s} {'acc':>6s} {'prec':>6s} {'recall':>6s} {'F1':>6s} {'ROC-AUC':>8s} {'PR-AUC':>7s}")
for name, (p, thr) in runs.items():
    pred = p >= thr if name != "always negative" else p.astype(bool)
    acc, prec = accuracy_score(y_te, pred), precision_score(y_te, pred, zero_division=0)
    rec, f1 = recall_score(y_te, pred), f1_score(y_te, pred)
    auc, ap = roc_auc_score(y_te, p), average_precision_score(y_te, p)
    print(f"{name:18s} {thr:5.2f} {acc:6.3f} {prec:6.3f} {rec:6.3f} {f1:6.3f} {auc:8.3f} {ap:7.3f}")
print("\nNote: ROC-AUC and PR-AUC don't depend on the threshold. pos_weight mostly moves the probabilities,")
print("which is why tuning the threshold of the plain model gets you most of the way. pos_weight's probabilities")
mean_p = proba(weighted, X_te).mean()
print(f"are inflated: mean predicted {mean_p:.3f} vs true positive rate {y_te.mean():.3f} (calibration, 16b).")
