# %% [markdown]
# # 15 · Tabular data: embeddings + MLP vs gradient boosting
# Adult census income (predict >50K), 48k rows, numeric and categorical columns.
# `uv run python 15_tabular.py` | expect the MLP close to, but usually not above, gradient boosting.

# %%
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pts import data_dir, get_device, is_smoke, seed_everything, smoke

seed_everything(0)
device = get_device()


# %% Data: a DataFrame with numeric and categorical columns, and a 0/1 target
def load() -> tuple[pd.DataFrame, np.ndarray]:
    if is_smoke():  # same structure, no download
        r = np.random.default_rng(0)
        n = 2000
        df = pd.DataFrame({
            "age": r.integers(18, 80, n).astype(float), "hours": r.normal(40, 10, n),
            "job": r.choice(list("abcdefg"), n), "edu": r.choice(["hs", "bsc", "msc", "phd"], n)})
        y = ((df.age > 40) & df.edu.isin(["msc", "phd"])).to_numpy().astype(np.float32)
        return df, y
    ds = fetch_openml("adult", version=2, as_frame=True, data_home=data_dir())
    return ds.data, (ds.target == ">50K").to_numpy().astype(np.float32)


df, y = load()
cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
num_cols = [c for c in df.columns if c not in cat_cols]
print(f"{len(df)} rows | numeric {num_cols} | categorical {cat_cols} | positive rate {y.mean():.2f}")

# Split FIRST, then fit every preprocessing step on train only (no leakage, ch13)
idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=0)
idx_tr, idx_va = train_test_split(idx_tr, test_size=0.2, stratify=y[idx_tr], random_state=0)


# %% Preprocessing: categories -> integer ids (0 = unknown/missing), numerics -> standardized
class Prep:
    def fit(self, d: pd.DataFrame):
        self.vocab = {c: {v: i + 1 for i, v in enumerate(d[c].dropna().unique())} for c in cat_cols}
        num = d[num_cols].astype(float)
        self.med, self.mean, self.std = num.median(), num.mean(), num.std() + 1e-6
        return self

    def __call__(self, d: pd.DataFrame):
        cats = np.stack([d[c].astype(object).map(self.vocab[c]).fillna(0).astype(int).to_numpy() for c in cat_cols], 1)
        num = d[num_cols].astype(float).fillna(self.med)  # impute with the TRAIN median
        num = ((num - self.mean) / self.std).to_numpy(np.float32)
        return torch.tensor(cats), torch.tensor(num)


prep = Prep().fit(df.iloc[idx_tr])
split = {k: (*prep(df.iloc[i]), torch.tensor(y[i])) for k, i in [("tr", idx_tr), ("va", idx_va), ("te", idx_te)]}


# %% Model: one embedding per categorical column, concatenated with the numerics, then an MLP
class TabularNet(nn.Module):
    def __init__(self, cards: list[int], n_num: int, hidden: int = 256):
        super().__init__()
        dims = [min(32, (n + 1) // 2) for n in cards]  # rule of thumb: small vocabularies get small embeddings
        self.embs = nn.ModuleList(nn.Embedding(n, d) for n, d in zip(cards, dims))
        self.mlp = nn.Sequential(
            nn.Linear(sum(dims) + n_num, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, 1))  # one logit

    def forward(self, cats, num):
        x = torch.cat([emb(cats[:, i]) for i, emb in enumerate(self.embs)] + [num], dim=1)
        return self.mlp(x).squeeze(-1)  # (B,) to match the (B,) target (ch13: no (B,1) vs (B,))


cards = [len(prep.vocab[c]) + 1 for c in cat_cols]  # +1 for the "unknown" id 0
model = TabularNet(cards, len(num_cols)).to(device)


# %% Train with early stopping on validation AUC
@torch.inference_mode()
def predict(model, cats, num) -> np.ndarray:
    model.eval()
    return torch.sigmoid(model(cats.to(device), num.to(device))).cpu().numpy()


loader = DataLoader(TensorDataset(*split["tr"]), batch_size=256, shuffle=True, drop_last=True)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = nn.BCEWithLogitsLoss()
best, best_state, patience = 0.0, None, 3
for epoch in range(smoke(30, 2)):
    model.train()
    for cats, num, t in loader:
        loss = loss_fn(model(cats.to(device), num.to(device)), t.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    auc = roc_auc_score(split["va"][2], predict(model, *split["va"][:2]))
    print(f"epoch {epoch} loss {loss.item():.3f} val AUC {auc:.4f}")
    if auc > best:
        best, bad = auc, 0
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= patience:
            break
model.load_state_dict(best_state)

# %% The baseline to beat on tables: gradient-boosted trees, with the same split and native categoricals
X = pd.concat([pd.DataFrame(prep(df)[0].numpy(), columns=cat_cols), df[num_cols].reset_index(drop=True)], axis=1)
gbt = HistGradientBoostingClassifier(categorical_features=list(range(len(cat_cols))), random_state=0)
gbt.fit(X.iloc[idx_tr], y[idx_tr])

y_te = y[idx_te]
p_mlp = predict(model, *split["te"][:2])
p_gbt = gbt.predict_proba(X.iloc[idx_te])[:, 1]
for name, p in [("MLP + embeddings", p_mlp), ("gradient boosting", p_gbt)]:
    print(f"{name:18s} test AUC {roc_auc_score(y_te, p):.4f}  accuracy {accuracy_score(y_te, p > 0.5):.4f}")
acc0 = accuracy_score(y_te, np.zeros_like(y_te))
print(f"{'always predict 0':18s} test accuracy {acc0:.4f}  (accuracy alone misleads, ch16)")
