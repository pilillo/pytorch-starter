# %% [markdown]
# # 15b · Time series: windows, a time-based split, baselines, Linear vs Conv1d vs LSTM
# A synthetic hourly series (trend + daily and weekly seasonality + autocorrelated noise).
# Forecast the next 24 hours from the last 168 (one week). Expect the window-normalized models to beat
# seasonal naive by ~2x, and the LSTM without per-window normalization to fall behind it.

# %%
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader, TensorDataset

from pts import get_device, seed_everything, smoke

seed_everything(0)
device = get_device()
L, H = 168, 24  # lookback, horizon

# %% A series with known structure
n = smoke(24 * 7 * 104, 24 * 7 * 12)  # 2 years of hours (12 weeks in smoke mode)
t = np.arange(n)
noise = np.zeros(n)
for i in range(1, n):  # AR(1) noise: today's error leaks into the next hour
    noise[i] = 0.8 * noise[i - 1] + np.random.normal(0, 0.5)
series = 10 + 0.0005 * t + 3 * np.sin(2 * np.pi * t / 24) + 2 * np.sin(2 * np.pi * t / 168) + noise

# %% Split by TIME: train on the past, validate and test on the future. Never shuffle across the split.
a, b = int(0.7 * n), int(0.85 * n)
mean, std = series[:a].mean(), series[:a].std()  # normalization statistics from train only
z = (series - mean) / std


def windows(lo: int, hi: int):
    """All (past L, next H) pairs whose targets lie in [lo, hi). The lookback may reach into the previous
    segment: that's data you'd have at forecast time, so it's not leakage."""
    starts = range(max(lo, L), hi - H + 1)
    x = np.stack([z[s - L:s] for s in starts])
    y = np.stack([z[s:s + H] for s in starts])
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


tr, va, te = windows(0, a), windows(a, b), windows(b, n)
print(f"windows: train {len(tr[0])}, val {len(va[0])}, test {len(te[0])}")


# %% Models. Input (B, L) -> output (B, H): "direct" multi-step forecasting (all 24 hours at once)
class LSTMForecaster(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.rnn = nn.LSTM(1, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, H)

    def forward(self, x):  # x: (B, L)
        # out: (B, L, hidden); h_n: (num_layers, B, hidden), NOT batch-first even with batch_first=True
        out, (h_n, c_n) = self.rnn(x.unsqueeze(-1))
        return self.head(h_n[-1])  # last layer's final hidden state


class ConvForecaster(nn.Module):
    def __init__(self, ch=32):
        super().__init__()
        self.net = nn.Sequential(  # (B, C, L) layout, like images: channels before time
            nn.Conv1d(1, ch, 5, padding=2), nn.ReLU(),
            nn.Conv1d(ch, ch, 5, padding=2, stride=2), nn.ReLU(),
            nn.Conv1d(ch, ch, 5, padding=2, stride=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(8), nn.Flatten(), nn.Linear(ch * 8, H))

    def forward(self, x):
        return self.net(x.unsqueeze(1))


class WindowNorm(nn.Module):
    """Subtract each window's own mean, forecast, add it back. The series has a trend, so test values lie above
    anything seen in training; without this, saturating models (LSTM) can't reach those levels."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        m = x.mean(1, keepdim=True)
        return self.model(x - m) + m


models = {"Linear": WindowNorm(nn.Linear(L, H)), "Conv1d": WindowNorm(ConvForecaster()),
          "LSTM": WindowNorm(LSTMForecaster()), "LSTM, no window norm": LSTMForecaster()}


# %% Train each with the ch05 loop; clip gradients (essential for RNNs)
def mae(pred, y):  # in original units
    return ((pred - y).abs().mean() * std).item()


@torch.inference_mode()
def evaluate(model, x, y):
    model.eval()
    return mae(model(x.to(device)).cpu(), y)


results = {"seasonal naive": mae(te[0][:, -24:], te[1])}  # "same as the last 24 hours": the bar to clear
for name, model in models.items():
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=smoke(30, 1))
    loader = DataLoader(TensorDataset(*tr), batch_size=128, shuffle=True)  # shuffling windows INSIDE train is fine
    best = float("inf")
    for epoch in range(smoke(30, 1)):
        model.train()
        for x, y in loader:
            loss = nn.functional.mse_loss(model(x.to(device)), y.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        val = evaluate(model, *va)
        if val < best:
            best, state = val, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    results[name] = evaluate(model, *te)
    print(f"{name:20s} best val MAE {best:.3f}")

print("\ntest MAE (lower is better):")
for name, v in results.items():
    print(f"  {name:20s} {v:.3f}")

# %% Variable-length sequences: pad for batching, then PACK so the RNN skips the padding
seqs = [torch.randn(k, 1) for k in (5, 3, 7)]
lengths = torch.tensor([len(s) for s in seqs])
padded = pad_sequence(seqs, batch_first=True)  # (3, 7, 1), zeros after each sequence's end
gru = nn.GRU(1, 8, batch_first=True)
_, h_packed = gru(pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False))
_, h_padded = gru(padded)  # without packing, short sequences also "read" their padding
h_alone = torch.cat([gru(s.unsqueeze(0))[1] for s in seqs], dim=1)  # each sequence on its own
print("packed  == one-by-one:", torch.allclose(h_packed, h_alone, atol=1e-6))
print("padded  == one-by-one:", torch.allclose(h_padded, h_alone, atol=1e-6))
