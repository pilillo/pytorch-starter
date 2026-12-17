# 15 · Tabular data & time series

Most real-world data is tables and sequences of measurements, not images or text. PyTorch handles both, but here the baseline is strong: on tables, **gradient-boosted trees** usually match or beat a neural net. Use a neural net when you have a lot of data, mix tables with text or images, or want learned embeddings you can reuse.

## Tabular data
- **Split first, then fit every preprocessing step on train only:** scalers, medians, category vocabularies. Fitting them on all the data leaks the validation set (ch13).
- **Numeric columns:**
  - Standardize them (`(x - mean) / std`, with train statistics).
  - Fill missing values with the train median. Add a "was missing" flag if missingness carries information.
- **Categorical columns** (job, country, product id):
  - Map each value to an integer id, and reserve **0 for unknown/missing**. Values that only appear in val/test then map to 0 instead of crashing.
  - Give each column an `nn.Embedding(n_values, dim)`. A small dim works: rule of thumb `min(32, (n + 1) // 2)`.
  - One-hot encoding also works, but only for small vocabularies.
- **Model:** concatenate the embeddings with the numeric features, then an MLP (`Linear → BatchNorm1d → ReLU → Dropout`). Losses as in ch05.
- **Baseline first:** `HistGradientBoostingClassifier` (scikit-learn), XGBoost or LightGBM. They need no scaling and handle categoricals natively. If the net doesn't beat them, ship the trees.

## Time series
- **Windows:** a sample is (the last `L` steps → the next `H` steps). Predicting all `H` at once ("direct" forecasting) avoids compounding errors from feeding predictions back in.
- **Split by time:** train on the past, validate and test on the future. A random split puts the future into training, and the scores lie. Shuffling windows *inside* the train period is fine.
- **Normalize with train statistics** only.
- **Trends and level shifts:** the test period can sit outside the training range. Normalize each **window by its own mean**: subtract it from the input, add it back to the forecast. Without this, models with saturating activations (LSTM) can't reach new levels, even when validation looked fine.
- **Baselines to beat:**
  - **Seasonal naive** ("same as yesterday" or "same as last week").
  - A **`Linear(L, H)`** on the window. It's surprisingly hard to beat.
- **Models:**
  - **`Conv1d`:** input is `(B, C, T)`, channels before time, like images.
  - **RNNs** (`nn.LSTM`, `nn.GRU`): with `batch_first=True` the input is `(B, T, F)` and `output` is `(B, T, H)`. But `h_n` is `(num_layers, B, H)` even with `batch_first=True`. Use `h_n[-1]` for the last layer.
  - Transformers (ch07) for long contexts and many related series.
- **Clip gradients** (`clip_grad_norm_`). RNNs are prone to exploding gradients.
- **Variable-length sequences:**
  1. Pad them with `pad_sequence`.
  2. Wrap with `pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)` so the RNN stops at each sequence's real end.
  3. Without packing, short sequences also read their padding, and their final state is wrong.

## Expected results (GTX 1080)
| Script | Time | Result |
|---|---|---|
| `15_tabular.py` | 35 s | test AUC: MLP + embeddings **0.910**, gradient boosting **0.926** (accuracy 85.4% vs 87.1%; always-0 scores 76.1%) |
| `15b_timeseries.py` | 50 s | test MAE: seasonal naive 1.40, **Linear 0.68**, **Conv1d 0.69**, **LSTM 0.67**; LSTM without per-window normalization **1.46** (its val MAE, 0.87, looked fine) |

The trees won on this table with no tuning. The plain `Linear` on the window matched the deeper models.

## Scripts
- `15_tabular.py`: Adult census income (48k rows, 8 categorical + 6 numeric columns). Embeddings + MLP vs gradient boosting, on the same split.
- `15b_timeseries.py`: a synthetic hourly series with a trend and daily/weekly seasonality. Seasonal naive vs `Linear` vs `Conv1d` vs `LSTM` (with and without per-window normalization), plus a check that packing gives the same final state as running each sequence alone.
