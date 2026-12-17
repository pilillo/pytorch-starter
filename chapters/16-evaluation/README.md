# 16 · Evaluation & metrics

A model is only as good as the way you measure it. Most "great results" that fall apart in production were measured on the wrong split, with the wrong metric or at the wrong threshold.

## Splits
| Split | Used for | Touched |
|---|---|---|
| **train** | fitting weights and preprocessing | every step |
| **validation** | choosing: hyperparameters, early stopping, thresholds, temperature | many times |
| **test** | reporting the final number | **once**, at the end |

- **Small data:** one split is noisy. **k-fold cross-validation** (`StratifiedKFold` for classes) gives a mean ± spread. Refit preprocessing inside each fold.
- **Grouped data** (several rows per patient or user): `GroupKFold`, so one group never sits on both sides.
- **Time series:** `TimeSeriesSplit`, or a single past/future split (ch15).

## Classification metrics
- **Accuracy misleads on imbalance.** With 5% positives, "always negative" scores 95%.
- **Precision:** of what you flagged, how much was right. **Recall:** of the real positives, how many you found. **F1:** their harmonic mean.
- **ROC-AUC:** threshold-free; the chance a random positive outranks a random negative. It looks optimistic when positives are rare.
- **PR-AUC** (average precision): threshold-free, focused on the positives. Its baseline is the positive rate, not 0.5. Prefer it for rare events.
- **Multi-class:** macro averages (every class counts equally) vs micro/weighted (frequent classes dominate).

## Thresholds
`p > 0.5` is a convention, not a law. Pick the threshold on **validation** for what you need: max F1, recall ≥ 90%, a cost ratio. Never pick it on test.

## Imbalance
- **Class weights:** `CrossEntropyLoss(weight=...)` or `BCEWithLogitsLoss(pos_weight=n_neg / n_pos)`.
- **Resampling:** `WeightedRandomSampler` (ch04).
- **Focal loss** down-weights easy examples.
- All three push probabilities up for the rare class, so the scores are no longer calibrated. Often, **tuning the threshold of a plain model** gets you most of the gain without that side effect.

## Calibration
A calibrated model that says 80% is right 80% of the time. Modern nets are usually **overconfident**.
- **Measure:** reliability diagram, **ECE** (gap between confidence and accuracy, per confidence bin), NLL.
- **Fix:** **temperature scaling**. Learn one scalar `T` on validation logits by minimizing NLL, then use `softmax(logits / T)`. Dividing by `T` never changes the argmax, so accuracy and AUC are unchanged.

## Regression metrics
- **MAE:** robust, in the target's units.
- **RMSE:** punishes large errors.
- **R²:** compared with predicting the mean.
- **MAPE:** breaks near zero.

Always compare with a naive baseline: the mean, or last value / seasonal naive (ch15).

## Computing metrics correctly
- **Accumulate over the whole set**, then compute. The mean of per-batch F1 or AUC is not the F1 or AUC of the set. `torchmetrics` does this for you, and syncs across DDP ranks.
- **Report variance:** several seeds or folds. A 0.3-point gain inside the noise isn't a gain.

## Expected results (GTX 1080)
`16_imbalance_metrics.py` (30 s), 5.5% positives:

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| always negative | | 0.945 | 0 | 0 | 0 | 0.50 | 0.055 |
| plain BCE | 0.50 | 0.966 | 0.80 | 0.51 | **0.63** | 0.90 | 0.67 |
| `pos_weight` | 0.50 | 0.892 | 0.31 | **0.77** | 0.44 | 0.90 | 0.64 |
| plain BCE | 0.41 (tuned on val) | 0.964 | 0.74 | 0.53 | 0.62 | 0.90 | 0.67 |

- `pos_weight` buys recall with precision, and inflates the probabilities: its mean prediction is 0.20 for a 0.055 base rate.
- Here the plain model was already near its best-F1 threshold.

`16b_calibration_cv.py` (20 s):
- Temperature scaling found T = 3.4. ECE went from 0.197 to **0.031**, and NLL from 1.53 to 0.79. Accuracy stayed at 72.2%.
- 5-fold accuracy: 77.2% ± 0.9.

## Scripts
- `16_imbalance_metrics.py`: 5% positives. Every metric for always-negative, plain BCE, `pos_weight`, and plain BCE with a threshold tuned on validation.
- `16b_calibration_cv.py`: an overconfident 5-class MLP, fixed by temperature scaling (ECE and NLL before/after, accuracy unchanged), then 5-fold cross-validation.
