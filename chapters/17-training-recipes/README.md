# 17 · Making training work: init, normalization, regularization, tuning

The model is right and the loop is right (ch05), but it trains badly: it barely learns, it overfits, or results depend on luck. This chapter covers the knobs that fix that, roughly in the order to try them.

## Diagnose first: underfitting or overfitting?
| Train | Val | Diagnosis | Try |
|---|---|---|---|
| bad | bad | **underfitting** (or a bug: overfit one batch, ch13) | bigger model, train longer, tune the LR, less regularization |
| good | bad | **overfitting** | more data, augmentation, weight decay, dropout, early stopping, a smaller model |
| good | good | done | check the test set once (ch16) |

## Initialization
- **PyTorch's defaults** are sensible for shallow nets. `Linear` and `Conv` weights are uniform in ±1/√fan_in.
- **Deep plain stacks:**
  - Signals shrink or explode layer by layer, and so do gradients.
  - For ReLU nets, use **Kaiming** init: `nn.init.kaiming_normal_(w, nonlinearity="relu")` (std √(2/fan_in)). For tanh/sigmoid, use **Xavier**: `xavier_uniform_`.
  - Normalization layers and residual connections make the init much less critical. That's why ResNets and transformers train at depth.
- **Useful tricks:**
  - Zero-init the last layer of each residual branch, so blocks start as identity.
  - For a rare positive class, set the output bias to `log(p / (1 - p))`. The model then starts by predicting the base rate.
- **Check:** watch per-layer activation and gradient scales with forward hooks (ch03).

## Normalization layers
| Layer | Normalizes over | Use for | Watch out |
|---|---|---|---|
| `BatchNorm` | the batch (per channel) | CNNs with batches ≥ ~16 | different in train/eval; bad with tiny batches |
| `LayerNorm` | each sample's features | transformers, RNNs, MLPs | none: same in train and eval |
| `GroupNorm` | groups of channels, per sample | CNNs with small batches (detection, segmentation, big images) | pick `num_groups` dividing the channels |
| `RMSNorm` | each sample's features, no mean | LLMs (ch07b) | none |

## Regularization
- **Weight decay:** `AdamW(weight_decay=0.01–0.1)`.
  - AdamW decouples it from the gradient update. Plain `Adam(weight_decay=...)` is L2 inside the update, which works worse with adaptive optimizers.
  - Common practice: no decay on biases and norm weights (two param groups).
- **Dropout** (0.1–0.5): off automatically in `eval()`.
- **Label smoothing:** `CrossEntropyLoss(label_smoothing=0.1)`. Softer targets, less overconfidence.
- **Data augmentation** (ch06): often the strongest regularizer for images.
- **Early stopping:** keep the best-validation checkpoint (ch05).
- **More data** beats all of the above.

## Learning rate and batch size
- **The LR is the most important hyperparameter.** Get it within ~3× of right before tuning anything else.
- **LR range test:**
  1. Raise the LR exponentially from 1e-7 to 1 over a few hundred steps, and plot the smoothed loss.
  2. Take the LR where the loss is lowest, and start ~10× below it.
- **Warmup** for the first steps (ch05), especially with Adam, big batches and transformers.
- **Batch size and LR move together:**
  - Doubling the batch with SGD → roughly double the LR (linear scaling).
  - With Adam, scale more gently (≈ √2).
  - Bigger batches aren't free generalization: retune.

## Hyperparameter search
- **Random search beats grid search:** with a few trials, a grid wastes most of them on unimportant parameters.
- **Sample on a log scale** for LR and weight decay (`10 ** uniform(-5, -2)`).
- **Tune on validation, with short runs.** Retrain the best config fully, then evaluate on test once.
- **Optuna** adds smarter sampling (TPE) and pruning of bad trials early. **Ray Tune** distributes trials.
- **Seeds matter:** compare configs over 2–3 seeds before believing small differences.

## Expected results (GTX 1080)
`17_init_norm.py` (90 s), activation std through 20 ReLU layers:

| Init | Layer 1 | Layer 10 | Layer 20 | First-layer grad norm |
|---|---|---|---|---|
| N(0, 1) | 23 | 1e12 | 1e24 | nan (overflow) |
| N(0, 0.01) | 0.23 | 2e-8 | 2e-16 | 0 |
| PyTorch default | 0.58 | 0.027 | 0.028 | 1e-10 |
| Kaiming | 1.4 | 1.3 | 1.3 | 0.36 |

- BatchNorm vs GroupNorm on MNIST: all four runs (batch 2 and 128) reached 97.5–97.7%.
- BatchNorm degrades gracefully on easy data. Its tiny-batch problems show on harder tasks, at batch size 1, or when train and eval batches differ. GroupNorm removes the dependence.

`17b_lr_regularization.py` (50 s):
- **LR range test:** the loss was lowest near 6e-3, so start near 6e-4.
- **Regularizers on 1,000 images** (val accuracy, train/val gap): none 89.3% (0.11), dropout 89.2%, weight decay 89.7%, label smoothing 91.8% (0.08), **augmentation 93.5% (0.06)**. The full 60k set reaches ~98% (ch05).
- **Random search**, 12 trials: best 89.7%. All trials landed within 3 points, because a sane LR range matters more than the rest.

## Scripts
- `17_init_norm.py`: activation scale through 20 ReLU layers under four inits, using forward hooks. Then BatchNorm vs GroupNorm at batch sizes 2 and 128.
- `17b_lr_regularization.py`: LR range test (plot in `outputs/17/`), regularizers compared on 1,000 MNIST images, and a 12-trial random search.
