# 13 · Debugging & common pitfalls

## Error → fix
| Error / symptom | Usual cause | Fix |
|---|---|---|
| `mat1 and mat2 shapes cannot be multiplied (AxB and CxD)` | the input size feeding a `Linear` is wrong | print shapes; set `in_features` to B (or use `nn.LazyLinear`) |
| `Expected all tensors to be on the same device` | data or a new tensor left on the CPU | `.to(device)` on batches; create tensors with `device=x.device` |
| `expected scalar type Long but found Float` (CE loss) | class targets are float | `y.long()`; shape `(B,)`, not one-hot |
| `Expected input batch_size (X) to match target batch_size (Y)` | flatten/view mixed up the batch dim | `x.flatten(1)`, not `x.view(-1)` |
| `element 0 of tensors does not require grad` | params frozen, or forward ran under `no_grad` | check `requires_grad` and the context managers |
| `...modified by an inplace operation` | an in-place op (`+=`, `relu_`, `inplace=True`) on a tensor that backward needs | make it out-of-place |
| `Trying to backward through the graph a second time` | a tensor from the previous step is reused (RNN state, a running loss) | `.detach()` the carried state |
| `CUDA out of memory` | batch/sequence too large, or tensors kept alive | ch08 OOM ladder; accumulate `loss.item()`, not `loss` |
| `CUDA error: device-side assert triggered` | usually a label ≥ num_classes or an embedding index out of range | rerun on CPU, or with `CUDA_LAUNCH_BLOCKING=1`, for the real stack trace |
| Loss is `nan` | LR too high, log(0), fp16 overflow, bad data | lower the LR, clip grads, bf16, `torch.autograd.set_detect_anomaly(True)` |
| Loss doesn't decrease | missing `zero_grad`/`step`, LR way off, labels shuffled apart from inputs | **overfit one batch first** |
| Val accuracy is random, train is fine | forgot `model.eval()`; train/val preprocessing differ | `eval()` + the same normalization |
| Results differ run to run | unseeded RNG, nondeterministic kernels | `seed_everything(0, deterministic=True)` |
| Training is slow, GPU at ~30% | data loading or hidden syncs | ch04 workers; remove `.item()`/`print` from the loop; profile (ch08) |

## Silent bugs (no error, wrong results)
| Symptom | Cause | Fix |
|---|---|---|
| Regression loss plateaus high | `pred (B,1)` vs `target (B,)` broadcasts to `(B,B)` | match shapes: `pred.squeeze(-1)`; read the `UserWarning` |
| Classifier learns slowly, loss stuck above ~1 | `softmax` before `cross_entropy` | pass raw logits |
| Probabilities don't sum to 1 per sample | `softmax(dim=0)` | `dim=-1` (the class dim) |
| Right shapes, garbage results | `x.view(B, C, T)` used as a transpose | `x.transpose(1, 2)` / `permute` |
| Frozen backbone still drifts | BatchNorm running stats update in `train()` | frozen BN in `eval()` (ch06) |
| Noisy/odd results with tiny batches | BatchNorm with batch size 1–4 | bigger batch, `GroupNorm`/`LayerNorm`, or freeze BN |
| Val score suspiciously good | leakage: normalization fit on all data, duplicates across splits, random split of time series | fit preprocessing on train only; dedupe; split by time/group |
| Fine-tuned LLM never stops / answers oddly | pad = EOS masked out of labels; prompt format at inference ≠ training | ch11 gotchas; same `apply_chat_template` everywhere |

## Debugging habits
1. **Overfit a single batch.** The loss should go to ~0. If it can't, the bug is in the model or loss, not the data.
2. **Check shapes and dtypes at every stage** (`print(x.shape, x.dtype, x.device)`). Debuggers work fine: PyTorch is just Python.
3. **Sanity-check the initial loss.** With C balanced classes it should be ≈ `ln(C)` (≈2.30 for 10 classes).
4. **Visualize a batch** of inputs *after* transforms, with their labels.
5. **Change one thing at a time,** and keep a known-good baseline.
