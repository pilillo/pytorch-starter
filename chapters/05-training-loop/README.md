# 05 · The training loop

PyTorch has no `.fit()`. You write the loop, and once you've seen it, it's the same everywhere. `05_train.py` is a **template to copy**: config, data, model, train/eval, checkpoint/resume, early stopping.

## Anatomy
```python
for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        loss = loss_fn(model(x), y)          # 1. forward
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                      # 2. backward
        optimizer.step()                     # 3. update
        scheduler.step()                     # 4. LR schedule (per step or per epoch)
    model.eval()
    with torch.inference_mode():             # 5. evaluate
        ...
```

## Choosing the pieces
| Task | Output layer | Loss | Targets |
|---|---|---|---|
| multi-class | `Linear(d, C)` (raw logits!) | `nn.CrossEntropyLoss` | `int64` class ids, shape `(B,)` |
| binary / multi-label | `Linear(d, 1 or K)` | `nn.BCEWithLogitsLoss` | `float` 0/1 |
| regression | `Linear(d, 1)` | `nn.MSELoss` / `nn.HuberLoss` | `float`, same shape as output |

- **Optimizer:** `AdamW(lr=1e-3…3e-4, weight_decay=0.01–0.1)` is the default. Use `SGD(momentum=0.9)` for classic CNNs.
- **Schedule:** linear warmup then cosine decay (`OneCycleLR` or `LambdaLR`). Log the LR.
- **Don't apply softmax before `CrossEntropyLoss`.** It expects logits.

## Checkpoints
- **Save everything needed to resume:** model, optimizer, scheduler, epoch and best metric.
- **Load with `map_location`.** Use `weights_only=False` only for files you trust.
- **Resume with the same config.** Schedulers like `OneCycleLR` store their total length, so a different `--epochs` fails on resume.

## Must-haves
- Seed everything.
- Run on a tiny subset first. Can you overfit one batch? If not, there's a bug.
- Gradient clipping.
- Track val metrics, not just train loss. Log them somewhere you can plot (`--tb` for TensorBoard; W&B and MLflow work the same way).
- Keep the best checkpoint.
