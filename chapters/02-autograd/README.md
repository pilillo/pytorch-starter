# 02 · Autograd

PyTorch records the operations you run on tensors with `requires_grad=True` and builds a graph from them. Calling `loss.backward()` walks that graph in reverse and fills in `.grad` for every **leaf** tensor (your parameters).

## Key ideas
- **The graph is dynamic.** It is rebuilt on every forward pass, so plain Python `if`/`for` just work.
- **`.backward()` needs a scalar.** For a non-scalar output, pass `gradient=` or reduce it first (`.sum()`, `.mean()`).
- **Gradients accumulate:** `.grad += new_grad`. Call `optimizer.zero_grad()` every step.
  - Accumulation is a feature too: it lets you simulate bigger batches (ch08).
- **Turning tracking off:**
  - `torch.no_grad()` / `torch.inference_mode()`: eval and inference (saves memory; inference_mode is faster).
  - `x.detach()`: the same data, cut out of the graph (logging, targets, stop-gradient).
- **The graph is freed after `backward()`.** Calling backward twice needs `retain_graph=True`. That's rare; usually it means a bug.
- **Only leaves keep `.grad`.** Intermediate tensors don't, unless you call `.retain_grad()`.
- **Never modify in-place a tensor that backward still needs.** You'll get `RuntimeError: ... modified by an inplace operation`.
- **Advanced:**
  - `torch.autograd.grad(y, x)` returns gradients without touching `.grad`.
  - Custom ops: subclass `torch.autograd.Function` (forward/backward).
  - `torch.func` gives JAX-style `grad`/`vmap`.

## Recipe
```python
loss = loss_fn(model(x), y)
optimizer.zero_grad(set_to_none=True)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # optional
optimizer.step()
```
