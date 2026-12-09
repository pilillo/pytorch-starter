# 01 · Tensors

A tensor is an n-dimensional array, like a NumPy `ndarray`, plus two extras: it can **live on a GPU** and it can **track gradients**.

## Key ideas
- **Every tensor has `shape`, `dtype` and `device`.** Most bugs are a mismatch in one of these three.
- **Default dtypes:** float tensors are `float32`, integer tensors are `int64` (which class labels must be).
  - For training, use `bfloat16`/`float16` via autocast (ch08). Don't cast the model by hand.
- **Moving devices copies data.** `x.to("cuda")` returns a new tensor. Operands of one op must be on the same device.
- **Broadcasting:** shapes are aligned from the right. A dimension of size 1 (or a missing one) stretches to match.
  - Example: `(B, C, H, W) + (C, 1, 1)` works.
- **Views share memory with the original tensor.** These return views: `view`, slicing, `transpose`/`permute`, `expand`, `squeeze`/`unsqueeze`.
  - To get an independent copy, call `.clone()`.
  - `view` needs contiguous memory. `reshape` copies only when it has to.
- **A trailing underscore means in-place:** `x.add_(1)`, `x.zero_()`. Avoid in-place ops on tensors that autograd needs.
- **NumPy interop:** `torch.from_numpy(a)` and `t.numpy()` share memory (CPU only).
  - To get Python values out: `.item()` for a scalar, `.tolist()` for anything else.

## Shape cheat sheet
| Want | Use |
|---|---|
| add a dim | `x.unsqueeze(0)`, `x[None]` |
| drop size-1 dims | `x.squeeze(-1)` |
| reorder dims | `x.permute(0, 2, 1)`, `x.transpose(1, 2)`, `x.mT` |
| merge / split dims | `x.flatten(1)`, `x.view(B, -1)`, `x.unflatten(1, (H, W))` |
| join tensors | `torch.cat` (existing dim), `torch.stack` (new dim) |
| split | `x.chunk(3, dim=-1)`, `x.split([2, 5], dim=0)` |
| pick per-row | `x.gather(1, idx)`, `torch.where(cond, a, b)`, boolean masks |
| general contraction | `torch.einsum("bhqd,bhkd->bhqk", q, k)` |
