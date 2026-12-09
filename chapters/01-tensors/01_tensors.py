# %% [markdown]
# # 01 · Tensors
# Each cell is one idea. The `assert`s show what you should expect to see.

# %%
import numpy as np
import torch

from pts import get_device

device = get_device()

# %% Creation
a = torch.tensor([[1, 2], [3, 4]])  # from data -> int64
b = torch.zeros(2, 3)
c = torch.randn(2, 3)  # N(0, 1)
d = torch.arange(0, 10, 2)  # tensor([0, 2, 4, 6, 8])
e = torch.full((2, 2), 7.0)
f = torch.zeros_like(c)  # same shape/dtype/device as c
assert a.dtype == torch.int64 and b.dtype == torch.float32
print(c.shape, c.dtype, c.device)

# %% dtype: cast explicitly; mixed ops promote to the "wider" type
x = torch.tensor([1, 2, 3])
y = x.float() / 2  # .float(), .long(), .half(), .bfloat16(), .to(torch.float16)
assert (x + 0.5).dtype == torch.float32
print(y)

# %% device: move with .to(); ops need all operands on the same device
x = torch.randn(3, 3).to(device)  # or torch.randn(3, 3, device=device), faster
w = torch.randn(3, 3, device=device)
print((x @ w).device)

# %% Broadcasting: align from the right, size-1 dims stretch
imgs = torch.rand(8, 3, 32, 32)  # (B, C, H, W)
mean = torch.tensor([0.5, 0.4, 0.3]).view(3, 1, 1)  # (C, 1, 1)
assert (imgs - mean).shape == (8, 3, 32, 32)
col, row = torch.arange(3).view(3, 1), torch.arange(4).view(1, 4)
assert (col + row).shape == (3, 4)  # outer sum

# %% Reshaping and views (they share memory!)
x = torch.arange(12)
v = x.view(3, 4)
v[0, 0] = 100
assert x[0] == 100  # x changed too
t = v.t()  # transpose -> non-contiguous view
assert not t.is_contiguous()
flat = t.reshape(-1)  # reshape copies when needed (t.view(-1) would raise)
z = x.clone()  # independent copy
print(v.unsqueeze(0).shape, v.flatten().shape, v.permute(1, 0).shape)

# %% cat vs stack, chunk/split
p, q = torch.ones(2, 3), torch.zeros(2, 3)
assert torch.cat([p, q], dim=0).shape == (4, 3)  # along existing dim
assert torch.stack([p, q], dim=0).shape == (2, 2, 3)  # new dim
h1, h2, h3 = torch.randn(4, 9).chunk(3, dim=-1)  # 3 x (4, 3)

# %% Indexing: slices, masks, fancy indexing, gather, where
x = torch.arange(10.0)
print(x[2:5], x[-1], x[::3])
print(x[x > 6])  # boolean mask -> 1D result
print(x[[0, 0, 9]])  # integer-array indexing (copy)
logits = torch.randn(4, 5)
labels = torch.tensor([1, 0, 4, 2])
picked = logits.gather(1, labels[:, None]).squeeze(1)  # logits[i, labels[i]]
assert torch.equal(picked, logits[torch.arange(4), labels])
clipped = torch.where(x > 5, x, torch.zeros_like(x))

# %% Reductions: always think about `dim` and `keepdim`
m = torch.randn(4, 5)
print(m.sum(), m.mean(dim=0).shape, m.sum(dim=1, keepdim=True).shape)
vals, idx = m.max(dim=1)  # returns (values, indices)
assert torch.equal(idx, m.argmax(dim=1))
probs = m.softmax(dim=-1)
assert torch.allclose(probs.sum(-1), torch.ones(4))

# %% Matrix math: @ / matmul batches over leading dims; einsum for everything else
A, B = torch.randn(10, 3, 4), torch.randn(10, 4, 5)
assert (A @ B).shape == (10, 3, 5)  # batched matmul
q, k = torch.randn(2, 8, 16, 32), torch.randn(2, 8, 16, 32)  # (batch, heads, seq, dim)
scores = torch.einsum("bhqd,bhkd->bhqk", q, k)
assert torch.allclose(scores, q @ k.transpose(-2, -1), atol=1e-5)

# %% In-place ops end with "_"
x = torch.ones(3)
x.add_(1).mul_(3)  # x is now [6, 6, 6]
assert x.tolist() == [6, 6, 6]

# %% NumPy interop: shares memory on CPU
arr = np.ones(3)
t = torch.from_numpy(arr)
arr[0] = 42
assert t[0] == 42
back = t.numpy()  # GPU tensors: t.cpu().numpy(); with grad: t.detach().cpu().numpy()
print(torch.tensor(3.14).item(), torch.arange(3).tolist())
print("01 OK")
