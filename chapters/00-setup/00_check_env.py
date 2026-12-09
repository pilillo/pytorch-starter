# %% [markdown]
# # 00 · Environment check
# Run this first on any new machine.

# %%
import platform

import torch

from pts import Timer, get_device

print("python      ", platform.python_version())
print("torch       ", torch.__version__)
print("CUDA avail. ", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA (torch)", torch.version.cuda, "| cuDNN", torch.backends.cudnn.version())
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {p.name} | {p.total_memory / 2**30:.1f} GiB | sm_{p.major}{p.minor}")
    print("bf16 support", torch.cuda.is_bf16_supported())  # True on Ampere (RTX 30xx) and newer
print("MPS avail.  ", torch.backends.mps.is_available())
device = get_device()
print("-> using", device)

# %% Quick matmul throughput test
n = 1024 if device.type == "cpu" else 4096
a, b = torch.randn(n, n, device=device), torch.randn(n, n, device=device)
a @ b  # warm-up (first CUDA call pays init cost)
with Timer("matmul fp32") as t:
    for _ in range(10):
        a @ b
print(f"{10 * 2 * n**3 / t.elapsed / 1e12:.2f} TFLOP/s")
