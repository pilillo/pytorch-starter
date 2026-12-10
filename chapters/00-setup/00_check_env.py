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
    print("CUDA (torch)", torch.version.cuda, "| built for", " ".join(torch.cuda.get_arch_list()))
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {p.name} | {p.total_memory / 2**30:.1f} GiB | sm_{p.major}{p.minor}")
        # kernels for sm_XY also run on sm_XZ with Z >= Y (same major): sm_60 binaries cover an sm_61 GTX 1080
        built = ["".join(filter(str.isdigit, a)) for a in torch.cuda.get_arch_list() if a.startswith("sm_")]
        if not any(int(a[:-1]) == p.major and int(a[-1]) <= p.minor for a in built):  # old GPU + new wheel
            raise SystemExit(f"\n!! This torch build has no kernels for sm_{p.major}{p.minor}. "
                             "Reinstall with `make setup CUDA=cu126` (see chapters/00-setup/README.md).")
    print("cuDNN       ", torch.backends.cudnn.version())
    print("native bf16 ", torch.cuda.get_device_capability() >= (8, 0))  # Ampere (RTX 30xx) and newer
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
