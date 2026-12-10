# %% [markdown]
# # 08 · Mixed precision, torch.compile, accumulation, checkpointing
# Benchmarks a training step of a small transformer under each setting.

# %%
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from pts import Timer, get_device, native_bf16, smoke

device = get_device()
cuda = device.type == "cuda"
torch.set_float32_matmul_precision("high")  # allow TF32 on Ampere+ (free speed)

D, L, B, T = smoke(1024, 64), smoke(8, 2), smoke(16, 2), smoke(512, 16)


class Net(nn.Module):
    def __init__(self, ckpt=False):
        super().__init__()
        self.ckpt = ckpt
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(D, 8, 4 * D, batch_first=True, norm_first=True) for _ in range(L))
        self.head = nn.Linear(D, 10)

    def forward(self, x):
        for layer in self.layers:
            # activation checkpointing: don't store activations, recompute them in backward
            x = checkpoint(layer, x, use_reentrant=False) if self.ckpt else layer(x)
        return self.head(x.mean(1))


x, y = torch.randn(B, T, D, device=device), torch.randint(0, 10, (B,), device=device)


def bench(name, model, dtype=None, steps=smoke(20, 2)):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)  # needed for fp16 only

    def step():
        with torch.autocast(device.type, dtype=dtype) if dtype else nullcontext():  # mixed precision region
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    for _ in range(3):  # warm-up (and compilation)
        step()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    with Timer(name, verbose=False) as t:
        for _ in range(steps):
            step()
    mem = f"{torch.cuda.max_memory_allocated() / 2**20:7.0f} MiB" if cuda else ""
    print(f"{name:28s} {t.elapsed / steps * 1000:7.1f} ms/step  {mem}")


# %% Compare: fp32 -> bf16 -> bf16 + compile -> + activation checkpointing
bench("fp32", Net().to(device))
# torch.compile runs on CPU (C++ codegen) and on CUDA GPUs with compute capability >= 7.0 (Triton kernels)
if device.type == "cpu" or (cuda and torch.cuda.get_device_capability() >= (7, 0)):
    bench("fp32 + torch.compile", torch.compile(Net().to(device)))
if native_bf16(device):  # Ampere+
    bench("bf16 autocast", Net().to(device), torch.bfloat16)
    bench("bf16 + torch.compile", torch.compile(Net().to(device)), torch.bfloat16)
    bench("bf16 + act. checkpointing", Net(ckpt=True).to(device), torch.bfloat16)
elif cuda:  # pre-Ampere: fp16 + GradScaler (on pre-Volta GPUs fp16 is slow: expect no gain)
    bench("fp16 autocast + GradScaler", Net().to(device), torch.float16)
bench("fp32 + act. checkpointing", Net(ckpt=True).to(device))  # trades compute for memory on any device

# %% [markdown]
# ## Gradient accumulation: effective batch = micro_batch * accum_steps

# %%
model = Net().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
accum_steps = 4
micro_batches = [(torch.randn(B, T, D, device=device), torch.randint(0, 10, (B,), device=device))
                 for _ in range(accum_steps * 2)]
for i, (xb, yb) in enumerate(micro_batches):
    # scale so gradients average, not sum (exact here: every micro-batch has B samples; for
    # variable-length LLM batches divide by the total token count instead, see README)
    loss = F.cross_entropy(model(xb), yb) / accum_steps
    loss.backward()  # grads accumulate in .grad
    if (i + 1) % accum_steps == 0:
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        print(f"optimizer step after micro-batch {i}")
print("08 OK")
