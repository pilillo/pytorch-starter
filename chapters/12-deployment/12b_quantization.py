# %% [markdown]
# # 12b · Quantization for inference: fp32 vs bf16 vs int8 (CPU) vs int4 (CUDA)
# Speed-ups from weight-only quantization come from fused kernels: on CPU expect mostly a *size* win.

# %%
import copy
import io

import torch
from torch import nn

from pts import Timer, smoke

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(1024, 4096), nn.ReLU(), nn.Linear(4096, 4096), nn.ReLU(),
                      nn.Linear(4096, 10)).eval()
x = torch.randn(smoke(64, 4), 1024)


def size_mb(m):
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return buf.tell() / 2**20


def report(name, m, inp):
    with torch.inference_mode():
        m(inp)  # warm-up
        with Timer(name, verbose=False) as t:
            for _ in range(smoke(20, 2)):
                out = m(inp)
        err = (out.float().cpu() - ref).abs().max().item()
    print(f"{name:10s} {size_mb(m):7.1f} MB  {t.elapsed * 1000 / smoke(20, 2):6.2f} ms  max|err| {err:.4f}")


with torch.inference_mode():
    ref = model(x)
report("fp32", model, x)
report("bf16", copy.deepcopy(model).to(torch.bfloat16), x.to(torch.bfloat16))

# %% torchao: where PyTorch quantization lives now. quantize_() swaps weights in place.
try:
    from torchao.quantization import Int4WeightOnlyConfig, Int8WeightOnlyConfig, quantize_
except ImportError:
    quantize_ = None
    print("torchao not installed: uv sync --extra deploy")

if quantize_:
    m = copy.deepcopy(model)
    quantize_(m, Int8WeightOnlyConfig())  # int8 weights, bf16/fp32 activations
    report("int8 ao", m, x)

    # int4 weight-only, the usual LLM serving setting. "tile_packed_to_4d" = the built-in tinygemm kernel:
    # bf16 on CUDA, compute capability >= 8.0. (The default packing format needs the extra `mslk` package.)
    if torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0):
        m = copy.deepcopy(model).to("cuda", torch.bfloat16)
        quantize_(m, Int4WeightOnlyConfig(group_size=128, int4_packing_format="tile_packed_to_4d"))
        report("int4 ao", m, x.to("cuda", torch.bfloat16))
    else:
        print("int4 ao   skipped: needs an NVIDIA GPU with compute capability >= 8.0")

# %% Legacy: torch.ao dynamic int8 (deprecated in favour of torchao, still common in old code)
try:
    from torch.ao.quantization import quantize_dynamic

    report("int8 dyn", quantize_dynamic(copy.deepcopy(model), {nn.Linear}, dtype=torch.qint8), x)
except Exception as e:
    print("torch.ao dynamic quantization unavailable:", e)
