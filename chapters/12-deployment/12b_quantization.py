# %% [markdown]
# # 12b · Quantization for inference: fp32 vs bf16 vs int8 (CPU)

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
        err = (out.float() - ref).abs().max().item()
    print(f"{name:10s} {size_mb(m):7.1f} MB  {t.elapsed * 1000 / smoke(20, 2):6.2f} ms  max|err| {err:.4f}")


with torch.inference_mode():
    ref = model(x)
report("fp32", model, x)
report("bf16", copy.deepcopy(model).to(torch.bfloat16), x.to(torch.bfloat16))

# %% int8 dynamic quantization: weights stored int8, activations quantized on the fly
try:
    from torch.ao.quantization import quantize_dynamic

    report("int8 dyn", quantize_dynamic(copy.deepcopy(model), {nn.Linear}, dtype=torch.qint8), x)
except Exception as e:  # torch.ao.quantization is being migrated to torchao
    print("torch.ao dynamic quantization unavailable:", e)
    print("-> pip install torchao; from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig")
