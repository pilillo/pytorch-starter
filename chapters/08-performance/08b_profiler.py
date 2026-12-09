# %% [markdown]
# # 08b · Profiling with torch.profiler
# Which ops take the time? Is the GPU idle waiting for data or Python?
# Open the trace in https://ui.perfetto.dev (or chrome://tracing).

# %%
import torch
import torch.nn.functional as F
from torch import nn
from torch.profiler import ProfilerActivity, profile, record_function, schedule

from pts import get_device, out_dir, smoke

device = get_device()
model = nn.Sequential(nn.Linear(1024, 4096), nn.GELU(), nn.Linear(4096, 1024)).to(device)
opt = torch.optim.AdamW(model.parameters())
x = torch.randn(smoke(256, 8), 1024, device=device)

activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
trace = out_dir("08") / "trace.json"

# skip 1 step, warm up 1, record 3
with profile(activities=activities, schedule=schedule(wait=1, warmup=1, active=3),
             record_shapes=True, profile_memory=True) as prof:
    for _ in range(5):
        with record_function("forward"):  # custom labels show up in the trace
            loss = F.mse_loss(model(x), x)
        with record_function("backward"):
            loss.backward()
        opt.step()
        opt.zero_grad()
        prof.step()  # advance the schedule

sort = "cuda_time_total" if device.type == "cuda" else "cpu_time_total"
print(prof.key_averages().table(sort_by=sort, row_limit=10))
prof.export_chrome_trace(str(trace))
print("trace ->", trace)
