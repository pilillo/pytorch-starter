# 08 · Performance: speed and memory

**Measure first:** `pts.Timer` for timing, `torch.profiler` for the full picture (`08b_profiler.py`). Then apply these roughly in order of payoff/effort:

| Technique | Speed | Memory | One-liner |
|---|---|---|---|
| TF32 matmuls (Ampere+) | ↑↑ | – | `torch.set_float32_matmul_precision("high")` |
| bf16 autocast | ↑↑ | ↓ activations | `with torch.autocast("cuda", dtype=torch.bfloat16):` |
| fp16 autocast (pre-Ampere GPUs) | ↑↑ | ↓ | autocast `float16` + `torch.amp.GradScaler()` |
| `torch.compile` | ↑ (1.2–2×) | ↓ | `model = torch.compile(model)` |
| Fast data loading | ↑ if loader-bound | – | ch04: workers, `pin_memory` |
| Gradient accumulation | – | ↓↓ (bigger effective batch) | `loss / k`, step every `k` |
| Activation checkpointing | ↓ (~30%) | ↓↓↓ | `torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)` |
| `channels_last` (CNNs) | ↑ | – | `model.to(memory_format=torch.channels_last)` |
| Fused/foreach optimizers | ↑ | – | `AdamW(..., fused=True)` |
| CUDA graphs (small batches, launch-bound) | ↑↑ | ↑ | `torch.compile(model, mode="reduce-overhead")` (`"max-autotune"` also tunes kernels) |
| FlexAttention (custom masks, sliding window, doc masking) | ↑ | ↓ | `torch.nn.attention.flex_attention` + `create_block_mask` |
| fp8 training (Ada/Hopper/Blackwell) | ↑ (big models) | ↓ | torchao `convert_to_float8_training(model)` |

## Gotchas
- **GPU calls are async.** Time with `torch.cuda.synchronize()` (`pts.Timer` does it) and always warm up first.
- **Hidden syncs stall the GPU:** `.item()`, `.cpu()`, `print(tensor)`, and Python `if` on a CUDA tensor. Keep them out of the hot loop or do them every N steps.
- **`torch.compile`:**
  - The first calls are slow (compiling).
  - Changing input shapes triggers recompiles: use `dynamic=True` or fixed shapes.
  - Debug graph breaks with `TORCH_LOGS=graph_breaks`.
- **Gradient accumulation with token-level losses (LLMs):** dividing each micro-batch loss by `k` is only exact when every micro-batch has the same number of real (non-`-100`) tokens. Otherwise sum the per-token losses and divide by the total token count of the whole accumulated batch.
- **Older GPUs (before Volta, e.g. GTX 10xx):** no bf16, and fp16 runs at a fraction of fp32 speed. On a GTX 1080, fp16 autocast was 2.7× *slower* than fp32, so stay in fp32 there. Activation checkpointing still pays off: −64% memory for +39% time.
- **bf16 doesn't need a GradScaler, fp16 does.** Check support with `torch.cuda.is_bf16_supported()`.
- **Memory tools:**
  - `torch.cuda.max_memory_allocated()` for the peak.
  - `torch.cuda.memory_summary()` for a breakdown.
  - `torch.cuda.memory._record_memory_history()` plus the https://pytorch.org/memory_viz snapshot viewer for leaks.
- **Out of memory?** Try, in order:
  1. smaller batch + accumulation
  2. bf16
  3. activation checkpointing
  4. a smaller model / LoRA (ch11)
  5. sharding across GPUs (ch09)
