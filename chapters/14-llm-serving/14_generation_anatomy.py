# %% [markdown]
# # 14 · Anatomy of LLM generation: prefill vs decode, and why batching is (almost) free
# Measures, on your GPU, the numbers that drive every serving decision:
# time-to-first-token (prefill), time per output token (decode), and throughput vs batch size.

# %%
from transformers import AutoModelForCausalLM, AutoTokenizer

from pts import Timer, count_params, fast_dtype, get_device, smoke

device = get_device()
dtype = fast_dtype(device)
MODEL = smoke("Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-135M-Instruct")
N = smoke(128, 8)  # new tokens per request

tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token = tok.pad_token or tok.eos_token
tok.padding_side = "left"  # batched generation with a decoder-only model
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device).eval()
weight_gib = count_params(model) * model.dtype.itemsize / 2**30
print(f"{MODEL} | {dtype} on {device} | weights {weight_gib:.2f} GiB")


def run(prompts: list[str], n: int) -> float:
    """Generate exactly n tokens for every prompt (greedy); return seconds."""
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    with Timer(verbose=False) as t:
        model.generate(**enc, max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id)
    return t.elapsed


# %% Prefill vs decode on one request
# Prefill processes the whole prompt in ONE parallel pass (compute-bound, like training).
# Decode makes one token per pass, and each pass must read ALL the weights from memory (memory-bound).
long_prompt = "Summarize the following text.\n" + "PyTorch builds the graph as your code runs. " * smoke(60, 4)
P = len(tok(long_prompt)["input_ids"])
run([long_prompt], 2)  # warm-up
ttft = run([long_prompt], 1)  # one new token ~= prefill time = time to first token (TTFT)
total = run([long_prompt], N)
tpot = (total - ttft) / (N - 1)  # time per output token (TPOT), a.k.a. inter-token latency
print(f"prompt {P} tokens -> prefill {ttft * 1e3:6.1f} ms ({P / ttft:8,.0f} tok/s)")
print(f"decode {N} tokens -> {tpot * 1e3:6.1f} ms/token ({1 / tpot:8,.0f} tok/s)")
print("-> prefill handles tokens in parallel; decode is one-at-a-time, so it dominates long answers")

# %% Batching: decode reads the weights once per step whatever the batch size,
# so more sequences per step cost little extra time, until compute or KV-cache memory runs out.
short = tok.apply_chat_template([{"role": "user", "content": "Tell me a fact about GPUs."}],
                                add_generation_prompt=True, tokenize=False)
base = None
for bs in smoke((1, 4, 16, 32), (1, 2)):
    t = run([short] * bs, N)
    base = base or t
    print(f"batch {bs:3d}: {bs * N / t:8,.0f} tok/s total | {N / t:6,.0f} tok/s per user | "
          f"latency x{t / base:.2f}")
print(f"-> {bs}x the users: x{base * bs / t:.1f} total throughput for only x{t / base:.1f} latency per user. "
      "Servers exploit exactly this trade-off")

# %% [markdown]
# ## The back-of-envelope behind it
# Batch-1 decode speed is capped at **memory bandwidth / bytes of weights**: every token reads every weight once.
# e.g. an 8B model in bf16 (16 GB) on a 1 TB/s GPU: at most ~60 tokens/s per stream, however fast the cores are.
# This is why int4/int8 weights (12b) speed up decode, and why servers batch many users into each step.

# %%
if device.type == "cuda":
    print(f"measured decode moves ~{weight_gib / tpot:.0f} GiB/s of weights "
          "(compare with your GPU's memory bandwidth; small models are overhead-bound and land well below it)")
print("14 OK")
