# %% [markdown]
# # 14c · vLLM: batched offline inference, and serving the ch11 LoRA adapter
# Needs `make setup-serve` and an NVIDIA GPU with compute capability >= 7.0 (Volta or newer).
# Run `11_lora_manual.py` first to get the adapter. Not a notebook: vLLM starts worker processes.

# %%
import sys
import time

import torch

from pts import out_dir, smoke
from pts.toy_tasks import exact_match, make_examples

MODEL = smoke("Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-135M-Instruct")  # same base as ch11
ADAPTER = out_dir("11") / "lora_adapter"


def main():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (7, 0):
        print("vLLM needs an NVIDIA GPU with compute capability >= 7.0 - skipping")
        return
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    # vLLM pre-allocates gpu_memory_utilization of VRAM: weights first, then as many KV-cache blocks as fit
    llm = LLM(MODEL, enable_lora=True, max_lora_rank=16, max_model_len=1024, gpu_memory_utilization=smoke(0.8, 0.5))
    greedy = SamplingParams(temperature=0, max_tokens=48)

    # Offline batch: hand vLLM ALL the requests; continuous batching schedules them for you
    examples = make_examples(smoke(500, 16), "eval")
    chats = [[{"role": "user", "content": ex["prompt"]}] for ex in examples]
    t0 = time.perf_counter()
    outs = llm.chat(chats, greedy, use_tqdm=False)
    dt = time.perf_counter() - t0
    n_tok = sum(len(o.outputs[0].token_ids) for o in outs)
    print(f"base model: {len(outs)} requests in {dt:.1f}s -> {n_tok / dt:,.0f} output tok/s")

    def accuracy(outputs):
        return sum(exact_match(o.outputs[0].text, ex["completion"]) for o, ex in zip(outputs, examples)) / len(examples)

    print(f"base exact match: {accuracy(outs):.0%}")

    # Same engine, plus the LoRA adapter, per request. One server can host many adapters on one base.
    if not ADAPTER.exists():
        print(f"no adapter at {ADAPTER}: run 11_lora_manual.py first")
        return
    lora = LoRARequest("json-extractor", 1, str(ADAPTER))
    outs = llm.chat(chats, greedy, lora_request=lora, use_tqdm=False)
    print(f"LoRA exact match: {accuracy(outs):.0%}   e.g. {outs[0].outputs[0].text!r}")


if __name__ == "__main__":
    sys.exit(main())
