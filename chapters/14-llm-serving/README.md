# 14 · LLM inference & serving

Serving an LLM is a different problem from serving a classifier. Each request is a loop of hundreds of forward passes, and the bottleneck is memory, not compute. Read 07b first: this chapter builds on the KV cache.

## Two phases, two bottlenecks
| | Prefill | Decode |
|---|---|---|
| What | the whole prompt in one parallel pass, filling the KV cache | one new token per pass, reading the cache |
| Bound by | compute (big matmuls, like training) | **memory bandwidth**: every step reads all weights + the KV cache |
| User sees | **TTFT**: time to first token | **TPOT / ITL**: time per output token |

- **Batch-1 decode ceiling ≈ memory bandwidth / weight bytes.** An 8B model in bf16 is 16 GB, so a 1 TB/s GPU gives at most ~60 tok/s per stream.
  - Quantized weights (int8/int4, ch12) raise that ceiling: fewer bytes to read per token.
- **Batching is cheap during decode.** One weight read serves every sequence in the step, so total throughput grows much faster than per-user latency, until compute or KV-cache memory runs out. On a GTX 1080, batch 32 gave 15× the throughput for 2× the latency. `14_generation_anatomy.py` measures it on your GPU.
- **Memory budget = weights + KV cache + a little for activations.**
  - The KV cache grows with `batch × context length` (formula in 07b), and it decides how many users fit at once.
  - Long contexts eat concurrency.

## What a serving engine adds (vLLM, SGLang, TensorRT-LLM)
- **Continuous batching:** requests join and leave the running batch at every step, instead of waiting for the slowest one to finish.
- **PagedAttention:** the KV cache is stored in fixed-size blocks, like OS memory pages. No fragmentation, so far more sequences fit in the same VRAM.
- **Prefix caching:** a shared system prompt or chat history is prefilled once and reused across requests.
- **Chunked prefill:** long prompts are split so they don't stall everyone else's decode steps.
- **Speculative decoding:** a small draft model (or extra heads) proposes several tokens and the big model verifies them in one pass. That's 2–3× faster decode when the draft guesses well.
- **Quantized weights and KV cache** (AWQ, GPTQ, fp8), **tensor parallelism** across GPUs (`--tensor-parallel-size`), multi-LoRA, and an **OpenAI-compatible API**.

## Scripts
- **`14_generation_anatomy.py`:** measures TTFT, TPOT and throughput vs batch size with plain HF `generate`.
- **`14b_stream_fastapi.py`:** streams tokens over Server-Sent Events, with `TextIteratorStreamer` + FastAPI.
  - Fine for a demo or a single user. It has no batching across requests.
- **`14c_vllm.py`:** vLLM offline batch inference, then the **ch11 LoRA adapter** served per request on the same engine (exact match before and after).

## Serving with vLLM
```bash
make setup-serve        # Linux + NVIDIA, compute capability >= 7.0
uv run vllm serve Qwen/Qwen2.5-0.5B-Instruct --max-model-len 4096 \
    --enable-lora --lora-modules json-extractor=outputs/11/lora_adapter
```
```bash
curl localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "json-extractor",
  "messages": [{"role": "user", "content": "Extract name, age, city as JSON: Ana, 31, lives in Porto."}]}'
```
- **Any OpenAI client works:** `OpenAI(base_url="http://localhost:8000/v1", api_key="x")`. Use `"model": "Qwen/Qwen2.5-0.5B-Instruct"` for the base model and `"json-extractor"` for the adapter.
- **Merged model instead of an adapter** (ch11): `vllm serve outputs/11b/merged`.
- **Memory:** `--gpu-memory-utilization 0.9` is the share of VRAM vLLM pre-allocates; whatever the weights leave becomes KV cache. Lower `--max-model-len` to fit more sequences.
- **Benchmark before you tune:**
  ```bash
  uv run vllm bench serve --model Qwen/Qwen2.5-0.5B-Instruct --dataset-name random \
      --random-input-len 512 --random-output-len 128 --num-prompts 200 --max-concurrency 16
  ```
  It reports TTFT, TPOT and ITL percentiles plus throughput. Rerun at several concurrency levels: latency and throughput trade off.

## Choosing a setup
| Situation | Use |
|---|---|
| Laptop / CPU, one user | llama.cpp or Ollama with a GGUF quantized model |
| One GPU, a demo, a few users | HF `generate` + streaming (14b), or vLLM |
| Many users, production | vLLM or SGLang; TensorRT-LLM for peak NVIDIA performance |
| Older GPU (compute capability < 7.0, e.g. GTX 10xx) | HF `generate` in fp32, or llama.cpp. vLLM and Triton need Volta or newer |

## Production checklist
- Cap `max_tokens`, and set request timeouts.
- Limit concurrency: let a queue, not an OOM, absorb bursts.
- Pin the model revision, and the chat template with it.
- Export metrics: vLLM serves Prometheus metrics at `/metrics`.
- Track p50/p99 TTFT and TPOT, not just averages.
- Load-test with realistic prompt and answer lengths.
