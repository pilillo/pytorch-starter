# 12 · Saving, exporting, quantizing, serving

## Saving: what to use when
| Format | What | Use for |
|---|---|---|
| `torch.save(model.state_dict())` | weights only (needs your Python class to rebuild) | your own training/inference code |
| `safetensors` | weights, safe and fast to load (no pickle), memory-mappable | sharing weights; the HF default |
| full checkpoint dict | model + optimizer + scheduler + epoch | resuming training (ch05) |
| `torch.export` → `.pt2` | graph + weights, **no Python class needed** | Python serving, AOTInductor, ExecuTorch (mobile) |
| ONNX | portable graph | onnxruntime, TensorRT, other languages/runtimes |
| ~~TorchScript~~ | legacy | don't start new projects with it |

- **`torch.load` safety:** it uses `weights_only=True` by default, so it can't run arbitrary pickled code. Pass `weights_only=False` only for files you trust.
- **Export captures one graph for given example inputs.**
  - Mark variable dims (the batch, say) with `dynamic_shapes`.
  - Data-dependent Python control flow can't be captured: rewrite it with `torch.cond` or keep it outside the model.
- **Always check the exported model against eager outputs** (`torch.testing.assert_close`).
- **AOTInductor** compiles a `.pt2` into a self-contained shared library for C++/Python inference: `torch._inductor.aoti_compile_and_package(ep)`.

## Quantization: smaller and faster inference
- **Cast to bf16/fp16:** 2× smaller, nearly lossless. Start here on GPU.
- **int8 / int4 weight-only (torchao):** 4× / ~8× smaller than fp32 (`12b_quantization.py`). Decode in LLMs is memory-bound, so smaller weights mean faster tokens on GPU.
- **Library choice:** use [`torchao`](https://github.com/pytorch/ao) (`quantize_(model, Int8WeightOnlyConfig())`, int4, float8). It's where PyTorch quantization lives now. `torch.ao.quantization` is legacy.
- **LLM formats:**
  - bitsandbytes 4/8-bit (ch11)
  - GPTQ/AWQ for GPU serving
  - GGUF for llama.cpp/Ollama

## Serving
- **Simple and sufficient for many apps:** FastAPI + the model loaded once at startup (`12c_serve_fastapi.py`). Run `model.eval()`, wrap inference in `torch.inference_mode()`, and batch requests if traffic is high.
- **LLMs:** use a dedicated server: **vLLM** or SGLang. They provide continuous batching, paged KV cache and an OpenAI-compatible API. **ch14** covers it.
- **High-throughput classic models:** ONNX Runtime / TensorRT, Triton Inference Server, or TorchServe alternatives such as LitServe and Ray Serve.
