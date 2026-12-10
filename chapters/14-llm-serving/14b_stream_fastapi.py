# %% [markdown]
# # 14b · Stream tokens from an LLM with FastAPI (Server-Sent Events)
# Users judge chat latency by the first token, so stream. `uv run python 14b_stream_fastapi.py`, then:
# `curl -N localhost:8000/generate -H 'content-type: application/json' -d '{"prompt": "Explain autograd briefly."}'`
# This serves one request at a time per generate() call, with no batching across users. That's what vLLM adds (14c).

# %%
import json
import sys
from contextlib import asynccontextmanager
from threading import Thread

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from pts import fast_dtype, get_device, is_smoke, smoke

MODEL = smoke("Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-135M-Instruct")
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = get_device()  # load ONCE at startup
    state["tok"] = AutoTokenizer.from_pretrained(MODEL)
    state["model"] = AutoModelForCausalLM.from_pretrained(MODEL, dtype=fast_dtype(device)).to(device).eval()
    yield
    state.clear()


app = FastAPI(lifespan=lifespan)


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = Field(256, ge=1, le=1024)  # always cap: one request must not hog the GPU forever


@app.get("/health")
def health():
    return {"ok": "model" in state}


@app.post("/generate")
def generate(req: GenerateRequest):
    tok, model = state["tok"], state["model"]
    inputs = tok.apply_chat_template([{"role": "user", "content": req.prompt}], add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True).to(model.device)
    # generate() runs in a background thread and pushes decoded text pieces into the streamer...
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=60)
    kwargs = dict(**inputs, streamer=streamer, max_new_tokens=req.max_new_tokens, do_sample=False)
    thread = Thread(target=model.generate, kwargs=kwargs)
    thread.start()

    def events():  # ...and the response yields them as SSE "data:" lines as soon as they arrive
        for text in streamer:
            yield f"data: {json.dumps({'text': text})}\n\n"
        thread.join()  # never leave a generation thread behind (a dangling one can crash the process on exit)
        yield "data: [DONE]\n\n"  # same end marker as the OpenAI streaming API

    return StreamingResponse(events(), media_type="text/event-stream")


if __name__ == "__main__":
    if is_smoke() or "--selftest" in sys.argv:
        from fastapi.testclient import TestClient

        with TestClient(app) as client:  # runs the lifespan, no real network
            pieces = []
            with client.stream("POST", "/generate", json={"prompt": "Say hi.", "max_new_tokens": 8}) as r:
                assert r.status_code == 200
                for line in r.iter_lines():
                    if line.startswith("data: ") and line != "data: [DONE]":
                        pieces.append(json.loads(line[6:])["text"])
            print(f"{len(pieces)} chunks streamed: {''.join(pieces)!r}")
            assert pieces
    else:
        import uvicorn

        uvicorn.run(app, host="0.0.0.0", port=8000)
