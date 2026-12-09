# %% [markdown]
# # 12c · Serve a model with FastAPI
# Run `12_save_export.py` first. Then: `uv run python 12c_serve_fastapi.py`
# and `curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{"pixels": [[0.0, ...784 values]]}'`

# %%
import sys
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from pydantic import BaseModel

from pts import is_smoke, out_dir

MODEL_PATH = out_dir("12") / "model.pt2"
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # load ONCE at startup, never per request
    state["model"] = torch.export.load(MODEL_PATH).module()
    yield
    state.clear()


app = FastAPI(lifespan=lifespan)


class PredictRequest(BaseModel):
    pixels: list[list[float]]  # batch of flattened 28x28 images


@app.get("/health")
def health():
    return {"ok": "model" in state}


@app.post("/predict")
def predict(req: PredictRequest):  # sync def -> FastAPI runs it in a thread pool
    x = torch.tensor(req.pixels, dtype=torch.float32).view(-1, 1, 28, 28)
    with torch.inference_mode():
        probs = state["model"](x).softmax(-1)
    conf, pred = probs.max(-1)
    return {"pred": pred.tolist(), "confidence": conf.tolist()}


if __name__ == "__main__":
    if not MODEL_PATH.exists():
        sys.exit("run 12_save_export.py first")
    if is_smoke() or "--selftest" in sys.argv:
        from fastapi.testclient import TestClient

        with TestClient(app) as client:  # runs the lifespan, no real network
            r = client.post("/predict", json={"pixels": [[0.0] * 784, [1.0] * 784]})
            print(r.status_code, r.json())
            assert r.status_code == 200 and len(r.json()["pred"]) == 2
    else:
        import uvicorn

        uvicorn.run(app, host="0.0.0.0", port=8000)
