# %% [markdown]
# # 12 · Save, export (torch.export / ONNX) and verify

# %%
import numpy as np
import torch
from torch import nn

from pts import out_dir

OUT = out_dir("12")


class Classifier(nn.Module):  # stands in for your trained model
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Linear(32, 10)

    def forward(self, x):
        return self.head(self.features(x).flatten(1))


model = Classifier().eval()
x = torch.randn(4, 1, 28, 28)  # example input (use batch > 1: size-1 dims get specialized)
ref = model(x)

# %% 1) state_dict: the standard checkpoint (needs the class to load)
torch.save(model.state_dict(), OUT / "model_state.pt")
m2 = Classifier()
m2.load_state_dict(torch.load(OUT / "model_state.pt"))  # weights_only=True by default

# %% 2) safetensors: no pickle, fast, memory-mapped
from safetensors.torch import load_file, save_file

save_file(model.state_dict(), OUT / "model.safetensors")
m2.load_state_dict(load_file(OUT / "model.safetensors"))
torch.testing.assert_close(m2(x), ref)

# %% 3) torch.export: a self-contained graph (no Python class needed to run it)
batch = torch.export.Dim("batch", min=1, max=1024)
ep = torch.export.export(model, (x,), dynamic_shapes={"x": {0: batch}})
print(ep.graph_module.code[:600], "...")
torch.export.save(ep, OUT / "model.pt2")

loaded = torch.export.load(OUT / "model.pt2").module()
x7 = torch.randn(7, 1, 28, 28)  # a different batch size works thanks to the dynamic dim
torch.testing.assert_close(loaded(x7), model(x7))
print("torch.export OK")

# %% 4) ONNX (via the torch.export-based exporter) + onnxruntime parity check
import onnxruntime as ort

onnx_prog = torch.onnx.export(model, (x,), dynamo=True, dynamic_shapes={"x": {0: batch}})
onnx_prog.save(str(OUT / "model.onnx"))

sess = ort.InferenceSession(str(OUT / "model.onnx"), providers=["CPUExecutionProvider"])
(onnx_out,) = sess.run(None, {sess.get_inputs()[0].name: x7.numpy()})
np.testing.assert_allclose(onnx_out, model(x7).detach().numpy(), rtol=1e-4, atol=1e-5)
print("ONNX OK ->", OUT / "model.onnx")
