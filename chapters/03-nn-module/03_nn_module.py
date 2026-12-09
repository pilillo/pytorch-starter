# %% [markdown]
# # 03 · nn.Module

# %%
import torch
import torch.nn.functional as F
from torch import nn

from pts import count_params, get_device, out_dir


# %% A custom module
class MLP(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, n_layers: int = 2, p_drop: float = 0.1):
        super().__init__()
        dims = [d_in] + [d_hidden] * n_layers
        # ModuleList, not a python list -> layers get registered
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        self.head = nn.Linear(d_hidden, d_out)
        self.drop = nn.Dropout(p_drop)
        self.register_buffer("scale", torch.tensor(1.0))  # state, but no gradient

    def forward(self, x):
        for layer in self.layers:
            x = self.drop(F.gelu(layer(x)))
        return self.head(x) * self.scale


model = MLP(16, 64, 4)
print(model)
print("params:", count_params(model))

# %% The same model with nn.Sequential (fine for simple stacks)
seq = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 4))
print(seq(torch.randn(2, 16)).shape)

# %% Parameters, buffers, submodules
for name, p in model.named_parameters():
    print(f"{name:20s} {tuple(p.shape)}")
print([n for n, _ in model.named_buffers()])

# %% train() vs eval(): dropout is active only in train mode
x = torch.randn(1, 16)
model.train()
assert not torch.equal(model(x), model(x))  # dropout randomness
model.eval()
with torch.inference_mode():
    assert torch.equal(model(x), model(x))

# %% Custom init with .apply (visits every submodule)
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)


model.apply(init_weights)

# %% Freezing: e.g. train only the head
for p in model.layers.parameters():
    p.requires_grad_(False)
print("trainable:", count_params(model, trainable_only=True))
opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3)

# %% Device / dtype
device = get_device()
model.to(device)  # modules move in place
print(next(model.parameters()).device, model.scale.device)  # buffers move too

# %% Forward hooks: grab intermediate activations without editing the model
acts = {}
h = model.layers[0].register_forward_hook(lambda m, inp, out: acts.update(l0=out.detach()))
model(torch.randn(3, 16, device=device))
h.remove()
print("captured:", acts["l0"].shape)

# %% Save / load the state_dict (the standard way)
path = out_dir("03") / "mlp.pt"
torch.save(model.state_dict(), path)
fresh = MLP(16, 64, 4)
fresh.load_state_dict(torch.load(path, map_location="cpu"))  # weights_only=True by default (safe)
assert torch.equal(fresh.head.weight, model.head.weight.cpu())
print("03 OK")
