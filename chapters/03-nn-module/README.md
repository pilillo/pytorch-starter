# 03 · nn.Module

`nn.Module` is a container that tracks **parameters**, **buffers** and **submodules**. It's how you build every model.

## Key ideas
- **Defining a model:** subclass `nn.Module`, create layers in `__init__`, write the computation in `forward`. Call `model(x)`, not `model.forward(x)`, so hooks run.
- **Parameter tracking:**
  - Anything assigned as `self.x = nn.Something(...)` or `nn.Parameter(...)` is tracked automatically.
  - A plain Python `list`/`dict` of layers is **not** tracked: use `nn.ModuleList` / `nn.ModuleDict`.
- **Buffers** (`register_buffer`) are state without gradients, such as BatchNorm running stats or masks. They move with `.to()` and are saved in `state_dict`.
- **`model.train()` vs `model.eval()`** switch Dropout and BatchNorm behavior. They do **not** turn off gradients: combine `eval()` with `torch.inference_mode()`.
- **Saving:** `state_dict()` is an `OrderedDict` of name → tensor. Save that, not the pickled model.
- **`.to(device)`** on a module moves it in place. Tensors are different: `t.to(...)` returns a new tensor.
- **Inspecting:** `named_parameters()`, `named_modules()` and `model.apply(fn)` (e.g. for custom init).
- **Freezing:** set `p.requires_grad_(False)` on those params, then pass only trainable params to the optimizer.
- **Two APIs:** `torch.nn.functional` (`F`) has the stateless versions (`F.relu`, `F.cross_entropy`, …). Layers with weights live in `nn`.

## Layers you'll use 90% of the time
`Linear, Conv2d, Embedding, LayerNorm, BatchNorm2d, Dropout, ReLU/GELU/SiLU, MultiheadAttention, Sequential, ModuleList`
