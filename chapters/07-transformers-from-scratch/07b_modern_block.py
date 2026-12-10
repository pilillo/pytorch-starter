# %% [markdown]
# # 07b · A modern (Llama-style) decoder, plus a KV cache
# Same skeleton as 07, four parts swapped: **RMSNorm, RoPE, SwiGLU, GQA**. Then a **KV cache** for fast generation.
# Weights are random: the point is the mechanics, and the asserts check them.
# After this, `transformers/models/llama/modeling_llama.py` reads like a longer version of this file.

# %%
import torch
import torch.nn.functional as F
from torch import nn

from pts import Timer, count_params, get_device, seed_everything, smoke

seed_everything(0)
device = get_device()


# %% RMSNorm: LayerNorm without mean-centering and bias. Cheaper, works as well.
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps, self.weight = eps, nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


x = torch.randn(2, 5, 64)
assert torch.allclose(RMSNorm(64)(x), nn.RMSNorm(64, eps=1e-6)(x), atol=1e-6)  # built in since torch 2.4


# %% RoPE: rotate q and k by a position-dependent angle, so q·k depends only on the *relative* offset.
# No learned position embedding, and it extrapolates better to longer contexts.
def rope_cache(T, head_dim, base=10_000.0):
    inv_freq = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)  # (hd/2,): fast -> slow rotations
    angles = torch.outer(torch.arange(T).float(), inv_freq)  # (T, hd/2)
    angles = torch.cat([angles, angles], dim=-1)  # (T, hd)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):  # x: (B, H, T, hd), cos/sin: (T, hd)
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin  # the "rotate half" form HF Llama uses


cos, sin = rope_cache(16, 8)
q, k = torch.randn(8), torch.randn(8)
Q = apply_rope(q.expand(1, 1, 16, 8), cos, sin)[0, 0]  # the same q placed at positions 0..15
K = apply_rope(k.expand(1, 1, 16, 8), cos, sin)[0, 0]
assert torch.allclose(Q[5] @ K[3], Q[9] @ K[7], atol=1e-5)  # same offset (2) -> same score


# %% SwiGLU MLP: a gated MLP. Hidden size ~8/3·d keeps the param count equal to a 4·d GELU MLP.
class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


# %% KV cache: during generation, keys/values of past tokens never change, so store them instead of recomputing.
class KVCache:
    """One per layer. Real servers preallocate it (static cache) or page it (vLLM); concatenating is the idea."""

    def __init__(self):
        self.k = self.v = None

    def update(self, k, v):  # (B, kv_heads, T_new, hd) -> everything seen so far
        if self.k is not None:
            k, v = torch.cat([self.k, k], dim=2), torch.cat([self.v, v], dim=2)
        self.k, self.v = k, v
        return k, v

    def __len__(self):
        return 0 if self.k is None else self.k.size(2)


# %% Attention with GQA (grouped-query attention): n_head query heads share n_kv_head key/value heads.
# Quality ~ full multi-head, but the KV cache is n_head/n_kv_head times smaller.
class Attention(nn.Module):
    def __init__(self, d, n_head, n_kv_head):
        super().__init__()
        self.h, self.kvh, self.hd = n_head, n_kv_head, d // n_head
        self.q = nn.Linear(d, n_head * self.hd, bias=False)
        self.kv = nn.Linear(d, 2 * n_kv_head * self.hd, bias=False)
        self.o = nn.Linear(n_head * self.hd, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.hd).transpose(1, 2)  # (B, h, T, hd)
        k, v = self.kv(x).view(B, T, 2, self.kvh, self.hd).permute(2, 0, 3, 1, 4)  # 2 x (B, kvh, T, hd)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)  # rotate BEFORE caching
        if cache is not None:
            assert T == 1 or len(cache) == 0, "prefill into an empty cache, then decode one token at a time"
            k, v = cache.update(k, v)
        # each group of h/kvh query heads reads the same k/v head (SDPA can also do this: enable_gqa=True)
        k, v = (t.repeat_interleave(self.h // self.kvh, dim=1) for t in (k, v))
        # prefill (T > 1): causal mask. Decode (T == 1): the new token may see everything in the cache.
        out = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1)
        return self.o(out.transpose(1, 2).reshape(B, T, -1))


# %% Block and model: pre-norm residuals, exactly as in 07
class Block(nn.Module):
    def __init__(self, d, n_head, n_kv_head):
        super().__init__()
        self.norm1, self.attn = RMSNorm(d), Attention(d, n_head, n_kv_head)
        self.norm2, self.mlp = RMSNorm(d), SwiGLU(d, int(8 * d / 3))

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.norm1(x), cos, sin, cache)
        return x + self.mlp(self.norm2(x))


class Llama(nn.Module):
    def __init__(self, vocab, d, n_head, n_kv_head, n_layer, max_len):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)  # no position embedding: RoPE handles positions inside attention
        self.blocks = nn.ModuleList(Block(d, n_head, n_kv_head) for _ in range(n_layer))
        self.norm, self.head = RMSNorm(d), nn.Linear(d, vocab, bias=False)
        cos, sin = rope_cache(max_len, d // n_head)
        self.register_buffer("cos", cos, persistent=False)  # moves with .to(), not saved in state_dict
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, idx, caches=None):
        start, T = (0 if caches is None else len(caches[0])), idx.size(1)
        cos, sin = self.cos[start : start + T], self.sin[start : start + T]  # rotations for these positions
        x = self.emb(idx)
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, None if caches is None else caches[i])
        return self.head(self.norm(x))


V, P, N = 256, smoke(64, 8), smoke(256, 16)  # vocab, prompt length, tokens to generate
model = Llama(V, d=smoke(512, 64), n_head=smoke(8, 4), n_kv_head=2, n_layer=smoke(8, 2), max_len=P + N).to(device)
model.eval()
print(f"{count_params(model) / 1e6:.1f}M params")

# %% The cache is exact: prefill + one-token decode steps give the same logits as a full forward pass
seq = torch.randint(0, V, (1, P + 8), device=device)
with torch.inference_mode():
    full = model(seq)  # (1, T, V)
    caches = [KVCache() for _ in model.blocks]
    steps = [model(seq[:, :P], caches)[:, -1]]  # prefill: the whole prompt in one parallel pass
    steps += [model(seq[:, t : t + 1], caches)[:, -1] for t in range(P, seq.size(1))]  # decode
assert torch.allclose(torch.stack(steps, 1), full[:, P - 1 :], atol=1e-3)
print("KV cache matches the full forward pass")


# %% Generation with and without the cache
@torch.inference_mode()
def generate(model, idx, n, use_cache):
    if not use_cache:  # every step re-runs the WHOLE sequence: O(T^2) work in total
        for _ in range(n):
            nxt = model(idx)[:, -1].argmax(-1, keepdim=True)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
    caches = [KVCache() for _ in model.blocks]
    logits = model(idx, caches)  # prefill
    for _ in range(n):  # decode: ONE token per step, attending to the cache
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
        logits = model(nxt, caches)
    return idx


prompt = torch.randint(0, V, (1, P), device=device)
generate(model, prompt, 2, use_cache=True)  # warm-up (first GPU calls pay init cost)
for use_cache in (False, True):
    with Timer(f"generate {N} tokens, cache={use_cache}"):
        generate(model, prompt, N, use_cache)


# %% [markdown]
# ## How big does the cache get? (the number that limits LLM serving)
# bytes = 2 (k and v) · layers · kv_heads · head_dim · tokens · bytes_per_value, per sequence.

# %%
def kv_cache_gib(layers, kv_heads, head_dim, tokens, batch=1, bytes_per=2):
    return 2 * layers * kv_heads * head_dim * tokens * batch * bytes_per / 2**30


# Llama-3-8B: 32 layers, 32 query heads, 8 KV heads, head_dim 128, bf16
print(f"Llama-3-8B, 8k context: {kv_cache_gib(32, 8, 128, 8192):.1f} GiB per sequence with GQA "
      f"vs {kv_cache_gib(32, 32, 128, 8192):.1f} GiB without; the weights themselves are ~15 GiB")
print("07b OK")
