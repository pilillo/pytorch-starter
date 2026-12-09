# %% [markdown]
# # 07 · Mini GPT (character level)

# %%
import math
import urllib.request

import torch
import torch.nn.functional as F
from torch import nn

from pts import autocast, count_params, data_dir, get_device, is_smoke, seed_everything, smoke

seed_everything(0)
device = get_device()

# %% Data: characters -> integer ids
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
path = data_dir() / "tinyshakespeare.txt"
if is_smoke():
    text = "To be, or not to be, that is the question.\n" * 200
else:
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    text = path.read_text()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
encode = lambda s: torch.tensor([stoi[c] for c in s])
decode = lambda ids: "".join(chars[i] for i in ids)
data = encode(text)
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]
print(f"{len(text):,} chars, vocab {len(chars)}")

# %% Config
block_size = smoke(256, 32)  # context length
n_embd, n_head, n_layer = smoke(384, 64), smoke(6, 4), smoke(6, 2)
batch_size, steps, lr = smoke(64, 8), smoke(3000, 30), 1e-3


def get_batch(src):
    ix = torch.randint(len(src) - block_size - 1, (batch_size,))
    x = torch.stack([src[i : i + block_size] for i in ix])
    y = torch.stack([src[i + 1 : i + block_size + 1] for i in ix])  # shifted by one
    return x.to(device), y.to(device)


# %% Causal self-attention
class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x, manual=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        # (B, T, C) -> (B, heads, T, head_dim)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        if manual:  # the textbook formula
            att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
            mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
            att = att.masked_fill(~mask, float("-inf")).softmax(dim=-1)
            out = att @ v
        else:  # fused kernel (FlashAttention when available), same result
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(out.transpose(1, 2).reshape(B, T, C))


attn = CausalSelfAttention(64, 4)
xx = torch.randn(2, 10, 64)
assert torch.allclose(attn(xx), attn(xx, manual=True), atol=1e-5)

# %% Block and model
class Block(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_head)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # pre-norm residual
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab, d, n_head, n_layer, block_size):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab, d)
        self.pos_emb = nn.Embedding(block_size, d)
        self.blocks = nn.Sequential(*[Block(d, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying: fewer params, better results
        self.apply(self._init)  # small init -> initial loss ~ ln(vocab) (default N(0,1) embeddings give ~40)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        pos = torch.arange(idx.size(1), device=idx.device)
        x = self.blocks(self.tok_emb(idx) + self.pos_emb(pos))
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.block_size :])  # crop to context
            logits = logits[:, -1] / temperature
            if top_k:
                kth = logits.topk(min(top_k, logits.size(-1))).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(logits.softmax(-1), 1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


model = GPT(len(chars), n_embd, n_head, n_layer, block_size).to(device)
print(f"{count_params(model) / 1e6:.2f}M params")

# %% Train
opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)


@torch.no_grad()
def val_loss(n=smoke(20, 2)):
    model.eval()
    with autocast(device):
        losses = [model(*get_batch(val_data))[1].item() for _ in range(n)]
    model.train()
    return sum(losses) / n


for step in range(steps):
    x, y = get_batch(train_data)
    with autocast(device):
        _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % smoke(500, 10) == 0 or step == steps - 1:
        print(f"step {step}: train {loss.item():.3f} | val {val_loss():.3f}")

# %% Generate (full run: val loss ~1.5, output looks like Shakespeare-ish dialogue)
start = torch.tensor([[stoi["\n"]]], device=device)
print(decode(model.generate(start, smoke(500, 50), temperature=0.8, top_k=50)[0].tolist()))
