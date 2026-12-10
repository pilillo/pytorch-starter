# 07 · Transformers from scratch

This is the architecture behind every LLM, in about 100 lines: a character-level GPT trained on Shakespeare. Read it once and the Hugging Face model code (ch10–11) stops being magic.

## The pieces
```
tokens (B, T) ─► token emb + pos emb ─► [Block × N] ─► LayerNorm ─► Linear ─► logits (B, T, vocab)
Block:  x = x + Attention(LN(x))      # tokens look at earlier tokens
        x = x + MLP(LN(x))            # per-token processing
```
- **Self-attention:** each token emits a query, key and value. The output is `softmax(Q·Kᵀ/√d) · V`.
  - **Causal mask:** token *t* sees only tokens ≤ *t*.
  - **Multi-head:** run *h* attentions on `d/h`-dim slices in parallel.
  - **Use `F.scaled_dot_product_attention`.** It picks FlashAttention or memory-efficient kernels automatically.
- **Pre-norm residual blocks** (`x + f(LN(x))`) keep deep stacks trainable.
- **Training objective:** next-token prediction. The targets are the inputs shifted by one, scored with `cross_entropy(logits.view(-1, V), targets.view(-1))`.
- **Generation:** feed the sequence, take the last logits, divide by the temperature, optionally keep the top-k, sample, append, repeat.

## 07b: what modern LLMs change (`07b_modern_block.py`)
The skeleton stays the same. Four parts get swapped, and generation gets a cache:
| Part | GPT-2 style (07) | Llama style (07b) | Why |
|---|---|---|---|
| Norm | `LayerNorm` | `RMSNorm` | cheaper, works as well |
| Positions | learned `pos_emb` | **RoPE**: rotate q/k by position | relative positions, longer contexts |
| MLP | `Linear → GELU → Linear` | **SwiGLU**: `down(silu(gate(x)) * up(x))` | better quality per param |
| Attention | one k/v head per q head | **GQA**: q heads share k/v heads | KV cache 4–8× smaller |

- **KV cache:** keys and values of past tokens never change, so generation stores them.
  - **Prefill** runs the whole prompt in one parallel pass. **Decode** then runs one token per step against the cache.
  - Its size, `2 · layers · kv_heads · head_dim · tokens · bytes`, is what limits how many requests a server can batch. Llama-3-8B at 8k context takes ~1 GiB per sequence.
