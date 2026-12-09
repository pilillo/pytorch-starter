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
- **Modern LLMs swap in a few parts:** RoPE instead of learned positions, RMSNorm, SwiGLU MLP, and GQA with a KV cache. The skeleton is the same.
