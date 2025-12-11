Creating an updated config with your specified parameters. Checking the current config structure:


[1 tool called]


Updated config with your parameters:

```yaml
model:
  name: deepseek-135m
  type: decoder-only-transformer
  vocab_size: 50257
  max_seq_len: 2048

  # ===== Transformer Dimensions =====
  hidden_size: 768         # Updated: model width (d_model)
  num_layers: 30           # transformer blocks
  num_attention_heads: 9   # attention heads
  num_kv_heads: 3          # grouped-query KV heads (for backward compat)
  head_dim: 85             # per-head dimension (768/9 ≈ 85.33, rounded to 85)
                           # Note: 9 * 85 = 765, close to 768
  intermediate_size: 1536  # MLP hidden dim (for non-MoE layers)

  # ===== Positional Embeddings =====
  rotary_embedding:
    type: rope
    rope_theta: 10000.0
    scaling: linear
    dim: 85                # Updated to match head_dim

  # ===== Attention =====
  attention_bias: false
  attention_dropout: 0.0
  multi_query_attention: false
  grouped_query_attention: true  # Will be replaced by MLHA if enabled

  # ===== MLP / Feedforward =====
  mlp:
    activation: silu      # SwiGLU uses SiLU internally
    use_bias: false

  # ===== Normalization =====
  layernorm:
    type: rms_norm
    eps: 1e-5

  # ===== Embeddings =====
  tie_word_embeddings: true
  initializer_range: 0.02

  # ===== Multi-Head Latent Attention (MLHA) =====
  mlha:
    enabled: true
    kv_comp_dim: 96       # Updated: Compressed KV dimension (hidden_size / 8 = 768/8 = 96)
    qk_rope_head_dim: 42  # Updated: RoPE head dimension (head_dim / 2 ≈ 85/2 = 42.5, rounded to 42)

  # ===== Mixture of Experts (MoE) =====
  moe:
    enabled: true
    n_shared_experts: 1           # Number of always-active shared experts
    n_routed_experts: 8           # Updated: Total number of routed experts
    num_experts_per_tok: 2        # Top-k experts selected per token
    moe_intermediate_size: 1536    # Intermediate size for each expert
    capacity_factor: 1.25          # Load balancing capacity factor

tokenizer:
  type: bpe
  vocab_size: 49152
  bos_token_id: 0
  eos_token_id: 0
  unk_token_id: 1
  pad_token_id: 2

training:
  dtype: bf16       # Use bf16 for memory efficiency (change to fp32 if needed)
  batch_size: 256   # dataset-dependent
  micro_batch_size: 1  # Reduced for 16GB VRAM
  gradient_accumulation: 64  # Increased to maintain effective batch size

  seq_length: 256  # Reduced for memory (can increase if you have more VRAM)

  optimizer:
    type: adamw
    lr: 3e-4
    betas: [0.9, 0.95]
    eps: 1e-8
    weight_decay: 0.1

  scheduler:
    type: cosine
    warmup_steps: 2000

  gradient_clipping: 1.0

checkpointing:
  save_every_steps: 1000
  keep_last: 5

logging:
  log_interval: 50

hardware:
  use_flash_attention: true
  device: auto
```

## Key changes based on your parameters:

1. `hidden_size: 768` (was 576)
2. `num_layers: 30` (unchanged)
3. `num_attention_heads: 9` (unchanged)
4. `intermediate_size: 1536` (unchanged)
5. `max_seq_len: 2048` (unchanged)
6. `kv_comp_dim: 96` (768 / 8 = 96, compression ratio 8)
7. `n_routed_experts: 8` (was already 8)
8. `n_shared_experts: 1` (unchanged)
9. `num_experts_per_tok: 2` (unchanged)

## Notes:

- `head_dim`: With `hidden_size=768` and `num_attention_heads=9`, `head_dim = 768/9 ≈ 85.33`. Set to `85` (9 × 85 = 765, close to 768). If you prefer exact division, use `head_dim: 64` and `num_attention_heads: 12` (12 × 64 = 768).
- `rotary_embedding.dim`: Updated to match `head_dim` (85).
- `qk_rope_head_dim`: Set to `head_dim / 2 ≈ 42`.

## Alternative: exact division

If you want exact division for `head_dim`:

```yaml
  hidden_size: 768
  num_attention_heads: 12   # Changed to 12 for exact division
  head_dim: 64              # 12 * 64 = 768 (exact)
  rotary_embedding:
    dim: 64
  mlha:
    qk_rope_head_dim: 32     # 64 / 2 = 32
```

Choose one:
- Option 1: Keep `num_heads=9` with `head_dim=85` (slight mismatch: 9 × 85 = 765)
- Option 2: Use `num_heads=12` with `head_dim=64` (exact: 12 × 64 = 768)

The config above uses Option 1. If you prefer Option 2, I can provide that version.