Here is the updated config with Option 2 (exact division):

```yaml
model:
  name: deepseek-135m
  type: decoder-only-transformer
  vocab_size: 50257
  max_seq_len: 2048

  # ===== Transformer Dimensions =====
  hidden_size: 768         # model width (d_model)
  num_layers: 30           # transformer blocks
  num_attention_heads: 12   # attention heads (12 * 64 = 768, exact division)
  num_kv_heads: 4          # grouped-query KV heads (12/3 = 4, maintains GQA ratio)
  head_dim: 64             # per-head dimension (12 * 64 = 768, exact)
  intermediate_size: 1536  # MLP hidden dim (for non-MoE layers)

  # ===== Positional Embeddings =====
  rotary_embedding:
    type: rope
    rope_theta: 10000.0
    scaling: linear
    dim: 64                 # matches head_dim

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
    kv_comp_dim: 96       # Compressed KV dimension (hidden_size / 8 = 768/8 = 96)
    qk_rope_head_dim: 32  # RoPE head dimension (head_dim / 2 = 64/2 = 32)

  # ===== Mixture of Experts (MoE) =====
  moe:
    enabled: true
    n_shared_experts: 1           # Number of always-active shared experts
    n_routed_experts: 8           # Total number of routed experts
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

## Summary of Option 2 Configuration:

- `hidden_size: 768`
- `num_attention_heads: 12` (12 × 64 = 768)
- `head_dim: 64`
- `num_kv_heads: 4` (GQA ratio 3:1, 12/3 = 4)
- `num_layers: 30`
- `intermediate_size: 1536`
- `max_seq_len: 2048`
- `kv_comp_dim: 96` (compression ratio 8: 768/8 = 96)
- `n_routed_experts: 8`
- `n_shared_experts: 1`
- `num_experts_per_tok: 2`

All dimensions divide evenly. Save this as `deepseek_135m.yaml` and use it for training.