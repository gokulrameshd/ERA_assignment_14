Checking the configuration and training setup to identify memory optimizations:


[3 tools called]


Memory optimizations for a 16GB GPU:

## 1. Update `deepseek_135m.yaml` — reduce memory usage

```yaml
model:
  name: deepseek-135m
  type: decoder-only-transformer
  vocab_size: 50257
  max_seq_len: 2048

  # ===== Transformer Dimensions =====
  hidden_size: 576
  num_layers: 30
  num_attention_heads: 9
  num_kv_heads: 3
  head_dim: 64
  intermediate_size: 1536

  # ===== Positional Embeddings =====
  rotary_embedding:
    type: rope
    rope_theta: 10000.0
    scaling: linear
    dim: 64

  # ===== Attention =====
  attention_bias: false
  attention_dropout: 0.0
  multi_query_attention: false
  grouped_query_attention: true

  # ===== MLP / Feedforward =====
  mlp:
    activation: silu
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
    kv_comp_dim: 72
    qk_rope_head_dim: 32

  # ===== Mixture of Experts (MoE) - REDUCED for memory =====
  moe:
    enabled: true
    n_shared_experts: 1
    n_routed_experts: 4           # REDUCED from 8 to 4
    num_experts_per_tok: 2
    moe_intermediate_size: 1536
    capacity_factor: 1.25

tokenizer:
  type: bpe
  vocab_size: 49152
  bos_token_id: 0
  eos_token_id: 0
  unk_token_id: 1
  pad_token_id: 2

training:
  dtype: bf16       # CHANGED from fp32 to bf16 (saves ~50% memory)
  batch_size: 256
  micro_batch_size: 1  # REDUCED from 4 to 1 (critical for memory)
  gradient_accumulation: 64  # INCREASED from 16 to 64 to maintain effective batch size

  seq_length: 256  # REDUCED from 512 to 256 (saves significant memory)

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

## 2. Add gradient checkpointing to `train_and_utils.py`

Add this after model creation (around line 254):

```python
# After: model = SmolLM(cfg)
# Add gradient checkpointing to save memory
if hasattr(model, 'gradient_checkpointing_enable'):
    model.gradient_checkpointing_enable()
```

## 3. Add memory clearing in the training loop

Update the training loop in `train_and_utils.py` (around line 329-343):

```python
with autocast(enabled=(device == "cuda"), dtype=torch.bfloat16 if cfg.training.dtype == "bf16" else torch.float16):
    logits = model(xb)  # [B, S, V]
    loss = ce(logits.view(-1, logits.size(-1)), yb.view(-1))

scaler.scale(loss / grad_accum).backward()

if (step + 1) % grad_accum == 0:
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.gradient_clipping)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
    scheduler.step()
    
    # Clear cache after optimizer step
    if device == "cuda":
        torch.cuda.empty_cache()

running_loss += loss.item()
step += 1
```

## 4. Update autocast to use bf16

Check how autocast is set up. Update the import and usage:

```python
# At the top of train_and_utils.py, ensure you have:
from torch.cuda.amp import autocast, GradScaler

# In the training loop, update autocast:
dtype_map = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32
}
amp_dtype = dtype_map.get(cfg.training.dtype, torch.bfloat16)

with autocast(enabled=(device == "cuda" and cfg.training.dtype != "fp32"), dtype=amp_dtype):
    logits = model(xb)
    loss = ce(logits.view(-1, logits.size(-1)), yb.view(-1))
```

## 5. Add gradient checkpointing to model (optional)

If you want to enable gradient checkpointing in the model itself, add this to `model.py` in the `TransformerBlock`:

```python
# In TransformerBlock.forward, wrap the forward pass:
def forward(self, x, sin, cos, cache=None):
    # Use gradient checkpointing if enabled
    if self.training and getattr(self, 'gradient_checkpointing', False):
        return torch.utils.checkpoint.checkpoint(
            self._forward_impl, x, sin, cos, cache, use_reentrant=False
        )
    else:
        return self._forward_impl(x, sin, cos, cache)

def _forward_impl(self, x, sin, cos, cache=None):
    # Your existing forward logic here
    # ... rest of the code
```

## Quick fix summary

1. Change `dtype: fp32` → `dtype: bf16` in YAML
2. Change `micro_batch_size: 4` → `micro_batch_size: 1` in YAML
3. Change `seq_length: 512` → `seq_length: 256` in YAML
4. Increase `gradient_accumulation: 16` → `gradient_accumulation: 64` to maintain effective batch size
5. Optionally reduce `n_routed_experts: 8` → `n_routed_experts: 4` in YAML
6. Add `torch.cuda.empty_cache()` after optimizer steps

## Memory savings estimate

- fp32 → bf16: ~50% reduction
- micro_batch_size 4 → 1: ~75% reduction in activation memory
- seq_length 512 → 256: ~50% reduction in sequence memory
- Total: should fit comfortably in 16GB

Start with the YAML changes (dtype, micro_batch_size, seq_length) — these have the biggest impact. If memory is still tight, reduce MoE experts or add gradient checkpointing.