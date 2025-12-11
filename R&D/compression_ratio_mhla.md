Checking where the compression ratio is defined in the config and model:


[3 tools called]


The compression ratio isn't stored directly; it's computed from `hidden_size` and `kv_comp_dim`.

## Where to find the compression ratio

### 1. In the config file (`deepseek_135m.yaml`)

```yaml
# Line 8
hidden_size: 768

# Line 45
mlha:
  kv_comp_dim: 96       # Compressed KV dimension (hidden_size / 8 = 768/8 = 96)
```

Compression ratio = `hidden_size / kv_comp_dim` = `768 / 96 = 8`

### 2. In the model code (`model.py`)

Around line 193-200:

```python
self.kv_comp_dim = cfg.mlha.kv_comp_dim  # compressed KV dimension

# KV compression: project to low-rank latent space
self.kv_comp_proj = nn.Linear(cfg.hidden_size, self.kv_comp_dim, bias=False)
```

The compression happens here: `hidden_size → kv_comp_dim` (768 → 96).

## How to calculate/verify the compression ratio

Add this to your notebook or script:

```python
from config_loader import SmolLMConfigLoader

cfg = SmolLMConfigLoader.load("deepseek_135m.yaml")

hidden_size = cfg.model.hidden_size
kv_comp_dim = cfg.model.mlha.kv_comp_dim

compression_ratio = hidden_size / kv_comp_dim

print(f"Hidden size: {hidden_size}")
print(f"KV compressed dimension: {kv_comp_dim}")
print(f"Compression ratio: {compression_ratio:.1f}x")
print(f"Cache size reduction: {(1 - kv_comp_dim/hidden_size) * 100:.1f}%")
```

Expected output:
```
Hidden size: 768
KV compressed dimension: 96
Compression ratio: 8.0x
Cache size reduction: 87.5%
```

## Summary

- Location: `deepseek_135m.yaml` lines 8 and 45
- Formula: `compression_ratio = hidden_size / kv_comp_dim`
- Your values: `768 / 96 = 8`
- Meaning: The KV cache is compressed to 1/8th of the original size

The compression ratio of 8 means the KV cache uses 12.5% (1/8) of the memory compared to storing full K and V matrices.