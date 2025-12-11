## Key Configuration Parameters Explained:

### MLHA Settings:
* kv_comp_dim: Compressed KV dimension. For 135M model: hidden_size / 8 = 72. For larger models: 512 or higher.
* qk_rope_head_dim: RoPE head dimension, typically head_dim / 2.

### MoE Settings:
* n_shared_experts: Always-active experts (1 for small, 128 for large).
* n_routed_experts: Total routed experts (8 for small, 2048 for large).
* num_experts_per_tok: Top-k selection (2 for small, 8 for large).
* moe_intermediate_size: Expert MLP size (can match intermediate_size).
* capacity_factor: Load balancing factor (1.25 is typical).
