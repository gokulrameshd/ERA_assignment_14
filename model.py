import torch
import torch.nn as nn
import math


# ========================
# RMSNorm
# ========================
class RMSNorm(nn.Module):
    """
    RMSNorm
    Args:
        dim: dimension of the input
        eps: epsilon
    Attributes:
        eps: epsilon
        weight: weight
    Methods:
        forward: forward pass
    Returns:
        x: output
    Example:
        x = torch.randn(1, 1024, 128)
        x = RMSNorm(128, 1e-8)(x)
        print(x.shape)
    """
    def __init__(self, dim, eps=1e-8):
        super().__init__()
        self.eps = eps # epsilon
        self.weight = nn.Parameter(torch.ones(dim)) # weight

    def forward(self, x):
        norm = x.pow(2).mean(-1, keepdim=True).sqrt() # norm
        return self.weight * x / (norm + self.eps) # return the normalized x


# ========================
# Rotary Embeddings
# ========================
def apply_rope(x, sin, cos):
    """
    Apply RoPE to the input
    Args:
        x: input
        sin: sine
        cos: cosine
    Returns:
        x: output
    """
    # x: [batch, seq, heads, dim]
    dim = x.shape[-1]
    x1 = x[..., : dim // 2]
    x2 = x[..., dim // 2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class RotaryPositionEmbedding(nn.Module):
    """
    Rotary Position Embedding
    Args:
        dim: dimension of the embedding
        max_seq_len: maximum sequence length
        theta: theta
    Attributes:
        sin: sine
        cos: cosine
    Methods:
        forward: forward pass
    Returns:
        sin: sine
        cos: cosine
    Example:
        sin, cos = RotaryPositionEmbedding(dim=128, max_seq_len=1024, theta=10000.0)
        x = torch.randn(1, 1024, 128)
        sin, cos = sin(x), cos(x)
        print(sin.shape, cos.shape)
    """
    def __init__(self, dim, max_seq_len=2048, theta=10000.0):
        super().__init__()
        position = torch.arange(max_seq_len, dtype=torch.float32)[:, None]
        dim_half = dim // 2 # half of the dimension
        freq = theta ** (-torch.arange(dim_half).float() / dim_half) # frequency
        angles = position * freq # angles
        self.register_buffer("sin", angles.sin()[None, :, None, :]) # sine 
        self.register_buffer("cos", angles.cos()[None, :, None, :]) # cosine

    def forward(self, x, seq_pos):
        # crop sin/cos to match seq_len dynamically
        return self.sin[:, :seq_pos], self.cos[:, :seq_pos] # return the sine and cosine

# ========================
# Multi-Head Attention (GQA)
# ========================
class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention (GQA)
    Args:
        cfg: configuration
    Returns:
        out: output
    Attributes:
        h: number of Q heads
        kv_h: number of K/V heads (GQA)
        head_dim: head dimension
    Methods:
        forward: forward pass
    Example:
        cfg = Config()
        attn = MultiHeadAttention(cfg)
        x = torch.randn(1, 1024, 128)
        sin, cos = RotaryPositionEmbedding(dim=128, max_seq_len=1024, theta=10000.0)
        out = attn(x, sin, cos)
        print(out.shape)
    """
    def __init__(self, cfg):
        super().__init__()

        self.h = cfg.num_attention_heads       # number of Q heads
        self.kv_h = cfg.num_kv_heads           # number of K/V heads (GQA)
        self.head_dim = cfg.head_dim # head dimension

        self.q_proj = nn.Linear(cfg.hidden_size, self.h * self.head_dim, bias=False) # query projection
        self.k_proj = nn.Linear(cfg.hidden_size, self.kv_h * self.head_dim, bias=False) # key projection
        self.v_proj = nn.Linear(cfg.hidden_size, self.kv_h * self.head_dim, bias=False) # value projection

        self.out_proj = nn.Linear(self.h * self.head_dim, cfg.hidden_size, bias=False) # output projection

    def forward(self, x, sin, cos):
        B, S, _ = x.shape # batch size, sequence length, hidden size

        # Q: [B, S, h, head_dim]
        q = self.q_proj(x).view(B, S, self.h, self.head_dim) # query

        # K/V: [B, S, kv_h, head_dim]
        k = self.k_proj(x).view(B, S, self.kv_h, self.head_dim) # key
        v = self.v_proj(x).view(B, S, self.kv_h, self.head_dim) # value

        # Apply RoPE
        q = apply_rope(q, sin, cos) # apply RoPE to query
        k = apply_rope(k, sin, cos) # apply RoPE to key

        # Expand KV heads → match Q heads (GQA)
        if self.h != self.kv_h:
            k = k.repeat_interleave(self.h // self.kv_h, dim=2) # repeat key
            v = v.repeat_interleave(self.h // self.kv_h, dim=2) # repeat value

        # Move head dim before sequence:
        # q, k, v: [B, H, S, head_dim]
        q = q.permute(0, 2, 1, 3) # permute query
        k = k.permute(0, 2, 1, 3) # permute key
        v = v.permute(0, 2, 1, 3) # permute value

        # Attention scores: [B, H, S, S]
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim) # attention scores    

        # Causal mask: [1, 1, S, S]
        mask = torch.tril(torch.ones(S, S, device=x.device, dtype=torch.bool))
        mask = mask.unsqueeze(0).unsqueeze(1) # causal mask

        att = att.masked_fill(~mask, float("-inf")) # masked fill
        att = torch.softmax(att, dim=-1) # softmax

        # Context mix → [B, H, S, head_dim]
        out = torch.matmul(att, v) # context mix

        # Put sequence before heads: [B, S, H, head_dim]
        out = out.permute(0, 2, 1, 3).contiguous() # put sequence before heads

        # Flatten heads: [B, S, H*head_dim]
        out = out.view(B, S, -1) # flatten heads    
        # print("q:", q.shape)
        # print("att:", att.shape)
        # print("mask:", mask.shape)
        # print("out:", out.shape)
        return self.out_proj(out) # output projection

# ========================
# Multi-Head Latent Attention (MLHA)
# ========================
class MultiHeadLatentAttention(nn.Module):
    """
    Multi-Head Latent Attention (MLHA) - DeepSeek style
    Uses low-rank KV compression to reduce cache size
    
    Args:
        cfg: configuration
    """
    def __init__(self, cfg):
        super().__init__()
        
        self.h = cfg.num_attention_heads  # number of Q heads
        self.head_dim = cfg.head_dim
        self.kv_comp_dim = cfg.mlha.kv_comp_dim  # compressed KV dimension
        self.qk_rope_head_dim = getattr(cfg.mlha, 'qk_rope_head_dim', cfg.head_dim // 2)  # RoPE head dim
        
        # Query projection (full dimension)
        self.q_proj = nn.Linear(cfg.hidden_size, self.h * self.head_dim, bias=False)
        
        # KV compression: project to low-rank latent space
        self.kv_comp_proj = nn.Linear(cfg.hidden_size, self.kv_comp_dim, bias=False)
        
        # KV up-projection: recover full K/V from compressed latent
        self.k_up_proj = nn.Linear(self.kv_comp_dim, self.h * self.head_dim, bias=False)
        self.v_up_proj = nn.Linear(self.kv_comp_dim, self.h * self.head_dim, bias=False)
        
        # Output projection
        self.out_proj = nn.Linear(self.h * self.head_dim, cfg.hidden_size, bias=False)
        
    def forward(self, x, sin, cos, cache=None):
        """
        Forward pass with MLHA
        Args:
            x: [B, S, hidden_size]
            sin, cos: RoPE embeddings
            cache: Optional KV cache (compressed format)
        Returns:
            out: [B, S, hidden_size]
            new_cache: Updated compressed KV cache
        """
        B, S, _ = x.shape
        
        # 1. Project to compressed KV latent space
        kv_latent = self.kv_comp_proj(x)  # [B, S, kv_comp_dim]
        
        # 2. Recover full K and V from compressed latent
        k_full = self.k_up_proj(kv_latent).view(B, S, self.h, self.head_dim)  # [B, S, h, head_dim]
        v_full = self.v_up_proj(kv_latent).view(B, S, self.h, self.head_dim)  # [B, S, h, head_dim]
        
        # 3. Query projection
        q = self.q_proj(x).view(B, S, self.h, self.head_dim)  # [B, S, h, head_dim]
        
        # 4. Apply RoPE to Q and K (decoupled RoPE)
        q = apply_rope(q, sin, cos)
        k_full = apply_rope(k_full, sin, cos)
        
        # 5. Handle KV cache (store compressed latent, not full K/V)
        if cache is not None:
            # Concatenate new compressed latent to cache
            kv_cache = torch.cat([cache, kv_latent], dim=1)  # [B, S_prev+S, kv_comp_dim]
        else:
            kv_cache = kv_latent
        
        # 6. For attention computation, we need full K/V
        # Move head dim before sequence: [B, H, S, head_dim]
        q = q.permute(0, 2, 1, 3)
        k_full = k_full.permute(0, 2, 1, 3)
        v_full = v_full.permute(0, 2, 1, 3)
        
        # 7. Attention scores: [B, H, S, S]
        att = torch.matmul(q, k_full.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # 8. Causal mask
        mask = torch.tril(torch.ones(S, S, device=x.device, dtype=torch.bool))
        mask = mask.unsqueeze(0).unsqueeze(1)
        att = att.masked_fill(~mask, float("-inf"))
        att = torch.softmax(att, dim=-1)
        
        # 9. Context mix: [B, H, S, head_dim]
        out = torch.matmul(att, v_full)
        
        # 10. Reshape: [B, S, H, head_dim] -> [B, S, H*head_dim]
        out = out.permute(0, 2, 1, 3).contiguous().view(B, S, -1)
        
        return self.out_proj(out), kv_cache

# ========================
# MLP (SwiGLU)
# ========================
class MLP(nn.Module):
    """
    MLP (SwiGLU)
    Args:
        cfg: configuration
    Returns:
        out: output
    Attributes:
        fc1: first linear layer
        fc2: second linear layer
        activation: activation function
    Methods:
        forward: forward pass
    Example:
        cfg = Config()
        mlp = MLP(cfg)
        x = torch.randn(1, 1024, 128)
        out = mlp(x)
        print(out.shape)
    """

    def __init__(self, cfg):
        super().__init__()
        self.fc1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=cfg.mlp.use_bias) # first linear layer
        self.fc2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=cfg.mlp.use_bias) # second linear layer
        self.activation = nn.SiLU() # activation function

    def forward(self, x):
        return self.fc2(self.activation(self.fc1(x))) # return the output

# ========================
# MoE MLP (DeepSeek-style)
# ========================
class MoEMLP_v1(nn.Module):
    """
    Mixture of Experts MLP with Shared and Routed Experts
    Similar to DeepSeekMoE architecture
    
    Args:
        cfg: configuration with MoE parameters
    """
    def __init__(self, cfg):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.intermediate_size = cfg.intermediate_size
        
        # MoE-specific parameters
        self.n_shared_experts = cfg.moe.n_shared_experts  # e.g., 1 or 128
        self.n_routed_experts = cfg.moe.n_routed_experts  # e.g., 8 or 2048
        self.num_experts_per_tok = cfg.moe.num_experts_per_tok  # top-k, e.g., 2 or 8
        self.moe_intermediate_size = cfg.moe.moe_intermediate_size  # e.g., 1536 or 2048
        
        # Router (Gating Network)
        self.router = nn.Linear(self.hidden_size, self.n_routed_experts, bias=False)
        
        # Shared Experts (always active)
        self.shared_experts = nn.ModuleList([
            self._create_expert() for _ in range(self.n_shared_experts)
        ])
        
        # Routed Experts (dynamically selected)
        self.routed_experts = nn.ModuleList([
            self._create_expert() for _ in range(self.n_routed_experts)
        ])
        
    def _create_expert(self):
        """Create a single expert MLP (SwiGLU)"""
        return nn.Sequential(
            nn.Linear(self.hidden_size, self.moe_intermediate_size, bias=cfg.mlp.use_bias),
            nn.SiLU(),  # SwiGLU activation
            nn.Linear(self.moe_intermediate_size, self.hidden_size, bias=cfg.mlp.use_bias)
        )
    
    def forward(self, x):
        """
        Forward pass through MoE layer
        Args:
            x: [B, S, hidden_size]
        Returns:
            out: [B, S, hidden_size]
        """
        B, S, H = x.shape
        
        # 1. Shared Experts (always active)
        shared_out = torch.zeros_like(x)
        for expert in self.shared_experts:
            shared_out += expert(x)
        shared_out = shared_out / self.n_shared_experts  # Average shared experts
        
        # 2. Router scores for routed experts
        router_logits = self.router(x)  # [B, S, n_routed_experts]
        
        # 3. Top-k expert selection
        topk_logits, topk_indices = torch.topk(
            router_logits, 
            k=self.num_experts_per_tok, 
            dim=-1
        )  # [B, S, k], [B, S, k]
        
        # 4. Softmax over top-k to get weights
        router_weights = torch.softmax(topk_logits, dim=-1)  # [B, S, k]
        
        # 5. Process through selected routed experts
        routed_out = torch.zeros_like(x)
        
        # Flatten batch and sequence dimensions for easier processing
        flat_x = x.view(-1, H)  # [B*S, H]
        flat_topk_indices = topk_indices.view(-1, self.num_experts_per_tok)  # [B*S, k]
        flat_router_weights = router_weights.view(-1, self.num_experts_per_tok)  # [B*S, k]
        
        # Process each token through its selected experts
        for i in range(B * S):
            token_expert_indices = flat_topk_indices[i]  # [k]
            token_weights = flat_router_weights[i]  # [k]
            token_input = flat_x[i:i+1]  # [1, H]
            
            token_output = torch.zeros_like(token_input)
            for j, expert_idx in enumerate(token_expert_indices):
                expert_output = self.routed_experts[expert_idx](token_input)  # [1, H]
                token_output += token_weights[j] * expert_output
            
            routed_out.view(-1, H)[i] = token_output.squeeze(0)
        
        # 6. Combine shared and routed outputs
        out = shared_out + routed_out
        return out


class MoEMLP_v2(nn.Module):
    """
    Optimized MoE MLP with batched expert computation
    """
    def __init__(self, cfg):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.intermediate_size = cfg.intermediate_size
        
        self.n_shared_experts = cfg.moe.n_shared_experts
        self.n_routed_experts = cfg.moe.n_routed_experts
        self.num_experts_per_tok = cfg.moe.num_experts_per_tok
        self.moe_intermediate_size = cfg.moe.moe_intermediate_size
        
        # Router
        self.router = nn.Linear(self.hidden_size, self.n_routed_experts, bias=False)
        
        # Shared Experts
        self.shared_experts = nn.ModuleList([
            self._create_expert() for _ in range(self.n_shared_experts)
        ])
        
        # Routed Experts
        self.routed_experts = nn.ModuleList([
            self._create_expert() for _ in range(self.n_routed_experts)
        ])
        
    def _create_expert(self):
        """Create a single expert MLP (SwiGLU)"""
        return nn.Sequential(
            nn.Linear(self.hidden_size, self.moe_intermediate_size, bias=cfg.mlp.use_bias),
            nn.SiLU(),
            nn.Linear(self.moe_intermediate_size, self.hidden_size, bias=cfg.mlp.use_bias)
        )
    
    def forward(self, x):
        B, S, H = x.shape
        
        # Shared experts (always active)
        shared_out = sum(expert(x) for expert in self.shared_experts)
        shared_out = shared_out / self.n_shared_experts
        
        # Router scores
        router_logits = self.router(x)  # [B, S, n_routed_experts]
        
        # Top-k selection
        topk_logits, topk_indices = torch.topk(
            router_logits, 
            k=self.num_experts_per_tok, 
            dim=-1
        )
        router_weights = torch.softmax(topk_logits, dim=-1)  # [B, S, k]
        
        # Flatten for processing
        flat_x = x.view(-1, H)  # [B*S, H]
        flat_topk_indices = topk_indices.view(-1)  # [B*S*k]
        flat_router_weights = router_weights.view(-1)  # [B*S*k]
        
        # Create expert assignments
        batch_indices = torch.arange(B * S, device=x.device).repeat_interleave(self.num_experts_per_tok)
        
        # Gather inputs for each expert
        expert_inputs = flat_x[batch_indices]  # [B*S*k, H]
        
        # Process through experts (batched)
        expert_outputs = []
        for expert_idx in range(self.n_routed_experts):
            mask = (flat_topk_indices == expert_idx)
            if mask.any():
                expert_input = expert_inputs[mask]
                expert_output = self.routed_experts[expert_idx](expert_input)
                expert_outputs.append((mask, expert_output))
        
        # Combine expert outputs
        routed_out = torch.zeros_like(flat_x)
        for mask, expert_output in expert_outputs:
            routed_out[batch_indices[mask]] += flat_router_weights[mask].unsqueeze(-1) * expert_output
        
        routed_out = routed_out.view(B, S, H)
        
        return shared_out + routed_out

# ========================
# MoE MLP with Loss-less Load Balancing (DeepSeek-style)
# ========================
class MoEMLP(nn.Module):
    """
    DeepSeekMoE with loss-less load balancing
    Uses auxiliary-loss-free strategy for load balancing
    """
    def __init__(self, cfg):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        
        # MoE parameters
        self.n_shared_experts = cfg.moe.n_shared_experts
        self.n_routed_experts = cfg.moe.n_routed_experts
        self.num_experts_per_tok = cfg.moe.num_experts_per_tok
        self.moe_intermediate_size = cfg.moe.moe_intermediate_size
        
        # Load balancing: expert capacity factor
        self.capacity_factor = getattr(cfg.moe, 'capacity_factor', 1.25)
        
        # Router (Gating Network)
        self.router = nn.Linear(self.hidden_size, self.n_routed_experts, bias=False)
        
        # Shared Experts (always active)
        self.shared_experts = nn.ModuleList([
            self._create_expert(cfg) for _ in range(self.n_shared_experts)
        ])
        
        # Routed Experts
        self.routed_experts = nn.ModuleList([
            self._create_expert(cfg) for _ in range(self.n_routed_experts)
        ])
        
    def _create_expert(self, cfg):
        """Create a single expert MLP (SwiGLU)"""
        return nn.Sequential(
            nn.Linear(self.hidden_size, self.moe_intermediate_size, bias=cfg.mlp.use_bias),
            nn.SiLU(),
            nn.Linear(self.moe_intermediate_size, self.hidden_size, bias=cfg.mlp.use_bias)
        )
    
    def forward(self, x):
        """
        Forward pass with loss-less load balancing
        Args:
            x: [B, S, hidden_size]
        Returns:
            out: [B, S, hidden_size]
        """
        B, S, H = x.shape
        num_tokens = B * S
        
        # 1. Shared Experts (always active)
        shared_out = sum(expert(x) for expert in self.shared_experts)
        shared_out = shared_out / self.n_shared_experts
        
        # 2. Router scores
        router_logits = self.router(x)  # [B, S, n_routed_experts]
        
        # 3. Top-k expert selection
        topk_logits, topk_indices = torch.topk(
            router_logits, 
            k=self.num_experts_per_tok, 
            dim=-1
        )  # [B, S, k], [B, S, k]
        
        router_weights = torch.softmax(topk_logits, dim=-1)  # [B, S, k]
        
        # 4. Loss-less load balancing: Expert capacity limiting
        # Calculate capacity per expert
        expert_capacity = int(self.capacity_factor * num_tokens * self.num_experts_per_tok / self.n_routed_experts)
        expert_capacity = max(expert_capacity, self.num_experts_per_tok)
        
        # Flatten for processing
        flat_x = x.view(-1, H)  # [B*S, H]
        flat_topk_indices = topk_indices.view(-1)  # [B*S*k]
        flat_router_weights = router_weights.view(-1)  # [B*S*k]
        flat_router_logits = router_logits.view(-1, self.n_routed_experts)  # [B*S, n_routed_experts]
        
        # Create token indices
        token_indices = torch.arange(num_tokens, device=x.device).repeat_interleave(self.num_experts_per_tok)
        
        # 5. Load balancing: Sort by router scores and apply capacity limits
        # Sort tokens by their router scores for each expert
        routed_out = torch.zeros_like(flat_x)
        
        for expert_idx in range(self.n_routed_experts):
            # Find all tokens that selected this expert
            expert_mask = (flat_topk_indices == expert_idx)
            
            if not expert_mask.any():
                continue
            
            # Get tokens and their scores for this expert
            expert_token_indices = token_indices[expert_mask]
            expert_weights = flat_router_weights[expert_mask]
            expert_inputs = flat_x[expert_token_indices]
            
            # Sort by router score (descending) and apply capacity limit
            expert_scores = flat_router_logits[expert_token_indices, expert_idx]
            sorted_indices = torch.argsort(expert_scores, descending=True)
            
            # Apply capacity limit
            capacity = min(expert_capacity, len(sorted_indices))
            selected_indices = sorted_indices[:capacity]
            
            # Process selected tokens through expert
            if len(selected_indices) > 0:
                selected_inputs = expert_inputs[selected_indices]
                expert_output = self.routed_experts[expert_idx](selected_inputs)
                
                # Weight and accumulate outputs
                selected_weights = expert_weights[selected_indices].unsqueeze(-1)
                selected_token_indices = expert_token_indices[selected_indices]
                
                routed_out[selected_token_indices] += selected_weights * expert_output
        
        routed_out = routed_out.view(B, S, H)
        
        return shared_out + routed_out
        
# ========================
# Transformer Block
# ========================
class TransformerBlock_normal(nn.Module):
    """
    Transformer Block
    Args:
        cfg: configuration
    Returns:
        out: output
    Attributes:
        norm1: first layer normalization
        attn: multi-head attention
        norm2: second layer normalization
        mlp: MLP
    Methods:
        forward: forward pass
    Returns:
        out: output
    Example:
        cfg = Config()
        block = TransformerBlock(cfg)
        x = torch.randn(1, 1024, 128)
        sin, cos = RotaryPositionEmbedding(dim=128, max_seq_len=1024, theta=10000.0)
        out = block(x, sin, cos)
        print(out.shape)
    """
    def __init__(self, cfg):
        super().__init__()

        self.norm1 = RMSNorm(cfg.hidden_size, cfg.layernorm.eps) # first layer normalization
        self.attn = MultiHeadAttention(cfg) # multi-head attention

        self.norm2 = RMSNorm(cfg.hidden_size, cfg.layernorm.eps) # second layer normalization
        # Use MoE instead of standard MLP
        if cfg.moe.enabled:
            self.mlp = MoEMLP_v2(cfg)
        else:
            self.mlp = MLP(cfg)
            
    def forward(self, x, sin, cos):
        x = x + self.attn(self.norm1(x), sin, cos) # add the output of the multi-head attention to the input
        x = x + self.mlp(self.norm2(x)) # add the output of the MLP to the input
        return x

# ========================
# Transformer Block (DeepSeek-style)
# ========================
class TransformerBlock(nn.Module):
    """
    Transformer Block with MLHA and MoE
    """
    def __init__(self, cfg):
        super().__init__()
        
        self.norm1 = RMSNorm(cfg.hidden_size, cfg.layernorm.eps)
        
        # Use MLHA instead of GQA
        if cfg.mlha.enabled:
            self.attn = MultiHeadLatentAttention(cfg)
        else:
            self.attn = MultiHeadAttention(cfg)
        
        self.norm2 = RMSNorm(cfg.hidden_size, cfg.layernorm.eps)
        
        # Use MoE instead of standard MLP
        if cfg.moe.enabled:
            self.mlp = MoEMLP(cfg)
        else:
            self.mlp = MLP(cfg)
            
    def forward(self, x, sin, cos, cache=None):
        # Attention
        if isinstance(self.attn, MultiHeadLatentAttention):
            attn_out, kv_cache = self.attn(self.norm1(x), sin, cos, cache)
            x = x + attn_out
        else:
            x = x + self.attn(self.norm1(x), sin, cos)
            kv_cache = None
        
        # MLP/MoE
        x = x + self.mlp(self.norm2(x))
        
        return x, kv_cache

# ========================
# DeepSeek Model (converted from SmolLM)
# ========================
class SmolLM(nn.Module):
    """
    DeepSeek-style Model with MLHA and MoE
    """
    def __init__(self, config):
        super().__init__()
        cfg = config.model
        
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        
        self.rotary = RotaryPositionEmbedding(
            dim=cfg.head_dim,
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rotary_embedding.rope_theta,
        )
        
        self.layers = nn.ModuleList([
            TransformerBlock(cfg) for _ in range(cfg.num_layers)
        ])
        
        self.norm = RMSNorm(cfg.hidden_size, cfg.layernorm.eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed.weight
    
    def forward(self, idx, cache=None):
        B, S = idx.shape
        
        x = self.embed(idx)
        sin, cos = self.rotary(x, S)
        
        # Handle KV cache for MLHA
        kv_caches = []
        for i, layer in enumerate(self.layers):
            layer_cache = cache[i] if cache is not None else None
            x, kv_cache = layer(x, sin, cos, layer_cache)
            if kv_cache is not None:
                kv_caches.append(kv_cache)
        
        x = self.norm(x)
        logits = self.lm_head(x)
        
        # Return cache only if explicitly requested (inference mode)
        # During training (cache=None), return only logits
        if cache is not None:
            return logits, kv_caches if kv_caches else None
        else:
            return logits