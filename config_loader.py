import yaml
from dataclasses import dataclass, field
from typing import Optional, List
import json
from dataclasses import asdict, is_dataclass

# =========================
#   MODEL CONFIG CLASSES
# =========================

@dataclass
class RotaryEmbeddingConfig:
    type: str
    rope_theta: float
    scaling: str
    dim: int


@dataclass
class MLPConfig:
    activation: str
    use_bias: bool


@dataclass
class LayerNormConfig:
    type: str
    eps: float

@dataclass
class MLHAConfig:
    enabled: bool = True
    kv_comp_dim: int = 512  # compressed KV dimension
    qk_rope_head_dim: int = 64  # RoPE head dimension

@dataclass
class MoEConfig:
    enabled: bool = True
    n_shared_experts: int = 1
    n_routed_experts: int = 8
    num_experts_per_tok: int = 2
    moe_intermediate_size: int = 1536
    capacity_factor: float = 1.25  # for load balancing

@dataclass
class ModelConfig:
    name: str
    type: str
    vocab_size: int
    max_seq_len: int

    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int

    rotary_embedding: RotaryEmbeddingConfig
    mlp: MLPConfig
    layernorm: LayerNormConfig

    attention_bias: bool
    attention_dropout: float
    multi_query_attention: bool
    grouped_query_attention: bool

    tie_word_embeddings: bool
    initializer_range: float

    mlha: MLHAConfig = field(default_factory=MLHAConfig)
    moe: MoEConfig = field(default_factory=MoEConfig)


# =========================
#   TOKENIZER CONFIG
# =========================

@dataclass
class TokenizerConfig:
    type: str
    vocab_size: int
    bos_token_id: int
    eos_token_id: int
    unk_token_id: int
    pad_token_id: int


# =========================
#   TRAINING CONFIG
# =========================

@dataclass
class OptimizerConfig:
    type: str
    lr: float
    betas: List[float]
    eps: float
    weight_decay: float


@dataclass
class SchedulerConfig:
    type: str
    warmup_steps: int


@dataclass
class TrainingConfig:
    dtype: str
    batch_size: int
    micro_batch_size: int
    gradient_accumulation: int
    seq_length: int

    optimizer: OptimizerConfig
    scheduler: SchedulerConfig
    gradient_clipping: float


# =========================
#   CHECKPOINTING AND LOGGING
# =========================

@dataclass
class CheckpointConfig:
    save_every_steps: int
    keep_last: int


@dataclass
class LoggingConfig:
    log_interval: int


@dataclass
class HardwareConfig:
    use_flash_attention: bool
    device: str


# =========================
#   TOP LEVEL CONFIG
# =========================

@dataclass
class SmolLMConfig:
    model: ModelConfig
    tokenizer: TokenizerConfig
    training: TrainingConfig
    checkpointing: CheckpointConfig
    logging: LoggingConfig
    hardware: HardwareConfig


# =========================
#   LOADER CLASS
# =========================

class SmolLMConfigLoader:
    @staticmethod
    def load(path: str) -> SmolLMConfig:
        """Load YAML config into strongly typed dataclasses."""

        with open(path, "r") as f:
            raw = yaml.safe_load(f)

        # ----- Construct inner objects -----
        # Handle MLHA config
        mlha_raw = raw["model"].get("mlha", {})
        mlha_config = MLHAConfig(
            enabled=mlha_raw.get("enabled", True),
            kv_comp_dim=mlha_raw.get("kv_comp_dim", 512),
            qk_rope_head_dim=mlha_raw.get("qk_rope_head_dim", 64)
        )

        # Handle MoE config
        moe_raw = raw["model"].get("moe", {})
        moe_config = MoEConfig(
            enabled=moe_raw.get("enabled", True),
            n_shared_experts=moe_raw.get("n_shared_experts", 1),
            n_routed_experts=moe_raw.get("n_routed_experts", 8),
            num_experts_per_tok=moe_raw.get("num_experts_per_tok", 2),
            moe_intermediate_size=moe_raw.get("moe_intermediate_size", 1536),
            capacity_factor=moe_raw.get("capacity_factor", 1.25)
        )

        model = ModelConfig(
            rotary_embedding=RotaryEmbeddingConfig(**raw["model"]["rotary_embedding"]),
            mlp=MLPConfig(**raw["model"]["mlp"]),
            layernorm=LayerNormConfig(
                type=raw["model"]["layernorm"]["type"],
                eps=float(raw["model"]["layernorm"]["eps"])  # Ensure float conversion
            ),
            mlha=mlha_config,
            moe=moe_config,
            **{k: v for k, v in raw["model"].items()
               if k not in ["rotary_embedding", "mlp", "layernorm", "mlha", "moe"]}
        )

        tokenizer = TokenizerConfig(**raw["tokenizer"])

        # Fix: Ensure optimizer config values are properly typed (YAML may parse scientific notation as strings)
        optimizer_raw = raw["training"]["optimizer"].copy()
        optimizer_raw["lr"] = float(optimizer_raw["lr"])
        optimizer_raw["eps"] = float(optimizer_raw["eps"])
        optimizer_raw["weight_decay"] = float(optimizer_raw["weight_decay"])
        optimizer_raw["betas"] = [float(b) for b in optimizer_raw["betas"]]
        
        training = TrainingConfig(
            optimizer=OptimizerConfig(**optimizer_raw),
            scheduler=SchedulerConfig(**raw["training"]["scheduler"]),
            **{k: v for k, v in raw["training"].items()
               if k not in ["optimizer", "scheduler"]}
        )

        checkpointing = CheckpointConfig(**raw["checkpointing"])
        logging = LoggingConfig(**raw["logging"])
        hardware = HardwareConfig(**raw["hardware"])

        # Final combined config
        return SmolLMConfig(
            model=model,
            tokenizer=tokenizer,
            training=training,
            checkpointing=checkpointing,
            logging=logging,
            hardware=hardware
        )

def config_to_hf_json(config, path: str):
    """
    Convert our nested dataclass config to HuggingFace-compatible config.json.

    cfg = SmolLMConfigLoader.load("smollm_135m.yaml")
    config_to_hf_json(cfg, "config.json")
    """

    def convert(obj):
        if is_dataclass(obj):
            return {k: convert(v) for k, v in asdict(obj).items()}
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(x) for x in obj]
        else:
            return obj

    hf_config = {
        "model_type": "llama",
        "vocab_size": config.model.vocab_size,
        "hidden_size": config.model.hidden_size,
        "num_hidden_layers": config.model.num_layers,
        "num_attention_heads": config.model.num_attention_heads,
        "num_key_value_heads": config.model.num_kv_heads,
        "intermediate_size": config.model.intermediate_size,
        "max_position_embeddings": config.model.max_seq_len,
        "hidden_act": config.model.mlp.activation,
        "rms_norm_eps": config.model.layernorm.eps,
        "rope_theta": config.model.rotary_embedding.rope_theta,
        "tie_word_embeddings": config.model.tie_word_embeddings,
    }

    with open(path, "w") as f:
        json.dump(hf_config, f, indent=2)

    print(f"[OK] HuggingFace config exported → {path}")




# =========================
#   USAGE EXAMPLE
# =========================

if __name__ == "__main__":
    # from config_loader import SmolLMConfigLoader

    # Load the DeepSeek config
    config = SmolLMConfigLoader.load("deepseek_135m.yaml")

    # Access MLHA settings
    print(f"MLHA enabled: {config.model.mlha.enabled}")
    print(f"KV compression dim: {config.model.mlha.kv_comp_dim}")

    # Access MoE settings
    print(f"MoE enabled: {config.model.moe.enabled}")
    print(f"Shared experts: {config.model.moe.n_shared_experts}")
    print(f"Routed experts: {config.model.moe.n_routed_experts}")
