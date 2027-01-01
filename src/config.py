"""Typed configuration dataclasses and YAML serialization helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    """Frozen architecture configuration for the Llama-style decoder-only LLM."""

    vocab_size: int = 32768
    d_model: int = 1280
    n_layers: int = 24
    n_heads: int = 20
    n_kv_heads: int = 4
    head_dim: int = 64
    d_ff: int = 3840
    max_seq_len: int = 2048
    rope_theta: float = 50000.0
    rms_norm_eps: float = 1.0e-5
    bias: bool = False
    tie_word_embeddings: bool = True
    dropout: float = 0.0
    use_gradient_checkpointing: bool = False
    chunked_ce_size: int = 1024

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be > 0, got {self.vocab_size}")
        if self.d_model <= 0:
            raise ValueError(f"d_model must be > 0, got {self.d_model}")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be > 0, got {self.n_layers}")
        if self.n_heads <= 0:
            raise ValueError(f"n_heads must be > 0, got {self.n_heads}")
        if self.n_kv_heads <= 0:
            raise ValueError(f"n_kv_heads must be > 0, got {self.n_kv_heads}")
        if self.head_dim <= 0:
            raise ValueError(f"head_dim must be > 0, got {self.head_dim}")
        if self.n_heads * self.head_dim != self.d_model:
            raise ValueError(
                f"n_heads * head_dim ({self.n_heads * self.head_dim}) "
                f"must equal d_model ({self.d_model})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be > 0, got {self.d_ff}")
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be > 0, got {self.max_seq_len}")
        if self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be > 0, got {self.rope_theta}")
        if self.rms_norm_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be > 0, got {self.rms_norm_eps}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if self.chunked_ce_size < 0:
            raise ValueError(f"chunked_ce_size must be >= 0, got {self.chunked_ce_size}")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {self.head_dim}")

    def expected_param_count(self, deduplicate_tied: bool = True) -> int:
        """Compute exact analytical parameter count for validation."""
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim

        embed_params = self.vocab_size * self.d_model

        q_params = self.d_model * q_dim + (q_dim if self.bias else 0)
        k_params = self.d_model * kv_dim + (kv_dim if self.bias else 0)
        v_params = self.d_model * kv_dim + (kv_dim if self.bias else 0)
        o_params = q_dim * self.d_model + (self.d_model if self.bias else 0)
        attn_params = q_params + k_params + v_params + o_params

        gate_params = self.d_model * self.d_ff + (self.d_ff if self.bias else 0)
        up_params = self.d_model * self.d_ff + (self.d_ff if self.bias else 0)
        down_params = self.d_ff * self.d_model + (self.d_model if self.bias else 0)
        mlp_params = gate_params + up_params + down_params

        layer_norm_params = 2 * self.d_model
        per_layer_params = attn_params + mlp_params + layer_norm_params

        final_norm_params = self.d_model
        lm_head_params = (
            0 if (deduplicate_tied and self.tie_word_embeddings) else embed_params
        )

        return embed_params + self.n_layers * per_layer_params + final_norm_params + lm_head_params


@dataclass
class PretrainConfig:
    """T4-safe pretraining loop hyperparameters."""

    seq_len: int = 2048
    micro_batch_size: int = 2
    grad_accum_steps: int = 32
    learning_rate: float = 6.0e-4
    min_learning_rate: float = 6.0e-5
    warmup_steps: int = 200
    max_steps: int = 10000
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1.0e-8
    grad_clip: float = 1.0
    use_fp16: bool = True
    use_gradient_checkpointing: bool = True
    chunked_ce_size: int = 1024
    eval_interval: int = 250
    checkpoint_interval: int = 250
    checkpoint_minutes: int = 20
    seed: int = 42
    data_dir: str = "data/shards"
    output_dir: str = "checkpoints/pretrain"
    metrics_path: str = "artifacts/metrics.jsonl"


@dataclass
class SFTConfig:
    """Completion-only supervised fine-tuning hyperparameters."""

    seq_len: int = 2048
    micro_batch_size: int = 2
    grad_accum_steps: int = 16
    learning_rate: float = 2.0e-5
    min_learning_rate: float = 2.0e-6
    warmup_ratio: float = 0.05
    epochs: int = 2
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1.0e-8
    grad_clip: float = 1.0
    dropout: float = 0.05
    use_fp16: bool = True
    use_gradient_checkpointing: bool = True
    chunked_ce_size: int = 1024
    eval_interval: int = 100
    checkpoint_interval: int = 200
    seed: int = 42
    base_checkpoint: str = "checkpoints/pretrain/latest.pt"
    data_path: str = "data/sft/train.jsonl"
    output_dir: str = "checkpoints/sft"
    ignore_index: int = -100


def load_model_config(yaml_path: str | Path) -> ModelConfig:
    """Load and validate a ModelConfig from a YAML file."""
    path = Path(yaml_path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
    valid_keys = {fld.name for fld in fields(ModelConfig)}
    unknown = set(raw.keys()) - valid_keys
    if unknown:
        raise ValueError(f"Unknown ModelConfig keys in {path}: {sorted(unknown)}")
    return ModelConfig(**raw)


def save_config(cfg: Any, path: str | Path) -> Path:
    """Serialize a dataclass config (or mapping) to YAML."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(cfg) if is_dataclass(cfg) and not isinstance(cfg, type) else dict(cfg)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
    return out_path
