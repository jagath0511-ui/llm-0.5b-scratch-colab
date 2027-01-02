"""Stage 4: T4-Safe Pretraining Loop, Atomic Checkpointing & Resume.

Implements PLAN.md Section 8:
- Strict Turing sm_75 precision guard (fp16 + GradScaler only; bf16 forbidden)
- bitsandbytes AdamW8bit on CUDA (clean fallback to torch.optim.AdamW on CPU)
- Weight-decay exclusion for 1D norms/biases and embeddings (tied weights deduped)
- Cosine LR schedule with linear warmup
- Atomic checkpointing (.tmp -> fsync -> os.replace) with optional Drive sync
  and rolling cleanup (max 2 full states + lightweight fp16 snapshots)
- JSONL metrics logging, per-domain validation eval, NaN/GradScaler health checks,
  and >3x moving-average loss spike rollback
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time
from collections import deque
from dataclasses import asdict, dataclass, fields, is_dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import yaml

from src.config import ModelConfig, PretrainConfig, load_model_config
from src.data import ShardDataset
from src.model import LlamaForCausalLM, count_params


# ---------------------------------------------------------------------------
# Configuration & Hardware Precision Guard
# ---------------------------------------------------------------------------

@dataclass
class PretrainSettings:
    """Extended T4-safe pretraining settings loaded from configs/pretrain_t4.yaml."""

    model_config: str = "configs/model_0.5b.yaml"
    tokenizer_path: str = "artifacts/tokenizer/tokenizer.json"
    data_dir: str = "data/shards"
    val_data_dir: str = "data/val_shards"
    output_dir: str = "checkpoints/pretrain"
    drive_checkpoint_dir: str | None = None
    metrics_path: str = "artifacts/metrics.jsonl"

    precision: str = "fp16"
    use_fp16: bool = True
    use_bf16: bool = False
    use_grad_scaler: bool = True

    optimizer: str = "adamw8bit"
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1.0e-8
    peak_lr: float = 6.0e-4
    min_lr: float = 6.0e-5
    weight_decay: float = 0.1
    grad_clip: float = 1.0

    seq_len: int = 2048
    micro_batch_size: int = 2
    grad_accum_steps: int = 32
    warmup_steps: int = 200
    max_steps: int = 10000

    use_gradient_checkpointing: bool = True
    compile_backbone: bool = False
    chunked_ce_size: int = 1024
    max_vram_gib: float = 13.5

    eval_interval: int = 250
    max_eval_batches: int = 10
    spike_factor: float = 3.0
    spike_window: int = 20
    scaler_collapse_threshold: float = 1.0
    scaler_collapse_patience: int = 5

    checkpoint_interval: int = 250
    checkpoint_minutes: int = 20
    max_full_checkpoints: int = 2
    save_fp16_snapshot: bool = True
    milestone_steps: tuple[int, ...] = ()

    seed: int = 42
    perm_seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_pretrain_settings(yaml_path: str | Path) -> PretrainSettings:
    """Load PretrainSettings from a YAML file, ignoring preset sub-mappings."""
    path = Path(yaml_path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")

    valid_keys = {f.name for f in fields(PretrainSettings)}
    kwargs: dict[str, Any] = {}
    for key, val in raw.items():
        if key in ("smoke_100", "phase_2_cooldown"):
            continue
        if key == "learning_rate" and "peak_lr" not in raw:
            kwargs["peak_lr"] = float(val)
        elif key == "min_learning_rate" and "min_lr" not in raw:
            kwargs["min_lr"] = float(val)
        elif key == "milestone_steps":
            if val is None:
                kwargs["milestone_steps"] = ()
            elif isinstance(val, (list, tuple)):
                kwargs["milestone_steps"] = tuple(sorted({int(s) for s in val}))
            else:
                raise ValueError(f"Expected list/tuple for milestone_steps, got {type(val).__name__}")
        elif key in valid_keys:
            kwargs[key] = val

    settings = PretrainSettings(**kwargs)
    if settings.precision.lower() == "bf16" or settings.use_bf16:
        raise AssertionError("bf16 is forbidden by T4 pretraining policy; use fp16 + GradScaler.")
    return settings


def assert_no_bf16_on_turing(device: torch.device, use_bf16: bool = False) -> None:
    """Explicitly assert that bf16 is NEVER enabled on Turing sm_75 GPUs."""
    if device.type == "cuda":
        major, minor = torch.cuda.get_device_capability(device)
        if (major, minor) == (7, 5):
            assert not use_bf16, (
                "CRITICAL: bf16 MUST NEVER be enabled on Turing sm_75 (NVIDIA T4). "
                "Use fp16 autocast + GradScaler instead."
            )
    if use_bf16:
        raise AssertionError("bf16 is disallowed in Stage 4 pretraining; use fp16 + GradScaler.")


def resolve_device(device_str: str = "auto") -> torch.device:
    """Resolve 'auto', 'cuda', or 'cpu' into a torch.device."""
    norm = device_str.lower().strip()
    if norm == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(norm)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")
    return device


def seed_everything(seed: int) -> None:
    """Set Python, NumPy, PyTorch, and CUDA RNG seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_file_sha256(path: str | Path | None) -> str:
    """Compute SHA-256 hex digest of a file if it exists, else return empty string."""
    if path is None:
        return ""
    p = Path(path)
    if not p.is_file():
        return ""
    digest = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Config Extraction Helper
# ---------------------------------------------------------------------------

def _cfg_get(cfg: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(cfg, Mapping) and name in cfg:
            return cfg[name]
        if hasattr(cfg, name):
            return getattr(cfg, name)
    return default


def _cfg_to_dict(cfg: Any) -> dict[str, Any]:
    if cfg is None:
        return {}
    if isinstance(cfg, Mapping):
        return dict(cfg)
    if is_dataclass(cfg) and not isinstance(cfg, type):
        return asdict(cfg)
    return {}


# ---------------------------------------------------------------------------
# Optimizer & Learning Rate Schedule
# ---------------------------------------------------------------------------

def build_optimizer(
    model: nn.Module,
    cfg: PretrainSettings | PretrainConfig | Mapping[str, Any],
) -> torch.optim.Optimizer:
    """Build AdamW8bit (CUDA) or AdamW (CPU) excluding 1D norms/biases & embeddings from WD.

    Tied parameters (e.g., embed_tokens.weight and lm_head.weight) are deduplicated
    by both object identity and storage pointer so they are only registered once.
    """
    lr = float(_cfg_get(cfg, "peak_lr", "learning_rate", default=6.0e-4))
    weight_decay = float(_cfg_get(cfg, "weight_decay", default=0.1))
    beta1 = float(_cfg_get(cfg, "beta1", default=0.9))
    beta2 = float(_cfg_get(cfg, "beta2", default=0.95))
    eps = float(_cfg_get(cfg, "eps", default=1.0e-8))

    # Collect parameter IDs / pointers belonging to embeddings or normalization modules
    no_decay_ids: set[int] = set()
    no_decay_ptrs: set[tuple[str, int]] = set()
    for module in model.modules():
        if isinstance(module, nn.Embedding):
            for p in module.parameters(recurse=False):
                no_decay_ids.add(id(p))
                if p.device.type != "meta" and p.data_ptr() != 0:
                    no_decay_ptrs.add((str(p.device), p.data_ptr()))

    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    seen_ids: set[int] = set()
    seen_ptrs: set[tuple[str, int]] = set()
    has_cuda = False

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen_ids:
            continue
        ptr_key: tuple[str, int] | None = None
        if param.device.type != "meta" and param.data_ptr() != 0:
            ptr_key = (str(param.device), param.data_ptr())
            if ptr_key in seen_ptrs:
                seen_ids.add(pid)
                continue

        seen_ids.add(pid)
        if ptr_key is not None:
            seen_ptrs.add(ptr_key)

        if param.is_cuda:
            has_cuda = True

        is_embedding = (
            pid in no_decay_ids
            or (ptr_key is not None and ptr_key in no_decay_ptrs)
            or "embed_tokens" in name
        )
        is_1d_or_norm = param.ndim < 2 or "layernorm" in name or name.endswith(".norm.weight")

        if is_embedding or is_1d_or_norm:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    if has_cuda:
        import bitsandbytes as bnb  # type: ignore[import-not-found]

        return bnb.optim.AdamW8bit(
            param_groups,
            lr=lr,
            betas=(beta1, beta2),
            eps=eps,
        )

    return torch.optim.AdamW(
        param_groups,
        lr=lr,
        betas=(beta1, beta2),
        eps=eps,
    )


def get_cosine_lr(
    step: int,
    warmup_steps: int,
    total_steps: int,
    peak_lr: float,
    min_lr: float,
) -> float:
    """Compute learning rate with linear warmup followed by cosine decay.

    Schedule (0-indexed ``step``):
    - ``step <= 0`` and ``warmup_steps > 0`` -> ``0.0``
    - ``0 < step < warmup_steps`` -> linear ramp to ``peak_lr``
    - ``step == warmup_steps`` -> ``peak_lr``
    - ``warmup_steps < step < total_steps`` -> cosine decay from ``peak_lr`` to ``min_lr``
    - ``step >= total_steps`` -> ``min_lr``
    """
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    if total_steps <= 0:
        raise ValueError(f"total_steps must be > 0, got {total_steps}")
    if min_lr > peak_lr:
        raise ValueError(f"min_lr ({min_lr}) cannot exceed peak_lr ({peak_lr})")

    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * (float(step) / float(warmup_steps))
    if step >= total_steps:
        return float(min_lr)
    decay_steps = total_steps - warmup_steps
    if decay_steps <= 0:
        return float(min_lr)

    progress = float(step - warmup_steps) / float(decay_steps)
    progress = max(0.0, min(1.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr + cosine * (peak_lr - min_lr))


def _set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


# ---------------------------------------------------------------------------
# RNG State Capture / Restore & Atomic Checkpointing
# ---------------------------------------------------------------------------

def capture_rng_states() -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and CUDA RNG states."""
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return states


def restore_rng_states(rng_states: Mapping[str, Any] | None) -> None:
    """Restore RNG states captured by :func:`capture_rng_states`."""
    if not rng_states:
        return
    if rng_states.get("python") is not None:
        random.setstate(rng_states["python"])
    if rng_states.get("numpy") is not None:
        np.random.set_state(rng_states["numpy"])
    if rng_states.get("torch") is not None:
        torch_state = rng_states["torch"]
        if isinstance(torch_state, torch.Tensor):
            torch_state = torch_state.to(device="cpu", dtype=torch.uint8)
        torch.set_rng_state(torch_state)
    cuda_states = rng_states.get("cuda")
    if cuda_states is not None and torch.cuda.is_available():
        cpu_states = [
            s.to(device="cpu", dtype=torch.uint8) if isinstance(s, torch.Tensor) else s
            for s in cuda_states
        ]
        torch.cuda.set_rng_state_all(cpu_states)


def _atomic_torch_save(payload: Any, path: Path) -> Path:
    """Atomically write a PyTorch checkpoint via .tmp -> fsync -> os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)
    return path


def _atomic_copy(src: Path, dst: Path) -> Path:
    """Atomically copy a file via .tmp -> fsync -> os.replace."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(dst.name + ".tmp")
    with src.open("rb") as f_src, tmp_path.open("wb") as f_dst:
        shutil.copyfileobj(f_src, f_dst, length=8 * 1024 * 1024)
        f_dst.flush()
        os.fsync(f_dst.fileno())
    os.replace(tmp_path, dst)
    return dst


def _prune_matching_checkpoints(directory: Path, pattern: str, keep: int) -> list[Path]:
    """Delete oldest checkpoints matching pattern beyond ``keep``."""
    if keep < 0 or not directory.is_dir():
        return []
    matches = sorted(directory.glob(pattern), key=lambda p: p.stat().st_mtime)
    removed: list[Path] = []
    if len(matches) > keep:
        for old_path in matches[: len(matches) - keep]:
            try:
                old_path.unlink()
                removed.append(old_path)
            except OSError:
                pass
    return removed


def save_fp16_snapshot(
    model: nn.Module,
    path: str | Path,
    *,
    step: int,
    tokens_seen: int,
    val_loss: float | None = None,
    tokenizer_sha256: str = "",
) -> Path:
    """Save lightweight fp16-only model weights atomically (~1 GB for 490M params)."""
    target = Path(path)
    fp16_state = {
        k: v.detach().to(device="cpu", dtype=torch.float16) if v.is_floating_point() else v.detach().cpu()
        for k, v in model.state_dict().items()
    }
    payload = {
        "format": "fp16_snapshot",
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "val_loss": float(val_loss) if val_loss is not None else None,
        "tokenizer_sha256": tokenizer_sha256,
        "model": fp16_state,
    }
    return _atomic_torch_save(payload, target)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None = None,
    *,
    step: int = 0,
    tokens_seen: int = 0,
    best_val_loss: float = float("inf"),
    lr: float = 0.0,
    lr_scale: float = 1.0,
    data_cursor: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    tokenizer_sha256: str = "",
    data_manifest_sha256: str = "",
    metrics_path: str | Path | None = None,
    rng_states: Mapping[str, Any] | None = None,
    drive_dir: str | Path | None = None,
    max_full_checkpoints: int | None = 2,
    save_fp16: bool = False,
) -> Path:
    """Save a complete resumable training checkpoint atomically.

    Stores: model, optimizer, scaler, step, tokens_seen, best_val_loss, lr,
    lr_scale, data_cursor, rng_states, config, tokenizer_sha256, and
    data_manifest_sha256.
    """
    target = Path(path)
    cursor = dict(data_cursor) if data_cursor is not None else {
        "shard_idx": 0,
        "token_offset": 0,
        "epoch": 0,
        "perm_seed": 42,
    }
    payload: dict[str, Any] = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "best_val_loss": float(best_val_loss),
        "lr": float(lr),
        "lr_scale": float(lr_scale),
        "data_cursor": cursor,
        "rng_states": dict(rng_states) if rng_states is not None else capture_rng_states(),
        "config": dict(config) if config is not None else {},
        "tokenizer_sha256": str(tokenizer_sha256),
        "data_manifest_sha256": str(data_manifest_sha256),
    }
    _atomic_torch_save(payload, target)

    if max_full_checkpoints is not None:
        _prune_matching_checkpoints(target.parent, "ckpt_step_*.pt", keep=max_full_checkpoints)

    if save_fp16:
        snap_path = target.parent / f"snapshot_fp16_step_{int(step):06d}.pt"
        save_fp16_snapshot(
            model,
            snap_path,
            step=step,
            tokens_seen=tokens_seen,
            val_loss=best_val_loss if math.isfinite(best_val_loss) else None,
            tokenizer_sha256=tokenizer_sha256,
        )

    if drive_dir is not None:
        drive_path = Path(drive_dir)
        if drive_path.exists():
            dst = drive_path / target.name
            _atomic_copy(target, dst)
            if max_full_checkpoints is not None:
                _prune_matching_checkpoints(drive_path, "ckpt_step_*.pt", keep=max_full_checkpoints)
            if save_fp16:
                snap_src = target.parent / f"snapshot_fp16_step_{int(step):06d}.pt"
                if snap_src.is_file():
                    _atomic_copy(snap_src, drive_path / snap_src.name)
            if metrics_path is not None:
                mp = Path(metrics_path)
                if mp.is_file():
                    _atomic_copy(mp, drive_path / mp.name)

    return target


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    *,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Load a resumable checkpoint and restore model, optimizer, scaler, and RNG states."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt: dict[str, Any] = torch.load(
        ckpt_path,
        map_location=map_location,
        weights_only=False,
    )
    model.load_state_dict(ckpt["model"])
    if hasattr(model, "tie_weights") and getattr(getattr(model, "cfg", None), "tie_word_embeddings", False):
        model.tie_weights()

    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])

    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])

    if restore_rng and ckpt.get("rng_states") is not None:
        restore_rng_states(ckpt["rng_states"])

    return ckpt


# ---------------------------------------------------------------------------
# Deterministic Cursor Batch Sampler
# ---------------------------------------------------------------------------

def _locate_shard_idx(dataset: ShardDataset, token_offset: int) -> int:
    offsets = getattr(dataset, "_offsets", None)
    if not offsets or len(offsets) < 2:
        return 0
    for idx in range(len(offsets) - 1):
        if offsets[idx] <= token_offset < offsets[idx + 1]:
            return idx
    return max(0, len(offsets) - 2)


@lru_cache(maxsize=2)
def _block_order(n: int, seed: int, epoch: int) -> np.ndarray:
    return np.random.default_rng([seed, epoch]).permutation(n)


def _block_start(pos: int, total: int, seq_len: int, seed: int) -> int:
    n = max(1, (total - 1) // seq_len)
    epoch, i = divmod(pos, n)
    return int(_block_order(n, seed, epoch)[i]) * seq_len


def _next_micro_batch(
    dataset: ShardDataset,
    data_cursor: dict[str, Any],
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw the next deterministic [batch_size, seq_len] (x, y) batch and advance cursor."""
    needed = seq_len + 1
    if dataset.total_tokens < needed:
        raise ValueError(
            f"Dataset has only {dataset.total_tokens} tokens, need at least {needed} for seq_len={seq_len}."
        )

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    offset = int(data_cursor.get("token_offset", 0))
    epoch = int(data_cursor.get("epoch", 0))
    perm_seed = int(data_cursor.get("perm_seed", 0))

    if perm_seed != 0:
        n_blocks = max(1, (dataset.total_tokens - 1) // seq_len)
        for _ in range(batch_size):
            start = _block_start(offset // seq_len, dataset.total_tokens, seq_len, perm_seed)
            chunk = dataset.get_tokens(start, start + needed)
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
            offset += seq_len
        epoch = (offset // seq_len) // n_blocks
        next_start = _block_start(offset // seq_len, dataset.total_tokens, seq_len, perm_seed)
        shard_probe = min(next_start, max(0, dataset.total_tokens - 1))
    else:
        for _ in range(batch_size):
            if offset + needed > dataset.total_tokens:
                offset = 0
                epoch += 1
            chunk = dataset.get_tokens(offset, offset + needed)
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
            offset += seq_len
        shard_probe = min(offset, max(0, dataset.total_tokens - 1))

    data_cursor["token_offset"] = offset
    data_cursor["epoch"] = epoch
    data_cursor["shard_idx"] = _locate_shard_idx(dataset, shard_probe)

    x = torch.from_numpy(np.stack(xs, axis=0).astype(np.int64)).to(device, non_blocking=(device.type == "cuda"))
    y = torch.from_numpy(np.stack(ys, axis=0).astype(np.int64)).to(device, non_blocking=(device.type == "cuda"))
    return x, y


# ---------------------------------------------------------------------------
# Validation Evaluation & JSONL Metrics
# ---------------------------------------------------------------------------

def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
        fh.flush()


def discover_val_datasets(
    val_data_dir: str | Path | None,
    seq_len: int,
) -> dict[str, ShardDataset]:
    """Discover held-out validation shard dataset(s) by directory layout."""
    if not val_data_dir:
        return {}
    root = Path(val_data_dir)
    if not root.is_dir():
        return {}

    found: dict[str, ShardDataset] = {}
    if (root / "manifest.json").is_file():
        found["val_all"] = ShardDataset(root, seq_len=seq_len, verify_checksum=False)
        return found

    for sub in sorted(root.iterdir()):
        if sub.is_dir() and (sub / "manifest.json").is_file():
            found[sub.name] = ShardDataset(sub, seq_len=seq_len, verify_checksum=False)
    return found


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    val_datasets: ShardDataset | Mapping[str, ShardDataset] | None,
    *,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    use_fp16: bool = True,
    chunked_ce_size: int = 1024,
    max_eval_batches: int = 10,
) -> dict[str, Any]:
    """Evaluate held-out validation loss (total + per-domain) without grads."""
    if not val_datasets:
        return {"mean_val_loss": None, "per_domain": {}}

    ds_map: dict[str, ShardDataset]
    if isinstance(val_datasets, ShardDataset):
        ds_map = {"val_all": val_datasets}
    else:
        ds_map = dict(val_datasets)

    was_training = model.training
    model.eval()
    per_domain: dict[str, float] = {}
    amp_enabled = use_fp16 and device.type == "cuda"

    try:
        for domain_name, ds in ds_map.items():
            if ds.total_tokens < seq_len + 1:
                continue
            max_seqs = (ds.total_tokens - 1) // seq_len
            n_batches = max(1, min(max_eval_batches, max_seqs // max(1, batch_size)))
            cursor = {"shard_idx": 0, "token_offset": 0, "epoch": 0, "perm_seed": 0}
            losses: list[float] = []
            for _ in range(n_batches):
                x, y = _next_micro_batch(ds, cursor, batch_size, seq_len, device)
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=amp_enabled,
                ):
                    out = model(input_ids=x, labels=y, chunked_ce_size=chunked_ce_size)
                val = float(out.loss.detach().item())
                if math.isfinite(val):
                    losses.append(val)
            if losses:
                per_domain[domain_name] = float(sum(losses) / len(losses))
    finally:
        if was_training:
            model.train()

    mean_loss = float(sum(per_domain.values()) / len(per_domain)) if per_domain else None
    return {"mean_val_loss": mean_loss, "per_domain": per_domain}


# ---------------------------------------------------------------------------
# Main T4-Safe Pretraining Loop
# ---------------------------------------------------------------------------

def train_pretrain(
    model: LlamaForCausalLM,
    dataset: ShardDataset,
    cfg: PretrainSettings | PretrainConfig | Mapping[str, Any],
    *,
    val_datasets: ShardDataset | Mapping[str, ShardDataset] | None = None,
    device: str | torch.device = "auto",
    resume_path: str | Path | None = None,
    max_steps_override: int | None = None,
    smoke_100: bool = False,
    tokenizer_sha256: str = "",
) -> dict[str, Any]:
    """Run T4-safe pretraining loop with resume, eval, spike rollback & metrics logging."""
    if isinstance(device, str):
        dev = resolve_device(device)
    else:
        dev = device

    use_bf16 = bool(_cfg_get(cfg, "use_bf16", default=False))
    assert_no_bf16_on_turing(dev, use_bf16=use_bf16)

    seq_len = int(_cfg_get(cfg, "seq_len", default=2048))
    micro_batch_size = int(_cfg_get(cfg, "micro_batch_size", default=2))
    grad_accum_steps = int(_cfg_get(cfg, "grad_accum_steps", default=32))
    peak_lr = float(_cfg_get(cfg, "peak_lr", "learning_rate", default=6.0e-4))
    min_lr = float(_cfg_get(cfg, "min_lr", "min_learning_rate", default=6.0e-5))
    warmup_steps = int(_cfg_get(cfg, "warmup_steps", default=200))
    max_steps = int(_cfg_get(cfg, "max_steps", default=10000))
    grad_clip = float(_cfg_get(cfg, "grad_clip", default=1.0))
    use_fp16 = bool(_cfg_get(cfg, "use_fp16", default=True))
    use_grad_ckpt = bool(_cfg_get(cfg, "use_gradient_checkpointing", default=True))
    chunked_ce_size = int(_cfg_get(cfg, "chunked_ce_size", default=1024))
    max_vram_gib = float(_cfg_get(cfg, "max_vram_gib", default=13.5))
    eval_interval = int(_cfg_get(cfg, "eval_interval", default=250))
    max_eval_batches = int(_cfg_get(cfg, "max_eval_batches", default=10))
    checkpoint_interval = int(_cfg_get(cfg, "checkpoint_interval", default=250))
    checkpoint_minutes = int(_cfg_get(cfg, "checkpoint_minutes", default=20))
    max_full_checkpoints = int(_cfg_get(cfg, "max_full_checkpoints", default=2))
    save_fp16 = bool(_cfg_get(cfg, "save_fp16_snapshot", default=False))
    raw_milestones = _cfg_get(cfg, "milestone_steps", default=()) or ()
    milestone_steps = {int(s) for s in raw_milestones}
    spike_factor = float(_cfg_get(cfg, "spike_factor", default=3.0))
    spike_window = int(_cfg_get(cfg, "spike_window", default=20))
    scaler_collapse_threshold = float(_cfg_get(cfg, "scaler_collapse_threshold", default=1.0))
    scaler_collapse_patience = int(_cfg_get(cfg, "scaler_collapse_patience", default=5))
    seed = int(_cfg_get(cfg, "seed", default=42))
    output_dir = Path(str(_cfg_get(cfg, "output_dir", default="checkpoints/pretrain")))
    drive_dir = _cfg_get(cfg, "drive_checkpoint_dir", default=None)
    metrics_path = Path(str(_cfg_get(cfg, "metrics_path", default="artifacts/metrics.jsonl")))

    if smoke_100:
        seq_len = min(seq_len, 1024)
        micro_batch_size = min(micro_batch_size, 2)
        grad_accum_steps = 8
        warmup_steps = min(warmup_steps, 10)
        max_steps = 100
        eval_interval = 50
        checkpoint_interval = 50

    if max_steps_override is not None:
        max_steps = int(max_steps_override)

    output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    model = model.to(dev)
    if hasattr(model, "model") and hasattr(model.model, "gradient_checkpointing"):
        model.model.gradient_checkpointing = use_grad_ckpt
    if (
        bool(_cfg_get(cfg, "compile_backbone", default=False))
        and dev.type == "cuda"
        and hasattr(model, "model")
        and hasattr(model.model, "compile")
    ):
        model.model.compile()
        print("Enabled backbone compilation via model.model.compile() (lm_head uncompiled)", flush=True)

    exact_params = count_params(model)
    amp_enabled = use_fp16 and dev.type == "cuda"
    use_scaler = amp_enabled and bool(_cfg_get(cfg, "use_grad_scaler", default=True))

    optimizer = build_optimizer(model, cfg)
    scaler: torch.amp.GradScaler | None = (
        torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None
    )

    raw_perm_seed = _cfg_get(cfg, "perm_seed", default=None)
    perm_seed = seed if raw_perm_seed is None else int(raw_perm_seed)
    step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    data_cursor: dict[str, Any] = {
        "shard_idx": 0,
        "token_offset": 0,
        "epoch": 0,
        "perm_seed": perm_seed,
    }
    lr_scale = 1.0
    last_good_ckpt_path: Path | None = None

    current_manifest_sha = compute_file_sha256(getattr(dataset, "manifest_path", None))

    if resume_path is not None:
        ckpt_target = Path(resume_path)
        ckpt = load_checkpoint(
            ckpt_target,
            model,
            optimizer=optimizer,
            scaler=scaler,
            map_location=dev,
            restore_rng=True,
        )
        ckpt_manifest_sha = str(ckpt.get("data_manifest_sha256", "") or "")
        if ckpt_manifest_sha and current_manifest_sha and ckpt_manifest_sha != current_manifest_sha:
            raise ValueError(
                "Data manifest SHA-256 mismatch on --resume: "
                f"checkpoint recorded {ckpt_manifest_sha}, "
                f"but current dataset manifest ({getattr(dataset, 'manifest_path', '')}) is "
                f"{current_manifest_sha}. Refusing to resume on mismatched data."
            )
        step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        lr_scale = float(ckpt.get("lr_scale", 1.0))
        data_cursor = dict(ckpt.get("data_cursor", data_cursor))
        last_good_ckpt_path = ckpt_target

    config_snapshot = {
        "pretrain": _cfg_to_dict(cfg),
        "model": _cfg_to_dict(getattr(model, "cfg", None)),
        "exact_params": exact_params,
        "smoke_100": smoke_100,
    }

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    model.train()
    loss_history: deque[float] = deque(maxlen=spike_window)
    all_step_losses: list[float] = []
    smoke_tok_s_samples: list[float] = []
    scaler_collapse_count = 0
    rollback_count = 0
    skipped_steps = 0
    max_rollbacks = 5

    run_start_time = time.perf_counter()
    last_ckpt_time = run_start_time
    tokens_per_step = micro_batch_size * grad_accum_steps * seq_len

    while step < max_steps:
        step_t0 = time.perf_counter()
        lr = get_cosine_lr(step + 1, warmup_steps, max_steps, peak_lr, min_lr) * lr_scale
        _set_optimizer_lr(optimizer, lr)
        optimizer.zero_grad(set_to_none=True)

        accum_loss = 0.0
        nonfinite_loss = False

        for _ in range(grad_accum_steps):
            x, y = _next_micro_batch(dataset, data_cursor, micro_batch_size, seq_len, dev)
            with torch.amp.autocast(
                device_type=dev.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                out = model(input_ids=x, labels=y, chunked_ce_size=chunked_ce_size)
                raw_loss = out.loss
                if raw_loss is None:
                    raise RuntimeError("Model returned loss=None during pretraining.")
                scaled_loss = raw_loss / float(grad_accum_steps)

            loss_val = float(raw_loss.detach().item())
            if not math.isfinite(loss_val):
                nonfinite_loss = True
                break

            accum_loss += loss_val / float(grad_accum_steps)
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        step_skipped = False
        grad_norm_val = float("nan")
        scaler_scale_val = float(scaler.get_scale()) if scaler is not None else 1.0

        if nonfinite_loss:
            step_skipped = True
            skipped_steps += 1
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                new_scale = max(scaler.get_scale() * 0.5, 1e-4)
                scaler.update(new_scale)
                scaler_scale_val = float(scaler.get_scale())
        else:
            if scaler is not None:
                scaler.unscale_(optimizer)

            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            grad_norm_val = float(total_norm.detach().item())

            if not math.isfinite(grad_norm_val):
                step_skipped = True
                skipped_steps += 1
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.update()
                    scaler_scale_val = float(scaler.get_scale())
            else:
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                    scaler_scale_val = float(scaler.get_scale())
                else:
                    optimizer.step()

        # Track GradScaler underflow collapse
        if scaler is not None:
            if scaler_scale_val < scaler_collapse_threshold:
                scaler_collapse_count += 1
                if scaler_collapse_count >= scaler_collapse_patience:
                    lr_scale *= 0.5
                    scaler_collapse_count = 0
                    _append_jsonl(
                        metrics_path,
                        {
                            "event": "scaler_collapse_lr_halved",
                            "step": step + 1,
                            "scaler_scale": scaler_scale_val,
                            "new_lr_scale": lr_scale,
                        },
                    )
            else:
                scaler_collapse_count = 0

        # >3x moving-average loss spike rollback
        if (
            not step_skipped
            and len(loss_history) >= 5
            and math.isfinite(accum_loss)
            and spike_factor > 0.0
        ):
            moving_avg = sum(loss_history) / len(loss_history)
            if moving_avg > 0.0 and accum_loss > spike_factor * moving_avg:
                if last_good_ckpt_path is not None and last_good_ckpt_path.is_file() and rollback_count < max_rollbacks:
                    rollback_count += 1
                    lr_scale *= 0.5
                    ckpt = load_checkpoint(
                        last_good_ckpt_path,
                        model,
                        optimizer=optimizer,
                        scaler=scaler,
                        map_location=dev,
                        restore_rng=True,
                    )
                    step = int(ckpt["step"])
                    tokens_seen = int(ckpt["tokens_seen"])
                    data_cursor = dict(ckpt.get("data_cursor", data_cursor))
                    loss_history.clear()
                    _append_jsonl(
                        metrics_path,
                        {
                            "event": "spike_rollback",
                            "step": step,
                            "spike_loss": accum_loss,
                            "moving_avg": moving_avg,
                            "new_lr_scale": lr_scale,
                            "rollback_count": rollback_count,
                        },
                    )
                    continue

        step += 1
        tokens_seen += tokens_per_step
        step_elapsed = max(time.perf_counter() - step_t0, 1e-9)
        tok_per_sec = float(tokens_per_step) / step_elapsed
        total_elapsed = time.perf_counter() - run_start_time

        if not step_skipped and math.isfinite(accum_loss):
            loss_history.append(accum_loss)
            all_step_losses.append(accum_loss)

        if smoke_100 and 20 <= step <= 100:
            smoke_tok_s_samples.append(tok_per_sec)

        vram_gb = (
            float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3)
            if dev.type == "cuda"
            else 0.0
        )

        # Validation evaluation
        val_loss: float | None = None
        val_per_domain: dict[str, float] = {}
        is_eval_step = (eval_interval > 0 and step % eval_interval == 0)
        if is_eval_step and val_datasets:
            eval_res = evaluate_validation(
                model,
                val_datasets,
                seq_len=seq_len,
                batch_size=micro_batch_size,
                device=dev,
                use_fp16=use_fp16,
                chunked_ce_size=chunked_ce_size,
                max_eval_batches=max_eval_batches,
            )
            val_loss = eval_res["mean_val_loss"]
            val_per_domain = eval_res["per_domain"]
            if val_loss is not None and val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    output_dir / "best_val.pt",
                    model,
                    optimizer,
                    scaler,
                    step=step,
                    tokens_seen=tokens_seen,
                    best_val_loss=best_val_loss,
                    lr=lr,
                    lr_scale=lr_scale,
                    data_cursor=data_cursor,
                    config=config_snapshot,
                    tokenizer_sha256=tokenizer_sha256,
                    data_manifest_sha256=current_manifest_sha,
                    metrics_path=metrics_path,
                    drive_dir=drive_dir,
                    max_full_checkpoints=max_full_checkpoints,
                    save_fp16=False,
                )

        record: dict[str, Any] = {
            "step": step,
            "tokens_seen": tokens_seen,
            "loss": accum_loss if math.isfinite(accum_loss) else None,
            "val_loss": val_loss,
            "val_loss_per_domain": val_per_domain,
            "lr": lr,
            "grad_norm": grad_norm_val if math.isfinite(grad_norm_val) else None,
            "scaler_scale": scaler_scale_val,
            "tok_per_sec": round(tok_per_sec, 2),
            "vram_gb": round(vram_gb, 4),
            "elapsed_s": round(total_elapsed, 3),
            "skipped_step": step_skipped,
        }
        _append_jsonl(metrics_path, record)

        # Checkpoint by step interval, wall-clock interval, or final step
        time_due = (checkpoint_minutes > 0) and (
            (time.perf_counter() - last_ckpt_time) >= checkpoint_minutes * 60.0
        )
        step_due = (checkpoint_interval > 0) and (step % checkpoint_interval == 0)
        final_step = step >= max_steps

        if step_due or time_due or final_step:
            latest_path = output_dir / "latest.pt"
            save_checkpoint(
                latest_path,
                model,
                optimizer,
                scaler,
                step=step,
                tokens_seen=tokens_seen,
                best_val_loss=best_val_loss,
                lr=lr,
                lr_scale=lr_scale,
                data_cursor=data_cursor,
                config=config_snapshot,
                tokenizer_sha256=tokenizer_sha256,
                data_manifest_sha256=current_manifest_sha,
                metrics_path=metrics_path,
                drive_dir=drive_dir,
                max_full_checkpoints=None,
                save_fp16=False,
            )
            step_ckpt_path = output_dir / f"ckpt_step_{step:06d}.pt"
            save_checkpoint(
                step_ckpt_path,
                model,
                optimizer,
                scaler,
                step=step,
                tokens_seen=tokens_seen,
                best_val_loss=best_val_loss,
                lr=lr,
                lr_scale=lr_scale,
                data_cursor=data_cursor,
                config=config_snapshot,
                tokenizer_sha256=tokenizer_sha256,
                data_manifest_sha256=current_manifest_sha,
                metrics_path=metrics_path,
                drive_dir=drive_dir,
                max_full_checkpoints=max_full_checkpoints,
                save_fp16=save_fp16,
            )
            last_good_ckpt_path = latest_path
            last_ckpt_time = time.perf_counter()

        # Preserve explicit milestone checkpoints separately from ckpt_step_*.pt pruning
        if step in milestone_steps:
            milestone_path = output_dir / f"milestone_step_{step:06d}.pt"
            save_checkpoint(
                milestone_path,
                model,
                optimizer,
                scaler,
                step=step,
                tokens_seen=tokens_seen,
                best_val_loss=best_val_loss,
                lr=lr,
                lr_scale=lr_scale,
                data_cursor=data_cursor,
                config=config_snapshot,
                tokenizer_sha256=tokenizer_sha256,
                data_manifest_sha256=current_manifest_sha,
                metrics_path=metrics_path,
                drive_dir=drive_dir,
                max_full_checkpoints=None,
                save_fp16=False,
            )

        if dev.type == "cuda" and vram_gb > max_vram_gib:
            raise RuntimeError(
                f"Peak VRAM {vram_gb:.3f} GiB exceeded safety limit {max_vram_gib:.3f} GiB "
                f"at step {step}."
            )

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3)
        if dev.type == "cuda"
        else 0.0
    )
    sustained_tok_per_sec = (
        sum(smoke_tok_s_samples) / len(smoke_tok_s_samples)
        if smoke_tok_s_samples
        else (float(tokens_seen) / max(time.perf_counter() - run_start_time, 1e-9))
    )

    return {
        "exact_params": exact_params,
        "final_step": step,
        "tokens_seen": tokens_seen,
        "first_loss": all_step_losses[0] if all_step_losses else None,
        "last_loss": all_step_losses[-1] if all_step_losses else None,
        "losses": all_step_losses,
        "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
        "peak_vram_gb": round(peak_vram_gb, 4),
        "sustained_tok_per_sec": round(sustained_tok_per_sec, 2),
        "skipped_steps": skipped_steps,
        "rollbacks": rollback_count,
        "metrics_path": str(metrics_path),
        "latest_checkpoint": str(output_dir / "latest.pt"),
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4 T4-safe pretraining loop")
    parser.add_argument(
        "--config",
        "--train-config",
        dest="config",
        default="configs/pretrain_t4.yaml",
        help="Path to pretrain YAML config",
    )
    parser.add_argument("--model-config", default=None, help="Override model YAML config path")
    parser.add_argument("--data-dir", default=None, help="Override training uint16 shard dir")
    parser.add_argument("--val-dir", default=None, help="Override validation uint16 shard dir")
    parser.add_argument("--output-dir", default=None, help="Override checkpoint output directory")
    parser.add_argument("--drive-dir", default=None, help="Optional Google Drive checkpoint sync dir")
    parser.add_argument("--metrics-path", default=None, help="Override JSONL metrics path")
    parser.add_argument("--tokenizer", default=None, help="Path to Stage 1 tokenizer.json")
    parser.add_argument("--smoke-100", action="store_true", help="Run mandatory 100-step smoke gate preset")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="AUTO",
        default=None,
        help="Resume from checkpoint path (or <output-dir>/latest.pt if no path given)",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Override total optimizer steps")
    parser.add_argument("--checkpoint-interval", type=int, default=None, help="Override checkpoint step interval")
    parser.add_argument("--eval-interval", type=int, default=None, help="Override validation eval interval")
    parser.add_argument("--device", default="auto", help="Device: auto | cuda | cpu")
    parser.add_argument("--seed", type=int, default=None, help="Override RNG seed")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    settings = load_pretrain_settings(args.config)

    if args.model_config is not None:
        settings.model_config = args.model_config
    if args.data_dir is not None:
        settings.data_dir = args.data_dir
    if args.val_dir is not None:
        settings.val_data_dir = args.val_dir
    if args.output_dir is not None:
        settings.output_dir = args.output_dir
    if args.drive_dir is not None:
        settings.drive_checkpoint_dir = args.drive_dir
    if args.metrics_path is not None:
        settings.metrics_path = args.metrics_path
    if args.tokenizer is not None:
        settings.tokenizer_path = args.tokenizer
    if args.checkpoint_interval is not None:
        settings.checkpoint_interval = args.checkpoint_interval
    if args.eval_interval is not None:
        settings.eval_interval = args.eval_interval
    if args.seed is not None:
        settings.seed = args.seed

    dev = resolve_device(args.device)
    assert_no_bf16_on_turing(dev, use_bf16=settings.use_bf16)

    model_cfg: ModelConfig = load_model_config(settings.model_config)
    model_cfg.use_gradient_checkpointing = settings.use_gradient_checkpointing
    model_cfg.chunked_ce_size = settings.chunked_ce_size

    seed_everything(settings.seed)
    model = LlamaForCausalLM(model_cfg)
    exact_params = count_params(model)
    print(f"Initialized LlamaForCausalLM | exact_params={exact_params:,} | device={dev}")

    resume_path: Path | None = None
    if args.resume is not None:
        if args.resume == "AUTO":
            candidate = Path(settings.output_dir) / "latest.pt"
            if candidate.is_file():
                resume_path = candidate
            else:
                raise FileNotFoundError(f"--resume requested but no checkpoint found at {candidate}")
        else:
            resume_path = Path(args.resume)

    eff_seq_len = min(settings.seq_len, 1024) if args.smoke_100 else settings.seq_len
    tok_sha = compute_file_sha256(settings.tokenizer_path)

    with ShardDataset(settings.data_dir, seq_len=eff_seq_len, verify_checksum=False) as train_ds:
        val_ds_map = discover_val_datasets(settings.val_data_dir, seq_len=eff_seq_len)
        try:
            summary = train_pretrain(
                model=model,
                dataset=train_ds,
                cfg=settings,
                val_datasets=val_ds_map or None,
                device=dev,
                resume_path=resume_path,
                max_steps_override=args.max_steps,
                smoke_100=args.smoke_100,
                tokenizer_sha256=tok_sha,
            )
        finally:
            for ds in val_ds_map.values():
                ds.close()

    print(json.dumps({k: v for k, v in summary.items() if k != "losses"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
