"""Unit tests for Stage 4 T4-safe pretraining loop (CPU-safe, deterministic)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import ModelConfig
from src.data import ShardDataset, ShardWriter
from src.model import LlamaForCausalLM
from src.train_pretrain import (
    PretrainSettings,
    assert_no_bf16_on_turing,
    build_optimizer,
    get_cosine_lr,
    load_checkpoint,
    load_pretrain_settings,
    save_checkpoint,
    train_pretrain,
)


def _tiny_model_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=128,
        max_seq_len=64,
        rope_theta=50000.0,
        rms_norm_eps=1e-5,
        bias=False,
        tie_word_embeddings=True,
        dropout=0.0,
        use_gradient_checkpointing=False,
        chunked_ce_size=16,
    )


def _write_synthetic_shards(shard_dir: Path, n_tokens: int = 1024, vocab_size: int = 128) -> Path:
    rng = np.random.default_rng(1234)
    tokens = rng.integers(32, vocab_size, size=n_tokens, dtype=np.uint16).tolist()
    with ShardWriter(shard_dir, shard_tokens=n_tokens * 2, prefix="train", tokenizer_sha256="deadbeef") as writer:
        # Use repeating pattern so tiny CPU model cleanly lowers cross-entropy loss
        pattern = [33, 41, 52, 63, 74, 85, 96, 107] * (n_tokens // 8)
        writer.add_document(pattern[: n_tokens - 3], domain="python", source_dataset="synthetic")
        assert len(tokens) == n_tokens
    return shard_dir


# ---------------------------------------------------------------------------
# 1. Cosine LR Schedule Tests
# ---------------------------------------------------------------------------

def test_cosine_lr_warmup_and_decay_bounds() -> None:
    peak_lr = 6e-4
    min_lr = 6e-5
    warmup_steps = 10
    total_steps = 110

    # Warmup start and linear ramp
    assert get_cosine_lr(0, warmup_steps, total_steps, peak_lr, min_lr) == pytest.approx(0.0)
    assert get_cosine_lr(5, warmup_steps, total_steps, peak_lr, min_lr) == pytest.approx(0.5 * peak_lr)
    assert get_cosine_lr(warmup_steps, warmup_steps, total_steps, peak_lr, min_lr) == pytest.approx(peak_lr)

    # Cosine decay midpoint & end
    mid_step = warmup_steps + (total_steps - warmup_steps) // 2
    assert get_cosine_lr(mid_step, warmup_steps, total_steps, peak_lr, min_lr) == pytest.approx(
        0.5 * (peak_lr + min_lr)
    )
    assert get_cosine_lr(total_steps, warmup_steps, total_steps, peak_lr, min_lr) == pytest.approx(min_lr)
    assert get_cosine_lr(total_steps + 50, warmup_steps, total_steps, peak_lr, min_lr) == pytest.approx(min_lr)

    # Strict monotonic bounds
    warmup_vals = [get_cosine_lr(s, warmup_steps, total_steps, peak_lr, min_lr) for s in range(warmup_steps + 1)]
    assert warmup_vals == sorted(warmup_vals)
    decay_vals = [
        get_cosine_lr(s, warmup_steps, total_steps, peak_lr, min_lr)
        for s in range(warmup_steps, total_steps + 1)
    ]
    assert decay_vals == sorted(decay_vals, reverse=True)
    assert all(min_lr <= v <= peak_lr for v in decay_vals)


# ---------------------------------------------------------------------------
# 2. Optimizer Param Groups Tests
# ---------------------------------------------------------------------------

def test_optimizer_param_groups_weight_decay_and_cpu_fallback() -> None:
    cfg = _tiny_model_config()
    model = LlamaForCausalLM(cfg)
    settings = PretrainSettings(peak_lr=6e-4, weight_decay=0.1, beta1=0.9, beta2=0.95, eps=1e-8)

    opt = build_optimizer(model, settings)
    assert isinstance(opt, torch.optim.AdamW)
    assert len(opt.param_groups) == 2

    decay_group, no_decay_group = opt.param_groups
    assert decay_group["weight_decay"] == pytest.approx(0.1)
    assert no_decay_group["weight_decay"] == pytest.approx(0.0)

    id_to_name = {id(p): name for name, p in model.named_parameters()}
    decay_names = {id_to_name[id(p)] for p in decay_group["params"]}
    no_decay_names = {id_to_name[id(p)] for p in no_decay_group["params"]}

    # No duplicate parameters across groups (tied embed_tokens/lm_head included once)
    assert decay_names.isdisjoint(no_decay_names)
    all_opt_ids = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(all_opt_ids) == len(set(all_opt_ids))

    # Embeddings and 1D norms must be excluded from weight decay
    assert "model.embed_tokens.weight" in no_decay_names
    assert "model.norm.weight" in no_decay_names
    assert "model.layers.0.input_layernorm.weight" in no_decay_names
    assert "model.layers.0.post_attention_layernorm.weight" in no_decay_names
    for p in no_decay_group["params"]:
        assert p.ndim < 2 or id(p) == id(model.model.embed_tokens.weight)

    # All 2D linear projection weights must receive weight_decay=0.1
    for p in decay_group["params"]:
        assert p.ndim == 2
        assert id(p) != id(model.model.embed_tokens.weight)
    assert "model.layers.0.self_attn.q_proj.weight" in decay_names
    assert "model.layers.0.mlp.down_proj.weight" in decay_names


# ---------------------------------------------------------------------------
# 3. Tiny CPU Pretraining Run (10 Steps)
# ---------------------------------------------------------------------------

def test_tiny_cpu_pretrain_10_steps(tmp_path: Path) -> None:
    shard_dir = _write_synthetic_shards(tmp_path / "shards", n_tokens=512)
    out_dir = tmp_path / "checkpoints"
    metrics_path = tmp_path / "artifacts" / "metrics.jsonl"

    mcfg = _tiny_model_config()
    torch.manual_seed(42)
    model = LlamaForCausalLM(mcfg)

    pcfg = PretrainSettings(
        seq_len=16,
        micro_batch_size=2,
        grad_accum_steps=1,
        peak_lr=5e-3,
        min_lr=5e-4,
        warmup_steps=2,
        max_steps=10,
        weight_decay=0.1,
        use_fp16=False,
        use_gradient_checkpointing=False,
        chunked_ce_size=16,
        eval_interval=5,
        checkpoint_interval=5,
        checkpoint_minutes=60,
        max_full_checkpoints=2,
        save_fp16_snapshot=True,
        output_dir=str(out_dir),
        metrics_path=str(metrics_path),
        seed=42,
    )

    with ShardDataset(shard_dir, seq_len=16, verify_checksum=False) as ds:
        summary = train_pretrain(
            model=model,
            dataset=ds,
            cfg=pcfg,
            val_datasets={"val_py": ds},
            device="cpu",
            tokenizer_sha256="abc123",
        )

    assert summary["final_step"] == 10
    assert len(summary["losses"]) == 10
    assert all(math.isfinite(x) for x in summary["losses"])
    assert summary["last_loss"] < summary["first_loss"]
    assert summary["skipped_steps"] == 0

    # Verify JSONL metrics written cleanly
    assert metrics_path.is_file()
    records = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    step_records = [r for r in records if "step" in r and "event" not in r]
    assert len(step_records) == 10
    for key in ("step", "tokens_seen", "loss", "val_loss", "val_loss_per_domain", "lr", "grad_norm", "scaler_scale", "tok_per_sec", "vram_gb", "elapsed_s"):
        assert key in step_records[-1]

    # Step 5 and step 10 triggered val eval
    assert step_records[4]["val_loss"] is not None
    assert "val_py" in step_records[4]["val_loss_per_domain"]

    # No leftover .tmp files
    assert list(out_dir.glob("*.tmp")) == []
    assert (out_dir / "latest.pt").is_file()
    assert (out_dir / "best_val.pt").is_file()


# ---------------------------------------------------------------------------
# 4. Atomic Checkpoint Save + Kill-and-Resume Parity Test
# ---------------------------------------------------------------------------

def test_atomic_checkpoint_kill_and_resume_step_6_parity(tmp_path: Path) -> None:
    shard_dir = _write_synthetic_shards(tmp_path / "shards", n_tokens=512)
    cont_dir = tmp_path / "cont_ckpts"
    cont_metrics = tmp_path / "cont_metrics.jsonl"
    res_metrics = tmp_path / "res_metrics.jsonl"

    mcfg = _tiny_model_config()
    base_cfg = dict(
        seq_len=16,
        micro_batch_size=2,
        grad_accum_steps=1,
        peak_lr=1e-3,
        min_lr=1e-4,
        warmup_steps=2,
        max_steps=6,
        weight_decay=0.1,
        use_fp16=False,
        use_gradient_checkpointing=False,
        chunked_ce_size=16,
        eval_interval=100,
        checkpoint_interval=5,
        checkpoint_minutes=60,
        max_full_checkpoints=2,
        save_fp16_snapshot=False,
        output_dir=str(cont_dir),
        seed=99,
    )

    with ShardDataset(shard_dir, seq_len=16, verify_checksum=False) as ds:
        # Continuous 6-step run (saves full checkpoint at step 5)
        torch.manual_seed(99)
        cont_model = LlamaForCausalLM(mcfg)
        cont_cfg = PretrainSettings(**base_cfg, metrics_path=str(cont_metrics))
        cont_summary = train_pretrain(
            model=cont_model,
            dataset=ds,
            cfg=cont_cfg,
            device="cpu",
            tokenizer_sha256="toksha999",
        )
        ckpt_5 = cont_dir / "ckpt_step_000005.pt"
        assert ckpt_5.is_file()
        assert list(cont_dir.glob("*.tmp")) == []

        # Verify all required checkpoint keys exist
        raw_ckpt = torch.load(ckpt_5, map_location="cpu", weights_only=False)
        for req_key in (
            "model",
            "optimizer",
            "scaler",
            "step",
            "tokens_seen",
            "best_val_loss",
            "lr",
            "data_cursor",
            "rng_states",
            "config",
            "tokenizer_sha256",
        ):
            assert req_key in raw_ckpt
        assert raw_ckpt["step"] == 5
        assert raw_ckpt["tokenizer_sha256"] == "toksha999"

        # Destroy original model & recreate from scratch, then resume to step 6
        del cont_model
        torch.manual_seed(777)  # intentionally different seed before loading checkpoint
        resumed_model = LlamaForCausalLM(mcfg)
        res_cfg = PretrainSettings(**base_cfg, metrics_path=str(res_metrics))
        res_summary = train_pretrain(
            model=resumed_model,
            dataset=ds,
            cfg=res_cfg,
            device="cpu",
            resume_path=ckpt_5,
            tokenizer_sha256="toksha999",
        )

    cont_step_6_loss = cont_summary["losses"][5]
    res_step_6_loss = res_summary["losses"][0]
    assert abs(cont_step_6_loss - res_step_6_loss) < 1e-2


def test_rolling_checkpoint_cleanup_and_config_yaml(tmp_path: Path) -> None:
    cfg = load_pretrain_settings(Path(__file__).resolve().parent.parent / "configs" / "pretrain_t4.yaml")
    assert cfg.use_fp16 is True
    assert cfg.use_bf16 is False
    assert cfg.peak_lr == pytest.approx(6e-4)
    assert cfg.min_lr == pytest.approx(6e-5)
    assert cfg.max_vram_gib == pytest.approx(13.5)
    assert cfg.max_full_checkpoints == 2

    mcfg = _tiny_model_config()
    model = LlamaForCausalLM(mcfg)
    opt = build_optimizer(model, cfg)
    for step in (1, 2, 3):
        save_checkpoint(
            tmp_path / f"ckpt_step_{step:06d}.pt",
            model,
            opt,
            step=step,
            max_full_checkpoints=2,
            save_fp16=False,
        )
    remaining = sorted(p.name for p in tmp_path.glob("ckpt_step_*.pt"))
    assert len(remaining) == 2
    assert list(tmp_path.glob("*.tmp")) == []


def test_turing_sm75_bf16_forbidden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (7, 5))
    with pytest.raises(AssertionError, match="sm_75"):
        assert_no_bf16_on_turing(torch.device("cuda"), use_bf16=True)
    # fp16 policy (use_bf16=False) passes cleanly
    assert_no_bf16_on_turing(torch.device("cuda"), use_bf16=False)
