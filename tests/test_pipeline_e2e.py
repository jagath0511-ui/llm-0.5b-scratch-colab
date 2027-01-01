"""End-to-end CPU test for scripts/run_full_pipeline.py (--tiny-e2e-test)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from src.tokenizer import SPECIAL_TOKENS, STEMTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_SCRIPT = REPO_ROOT / "scripts" / "run_full_pipeline.py"


def _run_pipeline(*args: str) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(PIPELINE_SCRIPT), *args]
    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_full_pipeline_tiny_e2e(tmp_path: Path) -> None:
    drive_dir = tmp_path / "drive"
    work_dir = tmp_path / "work"

    proc = _run_pipeline(
        "--drive-dir",
        str(drive_dir),
        "--work-dir",
        str(work_dir),
        "--stages",
        "0,1,3,4_smoke,5,6",
        "--tiny-e2e-test",
    )
    assert proc.returncode == 0, (
        f"Pipeline failed with code {proc.returncode}\n"
        f"--- STDOUT ---\n{proc.stdout}\n"
        f"--- STDERR ---\n{proc.stderr}"
    )

    # Stage 0: env_report.json
    env_report_path = drive_dir / "artifacts" / "env_report.json"
    assert env_report_path.is_file()
    env_report = json.loads(env_report_path.read_text(encoding="utf-8"))
    assert env_report["compute"]["use_bf16"] is False
    assert env_report["vram_budget"]["fits_t4_peak_budget"] is True

    # Stage 1: tokenizer.json + fixed special IDs 0..31
    tok_dir = drive_dir / "tokenizer"
    assert (tok_dir / "tokenizer.json").is_file()
    assert (tok_dir / "tokenizer_config.json").is_file()
    assert (tok_dir / "special_tokens_map.json").is_file()
    tok = STEMTokenizer.load(tok_dir)
    for idx, token_str in enumerate(SPECIAL_TOKENS):
        assert tok.special_token_id(token_str) == idx

    # Stage 3: uint16 .bin shards + manifest.json + audit sample + val shards
    shard_dir = work_dir / "shards"
    bin_shards = list(shard_dir.glob("*.bin"))
    assert len(bin_shards) >= 1
    assert all(p.stat().st_size > 0 for p in bin_shards)

    manifest_path = shard_dir / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["dtype"] == "uint16"
    assert manifest["total_tokens"] > 0
    assert manifest["kept_count"] > 0
    # Injected fluff recipe doc + exact duplicate must both be rejected.
    assert manifest["rejected_count"] >= 2
    assert (drive_dir / "artifacts" / "manifest.json").is_file()
    assert (drive_dir / "artifacts" / "data_audit_sample.jsonl").is_file()

    val_dir = work_dir / "val_shards"
    for domain in ("python", "c_cpp", "javascript", "math", "science"):
        assert (val_dir / domain / "manifest.json").is_file()

    # Stage 4a: mandatory smoke gate report
    smoke_report_path = drive_dir / "artifacts" / "smoke_gate_report.json"
    assert smoke_report_path.is_file()
    smoke_report = json.loads(smoke_report_path.read_text(encoding="utf-8"))
    assert smoke_report["passed"] is True
    assert smoke_report["peak_vram_gib"] <= 13.5
    assert smoke_report["resume_step_diff"] < 1e-2
    assert smoke_report["last_loss"] < smoke_report["first_loss"]

    # Stage 5: SFT checkpoint & sandbox verification report
    sft_ckpt = drive_dir / "checkpoints" / "sft" / "latest.pt"
    assert sft_ckpt.is_file() and sft_ckpt.stat().st_size > 0
    sft_report_path = drive_dir / "artifacts" / "sft_report.json"
    assert sft_report_path.is_file()
    sft_report = json.loads(sft_report_path.read_text(encoding="utf-8"))
    assert sft_report["sandbox_checked"] > 0
    assert sft_report["sandbox_passed"] == sft_report["sandbox_checked"]

    # Stage 6: eval_report.json + HF fp16 model.safetensors
    eval_report_path = drive_dir / "artifacts" / "eval_report.json"
    assert eval_report_path.is_file()
    eval_report = json.loads(eval_report_path.read_text(encoding="utf-8"))
    assert "perplexity" in eval_report and len(eval_report["perplexity"]) > 0
    assert "code" in eval_report and eval_report["code"]["total"] > 0
    assert "math" in eval_report and eval_report["math"]["total"] > 0

    hf_dir = drive_dir / "exports" / "hf_fp16"
    safetensors_path = hf_dir / "model.safetensors"
    assert safetensors_path.is_file() and safetensors_path.stat().st_size > 0
    assert (hf_dir / "config.json").is_file()
    assert (hf_dir / "generation_config.json").is_file()
    assert (hf_dir / "README.md").is_file()
    assert (hf_dir / "tokenizer.json").is_file()

    # Verify exported safetensors are valid fp16 tensors (and tied lm_head omitted cleanly).
    with safe_open(str(safetensors_path), framework="pt", device="cpu") as fh:
        keys = list(fh.keys())
        assert "model.embed_tokens.weight" in keys
        assert "lm_head.weight" not in keys
        emb = fh.get_tensor("model.embed_tokens.weight")
        assert emb.dtype == torch.float16
        assert torch.isfinite(emb).all()

    # Verify Stage 1 resumes cleanly by skipping retraining when tokenizer.json exists.
    resume_proc = _run_pipeline(
        "--drive-dir",
        str(drive_dir),
        "--work-dir",
        str(work_dir),
        "--stages",
        "1",
        "--tiny-e2e-test",
    )
    assert resume_proc.returncode == 0, resume_proc.stderr
    assert "skipping training (resume)" in resume_proc.stdout
