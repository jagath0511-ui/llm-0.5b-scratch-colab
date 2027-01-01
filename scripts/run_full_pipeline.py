#!/usr/bin/env python3
"""Unattended, resumable end-to-end orchestrator for the LLM-0.5B STEM & Code pipeline.

Runs Stages 0 -> 1 -> 3 -> 4_smoke -> 4_milestone_a -> 5 -> 6 on Google Colab T4
(free tier, $0 budget, fp16 + GradScaler + AdamW8bit) or in fast CPU synthetic mode
via ``--tiny-e2e-test``.

Never fabricates GPU/eval metrics, never commits secrets/tokens, and never pushes
to Hugging Face Hub automatically.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

# Ensure repo root is importable when executed directly as a script.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import yaml

from src.config import ModelConfig, SFTConfig, load_model_config
from src.data import (
    AuditSampleWriter,
    DataMixtureConfig,
    ExactAndNearDeduplicator,
    ShardDataset,
    ShardWriter,
    filter_document,
    load_data_mixture,
    resolve_domain_datasets,
    run_streaming_pipeline,
    sha256_file,
)
from src.env_check import collect_env_report, set_global_seed
from src.eval import (
    evaluate_code_tasks,
    evaluate_math_tasks,
    evaluate_perplexity,
    write_eval_report,
)
from src.export import export_hf_safetensors, generate_model_card
from src.model import LlamaForCausalLM, count_params
from src.tokenizer import (
    SPECIAL_TOKENS,
    STEMTokenizer,
    evaluate_fertility,
    tokenizer_sha256,
    train_tokenizer,
    verify_special_tokens,
)
from src.train_pretrain import (
    PretrainSettings,
    assert_no_bf16_on_turing,
    discover_val_datasets,
    load_pretrain_settings,
    resolve_device,
    train_pretrain,
)
from src.train_sft import (
    SFTDataset,
    _format_prompt_prefix,
    load_sft_config,
    train_sft,
)
from src.verify import verify_sample

ALL_STAGES: tuple[str, ...] = (
    "0",
    "1",
    "3",
    "4_smoke",
    "4_milestone_a",
    "5",
    "6",
)

STAGE_ALIASES: dict[str, str] = {
    "0": "0",
    "stage0": "0",
    "env": "0",
    "1": "1",
    "stage1": "1",
    "tokenizer": "1",
    "3": "3",
    "stage3": "3",
    "data": "3",
    "4_smoke": "4_smoke",
    "4a": "4_smoke",
    "smoke": "4_smoke",
    "4_milestone_a": "4_milestone_a",
    "4b": "4_milestone_a",
    "milestone_a": "4_milestone_a",
    "pretrain": "4_milestone_a",
    "5": "5",
    "stage5": "5",
    "sft": "5",
    "6": "6",
    "stage6": "6",
    "eval": "6",
    "export": "6",
}

TINY_MODEL_CONFIG = ModelConfig(
    vocab_size=512,
    d_model=64,
    n_layers=2,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ff=128,
    max_seq_len=256,
    rope_theta=10000.0,
    rms_norm_eps=1.0e-5,
    bias=False,
    tie_word_embeddings=True,
    dropout=0.0,
    use_gradient_checkpointing=False,
    chunked_ce_size=32,
)

TINY_EVAL_CODE_TASKS: tuple[dict[str, Any], ...] = (
    {
        "task_id": "py_add_smoke",
        "domain": "python",
        "prompt": "Write a Python function add(a, b) that returns a + b.",
        "test_code": "assert add(2, 3) == 5",
    },
    {
        "task_id": "py_square_smoke",
        "domain": "python",
        "prompt": "Write a Python function square(x) that returns x * x.",
        "test_code": "assert square(4) == 16",
    },
)

TINY_EVAL_MATH_TASKS: tuple[dict[str, Any], ...] = (
    {
        "task_id": "math_arith_1",
        "subset": "algebra",
        "prompt": "Compute 2 + 2. Put the final answer in \\boxed{...}.",
        "ref": "4",
    },
    {
        "task_id": "math_arith_2",
        "subset": "calculus",
        "prompt": "Compute the derivative of x^2 at x = 3. Put the final answer in \\boxed{...}.",
        "ref": "6",
    },
)

ROUND_TRIP_PROBES: tuple[str, ...] = (
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    return -1\n",
    "template<typename T>\nstd::vector<T> reverse_copy(const std::vector<T>& xs) { return xs; }\n",
    "const retry = async (fn, n = 3) => { return fn?.() ?? null; };\n",
    r"$\int_0^\infty e^{-x^2} dx = \frac{\sqrt{\pi}}{2}$, $\nabla \cdot \mathbf{E} = \frac{\rho}{\varepsilon_0}$",
    "<|system|>\nSTEM helper<|end_turn|>\n<|user|>\nSolve x^2 = 4<|end_turn|>\n<|assistant|>\n",
)


# ---------------------------------------------------------------------------
# Logging & Atomic File Helpers
# ---------------------------------------------------------------------------

def _log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{ts}] {msg}", flush=True)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    text = json.dumps(dict(payload), indent=2, ensure_ascii=False) + "\n"
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)
    return path


def _atomic_copy_file(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(dst.name + ".tmp")
    with src.open("rb") as f_src, tmp_path.open("wb") as f_dst:
        shutil.copyfileobj(f_src, f_dst, length=8 * 1024 * 1024)
        f_dst.flush()
        os.fsync(f_dst.fileno())
    os.replace(tmp_path, dst)
    return dst


def _copy_tokenizer_dir(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src_file = src_dir / fname
        if src_file.is_file():
            _atomic_copy_file(src_file, dst_dir / fname)


def parse_stages(raw: str) -> list[str]:
    """Parse ``all`` or comma-separated stage identifiers in canonical order."""
    norm = raw.strip().lower()
    if norm == "all":
        return list(ALL_STAGES)
    selected: list[str] = []
    for part in norm.split(","):
        key = part.strip()
        if not key:
            continue
        if key not in STAGE_ALIASES:
            raise ValueError(
                f"Unknown stage {key!r}. Valid values: 'all' or comma-separated {list(ALL_STAGES)}"
            )
        canonical = STAGE_ALIASES[key]
        if canonical not in selected:
            selected.append(canonical)
    if not selected:
        raise ValueError("At least one stage must be selected.")
    return selected


# ---------------------------------------------------------------------------
# Synthetic STEM & Code Corpus (for --tiny-e2e-test ONLY)
# ---------------------------------------------------------------------------

def _generate_synthetic_records(
    *,
    train_per_domain: int = 12,
    val_per_domain: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Generate clean, diverse synthetic STEM & code records that pass strict filters.

    Also injects a few fluff/blocklist records into train to verify Stage 3 filtering
    and deduplication execute genuinely end-to-end.
    """
    train_records: list[dict[str, Any]] = []
    val_by_domain: dict[str, list[dict[str, Any]]] = {
        "python": [],
        "c_cpp": [],
        "javascript": [],
        "math": [],
        "science": [],
    }

    total_per_domain = train_per_domain + val_per_domain
    for idx in range(total_per_domain):
        split_is_val = idx >= train_per_domain
        k = idx + 1

        py_doc = {
            "domain": "python",
            "filename": f"algo_{k}.py",
            "source": "synthetic://python",
            "text": (
                f"def compute_series_{k}(n: int) -> float:\n"
                f'    """Compute harmonic-scaled polynomial sum for index {k}."""\n'
                f"    total = 0.0\n"
                f"    for i in range(1, n + {k}):\n"
                f"        total += (i * i + {k}) / (i + {k % 7 + 1})\n"
                f"    return total\n\n"
                f"def verify_series_{k}() -> bool:\n"
                f"    return compute_series_{k}(5) > {k * 0.1:.2f}\n"
            ),
        }
        cpp_doc = {
            "domain": "c_cpp",
            "filename": f"vec_{k}.cpp",
            "source": "synthetic://cpp",
            "text": (
                f"#include <vector>\n"
                f"// Accumulate weighted vector elements for case {k}.\n"
                f"int weighted_sum_{k}(const std::vector<int>& values) {{\n"
                f"    int acc = {k};\n"
                f"    for (size_t i = 0; i < values.size(); ++i) {{\n"
                f"        acc += values[i] * static_cast<int>(i + {k % 5 + 1});\n"
                f"    }}\n"
                f"    return acc;\n"
                f"}}\n"
            ),
        }
        js_doc = {
            "domain": "javascript",
            "filename": f"math_{k}.js",
            "source": "synthetic://js",
            "text": (
                f"// Iterative polynomial evaluator for variant {k}.\n"
                f"export function hornerEval{k}(coeffs, x) {{\n"
                f"  let result = 0;\n"
                f"  for (let i = coeffs.length - 1; i >= 0; i -= 1) {{\n"
                f"    result = result * x + coeffs[i] + {k % 9};\n"
                f"  }}\n"
                f"  return result;\n"
                f"}}\n"
            ),
        }
        math_doc = {
            "domain": "math",
            "filename": None,
            "source": "synthetic://math",
            "text": (
                f"Theorem {k}: Consider the quadratic equation $f(x) = x^2 + {k}x + {k + 2} = 0$. "
                f"By the quadratic formula, its roots satisfy $x = \\frac{{-{k} \\pm \\sqrt{{{k}^2 - 4({k + 2})}}}}{{2}}$. "
                f"The derivative is $f'(x) = 2x + {k}$, so the minimum occurs at $x = -\\frac{{{k}}}{{2}}$. "
                f"The integral $\\int_0^{{1}} f(x) dx = \\frac{{1}}{{3}} + \\frac{{{k}}}{{2}} + {k + 2}$."
            ),
        }
        sci_doc = {
            "domain": "science",
            "filename": None,
            "source": "synthetic://science",
            "text": (
                f"Derivation {k}: A particle of mass $m = {k}$ kg moves with velocity $v = {k + 3}$ m/s "
                f"under constant force $F = m a$. Its kinetic energy equation is $K = \\frac{{1}}{{2}} m v^2 = {0.5 * k * (k + 3) ** 2:.1f}$ J. "
                f"Probability density and matrix operator normalization follow $\\int |\\psi(x)|^2 dx = 1$."
            ),
        }

        for domain, doc in (
            ("python", py_doc),
            ("c_cpp", cpp_doc),
            ("javascript", js_doc),
            ("math", math_doc),
            ("science", sci_doc),
        ):
            if split_is_val:
                val_by_domain[domain].append(doc)
            else:
                train_records.append(doc)

    # Inject a few negative-blocklist fluff docs & exact duplicate to verify filtering/dedup.
    train_records.append(
        {
            "domain": "science",
            "filename": None,
            "source": "synthetic://fluff",
            "text": (
                "Preheat the oven to 350 degrees. Stir in two tablespoons of olive oil "
                "and two cups of flour with minced garlic on a baking sheet for 20 minutes."
            ),
        }
    )
    train_records.append(dict(train_records[0]))  # exact duplicate
    return train_records, val_by_domain


def _synthetic_sft_examples() -> list[dict[str, Any]]:
    """Build tiny verifiable synthetic STEM & code SFT examples."""
    short_sys = "You are a STEM assistant."
    return [
        {
            "domain": "python",
            "system_prompt": short_sys,
            "instruction": "Write a Python function add(a, b) returning a + b.",
            "thinking": "Return a + b directly in O(1) time.",
            "response": "```python\ndef add(a, b):\n    return a + b\n```",
            "test_code": "assert add(2, 3) == 5\nassert add(-1, 1) == 0",
        },
        {
            "domain": "python",
            "system_prompt": short_sys,
            "instruction": "Write a Python function factorial(n) for non-negative integers.",
            "thinking": "Use an iterative loop from 2 to n.",
            "response": (
                "```python\ndef factorial(n):\n"
                "    out = 1\n"
                "    for i in range(2, n + 1):\n"
                "        out *= i\n"
                "    return out\n```"
            ),
            "test_code": "assert factorial(0) == 1\nassert factorial(5) == 120",
        },
        {
            "domain": "math",
            "system_prompt": short_sys,
            "instruction": "Solve 3x + 6 = 15 for x.",
            "thinking": "Subtract 6 to get 3x = 9, then divide by 3.",
            "response": "We have $3x = 9$, so $x = \\boxed{3}$.",
            "ref": "3",
        },
        {
            "domain": "math",
            "system_prompt": short_sys,
            "instruction": "Compute the derivative of f(x) = x^2 at x = 4.",
            "thinking": "f'(x) = 2x, evaluate at x = 4.",
            "response": "$f'(4) = 2(4) = \\boxed{8}$.",
            "ref": "8",
        },
    ]


# ---------------------------------------------------------------------------
# Hugging Face Streaming Helper (Open Ungated with Automatic Fallback)
# ---------------------------------------------------------------------------

def _iter_hf_domain_records(
    domain: str,
    mixture: DataMixtureConfig,
    *,
    max_docs: int,
    probe_report: Mapping[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream up to ``max_docs`` records for a domain with gated/error fallback."""
    import datasets as hf_datasets  # type: ignore[import-not-found]

    candidates = mixture.datasets.get(domain, [])
    if not candidates:
        _log(f"Stage HF stream: no candidates configured for domain={domain}")
        return

    # Build ordered list: skip candidates already probed as gated/unavailable.
    probed_status: dict[tuple[str, str | None], dict[str, Any]] = {}
    if probe_report and domain in probe_report:
        for pr in probe_report[domain].get("probes", []):
            probed_status[(pr.get("dataset"), pr.get("config"))] = pr

    yielded = 0
    for cand in candidates:
        if yielded >= max_docs:
            return
        key = (cand.name, cand.config)
        pr = probed_status.get(key)
        if pr is not None and not pr.get("accessible"):
            _log(
                f"  Skipping {domain} candidate {cand.name} ({cand.config}): "
                f"status={pr.get('status')}"
            )
            continue

        try:
            _log(f"  Streaming {domain} from {cand.name} (config={cand.config}, split={cand.split})")
            if cand.config and cand.config.startswith("data/"):
                ds = hf_datasets.load_dataset(
                    cand.name,
                    data_dir=cand.config,
                    split=cand.split,
                    streaming=True,
                )
            else:
                ds = hf_datasets.load_dataset(
                    cand.name,
                    name=cand.config,
                    split=cand.split,
                    streaming=True,
                )
            text_field = cand.text_field
            empty_streak = 0
            for row in ds:
                if yielded >= max_docs:
                    _log(
                        f"  Completed domain={domain}: yielded {yielded}/{max_docs} docs "
                        f"(last source={cand.name}, config={cand.config})"
                    )
                    return
                text = str(row.get(text_field, "") or "")
                if not text:
                    empty_streak += 1
                    if empty_streak >= 20:
                        _log(
                            f"  WARNING: {domain} candidate {cand.name} (config={cand.config}) "
                            f"hit {empty_streak} consecutive empty rows for text_field={text_field!r}; "
                            f"available keys={list(row.keys())[:10]}. Falling back to next candidate."
                        )
                        break
                    continue
                empty_streak = 0
                filename = row.get("path") or row.get("filename") or row.get("file_path")
                yield {
                    "text": text,
                    "domain": domain,
                    "filename": str(filename) if filename is not None else None,
                    "source": cand.name,
                }
                yielded += 1
                if yielded % 1000 == 0:
                    _log(
                        f"  Stream progress {domain}: yielded {yielded}/{max_docs} docs "
                        f"from {cand.name} (config={cand.config})"
                    )
        except Exception as exc:
            _log(
                f"  Fallback triggered for {domain} candidate {cand.name} ({cand.config}): "
                f"{type(exc).__name__}: {exc}"
            )
            continue

    if yielded == 0:
        _log(f"  WARNING: 0 documents streamed for domain={domain} across all candidates.")
    else:
        _log(f"  Completed domain={domain}: yielded {yielded}/{max_docs} docs across candidates.")


# ---------------------------------------------------------------------------
# Stage 0: Environment & T4 Readiness Check
# ---------------------------------------------------------------------------

def run_stage_0(
    *,
    drive_dir: Path,
    work_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    _log("=== Stage 0: Environment, VRAM Math & Drive R/W Check ===")
    set_global_seed(seed)
    drive_artifacts = drive_dir / "artifacts"
    drive_artifacts.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    report = collect_env_report(drive_dir=str(drive_dir))
    assert report["compute"]["use_bf16"] is False, (
        "CRITICAL: use_bf16 MUST remain False (Turing sm_75 T4 policy)."
    )

    out_path = drive_artifacts / "env_report.json"
    _atomic_write_json(out_path, report)

    compute = report["compute"]
    vram = report["vram_budget"]
    _log(
        f"Stage 0 saved {out_path} | cuda={compute['cuda_available']} "
        f"| gpu={compute['gpu_name']} | use_bf16={compute['use_bf16']} "
        f"| static_vram={vram['static_fp32_adamw8bit_gib']:.3f}/{vram['t4_peak_budget_gib']:.1f} GiB"
    )
    return report


# ---------------------------------------------------------------------------
# Stage 1: Domain-Specific BPE Tokenizer
# ---------------------------------------------------------------------------

def run_stage_1(
    *,
    drive_dir: Path,
    work_dir: Path,
    data_config: Path,
    tiny_e2e_test: bool = False,
    tokenizer_docs_per_domain: int = 2000,
) -> dict[str, Any]:
    _log("=== Stage 1: 32,768-Vocab STEM & Code BPE Tokenizer ===")
    drive_tok_dir = drive_dir / "tokenizer"
    local_tok_dir = work_dir / "tokenizer"
    drive_tok_file = drive_tok_dir / "tokenizer.json"

    if drive_tok_file.is_file():
        _log(f"Found existing tokenizer at {drive_tok_file} — skipping training (resume).")
        tok = STEMTokenizer.load(drive_tok_dir)
        verify_special_tokens(tok.raw, SPECIAL_TOKENS)
        fertility = evaluate_fertility(tok, list(ROUND_TRIP_PROBES))
        if fertility["round_trip_failures"] != 0:
            raise RuntimeError(
                f"Existing tokenizer failed round-trip check: {fertility['round_trip_failures']} failures"
            )
        _copy_tokenizer_dir(drive_tok_dir, local_tok_dir)
        return {
            "skipped": True,
            "vocab_size": tok.vocab_size,
            "sha256": tokenizer_sha256(drive_tok_file),
            "round_trip_accuracy": fertility["round_trip_accuracy"],
            "tokenizer_dir": str(drive_tok_dir),
        }

    vocab_size = TINY_MODEL_CONFIG.vocab_size if tiny_e2e_test else 32768
    min_freq = 1 if tiny_e2e_test else 2

    if tiny_e2e_test:
        train_recs, val_by_domain = _generate_synthetic_records(train_per_domain=16, val_per_domain=4)
        texts: list[str] = [r["text"] for r in train_recs]
        for dom_recs in val_by_domain.values():
            texts.extend(r["text"] for r in dom_recs)
        texts.extend(ROUND_TRIP_PROBES)
        corpus_iter: Iterable[str] = texts
    else:
        mixture = load_data_mixture(data_config)
        _log("Probing candidate HF datasets for Stage 1 tokenizer corpus...")
        probe_report = resolve_domain_datasets(mixture)

        def _tok_corpus_gen() -> Iterator[str]:
            yield from ROUND_TRIP_PROBES
            for domain in ("python", "c_cpp", "javascript", "math", "science"):
                for rec in _iter_hf_domain_records(
                    domain,
                    mixture,
                    max_docs=tokenizer_docs_per_domain,
                    probe_report=probe_report,
                ):
                    yield rec["text"]

        corpus_iter = _tok_corpus_gen()

    _log(f"Training Byte-Level BPE tokenizer (vocab_size={vocab_size}, min_frequency={min_freq})...")
    raw_tok = train_tokenizer(
        corpus_iter,
        output_dir=local_tok_dir,
        vocab_size=vocab_size,
        min_frequency=min_freq,
    )
    verify_special_tokens(raw_tok, SPECIAL_TOKENS)
    tok = STEMTokenizer(raw_tok)
    fertility = evaluate_fertility(tok, list(ROUND_TRIP_PROBES))
    if fertility["round_trip_failures"] != 0:
        raise RuntimeError(
            f"Tokenizer round-trip verification FAILED ({fertility['round_trip_failures']} failures)"
        )

    _copy_tokenizer_dir(local_tok_dir, drive_tok_dir)
    sha = tokenizer_sha256(drive_tok_file)
    report = {
        "skipped": False,
        "vocab_size": tok.vocab_size,
        "sha256": sha,
        "round_trip_accuracy": fertility["round_trip_accuracy"],
        "tokens_per_char": round(fertility["tokens_per_char"], 4),
        "tokenizer_dir": str(drive_tok_dir),
    }
    _atomic_write_json(drive_dir / "artifacts" / "tokenizer_report.json", report)
    _log(
        f"Stage 1 complete | vocab={tok.vocab_size} | sha256={sha[:12]}... "
        f"| round_trip={fertility['round_trip_accuracy']:.4f}"
    )
    return report


# ---------------------------------------------------------------------------
# Stage 3: Curated Filtering, Dedup & uint16 Shard Packing
# ---------------------------------------------------------------------------

def _write_val_shards_by_domain(
    *,
    val_records_by_domain: Mapping[str, Sequence[Mapping[str, Any]]],
    val_root: Path,
    mixture: DataMixtureConfig,
    tokenizer: STEMTokenizer,
    tok_sha: str,
    deduper: ExactAndNearDeduplicator,
    audit: AuditSampleWriter,
) -> dict[str, int]:
    """Filter, dedup (shared with train for zero leakage), and pack per-domain val shards."""
    domain_tokens: dict[str, int] = {}
    for domain, records in val_records_by_domain.items():
        if not records:
            continue
        dom_dir = val_root / domain
        writer = ShardWriter(
            output_dir=dom_dir,
            shard_tokens=max(1024, mixture.filters.shard_tokens),
            prefix=f"val_{domain}",
            tokenizer_sha256=tok_sha,
            special_tokens=mixture.special_tokens,
        )
        try:
            for rec in records:
                text = str(rec.get("text", "") or "")
                filename = rec.get("filename")
                source = rec.get("source")
                fres = filter_document(
                    text=text,
                    domain=domain,
                    filename=filename,
                    config=mixture.filters,
                    allowed_extensions=mixture.allowed_extensions,
                    signals=mixture.stem_positive_signals,
                )
                if not fres.kept:
                    writer.record_rejection(fres.reason)
                    audit.record(text=text, kept=False, domain=fres.domain, reason=fres.reason, source=source)
                    continue
                unique, dup_reason = deduper.check_and_add(text)
                if not unique:
                    writer.record_rejection(dup_reason)
                    audit.record(text=text, kept=False, domain=fres.domain, reason=dup_reason, source=source)
                    continue
                ids = tokenizer.encode(text, add_special_tokens=False)
                writer.add_document(ids, domain=fres.domain, source_dataset=source)
                audit.record(text=text, kept=True, domain=fres.domain, reason=fres.reason, score=fres.score, source=source)
        finally:
            writer.close()
        domain_tokens[domain] = writer.manifest_dict()["total_tokens"]
    return domain_tokens


def run_stage_3(
    *,
    drive_dir: Path,
    work_dir: Path,
    data_config: Path,
    target_tokens: int,
    tiny_e2e_test: bool = False,
) -> dict[str, Any]:
    _log("=== Stage 3: Filter (0% Fluff), Dedup (SHA-256 + MinHash LSH) & uint16 Shards ===")
    mixture = load_data_mixture(data_config)

    # Locate tokenizer on local SSD or Drive.
    local_tok_dir = work_dir / "tokenizer"
    drive_tok_dir = drive_dir / "tokenizer"
    if not (local_tok_dir / "tokenizer.json").is_file() and (drive_tok_dir / "tokenizer.json").is_file():
        _copy_tokenizer_dir(drive_tok_dir, local_tok_dir)
    if not (local_tok_dir / "tokenizer.json").is_file():
        raise FileNotFoundError(
            f"Tokenizer not found at {local_tok_dir} or {drive_tok_dir}. Run Stage 1 first."
        )

    tok = STEMTokenizer.load(local_tok_dir)
    tok_sha = tokenizer_sha256(local_tok_dir)

    shard_dir = work_dir / "shards"
    val_root = work_dir / "val_shards"
    audit_path = work_dir / "artifacts" / "data_audit_sample.jsonl"
    drive_artifacts = drive_dir / "artifacts"
    drive_artifacts.mkdir(parents=True, exist_ok=True)

    manifest_file = shard_dir / "manifest.json"
    if manifest_file.is_file() and not tiny_e2e_test:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if manifest.get("total_tokens", 0) > 0 and manifest.get("tokenizer_sha256") == tok_sha:
            _log(
                f"Reusing existing local shards at {shard_dir} "
                f"(tokens={manifest['total_tokens']:,})."
            )
            _atomic_copy_file(manifest_file, drive_artifacts / "manifest.json")
            if audit_path.is_file():
                _atomic_copy_file(audit_path, drive_artifacts / "data_audit_sample.jsonl")
            return {"skipped": True, "manifest_path": str(manifest_file), "manifest": manifest}

    if tiny_e2e_test:
        train_records, val_by_domain = _generate_synthetic_records(train_per_domain=16, val_per_domain=4)
        # Use a slightly smaller shard size in tiny E2E to test cleanly.
        tiny_filters = dataclasses.replace(
            mixture.filters,
            shard_tokens=50_000,
            val_tokens_target=512,
            audit_kept_samples=20,
            audit_rejected_samples=20,
        )
        tiny_mixture = dataclasses.replace(mixture, filters=tiny_filters)

        # Shared deduper ensures zero train/val leakage.
        deduper = ExactAndNearDeduplicator(
            ngram=tiny_filters.minhash_ngram,
            num_perm=tiny_filters.minhash_num_perm,
            threshold=tiny_filters.minhash_threshold,
            window_size=tiny_filters.dedup_window_size,
        )
        audit = AuditSampleWriter(
            output_path=audit_path,
            max_kept=tiny_filters.audit_kept_samples,
            max_rejected=tiny_filters.audit_rejected_samples,
        )
        val_tokens_map = _write_val_shards_by_domain(
            val_records_by_domain=val_by_domain,
            val_root=val_root,
            mixture=tiny_mixture,
            tokenizer=tok,
            tok_sha=tok_sha,
            deduper=deduper,
            audit=audit,
        )

        # Run train shards through src.data.run_streaming_pipeline
        # (passing synthetic records_iter, including fluff & duplicate to exercise gates).
        pipeline_summary = run_streaming_pipeline(
            mixture=tiny_mixture,
            output_dir=shard_dir,
            tokenizer=tok.raw,
            tokenizer_sha256=tok_sha,
            audit_path=audit_path,
            records_iter=train_records,
            prefix="train",
        )
        _atomic_copy_file(Path(pipeline_summary["manifest_path"]), drive_artifacts / "manifest.json")
        if audit_path.is_file():
            _atomic_copy_file(audit_path, drive_artifacts / "data_audit_sample.jsonl")
        _log(
            f"Stage 3 (tiny) complete | train_tokens={pipeline_summary['manifest']['total_tokens']:,} "
            f"| kept={pipeline_summary['manifest']['kept_count']} "
            f"| rejected={pipeline_summary['manifest']['rejected_count']} "
            f"| val_domains={val_tokens_map}"
        )
        return {
            "skipped": False,
            "manifest_path": pipeline_summary["manifest_path"],
            "audit_path": str(audit_path),
            "manifest": pipeline_summary["manifest"],
            "dedup": pipeline_summary["dedup"],
            "val_domain_tokens": val_tokens_map,
        }

    # Full Colab streaming mode: allocate target token budget per domain according to mixture.
    _log(f"Streaming & packing target={target_tokens:,} tokens (+ held-out val shards) onto {shard_dir}...")
    probe_report = resolve_domain_datasets(mixture)
    _atomic_write_json(drive_artifacts / "dataset_probes.json", probe_report)

    active_domains = [d for d, w in mixture.target_mixture.items() if w > 0.0]
    val_total_target = mixture.filters.val_tokens_target
    cfg = mixture.filters

    deduper = ExactAndNearDeduplicator(
        ngram=cfg.minhash_ngram,
        num_perm=cfg.minhash_num_perm,
        threshold=cfg.minhash_threshold,
        window_size=cfg.dedup_window_size,
    )
    audit = AuditSampleWriter(
        output_path=audit_path,
        max_kept=cfg.audit_kept_samples,
        max_rejected=cfg.audit_rejected_samples,
    )
    train_writer = ShardWriter(
        output_dir=shard_dir,
        shard_tokens=cfg.shard_tokens,
        prefix="shard",
        tokenizer_sha256=tok_sha,
        special_tokens=mixture.special_tokens,
    )

    val_domain_tokens: dict[str, int] = {}
    try:
        for domain in active_domains:
            share = mixture.target_mixture[domain]
            dom_train_target = max(1, int(round(target_tokens * share)))
            dom_val_target = max(2048, int(round(val_total_target * share)))
            # Generous doc cap; stops early once token quotas are met.
            max_docs_cap = max(50_000, int((dom_train_target + dom_val_target) / 60))

            dom_val_dir = val_root / domain
            val_writer = ShardWriter(
                output_dir=dom_val_dir,
                shard_tokens=max(cfg.shard_tokens, dom_val_target),
                prefix=f"val_{domain}",
                tokenizer_sha256=tok_sha,
                special_tokens=mixture.special_tokens,
            )

            train_dom_toks = 0
            val_dom_toks = 0
            try:
                for rec in _iter_hf_domain_records(
                    domain,
                    mixture,
                    max_docs=max_docs_cap,
                    probe_report=probe_report,
                ):
                    if train_dom_toks >= dom_train_target and val_dom_toks >= dom_val_target:
                        break
                    text = rec["text"]
                    filename = rec["filename"]
                    source = rec["source"]

                    fres = filter_document(
                        text=text,
                        domain=domain,
                        filename=filename,
                        config=cfg,
                        allowed_extensions=mixture.allowed_extensions,
                        signals=mixture.stem_positive_signals,
                    )
                    if not fres.kept:
                        train_writer.record_rejection(fres.reason)
                        audit.record(text=text, kept=False, domain=fres.domain, reason=fres.reason, score=fres.score, source=source)
                        continue

                    unique, dup_reason = deduper.check_and_add(text)
                    if not unique:
                        train_writer.record_rejection(dup_reason)
                        audit.record(text=text, kept=False, domain=fres.domain, reason=dup_reason, score=fres.score, source=source)
                        continue

                    token_ids = tok.encode(text, add_special_tokens=False)
                    if val_dom_toks < dom_val_target:
                        added = val_writer.add_document(token_ids, domain=fres.domain, source_dataset=source)
                        val_dom_toks += added
                    else:
                        added = train_writer.add_document(token_ids, domain=fres.domain, source_dataset=source)
                        train_dom_toks += added

                    audit.record(text=text, kept=True, domain=fres.domain, reason=fres.reason, score=fres.score, source=source)
            finally:
                val_writer.close()

            val_domain_tokens[domain] = val_dom_toks
            _log(
                f"  Domain {domain:10s} packed | train_tokens={train_dom_toks:,} / {dom_train_target:,} "
                f"| val_tokens={val_dom_toks:,} / {dom_val_target:,}"
            )
    finally:
        manifest_path = train_writer.close()
        audit.write()

    _atomic_copy_file(manifest_path, drive_artifacts / "manifest.json")
    _atomic_copy_file(audit_path, drive_artifacts / "data_audit_sample.jsonl")

    manifest = train_writer.manifest_dict()
    _log(
        f"Stage 3 complete | total_train_tokens={manifest['total_tokens']:,} "
        f"| kept={manifest['kept_count']} | rejected={manifest['rejected_count']}"
    )
    return {
        "skipped": False,
        "manifest_path": str(manifest_path),
        "audit_path": str(audit_path),
        "manifest": manifest,
        "dedup": deduper.stats(),
        "val_domain_tokens": val_domain_tokens,
    }


# ---------------------------------------------------------------------------
# Stage 4a: Mandatory Smoke Test Gate + Kill-and-Resume Parity Check
# ---------------------------------------------------------------------------

def _load_step_records(metrics_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not metrics_path.is_file():
        return rows
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if "step" in rec and "event" not in rec:
            rows.append(rec)
    return rows


def run_stage_4_smoke(
    *,
    drive_dir: Path,
    work_dir: Path,
    model_config_path: Path,
    pretrain_config_path: Path,
    device_str: str = "auto",
    tiny_e2e_test: bool = False,
) -> dict[str, Any]:
    _log("=== Stage 4a: Mandatory Smoke Test Gate + Kill-and-Resume Parity ===")
    dev = torch.device("cpu") if tiny_e2e_test else resolve_device(device_str)
    assert_no_bf16_on_turing(dev, use_bf16=False)

    smoke_dir = work_dir / "smoke_100"
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    smoke_dir.mkdir(parents=True, exist_ok=True)

    shard_dir = work_dir / "shards"
    val_dir = work_dir / "val_shards"
    tok_path = work_dir / "tokenizer" / "tokenizer.json"
    tok_sha = sha256_file(tok_path) if tok_path.is_file() else ""

    if tiny_e2e_test:
        mcfg = TINY_MODEL_CONFIG
        smoke_steps = 10
        resume_step = 5
        settings_smoke = PretrainSettings(
            data_dir=str(shard_dir),
            val_data_dir=str(val_dir),
            output_dir=str(smoke_dir / "ckpt_smoke"),
            drive_checkpoint_dir=None,
            metrics_path=str(smoke_dir / "metrics_smoke.jsonl"),
            use_fp16=False,
            use_grad_scaler=False,
            peak_lr=5.0e-3,
            min_lr=1.0e-3,
            weight_decay=0.01,
            seq_len=32,
            micro_batch_size=2,
            grad_accum_steps=2,
            warmup_steps=2,
            max_steps=smoke_steps,
            use_gradient_checkpointing=False,
            chunked_ce_size=32,
            max_vram_gib=13.5,
            eval_interval=5,
            max_eval_batches=2,
            checkpoint_interval=5,
            checkpoint_minutes=20,
            max_full_checkpoints=2,
            save_fp16_snapshot=False,
            seed=42,
        )
        eff_seq_len = 32
        smoke_flag = False
    else:
        mcfg = load_model_config(model_config_path)
        base_settings = load_pretrain_settings(pretrain_config_path)
        mcfg.use_gradient_checkpointing = base_settings.use_gradient_checkpointing
        mcfg.chunked_ce_size = base_settings.chunked_ce_size
        smoke_steps = 100
        resume_step = 50
        settings_smoke = dataclasses.replace(
            base_settings,
            data_dir=str(shard_dir),
            val_data_dir=str(val_dir),
            output_dir=str(smoke_dir / "ckpt_smoke"),
            drive_checkpoint_dir=None,
            metrics_path=str(smoke_dir / "metrics_smoke.jsonl"),
            max_steps=smoke_steps,
        )
        eff_seq_len = min(base_settings.seq_len, 1024)
        smoke_flag = True

    with ShardDataset(shard_dir, seq_len=eff_seq_len, verify_checksum=False) as train_ds:
        val_ds_map = discover_val_datasets(val_dir, seq_len=eff_seq_len)
        try:
            # 1. Full smoke run
            _log(f"Running {smoke_steps}-step smoke test on device={dev}...")
            set_global_seed(settings_smoke.seed)
            model_smoke = LlamaForCausalLM(mcfg)
            smoke_summary = train_pretrain(
                model=model_smoke,
                dataset=train_ds,
                cfg=settings_smoke,
                val_datasets=val_ds_map or None,
                device=dev,
                max_steps_override=smoke_steps,
                smoke_100=smoke_flag,
                tokenizer_sha256=tok_sha,
            )
            del model_smoke

            # 2. Continuous run to resume_step + 1 (saving checkpoint at resume_step)
            cont_ckpt_dir = smoke_dir / "ckpt_cont"
            cont_metrics = smoke_dir / f"metrics_continuous_{resume_step + 1}.jsonl"
            settings_cont = dataclasses.replace(
                settings_smoke,
                output_dir=str(cont_ckpt_dir),
                metrics_path=str(cont_metrics),
                checkpoint_interval=resume_step,
            )
            _log(f"Running continuous {resume_step + 1}-step parity baseline (ckpt at step {resume_step})...")
            set_global_seed(settings_cont.seed)
            model_cont = LlamaForCausalLM(mcfg)
            train_pretrain(
                model=model_cont,
                dataset=train_ds,
                cfg=settings_cont,
                val_datasets=val_ds_map or None,
                device=dev,
                max_steps_override=resume_step + 1,
                smoke_100=smoke_flag,
                tokenizer_sha256=tok_sha,
            )
            del model_cont

            # 3. Kill-and-resume from step resume_step checkpoint to resume_step + 1
            ckpt_mid = cont_ckpt_dir / f"ckpt_step_{resume_step:06d}.pt"
            if not ckpt_mid.is_file():
                raise RuntimeError(f"Expected mid-run checkpoint at {ckpt_mid} for resume parity test.")
            res_metrics = smoke_dir / f"metrics_resumed_{resume_step + 1}.jsonl"
            settings_res = dataclasses.replace(
                settings_cont,
                metrics_path=str(res_metrics),
            )
            _log(f"Resuming fresh model from {ckpt_mid.name} to step {resume_step + 1}...")
            model_res = LlamaForCausalLM(mcfg)
            train_pretrain(
                model=model_res,
                dataset=train_ds,
                cfg=settings_res,
                val_datasets=val_ds_map or None,
                device=dev,
                resume_path=ckpt_mid,
                max_steps_override=resume_step + 1,
                smoke_100=smoke_flag,
                tokenizer_sha256=tok_sha,
            )
            del model_res
        finally:
            for ds in val_ds_map.values():
                ds.close()

    # Enforce mandatory smoke gate criteria
    smoke_rows = _load_step_records(Path(settings_smoke.metrics_path))
    cont_rows = _load_step_records(cont_metrics)
    res_rows = _load_step_records(res_metrics)

    failures: list[str] = []
    if len(smoke_rows) != smoke_steps:
        failures.append(f"Expected {smoke_steps} smoke steps, got {len(smoke_rows)}")

    losses = [r["loss"] for r in smoke_rows if r.get("loss") is not None]
    if len(losses) != len(smoke_rows) or not all(math.isfinite(x) for x in losses):
        failures.append(f"NaN/Inf loss encountered ({len(losses)}/{len(smoke_rows)} finite)")

    if losses and not (losses[-1] < losses[0]):
        failures.append(
            f"Loss did not trend downward: first={losses[0]:.4f}, last={losses[-1]:.4f}"
        )

    low_scale_steps = [r for r in smoke_rows if r.get("scaler_scale", 1.0) < 1.0]
    if len(low_scale_steps) >= 5:
        failures.append(f"GradScaler collapsed below 1.0 on {len(low_scale_steps)} steps")

    peak_vram = max((float(r.get("vram_gb", 0.0)) for r in smoke_rows), default=0.0)
    if peak_vram > 13.5:
        failures.append(f"Peak VRAM {peak_vram:.3f} GiB exceeded 13.5 GiB limit")

    cont_target = [r for r in cont_rows if r["step"] == resume_step + 1]
    res_target = [r for r in res_rows if r["step"] == resume_step + 1]
    resume_diff: float | None = None
    if not cont_target or not res_target:
        failures.append(f"Missing step {resume_step + 1} record in resume parity check")
    else:
        c_loss = float(cont_target[-1]["loss"])
        r_loss = float(res_target[-1]["loss"])
        resume_diff = abs(c_loss - r_loss)
        if not (resume_diff < 1e-2):
            failures.append(
                f"Step-{resume_step + 1} resume parity diff {resume_diff:.6e} >= 1e-2 "
                f"(cont={c_loss:.6f}, resumed={r_loss:.6f})"
            )

    report = {
        "passed": len(failures) == 0,
        "device": str(dev),
        "smoke_steps": smoke_steps,
        "resume_check_step": resume_step,
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "peak_vram_gib": round(peak_vram, 4),
        "max_vram_limit_gib": 13.5,
        "sustained_tok_per_sec": smoke_summary["sustained_tok_per_sec"],
        "resume_step_diff": resume_diff,
        "scaler_low_steps": len(low_scale_steps),
        "failures": failures,
    }
    _atomic_write_json(drive_dir / "artifacts" / "smoke_gate_report.json", report)

    if failures:
        msg = "STAGE 4a SMOKE GATE FAILED — aborting cleanly:\n  - " + "\n  - ".join(failures)
        _log(msg)
        raise RuntimeError(msg)

    _log(
        f"Stage 4a SMOKE GATE PASSED | loss={losses[0]:.4f}->{losses[-1]:.4f} "
        f"| peak_vram={peak_vram:.3f} GiB | resume_diff={resume_diff:.2e}"
    )
    return report


# ---------------------------------------------------------------------------
# Stage 4b: Milestone A Unattended Resumable Pretraining
# ---------------------------------------------------------------------------

def run_stage_4_milestone_a(
    *,
    drive_dir: Path,
    work_dir: Path,
    model_config_path: Path,
    pretrain_config_path: Path,
    target_tokens: int,
    device_str: str = "auto",
    tiny_e2e_test: bool = False,
) -> dict[str, Any]:
    _log(f"=== Stage 4b: Milestone A Pretraining (target_tokens={target_tokens:,}) ===")
    dev = torch.device("cpu") if tiny_e2e_test else resolve_device(device_str)
    assert_no_bf16_on_turing(dev, use_bf16=False)

    shard_dir = work_dir / "shards"
    val_dir = work_dir / "val_shards"
    local_ckpt_dir = work_dir / "checkpoints" / "pretrain"
    drive_ckpt_dir = drive_dir / "checkpoints"
    local_ckpt_dir.mkdir(parents=True, exist_ok=True)
    drive_ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = work_dir / "artifacts" / "pretrain_metrics.jsonl"
    tok_path = work_dir / "tokenizer" / "tokenizer.json"
    tok_sha = sha256_file(tok_path) if tok_path.is_file() else ""

    if tiny_e2e_test:
        mcfg = TINY_MODEL_CONFIG
        settings = PretrainSettings(
            data_dir=str(shard_dir),
            val_data_dir=str(val_dir),
            output_dir=str(local_ckpt_dir),
            drive_checkpoint_dir=str(drive_ckpt_dir),
            metrics_path=str(metrics_path),
            use_fp16=False,
            use_grad_scaler=False,
            peak_lr=3.0e-3,
            min_lr=5.0e-4,
            weight_decay=0.01,
            seq_len=32,
            micro_batch_size=2,
            grad_accum_steps=2,
            warmup_steps=1,
            max_steps=4,
            use_gradient_checkpointing=False,
            chunked_ce_size=32,
            max_vram_gib=13.5,
            eval_interval=2,
            max_eval_batches=2,
            checkpoint_interval=2,
            checkpoint_minutes=20,
            max_full_checkpoints=2,
            save_fp16_snapshot=True,
            seed=42,
        )
        eff_steps = 4
    else:
        mcfg = load_model_config(model_config_path)
        base_settings = load_pretrain_settings(pretrain_config_path)
        mcfg.use_gradient_checkpointing = base_settings.use_gradient_checkpointing
        mcfg.chunked_ce_size = base_settings.chunked_ce_size
        tokens_per_step = (
            base_settings.micro_batch_size
            * base_settings.grad_accum_steps
            * base_settings.seq_len
        )
        eff_steps = max(1, math.ceil(target_tokens / tokens_per_step))
        settings = dataclasses.replace(
            base_settings,
            data_dir=str(shard_dir),
            val_data_dir=str(val_dir),
            output_dir=str(local_ckpt_dir),
            drive_checkpoint_dir=str(drive_ckpt_dir),
            metrics_path=str(metrics_path),
            max_steps=eff_steps,
            checkpoint_interval=250,
            checkpoint_minutes=20,
        )

    # Auto-detect resume checkpoint on Drive (preferred) or local SSD.
    resume_path: Path | None = None
    drive_latest = drive_ckpt_dir / "latest.pt"
    local_latest = local_ckpt_dir / "latest.pt"
    if drive_latest.is_file():
        resume_path = drive_latest
        _log(f"Auto-resuming from Drive checkpoint: {resume_path}")
    elif local_latest.is_file():
        resume_path = local_latest
        _log(f"Auto-resuming from local checkpoint: {resume_path}")
    else:
        _log(f"Starting fresh Milestone A pretraining for {eff_steps} steps...")

    set_global_seed(settings.seed)
    model = LlamaForCausalLM(mcfg)
    _log(f"Initialized LlamaForCausalLM | exact_params={count_params(model):,} | device={dev}")

    with ShardDataset(shard_dir, seq_len=settings.seq_len, verify_checksum=False) as train_ds:
        val_ds_map = discover_val_datasets(val_dir, seq_len=settings.seq_len)
        try:
            summary = train_pretrain(
                model=model,
                dataset=train_ds,
                cfg=settings,
                val_datasets=val_ds_map or None,
                device=dev,
                resume_path=resume_path,
                max_steps_override=eff_steps,
                smoke_100=False,
                tokenizer_sha256=tok_sha,
            )
        finally:
            for ds in val_ds_map.values():
                ds.close()

    if metrics_path.is_file():
        _atomic_copy_file(metrics_path, drive_dir / "artifacts" / "pretrain_metrics.jsonl")
    _atomic_write_json(
        drive_dir / "artifacts" / "milestone_a_summary.json",
        {k: v for k, v in summary.items() if k != "losses"},
    )
    _log(
        f"Stage 4b complete | final_step={summary['final_step']} "
        f"| tokens_seen={summary['tokens_seen']:,} "
        f"| last_loss={summary['last_loss']}"
    )
    return summary


# ---------------------------------------------------------------------------
# Stage 5: Completion-Only SFT + Sandboxed Verification
# ---------------------------------------------------------------------------

def _resolve_base_pretrain_checkpoint(drive_dir: Path, work_dir: Path) -> Path | None:
    candidates = (
        drive_dir / "checkpoints" / "latest.pt",
        work_dir / "checkpoints" / "pretrain" / "latest.pt",
        work_dir / "smoke_100" / "ckpt_smoke" / "latest.pt",
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def _collect_full_sft_examples(sft_cfg_path: Path, max_examples: int = 2000) -> list[dict[str, Any]]:
    """Stream open STEM+code SFT examples from configs/sft_t4.yaml with fallback."""
    import datasets as hf_datasets  # type: ignore[import-not-found]

    raw = yaml.safe_load(sft_cfg_path.read_text(encoding="utf-8"))
    datasets_cfg = raw.get("datasets", {})
    collected: list[dict[str, Any]] = []
    per_domain_cap = max(1, max_examples // max(1, len(datasets_cfg)))

    for domain, candidates in datasets_cfg.items():
        dom_count = 0
        for cand in candidates:
            if dom_count >= per_domain_cap:
                break
            if cand.get("gated"):
                continue
            name = cand["name"]
            split = cand.get("split", "train")
            try:
                _log(f"  Streaming SFT {domain} from {name} ({split})")
                ds = hf_datasets.load_dataset(name, split=split, streaming=True)
                for row in ds:
                    if dom_count >= per_domain_cap:
                        break
                    instr = (
                        row.get("instruction")
                        or row.get("problem")
                        or row.get("question")
                        or row.get("prompt")
                        or row.get("message_1")
                    )
                    resp = (
                        row.get("output")
                        or row.get("solution")
                        or row.get("answer")
                        or row.get("response")
                        or row.get("message_2")
                    )
                    if not instr or not resp:
                        continue
                    collected.append(
                        {
                            "domain": domain,
                            "instruction": str(instr),
                            "response": str(resp),
                        }
                    )
                    dom_count += 1
            except Exception as exc:
                _log(f"  SFT fallback for {name}: {type(exc).__name__}: {exc}")
                continue
    return collected


def run_stage_5(
    *,
    drive_dir: Path,
    work_dir: Path,
    model_config_path: Path,
    sft_config_path: Path,
    device_str: str = "auto",
    tiny_e2e_test: bool = False,
) -> dict[str, Any]:
    _log("=== Stage 5: Completion-Only SFT + Sandboxed Verification ===")
    dev = torch.device("cpu") if tiny_e2e_test else resolve_device(device_str)
    if not tiny_e2e_test:
        assert_no_bf16_on_turing(dev, use_bf16=False)

    local_tok_dir = work_dir / "tokenizer"
    drive_tok_dir = drive_dir / "tokenizer"
    if not (local_tok_dir / "tokenizer.json").is_file() and (drive_tok_dir / "tokenizer.json").is_file():
        _copy_tokenizer_dir(drive_tok_dir, local_tok_dir)
    tok = STEMTokenizer.load(local_tok_dir)

    local_sft_dir = work_dir / "checkpoints" / "sft"
    drive_sft_dir = drive_dir / "checkpoints" / "sft"
    local_sft_dir.mkdir(parents=True, exist_ok=True)
    drive_sft_dir.mkdir(parents=True, exist_ok=True)

    if tiny_e2e_test:
        mcfg = TINY_MODEL_CONFIG
        examples = _synthetic_sft_examples()
        sft_cfg = SFTConfig(
            seq_len=256,
            micro_batch_size=2,
            grad_accum_steps=1,
            learning_rate=5.0e-4,
            min_learning_rate=1.0e-4,
            warmup_ratio=0.1,
            epochs=1,
            weight_decay=0.01,
            use_fp16=False,
            use_gradient_checkpointing=False,
            chunked_ce_size=32,
            eval_interval=2,
            checkpoint_interval=2,
            seed=42,
            output_dir=str(local_sft_dir),
        )
        max_steps = 2
    else:
        mcfg = load_model_config(model_config_path)
        sft_cfg = load_sft_config(sft_config_path)
        sft_cfg.output_dir = str(local_sft_dir)
        mcfg.dropout = sft_cfg.dropout
        mcfg.use_gradient_checkpointing = sft_cfg.use_gradient_checkpointing
        mcfg.chunked_ce_size = sft_cfg.chunked_ce_size
        local_sft_jsonl = Path(sft_cfg.data_path)
        if local_sft_jsonl.is_file():
            examples = [
                json.loads(line)
                for line in local_sft_jsonl.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            examples = _collect_full_sft_examples(sft_config_path, max_examples=2000)
        max_steps = None

    # Sandboxed verification pass for examples with verifiable tests/refs.
    verified_examples: list[dict[str, Any]] = []
    verify_passed = 0
    verify_checked = 0
    for ex in examples:
        dom = str(ex.get("domain", "")).lower()
        if "test_code" in ex:
            verify_checked += 1
            code = ex["response"]
            if "```" in code:
                parts = code.split("```")
                if len(parts) >= 3:
                    body = parts[1]
                    code = body.split("\n", 1)[1] if "\n" in body else body
            res = verify_sample(dom or "python", code, test_code=ex["test_code"])
            if res.passed:
                verify_passed += 1
                verified_examples.append(ex)
        elif "ref" in ex and dom == "math":
            verify_checked += 1
            res = verify_sample("math", ex["response"], ref=ex["ref"])
            if res.passed:
                verify_passed += 1
                verified_examples.append(ex)
        else:
            verified_examples.append(ex)

    if not verified_examples:
        raise RuntimeError("Stage 5: zero verified SFT examples available after sandbox check.")

    model = LlamaForCausalLM(mcfg)
    base_ckpt = _resolve_base_pretrain_checkpoint(drive_dir, work_dir)
    if base_ckpt is not None:
        _log(f"Loading pretrained base checkpoint: {base_ckpt}")
        payload = torch.load(base_ckpt, map_location="cpu", weights_only=False)
        state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        model.load_state_dict(state, strict=True)
    else:
        _log("WARNING: No pretrained checkpoint found; initializing SFT from random weights.")

    dataset = SFTDataset(
        examples=verified_examples,
        tokenizer=tok,
        max_seq_len=sft_cfg.seq_len,
        drop_empty_completion=True,
    )
    metrics_path = work_dir / "artifacts" / "sft_metrics.jsonl"
    summary = train_sft(
        model=model,
        train_dataset=dataset,
        cfg=sft_cfg,
        device=dev,
        max_steps=max_steps,
        metrics_path=metrics_path,
        use_adamw_8bit=(dev.type == "cuda"),
    )

    sft_ckpt = Path(summary["checkpoint_path"])
    if sft_ckpt.is_file():
        _atomic_copy_file(sft_ckpt, drive_sft_dir / sft_ckpt.name)

    report = {
        **summary,
        "base_checkpoint": str(base_ckpt) if base_ckpt is not None else None,
        "total_examples": len(examples),
        "verified_examples": len(verified_examples),
        "sandbox_checked": verify_checked,
        "sandbox_passed": verify_passed,
    }
    _atomic_write_json(drive_dir / "artifacts" / "sft_report.json", report)
    _log(
        f"Stage 5 complete | steps={summary['steps']} | final_loss={summary['final_loss']:.4f} "
        f"| sandbox={verify_passed}/{verify_checked}"
    )
    return report


# ---------------------------------------------------------------------------
# Stage 6: Evaluation, HF fp16 Export & Optional GGUF Quantization
# ---------------------------------------------------------------------------

@torch.no_grad()
def _greedy_generate(
    model: LlamaForCausalLM,
    tok: STEMTokenizer,
    prompt: str,
    device: torch.device,
    *,
    max_new_tokens: int = 32,
) -> str:
    """Run honest greedy decoding from the trained model (never fabricates outputs)."""
    model.eval()
    formatted = _format_prompt_prefix(prompt) + "<|assistant|>\n"
    ids = tok.encode(formatted, add_special_tokens=False)
    max_ctx = model.cfg.max_seq_len
    if len(ids) >= max_ctx:
        ids = ids[-(max_ctx - max(1, max_new_tokens)) :]

    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    eos_id = tok.special_token_id("<|eos|>")
    end_turn_id = tok.special_token_id("<|end_turn|>")
    generated: list[int] = []

    for _ in range(max_new_tokens):
        if input_ids.shape[1] >= max_ctx:
            break
        out = model(input_ids=input_ids, chunked_ce_size=0)
        next_id = int(torch.argmax(out.logits[0, -1, :]).item())
        if next_id in (eos_id, end_turn_id):
            break
        generated.append(next_id)
        next_tok = torch.tensor([[next_id]], dtype=torch.long, device=device)
        input_ids = torch.cat([input_ids, next_tok], dim=1)

    return tok.decode(generated, skip_special_tokens=True)


def _resolve_eval_checkpoint(drive_dir: Path, work_dir: Path) -> Path | None:
    candidates = (
        drive_dir / "checkpoints" / "sft" / "latest.pt",
        work_dir / "checkpoints" / "sft" / "latest.pt",
        drive_dir / "checkpoints" / "latest.pt",
        work_dir / "checkpoints" / "pretrain" / "latest.pt",
        work_dir / "smoke_100" / "ckpt_smoke" / "latest.pt",
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def run_stage_6(
    *,
    drive_dir: Path,
    work_dir: Path,
    model_config_path: Path,
    device_str: str = "auto",
    tiny_e2e_test: bool = False,
) -> dict[str, Any]:
    _log("=== Stage 6: Held-Out Eval, HF fp16 Export & Optional GGUF Quantization ===")
    dev = torch.device("cpu") if tiny_e2e_test else resolve_device(device_str)
    mcfg = TINY_MODEL_CONFIG if tiny_e2e_test else load_model_config(model_config_path)

    local_tok_dir = work_dir / "tokenizer"
    drive_tok_dir = drive_dir / "tokenizer"
    if not (local_tok_dir / "tokenizer.json").is_file() and (drive_tok_dir / "tokenizer.json").is_file():
        _copy_tokenizer_dir(drive_tok_dir, local_tok_dir)
    tok = STEMTokenizer.load(local_tok_dir)

    ckpt_path = _resolve_eval_checkpoint(drive_dir, work_dir)
    model = LlamaForCausalLM(mcfg)
    tokens_seen = 0
    if ckpt_path is not None:
        _log(f"Loading checkpoint for eval & export: {ckpt_path}")
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        model.load_state_dict(state, strict=True)
        if isinstance(payload, dict):
            tokens_seen = int(payload.get("tokens_seen", 0))
    else:
        _log("WARNING: No checkpoint found for Stage 6; evaluating fresh model weights.")

    model = model.to(dev)
    model.eval()

    # 1. Held-out perplexity per domain
    val_dir = work_dir / "val_shards"
    eval_seq_len = 32 if tiny_e2e_test else min(mcfg.max_seq_len, 1024)
    val_ds_map = discover_val_datasets(val_dir, seq_len=eval_seq_len)
    ppl_inputs: dict[str, np.ndarray] = {}
    try:
        for domain, ds in val_ds_map.items():
            if ds.total_tokens >= 2:
                cap = min(ds.total_tokens, 512 if tiny_e2e_test else 32_768)
                ppl_inputs[domain] = ds.get_tokens(0, cap)
    finally:
        for ds in val_ds_map.values():
            ds.close()

    ppl_report: dict[str, Any] = {}
    if ppl_inputs:
        ppl_report = evaluate_perplexity(model, ppl_inputs, seq_len=eval_seq_len, device=dev)

    # 2. Honest code & math evaluation via greedy model generation
    gen_fn: Callable[[str], str] = lambda prompt: _greedy_generate(
        model,
        tok,
        prompt,
        dev,
        max_new_tokens=16 if tiny_e2e_test else 128,
    )
    code_report = evaluate_code_tasks(TINY_EVAL_CODE_TASKS, gen_fn)
    math_report = evaluate_math_tasks(TINY_EVAL_MATH_TASKS, gen_fn)

    eval_metrics: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "checkpoint": str(ckpt_path) if ckpt_path is not None else None,
        "device": str(dev),
        "hardware": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "model_params": count_params(model),
        "tokens_seen": tokens_seen,
        "perplexity": ppl_report,
        "code": code_report,
        "math": math_report,
    }
    eval_report_path = drive_dir / "artifacts" / "eval_report.json"
    write_eval_report(eval_metrics, eval_report_path)
    _log(f"Wrote eval report: {eval_report_path}")

    # 3. Export HF fp16 safetensors (NEVER auto-pushes to HF Hub!)
    hf_export_dir = drive_dir / "exports" / "hf_fp16"
    export_hf_safetensors(
        model=model,
        model_cfg=mcfg,
        output_dir=hf_export_dir,
        tokenizer_dir=local_tok_dir,
        dtype="float16",
    )
    generate_model_card(eval_metrics, mcfg, hf_export_dir / "README.md")
    _log(f"Exported HF fp16 model.safetensors to {hf_export_dir} (HF Hub push NOT performed).")

    # 4. Optional GGUF quantization if cmake is available (skip in tiny E2E test).
    gguf_status = "skipped_tiny_e2e"
    if not tiny_e2e_test:
        if shutil.which("cmake") and shutil.which("bash"):
            script_path = REPO_ROOT / "scripts" / "quantize_gguf.sh"
            if script_path.is_file():
                _log("Detected cmake + bash — invoking scripts/quantize_gguf.sh...")
                env = dict(os.environ)
                env["HF_DIR"] = str(hf_export_dir)
                env["OUT_DIR"] = str(drive_dir / "exports")
                env["LLAMA_DIR"] = str(work_dir / "llama.cpp")
                env["RUN_SMOKE"] = "0"
                proc = subprocess.run(
                    ["bash", str(script_path)],
                    env=env,
                    check=False,
                )
                gguf_status = "completed" if proc.returncode == 0 else f"failed_exit_{proc.returncode}"
            else:
                gguf_status = "script_missing"
        else:
            gguf_status = "skipped_no_cmake"
            _log("Skipping GGUF quantization (cmake or bash not found on PATH).")

    result = {
        "eval_report_path": str(eval_report_path),
        "hf_export_dir": str(hf_export_dir),
        "safetensors_path": str(hf_export_dir / "model.safetensors"),
        "gguf_status": gguf_status,
        "hf_hub_pushed": False,
    }
    _log(f"Stage 6 complete | gguf_status={gguf_status} | safetensors={result['safetensors_path']}")
    return result


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unattended resumable end-to-end LLM-0.5B pipeline orchestrator."
    )
    parser.add_argument(
        "--drive-dir",
        type=Path,
        default=Path("/content/drive/MyDrive/llm-0.5b-scratch"),
        help="Persistent Drive directory for tokenizer, checkpoints, artifacts, and exports.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/content/work"),
        help="Fast local SSD directory for hot uint16 shards and temporary build artifacts.",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default="all",
        help="Comma-separated stages to run: 0,1,3,4_smoke,4_milestone_a,5,6 or 'all'.",
    )
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=100_000_000,
        help="Target pretraining tokens for Stage 3 streaming and Stage 4b Milestone A.",
    )
    parser.add_argument(
        "--tiny-e2e-test",
        action="store_true",
        help="Run fast CPU synthetic end-to-end test mode across selected stages.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto | cuda | cpu (forced to cpu in --tiny-e2e-test).",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=REPO_ROOT / "configs" / "model_0.5b.yaml",
        help="Path to model architecture YAML config.",
    )
    parser.add_argument(
        "--data-config",
        type=Path,
        default=REPO_ROOT / "configs" / "data_mixture.yaml",
        help="Path to Stage 3 data mixture YAML config.",
    )
    parser.add_argument(
        "--pretrain-config",
        type=Path,
        default=REPO_ROOT / "configs" / "pretrain_t4.yaml",
        help="Path to Stage 4 pretraining YAML config.",
    )
    parser.add_argument(
        "--sft-config",
        type=Path,
        default=REPO_ROOT / "configs" / "sft_t4.yaml",
        help="Path to Stage 5 SFT YAML config.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    stages = parse_stages(args.stages)

    drive_dir: Path = args.drive_dir
    work_dir: Path = args.work_dir
    drive_dir.mkdir(parents=True, exist_ok=True)
    (drive_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    _log(
        f"Starting pipeline | stages={stages} | tiny_e2e_test={args.tiny_e2e_test} "
        f"| target_tokens={args.target_tokens:,} | drive_dir={drive_dir} | work_dir={work_dir}"
    )

    stage_results: dict[str, Any] = {}
    for stage in stages:
        if stage == "0":
            stage_results["0"] = run_stage_0(drive_dir=drive_dir, work_dir=work_dir)
        elif stage == "1":
            stage_results["1"] = run_stage_1(
                drive_dir=drive_dir,
                work_dir=work_dir,
                data_config=args.data_config,
                tiny_e2e_test=args.tiny_e2e_test,
            )
        elif stage == "3":
            stage_results["3"] = run_stage_3(
                drive_dir=drive_dir,
                work_dir=work_dir,
                data_config=args.data_config,
                target_tokens=args.target_tokens,
                tiny_e2e_test=args.tiny_e2e_test,
            )
        elif stage == "4_smoke":
            stage_results["4_smoke"] = run_stage_4_smoke(
                drive_dir=drive_dir,
                work_dir=work_dir,
                model_config_path=args.model_config,
                pretrain_config_path=args.pretrain_config,
                device_str=args.device,
                tiny_e2e_test=args.tiny_e2e_test,
            )
        elif stage == "4_milestone_a":
            stage_results["4_milestone_a"] = run_stage_4_milestone_a(
                drive_dir=drive_dir,
                work_dir=work_dir,
                model_config_path=args.model_config,
                pretrain_config_path=args.pretrain_config,
                target_tokens=args.target_tokens,
                device_str=args.device,
                tiny_e2e_test=args.tiny_e2e_test,
            )
        elif stage == "5":
            stage_results["5"] = run_stage_5(
                drive_dir=drive_dir,
                work_dir=work_dir,
                model_config_path=args.model_config,
                sft_config_path=args.sft_config,
                device_str=args.device,
                tiny_e2e_test=args.tiny_e2e_test,
            )
        elif stage == "6":
            stage_results["6"] = run_stage_6(
                drive_dir=drive_dir,
                work_dir=work_dir,
                model_config_path=args.model_config,
                device_str=args.device,
                tiny_e2e_test=args.tiny_e2e_test,
            )

    elapsed = round(time.perf_counter() - t_start, 2)
    summary = {
        "status": "completed",
        "stages_run": stages,
        "tiny_e2e_test": bool(args.tiny_e2e_test),
        "elapsed_s": elapsed,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    _atomic_write_json(drive_dir / "artifacts" / "pipeline_summary.json", summary)
    _log(f"Pipeline completed successfully in {elapsed:.2f}s | stages={stages}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
