#!/usr/bin/env python3
"""Step 6 evaluation and raw sampling protocol for the 30M base model.

Implements:
1. Full held-out validation loss and perplexity over EVERY non-overlapping
   `seq_len` window in every discovered validation domain shard (no batch cap),
   plus macro mean loss and perplexity.
2. Raw base-model completion sampling (NO chat template) with strict prefix
   `[tag_id, 1] + tokenizer.encode(prompt).ids`, stopping at EOS token ID `2`,
   evaluated both greedily (temperature=0.0) and sampled (temperature=0.8,
   top_p=0.95) across the fixed domain prompt table with deterministic seeds.
3. Automated diagnostics:
   - Parse/compile rate over `--num-syntax-samples` sampled completions per
     code language (`py`: ast.parse; `js`: node --check if available;
     `c`: gcc -x c -fsyntax-only -; `cpp`: g++ -x c++ -fsyntax-only -).
   - Repetition rate: fraction of generated samples containing any 8-token
     n-gram occurring >= 3 times.
   - Exact-token copying check (when `--train-dir` is provided): checks every
     24-token slice from generated completions against training uint16 shards
     via vectorized 64-bit split-anchor hashing with exact 48-byte verification.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

# Ensure repository root is importable when executed directly as a script.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from tokenizers import Tokenizer

from src.config import ModelConfig, load_model_config
from src.data import ShardDataset

if TYPE_CHECKING:
    import torch
    from src.model import LlamaForCausalLM

BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2

DEFAULT_TEMPERATURE = 0.8
DEFAULT_TOP_P = 0.95
REPETITION_NGRAM = 8
REPETITION_MIN_COUNT = 3
COPY_WINDOW_TOKENS = 24
COPY_CHUNK_TOKENS = 4_000_000
COPY_MIX_CONST_U64 = 0x9E3779B97F4A7C15
U64_MASK = 0xFFFFFFFFFFFFFFFF

# Exact Step 6 fixed prompt table: domain -> (tag_id, tuple[prompt, ...])
PROMPT_TABLE: dict[str, tuple[int, tuple[str, ...]]] = {
    "py": (
        14,
        (
            "def is_prime(n):",
            "def binary_search(arr, target):",
            "class Stack:",
        ),
    ),
    "c": (
        15,
        (
            "#include <stdio.h>\nint factorial(int n) {",
            "void reverse_array(int *a, int n) {",
        ),
    ),
    "cpp": (
        16,
        (
            "#include <vector>\nint max_subarray(const std::vector<int>& v) {",
        ),
    ),
    "js": (
        17,
        (
            "function debounce(fn, ms) {",
            "const flattenDeep = (arr) => {",
        ),
    ),
    "math": (
        18,
        (
            "Problem: Solve 2x + 5 = 17.\nSolution:",
            "The derivative of x^2 sin(x) is",
        ),
    ),
    "sci": (
        19,
        (
            "Kinetic energy is defined as",
            "Photosynthesis is the process by which",
        ),
    ),
}

SYNTAX_LANGUAGES: tuple[str, ...] = ("py", "c", "cpp", "js")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_exp(value: float) -> float:
    if not math.isfinite(value):
        return float("inf") if value > 0 else float("nan")
    if value >= 709.78:
        return float("inf")
    return math.exp(value)


def _atomic_write_json(payload: Mapping[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(dict(payload), fh, indent=2, ensure_ascii=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)
    return path


def _load_model_from_checkpoint(
    checkpoint_path: Path,
    model_cfg: ModelConfig,
    device: torch.device,
) -> tuple[LlamaForCausalLM, dict[str, Any]]:
    import torch
    from src.model import LlamaForCausalLM

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, Mapping) and "model" in ckpt:
        state_dict = ckpt["model"]
        meta: dict[str, Any] = {
            "format": ckpt.get("format", "training_checkpoint"),
            "step": ckpt.get("step"),
            "tokens_seen": ckpt.get("tokens_seen"),
            "best_val_loss": ckpt.get("best_val_loss"),
            "lr": ckpt.get("lr"),
            "lr_scale": ckpt.get("lr_scale"),
            "tokenizer_sha256": ckpt.get("tokenizer_sha256", ""),
        }
    elif isinstance(ckpt, Mapping):
        state_dict = ckpt
        meta = {"format": "raw_state_dict"}
    else:
        raise TypeError(f"Unsupported checkpoint payload type: {type(ckpt).__name__}")

    model = LlamaForCausalLM(model_cfg)
    model.load_state_dict(state_dict, strict=True)
    if model_cfg.tie_word_embeddings:
        model.tie_weights()
    model = model.to(device=device)
    model.eval()
    return model, meta


def _detect_syntax_tools() -> dict[str, str | None]:
    return {
        "py": "ast.parse",
        "js": shutil.which("node"),
        "c": shutil.which("gcc"),
        "cpp": shutil.which("g++"),
    }


def _check_syntax(
    lang: str,
    code: str,
    tools: Mapping[str, str | None],
    timeout_s: float = 10.0,
) -> tuple[bool | None, str | None]:
    """Return (passed, error_message). Returns (None, reason) if tool is unavailable."""
    if lang == "py":
        try:
            ast.parse(code)
            return True, None
        except (SyntaxError, ValueError) as exc:
            return False, f"{type(exc).__name__}: {exc}"

    tool_path = tools.get(lang)
    if not tool_path:
        return None, f"tool_unavailable:{lang}"

    if lang == "js":
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".js", encoding="utf-8", delete=False
            ) as tmp:
                tmp.write(code)
                tmp_path = Path(tmp.name)
            proc = subprocess.run(
                [tool_path, "--check", str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode == 0:
                return True, None
            err = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()
            return False, err[:500]
        except subprocess.TimeoutExpired:
            return False, f"timeout_after_{timeout_s}s"
        except OSError as exc:
            return False, f"os_error: {exc}"
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    if lang in ("c", "cpp"):
        lang_flag = "c" if lang == "c" else "c++"
        try:
            proc = subprocess.run(
                [tool_path, "-x", lang_flag, "-fsyntax-only", "-"],
                input=code,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode == 0:
                return True, None
            err = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()
            return False, err[:500]
        except subprocess.TimeoutExpired:
            return False, f"timeout_after_{timeout_s}s"
        except OSError as exc:
            return False, f"os_error: {exc}"

    return None, f"unsupported_lang:{lang}"


# ---------------------------------------------------------------------------
# 1. Full Validation Loss per Domain
# ---------------------------------------------------------------------------

def run_full_validation(
    model: LlamaForCausalLM,
    val_dir: str | Path,
    *,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    use_fp16: bool,
    chunked_ce_size: int,
) -> dict[str, Any]:
    import torch
    from src.train_pretrain import discover_val_datasets

    if seq_len < 1:
        raise ValueError(f"--seq-len must be >= 1, got {seq_len}")
    if batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {batch_size}")

    val_ds_map = discover_val_datasets(val_dir, seq_len=seq_len)
    if not val_ds_map:
        raise FileNotFoundError(
            f"No validation shard datasets found under {val_dir!r} "
            "(expected manifest.json in val-dir or its immediate subdirectories)."
        )

    was_training = model.training
    model.eval()
    amp_enabled = use_fp16 and device.type == "cuda"

    per_domain: dict[str, dict[str, Any]] = {}
    skipped_domains: dict[str, str] = {}
    total_val_tokens = 0
    total_val_windows = 0

    try:
        with torch.no_grad():
            for domain_name in sorted(val_ds_map.keys()):
                ds = val_ds_map[domain_name]
                n_windows = (ds.total_tokens - 1) // seq_len if ds.total_tokens >= seq_len + 1 else 0
                if n_windows <= 0:
                    skipped_domains[domain_name] = (
                        f"too_few_tokens:{ds.total_tokens} (need >= {seq_len + 1})"
                    )
                    continue

                t0 = time.perf_counter()
                domain_nll = 0.0
                domain_pred_tokens = 0
                num_batches = 0

                for win_start in range(0, n_windows, batch_size):
                    win_end = min(win_start + batch_size, n_windows)
                    xs: list[np.ndarray] = []
                    ys: list[np.ndarray] = []
                    for w in range(win_start, win_end):
                        start = w * seq_len
                        chunk = ds.get_tokens(start, start + seq_len + 1)
                        xs.append(chunk[:-1])
                        ys.append(chunk[1:])

                    x = torch.from_numpy(np.stack(xs, axis=0).astype(np.int64)).to(
                        device, non_blocking=(device.type == "cuda")
                    )
                    y = torch.from_numpy(np.stack(ys, axis=0).astype(np.int64)).to(
                        device, non_blocking=(device.type == "cuda")
                    )

                    with torch.amp.autocast(
                        device_type=device.type,
                        dtype=torch.float16,
                        enabled=amp_enabled,
                    ):
                        out = model(input_ids=x, labels=y, chunked_ce_size=chunked_ce_size)

                    if out.loss is None:
                        raise RuntimeError("Model forward returned loss=None during validation.")

                    cur_pred = (win_end - win_start) * seq_len
                    batch_loss = float(out.loss.detach().to(torch.float64).item())
                    domain_nll += batch_loss * cur_pred
                    domain_pred_tokens += cur_pred
                    num_batches += 1

                elapsed_s = time.perf_counter() - t0
                mean_loss = domain_nll / domain_pred_tokens
                per_domain[domain_name] = {
                    "loss": mean_loss,
                    "perplexity": _safe_exp(mean_loss),
                    "num_tokens": domain_pred_tokens,
                    "shard_total_tokens": int(ds.total_tokens),
                    "num_windows": n_windows,
                    "num_batches": num_batches,
                    "elapsed_s": round(elapsed_s, 3),
                }
                total_val_tokens += domain_pred_tokens
                total_val_windows += n_windows
    finally:
        for ds in val_ds_map.values():
            ds.close()
        if was_training:
            model.train()

    if per_domain:
        macro_mean_loss = sum(d["loss"] for d in per_domain.values()) / len(per_domain)
        macro_perplexity = _safe_exp(macro_mean_loss)
    else:
        macro_mean_loss = None
        macro_perplexity = None

    return {
        "seq_len": seq_len,
        "batch_size": batch_size,
        "per_domain": per_domain,
        "macro_mean_loss": macro_mean_loss,
        "macro_perplexity": macro_perplexity,
        "total_val_tokens": total_val_tokens,
        "total_val_windows": total_val_windows,
        "skipped_domains": skipped_domains,
    }


# ---------------------------------------------------------------------------
# 2. Raw Base-Model Generation (NO chat template, KV-cached)
# ---------------------------------------------------------------------------

def _sample_next_tokens(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Select next token IDs of shape [B] from logits [B, V]."""
    import torch
    import torch.nn.functional as F

    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1)

    scaled = logits.to(torch.float32) / float(temperature)
    probs = F.softmax(scaled, dim=-1)

    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = (cumulative_probs - sorted_probs) > float(top_p)
        # Always retain the highest-probability token per row.
        remove_mask[:, 0] = False
        filtered_probs = sorted_probs.masked_fill(remove_mask, 0.0)
        denom = filtered_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        filtered_probs = filtered_probs / denom
        picked = torch.multinomial(filtered_probs, num_samples=1, generator=generator)
        return torch.gather(sorted_indices, dim=-1, index=picked).squeeze(-1)

    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def generate_batch_same_prefix(
    model: LlamaForCausalLM,
    prefix_ids: Sequence[int],
    *,
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    device: torch.device,
    use_fp16: bool,
    eos_token_id: int = EOS_TOKEN_ID,
) -> list[dict[str, Any]]:
    """Generate `num_samples` continuations sharing the exact same prefix (no padding)."""
    import torch

    if num_samples <= 0:
        return []
    if max_new_tokens <= 0:
        return [
            {
                "generated_ids": [],
                "stopped_at_eos": False,
                "num_new_tokens": 0,
                "seed": seed,
            }
            for _ in range(num_samples)
        ]

    amp_enabled = use_fp16 and device.type == "cuda"
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))

    input_ids = torch.tensor(list(prefix_ids), dtype=torch.long, device=device).unsqueeze(0)
    if num_samples > 1:
        input_ids = input_ids.expand(num_samples, -1).contiguous()

    finished = torch.zeros(num_samples, dtype=torch.bool, device=device)
    generated_steps: list[list[int]] = [[] for _ in range(num_samples)]
    stopped_flags = [False] * num_samples

    with torch.no_grad():
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            out = model(
                input_ids=input_ids,
                use_cache=True,
                chunked_ce_size=0,
            )
            past = out.past_key_values
            next_logits = out.logits[:, -1, :]

            for _ in range(max_new_tokens):
                next_tok = _sample_next_tokens(
                    next_logits,
                    temperature=temperature,
                    top_p=top_p,
                    generator=generator,
                )
                tok_list = next_tok.tolist()
                for i in range(num_samples):
                    if stopped_flags[i]:
                        continue
                    tid = int(tok_list[i])
                    if tid == eos_token_id:
                        stopped_flags[i] = True
                        finished[i] = True
                    else:
                        generated_steps[i].append(tid)

                if bool(finished.all().item()):
                    break

                step_input = next_tok.unsqueeze(1)
                out = model(
                    input_ids=step_input,
                    past_key_values=past,
                    use_cache=True,
                    chunked_ce_size=0,
                )
                past = out.past_key_values
                next_logits = out.logits[:, -1, :]

    return [
        {
            "generated_ids": ids,
            "stopped_at_eos": stopped_flags[i],
            "num_new_tokens": len(ids),
            "seed": int(seed),
        }
        for i, ids in enumerate(generated_steps)
    ]


# ---------------------------------------------------------------------------
# 3. Repetition & Exact 24-Token Copying Diagnostics
# ---------------------------------------------------------------------------

def has_ngram_loop(
    token_ids: Sequence[int],
    n: int = REPETITION_NGRAM,
    min_count: int = REPETITION_MIN_COUNT,
) -> bool:
    """Return True if any contiguous `n`-token slice appears >= `min_count` times."""
    if len(token_ids) < n:
        return False
    counts: Counter[tuple[int, ...]] = Counter()
    for i in range(len(token_ids) - n + 1):
        ng = tuple(token_ids[i : i + n])
        counts[ng] += 1
        if counts[ng] >= min_count:
            return True
    return False


def summarize_repetition(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(records)
    repeated = sum(1 for r in records if r.get("has_repetition_loop", False))
    return {
        "total_samples": total,
        "repeated_samples": repeated,
        "repetition_rate": (repeated / total) if total else None,
    }


def _split_anchor_hash_u64(arr_u64_a: int, arr_u64_b: int) -> int:
    return (arr_u64_a ^ ((arr_u64_b * COPY_MIX_CONST_U64) & U64_MASK)) & U64_MASK


def _discover_train_bin_files(train_dir: Path) -> list[Path]:
    if not train_dir.is_dir():
        raise FileNotFoundError(f"--train-dir does not exist or is not a directory: {train_dir}")

    manifest_path = train_dir / "manifest.json"
    if manifest_path.is_file():
        with ShardDataset(train_dir, seq_len=1, verify_checksum=False) as ds:
            files = [train_dir / meta["file"] for meta in ds.manifest.get("shards", [])]
            return files

    files = sorted(train_dir.glob("*.bin"))
    if not files:
        raise FileNotFoundError(f"No manifest.json or .bin shards found in {train_dir}")
    return files


def check_exact_token_copying(
    sample_records: Sequence[Mapping[str, Any]],
    train_dir: str | Path,
    tokenizer: Tokenizer,
    *,
    window_tokens: int = COPY_WINDOW_TOKENS,
    chunk_tokens: int = COPY_CHUNK_TOKENS,
    max_match_examples: int = 20,
) -> dict[str, Any]:
    """Check whether any `window_tokens` exact slice from completions appears in train shards.

    Uses a 64-bit split-anchor hash over ALL token offsets (0, 1, 2, 3 mod 4) via
    vectorized `np.searchsorted`, followed by exact 48-byte (`window_tokens` uint16)
    equality verification on every hash hit. Zero false negatives, bounded RAM.
    """
    t0 = time.perf_counter()
    train_path = Path(train_dir)
    bin_files = _discover_train_bin_files(train_path)

    # Index every unique 24-token slice from every sample.
    hash_to_slices: dict[int, dict[bytes, list[int]]] = {}
    sample_eligible = [False] * len(sample_records)
    sample_matched = [False] * len(sample_records)
    sample_hit_counts = [0] * len(sample_records)
    unique_slices = 0

    for s_idx, rec in enumerate(sample_records):
        gen_ids = rec.get("generated_ids", [])
        if len(gen_ids) < window_tokens:
            continue
        sample_eligible[s_idx] = True
        arr = np.asarray(gen_ids, dtype=np.uint16)
        raw = arr.tobytes()
        for pos in range(len(gen_ids) - window_tokens + 1):
            b_start = pos * 2
            sl = raw[b_start : b_start + window_tokens * 2]
            # First 4 tokens (bytes 0..8) and tokens 12..15 (bytes 24..32)
            a0 = int.from_bytes(sl[0:8], byteorder=sys.byteorder, signed=False)
            a3 = int.from_bytes(sl[24:32], byteorder=sys.byteorder, signed=False)
            h = _split_anchor_hash_u64(a0, a3)
            bucket = hash_to_slices.setdefault(h, {})
            if sl not in bucket:
                bucket[sl] = []
                unique_slices += 1
            bucket[sl].append(s_idx)

    if unique_slices == 0:
        return {
            "checked": True,
            "train_dir": str(train_path),
            "window_tokens": window_tokens,
            "train_tokens_scanned": 0,
            "num_shards_scanned": 0,
            "unique_completion_windows": 0,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "overall": _summarize_copying_subset(sample_records, sample_eligible, sample_matched),
            "by_group": _summarize_copying_by_group(sample_records, sample_eligible, sample_matched),
            "sample_matches": [],
        }

    sorted_hashes = np.sort(np.fromiter(hash_to_slices.keys(), dtype=np.uint64, count=len(hash_to_slices)))
    n_hashes = sorted_hashes.size
    mix_const = np.uint64(COPY_MIX_CONST_U64)
    win_bytes = window_tokens * 2

    train_tokens_scanned = 0
    total_exact_matches = 0
    match_examples: list[dict[str, Any]] = []
    seen_example_slices: set[bytes] = set()

    overlap = window_tokens - 1
    stride = max(1, chunk_tokens - overlap)

    prev_tail = np.empty(0, dtype=np.uint16)

    for bin_path in bin_files:
        mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
        try:
            n_tok = int(mm.size)
            train_tokens_scanned += n_tok
            if n_tok == 0:
                continue

            for c_start in range(0, n_tok, stride):
                c_end = min(c_start + chunk_tokens, n_tok)
                raw_chunk = np.asarray(mm[c_start:c_end], dtype=np.uint16)
                if c_start == 0 and prev_tail.size > 0:
                    tail_len = int(prev_tail.size)
                    chunk = np.concatenate((prev_tail, raw_chunk))
                    chunk_base = -tail_len
                else:
                    chunk = raw_chunk
                    chunk_base = c_start

                c_len = int(chunk.size)
                if c_len >= window_tokens:
                    # Scan all 4 alignments so every single token offset is covered.
                    for off in range(4):
                        usable = ((c_len - off) // 4) * 4
                        # Need at least 24 tokens (6 uint64 elements) starting at each position.
                        if usable < window_tokens:
                            continue
                        u64 = np.ascontiguousarray(chunk[off : off + usable]).view(np.uint64)
                        # u64[i] covers tokens 4*i..4*i+3; u64[i+3] covers 4*i+12..4*i+15;
                        # u64[i+5] covers 4*i+20..4*i+23.
                        n_pos = u64.size - 5
                        if n_pos <= 0:
                            continue

                        with np.errstate(over="ignore"):
                            hashes = u64[:n_pos] ^ (u64[3 : n_pos + 3] * mix_const)

                        idx = np.searchsorted(sorted_hashes, hashes)
                        in_bounds = idx < n_hashes
                        if not bool(in_bounds.any()):
                            continue
                        cand_pos = np.flatnonzero(in_bounds)
                        matched_mask = sorted_hashes[idx[cand_pos]] == hashes[cand_pos]
                        if not bool(matched_mask.any()):
                            continue

                        hit_indices = cand_pos[matched_mask]
                        for h_i in hit_indices.tolist():
                            h_val = int(hashes[h_i])
                            bucket = hash_to_slices.get(h_val)
                            if not bucket:
                                continue
                            tok_pos = off + h_i * 4
                            raw_bytes = chunk[tok_pos : tok_pos + window_tokens].tobytes()
                            if len(raw_bytes) != win_bytes:
                                continue
                            s_indices = bucket.get(raw_bytes)
                            if not s_indices:
                                continue

                            total_exact_matches += 1
                            for s_idx in s_indices:
                                sample_matched[s_idx] = True
                                sample_hit_counts[s_idx] += 1

                            if (
                                len(match_examples) < max_match_examples
                                and raw_bytes not in seen_example_slices
                            ):
                                seen_example_slices.add(raw_bytes)
                                rep_idx = s_indices[0]
                                rep = sample_records[rep_idx]
                                matched_ids = [
                                    int(x)
                                    for x in np.frombuffer(raw_bytes, dtype=np.uint16).tolist()
                                ]
                                match_examples.append(
                                    {
                                        "group": rep.get("group"),
                                        "domain": rep.get("domain"),
                                        "prompt": rep.get("prompt"),
                                        "shard": bin_path.name,
                                        "token_offset": chunk_base + tok_pos,
                                        "matched_token_ids": matched_ids,
                                        "decoded_snippet": tokenizer.decode(
                                            matched_ids, skip_special_tokens=False
                                        ),
                                    }
                                )

                if c_end >= n_tok:
                    prev_tail = chunk[-overlap:].copy() if chunk.size >= overlap else chunk.copy()
                    break
        finally:
            mmap_obj = getattr(mm, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()

    return {
        "checked": True,
        "train_dir": str(train_path),
        "window_tokens": window_tokens,
        "train_tokens_scanned": train_tokens_scanned,
        "num_shards_scanned": len(bin_files),
        "unique_completion_windows": unique_slices,
        "total_exact_window_matches": total_exact_matches,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "overall": _summarize_copying_subset(sample_records, sample_eligible, sample_matched),
        "by_group": _summarize_copying_by_group(sample_records, sample_eligible, sample_matched),
        "sample_matches": match_examples,
    }


def _summarize_copying_subset(
    records: Sequence[Mapping[str, Any]],
    eligible: Sequence[bool],
    matched: Sequence[bool],
    indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    idxs = list(range(len(records))) if indices is None else list(indices)
    total = len(idxs)
    n_elig = sum(1 for i in idxs if eligible[i])
    n_match = sum(1 for i in idxs if matched[i])
    return {
        "total_samples": total,
        "eligible_samples": n_elig,
        "copied_samples": n_match,
        "copy_rate": (n_match / total) if total else None,
        "copy_rate_eligible": (n_match / n_elig) if n_elig else None,
    }


def _summarize_copying_by_group(
    records: Sequence[Mapping[str, Any]],
    eligible: Sequence[bool],
    matched: Sequence[bool],
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[int]] = {}
    for i, rec in enumerate(records):
        g = str(rec.get("group", "unknown"))
        groups.setdefault(g, []).append(i)
    return {
        g: _summarize_copying_subset(records, eligible, matched, idxs)
        for g, idxs in sorted(groups.items())
    }


# ---------------------------------------------------------------------------
# Main Orchestration
# ---------------------------------------------------------------------------

def _build_prefix_ids(tokenizer: Tokenizer, tag_id: int, prompt: str) -> list[int]:
    return [int(tag_id), BOS_TOKEN_ID] + [int(i) for i in tokenizer.encode(prompt).ids]


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Step 6 base-model evaluation: full per-domain validation loss/perplexity, "
            "raw completion sampling (greedy + sampled), syntax parse/compile rates, "
            "8-token repetition rate, and optional 24-token exact training copy check."
        )
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to .pt checkpoint (e.g., best_val.pt or latest.pt).",
    )
    parser.add_argument(
        "--model-config",
        default="configs/model_30m.yaml",
        help="Path to model YAML config (default: configs/model_30m.yaml).",
    )
    parser.add_argument(
        "--tokenizer",
        required=True,
        help="Path to tokenizer.json.",
    )
    parser.add_argument(
        "--val-dir",
        required=True,
        help="Path to validation uint16 shards directory.",
    )
    parser.add_argument(
        "--train-dir",
        default=None,
        help="Optional path to training uint16 shards directory for 24-token exact copying check.",
    )
    parser.add_argument(
        "--output-json",
        default="artifacts/eval_30m_report.json",
        help="Path to write JSON evaluation report (default: artifacts/eval_30m_report.json).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=192,
        help="Maximum new tokens to generate per sample (default: 192).",
    )
    parser.add_argument(
        "--num-syntax-samples",
        type=int,
        default=50,
        help="Number of sampled completions per code language for parse/compile rate (default: 50).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=1024,
        help="Non-overlapping validation window length (default: 1024).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Validation evaluation batch size (default: 16).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device: auto | cuda | cpu (default: auto).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base deterministic RNG seed (default: 42).",
    )
    return parser.parse_args(argv)


def _print_summary(report: Mapping[str, Any], output_json: Path) -> None:
    meta = report["metadata"]
    val = report["validation"]
    print("=" * 72)
    print(f"Step 6 Base 30M Eval | ckpt={meta['checkpoint']} | step={meta['checkpoint_meta'].get('step')}")
    print(f"device={meta['device']} | amp_fp16={meta['use_fp16_amp']} | params={meta['exact_params']:,}")
    if meta.get("tokenizer_sha256_match") is False:
        print(
            "WARNING: tokenizer SHA-256 mismatch between --tokenizer and checkpoint metadata!"
        )
    print("-" * 72)
    print("Full Validation (all non-overlapping windows):")
    for dom, stats in val["per_domain"].items():
        print(
            f"  {dom:<12s} loss={stats['loss']:.4f}  ppl={stats['perplexity']:.2f}  "
            f"windows={stats['num_windows']}  tokens={stats['num_tokens']:,}"
        )
    if val["macro_mean_loss"] is not None:
        print(
            f"  {'MACRO_MEAN':<12s} loss={val['macro_mean_loss']:.4f}  "
            f"ppl={val['macro_perplexity']:.2f}  windows={val['total_val_windows']}"
        )
    print("-" * 72)
    print("Syntax Parse/Compile Rate (sampled, T=0.8, top_p=0.95):")
    for lang in SYNTAX_LANGUAGES:
        st = report["syntax_eval"][lang]
        if st["tool_available"]:
            print(
                f"  {lang:<4s} {st['num_passed']:>3d}/{st['num_checked']:<3d} "
                f"({st['parse_rate'] * 100:5.1f}%)  eos={st['eos_rate'] * 100:5.1f}%  "
                f"rep={st['repetition_rate'] * 100:5.1f}%"
            )
        else:
            print(
                f"  {lang:<4s} N/A (tool missing)  eos={st['eos_rate'] * 100:5.1f}%  "
                f"rep={st['repetition_rate'] * 100:5.1f}%"
            )
    print("-" * 72)
    rep_all = report["repetition_diagnostics"]["overall"]
    rep_pct = (rep_all["repetition_rate"] * 100.0) if rep_all["repetition_rate"] is not None else 0.0
    print(
        f"Repetition (8-gram >=3x): overall {rep_all['repeated_samples']}/{rep_all['total_samples']} "
        f"({rep_pct:.1f}%)"
    )
    copy_diag = report["copying_diagnostics"]
    if copy_diag.get("checked"):
        co = copy_diag["overall"]
        cp_pct = (co["copy_rate"] * 100.0) if co["copy_rate"] is not None else 0.0
        print(
            f"Exact 24-token Copy Check: {co['copied_samples']}/{co['total_samples']} "
            f"({cp_pct:.1f}%) across {copy_diag['train_tokens_scanned']:,} train tokens "
            f"({copy_diag['elapsed_s']:.2f}s)"
        )
    else:
        print("Exact 24-token Copy Check: skipped (--train-dir not provided)")
    print(f"Saved report -> {output_json}")
    print("=" * 72)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.max_new_tokens < 0:
        raise ValueError(f"--max-new-tokens must be >= 0, got {args.max_new_tokens}")
    if args.num_syntax_samples < 0:
        raise ValueError(f"--num-syntax-samples must be >= 0, got {args.num_syntax_samples}")

    from src.model import count_params
    from src.train_pretrain import (
        assert_no_bf16_on_turing,
        compute_file_sha256,
        resolve_device,
        seed_everything,
    )

    device = resolve_device(args.device)
    assert_no_bf16_on_turing(device, use_bf16=False)
    use_fp16 = device.type == "cuda"
    seed_everything(args.seed)

    ckpt_path = Path(args.checkpoint)
    tok_path = Path(args.tokenizer)
    if not tok_path.is_file():
        raise FileNotFoundError(f"Tokenizer not found: {tok_path}")

    tokenizer = Tokenizer.from_file(str(tok_path))
    tok_sha = compute_file_sha256(tok_path)

    model_cfg = load_model_config(args.model_config)
    model, ckpt_meta = _load_model_from_checkpoint(ckpt_path, model_cfg, device)
    exact_params = count_params(model)

    ckpt_tok_sha = str(ckpt_meta.get("tokenizer_sha256") or "")
    tok_sha_match: bool | None = (ckpt_tok_sha == tok_sha) if ckpt_tok_sha else None

    # 1. Full per-domain validation
    print(f"[1/4] Running full validation on {args.val_dir} (seq_len={args.seq_len}, batch_size={args.batch_size})...")
    val_report = run_full_validation(
        model,
        args.val_dir,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        device=device,
        use_fp16=use_fp16,
        chunked_ce_size=model_cfg.chunked_ce_size,
    )

    # 2. Fixed prompt table raw completions (greedy + sampled)
    print(f"[2/4] Generating fixed prompt completions (greedy + T={DEFAULT_TEMPERATURE}, top_p={DEFAULT_TOP_P})...")
    fixed_completions: dict[str, list[dict[str, Any]]] = {}
    all_sample_records: list[dict[str, Any]] = []
    greedy_records: list[dict[str, Any]] = []
    sampled_records: list[dict[str, Any]] = []

    prompt_counter = 0
    for domain, (tag_id, prompts) in PROMPT_TABLE.items():
        domain_entries: list[dict[str, Any]] = []
        for prompt in prompts:
            prefix_ids = _build_prefix_ids(tokenizer, tag_id, prompt)
            g_seed = args.seed + 1000 + prompt_counter
            s_seed = args.seed + 2000 + prompt_counter
            prompt_counter += 1

            greedy_out = generate_batch_same_prefix(
                model,
                prefix_ids,
                num_samples=1,
                max_new_tokens=args.max_new_tokens,
                temperature=0.0,
                top_p=1.0,
                seed=g_seed,
                device=device,
                use_fp16=use_fp16,
            )[0]
            sampled_out = generate_batch_same_prefix(
                model,
                prefix_ids,
                num_samples=1,
                max_new_tokens=args.max_new_tokens,
                temperature=DEFAULT_TEMPERATURE,
                top_p=DEFAULT_TOP_P,
                seed=s_seed,
                device=device,
                use_fp16=use_fp16,
            )[0]

            g_raw = tokenizer.decode(greedy_out["generated_ids"], skip_special_tokens=False)
            s_raw = tokenizer.decode(sampled_out["generated_ids"], skip_special_tokens=False)
            g_rep = has_ngram_loop(greedy_out["generated_ids"])
            s_rep = has_ngram_loop(sampled_out["generated_ids"])

            g_rec = {
                "group": "fixed_greedy",
                "domain": domain,
                "tag_id": tag_id,
                "prompt": prompt,
                "temperature": 0.0,
                "top_p": 1.0,
                "seed": g_seed,
                "generated_ids": greedy_out["generated_ids"],
                "num_new_tokens": greedy_out["num_new_tokens"],
                "stopped_at_eos": greedy_out["stopped_at_eos"],
                "has_repetition_loop": g_rep,
                "raw_completion": g_raw,
                "raw_full_text": prompt + g_raw,
            }
            s_rec = {
                "group": "fixed_sampled",
                "domain": domain,
                "tag_id": tag_id,
                "prompt": prompt,
                "temperature": DEFAULT_TEMPERATURE,
                "top_p": DEFAULT_TOP_P,
                "seed": s_seed,
                "generated_ids": sampled_out["generated_ids"],
                "num_new_tokens": sampled_out["num_new_tokens"],
                "stopped_at_eos": sampled_out["stopped_at_eos"],
                "has_repetition_loop": s_rep,
                "raw_completion": s_raw,
                "raw_full_text": prompt + s_raw,
            }
            greedy_records.append(g_rec)
            sampled_records.append(s_rec)
            all_sample_records.append(g_rec)
            all_sample_records.append(s_rec)

            domain_entries.append(
                {
                    "domain": domain,
                    "tag_id": tag_id,
                    "prompt": prompt,
                    "prefix_ids": prefix_ids,
                    "greedy": {k: v for k, v in g_rec.items() if k not in ("group", "domain", "tag_id", "prompt")},
                    "sampled": {k: v for k, v in s_rec.items() if k not in ("group", "domain", "tag_id", "prompt")},
                }
            )
        fixed_completions[domain] = domain_entries

    # 3. Syntax parse/compile evaluation across code languages
    tools = _detect_syntax_tools()
    print(f"[3/4] Running syntax evaluation ({args.num_syntax_samples} sampled completions/lang)...")
    syntax_eval: dict[str, dict[str, Any]] = {}
    syntax_records: list[dict[str, Any]] = []
    syntax_gen_batch = max(1, min(args.batch_size, 25))

    for lang_idx, lang in enumerate(SYNTAX_LANGUAGES):
        tag_id, prompts = PROMPT_TABLE[lang]
        tool = tools[lang]
        tool_available = tool is not None
        lang_samples: list[dict[str, Any]] = []

        # Distribute samples evenly across the language's prompts (round-robin).
        counts = [args.num_syntax_samples // len(prompts)] * len(prompts)
        for i in range(args.num_syntax_samples % len(prompts)):
            counts[i] += 1

        for p_idx, (prompt, n_for_prompt) in enumerate(zip(prompts, counts)):
            if n_for_prompt <= 0:
                continue
            prefix_ids = _build_prefix_ids(tokenizer, tag_id, prompt)
            remaining = n_for_prompt
            chunk_idx = 0
            while remaining > 0:
                cur_n = min(remaining, syntax_gen_batch)
                batch_seed = args.seed + 10_000 + lang_idx * 1000 + p_idx * 100 + chunk_idx
                outs = generate_batch_same_prefix(
                    model,
                    prefix_ids,
                    num_samples=cur_n,
                    max_new_tokens=args.max_new_tokens,
                    temperature=DEFAULT_TEMPERATURE,
                    top_p=DEFAULT_TOP_P,
                    seed=batch_seed,
                    device=device,
                    use_fp16=use_fp16,
                )
                for local_i, out in enumerate(outs):
                    raw_completion = tokenizer.decode(
                        out["generated_ids"], skip_special_tokens=False
                    )
                    clean_completion = tokenizer.decode(
                        out["generated_ids"], skip_special_tokens=True
                    )
                    full_code = prompt + clean_completion
                    passed, err = _check_syntax(lang, full_code, tools)
                    rep_loop = has_ngram_loop(out["generated_ids"])

                    rec = {
                        "group": "syntax_samples",
                        "domain": lang,
                        "tag_id": tag_id,
                        "prompt": prompt,
                        "seed": batch_seed,
                        "sample_index_in_batch": local_i,
                        "generated_ids": out["generated_ids"],
                        "num_new_tokens": out["num_new_tokens"],
                        "stopped_at_eos": out["stopped_at_eos"],
                        "has_repetition_loop": rep_loop,
                        "syntax_passed": passed,
                        "syntax_error": err,
                        "raw_completion": raw_completion,
                        "raw_full_text": prompt + raw_completion,
                    }
                    lang_samples.append(rec)
                    syntax_records.append(rec)
                    all_sample_records.append(rec)

                remaining -= cur_n
                chunk_idx += 1

        n_total = len(lang_samples)
        checked = [s for s in lang_samples if s["syntax_passed"] is not None]
        n_checked = len(checked)
        n_passed = sum(1 for s in checked if s["syntax_passed"] is True)
        n_eos = sum(1 for s in lang_samples if s["stopped_at_eos"])
        n_rep = sum(1 for s in lang_samples if s["has_repetition_loop"])
        avg_tokens = (
            sum(s["num_new_tokens"] for s in lang_samples) / n_total if n_total else 0.0
        )

        syntax_eval[lang] = {
            "tool": tool,
            "tool_available": tool_available,
            "num_samples": n_total,
            "num_checked": n_checked,
            "num_passed": n_passed,
            "parse_rate": (n_passed / n_checked) if n_checked else None,
            "num_stopped_at_eos": n_eos,
            "eos_rate": (n_eos / n_total) if n_total else None,
            "avg_new_tokens": round(avg_tokens, 2),
            "repeated_samples": n_rep,
            "repetition_rate": (n_rep / n_total) if n_total else None,
            "samples": [
                {k: v for k, v in s.items() if k not in ("group", "domain", "tag_id")}
                for s in lang_samples
            ],
        }

    # 4. Repetition & optional exact 24-token copying check
    repetition_diagnostics = {
        "ngram": REPETITION_NGRAM,
        "min_occurrences": REPETITION_MIN_COUNT,
        "fixed_greedy": summarize_repetition(greedy_records),
        "fixed_sampled": summarize_repetition(sampled_records),
        "syntax_samples": summarize_repetition(syntax_records),
        "overall": summarize_repetition(all_sample_records),
    }

    if args.train_dir:
        print(f"[4/4] Checking exact {COPY_WINDOW_TOKENS}-token copying against {args.train_dir}...")
        copying_diagnostics = check_exact_token_copying(
            all_sample_records,
            args.train_dir,
            tokenizer,
            window_tokens=COPY_WINDOW_TOKENS,
        )
    else:
        print("[4/4] Skipping copying check (--train-dir not provided).")
        copying_diagnostics = {
            "checked": False,
            "train_dir": None,
            "window_tokens": COPY_WINDOW_TOKENS,
        }

    report: dict[str, Any] = {
        "metadata": {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "checkpoint": str(ckpt_path),
            "checkpoint_meta": ckpt_meta,
            "model_config": str(args.model_config),
            "tokenizer": str(tok_path),
            "tokenizer_sha256": tok_sha,
            "tokenizer_sha256_match": tok_sha_match,
            "val_dir": str(args.val_dir),
            "train_dir": str(args.train_dir) if args.train_dir else None,
            "device": str(device),
            "use_fp16_amp": use_fp16,
            "exact_params": exact_params,
            "max_new_tokens": args.max_new_tokens,
            "num_syntax_samples": args.num_syntax_samples,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "sampled_temperature": DEFAULT_TEMPERATURE,
            "sampled_top_p": DEFAULT_TOP_P,
            "bos_token_id": BOS_TOKEN_ID,
            "eos_token_id": EOS_TOKEN_ID,
            "syntax_tools": tools,
        },
        "validation": val_report,
        "fixed_prompt_completions": fixed_completions,
        "syntax_eval": syntax_eval,
        "repetition_diagnostics": repetition_diagnostics,
        "copying_diagnostics": copying_diagnostics,
    }

    out_path = _atomic_write_json(report, Path(args.output_json))
    _print_summary(report, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
