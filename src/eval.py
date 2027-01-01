"""Stage 6 evaluation suite: perplexity, sandboxed code pass@1, math exact match, and JSON report."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import torch

from src.verify import verify_math, verify_sample

_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)\r?\n(.*?)```", re.DOTALL)


def _extract_code_block(text: str) -> str:
    """Return the first fenced code block body if present, otherwise return raw text."""
    match = _CODE_FENCE_RE.search(text)
    if match is not None:
        return match.group(1)
    return text


def _safe_exp(value: float) -> float:
    """Compute math.exp(value) safely, returning inf on float64 overflow."""
    if not math.isfinite(value):
        return float("inf") if value > 0 else float("nan")
    if value >= 709.78:
        return float("inf")
    return math.exp(value)


def _to_token_tensor_2d(token_ids: Any, device: torch.device | str) -> torch.Tensor:
    """Convert 1D or 2D token IDs (Tensor, ndarray, or sequence) to a long tensor of shape [B, T]."""
    if isinstance(token_ids, torch.Tensor):
        tensor = token_ids.to(device=device, dtype=torch.long)
    elif isinstance(token_ids, np.ndarray):
        tensor = torch.from_numpy(np.asarray(token_ids, dtype=np.int64)).to(device=device)
    else:
        tensor = torch.tensor(list(token_ids), dtype=torch.long, device=device)

    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim != 2:
        raise ValueError(f"Expected 1D or 2D token_ids, got shape {tuple(tensor.shape)}")
    return tensor


def _evaluate_single_domain_ppl(
    model: torch.nn.Module,
    token_ids: Any,
    seq_len: int,
    device: torch.device | str,
) -> dict[str, float | int]:
    """Compute exact token-weighted mean cross-entropy loss and exp(loss) for one domain."""
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2 for causal LM perplexity, got {seq_len}")

    ids = _to_token_tensor_2d(token_ids, device=device)
    bsz, total_len = ids.shape
    if total_len < 2:
        raise ValueError(
            f"Need at least 2 tokens to evaluate perplexity, got {total_len}"
        )

    total_nll = 0.0
    total_pred_tokens = 0
    num_chunks = 0

    with torch.no_grad():
        for row_idx in range(bsz):
            seq = ids[row_idx : row_idx + 1]
            for start in range(0, total_len, seq_len):
                end = min(start + seq_len, total_len)
                chunk = seq[:, start:end]
                chunk_len = chunk.shape[1]
                if chunk_len < 2:
                    continue
                out = model(input_ids=chunk, labels=chunk)
                if out.loss is None:
                    raise RuntimeError("Model forward returned loss=None when labels were provided")
                n_pred = chunk_len - 1
                total_nll += float(out.loss.detach().to(torch.float64).item()) * n_pred
                total_pred_tokens += n_pred
                num_chunks += 1

    if total_pred_tokens == 0:
        raise ValueError("No valid token pairs were available to compute perplexity")

    mean_loss = total_nll / total_pred_tokens
    return {
        "loss": mean_loss,
        "perplexity": _safe_exp(mean_loss),
        "num_tokens": total_pred_tokens,
        "num_chunks": num_chunks,
    }


def evaluate_perplexity(
    model: torch.nn.Module,
    token_ids: Mapping[str, Any] | Sequence[int] | np.ndarray | torch.Tensor,
    seq_len: int,
    device: torch.device | str,
) -> dict[str, Any]:
    """Evaluate exact causal LM loss and perplexity (`math.exp(loss)`).

    When ``token_ids`` is a mapping ``{domain: ids}``, returns a per-domain dict:
    ``{domain: {"loss": ..., "perplexity": ..., "num_tokens": ..., "num_chunks": ...}}``.
    When ``token_ids`` is a single 1D/2D token sequence/tensor/ndarray, returns:
    ``{"loss": ..., "perplexity": ..., "num_tokens": ..., "num_chunks": ...}``.
    """
    was_training = model.training
    model.eval()
    try:
        if isinstance(token_ids, Mapping):
            return {
                str(domain): _evaluate_single_domain_ppl(
                    model=model,
                    token_ids=domain_ids,
                    seq_len=seq_len,
                    device=device,
                )
                for domain, domain_ids in token_ids.items()
            }
        return _evaluate_single_domain_ppl(
            model=model,
            token_ids=token_ids,
            seq_len=seq_len,
            device=device,
        )
    finally:
        if was_training:
            model.train()


def evaluate_code_tasks(
    tasks: Sequence[Mapping[str, Any]],
    generator_fn: Callable[[str], str],
) -> dict[str, Any]:
    """Generate and verify code tasks via ``src.verify.verify_sample``.

    Returns honest ``compile_rate`` and ``pass_at_1`` overall and per domain.
    """
    total = 0
    compiled = 0
    passed = 0
    by_domain_counts: dict[str, dict[str, int]] = {}
    results: list[dict[str, Any]] = []

    for idx, task in enumerate(tasks):
        domain = str(task["domain"])
        prompt = str(task["prompt"])
        task_id = str(task.get("task_id", f"{domain}_{idx}"))

        raw_output = generator_fn(prompt)
        code = _extract_code_block(str(raw_output))

        verify_kwargs: dict[str, Any] = {}
        if "test_code" in task and task["test_code"] is not None:
            verify_kwargs["test_code"] = str(task["test_code"])
        if "expected_stdout" in task and task["expected_stdout"] is not None:
            verify_kwargs["expected_stdout"] = str(task["expected_stdout"])
        if "timeout" in task and task["timeout"] is not None:
            verify_kwargs["timeout"] = float(task["timeout"])

        res = verify_sample(domain, code, **verify_kwargs)

        total += 1
        compiled += int(res.compiled)
        passed += int(res.passed)

        norm_domain = res.domain
        bucket = by_domain_counts.setdefault(
            norm_domain,
            {"total": 0, "compiled": 0, "passed": 0},
        )
        bucket["total"] += 1
        bucket["compiled"] += int(res.compiled)
        bucket["passed"] += int(res.passed)

        results.append(
            {
                "task_id": task_id,
                "domain": norm_domain,
                "compiled": res.compiled,
                "passed": res.passed,
                "error": res.error,
                "elapsed_s": res.elapsed_s,
            }
        )

    by_domain = {
        dom: {
            "total": counts["total"],
            "compiled": counts["compiled"],
            "passed": counts["passed"],
            "compile_rate": counts["compiled"] / counts["total"] if counts["total"] else 0.0,
            "pass_at_1": counts["passed"] / counts["total"] if counts["total"] else 0.0,
        }
        for dom, counts in by_domain_counts.items()
    }

    return {
        "total": total,
        "compiled": compiled,
        "passed": passed,
        "compile_rate": compiled / total if total else 0.0,
        "pass_at_1": passed / total if total else 0.0,
        "by_domain": by_domain,
        "results": results,
    }


def evaluate_math_tasks(
    tasks: Sequence[Mapping[str, Any]],
    generator_fn: Callable[[str], str],
) -> dict[str, Any]:
    """Generate and verify math tasks via ``src.verify.verify_math``.

    Returns honest ``exact_match`` overall and per subset (when present).
    """
    total = 0
    correct = 0
    by_subset_counts: dict[str, dict[str, int]] = {}
    results: list[dict[str, Any]] = []

    for idx, task in enumerate(tasks):
        prompt = str(task["prompt"])
        task_id = str(task.get("task_id", f"math_{idx}"))
        ref_raw = task.get("ref", task.get("reference", task.get("answer", task.get("expected"))))
        if ref_raw is None:
            raise ValueError(f"Math task {task_id!r} is missing 'ref'/'reference'/'answer'/'expected'")
        ref = str(ref_raw)
        tol = float(task.get("tol", 1e-6))
        subset = task.get("subset")

        pred = str(generator_fn(prompt))
        res = verify_math(pred, ref, tol=tol)

        total += 1
        correct += int(res.passed)

        if subset is not None:
            subset_key = str(subset)
            bucket = by_subset_counts.setdefault(subset_key, {"total": 0, "correct": 0})
            bucket["total"] += 1
            bucket["correct"] += int(res.passed)

        results.append(
            {
                "task_id": task_id,
                "subset": str(subset) if subset is not None else None,
                "passed": res.passed,
                "extracted_pred": res.stdout,
                "ref": ref,
                "error": res.error,
                "elapsed_s": res.elapsed_s,
            }
        )

    by_subset = {
        key: {
            "total": counts["total"],
            "correct": counts["correct"],
            "exact_match": counts["correct"] / counts["total"] if counts["total"] else 0.0,
        }
        for key, counts in by_subset_counts.items()
    }

    return {
        "total": total,
        "correct": correct,
        "exact_match": correct / total if total else 0.0,
        "by_subset": by_subset,
        "results": results,
    }


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_eval_report(metrics: Mapping[str, Any], out_path: str | Path) -> Path:
    """Write structured evaluation metrics to JSON without fabricating any values."""
    if not isinstance(metrics, Mapping):
        raise ValueError(f"Expected metrics mapping, got {type(metrics).__name__}")
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(dict(metrics), indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8",
    )
    return target
