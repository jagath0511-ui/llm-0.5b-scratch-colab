"""Stage 5: Completion-only Supervised Fine-Tuning (SFT) trainer.

Implements the specification in PLAN.md Section 9 and configs/sft_t4.yaml:
- Exact chat template using Stage 1 reserved special tokens.
- Completion-only loss masking (labels = -100 before <|assistant|> and on padding).
- T4-safe fp16 + GradScaler + AdamW8bit training loop with CPU fallback for tests.
- Rejection-sampling filter backed by src.verify.verify_sample.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

from src.config import ModelConfig, SFTConfig, load_model_config
from src.model import LlamaForCausalLM
from src.tokenizer import SPECIAL_TOKEN_TO_ID, STEMTokenizer
from src.verify import verify_sample

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100
PAD_TOKEN_ID = SPECIAL_TOKEN_TO_ID["<|pad|>"]
EOS_TOKEN_ID = SPECIAL_TOKEN_TO_ID["<|eos|>"]
SYSTEM_TOKEN = "<|system|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_TURN_TOKEN = "<|end_turn|>"
THINK_START_TOKEN = "<|think_start|>"
THINK_END_TOKEN = "<|think_end|>"
EOS_TOKEN = "<|eos|>"

DEFAULT_SYSTEM_PROMPT = (
    "You are a precise STEM and programming assistant specializing in "
    "Mathematics, Science, Python, C, C++, and JavaScript. Explain reasoning "
    "step by step and write clean, correct, runnable code."
)

_FENCED_CODE_RE = re.compile(r"```(?:[A-Za-z0-9_+#.-]+)?\s*\n(.*?)```", re.DOTALL)
_CODE_DOMAINS = frozenset({"py", "python", "python3", "c", "cpp", "c++", "cc", "cxx", "js", "javascript", "node", "mjs", "cjs"})
_VERIFY_KWARG_KEYS = ("test_code", "expected_stdout", "ref", "expected", "reference", "timeout", "tol")


def _format_prompt_prefix(
    instruction: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """Format the masked prompt prefix ending immediately before ``<|assistant|>``."""
    return (
        f"{SYSTEM_TOKEN}\n"
        f"{system_prompt}{END_TURN_TOKEN}\n"
        f"{USER_TOKEN}\n"
        f"{instruction}{END_TURN_TOKEN}\n"
    )


def _format_completion(response: str, thinking: str | None = None) -> str:
    """Format the supervised assistant completion from ``<|assistant|>`` through ``<|eos|>``."""
    if thinking is not None and thinking.strip():
        return (
            f"{ASSISTANT_TOKEN}\n"
            f"{THINK_START_TOKEN}\n"
            f"{thinking}\n"
            f"{THINK_END_TOKEN}\n"
            f"{response}{END_TURN_TOKEN}{EOS_TOKEN}"
        )
    return f"{ASSISTANT_TOKEN}\n{response}{END_TURN_TOKEN}{EOS_TOKEN}"


def format_sft_example(
    instruction: str,
    response: str,
    thinking: str | None = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """Format an SFT example using exact Stage 1 special tokens (PLAN.md Section 9)."""
    return _format_prompt_prefix(
        instruction=instruction,
        system_prompt=system_prompt,
    ) + _format_completion(response=response, thinking=thinking)


def _encode_ids(tokenizer: Any, text: str) -> list[int]:
    """Encode text using STEMTokenizer, tokenizers.Tokenizer, or HF tokenizer."""
    if isinstance(tokenizer, STEMTokenizer):
        return tokenizer.encode(text, add_special_tokens=False)
    try:
        encoded = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        encoded = tokenizer.encode(text)
    if hasattr(encoded, "ids"):
        return list(encoded.ids)
    return list(encoded)


def _extract_example_fields(example: Mapping[str, Any]) -> tuple[str, str, str | None, str]:
    """Normalize instruction/response/thinking/system_prompt keys from an SFT record."""
    if "instruction" in example:
        instruction = str(example["instruction"])
    elif "prompt" in example:
        instruction = str(example["prompt"])
    else:
        raise KeyError("SFT example must contain 'instruction' (or 'prompt')")

    for key in ("response", "output", "completion", "answer"):
        if key in example and example[key] is not None:
            response = str(example[key])
            break
    else:
        raise KeyError("SFT example must contain 'response' (or 'output'/'completion'/'answer')")

    thinking_raw = example.get("thinking")
    thinking = None if thinking_raw is None else str(thinking_raw)
    system_prompt = str(example.get("system_prompt") or DEFAULT_SYSTEM_PROMPT)
    return instruction, response, thinking, system_prompt


def encode_sft_example(
    tokenizer: Any,
    example: Mapping[str, Any],
    max_seq_len: int = 2048,
    *,
    truncate: bool = False,
) -> tuple[list[int], list[int]]:
    """Tokenize an SFT example with completion-only loss masking.

    Sets ``labels = -100`` for every token before ``<|assistant|>`` (system, user,
    and prompt tokens) and keeps ``label == input_id`` strictly on tokens from
    ``<|assistant|>`` through ``<|eos|>``. By default examples are NOT truncated
    so ``<|eos|>`` is never silently dropped; callers should drop over-length
    examples (see :class:`SFTDataset`).
    """
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be > 0, got {max_seq_len}")

    instruction, response, thinking, system_prompt = _extract_example_fields(example)
    prompt_text = _format_prompt_prefix(instruction=instruction, system_prompt=system_prompt)
    completion_text = _format_completion(response=response, thinking=thinking)

    # Encode prefix and completion separately so literal special-token text inside
    # the user prompt can never shift the assistant masking boundary.
    prompt_ids = _encode_ids(tokenizer, prompt_text)
    completion_ids = _encode_ids(tokenizer, completion_text)

    input_ids = prompt_ids + completion_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + list(completion_ids)

    if truncate and len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]
        labels = labels[:max_seq_len]

    return input_ids, labels


class SFTDataset(Dataset):
    """PyTorch Dataset returning tokenized completion-masked SFT tensors."""

    def __init__(
        self,
        examples: Sequence[Mapping[str, Any]],
        tokenizer: Any,
        max_seq_len: int = 2048,
        drop_empty_completion: bool = False,
        drop_over_length: bool = True,
    ) -> None:
        self.max_seq_len = max_seq_len
        self.dropped_over_length = 0
        self.samples: list[tuple[list[int], list[int]]] = []
        for ex in examples:
            input_ids, labels = encode_sft_example(
                tokenizer=tokenizer,
                example=ex,
                max_seq_len=max_seq_len,
                truncate=not drop_over_length,
            )
            if drop_over_length and len(input_ids) > max_seq_len:
                self.dropped_over_length += 1
                continue
            if drop_empty_completion and all(lbl == IGNORE_INDEX for lbl in labels):
                continue
            self.samples.append((input_ids, labels))
        if self.dropped_over_length > 0:
            logger.info(
                "Dropped %d over-length SFT examples (> %d tokens) to preserve EOS",
                self.dropped_over_length,
                max_seq_len,
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        input_ids, labels = self.samples[idx]
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
        }


def collate_sft_batch(
    batch: Sequence[Mapping[str, torch.Tensor]],
    pad_token_id: int = PAD_TOKEN_ID,
    ignore_index: int = IGNORE_INDEX,
) -> dict[str, torch.Tensor]:
    """Pad variable-length SFT items with ``<|pad|>`` (0), ``-100`` labels, and 0 mask."""
    if not batch:
        raise ValueError("Cannot collate an empty batch")

    max_len = max(int(item["input_ids"].numel()) for item in batch)
    bsz = len(batch)

    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((bsz, max_len), ignore_index, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)

    for row, item in enumerate(batch):
        ids = item["input_ids"]
        lbl = item["labels"]
        seq_len = int(ids.numel())
        input_ids[row, :seq_len] = ids
        labels[row, :seq_len] = lbl
        if "attention_mask" in item:
            attention_mask[row, :seq_len] = item["attention_mask"]
        else:
            attention_mask[row, :seq_len] = 1

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def _extract_candidate_code_or_text(candidate: Any, domain: str) -> str:
    """Extract verifiable code or math text from a string or mapping candidate."""
    if isinstance(candidate, str):
        text = candidate
    elif isinstance(candidate, Mapping):
        norm_domain = domain.strip().lower()
        if norm_domain in _CODE_DOMAINS and candidate.get("code") is not None:
            return str(candidate["code"])
        text = ""
        for key in ("response", "output", "completion", "solution", "answer", "code", "text"):
            if key in candidate and candidate[key] is not None:
                text = str(candidate[key])
                break
    else:
        raise TypeError(f"Unsupported candidate type: {type(candidate).__name__}")

    if domain.strip().lower() in _CODE_DOMAINS:
        match = _FENCED_CODE_RE.search(text)
        if match is not None:
            return match.group(1)
    return text


def filter_verified_candidates(
    candidates: Sequence[Any],
    domain: str,
    **verify_kwargs: Any,
) -> list[Any]:
    """Keep only candidates passing ``src.verify.verify_sample``.

    Supports raw strings or mapping records (e.g. ``{"instruction": ..., "response": ...}``).
    For code domains, fenced markdown code blocks inside ``response`` are extracted
    automatically when no explicit ``code`` field is present.
    """
    verified: list[Any] = []
    for candidate in candidates:
        code_or_text = _extract_candidate_code_or_text(candidate, domain)
        call_kwargs = dict(verify_kwargs)
        if isinstance(candidate, Mapping):
            for key in _VERIFY_KWARG_KEYS:
                if key in candidate and key not in call_kwargs:
                    call_kwargs[key] = candidate[key]
        result = verify_sample(domain, code_or_text, **call_kwargs)
        if result.passed:
            verified.append(candidate)
    return verified


def load_sft_config(yaml_path: str | Path) -> SFTConfig:
    """Load an ``SFTConfig`` from ``configs/sft_t4.yaml`` (or equivalent YAML)."""
    path = Path(yaml_path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")

    mapped: dict[str, Any] = {}
    key_map = {
        "peak_lr": "learning_rate",
        "learning_rate": "learning_rate",
        "min_lr": "min_learning_rate",
        "min_learning_rate": "min_learning_rate",
    }
    direct_keys = (
        "seq_len",
        "micro_batch_size",
        "grad_accum_steps",
        "warmup_ratio",
        "epochs",
        "weight_decay",
        "beta1",
        "beta2",
        "eps",
        "grad_clip",
        "dropout",
        "use_fp16",
        "use_gradient_checkpointing",
        "chunked_ce_size",
        "eval_interval",
        "checkpoint_interval",
        "seed",
        "base_checkpoint",
        "data_path",
        "output_dir",
        "ignore_index",
    )

    for src_key, dst_key in key_map.items():
        if src_key in raw and dst_key not in mapped:
            mapped[dst_key] = float(raw[src_key])

    for key in direct_keys:
        if key in raw:
            mapped[key] = raw[key]

    return SFTConfig(**mapped)


def load_sft_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load SFT examples from a UTF-8 JSONL file."""
    target = Path(path)
    records: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object in {target}, got {type(item).__name__}")
            records.append(item)
    return records


def split_by_problem_id(
    records: Sequence[Mapping[str, Any]],
    eval_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split SFT records into ``(train, eval)`` grouped by problem.

    Groups by ``problem_id`` when present and non-empty, falling back to
    whitespace-normalized ``instruction`` / ``prompt`` text. Uses SHA-256 so
    splitting is stable across Python processes and record ordering.
    """
    if not (0.0 <= eval_ratio < 1.0):
        raise ValueError(f"eval_ratio must be in [0.0, 1.0), got {eval_ratio}")

    train_records: list[dict[str, Any]] = []
    eval_records: list[dict[str, Any]] = []
    for rec in records:
        raw_pid = rec.get("problem_id")
        if raw_pid is not None and str(raw_pid).strip():
            group_key = f"pid:{str(raw_pid).strip()}"
        else:
            inst = str(rec.get("instruction", rec.get("prompt", "")))
            norm_inst = " ".join(inst.lower().split())
            group_key = f"inst:{norm_inst}"
        digest = hashlib.sha256(f"{seed}:{group_key}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
        if eval_ratio > 0.0 and bucket < eval_ratio:
            eval_records.append(dict(rec))
        else:
            train_records.append(dict(rec))
    return train_records, eval_records


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_cosine_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
) -> float:
    """Compute linear warmup followed by cosine decay down to ``min_lr``."""
    if total_steps <= 0:
        return peak_lr
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    if step >= total_steps:
        return min_lr
    decay_steps = max(1, total_steps - warmup_steps)
    progress = float(step - warmup_steps) / float(decay_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (peak_lr - min_lr)


def _build_optimizer(
    model: LlamaForCausalLM,
    cfg: SFTConfig,
    device: torch.device,
    use_adamw_8bit: bool = True,
) -> torch.optim.Optimizer:
    """Construct AdamW8bit on CUDA (when available) or AdamW on CPU."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    seen_ptrs: set[tuple[str, int]] = set()
    seen_ids: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen_ids:
            continue
        if param.device.type != "meta" and param.data_ptr() != 0:
            key = (str(param.device), param.data_ptr())
            if key in seen_ptrs:
                seen_ids.add(pid)
                continue
            seen_ptrs.add(key)
        seen_ids.add(pid)

        # Exclude 1D norms/biases and embeddings from weight decay.
        if param.ndim < 2 or "embed_tokens" in name or "lm_head" in name or "norm" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    if device.type == "cuda" and use_adamw_8bit:
        try:
            import bitsandbytes as bnb  # type: ignore[import-untyped]

            return bnb.optim.AdamW8bit(
                param_groups,
                lr=cfg.learning_rate,
                betas=(cfg.beta1, cfg.beta2),
                eps=cfg.eps,
            )
        except ImportError:
            logger.warning(
                "bitsandbytes not installed; falling back to torch.optim.AdamW on CUDA"
            )

    return torch.optim.AdamW(
        param_groups,
        lr=cfg.learning_rate,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
    )


def save_checkpoint_atomic(
    path: str | Path,
    model: LlamaForCausalLM,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    step: int,
    epoch: int,
    loss: float,
    lr: float,
    cfg: SFTConfig,
) -> Path:
    """Atomically save an SFT checkpoint via ``.tmp`` + ``fsync`` + ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")

    payload: dict[str, Any] = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": step,
        "epoch": epoch,
        "loss": float(loss),
        "lr": float(lr),
        "config": asdict(cfg),
        "model_config": asdict(model.cfg),
    }

    with tmp_path.open("wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, target)
    return target


@torch.no_grad()
def evaluate_sft(
    model: LlamaForCausalLM,
    val_dataset: SFTDataset,
    cfg: SFTConfig,
    device: torch.device,
    pad_token_id: int = PAD_TOKEN_ID,
) -> float:
    """Compute mean completion-only validation loss."""
    was_training = model.training
    model.eval()
    loader = DataLoader(
        val_dataset,
        batch_size=cfg.micro_batch_size,
        shuffle=False,
        collate_fn=partial(
            collate_sft_batch,
            pad_token_id=pad_token_id,
            ignore_index=cfg.ignore_index,
        ),
    )
    use_amp = bool(cfg.use_fp16 and device.type == "cuda")
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    chunked_ce_size=cfg.chunked_ce_size,
                    ignore_index=cfg.ignore_index,
                )
        else:
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                chunked_ce_size=cfg.chunked_ce_size,
                ignore_index=cfg.ignore_index,
            )
        if out.loss is not None:
            total_loss += float(out.loss.item())
            n_batches += 1

    if was_training:
        model.train()
    return total_loss / n_batches if n_batches > 0 else float("nan")


def _append_metrics(metrics_path: Path, record: dict[str, Any]) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def train_sft(
    model: LlamaForCausalLM,
    train_dataset: SFTDataset,
    cfg: SFTConfig,
    *,
    val_dataset: SFTDataset | None = None,
    device: str | torch.device | None = None,
    max_steps: int | None = None,
    pad_token_id: int = PAD_TOKEN_ID,
    metrics_path: str | Path | None = None,
    use_adamw_8bit: bool = True,
    resume_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run T4-safe completion-only SFT with CPU fallback for unit tests."""
    if len(train_dataset) == 0:
        raise ValueError("train_dataset must not be empty")
    if cfg.micro_batch_size <= 0:
        raise ValueError(f"micro_batch_size must be > 0, got {cfg.micro_batch_size}")
    if cfg.grad_accum_steps <= 0:
        raise ValueError(f"grad_accum_steps must be > 0, got {cfg.grad_accum_steps}")

    set_seed(cfg.seed)
    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = model.to(target_device)
    model.model.gradient_checkpointing = bool(cfg.use_gradient_checkpointing)
    model.train()

    use_amp = bool(cfg.use_fp16 and target_device.type == "cuda")
    scaler: torch.amp.GradScaler | None = (
        torch.amp.GradScaler("cuda", enabled=True) if use_amp else None
    )
    optimizer = _build_optimizer(
        model=model,
        cfg=cfg,
        device=target_device,
        use_adamw_8bit=use_adamw_8bit,
    )

    loader = DataLoader(
        train_dataset,
        batch_size=cfg.micro_batch_size,
        shuffle=True,
        collate_fn=partial(
            collate_sft_batch,
            pad_token_id=pad_token_id,
            ignore_index=cfg.ignore_index,
        ),
    )

    steps_per_epoch = max(1, math.ceil(len(loader) / cfg.grad_accum_steps))
    total_steps = steps_per_epoch * cfg.epochs
    if max_steps is not None:
        if max_steps <= 0:
            raise ValueError(f"max_steps must be > 0, got {max_steps}")
        total_steps = max_steps
    warmup_steps = int(round(total_steps * cfg.warmup_ratio))

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    latest_path = output_dir / "latest.pt"
    metrics_file = Path(metrics_path) if metrics_path is not None else None

    losses: list[float] = []
    val_loss: float | None = None
    global_step = 0
    current_epoch = 0
    current_lr = cfg.learning_rate
    start_time = time.monotonic()

    if resume_path is not None:
        ckpt_target = Path(resume_path)
        if not ckpt_target.is_file():
            raise FileNotFoundError(f"SFT resume checkpoint not found: {ckpt_target}")
        ckpt = torch.load(ckpt_target, map_location=target_device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        if ckpt.get("optimizer") is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        global_step = int(ckpt.get("step", 0))
        current_epoch = int(ckpt.get("epoch", 0))
        current_lr = float(ckpt.get("lr", cfg.learning_rate))

    optimizer.zero_grad(set_to_none=True)

    epoch = current_epoch
    while global_step < total_steps and (max_steps is not None or epoch < cfg.epochs):
        current_epoch = epoch
        micro_batches = list(loader)
        for group_start in range(0, len(micro_batches), cfg.grad_accum_steps):
            if global_step >= total_steps:
                break

            group = micro_batches[group_start : group_start + cfg.grad_accum_steps]
            accum_count = len(group)
            current_lr = get_cosine_lr(
                step=global_step,
                total_steps=total_steps,
                warmup_steps=warmup_steps,
                peak_lr=cfg.learning_rate,
                min_lr=cfg.min_learning_rate,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = current_lr

            step_loss = 0.0
            for batch in group:
                input_ids = batch["input_ids"].to(target_device)
                labels = batch["labels"].to(target_device)
                attention_mask = batch["attention_mask"].to(target_device)

                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        out = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels,
                            chunked_ce_size=cfg.chunked_ce_size,
                            ignore_index=cfg.ignore_index,
                        )
                        loss = out.loss
                else:
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        chunked_ce_size=cfg.chunked_ce_size,
                        ignore_index=cfg.ignore_index,
                    )
                    loss = out.loss

                if loss is None:
                    raise RuntimeError("Model forward returned loss=None during SFT training")

                scaled_loss = loss / float(accum_count)
                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                step_loss += float(loss.item()) / float(accum_count)

            if not math.isfinite(step_loss):
                raise RuntimeError(f"Non-finite SFT loss detected at step {global_step}: {step_loss}")

            if scaler is not None:
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            losses.append(step_loss)

            record: dict[str, Any] = {
                "step": global_step,
                "epoch": epoch,
                "loss": step_loss,
                "lr": current_lr,
                "grad_norm": grad_norm,
                "elapsed_s": time.monotonic() - start_time,
            }
            if scaler is not None:
                record["scaler_scale"] = float(scaler.get_scale())

            if val_dataset is not None and cfg.eval_interval > 0 and global_step % cfg.eval_interval == 0:
                val_loss = evaluate_sft(
                    model=model,
                    val_dataset=val_dataset,
                    cfg=cfg,
                    device=target_device,
                    pad_token_id=pad_token_id,
                )
                record["val_loss"] = val_loss

            if metrics_file is not None:
                _append_metrics(metrics_file, record)

            if cfg.checkpoint_interval > 0 and global_step % cfg.checkpoint_interval == 0:
                save_checkpoint_atomic(
                    path=latest_path,
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    step=global_step,
                    epoch=epoch,
                    loss=step_loss,
                    lr=current_lr,
                    cfg=cfg,
                )

        epoch += 1

    final_loss = losses[-1] if losses else float("nan")
    saved_path = save_checkpoint_atomic(
        path=latest_path,
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        step=global_step,
        epoch=current_epoch,
        loss=final_loss,
        lr=current_lr,
        cfg=cfg,
    )

    return {
        "steps": global_step,
        "losses": losses,
        "final_loss": final_loss,
        "val_loss": val_loss,
        "checkpoint_path": str(saved_path),
        "device": str(target_device),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 5 completion-only SFT trainer")
    parser.add_argument("--sft-config", default="configs/sft_t4.yaml", help="Path to SFT YAML config")
    parser.add_argument("--model-config", default="configs/model_0.5b.yaml", help="Path to model YAML config")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer", help="Path to Stage 1 tokenizer")
    parser.add_argument("--data-path", default=None, help="Override JSONL training data path")
    parser.add_argument("--output-dir", default=None, help="Override checkpoint output directory")
    parser.add_argument("--base-checkpoint", default=None, help="Override pretrained checkpoint path")
    parser.add_argument("--metrics-path", default=None, help="Override JSONL metrics output path")
    parser.add_argument("--eval-ratio", type=float, default=0.1, help="Problem-grouped validation split ratio")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="AUTO",
        default=None,
        help="Resume SFT from checkpoint path (or <output-dir>/latest.pt if no path given)",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap on optimizer steps")
    parser.add_argument("--device", default=None, help="Override device (cuda or cpu)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    sft_cfg = load_sft_config(args.sft_config)
    if args.data_path is not None:
        sft_cfg.data_path = args.data_path
    if args.output_dir is not None:
        sft_cfg.output_dir = args.output_dir
    if args.base_checkpoint is not None:
        sft_cfg.base_checkpoint = args.base_checkpoint

    resume_path: Path | None = None
    if args.resume is not None:
        if args.resume == "AUTO":
            candidate = Path(sft_cfg.output_dir) / "latest.pt"
            if not candidate.is_file():
                raise FileNotFoundError(f"--resume requested but no checkpoint found at {candidate}")
            resume_path = candidate
        else:
            candidate = Path(args.resume)
            if not candidate.is_file():
                raise FileNotFoundError(f"--resume checkpoint not found: {candidate}")
            resume_path = candidate

    model_cfg: ModelConfig = load_model_config(args.model_config)
    model_cfg.dropout = sft_cfg.dropout
    model_cfg.use_gradient_checkpointing = sft_cfg.use_gradient_checkpointing
    model_cfg.chunked_ce_size = sft_cfg.chunked_ce_size

    model = LlamaForCausalLM(model_cfg)
    if resume_path is None:
        if sft_cfg.base_checkpoint:
            base_ckpt = Path(sft_cfg.base_checkpoint)
            if not base_ckpt.is_file():
                raise FileNotFoundError(
                    f"Base checkpoint not found: {base_ckpt}. Refusing to train SFT from random weights."
                )
            state = torch.load(base_ckpt, map_location="cpu", weights_only=False)
            model_state = state["model"] if isinstance(state, dict) and "model" in state else state
            model.load_state_dict(model_state, strict=True)

    tokenizer = STEMTokenizer.load(args.tokenizer)
    examples = load_sft_jsonl(sft_cfg.data_path)
    train_examples, val_examples = split_by_problem_id(
        examples,
        eval_ratio=args.eval_ratio,
        seed=sft_cfg.seed,
    )
    train_dataset = SFTDataset(
        examples=train_examples,
        tokenizer=tokenizer,
        max_seq_len=sft_cfg.seq_len,
        drop_empty_completion=True,
        drop_over_length=True,
    )
    val_dataset = (
        SFTDataset(
            examples=val_examples,
            tokenizer=tokenizer,
            max_seq_len=sft_cfg.seq_len,
            drop_empty_completion=True,
            drop_over_length=True,
        )
        if val_examples
        else None
    )
    if val_dataset is not None and len(val_dataset) == 0:
        val_dataset = None

    summary = train_sft(
        model=model,
        train_dataset=train_dataset,
        cfg=sft_cfg,
        val_dataset=val_dataset,
        device=args.device,
        max_steps=args.max_steps,
        metrics_path=args.metrics_path,
        resume_path=resume_path,
    )
    summary["train_examples"] = len(train_dataset)
    summary["val_examples"] = len(val_dataset) if val_dataset is not None else 0
    summary["dropped_over_length"] = train_dataset.dropped_over_length + (
        val_dataset.dropped_over_length if val_dataset is not None else 0
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
