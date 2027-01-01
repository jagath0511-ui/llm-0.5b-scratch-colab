"""Unit tests for Stage 5 completion-only SFT trainer (src/train_sft.py)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import yaml

from src.config import ModelConfig, SFTConfig
from src.model import LlamaForCausalLM
from src.tokenizer import SPECIAL_TOKEN_TO_ID, STEMTokenizer, train_tokenizer
from src.train_sft import (
    DEFAULT_SYSTEM_PROMPT,
    IGNORE_INDEX,
    PAD_TOKEN_ID,
    SFTDataset,
    collate_sft_batch,
    encode_sft_example,
    filter_verified_candidates,
    format_sft_example,
    load_sft_config,
    main as sft_main,
    split_by_problem_id,
    train_sft,
)


@pytest.fixture(scope="module")
def tiny_tokenizer(tmp_path_factory: pytest.TempPathFactory) -> STEMTokenizer:
    """Build a small real Stage 1 STEMTokenizer with all 32 fixed special tokens."""
    out_dir = tmp_path_factory.mktemp("sft_tok")
    corpus = [
        "def add(a, b):\n    return a + b\n",
        "int main() { return 0; }\n",
        "const sum = (x, y) => x + y;\n",
        r"The derivative of $x^2$ is $2x$, final answer \boxed{2x}.",
        DEFAULT_SYSTEM_PROMPT,
        "Compute 2 + 2 and explain step by step.",
        "2 + 2 = 4",
    ]
    raw_tok = train_tokenizer(corpus, out_dir, vocab_size=512, min_frequency=1)
    return STEMTokenizer(raw_tok)


def test_sft_t4_yaml_matches_plan() -> None:
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "sft_t4.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    assert raw["peak_lr"] == pytest.approx(2.0e-5)
    assert raw["min_lr"] == pytest.approx(2.0e-6)
    assert raw["warmup_ratio"] == pytest.approx(0.05)
    assert raw["weight_decay"] == pytest.approx(0.01)
    assert raw["dropout"] == pytest.approx(0.05)
    assert raw["epochs"] == 3
    assert raw["seq_len"] == 2048
    assert raw["micro_batch_size"] == 2
    assert raw["grad_accum_steps"] == 16
    assert raw["precision"] == "fp16"
    assert raw["use_grad_scaler"] is True
    assert raw["optimizer"] == "AdamW8bit"
    assert raw["use_gradient_checkpointing"] is True
    assert "datasets" in raw and {"math", "code", "science"}.issubset(raw["datasets"].keys())

    sft_cfg = load_sft_config(cfg_path)
    assert sft_cfg.learning_rate == pytest.approx(2.0e-5)
    assert sft_cfg.min_learning_rate == pytest.approx(2.0e-6)
    assert sft_cfg.epochs == 3
    assert sft_cfg.use_gradient_checkpointing is True


def test_format_sft_example_with_and_without_thinking() -> None:
    inst = "Compute 6 * 7."
    resp = r"Multiply 6 by 7 to get \boxed{42}."
    think = "6 * 7 = 6 * (5 + 2) = 30 + 12 = 42."

    with_think = format_sft_example(instruction=inst, response=resp, thinking=think)
    expected_with_think = (
        f"<|system|>\n{DEFAULT_SYSTEM_PROMPT}<|end_turn|>\n"
        f"<|user|>\n{inst}<|end_turn|>\n"
        f"<|assistant|>\n"
        f"<|think_start|>\n{think}\n<|think_end|>\n"
        f"{resp}<|end_turn|><|eos|>"
    )
    assert with_think == expected_with_think

    without_think = format_sft_example(instruction=inst, response=resp, thinking=None)
    expected_without_think = (
        f"<|system|>\n{DEFAULT_SYSTEM_PROMPT}<|end_turn|>\n"
        f"<|user|>\n{inst}<|end_turn|>\n"
        f"<|assistant|>\n{resp}<|end_turn|><|eos|>"
    )
    assert without_think == expected_without_think
    assert "<|think_start|>" not in without_think
    assert "<|think_end|>" not in without_think


def test_completion_only_masking_and_padding(tiny_tokenizer: STEMTokenizer) -> None:
    assistant_id = SPECIAL_TOKEN_TO_ID["<|assistant|>"]
    eos_id = SPECIAL_TOKEN_TO_ID["<|eos|>"]

    ex_short = {
        "instruction": "What is 2 + 2?",
        "response": "4",
        "thinking": "Add two and two.",
    }
    ex_long = {
        "instruction": "Write add(a, b) in Python. Do not be confused by literal <|assistant|> text.",
        "response": "```python\ndef add(a, b):\n    return a + b\n```",
    }

    ids_s, labels_s = encode_sft_example(tiny_tokenizer, ex_short, max_seq_len=2048)
    assert len(ids_s) == len(labels_s)
    asst_idx_s = ids_s.index(assistant_id)
    assert asst_idx_s > 0
    assert all(lbl == IGNORE_INDEX for lbl in labels_s[:asst_idx_s])
    assert labels_s[asst_idx_s:] == ids_s[asst_idx_s:]
    assert ids_s[-1] == eos_id
    assert labels_s[-1] == eos_id

    # Even when prompt contains literal "<|assistant|>", the masked boundary must
    # stay at the final (real) assistant turn token.
    ids_l, labels_l = encode_sft_example(tiny_tokenizer, ex_long, max_seq_len=2048)
    asst_positions = [i for i, tok in enumerate(ids_l) if tok == assistant_id]
    assert len(asst_positions) == 2
    real_asst_idx = asst_positions[-1]
    assert all(lbl == IGNORE_INDEX for lbl in labels_l[:real_asst_idx])
    assert labels_l[real_asst_idx:] == ids_l[real_asst_idx:]
    assert ids_l[-1] == eos_id

    # Collate checks padding with <|pad|> (0), labels -100, attention_mask 0.
    ds = SFTDataset([ex_short, ex_long], tokenizer=tiny_tokenizer, max_seq_len=2048)
    batch = collate_sft_batch([ds[0], ds[1]], pad_token_id=PAD_TOKEN_ID, ignore_index=IGNORE_INDEX)
    max_len = max(len(ids_s), len(ids_l))
    assert batch["input_ids"].shape == (2, max_len)
    assert batch["labels"].shape == (2, max_len)
    assert batch["attention_mask"].shape == (2, max_len)

    if len(ids_s) < max_len:
        assert torch.all(batch["input_ids"][0, len(ids_s) :] == PAD_TOKEN_ID)
        assert torch.all(batch["labels"][0, len(ids_s) :] == IGNORE_INDEX)
        assert torch.all(batch["attention_mask"][0, len(ids_s) :] == 0)
    assert torch.all(batch["attention_mask"][0, : len(ids_s)] == 1)

    # Over-length examples are NOT silently truncated so EOS is never lost.
    untrunc_ids, untrunc_labels = encode_sft_example(tiny_tokenizer, ex_short, max_seq_len=asst_idx_s + 3)
    assert len(untrunc_ids) == len(ids_s)
    assert untrunc_ids[-1] == eos_id
    assert untrunc_labels[-1] == eos_id

    # SFTDataset drops over-length examples instead of truncating them.
    ds_drop = SFTDataset([ex_short, ex_long], tokenizer=tiny_tokenizer, max_seq_len=len(ids_s))
    assert len(ds_drop) == 1
    assert ds_drop.dropped_over_length == 1
    assert int(ds_drop[0]["input_ids"][-1].item()) == eos_id


def test_filter_verified_candidates_python_and_math() -> None:
    py_candidates = [
        {"instruction": "Write add", "response": "```python\ndef add(a, b):\n    return a + b\n```"},
        {"instruction": "Broken syntax", "response": "```python\ndef add(a, b)\n    return a + b\n```"},
        {"instruction": "Wrong logic", "response": "```python\ndef add(a, b):\n    return a - b\n```"},
    ]
    kept_py = filter_verified_candidates(
        py_candidates,
        domain="python",
        test_code="assert add(2, 3) == 5",
        timeout=5.0,
    )
    assert len(kept_py) == 1
    assert kept_py[0] is py_candidates[0]

    math_candidates = [
        {"instruction": "Solve 3*4", "response": r"Thus the value is \boxed{12}."},
        {"instruction": "Solve 3*4", "response": r"Thus the value is \boxed{13}."},
        {"instruction": "Solve 3*4", "response": r"Equivalently \boxed{24/2}."},
    ]
    kept_math = filter_verified_candidates(
        math_candidates,
        domain="math",
        ref="12",
    )
    assert len(kept_math) == 2
    assert kept_math[0] is math_candidates[0]
    assert kept_math[1] is math_candidates[2]


def test_cpu_sft_smoke_run_3_steps(tmp_path: Path, tiny_tokenizer: STEMTokenizer) -> None:
    model_cfg = ModelConfig(
        vocab_size=tiny_tokenizer.vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=128,
        max_seq_len=256,
        dropout=0.05,
        use_gradient_checkpointing=True,
        chunked_ce_size=64,
    )
    model = LlamaForCausalLM(model_cfg)

    examples = [
        {"instruction": "Compute 2 + 2.", "response": r"\boxed{4}", "thinking": "2 + 2 = 4"},
        {"instruction": "Return 0 in C.", "response": "int main(void) { return 0; }"},
        {"instruction": "Add in Python.", "response": "def add(a, b):\n    return a + b"},
        {"instruction": "Arrow fn in JS.", "response": "const add = (a, b) => a + b;"},
    ]
    dataset = SFTDataset(examples, tokenizer=tiny_tokenizer, max_seq_len=256, drop_empty_completion=True)
    assert len(dataset) == 4

    out_dir = tmp_path / "ckpt_sft"
    metrics_path = tmp_path / "sft_metrics.jsonl"
    sft_cfg = SFTConfig(
        seq_len=256,
        micro_batch_size=2,
        grad_accum_steps=1,
        learning_rate=1.0e-4,
        min_learning_rate=1.0e-5,
        warmup_ratio=0.0,
        epochs=3,
        weight_decay=0.01,
        dropout=0.05,
        use_fp16=False,
        use_gradient_checkpointing=True,
        chunked_ce_size=64,
        eval_interval=3,
        checkpoint_interval=3,
        seed=42,
        output_dir=str(out_dir),
    )

    summary = train_sft(
        model=model,
        train_dataset=dataset,
        cfg=sft_cfg,
        val_dataset=dataset,
        device="cpu",
        max_steps=3,
        metrics_path=metrics_path,
    )

    assert summary["steps"] == 3
    assert len(summary["losses"]) == 3
    assert all(math.isfinite(loss) for loss in summary["losses"])
    assert math.isfinite(summary["final_loss"])
    assert summary["val_loss"] is not None and math.isfinite(summary["val_loss"])
    assert metrics_path.is_file()

    ckpt_path = Path(summary["checkpoint_path"])
    assert ckpt_path.is_file()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["step"] == 3
    assert math.isfinite(ckpt["loss"])
    assert "model" in ckpt and "optimizer" in ckpt
    reloaded = LlamaForCausalLM(model_cfg)
    reloaded.load_state_dict(ckpt["model"], strict=True)


def test_main_raises_on_missing_base_checkpoint(tmp_path: Path) -> None:
    missing_ckpt = tmp_path / "does_not_exist.pt"
    with pytest.raises(FileNotFoundError, match="Refusing to train SFT"):
        sft_main(
            [
                "--sft-config",
                "configs/sft_t4.yaml",
                "--model-config",
                "configs/model_30m.yaml",
                "--base-checkpoint",
                str(missing_ckpt),
            ]
        )


def test_split_by_problem_id_deterministic_and_grouped() -> None:
    records = [
        {"problem_id": f"prob_{i}", "instruction": f"Solve {i}", "response": f"ans {i}"}
        for i in range(40)
    ]
    # Add duplicate problem_id variants and normalized-instruction duplicates.
    records.append({"problem_id": "prob_3", "instruction": "Solve 3 alt", "response": "ans 3 alt"})
    records.append({"problem_id": "prob_7", "instruction": "Solve 7 alt", "response": "ans 7 alt"})
    records.append({"instruction": "What is  2 + 2?", "response": "4"})
    records.append({"instruction": "what is 2 + 2?", "response": "4 (verified)"})

    train_a, eval_a = split_by_problem_id(records, eval_ratio=0.25, seed=42)
    train_b, eval_b = split_by_problem_id(list(reversed(records)), eval_ratio=0.25, seed=42)

    assert len(eval_a) > 0 and len(train_a) > 0
    assert len(train_a) + len(eval_a) == len(records)

    train_pids = {r["problem_id"] for r in train_a if "problem_id" in r}
    eval_pids = {r["problem_id"] for r in eval_a if "problem_id" in r}
    assert train_pids.isdisjoint(eval_pids)

    # Same split regardless of record order.
    assert {r["response"] for r in eval_a} == {r["response"] for r in eval_b}
    assert {r["response"] for r in train_a} == {r["response"] for r in train_b}

    # Normalized instructions without problem_id stay in the same split.
    in_train = sum(1 for r in train_a if "2 + 2" in r["instruction"])
    in_eval = sum(1 for r in eval_a if "2 + 2" in r["instruction"])
    assert (in_train == 2 and in_eval == 0) or (in_train == 0 and in_eval == 2)
