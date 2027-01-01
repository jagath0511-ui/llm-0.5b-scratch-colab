"""Unit tests for Stage 6 evaluation, HF safetensors export, model card, and Hub gate."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import types

import pytest
from safetensors.torch import load_file
import torch
import torch.nn.functional as F
import yaml

from src.config import ModelConfig, load_model_config
from src.eval import (
    evaluate_code_tasks,
    evaluate_math_tasks,
    evaluate_perplexity,
    write_eval_report,
)
from src.export import (
    build_hf_config,
    export_hf_safetensors,
    generate_model_card,
    push_to_hub,
)
from src.model import LlamaForCausalLM

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_tiny_cfg(*, tie_word_embeddings: bool = True) -> ModelConfig:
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
        rms_norm_eps=1.0e-5,
        bias=False,
        tie_word_embeddings=tie_word_embeddings,
        dropout=0.0,
        use_gradient_checkpointing=False,
        chunked_ce_size=16,
    )


def test_eval_yaml_matches_plan_sections() -> None:
    cfg_path = REPO_ROOT / "configs" / "eval.yaml"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert set(data["perplexity"]["domains"].keys()) == {
        "val_py",
        "val_c",
        "val_cpp",
        "val_js",
        "val_math",
        "val_sci",
    }
    assert len(data["explanation_rubric_prompts"]) == 12
    assert len(data["zero_fluff_sanity_prompts"]) >= 1
    assert set(data["code_generation"]["metrics"]) == {"compile_rate", "pass_at_1"}
    assert "exact_match" in data["math"]["metrics"]


def test_build_hf_config_matches_llama_schema() -> None:
    model_cfg = load_model_config(REPO_ROOT / "configs" / "model_0.5b.yaml")
    hf_cfg = build_hf_config(model_cfg)

    assert hf_cfg["architectures"] == ["LlamaForCausalLM"]
    assert hf_cfg["model_type"] == "llama"
    assert hf_cfg["tie_word_embeddings"] is True
    assert hf_cfg["rope_theta"] == 50000.0
    assert hf_cfg["rms_norm_eps"] == pytest.approx(1e-5)
    assert hf_cfg["vocab_size"] == 32768
    assert hf_cfg["hidden_size"] == 1280
    assert hf_cfg["num_hidden_layers"] == 24
    assert hf_cfg["num_attention_heads"] == 20
    assert hf_cfg["num_key_value_heads"] == 4
    assert hf_cfg["intermediate_size"] == 3840
    assert hf_cfg["max_position_embeddings"] == 2048
    assert hf_cfg["head_dim"] == 64
    assert hf_cfg["torch_dtype"] == "float16"
    assert hf_cfg["bos_token_id"] == 1
    assert hf_cfg["eos_token_id"] == 2
    assert hf_cfg["pad_token_id"] == 0


def test_export_hf_safetensors_tied_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = _make_tiny_cfg(tie_word_embeddings=True)
    model = LlamaForCausalLM(cfg).eval()

    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        (tok_dir / fname).write_text(json.dumps({"stub": fname}) + "\n", encoding="utf-8")

    export_dir = tmp_path / "hf_fp16"
    result_dir = export_hf_safetensors(
        model=model,
        model_cfg=cfg,
        output_dir=export_dir,
        tokenizer_dir=tok_dir,
        dtype="float16",
    )
    assert result_dir == export_dir

    weights_path = export_dir / "model.safetensors"
    config_path = export_dir / "config.json"
    gen_config_path = export_dir / "generation_config.json"
    assert weights_path.is_file() and weights_path.stat().st_size > 0
    assert config_path.is_file() and config_path.stat().st_size > 0
    assert gen_config_path.is_file() and gen_config_path.stat().st_size > 0
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        assert (export_dir / fname).is_file()

    saved_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved_cfg["architectures"] == ["LlamaForCausalLM"]
    assert saved_cfg["tie_word_embeddings"] is True
    assert saved_cfg["torch_dtype"] == "float16"

    saved_gen_cfg = json.loads(gen_config_path.read_text(encoding="utf-8"))
    assert saved_gen_cfg["bos_token_id"] == 1
    assert saved_gen_cfg["pad_token_id"] == 0
    assert 2 in saved_gen_cfg["eos_token_id"]

    loaded = load_file(str(weights_path))
    assert "lm_head.weight" not in loaded
    assert "model.embed_tokens.weight" in loaded

    expected_keys = {k for k in model.state_dict() if k != "lm_head.weight"}
    assert set(loaded.keys()) == expected_keys
    for key, tensor in loaded.items():
        assert tensor.dtype == torch.float16
        assert tensor.shape == model.state_dict()[key].shape

    reloaded_model = LlamaForCausalLM(cfg).eval()
    incompatible = reloaded_model.load_state_dict(loaded, strict=False)
    assert incompatible.missing_keys == ["lm_head.weight"]
    assert incompatible.unexpected_keys == []
    reloaded_model.tie_weights()
    assert (
        reloaded_model.lm_head.weight.data_ptr()
        == reloaded_model.model.embed_tokens.weight.data_ptr()
    )

    sample_ids = torch.randint(0, cfg.vocab_size, (1, 12))
    with torch.no_grad():
        ref_logits = model.to(torch.float16)(input_ids=sample_ids, chunked_ce_size=0).logits
        new_logits = reloaded_model.to(torch.float16)(input_ids=sample_ids, chunked_ce_size=0).logits
    assert torch.allclose(ref_logits, new_logits, atol=1e-3, rtol=1e-3)


def test_export_hf_safetensors_untied_includes_lm_head(tmp_path: Path) -> None:
    cfg = _make_tiny_cfg(tie_word_embeddings=False)
    model = LlamaForCausalLM(cfg).eval()
    export_dir = tmp_path / "hf_untied"
    export_hf_safetensors(model, cfg, export_dir, dtype="float16")
    loaded = load_file(str(export_dir / "model.safetensors"))
    assert "lm_head.weight" in loaded
    assert set(loaded.keys()) == set(model.state_dict().keys())


def test_evaluate_perplexity_exact_single_and_multidomain() -> None:
    torch.manual_seed(7)
    cfg = _make_tiny_cfg()
    model = LlamaForCausalLM(cfg).eval()

    ids_py = torch.randint(0, cfg.vocab_size, (19,))
    ids_math = torch.randint(0, cfg.vocab_size, (10,))
    seq_len = 8

    def manual_ppl(ids_1d: torch.Tensor) -> tuple[float, float, int]:
        total_nll = 0.0
        total_tok = 0
        with torch.no_grad():
            for start in range(0, len(ids_1d), seq_len):
                chunk = ids_1d[start : start + seq_len].unsqueeze(0)
                if chunk.shape[1] < 2:
                    continue
                logits = model(input_ids=chunk, chunked_ce_size=0).logits
                shift_logits = logits[:, :-1, :].contiguous().view(-1, cfg.vocab_size).float()
                shift_labels = chunk[:, 1:].contiguous().view(-1)
                total_nll += float(F.cross_entropy(shift_logits, shift_labels, reduction="sum").item())
                total_tok += int(shift_labels.numel())
        loss = total_nll / total_tok
        return loss, math.exp(loss), total_tok

    exp_loss_py, exp_ppl_py, exp_tok_py = manual_ppl(ids_py)
    exp_loss_math, exp_ppl_math, exp_tok_math = manual_ppl(ids_math)

    single = evaluate_perplexity(model, ids_py, seq_len=seq_len, device="cpu")
    assert single["num_tokens"] == exp_tok_py
    assert single["loss"] == pytest.approx(exp_loss_py, abs=1e-5)
    assert single["perplexity"] == pytest.approx(exp_ppl_py, rel=1e-5)
    assert single["perplexity"] == pytest.approx(math.exp(single["loss"]), rel=1e-12)

    multi = evaluate_perplexity(
        model,
        {"val_py": ids_py, "val_math": ids_math},
        seq_len=seq_len,
        device="cpu",
    )
    assert set(multi.keys()) == {"val_py", "val_math"}
    assert multi["val_py"]["num_tokens"] == exp_tok_py
    assert multi["val_py"]["loss"] == pytest.approx(exp_loss_py, abs=1e-5)
    assert multi["val_py"]["perplexity"] == pytest.approx(exp_ppl_py, rel=1e-5)
    assert multi["val_math"]["num_tokens"] == exp_tok_math
    assert multi["val_math"]["loss"] == pytest.approx(exp_loss_math, abs=1e-5)
    assert multi["val_math"]["perplexity"] == pytest.approx(exp_ppl_math, rel=1e-5)

    with pytest.raises(ValueError):
        evaluate_perplexity(model, [1], seq_len=8, device="cpu")


def test_evaluate_code_tasks_deterministic() -> None:
    tasks = [
        {
            "task_id": "py_pass",
            "domain": "python",
            "prompt": "print 6",
            "test_code": "assert True",
            "expected_stdout": "6",
        },
        {
            "task_id": "py_syntax_err",
            "domain": "python",
            "prompt": "broken",
            "test_code": "assert True",
            "expected_stdout": "0",
        },
        {
            "task_id": "py_wrong_out",
            "domain": "python",
            "prompt": "wrong",
            "test_code": "assert True",
            "expected_stdout": "42",
        },
    ]
    responses = {
        "print 6": "```python\nprint(2 * 3)\n```",
        "broken": "def oops(:\n    pass",
        "wrong": "print(99)",
    }

    report = evaluate_code_tasks(tasks, generator_fn=lambda p: responses[p])
    assert report["total"] == 3
    assert report["compiled"] == 2
    assert report["passed"] == 1
    assert report["compile_rate"] == pytest.approx(2 / 3)
    assert report["pass_at_1"] == pytest.approx(1 / 3)
    assert report["by_domain"]["python"]["compile_rate"] == pytest.approx(2 / 3)
    assert report["by_domain"]["python"]["pass_at_1"] == pytest.approx(1 / 3)
    assert [r["passed"] for r in report["results"]] == [True, False, False]
    assert [r["compiled"] for r in report["results"]] == [True, False, True]


def test_evaluate_math_tasks_deterministic() -> None:
    tasks = [
        {"task_id": "m1", "subset": "gsm8k", "prompt": "20 + 22", "ref": "42"},
        {"task_id": "m2", "subset": "math", "prompt": "6 / 2", "ref": "3"},
        {"task_id": "m3", "subset": "math", "prompt": "2 + 2", "ref": "4"},
    ]
    responses = {
        "20 + 22": r"Adding gives \boxed{42}.",
        "6 / 2": r"The result is \boxed{\frac{6}{2}}.",
        "2 + 2": r"Final answer: \boxed{5}",
    }

    report = evaluate_math_tasks(tasks, generator_fn=lambda p: responses[p])
    assert report["total"] == 3
    assert report["correct"] == 2
    assert report["exact_match"] == pytest.approx(2 / 3)
    assert report["by_subset"]["gsm8k"]["exact_match"] == pytest.approx(1.0)
    assert report["by_subset"]["math"]["exact_match"] == pytest.approx(0.5)
    assert [r["passed"] for r in report["results"]] == [True, True, False]


def test_write_eval_report_and_generate_model_card(tmp_path: Path) -> None:
    metrics = {
        "perplexity": {
            "val_py": {"loss": 1.25, "perplexity": math.exp(1.25), "num_tokens": 128},
        },
        "code": {
            "total": 3,
            "compiled": 2,
            "passed": 1,
            "compile_rate": 2 / 3,
            "pass_at_1": 1 / 3,
            "by_domain": {
                "python": {
                    "total": 3,
                    "compiled": 2,
                    "passed": 1,
                    "compile_rate": 2 / 3,
                    "pass_at_1": 1 / 3,
                }
            },
        },
    }
    report_path = tmp_path / "eval_report.json"
    written = write_eval_report(metrics, report_path)
    assert written == report_path
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded == metrics

    model_cfg = load_model_config(REPO_ROOT / "configs" / "model_0.5b.yaml")
    card_path = tmp_path / "README.md"
    generate_model_card(metrics, model_cfg, card_path)
    card_text = card_path.read_text(encoding="utf-8")
    assert "490,272,000" in card_text
    assert "val_py" in card_text
    assert "0.3333" in card_text
    # Missing math metrics must be explicitly honest rather than fabricated.
    assert "Not yet evaluated." in card_text


def test_push_to_hub_refuses_without_confirm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    (export_dir / "config.json").write_text("{}", encoding="utf-8")

    called = {"upload": False}

    fake_hub = types.ModuleType("huggingface_hub")

    class _FakeApi:
        def create_repo(self, **kwargs):
            called["upload"] = True

        def upload_folder(self, **kwargs):
            called["upload"] = True

    fake_hub.HfApi = _FakeApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    with pytest.raises(PermissionError):
        push_to_hub(export_dir, "owner/stem-code-0.5b", private=True, confirm=False)
    assert called["upload"] is False

    with pytest.raises(PermissionError):
        push_to_hub(export_dir, "owner/stem-code-0.5b", private=True)
    assert called["upload"] is False
