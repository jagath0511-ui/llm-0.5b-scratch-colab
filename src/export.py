"""Stage 6 Hugging Face safetensors export, model card generation, and gated Hub push."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import shutil
from typing import Any

from safetensors.torch import save_file
import torch

from src.config import ModelConfig

_FALLBACK_SPECIAL_TOKEN_IDS: dict[str, int] = {
    "<|pad|>": 0,
    "<|bos|>": 1,
    "<|eos|>": 2,
    "<|end_turn|>": 7,
}


def _special_token_ids() -> dict[str, int]:
    """Read special token IDs from ``src.tokenizer`` when ``tokenizers`` is installed."""
    try:
        from src.tokenizer import SPECIAL_TOKEN_TO_ID

        return SPECIAL_TOKEN_TO_ID
    except ModuleNotFoundError as exc:
        if exc.name != "tokenizers":
            raise
        return _FALLBACK_SPECIAL_TOKEN_IDS

_DTYPE_MAP: dict[str, tuple[torch.dtype, str]] = {
    "float16": (torch.float16, "float16"),
    "fp16": (torch.float16, "float16"),
    "bfloat16": (torch.bfloat16, "bfloat16"),
    "bf16": (torch.bfloat16, "bfloat16"),
    "float32": (torch.float32, "float32"),
    "fp32": (torch.float32, "float32"),
}

_TOKENIZER_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def _resolve_dtype(dtype: str | torch.dtype) -> tuple[torch.dtype, str]:
    if isinstance(dtype, torch.dtype):
        reverse = {
            torch.float16: "float16",
            torch.bfloat16: "bfloat16",
            torch.float32: "float32",
        }
        if dtype not in reverse:
            raise ValueError(f"Unsupported export dtype: {dtype}")
        return dtype, reverse[dtype]
    key = str(dtype).strip().lower()
    if key not in _DTYPE_MAP:
        raise ValueError(
            f"Unsupported export dtype {dtype!r}. Expected one of: {sorted(_DTYPE_MAP)}"
        )
    return _DTYPE_MAP[key]


def build_hf_config(model_cfg: ModelConfig, dtype: str = "float16") -> dict[str, Any]:
    """Build standard Hugging Face ``LlamaForCausalLM`` ``config.json`` dictionary."""
    _, canonical_dtype = _resolve_dtype(dtype)
    tok_ids = _special_token_ids()
    return {
        "architectures": ["LlamaForCausalLM"],
        "attention_bias": model_cfg.bias,
        "attention_dropout": model_cfg.dropout,
        "bos_token_id": tok_ids["<|bos|>"],
        "eos_token_id": tok_ids["<|eos|>"],
        "head_dim": model_cfg.head_dim,
        "hidden_act": "silu",
        "hidden_size": model_cfg.d_model,
        "initializer_range": 0.02,
        "intermediate_size": model_cfg.d_ff,
        "max_position_embeddings": model_cfg.max_seq_len,
        "mlp_bias": model_cfg.bias,
        "model_type": "llama",
        "num_attention_heads": model_cfg.n_heads,
        "num_hidden_layers": model_cfg.n_layers,
        "num_key_value_heads": model_cfg.n_kv_heads,
        "pad_token_id": tok_ids["<|pad|>"],
        "rms_norm_eps": model_cfg.rms_norm_eps,
        "rope_scaling": None,
        "rope_theta": float(model_cfg.rope_theta),
        "tie_word_embeddings": model_cfg.tie_word_embeddings,
        "torch_dtype": canonical_dtype,
        "use_cache": True,
        "vocab_size": model_cfg.vocab_size,
    }


def _build_generation_config(model_cfg: ModelConfig) -> dict[str, Any]:
    tok_ids = _special_token_ids()
    return {
        "bos_token_id": tok_ids["<|bos|>"],
        "eos_token_id": [
            tok_ids["<|eos|>"],
            tok_ids["<|end_turn|>"],
        ],
        "pad_token_id": tok_ids["<|pad|>"],
        "max_length": model_cfg.max_seq_len,
        "do_sample": True,
        "temperature": 0.2,
        "top_p": 0.95,
    }


def export_hf_safetensors(
    model: torch.nn.Module,
    model_cfg: ModelConfig,
    output_dir: str | Path,
    tokenizer_dir: str | Path | None = None,
    dtype: str = "float16",
) -> Path:
    """Export a ``LlamaForCausalLM`` model to Hugging Face ``safetensors`` format.

    Handles the ``safetensors`` shared-tensor restriction cleanly by omitting the
    duplicate ``lm_head.weight`` tensor when ``model_cfg.tie_word_embeddings`` is ``True``.
    Writes ``model.safetensors``, ``config.json``, ``generation_config.json``, and
    optionally copies Stage 1 tokenizer files from ``tokenizer_dir``.
    """
    torch_dtype, canonical_dtype = _resolve_dtype(dtype)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    raw_state = model.state_dict()
    export_tensors: dict[str, torch.Tensor] = {}
    seen_storage: dict[tuple[str, int], str] = {}

    for name, tensor in raw_state.items():
        if model_cfg.tie_word_embeddings and name == "lm_head.weight":
            continue
        if tensor.device.type == "meta":
            raise ValueError(f"Cannot export meta tensor: {name}")

        ptr_key = (str(tensor.device), tensor.data_ptr())
        if ptr_key in seen_storage and tensor.numel() > 0:
            export_tensors[name] = (
                tensor.detach().to(device="cpu", dtype=torch_dtype).clone().contiguous()
            )
        else:
            seen_storage[ptr_key] = name
            export_tensors[name] = (
                tensor.detach().to(device="cpu", dtype=torch_dtype).contiguous()
            )

    if model_cfg.tie_word_embeddings and "model.embed_tokens.weight" not in export_tensors:
        raise ValueError("Missing 'model.embed_tokens.weight' required for tied embeddings export")

    save_file(
        export_tensors,
        str(out / "model.safetensors"),
        metadata={"format": "pt"},
    )

    hf_config = build_hf_config(model_cfg, dtype=canonical_dtype)
    (out / "config.json").write_text(
        json.dumps(hf_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    gen_config = _build_generation_config(model_cfg)
    (out / "generation_config.json").write_text(
        json.dumps(gen_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if tokenizer_dir is not None:
        tok_src = Path(tokenizer_dir)
        if not tok_src.is_dir():
            raise FileNotFoundError(f"Tokenizer directory not found: {tok_src}")
        missing = [fname for fname in _TOKENIZER_FILES if not (tok_src / fname).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing tokenizer files in {tok_src}: {missing}"
            )
        for fname in _TOKENIZER_FILES:
            shutil.copy2(tok_src / fname, out / fname)

    return out


def _fmt_float(value: Any, precision: int = 4) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):.{precision}f}"
    return str(value)


def generate_model_card(
    eval_report: Mapping[str, Any],
    model_cfg: ModelConfig,
    output_path: str | Path,
) -> Path:
    """Write an honest ``README.md`` model card reporting only measured metrics."""
    exact_params = model_cfg.expected_param_count(deduplicate_tied=True)
    report = dict(eval_report or {})

    lines: list[str] = [
        "---",
        "license: apache-2.0",
        "pipeline_tag: text-generation",
        "tags:",
        "  - llama",
        "  - stem",
        "  - code",
        "  - math",
        "  - python",
        "  - c",
        "  - cpp",
        "  - javascript",
        "---",
        "",
        "# STEM & Code ~0.5B Decoder-Only LLM",
        "",
        "A Llama-style decoder-only Transformer trained from scratch strictly on Mathematics, "
        "Science, Python, C, C++, and JavaScript using a **$0.00** free-tier compute budget.",
        "",
        "## Architecture Summary",
        "",
        "| Parameter | Value |",
        "| :--- | ---: |",
        f"| Exact Tied Parameters | `{exact_params:,}` |",
        f"| Architecture | `LlamaForCausalLM` |",
        f"| Vocab Size | `{model_cfg.vocab_size}` |",
        f"| Hidden Size (`d_model`) | `{model_cfg.d_model}` |",
        f"| Layers (`n_layers`) | `{model_cfg.n_layers}` |",
        f"| Attention Heads (`n_heads`) | `{model_cfg.n_heads}` |",
        f"| KV Heads (`n_kv_heads`) | `{model_cfg.n_kv_heads}` |",
        f"| Head Dim (`head_dim`) | `{model_cfg.head_dim}` |",
        f"| MLP Intermediate Size (`d_ff`) | `{model_cfg.d_ff}` |",
        f"| Max Context Length | `{model_cfg.max_seq_len}` |",
        f"| RoPE Theta | `{model_cfg.rope_theta}` |",
        f"| RMSNorm Eps | `{model_cfg.rms_norm_eps}` |",
        f"| Tie Word Embeddings | `{model_cfg.tie_word_embeddings}` |",
        "",
        "## Training Metadata",
        "",
    ]

    training_meta_lines: list[str] = []
    if "tokens_seen" in report:
        training_meta_lines.append(f"- **Tokens Seen:** `{report['tokens_seen']}`")
    if "data_sources" in report and isinstance(report["data_sources"], list) and report["data_sources"]:
        sources_str = ", ".join(str(s) for s in report["data_sources"])
        training_meta_lines.append(f"- **Data Sources:** {sources_str}")
    if "hardware" in report:
        training_meta_lines.append(f"- **Hardware:** {report['hardware']}")
    if training_meta_lines:
        lines.extend(training_meta_lines)
    else:
        lines.append("- Not recorded in this evaluation report.")

    lines.extend(["", "## Measured Evaluation Metrics", ""])
    lines.append("All metrics below come strictly from `eval_report` (zero fabricated values).")
    lines.append("")

    # Perplexity section
    lines.append("### Held-Out Perplexity (PPL)")
    lines.append("")
    ppl = report.get("perplexity")
    if isinstance(ppl, Mapping) and ppl:
        lines.extend(["| Domain | Loss | Perplexity | Tokens |", "| :--- | ---: | ---: | ---: |"])
        for domain, entry in ppl.items():
            if isinstance(entry, Mapping):
                lines.append(
                    f"| `{domain}` | {_fmt_float(entry.get('loss', 'N/A'))} | "
                    f"{_fmt_float(entry.get('perplexity', 'N/A'))} | "
                    f"{entry.get('num_tokens', 'N/A')} |"
                )
            else:
                lines.append(f"| `{domain}` | N/A | {_fmt_float(entry)} | N/A |")
    else:
        lines.append("Not yet evaluated.")

    # Code generation section
    lines.extend(["", "### Code Generation (`compile_rate`, `pass@1`)", ""])
    code = report.get("code")
    if isinstance(code, Mapping) and code.get("total", 0):
        lines.append(
            f"- **Overall:** `compile_rate = {_fmt_float(code.get('compile_rate', 'N/A'))}`, "
            f"`pass_at_1 = {_fmt_float(code.get('pass_at_1', 'N/A'))}` "
            f"({code.get('passed', 0)}/{code.get('total', 0)} passed)"
        )
        by_domain = code.get("by_domain")
        if isinstance(by_domain, Mapping) and by_domain:
            lines.extend(
                [
                    "",
                    "| Domain | Compile Rate | pass@1 | Passed / Total |",
                    "| :--- | ---: | ---: | ---: |",
                ]
            )
            for domain, stats in by_domain.items():
                lines.append(
                    f"| `{domain}` | {_fmt_float(stats.get('compile_rate', 'N/A'))} | "
                    f"{_fmt_float(stats.get('pass_at_1', 'N/A'))} | "
                    f"{stats.get('passed', 0)}/{stats.get('total', 0)} |"
                )
    else:
        lines.append("Not yet evaluated.")

    # Math section
    lines.extend(["", "### Mathematics (`exact_match`)", ""])
    math_res = report.get("math")
    if isinstance(math_res, Mapping) and math_res.get("total", 0):
        lines.append(
            f"- **Overall:** `exact_match = {_fmt_float(math_res.get('exact_match', 'N/A'))}` "
            f"({math_res.get('correct', 0)}/{math_res.get('total', 0)} correct)"
        )
        by_subset = math_res.get("by_subset")
        if isinstance(by_subset, Mapping) and by_subset:
            lines.extend(
                ["", "| Subset | Exact Match | Correct / Total |", "| :--- | ---: | ---: |"]
            )
            for subset, stats in by_subset.items():
                lines.append(
                    f"| `{subset}` | {_fmt_float(stats.get('exact_match', 'N/A'))} | "
                    f"{stats.get('correct', 0)}/{stats.get('total', 0)} |"
                )
    else:
        lines.append("Not yet evaluated.")

    lines.extend(
        [
            "",
            "## Scope & Limitations",
            "",
            "- Strictly scoped to Mathematics, Science, Python, C, C++, and JavaScript.",
            "- Not trained on history, humanities, trivia, pop culture, or general chit-chat.",
            "- Small ~0.5B parameter model: verify generated code and derivations before production use.",
            "",
            "## Usage",
            "",
            "Exported artifacts support Hugging Face `AutoModelForCausalLM` (`model.safetensors`, "
            "`fp16`) and `llama.cpp` GGUF (`Q8_0` and `Q4_K_M`) via `scripts/quantize_gguf.sh`.",
            "",
        ]
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def push_to_hub(
    export_dir: str | Path,
    repo_id: str,
    private: bool = True,
    confirm: bool = False,
) -> Any:
    """Upload exported model artifacts to Hugging Face Hub.

    Enforces the PLAN.md Pause Gate: refuses to upload unless ``confirm=True`` is
    explicitly passed after confirming the repository name and visibility with the user.
    """
    if not confirm:
        raise PermissionError(
            "Refusing to push to Hugging Face Hub without explicit confirmation (confirm=True). "
            "Confirm repo_id and visibility (private/public) with the user first."
        )

    export_path = Path(export_dir)
    if not export_path.is_dir():
        raise FileNotFoundError(f"Export directory not found: {export_path}")
    if not repo_id or "/" not in repo_id:
        raise ValueError(f"Expected repo_id in 'owner/name' format, got {repo_id!r}")

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    return api.upload_folder(
        folder_path=str(export_path),
        repo_id=repo_id,
        repo_type="model",
    )
