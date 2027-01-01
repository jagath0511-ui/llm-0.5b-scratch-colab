"""Stage 1: Domain-specific 32,768-vocab STEM & code Byte-Level BPE tokenizer.

Implements the specification in PLAN.md Section 5 and configs/tokenizer.yaml.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import yaml
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "tokenizer.yaml"

# Exact reserved special tokens for fixed IDs 0..31 (PLAN.md Section 5).
SPECIAL_TOKENS: list[str] = [
    "<|pad|>",          # 0
    "<|bos|>",          # 1
    "<|eos|>",          # 2
    "<|unk|>",          # 3
    "<|system|>",       # 4
    "<|user|>",         # 5
    "<|assistant|>",    # 6
    "<|end_turn|>",     # 7
    "<|code_start|>",   # 8
    "<|code_end|>",     # 9
    "<|math_start|>",   # 10
    "<|math_end|>",     # 11
    "<|think_start|>",  # 12
    "<|think_end|>",    # 13
    "<|lang_py|>",      # 14
    "<|lang_c|>",       # 15
    "<|lang_cpp|>",     # 16
    "<|lang_js|>",      # 17
    "<|lang_math|>",    # 18
    "<|lang_sci|>",     # 19
    *(f"<|reserved_{i}|>" for i in range(12)),  # 20..31
]

if len(SPECIAL_TOKENS) != 32:
    raise RuntimeError(f"Expected 32 special tokens, got {len(SPECIAL_TOKENS)}")

SPECIAL_TOKEN_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}

INDENTATION_RUNS: tuple[str, ...] = (
    "        ",  # 8 spaces
    "    ",      # 4 spaces
    "  ",        # 2 spaces
    "\t",        # tab
)

MULTI_CHAR_OPERATORS: tuple[str, ...] = (
    # C/C++
    "->", "::", "<<", ">>", "<<=", ">>=", "<=", ">=", "==", "!=",
    "&&", "||", "++", "--", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
    "/*", "*/", "//", "...", "##", "template<",
    # JavaScript
    "===", "!==", "=>", "?.", "??", "??=", "**", "**=", ">>>", ">>>=", "`", "${",
    # Python
    "//=", ":=", '"""', "'''",
)

LATEX_COMMANDS: tuple[str, ...] = (
    r"\frac", r"\sqrt", r"\sum", r"\int", r"\prod", r"\lim", r"\partial",
    r"\nabla", r"\infty", r"\approx", r"\equiv", r"\neq", r"\leq", r"\geq",
    r"\in", r"\notin", r"\subset", r"\forall", r"\exists", r"\rightarrow",
    r"\Rightarrow", r"\iff", r"\cdot", r"\times", r"\pm", r"\begin", r"\end",
    r"\text", r"\mathbf", r"\mathrm",
)


def load_tokenizer_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Load tokenizer specification from YAML."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid tokenizer config at {path}: expected mapping")
    return cfg


def build_pre_tokenizer_pattern(
    indentation_runs: Sequence[str] = INDENTATION_RUNS,
    operators: Sequence[str] = MULTI_CHAR_OPERATORS,
) -> str:
    """Build the STEM & code regex used by Split before ByteLevel.

    Design properties:
    - Isolates indentation runs (8 spaces, 4 spaces, 2 spaces, tab) longest-first.
    - Isolates newlines cleanly (`\\r\\n`, `\\r`, `\\n`).
    - Isolates LaTeX commands matching `\\\\[A-Za-z]+` (covers all PLAN.md commands).
    - Isolates C/C++/JS/Python multi-character operators longest-first.
    - Splits every single ASCII digit `[0-9]` individually.
    - Keeps Unicode letters (including Greek math symbols) and underscores intact
      without lowercasing or stripping diacritics, using an optional leading space
      except before `template<` so that token stays intact.
    - Isolates remaining individual non-whitespace punctuation/symbol characters.
    """
    unique_indents = sorted(set(indentation_runs), key=len, reverse=True)
    indent_alt = "|".join(re.escape(run) for run in unique_indents)

    unique_ops = sorted(set(operators), key=len, reverse=True)
    op_alt = "|".join(re.escape(op) for op in unique_ops)

    parts = [
        indent_alt,
        r"\r\n|\r|\n",
        r"\\[A-Za-z]+",
        op_alt,
        r"[0-9]",
        r" ?(?!template<)[\p{L}_]+",
        r"[^\s\p{L}0-9_]",
    ]
    return "|".join(p for p in parts if p)


def build_tokenizer(vocab_size: int = 32768) -> Tokenizer:
    """Construct an untrained Byte-Level BPE tokenizer configured for STEM & code.

    Uses `Split` (custom STEM/code regex) followed by
    `ByteLevel(add_prefix_space=False, use_regex=False)` and a matching
    `ByteLevel` decoder for 100% lossless UTF-8 round-trip. No normalizer is
    attached so casing, Greek letters, and Unicode math symbols are preserved.
    """
    if vocab_size < len(SPECIAL_TOKENS) + 256:
        raise ValueError(
            f"vocab_size ({vocab_size}) must be at least {len(SPECIAL_TOKENS) + 256} "
            "(32 special tokens + 256 byte-level base tokens)"
        )

    tokenizer = Tokenizer(models.BPE(unk_token=SPECIAL_TOKENS[3]))
    # Never lowercase or strip Unicode/Greek math symbols.
    tokenizer.normalizer = None

    pattern = build_pre_tokenizer_pattern()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(SPECIAL_TOKENS)
    return tokenizer


def verify_special_tokens(tokenizer: Tokenizer, expected: Sequence[str] = SPECIAL_TOKENS) -> None:
    """Assert that every reserved special token maps to its exact fixed ID."""
    for expected_id, token in enumerate(expected):
        actual_id = tokenizer.token_to_id(token)
        if actual_id != expected_id:
            raise ValueError(
                f"Special token ID mismatch for {token!r}: "
                f"expected {expected_id}, got {actual_id}"
            )


def _build_hf_metadata(
    special_tokens: Sequence[str] = SPECIAL_TOKENS,
    model_max_length: int = 2048,
) -> tuple[dict, dict]:
    """Build Hugging Face-compatible tokenizer_config.json and special_tokens_map.json dicts."""
    added_tokens_decoder = {
        str(idx): {
            "content": tok,
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": True,
        }
        for idx, tok in enumerate(special_tokens)
    }

    tokenizer_config = {
        "add_prefix_space": False,
        "added_tokens_decoder": added_tokens_decoder,
        "bos_token": special_tokens[1],
        "clean_up_tokenization_spaces": False,
        "eos_token": special_tokens[2],
        "model_max_length": model_max_length,
        "pad_token": special_tokens[0],
        "tokenizer_class": "PreTrainedTokenizerFast",
        "unk_token": special_tokens[3],
    }

    special_tokens_map = {
        "additional_special_tokens": list(special_tokens[4:]),
        "bos_token": special_tokens[1],
        "eos_token": special_tokens[2],
        "pad_token": special_tokens[0],
        "unk_token": special_tokens[3],
    }
    return tokenizer_config, special_tokens_map


def _write_tokenizer_artifacts(tokenizer: Tokenizer, output_dir: str | Path) -> Path:
    """Verify special tokens and write tokenizer.json, tokenizer_config.json, special_tokens_map.json."""
    verify_special_tokens(tokenizer)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tokenizer.save(str(out / "tokenizer.json"))
    tokenizer_config, special_tokens_map = _build_hf_metadata()

    (out / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out / "special_tokens_map.json").write_text(
        json.dumps(special_tokens_map, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out


def train_tokenizer(
    iterator: Iterable[str],
    output_dir: str | Path,
    vocab_size: int = 32768,
    min_frequency: int = 2,
) -> Tokenizer:
    """Train a STEM & code Byte-Level BPE tokenizer and write artifacts to output_dir.

    Writes:
    - `tokenizer.json`
    - `tokenizer_config.json`
    - `special_tokens_map.json`
    """
    tokenizer = build_tokenizer(vocab_size=vocab_size)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(iterator, trainer=trainer)
    _write_tokenizer_artifacts(tokenizer, output_dir)
    return tokenizer


def tokenizer_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a tokenizer file (or `<dir>/tokenizer.json`)."""
    target = Path(path)
    if target.is_dir():
        target = target / "tokenizer.json"
    digest = hashlib.sha256()
    with target.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _encode_ids(tok, text: str) -> list[int]:
    """Extract token IDs from either STEMTokenizer, tokenizers.Tokenizer, or HF AutoTokenizer."""
    if isinstance(tok, STEMTokenizer):
        return tok.encode(text, add_special_tokens=False)
    encoded = tok.encode(text)
    if hasattr(encoded, "ids"):
        return list(encoded.ids)
    return list(encoded)


def _decode_ids(tok, ids: list[int]) -> str:
    """Decode token IDs from either STEMTokenizer, tokenizers.Tokenizer, or HF AutoTokenizer."""
    if isinstance(tok, STEMTokenizer):
        return tok.decode(ids, skip_special_tokens=False)
    return tok.decode(ids, skip_special_tokens=False)


def _measure_tokenizer(tok, samples: Sequence[str]) -> dict:
    """Measure token counts, fertility, and round-trip accuracy across samples."""
    total_chars = 0
    total_lines = 0
    total_tokens = 0
    exact_matches = 0
    failures = 0

    for sample in samples:
        total_chars += len(sample)
        total_lines += sample.count("\n") + 1
        ids = _encode_ids(tok, sample)
        total_tokens += len(ids)
        decoded = _decode_ids(tok, ids)
        if decoded == sample:
            exact_matches += 1
        else:
            failures += 1

    n = len(samples)
    return {
        "num_samples": n,
        "total_chars": total_chars,
        "total_lines": total_lines,
        "total_tokens": total_tokens,
        "tokens_per_char": (total_tokens / total_chars) if total_chars else 0.0,
        "tokens_per_line": (total_tokens / total_lines) if total_lines else 0.0,
        "round_trip_accuracy": (exact_matches / n) if n else 1.0,
        "round_trip_failures": failures,
    }


def evaluate_fertility(
    tokenizer,
    samples: list[str],
    baseline_tokenizer=None,
) -> dict:
    """Evaluate tokens/char, tokens/line, and lossless round-trip accuracy on samples.

    When `baseline_tokenizer` is provided, also reports baseline metrics,
    `tokens_per_char_ratio` (candidate / baseline), and `compression_gain_pct`
    (positive means fewer tokens than baseline).
    """
    report = _measure_tokenizer(tokenizer, samples)
    if baseline_tokenizer is not None:
        baseline = _measure_tokenizer(baseline_tokenizer, samples)
        base_tokens = baseline["total_tokens"]
        base_tpc = baseline["tokens_per_char"]
        report["baseline"] = baseline
        report["tokens_per_char_ratio"] = (
            report["tokens_per_char"] / base_tpc if base_tpc else 0.0
        )
        report["compression_gain_pct"] = (
            (1.0 - (report["total_tokens"] / base_tokens)) * 100.0 if base_tokens else 0.0
        )
    return report


class STEMTokenizer:
    """Convenience wrapper around a trained Hugging Face `tokenizers.Tokenizer`."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer

    @property
    def raw(self) -> Tokenizer:
        """Underlying `tokenizers.Tokenizer` instance."""
        return self._tokenizer

    @property
    def vocab_size(self) -> int:
        """Total vocabulary size including special tokens."""
        return self._tokenizer.get_vocab_size(with_added_tokens=True)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Encode text into a list of integer token IDs."""
        return list(self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        """Decode a list of integer token IDs back into UTF-8 text."""
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def special_token_id(self, token: str) -> int:
        """Return the fixed ID for a reserved special token."""
        if token not in SPECIAL_TOKEN_TO_ID:
            raise KeyError(f"Unknown special token: {token!r}")
        token_id = self._tokenizer.token_to_id(token)
        if token_id is None:
            raise KeyError(f"Special token {token!r} missing from tokenizer vocabulary")
        return token_id

    def token_to_str(self, token_id: int) -> str | None:
        """Return the raw vocabulary string for a token ID."""
        return self._tokenizer.id_to_token(token_id)

    def save(self, output_dir: str | Path) -> Path:
        """Save tokenizer.json, tokenizer_config.json, and special_tokens_map.json."""
        return _write_tokenizer_artifacts(self._tokenizer, output_dir)

    @classmethod
    def load(cls, path: str | Path) -> "STEMTokenizer":
        """Load a tokenizer from a directory containing `tokenizer.json` or a file path."""
        target = Path(path)
        if target.is_dir():
            target = target / "tokenizer.json"
        if not target.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {target}")
        tok = Tokenizer.from_file(str(target))
        verify_special_tokens(tok)
        return cls(tok)
