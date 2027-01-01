"""Unit tests for Stage 1 STEM & code Byte-Level BPE tokenizer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tokenizer import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    LATEX_COMMANDS,
    SPECIAL_TOKENS,
    STEMTokenizer,
    build_tokenizer,
    evaluate_fertility,
    load_tokenizer_config,
    tokenizer_sha256,
    train_tokenizer,
)

# Rich multi-domain STEM & code corpus with enough repetition to fill vocab_size=512.
STEM_CODE_CORPUS: list[str] = [
    '''<|lang_py|>def fibonacci(n: int) -> int:
    """Compute the n-th Fibonacci number iteratively."""
    if n <= 1:
        return n
    a, b = 0, 1
    for i in range(2, n + 1):
        a, b = b, a + b
    return b

def compute_power(base: float, exp: int) -> float:
    if (half := exp // 2) >= 0:
        return (base ** half) ** 2
    return base ** exp
''',
    """<|lang_c|>#include <stdio.h>
#include <stdlib.h>

typedef struct Node {
    int value;
    struct Node *next;
} Node;

int list_sum(const Node *head) {
    int total = 0;
    while (head != NULL && head->value >= 0) {
        total += head->value;
        head = head->next;
    }
    return total;
}

unsigned int rot_shift(unsigned int x, unsigned int k) {
    x <<= 2;
    x >>= 1;
    return (x & 0xff) | (x ^ k);
}
""",
    """<|lang_cpp|>#include <vector>
#include <memory>

template<typename T>
class Stack {
public:
    void push(const T &val) {
        data_.push_back(val);
    }
    bool empty() const {
        return data_.empty();
    }
private:
    std::vector<T> data_;
};

int run_cpp(void) {
    std::unique_ptr<Stack<int>> st = std::make_unique<Stack<int>>();
    st->push(42);
    return st->empty() ? 1 : 0;
}
""",
    """<|lang_js|>export async function fetchUser(client, id) {
    const profile = client?.users?.[id] ?? null;
    if (profile === null || profile !== undefined) {
        const format = (x) => `id=${x ** 2}`;
        const mask = (id >>> 1) >>> 0;
        return { label: format(id), mask, active: profile?.active ?? false };
    }
    return null;
}
""",
    r"""<|lang_math|>\begin{equation}
\frac{\partial u}{\partial t} = \alpha \nabla^2 u + \sum_{n=1}^{\infty} \frac{\sin(n \pi x)}{n^2}
\end{equation}
\int_{0}^{\infty} e^{-\lambda x} \, dx = \frac{1}{\lambda}, \quad \forall \lambda > 0, \; \exists C \in \mathbb{R}
\lim_{x \to 0} \frac{\sqrt{1 + x} - 1}{x} = \frac{1}{2} \approx 0.5 \neq 0, \quad \alpha \leq \beta \geq \gamma
\mathbf{F} = m \mathbf{a}, \quad \mathrm{det}(A) = \prod_{i=1}^{n} \sigma_i, \quad p \iff q \Rightarrow r \cdot s \times t \pm \epsilon
""",
    """<|lang_sci|>Greek math symbols: α β γ Δ θ λ μ π σ Σ Ω
Velocity v = dx/dt, momentum p = m * v, angular frequency ω = 2 * π / T.
Schrodinger equation: i * ħ * ∂ψ/∂t = H * ψ with eigenvalue λ and standard deviation σ.
""",
    "    indent4\n        indent8\n  indent2\n\tindent_tab\n",
    "operators: -> :: === !== => ?. ?? ??= ** **= // //= := <<< >>= <<= >>> >>>= "
    + "&& || ++ -- += -= *= /= %= &= |= ^= /* */ ... ## template<\n",
    "digits: 0 1 2 3 4 5 6 7 8 9 2027 1234567890 3.14159\n",
    " ".join(LATEX_COMMANDS) + "\n",
    # Extra occurrences so the compact vocab_size=512 unit-test BPE merges core tokens.
    "-> :: === => ?. \\frac template<    \n" * 6,
]

TEST_CORPUS_REPEATED = STEM_CODE_CORPUS * 12


@pytest.fixture(scope="module")
def trained_artifact(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("stem_tok")
    raw_tok = train_tokenizer(
        TEST_CORPUS_REPEATED,
        output_dir=out_dir,
        vocab_size=512,
        min_frequency=2,
    )
    return out_dir, STEMTokenizer(raw_tok)


def test_yaml_config_matches_spec():
    cfg = load_tokenizer_config(DEFAULT_CONFIG_PATH)
    assert cfg["vocab_size"] == 32768
    assert cfg["min_frequency"] == 2
    assert cfg["byte_level"] is True
    assert cfg["split_digits"] is True
    assert cfg["preserve_case"] is True
    assert cfg["preserve_unicode"] is True

    yaml_tokens = cfg["special_tokens"]
    assert len(yaml_tokens) == 32
    for idx, expected in enumerate(SPECIAL_TOKENS):
        assert yaml_tokens[idx] == expected

    # Ensure key indentation runs, operators, and LaTeX commands are declared.
    assert "\t" in cfg["indentation_runs"]
    assert "  " in cfg["indentation_runs"]
    assert "    " in cfg["indentation_runs"]
    assert "        " in cfg["indentation_runs"]
    for op in ("->", "::", "template<"):
        assert op in cfg["operators"]["c_cpp"]
    for op in ("===", "=>", "?."):
        assert op in cfg["operators"]["javascript"]
    for op in ("//", "**", ":=", "->"):
        assert op in cfg["operators"]["python"]
    for cmd in LATEX_COMMANDS:
        assert cmd in cfg["latex_commands"]


def test_special_tokens_exact_ids(trained_artifact):
    _, tok = trained_artifact
    assert len(SPECIAL_TOKENS) == 32

    expected_map = {
        0: "<|pad|>",
        1: "<|bos|>",
        2: "<|eos|>",
        3: "<|unk|>",
        4: "<|system|>",
        5: "<|user|>",
        6: "<|assistant|>",
        7: "<|end_turn|>",
        8: "<|code_start|>",
        9: "<|code_end|>",
        10: "<|math_start|>",
        11: "<|math_end|>",
        12: "<|think_start|>",
        13: "<|think_end|>",
        14: "<|lang_py|>",
        15: "<|lang_c|>",
        16: "<|lang_cpp|>",
        17: "<|lang_js|>",
        18: "<|lang_math|>",
        19: "<|lang_sci|>",
        **{20 + i: f"<|reserved_{i}|>" for i in range(12)},
    }

    untrained = build_tokenizer(vocab_size=32768)
    for idx, token in expected_map.items():
        assert SPECIAL_TOKENS[idx] == token
        assert untrained.token_to_id(token) == idx
        assert tok.special_token_id(token) == idx


def test_exact_vocab_size_and_artifacts(trained_artifact):
    out_dir, tok = trained_artifact
    assert tok.vocab_size == 512

    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        assert (out_dir / name).is_file()

    cfg_json = json.loads((out_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert cfg_json["pad_token"] == "<|pad|>"
    assert cfg_json["bos_token"] == "<|bos|>"
    assert cfg_json["eos_token"] == "<|eos|>"
    assert cfg_json["unk_token"] == "<|unk|>"
    assert len(cfg_json["added_tokens_decoder"]) == 32

    smap = json.loads((out_dir / "special_tokens_map.json").read_text(encoding="utf-8"))
    assert len(smap["additional_special_tokens"]) == 28

    sha_dir = tokenizer_sha256(out_dir)
    sha_file = tokenizer_sha256(out_dir / "tokenizer.json")
    assert sha_dir == sha_file
    assert len(sha_dir) == 64

    reloaded = STEMTokenizer.load(out_dir)
    assert reloaded.vocab_size == 512
    assert reloaded.encode("def f(x): return 2027") == tok.encode("def f(x): return 2027")


def test_lossless_round_trip_multidomain(trained_artifact):
    _, tok = trained_artifact
    samples = [
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        "int main(void) {\n    Node *p = head->next;\n    return p != NULL ? 0 : 1;\n}\n",
        "template<typename T>\nstd::vector<T> make_vec() { return {}; }\n",
        "const fn = (obj) => obj?.value ?? (a === b ? 1 : 0);\n",
        "α β γ Δ θ λ μ π σ Σ Ω",
        r"\frac{\partial f}{\partial x} = \sum_{k=0}^{\infty} \frac{\sqrt{k}}{k!} \cdot x^k",
        "<|system|>Exact<|end_turn|><|user|>Compute α+β<|end_turn|><|eos|>",
        "CaseSensitivity: Foo foo FOO Δ δ Σ σ Ω ω",
    ]
    for sample in samples:
        ids = tok.encode(sample)
        assert tok.decode(ids) == sample


def test_single_digit_splitting(trained_artifact):
    _, tok = trained_artifact
    ids = tok.encode("2027")
    assert len(ids) == 4
    assert [tok.decode([tid]) for tid in ids] == ["2", "0", "2", "7"]
    assert tok.decode(ids) == "2027"


def test_indentation_compression(trained_artifact):
    _, tok = trained_artifact
    indent4_ids = tok.encode("    ")
    indent8_ids = tok.encode("        ")
    assert len(indent4_ids) < 4
    assert len(indent8_ids) < 8
    assert tok.decode(indent4_ids) == "    "
    assert tok.decode(indent8_ids) == "        "


def test_operator_and_latex_preservation(trained_artifact):
    _, tok = trained_artifact
    for token in ("->", "::", "===", "=>", "?.", r"\frac"):
        ids = tok.encode(token)
        assert len(ids) == 1, f"Expected {token!r} to be a single token, got {[tok.decode([i]) for i in ids]}"
        assert tok.decode(ids) == token


def test_static_template_operator_preserved(trained_artifact):
    _, tok = trained_artifact
    ids = tok.encode("static template<typename T>")
    pieces = [tok.decode([i]) for i in ids]
    assert "template<" in pieces


def test_evaluate_fertility_with_and_without_baseline(trained_artifact, tmp_path):
    _, tok = trained_artifact
    samples = [
        "def f(x):\n    return x ** 2\n",
        "std::vector<int> v;\n    return v.empty();\n",
        r"\frac{a}{b} + \sum_{i=1}^{n} \alpha_i",
        "α β γ Δ θ λ μ π σ Σ Ω",
    ]
    report = evaluate_fertility(tok, samples)
    assert report["num_samples"] == len(samples)
    assert report["total_tokens"] > 0
    assert report["tokens_per_char"] > 0
    assert report["tokens_per_line"] > 0
    assert report["round_trip_accuracy"] == 1.0
    assert report["round_trip_failures"] == 0
    assert "baseline" not in report

    # Compare against a trained zero-merge byte-level baseline tokenizer (32 special + 256 bytes).
    baseline_raw = train_tokenizer(
        TEST_CORPUS_REPEATED,
        output_dir=tmp_path / "byte_baseline",
        vocab_size=288,
        min_frequency=1_000_000,
    )
    cmp_report = evaluate_fertility(tok, samples, baseline_tokenizer=baseline_raw)
    assert "baseline" in cmp_report
    assert cmp_report["baseline"]["total_tokens"] > cmp_report["total_tokens"]
    assert cmp_report["compression_gain_pct"] > 0.0
    assert 0.0 < cmp_report["tokens_per_char_ratio"] < 1.0


def test_save_method_and_invalid_special_token(trained_artifact, tmp_path):
    _, tok = trained_artifact
    saved_dir = tok.save(tmp_path / "saved_tok")
    assert (saved_dir / "tokenizer.json").is_file()
    assert (saved_dir / "tokenizer_config.json").is_file()
    assert (saved_dir / "special_tokens_map.json").is_file()

    with pytest.raises(KeyError):
        tok.special_token_id("<|does_not_exist|>")
