"""Unit tests for Stage 3 STEM & Code data pipeline (src/data.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import (  # noqa: E402
    AuditSampleWriter,
    ExactAndNearDeduplicator,
    FilterConfig,
    ShardDataset,
    ShardWriter,
    SPECIAL_TOKEN_IDS,
    check_dataset_access,
    filter_document,
    iter_jsonl_records,
    load_data_mixture,
    make_shingles,
    run_streaming_pipeline,
)


# ---------------------------------------------------------------------------
# Sample Fixtures (Clean STEM/Code vs. Disallowed / Broken Inputs)
# ---------------------------------------------------------------------------

CLEAN_PYTHON = '''"""Compute Fibonacci numbers using memoized iteration."""


def fibonacci(n: int) -> int:
    """Return the n-th Fibonacci number in O(n) time and O(1) space."""
    if n < 0:
        raise ValueError("n must be non-negative")
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
'''

CLEAN_C = """/* Compute dot product of two double-precision vectors in ISO C11. */
#include <stddef.h>

double dot_product(const double *a, const double *b, size_t n) {
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}
"""

CLEAN_CPP = """// Generic binary search helper using modern C++17 templates.
#include <vector>

template <typename T>
int binary_search(const std::vector<T>& arr, const T& target) {
    int lo = 0;
    int hi = static_cast<int>(arr.size()) - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (arr[mid] == target) return mid;
        if (arr[mid] < target) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}
"""

CLEAN_JS = """// Compute prefix sums of a numeric array using modern ES2022 syntax.
export function prefixSums(values) {
  const result = [];
  let running = 0;
  for (const v of values) {
    running += v;
    result.push(running);
  }
  return result;
}
"""

CLEAN_MATH = (
    "Theorem (Quadratic Formula): For any quadratic equation $ax^2 + bx + c = 0$ "
    "with $a \\neq 0$, the derivation completes the square to yield "
    "$x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}$. "
    "Taking the derivative of $f(x) = ax^2 + bx + c$ gives $f'(x) = 2ax + b = 0$."
)

CLEAN_SCIENCE = (
    "In classical mechanics, Newton's second law relates force $F$ to mass $m$ and "
    "acceleration $a = \\frac{dv}{dt}$ via the equation $F = m \\cdot a$. "
    "The derivation of kinetic energy integrates velocity: $K = \\int F\\,dx = \\frac{1}{2}mv^2$, "
    "and for a gas molecule at temperature $T$, probability follows the Maxwell-Boltzmann law."
)

BROKEN_PYTHON = '''def broken_func(x: int) -> int:
    """Missing closing parenthesis and colon causes SyntaxError."""
    if (x > 0
        return x * 2
    return 0
'''

MINIFIED_JS = (
    "function a(b,c){return b+c}function d(e,f){return e*f}" * 8
)

HISTORY_TEXT = (
    "The Ottoman Empire expanded rapidly during the 15th century, and the sultan's "
    "dynasty reshaped regional trade routes after the battle of Constantinople. "
    "Historians study how the medieval empire managed taxation and military campaigns."
)

HUMANITIES_TEXT = (
    "In this literary analysis of Shakespeare's sonnets, each stanza uses extended metaphor "
    "and classical literature allusions to explore mortality. Scholars of the humanities "
    "compare Baroque painting and postmodernism in twentieth-century cultural studies."
)

TRIVIA_TEXT = (
    "Fun fact and trivia quiz: Did you know that according to Guinness World Records, "
    "the world's largest desert is Antarctica? For another random fact, what is the "
    "capital city of Australia? Answer this crossword clue before the next pub quiz!"
)

POLITICS_TEXT = (
    "Ahead of the upcoming presidential election, the senator addressed voters at a "
    "campaign rally focusing on legislation, opinion poll trends, and the political party "
    "platform before the referendum on parliamentary reform."
)

POP_CULTURE_TEXT = (
    "Hollywood celebrities walked the red carpet before the Oscar awards ceremony, "
    "where the latest movie review predicted a huge box office weekend and paparazzi "
    "followed every pop star leaving the afterparty."
)

RECIPE_TEXT = (
    "Preheat the oven to 375 degrees F. Ingredients: 2 cups of flour, 1 tablespoon "
    "olive oil, 1 teaspoon baking powder, and minced garlic. Stir until smooth and "
    "bake on a lined baking sheet for 20 minutes before serving."
)

BOILERPLATE_TEXT = (
    "We use cookies to personalize content and analyze traffic. Please accept all cookies "
    "or manage cookie preferences in our cookie policy. By continuing you agree to our "
    "terms of service and privacy policy. All rights reserved."
)


# ---------------------------------------------------------------------------
# 1. Config Loading Tests
# ---------------------------------------------------------------------------

def test_load_data_mixture_yaml() -> None:
    cfg_path = REPO_ROOT / "configs" / "data_mixture.yaml"
    mixture = load_data_mixture(cfg_path)

    assert mixture.target_mixture == {
        "python": 0.25,
        "c_cpp": 0.22,
        "javascript": 0.13,
        "math": 0.25,
        "science": 0.15,
        "fluff": 0.0,
    }
    assert sum(mixture.target_mixture.values()) == pytest.approx(1.0)
    assert mixture.allowed_extensions == {".py", ".c", ".h", ".cpp", ".hpp", ".cc", ".js", ".mjs"}

    f = mixture.filters
    assert f.min_chars == 100
    assert f.max_chars == 100_000
    assert f.max_line_length == 200
    assert f.avg_line_length == 100
    assert f.min_alnum_ratio == 0.25
    assert f.minhash_ngram == 5
    assert f.minhash_num_perm == 128
    assert f.minhash_threshold == 0.85
    assert f.shard_tokens == 50_000_000

    for domain in ("python", "c_cpp", "javascript", "math", "science"):
        assert len(mixture.datasets[domain]) >= 2


# ---------------------------------------------------------------------------
# 2. Strict Domain Filter Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "domain,filename,text",
    [
        ("python", "fib.py", CLEAN_PYTHON),
        ("c", "vec.c", CLEAN_C),
        ("c_cpp", "search.cpp", CLEAN_CPP),
        ("javascript", "prefix.mjs", CLEAN_JS),
        ("math", None, CLEAN_MATH),
        ("science", None, CLEAN_SCIENCE),
    ],
)
def test_filter_accepts_clean_stem_and_code(domain: str, filename: str | None, text: str) -> None:
    res = filter_document(text, domain=domain, filename=filename)
    assert res.kept is True, f"Expected kept=True for {domain}, got {res}"
    assert res.reason.startswith("kept_")


@pytest.mark.parametrize(
    "domain,filename,text,expected_reason",
    [
        ("python", "broken.py", BROKEN_PYTHON, "rejected_python_syntax_error"),
        ("javascript", "app.js", MINIFIED_JS, "rejected_minified_bundle"),
        ("javascript", "bundle.min.js", CLEAN_JS, "rejected_minified_bundle"),
        ("javascript", "package-lock.json", CLEAN_JS, "rejected_lockfile"),
        ("python", "notes.txt", CLEAN_PYTHON, "rejected_disallowed_extension"),
        ("python", "foo_pb2.py", CLEAN_PYTHON, "rejected_autogenerated"),
        (
            "c",
            "bad.c",
            "/* Unclosed brace inside main function should fail delimiter check. */\n"
            "#include <stdio.h>\n"
            "int main(void) {\n"
            "    int x = 42;\n"
            "    if (x > 0) {\n"
            '        printf("value=%d\\n", x);\n'
            "        return 0;\n",
            "rejected_unbalanced_delimiters",
        ),
        ("math", None, HISTORY_TEXT, "rejected_history"),
        ("science", None, HUMANITIES_TEXT, "rejected_humanities"),
        ("math", None, TRIVIA_TEXT, "rejected_trivia"),
        ("science", None, POLITICS_TEXT, "rejected_politics"),
        ("science", None, POP_CULTURE_TEXT, "rejected_pop_culture"),
        ("math", None, RECIPE_TEXT, "rejected_recipes"),
        ("science", None, BOILERPLATE_TEXT, "rejected_boilerplate"),
        ("math", None, "This is a generic paragraph with plain words and zero equations or symbols at all repeated several times for length.", "rejected_low_stem_density"),
        ("python", "short.py", "def f(): return 1\n", "rejected_too_short"),
        ("python", "sym.py", ("# " + ("!@#$%^&*()_+" * 12) + "\n") * 2, "rejected_low_alnum_ratio"),
    ],
)
def test_filter_rejects_bad_samples_with_reason_codes(
    domain: str,
    filename: str | None,
    text: str,
    expected_reason: str,
) -> None:
    res = filter_document(text, domain=domain, filename=filename)
    assert res.kept is False, f"Expected rejection for {domain}/{filename}, got {res}"
    assert res.reason == expected_reason


def test_filter_handles_cpp_digit_separators_and_js_templates() -> None:
    cpp_code = """// Modern C++14 digit separator and string braces test.
#include <string>
int compute_limit() {
    const int max_val = 1'000'000;
    const std::string tag = "{not a real brace}";
    return max_val + static_cast<int>(tag.size());
}
"""
    js_code = """// ES2022 template literal with nested interpolation expression.
export function formatMetric(name, value) {
  const safe = { label: name, count: value };
  return `Metric ${safe.label} = ${safe.count} {raw}`;
}
"""
    assert filter_document(cpp_code, "c_cpp", "limit.cpp").kept is True
    assert filter_document(js_code, "javascript", "metric.js").kept is True


# ---------------------------------------------------------------------------
# 3. Two-Level Deduplication Tests
# ---------------------------------------------------------------------------

def test_deduplicator_exact_and_near_duplicate_and_window_flush() -> None:
    base_words = [
        f"term{i}" if i % 7 else "equation"
        for i in range(120)
    ]
    base_doc = " ".join(base_words)
    # Trailing variation gives true 5-gram Jaccard right around ~0.90
    near_words = base_words[:-7] + [f"delta{i}" for i in range(7)]
    near_doc = " ".join(near_words)

    s1 = make_shingles(base_doc, ngram=5)
    s2 = make_shingles(near_doc, ngram=5)
    true_jaccard = len(s1 & s2) / len(s1 | s2)
    assert 0.87 <= true_jaccard <= 0.94, f"Unexpected test Jaccard: {true_jaccard:.3f}"

    distinct_doc = " ".join(f"alpha_{i}_beta" for i in range(120))
    whitespace_dup = "  " + base_doc.replace(" ", "   \n  ") + "  "

    deduper = ExactAndNearDeduplicator(
        ngram=5,
        num_perm=128,
        threshold=0.85,
        window_size=2,
    )

    # First insert is unique
    assert deduper.check_and_add(base_doc) == (True, "unique")
    # Whitespace-normalized exact duplicate rejected via SHA-256
    assert deduper.check_and_add(whitespace_dup) == (False, "rejected_exact_duplicate")
    # ~90%-similar near-duplicate rejected via MinHash LSH
    assert deduper.check_and_add(near_doc) == (False, "rejected_near_duplicate")
    # Distinct document accepted (window_count becomes 2 == window_size)
    assert deduper.check_and_add(distinct_doc) == (True, "unique")
    assert deduper.window_count == 2

    # Next unique document triggers bounded window flush automatically
    third_doc = " ".join(f"gamma_{i}_omega" for i in range(120))
    assert deduper.check_and_add(third_doc) == (True, "unique")
    assert deduper.window_flushes == 1
    assert deduper.window_count == 1

    # Explicit flush resets window counter
    deduper.flush_window(flush_exact=False)
    assert deduper.window_flushes == 2
    assert deduper.window_count == 0
    # Exact SHA-256 cache remains intact unless flush_exact=True
    assert deduper.check_and_add(base_doc) == (False, "rejected_exact_duplicate")

    stats = deduper.stats()
    assert stats["exact_dups"] == 2
    assert stats["near_dups"] == 1
    assert stats["kept"] == 3


# ---------------------------------------------------------------------------
# 4. uint16 Shard Writer & np.memmap Reader Round-Trip Tests
# ---------------------------------------------------------------------------

def test_shard_writer_and_dataset_round_trip(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    docs = [
        ("python", [100, 101, 102, 32767], "HuggingFaceTB/smollm-corpus"),
        ("c", [200, 201, 202, 203, 204], "codeparrot/github-code-clean"),
        ("cpp", [300, 301, 302], "codeparrot/github-code-clean"),
        ("math", [400, 401, 402, 403, 404, 405], "open-web-math/open-web-math"),
    ]

    # Small shard_tokens forces multiple shards so cross-shard reading is verified
    with ShardWriter(
        output_dir=shard_dir,
        shard_tokens=10,
        prefix="train",
        tokenizer_sha256="deadbeef" * 8,
    ) as writer:
        for domain, toks, src in docs:
            writer.add_document(toks, domain=domain, source_dataset=src)
        writer.record_rejection("rejected_history")
        writer.record_rejection("rejected_minified_bundle")

    manifest_path = shard_dir / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["dtype"] == "uint16"
    assert manifest["kept_count"] == 4
    assert manifest["rejected_count"] == 2
    assert manifest["rejection_reasons"] == {
        "rejected_history": 1,
        "rejected_minified_bundle": 1,
    }
    assert manifest["tokenizer_sha256"] == "deadbeef" * 8
    assert len(manifest["shards"]) >= 3

    ds = ShardDataset(shard_dir, seq_len=8, verify_checksum=True)
    expected_docs = [
        [
            SPECIAL_TOKEN_IDS[tag],
            SPECIAL_TOKEN_IDS["<|bos|>"],
            *toks,
            SPECIAL_TOKEN_IDS["<|eos|>"],
        ]
        for (domain, toks, _), tag in zip(
            docs,
            ("<|lang_py|>", "<|lang_c|>", "<|lang_cpp|>", "<|lang_math|>"),
        )
    ]
    expected_flat = np.asarray([t for d in expected_docs for t in d], dtype=np.uint16)

    assert ds.total_tokens == expected_flat.size
    assert np.array_equal(ds.read_all(), expected_flat)

    # Verify (x, y) next-token shift
    x0, y0 = ds[0]
    assert x0.dtype == np.uint16 and y0.dtype == np.uint16
    assert np.array_equal(x0, expected_flat[:8])
    assert np.array_equal(y0, expected_flat[1:9])

    # Verify exact <|eos|> document boundaries across shard splits
    recovered = list(ds.iter_documents())
    assert len(recovered) == len(expected_docs)
    for got, exp in zip(recovered, expected_docs):
        assert got.tolist() == exp
    ds.close()

    # Corrupting a shard byte MUST fail SHA-256 checksum validation
    first_bin = shard_dir / manifest["shards"][0]["file"]
    raw = bytearray(first_bin.read_bytes())
    raw[0] ^= 0xFF
    first_bin.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ShardDataset(shard_dir, seq_len=8, verify_checksum=True)


# ---------------------------------------------------------------------------
# 5. Audit JSONL Writer & Streaming Pipeline End-to-End Tests
# ---------------------------------------------------------------------------

def test_audit_sample_writer_caps_and_schema(tmp_path: Path) -> None:
    audit_path = tmp_path / "data_audit_sample.jsonl"
    with AuditSampleWriter(audit_path, max_kept=50, max_rejected=50) as audit:
        for i in range(60):
            audit.record(
                text=f"Theorem {i}: x = {i} + 1, equation holds.",
                kept=True,
                domain="math",
                reason="kept_math_text",
                score=0.9,
                source="synthetic",
            )
            audit.record(
                text=f"Recipe {i}: preheat the oven and add olive oil.",
                kept=False,
                domain="math",
                reason="rejected_recipes",
                score=0.0,
                source="synthetic",
            )

    lines = audit_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 100
    parsed = [json.loads(line) for line in lines]
    assert sum(1 for r in parsed if r["status"] == "kept") == 50
    assert sum(1 for r in parsed if r["status"] == "rejected") == 50

    required_keys = {"status", "domain", "reason", "source", "score", "char_length", "sha256", "text_preview"}
    for row in parsed:
        assert required_keys.issubset(row.keys())
        assert len(row["sha256"]) == 64


class _DummyTokenizer:
    def encode(self, text: str) -> list[int]:
        # Deterministic byte-level encoding shifted above special token IDs [0..31]
        return [32 + b for b in text.encode("utf-8")[:64]]


def test_streaming_pipeline_offline_and_probe_helper(tmp_path: Path) -> None:
    mixture = load_data_mixture(REPO_ROOT / "configs" / "data_mixture.yaml")
    records = [
        {"text": CLEAN_PYTHON, "domain": "python", "filename": "fib.py", "source": "local_test"},
        {"text": CLEAN_PYTHON, "domain": "python", "filename": "fib.py", "source": "local_test"},
        {"text": BROKEN_PYTHON, "domain": "python", "filename": "bad.py", "source": "local_test"},
        {"text": CLEAN_MATH, "domain": "math", "filename": None, "source": "local_test"},
        {"text": HISTORY_TEXT, "domain": "science", "filename": None, "source": "local_test"},
    ]

    summary = run_streaming_pipeline(
        mixture=mixture,
        output_dir=tmp_path / "out_shards",
        tokenizer=_DummyTokenizer(),
        tokenizer_sha256="abc123",
        audit_path=tmp_path / "audit.jsonl",
        records_iter=records,
    )

    assert summary["processed"] == 5
    assert summary["manifest"]["kept_count"] == 2
    assert summary["manifest"]["rejected_count"] == 3
    assert summary["manifest"]["rejection_reasons"] == {
        "rejected_exact_duplicate": 1,
        "rejected_history": 1,
        "rejected_python_syntax_error": 1,
    }
    assert (tmp_path / "audit.jsonl").is_file()

    # Probe helper must never crash even when optional datasets pkg is absent
    probe = check_dataset_access("open-web-math/open-web-math")
    assert isinstance(probe, dict)
    assert {"dataset", "config", "accessible", "gated", "status", "error"}.issubset(probe.keys())


def test_iter_jsonl_records_and_local_jsonl_pipeline(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "local_corpus.jsonl"
    rows = [
        {"text": CLEAN_PYTHON, "filename": "fib.py"},
        {"text": CLEAN_PYTHON, "filename": "fib.py"},  # exact duplicate
        {"text": CLEAN_C, "domain": "c", "filename": "dot.c"},
        {"text": CLEAN_CPP, "domain": "cpp", "filename": "bsearch.cpp"},
        {"text": CLEAN_JS, "domain": "javascript", "filename": "prefix.mjs"},
        {"text": CLEAN_MATH, "domain": "math"},
        {"text": CLEAN_SCIENCE, "domain": "science"},
        {"text": HISTORY_TEXT, "domain": "science"},
        {"text": HUMANITIES_TEXT, "domain": "math"},
        {"text": TRIVIA_TEXT, "domain": "science"},
        {"text": BROKEN_PYTHON, "domain": "python", "filename": "broken.py"},
    ]
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n\n",
        encoding="utf-8",
    )

    loaded = list(iter_jsonl_records(jsonl_path))
    assert len(loaded) == len(rows)
    # Domain inferred from filename extension when omitted
    assert loaded[0]["domain"] == "python"
    assert loaded[0]["source"] == str(jsonl_path)

    # Custom text_field & default_domain support
    alt_path = tmp_path / "alt.jsonl"
    alt_path.write_text(json.dumps({"content": CLEAN_MATH}) + "\n", encoding="utf-8")
    alt_loaded = list(iter_jsonl_records(alt_path, default_domain="math", text_field="content"))
    assert alt_loaded[0]["domain"] == "math"
    assert alt_loaded[0]["text"] == CLEAN_MATH

    # Malformed JSON raises with line number unless skip_malformed=True
    bad_path = tmp_path / "bad.jsonl"
    bad_path.write_text('{"text": "ok"}\n{not valid json\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.jsonl:2"):
        list(iter_jsonl_records(bad_path))
    assert len(list(iter_jsonl_records(bad_path, skip_malformed=True))) == 1

    # End-to-end streaming pipeline directly from local JSONL -> uint16 shards
    mixture = load_data_mixture(REPO_ROOT / "configs" / "data_mixture.yaml")
    shard_dir = tmp_path / "jsonl_shards"
    summary = run_streaming_pipeline(
        mixture=mixture,
        output_dir=shard_dir,
        tokenizer=_DummyTokenizer(),
        tokenizer_sha256="jsonl123",
        audit_path=tmp_path / "jsonl_audit.jsonl",
        jsonl_paths=jsonl_path,
    )

    assert summary["processed"] == 11
    assert summary["manifest"]["kept_count"] == 6
    assert summary["manifest"]["rejected_count"] == 5
    assert summary["manifest"]["rejection_reasons"] == {
        "rejected_exact_duplicate": 1,
        "rejected_history": 1,
        "rejected_humanities": 1,
        "rejected_python_syntax_error": 1,
        "rejected_trivia": 1,
    }

    with ShardDataset(shard_dir, seq_len=8, verify_checksum=True) as ds:
        assert ds.total_tokens == summary["manifest"]["total_tokens"]
        recovered = list(ds.iter_documents())
        assert len(recovered) == 6
        expected_tags = [
            SPECIAL_TOKEN_IDS["<|lang_py|>"],
            SPECIAL_TOKEN_IDS["<|lang_c|>"],
            SPECIAL_TOKEN_IDS["<|lang_cpp|>"],
            SPECIAL_TOKEN_IDS["<|lang_js|>"],
            SPECIAL_TOKEN_IDS["<|lang_math|>"],
            SPECIAL_TOKEN_IDS["<|lang_sci|>"],
        ]
        assert [int(doc[0]) for doc in recovered] == expected_tags
        assert all(int(doc[-1]) == SPECIAL_TOKEN_IDS["<|eos|>"] for doc in recovered)
