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
    MATH_POSITIVE_SIGNALS,
    SCIENCE_POSITIVE_SIGNALS,
    ShardDataset,
    ShardWriter,
    SPECIAL_TOKEN_IDS,
    check_dataset_access,
    check_negative_blocklist,
    filter_code_document,
    filter_document,
    filter_stem_text_document,
    iter_jsonl_records,
    load_data_mixture,
    make_shingles,
    run_streaming_pipeline,
    strip_leading_license_comments,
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


# ---------------------------------------------------------------------------
# 6. Data v2 Rules: License Stripping, .h Routing, Qt/AFX, Blocklist Split
# ---------------------------------------------------------------------------

def test_strip_leading_license_comments() -> None:
    c_with_license = (
        "/*\n"
        " * Copyright (c) 2025 Example Corp. All rights reserved.\n"
        " * SPDX-License-Identifier: Apache-2.0\n"
        " */\n\n"
        "#include <stdint.h>\n"
        "int add(int a, int b) {\n"
        "    return a + b;\n"
        "}\n"
    )
    stripped_c = strip_leading_license_comments(c_with_license)
    assert "Copyright" not in stripped_c
    assert stripped_c.startswith("#include <stdint.h>")

    py_with_shebang_and_license = (
        "#!/usr/bin/env python3\n"
        "# Copyright 2025 Example Org\n"
        "# Licensed under the MIT License.\n\n"
        "# Real module comment\n"
        "def square(x: int) -> int:\n"
        "    return x * x\n"
    )
    stripped_py = strip_leading_license_comments(py_with_shebang_and_license)
    assert stripped_py.startswith("#!/usr/bin/env python3\n# Real module comment\n")
    assert "Copyright" not in stripped_py

    cpp_with_line_license = (
        "// SPDX-License-Identifier: BSD-3-Clause\n"
        "// All rights reserved.\n\n"
        "int main() { return 0; }\n"
    )
    assert strip_leading_license_comments(cpp_with_line_license).startswith("int main()")

    # Regular non-license comment must be preserved verbatim.
    normal_comment = "// Helper utility for matrix indexing.\nint idx(int r, int c) { return r * 4 + c; }\n"
    assert strip_leading_license_comments(normal_comment) == normal_comment

    # License-only file is rejected explicitly.
    license_only = (
        "/*\n"
        " * Copyright (c) 2025 Example Corp. All rights reserved.\n"
        " * Permission is hereby granted, free of charge, to any person obtaining a copy.\n"
        " */\n"
    )
    res = filter_code_document(license_only, "c", "lic.h")
    assert res.kept is False
    assert res.reason == "rejected_license_only"


@pytest.mark.parametrize(
    "header_code,expected_domain",
    [
        (
            "#ifndef MATH_OPS_H\n#define MATH_OPS_H\n"
            "int add_ints(int a, int b);\n"
            "double compute_norm(const double *vals, int count);\n"
            "void scale_vector(double *vals, double factor, int count);\n"
            "#endif\n",
            "c",
        ),
        (
            "#pragma once\n#include <vector>\n"
            "class MatrixSolver {\npublic:\n"
            "    double determinant(const std::vector<double>& data) const;\n"
            "    void normalize_rows(std::vector<double>& data);\n"
            "};\n",
            "cpp",
        ),
        (
            "#pragma once\nnamespace dsp {\n"
            "template<typename T>\n"
            "T clamp_sample(T value, T low, T high) { return value < low ? low : (value > high ? high : value); }\n"
            "}\n",
            "cpp",
        ),
        (
            "#ifndef C_ONLY_H\n#define C_ONLY_H\n"
            "/* classic example mentioning namespace and std::vector inside comment */\n"
            "typedef struct { double x; double y; } Point2D;\n"
            "double point_dist(const Point2D *a, const Point2D *b);\n"
            "#endif\n",
            "c",
        ),
    ],
)
def test_header_routing_c_vs_cpp(header_code: str, expected_domain: str) -> None:
    res = filter_code_document(header_code, "c", "sample.h")
    assert res.kept is True, f"Expected kept=True, got {res}"
    assert res.domain == expected_domain


def test_autogen_qt_afx_rejected_but_msc_ver_kept() -> None:
    # Qt generated filenames must be rejected.
    for fname in ("moc_widget.cpp", "ui_mainwindow.h", "qrc_icons.cpp"):
        res = filter_code_document(CLEAN_CPP, "cpp", fname)
        assert res.kept is False
        assert res.reason == "rejected_autogenerated"

    # Qt generated header banners must be rejected.
    qt_moc_header = (
        "/****************************************************************************\n"
        "** Meta object code from reading C++ file 'widget.h'\n"
        "** Created by: The Qt Meta Object Compiler version 68\n"
        "*****************************************************************************/\n"
        "#include <memory>\n"
        "int qt_meta_stub(void) { int value = 10; return value * 2; }\n"
    )
    assert filter_code_document(qt_moc_header, "cpp", "widget_gen.cpp").reason == "rejected_autogenerated"

    # MFC //{{AFX block must be rejected even mid-file.
    mfc_header = (
        "#pragma once\n"
        "class CMyDialog {\n"
        "public:\n"
        "    int do_work(int x) { return x + 1; }\n"
        "    void reset_state(int count) { value_ = count; }\n"
        "    //{{AFX_DATA(CMyDialog)\n"
        "    int value_;\n"
        "    //}}AFX_DATA\n"
        "};\n"
    )
    res_afx = filter_code_document(mfc_header, "cpp", "mydialog.h")
    assert res_afx.kept is False
    assert res_afx.reason == "rejected_autogenerated"

    # _MSC_VER compatibility guards must NOT be rejected.
    msc_code = (
        "#pragma once\n"
        "#ifdef _MSC_VER\n"
        "#define FORCE_INLINE __forceinline\n"
        "#else\n"
        "#define FORCE_INLINE inline\n"
        "#endif\n"
        "FORCE_INLINE int fast_square(int x) {\n"
        "    return x * x;\n"
        "}\n"
        "int compute_sum_sq(int a, int b) {\n"
        "    return fast_square(a) + fast_square(b);\n"
        "}\n"
    )
    res_msc = filter_code_document(msc_code, "c", "compat.h")
    assert res_msc.kept is True, f"_MSC_VER header should be kept, got {res_msc}"


def test_code_skips_topic_negative_blocklist_and_license_boilerplate() -> None:
    py_with_topics = '''# Copyright 2025 Example Corp. All rights reserved.
# SPDX-License-Identifier: MIT
"""Simulate an election tally and recipe cost helper for a poetry corpus."""


def tally_election_votes(ballots: list[str]) -> dict[str, int]:
    """Count dynasty and poetry labels without triggering web blocklists."""
    counts: dict[str, int] = {}
    for entry in ballots:
        counts[entry] = counts.get(entry, 0) + 1
    return counts
'''
    res = filter_code_document(py_with_topics, "python", "tally.py")
    assert res.kept is True, f"Code should not be rejected by topic blocklist: {res}"


def test_monarch_biology_exemption_and_history_rejection() -> None:
    monarch_bio = (
        "The monarch butterfly undergoes complete metamorphosis from caterpillar larva "
        "to adult insect feeding on milkweed plants. During seasonal migration across "
        "habitats, population density and temperature strongly influence survival rates "
        "in the ecosystem, demonstrating key principles of biology and evolution."
    )
    reason, matched = check_negative_blocklist(monarch_bio, domain="science")
    assert reason is None, f"Monarch in biology context should be exempt, matched {matched}"
    res_bio = filter_stem_text_document(
        monarch_bio,
        domain="cosmopedia_sci",
        signals=SCIENCE_POSITIVE_SIGNALS,
        min_hits=5,
        min_distinct_signals=5,
    )
    assert res_bio.kept is True, f"Expected monarch biology doc kept, got {res_bio}"

    monarch_history = (
        "The absolute monarch ruled the kingdom for four decades and expanded tax policy "
        "across every province while royal advisors negotiated succession treaties."
    )
    reason_hist, matched_hist = check_negative_blocklist(monarch_history, domain="math")
    assert reason_hist == "rejected_history"
    assert matched_hist is not None


def test_split_math_and_cosmopedia_science_signals() -> None:
    assert "=" not in MATH_POSITIVE_SIGNALS
    assert "$" not in MATH_POSITIVE_SIGNALS

    # Bare '$' and '=' without real math commands/words must fail math gate.
    weak_math = (
        "Here we write $a = 1$ and $b = 2$ and $c = 3$ and $d = 4$ and $e = 5$ "
        "in plain English sentences describing simple label assignments for each box."
    )
    res_weak = filter_stem_text_document(weak_math, domain="math", signals=MATH_POSITIVE_SIGNALS)
    assert res_weak.kept is False
    assert res_weak.reason == "rejected_low_stem_density"

    # Real math with 3+ hits passes.
    res_strong = filter_stem_text_document(CLEAN_MATH, domain="math", signals=MATH_POSITIVE_SIGNALS)
    assert res_strong.kept is True
    assert res_strong.details["stem_hits"] >= 3

    # Cosmopedia science requires 5+ distinct science terms (repeating 1 term fails).
    repeated_one_term = (
        "A molecule is small. Every molecule has parts. Another molecule moves around. "
        "Each molecule is studied carefully in a basic classroom discussion of molecules today."
    )
    res_cosmo_fail = filter_stem_text_document(
        repeated_one_term,
        domain="cosmopedia_sci",
        signals=SCIENCE_POSITIVE_SIGNALS,
        min_hits=5,
        min_distinct_signals=5,
    )
    assert res_cosmo_fail.kept is False
    assert res_cosmo_fail.reason == "rejected_low_stem_density"

    # Distinct 5+ science terms passes.
    cosmo_good = (
        "When an electron transitions between quantum orbital states inside an atom, "
        "it emits or absorbs a photon whose energy equals the frequency difference. "
        "Spectroscopy measures this wavelength pattern to identify each molecule and isotope."
    )
    res_cosmo_ok = filter_stem_text_document(
        cosmo_good,
        domain="cosmopedia_sci",
        signals=SCIENCE_POSITIVE_SIGNALS,
        min_hits=5,
        min_distinct_signals=5,
    )
    assert res_cosmo_ok.kept is True
    assert res_cosmo_ok.details["stem_distinct"] >= 5


def test_deduper_never_flush_window_and_state_roundtrip(tmp_path: Path) -> None:
    d1 = " ".join(f"alpha_{i}_physics" for i in range(40))
    d2 = " ".join(f"beta_{i}_chemistry" for i in range(40))
    d3 = " ".join(f"gamma_{i}_biology" for i in range(40))

    deduper = ExactAndNearDeduplicator(
        ngram=5,
        num_perm=64,
        threshold=0.85,
        window_size=1,
        never_flush_window=True,
    )
    assert deduper.check_and_add(d1) == (True, "unique")
    assert deduper.check_and_add(d2) == (True, "unique")
    assert deduper.check_and_add(d3) == (True, "unique")
    assert deduper.window_flushes == 0
    assert deduper.window_count == 3

    state_file = tmp_path / "dedup_state.pkl"
    deduper.save_state(state_file)

    restored = ExactAndNearDeduplicator.load_state(state_file)
    assert restored.never_flush_window is True
    assert restored.check_and_add(d1) == (False, "rejected_exact_duplicate")
    near_d2 = " ".join(d2.split()[:-2] + ["extra1", "extra2"])
    assert restored.check_and_add(near_d2) == (False, "rejected_near_duplicate")


def test_data_v2_config_and_build_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    from scripts.build_data_v2 import (
        _list_repo_data_files,
        build_data_v2,
        check_pes2o_fields,
        extract_filename,
        format_camel_ai_row,
        format_pes2o_text,
        is_cosmopedia_science_allowed,
        is_topic_in_val,
        load_v2_config,
    )

    cfg = load_v2_config(REPO_ROOT / "configs" / "data_mixture_v2.yaml")
    assert cfg["shard_tokens"] == 25_000_000
    assert cfg["expected_tokenizer_sha256"] == "0d979c311a0232516457b184c64a88dd0755dce9cc30bc27ba84a81a3957f776"
    assert sum(int(s["quota_tokens"]) for s in cfg["sources"]) == 300_000_000
    assert all(len(str(s["revision"])) == 40 and s["revision"] != "main" for s in cfg["sources"])

    # Schema probe fixes: arc_stack_js filename_field & reset23_cpp data_file_prefix
    sources_by_id = {s["id"]: s for s in cfg["sources"]}
    assert sources_by_id["arc_stack_js"]["filename_field"] == "max_stars_repo_path"
    assert sources_by_id["reset23_cpp"]["data_file_prefix"] == "data/train-"
    assert extract_filename({"max_stars_repo_path": "src/app.js"}, "max_stars_repo_path") == "src/app.js"

    fake_files = [
        "README.md",
        "data/cpp-00000-of-00001.parquet",
        "data/train-00000-of-00005.parquet",
        "data/train-00001-of-00005.parquet",
        "data/train-00004-of-00005.parquet",
    ]

    class _FakeHfApi:
        def list_repo_files(self, repo_id: str, repo_type: str, revision: str) -> list[str]:
            return fake_files

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=_FakeHfApi))
    filtered = _list_repo_data_files(
        "Reset23/the-stack-v2-filtered-cpp",
        None,
        "742e809713bea2b09576f63422b3b8ed47ed4f65",
        data_file_prefix="data/train-",
    )
    assert filtered == [
        "data/train-00000-of-00005.parquet",
        "data/train-00001-of-00005.parquet",
        "data/train-00004-of-00005.parquet",
    ]

    # camel-ai formatting (supports sub_topic and topic;)
    txt, topic = format_camel_ai_row(
        {"sub_topic": "Thermodynamics", "message_1": "State the first law.", "message_2": "dU = dQ - dW."}
    )
    assert txt == "Problem: State the first law.\nSolution: dU = dQ - dW."
    assert topic == "Thermodynamics"
    _, topic_semi = format_camel_ai_row(
        {"topic;": "Quantum Mechanics", "message_1": "Q?", "message_2": "A."}
    )
    assert topic_semi == "Quantum Mechanics"
    assert isinstance(is_topic_in_val("Thermodynamics", mod=20), bool)
    assert is_topic_in_val("Thermodynamics", mod=20) == is_topic_in_val("Thermodynamics", mod=20)

    # cosmopedia-v2 audience/format filtering
    assert is_cosmopedia_science_allowed({"format": "textbook", "audience": "college_students"})[0] is True
    assert is_cosmopedia_science_allowed({"format": "short_story", "audience": "college_students"})[0] is False
    assert is_cosmopedia_science_allowed({"format": "textbook", "audience": "young_children"})[0] is False

    # peS2o field filtering & references stripping + paragraph boundary truncation
    assert check_pes2o_fields({"s2fieldsofstudy": ["Physics", "Materials Science"]})[0] is True
    assert check_pes2o_fields({"s2fieldsofstudy": ["Chemistry", "History"]})[0] is False
    assert check_pes2o_fields({"s2fieldsofstudy": ["Economics"]})[0] is False

    paper = ("A" * 800) + "\n\nReferences\n[1] Smith 2020.\n[2] Jones 2021.\n"
    assert "Smith 2020" not in format_pes2o_text(paper, max_chars=24_000)

    long_para = "\n\n".join(f"Paragraph {i}: " + ("energy " * 40) for i in range(15))
    truncated = format_pes2o_text(long_para, max_chars=1200)
    assert len(truncated) <= 1320
    assert not truncated.endswith("energ")

    # End-to-end mini build_data_v2 with fake stream + hard quota failure check
    mini_cfg = tmp_path / "mini_v2.yaml"
    mini_cfg.write_text(
        json.dumps(
            {
                "version": 2,
                "shard_tokens": 1000,
                "sources": [
                    {
                        "id": "src_py",
                        "name": "fake/py",
                        "revision": "main",
                        "domain": "py",
                        "filter_kind": "code",
                        "text_field": "content",
                        "filename_field": "file_path",
                        "quota_tokens": 40,
                        "val_strategy": "last_n_files",
                        "val_files": 1,
                        "val_quota_tokens": 20,
                    },
                    {
                        "id": "src_c",
                        "name": "fake/c",
                        "revision": "main",
                        "domain": "c",
                        "filter_kind": "code",
                        "text_field": "content",
                        "filename_field": "file_path",
                        "quota_tokens": 20,
                        "val_strategy": "last_n_files",
                        "val_files": 1,
                        "val_quota_tokens": 10,
                    },
                    {
                        "id": "src_cpp",
                        "name": "fake/cpp",
                        "revision": "main",
                        "domain": "cpp",
                        "filter_kind": "code",
                        "text_field": "content",
                        "filename_field": "path",
                        "quota_tokens": 20,
                        "val_strategy": "last_n_files",
                        "val_files": 1,
                        "val_quota_tokens": 10,
                    },
                    {
                        "id": "src_js",
                        "name": "fake/js",
                        "revision": "main",
                        "domain": "js",
                        "filter_kind": "code",
                        "text_field": "content",
                        "filename_field": "path",
                        "quota_tokens": 20,
                        "val_strategy": "last_n_files",
                        "val_files": 1,
                        "val_quota_tokens": 10,
                    },
                    {
                        "id": "src_math",
                        "name": "fake/math",
                        "revision": "main",
                        "domain": "math",
                        "filter_kind": "math",
                        "text_field": "text",
                        "filename_field": None,
                        "quota_tokens": 20,
                        "val_strategy": "last_n_files",
                        "val_files": 1,
                        "val_quota_tokens": 10,
                    },
                    {
                        "id": "src_sci",
                        "name": "fake/sci",
                        "revision": "main",
                        "domain": "sci",
                        "filter_kind": "camel_ai",
                        "text_field": "message_2",
                        "filename_field": None,
                        "quota_tokens": 20,
                        "val_strategy": "topic_hash",
                        "val_quota_tokens": 10,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    def _fake_stream(source: dict, is_val: bool):
        tag = "val" if is_val else "train"
        dom = source["domain"]
        if dom == "py":
            # Inject exact val doc FIRST in train stream to confirm val->train dedup catches it.
            if not is_val:
                yield {"file_path": "dup_val.py", "content": "# Copyright 2025\ndef fn_val(n: int) -> int:\n    total = 0\n    for i in range(n):\n        total += i * 1\n    return total\n"}
            yield {"file_path": f"{tag}_a.py", "content": f"# Copyright 2025\ndef fn_{tag}(n: int) -> int:\n    total = 0\n    for i in range(n):\n        total += i * {1 if is_val else 2}\n    return total\n"}
        elif dom == "c":
            if is_val:
                yield {"file_path": "val.c", "content": CLEAN_C}
            else:
                yield {
                    "file_path": "train.c",
                    "content": (
                        "#include <stdint.h>\n"
                        "uint32_t hash_mix(uint32_t key, uint32_t seed) {\n"
                        "    uint32_t acc = key ^ seed;\n"
                        "    acc *= 0x85ebca6bu;\n"
                        "    acc ^= acc >> 13;\n"
                        "    return acc;\n"
                        "}\n"
                    ),
                }
        elif dom == "cpp":
            if is_val:
                yield {"path": "val.cpp", "content": CLEAN_CPP}
            else:
                yield {
                    "path": "train.cpp",
                    "content": (
                        "#include <numeric>\n#include <vector>\n"
                        "double compute_mean(const std::vector<double>& samples) {\n"
                        "    if (samples.empty()) return 0.0;\n"
                        "    double total = std::accumulate(samples.begin(), samples.end(), 0.0);\n"
                        "    return total / static_cast<double>(samples.size());\n"
                        "}\n"
                    ),
                }
        elif dom == "js":
            if is_val:
                yield {"path": "val.js", "content": CLEAN_JS}
            else:
                yield {
                    "path": "train.js",
                    "content": (
                        "export async function retryOperation(fn, attempts) {\n"
                        "  for (let idx = 0; idx < attempts; idx += 1) {\n"
                        "    const outcome = await fn(idx);\n"
                        "    if (outcome !== null) return outcome;\n"
                        "  }\n"
                        "  return null;\n"
                        "}\n"
                    ),
                }
        elif dom == "math":
            if is_val:
                yield {"text": CLEAN_MATH}
            else:
                yield {
                    "text": (
                        "Lemma (Euler Product): For any prime $p$ and complex exponent $s$ with "
                        "convergence threshold $\\operatorname{Re}(s) > 1$, the Riemann zeta "
                        "series equals the infinite product $\\prod_p (1 - p^{-s})^{-1}$. "
                        "By the fundamental theorem of arithmetic and uniqueness of prime factorization, "
                        "every positive integer has a unique derivation into prime powers."
                    )
                }
        elif dom == "sci":
            if is_val:
                yield {
                    "sub_topic": "topic_val",
                    "message_1": "Explain kinetic energy and force in classical mechanics.",
                    "message_2": CLEAN_SCIENCE,
                }
            else:
                yield {
                    "sub_topic": "topic_train",
                    "message_1": "Describe enzyme catalysis and ATP synthesis in cellular respiration.",
                    "message_2": (
                        "An enzyme lowers the activation energy of a biochemical reaction inside "
                        "a living cell membrane. During oxidative phosphorylation in mitochondria, "
                        "proton gradients drive ATP synthesis with measurable enthalpy and entropy changes "
                        "governed by thermodynamics and reaction kinetics."
                    ),
                }

    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    summary = build_data_v2(
        config_path=mini_cfg,
        tokenizer=_DummyTokenizer(),
        tokenizer_sha256="tok_v2",
        output_dir=tmp_path / "shards_v2",
        val_dir=tmp_path / "val_v2",
        scale=1.0,
        drive_checkpoint_dir=drive_dir,
        stream_factory=_fake_stream,
    )
    assert Path(summary["train_manifest"]).is_file()
    assert set(summary["val_manifests"].keys()) == {"py", "c", "cpp", "js", "math", "sci"}
    assert summary["dedup"]["exact_dups"] == 1
    assert (drive_dir / "manifest.json").is_file()
    assert (drive_dir / "dedup_state.pkl").is_file()

    # Hard quota miss must fail loudly.
    with pytest.raises(RuntimeError, match="HARD QUOTA MISS"):
        build_data_v2(
            config_path=mini_cfg,
            tokenizer=_DummyTokenizer(),
            tokenizer_sha256="tok_v2",
            output_dir=tmp_path / "shards_fail",
            val_dir=tmp_path / "val_fail",
            scale=100.0,
            stream_factory=_fake_stream,
        )


def test_tokenizer_sha256_verification_refuses_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    from scripts.build_data_v2 import main as build_v2_main
    from scripts.build_data_v2 import verify_tokenizer_sha256

    expected = "0d979c311a0232516457b184c64a88dd0755dce9cc30bc27ba84a81a3957f776"
    # Case-insensitive exact match passes; None/empty skips.
    verify_tokenizer_sha256(expected.upper(), expected)
    verify_tokenizer_sha256("anything", None)
    with pytest.raises(RuntimeError, match="Tokenizer SHA-256 mismatch"):
        verify_tokenizer_sha256("0" * 64, expected)

    # Verify main() enforces config expected_tokenizer_sha256 before running build.
    tok_file = tmp_path / "tok.json"
    tok_file.write_text("{}", encoding="utf-8")

    class _FakeTokenizerCls:
        @staticmethod
        def from_file(_path: str) -> _DummyTokenizer:
            return _DummyTokenizer()

    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=_FakeTokenizerCls))
    with pytest.raises(RuntimeError, match="Tokenizer SHA-256 mismatch"):
        build_v2_main(
            [
                "--config",
                str(REPO_ROOT / "configs" / "data_mixture_v2.yaml"),
                "--tokenizer",
                str(tok_file),
                "--output-dir",
                str(tmp_path / "out"),
                "--val-dir",
                str(tmp_path / "val"),
            ]
        )


def test_open_source_stream_lazy_per_file_and_deterministic_shuffle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import random
    import types

    from scripts.build_data_v2 import open_source_stream

    all_files = [f"data/part-{i:04d}.parquet" for i in range(10)] + ["data/val-0000.parquet"]
    expected_train = list(all_files[:-2])
    random.Random(42).shuffle(expected_train)
    assert expected_train != all_files[:-2]

    expected_val = list(all_files[-2:])

    class _FakeHfApi:
        def list_repo_files(self, repo_id: str, repo_type: str, revision: str) -> list[str]:
            return list(reversed(all_files))

    calls: list[tuple[str, str, int | None, int | None]] = []

    class _FakeDataset:
        def __init__(self, url: str) -> None:
            self.url = url
            self.shuffle_seed: int | None = None
            self.buffer_size: int | None = None

        def shuffle(self, seed: int, buffer_size: int) -> "_FakeDataset":
            self.shuffle_seed = seed
            self.buffer_size = buffer_size
            return self

        def __iter__(self):
            calls.append((self.url, "parquet" if self.url.endswith(".parquet") else "json", self.shuffle_seed, self.buffer_size))
            yield {"file": self.url}

    def _fake_load_dataset(fmt: str, data_files: dict[str, list[str]], split: str, streaming: bool):
        assert split == "split"
        assert streaming is True
        urls = data_files["split"]
        assert len(urls) == 1
        assert fmt == ("parquet" if urls[0].endswith(".parquet") else "json")
        return _FakeDataset(urls[0])

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=_FakeHfApi))
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=_fake_load_dataset))

    src = {
        "id": "lazy_test",
        "name": "org/ds",
        "revision": "abc123",
        "val_strategy": "last_n_files",
        "val_files": 2,
    }

    # Train: deterministically shuffled, single-file lazy load, per-file shuffle seed offset.
    train_rows = list(open_source_stream(src, is_val=False, shuffle_seed=42, shuffle_buffer_size=128))
    expected_train_urls = [f"hf://datasets/org/ds@abc123/{p}" for p in expected_train]
    assert [r["file"] for r in train_rows] == expected_train_urls
    assert [c[0] for c in calls] == expected_train_urls
    assert [c[2] for c in calls] == [42 + i for i in range(len(expected_train))]
    assert all(c[3] == 128 for c in calls)

    # Stopping early only opens the first file.
    calls.clear()
    first_train = next(open_source_stream(src, is_val=False, shuffle_seed=42, shuffle_buffer_size=128))
    assert first_train["file"] == expected_train_urls[0]
    assert len(calls) == 1

    # Val: strictly isolated, sorted order, no shuffle.
    calls.clear()
    val_rows = list(open_source_stream(src, is_val=True, shuffle_seed=42, shuffle_buffer_size=128))
    expected_val_urls = [f"hf://datasets/org/ds@abc123/{p}" for p in expected_val]
    assert [r["file"] for r in val_rows] == expected_val_urls
    assert all(c[2] is None and c[3] is None for c in calls)
    assert set(expected_train_urls).isdisjoint(expected_val_urls)


def test_build_one_source_progress_prints(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts.build_data_v2 import _build_one_source

    src = {
        "id": "prog_src",
        "name": "fake/prog",
        "domain": "py",
        "filter_kind": "code",
        "text_field": "content",
        "filename_field": "file_path",
    }
    deduper = ExactAndNearDeduplicator(ngram=5, num_perm=64, threshold=0.85, never_flush_window=True)
    # 2,000 rejected rows followed by 1 kept row meeting quota.
    rows = [{"file_path": "notes.txt", "content": CLEAN_PYTHON} for _ in range(2_000)]
    rows.append({"file_path": "ok.py", "content": CLEAN_PYTHON})

    _build_one_source(
        source=src,
        rows_iter=rows,
        out_dir=tmp_path,
        prefix="prog_src",
        quota_tokens=10,
        tokenizer=_DummyTokenizer(),
        tokenizer_sha256="tok",
        special_tokens=dict(SPECIAL_TOKEN_IDS),
        filter_cfg=FilterConfig(),
        allowed_extensions=frozenset({".py"}),
        deduper=deduper,
        shard_tokens=1_000,
        cosmo_min_distinct=5,
        pes2o_max_chars=24_000,
        label="train",
    )
    out = capsys.readouterr().out.strip().splitlines()
    assert any("[train] prog_src: 0/10 (0.0%) | processed=2,000 | kept=0" in line for line in out)
    assert any("processed=2,001 | kept=1" in line for line in out)


def test_camel_ai_zip_loader_isolation_and_deterministic_shuffle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import random
    import types
    import zipfile

    from scripts.build_data_v2 import (
        _iter_camel_ai_zip,
        is_topic_in_val,
        load_v2_config,
        open_source_stream,
    )

    # Confirm explicit zip_file configuration on all 3 camel_* entries.
    cfg = load_v2_config(REPO_ROOT / "configs" / "data_mixture_v2.yaml")
    by_id = {s["id"]: s for s in cfg["sources"]}
    assert by_id["camel_physics"]["zip_file"] == "physics.zip"
    assert by_id["camel_chemistry"]["zip_file"] == "chemistry.zip"
    assert by_id["camel_biology"]["zip_file"] == "biology.zip"

    # Build a deterministic set of val and train topics for mod=20.
    val_topics: list[str] = []
    train_topics: list[str] = []
    idx = 0
    while len(val_topics) < 4 or len(train_topics) < 20:
        topic = f"topic_{idx:04d}"
        idx += 1
        if is_topic_in_val(topic, mod=20):
            if len(val_topics) < 4:
                val_topics.append(topic)
        else:
            if len(train_topics) < 20:
                train_topics.append(topic)

    # Write zip with intentionally unsorted member names plus entries to skip.
    zip_path = tmp_path / "physics.zip"
    entries: list[tuple[str, dict[str, str]]] = []
    for i, t in enumerate(val_topics):
        entries.append((f"val_{i:03d}.json", {"sub_topic": t, "message_1": f"VQ{i}", "message_2": f"VA{i}"}))
    for i, t in enumerate(train_topics):
        entries.append((f"train_{i:03d}.json", {"sub_topic": t, "message_1": f"TQ{i}", "message_2": f"TA{i}"}))

    with zipfile.ZipFile(zip_path, "w") as zf:
        for member, payload in reversed(entries):
            zf.writestr(member, json.dumps(payload))
        zf.writestr("__MACOSX/._ignored.json", json.dumps({"sub_topic": "junk", "message_1": "x", "message_2": "y"}))
        zf.writestr("malformed.json", "{not valid json")
        zf.writestr("non_utf8.json", b"\xff\xfe\x00\x01")
        zf.writestr("list_entry.json", json.dumps(["not", "a", "dict"]))
        zf.writestr("README.txt", "ignore me")

    download_calls: list[tuple[str, str, str, str]] = []

    def _fake_hf_hub_download(repo_id: str, filename: str, repo_type: str, revision: str) -> str:
        download_calls.append((repo_id, filename, repo_type, revision))
        return str(zip_path)

    def _fail_load_dataset(*args, **kwargs):
        raise AssertionError("datasets.load_dataset must not be called for camel-ai zip sources")

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=_fake_hf_hub_download))
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=_fail_load_dataset))

    rev = "a7a962cb4da69bc7c9d1a41231066cffc5eec93d"
    src = {
        "id": "camel_physics",
        "name": "camel-ai/physics",
        "zip_file": "physics.zip",
        "revision": rev,
        "domain": "sci",
        "filter_kind": "camel_ai",
        "val_strategy": "topic_hash",
        "val_topic_mod": 20,
    }

    # Direct helper yields only valid JSON dicts in sorted member name order.
    direct_rows = list(_iter_camel_ai_zip("camel-ai/physics", rev, "physics.zip"))
    sorted_expected_all = [payload for _, payload in sorted(entries, key=lambda kv: kv[0])]
    assert direct_rows == sorted_expected_all
    assert download_calls == [("camel-ai/physics", "physics.zip", "dataset", rev)]

    # Val: isolated, sorted order, no shuffle.
    val_rows = list(open_source_stream(src, is_val=True, shuffle_seed=42))
    expected_val = [p for m, p in sorted(entries, key=lambda kv: kv[0]) if m.startswith("val_")]
    assert val_rows == expected_val

    # Train: isolated, deterministically shuffled across the whole dataset.
    train_rows_1 = list(open_source_stream(src, is_val=False, shuffle_seed=42))
    train_rows_2 = list(open_source_stream(src, is_val=False, shuffle_seed=42))
    expected_train_sorted = [p for m, p in sorted(entries, key=lambda kv: kv[0]) if m.startswith("train_")]
    expected_train_shuffled = list(expected_train_sorted)
    random.Random(42).shuffle(expected_train_shuffled)

    assert train_rows_1 == expected_train_shuffled
    assert train_rows_2 == expected_train_shuffled
    assert train_rows_1 != expected_train_sorted
    assert {r["sub_topic"] for r in val_rows}.isdisjoint({r["sub_topic"] for r in train_rows_1})

    # Also verify fallback zip name derivation when zip_file is omitted on camel_ai.
    src_inferred = {k: v for k, v in src.items() if k != "zip_file"}
    download_calls.clear()
    inferred_val = list(open_source_stream(src_inferred, is_val=True, shuffle_seed=42))
    assert inferred_val == expected_val
    assert download_calls == [("camel-ai/physics", "physics.zip", "dataset", rev)]
