#!/usr/bin/env python3
"""CPU-only dataset shard quality audit script.

Uses only Python stdlib, numpy, and tokenizers (zero torch/GPU imports) so it
can run safely alongside live GPU training.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

BOS_ID = 1
EOS_ID = 2
LANG_TAGS: dict[int, str] = {
    14: "py",
    15: "c",
    16: "cpp",
    17: "js",
    18: "math",
    19: "sci",
}
CODE_LANGS = ("py", "c", "cpp", "js")
DOMAIN_ORDER = ("py", "c", "cpp", "js", "math", "sci")


def find_bin_shards(root_dir: Path) -> list[Path]:
    """Recursively find uint16 *.bin shards under root_dir in sorted order."""
    if not root_dir.exists():
        return []
    return sorted(
        (p for p in root_dir.rglob("*.bin") if p.is_file()),
        key=lambda p: p.relative_to(root_dir).as_posix(),
    )


def load_manifest_summary(root_dir: Path, label: str) -> None:
    """Print manifest.json summary (sources, version, total_tokens) if present."""
    manifest_path = root_dir / "manifest.json"
    if not manifest_path.is_file():
        print(f"MANIFEST ({label}): not found at {manifest_path}")
        return
    try:
        with manifest_path.open("r", encoding="utf-8") as fh:
            manifest = json.load(fh)
    except Exception as exc:
        print(f"MANIFEST ({label}): failed to read {manifest_path}: {exc}")
        return

    version = manifest.get("version", "N/A")
    total_tokens = manifest.get("total_tokens", "N/A")
    sources = manifest.get("source_datasets", manifest.get("sources", []))
    print(f"MANIFEST ({label}): {manifest_path}")
    print(f"  version: {version}")
    print(f"  total_tokens: {total_tokens}")
    print(f"  sources: {sources}")


def _extract_domain_and_body(raw_doc: np.ndarray) -> tuple[str, np.ndarray]:
    """Strip trailing EOS (2) and leading [tag_id, 1] header."""
    doc = raw_doc
    if doc.size > 0 and int(doc[-1]) == EOS_ID:
        doc = doc[:-1]
    if doc.size == 0:
        return "unknown", doc

    first = int(doc[0])
    if first in LANG_TAGS:
        domain = LANG_TAGS[first]
        if doc.size >= 2 and int(doc[1]) == BOS_ID:
            return domain, doc[2:]
        return domain, doc[1:]
    return "unknown", doc


def parse_shards(shard_paths: list[Path]) -> tuple[int, dict[str, list[np.ndarray]], list[np.memmap]]:
    """Parse uint16 shard files into per-domain document token arrays.

    Shards sharing the same parent directory are treated as one contiguous
    stream so documents split across shard boundaries are reconstructed intact.
    Returns (total_raw_tokens, docs_by_domain, memmaps_to_keep_alive).
    """
    total_raw_tokens = 0
    docs_by_domain: dict[str, list[np.ndarray]] = defaultdict(list)
    memmaps: list[np.memmap] = []

    by_parent: dict[Path, list[Path]] = defaultdict(list)
    for path in shard_paths:
        by_parent[path.parent].append(path)

    for parent in sorted(by_parent.keys()):
        carry: list[np.ndarray] = []
        for path in sorted(by_parent[parent]):
            size_bytes = path.stat().st_size
            if size_bytes == 0:
                continue
            if size_bytes % 2 != 0:
                print(f"WARNING: shard {path} has odd byte size ({size_bytes}); truncating last byte")
            n_tokens = size_bytes // 2
            mm = np.memmap(path, dtype=np.uint16, mode="r", shape=(n_tokens,))
            memmaps.append(mm)
            total_raw_tokens += n_tokens

            eos_positions = np.nonzero(mm == EOS_ID)[0]
            start = 0
            for pos in eos_positions:
                end = int(pos) + 1
                piece = mm[start:end]
                if carry:
                    carry.append(piece)
                    raw_doc = np.concatenate(carry)
                    carry = []
                else:
                    raw_doc = piece
                domain, body = _extract_domain_and_body(raw_doc)
                docs_by_domain[domain].append(body)
                start = end

            if start < n_tokens:
                carry.append(mm[start:])

        if carry:
            raw_doc = carry[0] if len(carry) == 1 else np.concatenate(carry)
            domain, body = _extract_domain_and_body(raw_doc)
            if body.size > 0 or domain != "unknown":
                docs_by_domain[domain].append(body)

    return total_raw_tokens, docs_by_domain, memmaps


def close_memmaps(memmaps: list[np.memmap]) -> None:
    """Close underlying mmap handles cleanly."""
    for mm in memmaps:
        mmap_obj = getattr(mm, "_mmap", None)
        if mmap_obj is not None:
            try:
                mmap_obj.close()
            except Exception:
                pass
    memmaps.clear()


def ordered_domains(docs_by_domain: dict[str, list[np.ndarray]]) -> list[str]:
    known = [d for d in DOMAIN_ORDER if d in docs_by_domain]
    extras = sorted(d for d in docs_by_domain if d not in DOMAIN_ORDER)
    return known + extras


def compute_dup_prefix_64(docs_by_domain: dict[str, list[np.ndarray]]) -> tuple[int, int, int]:
    """Count exact duplicate 64-token document prefixes across all train docs.

    Uses 16-byte BLAKE2b digests of raw 128-byte uint16 prefixes to stay light
    on RAM alongside live GPU training.
    Returns (dup_count, eligible_docs_ge_64, total_docs).
    """
    seen: set[bytes] = set()
    dup_count = 0
    eligible = 0
    total = 0

    for docs in docs_by_domain.values():
        for doc in docs:
            total += 1
            if doc.size < 64:
                continue
            eligible += 1
            digest = hashlib.blake2b(doc[:64].tobytes(), digest_size=16).digest()
            if digest in seen:
                dup_count += 1
            else:
                seen.add(digest)

    return dup_count, eligible, total


def has_loop8(doc: np.ndarray) -> bool:
    """Return True if doc >= 24 tokens has any 8-token n-gram repeating >= 3 times."""
    n = int(doc.size)
    if n < 24:
        return False
    raw = doc.tobytes()
    counts: dict[bytes, int] = {}
    # Each uint16 token is 2 bytes; an 8-token window is 16 bytes.
    limit = (n - 8) * 2
    for offset in range(0, limit + 1, 2):
        gram = raw[offset : offset + 16]
        c = counts.get(gram, 0) + 1
        if c >= 3:
            return True
        counts[gram] = c
    return False


def is_ctrl_heavy(text: str) -> bool:
    """Return True if text has > 2 non-whitespace control characters."""
    count = 0
    for ch in text:
        code = ord(ch)
        if (code < 32 and ch not in ("\n", "\r", "\t")) or code == 127:
            count += 1
            if count > 2:
                return True
    return False


def check_syntax(lang: str, text: str, binaries: dict[str, str | None]) -> bool | None:
    """Return True (valid), False (invalid), or None (skipped/binary missing)."""
    if lang == "py":
        try:
            ast.parse(text)
            return True
        except (SyntaxError, ValueError, TypeError):
            return False

    if lang == "js":
        node_bin = binaries.get("js")
        if not node_bin:
            return None
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".js", encoding="utf-8", errors="replace", delete=False
            ) as tmp:
                tmp.write(text)
                tmp_path = tmp.name
            proc = subprocess.run(
                [node_bin, "--check", tmp_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
            return proc.returncode == 0
        except subprocess.TimeoutExpired:
            return False
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    if lang in ("c", "cpp"):
        compiler = binaries.get(lang)
        if not compiler:
            return None
        std_lang = "c" if lang == "c" else "c++"
        try:
            proc = subprocess.run(
                [compiler, "-x", std_lang, "-fsyntax-only", "-"],
                input=text.encode("utf-8", errors="replace"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
            return proc.returncode == 0
        except subprocess.TimeoutExpired:
            return False

    return None


def compute_val_overlap_32(
    train_docs_by_domain: dict[str, list[np.ndarray]],
    val_docs_by_domain: dict[str, list[np.ndarray]],
) -> tuple[int, int]:
    """Compute exact 32-token window overlap between val and train docs.

    Val docs (>=32 tok) are checked on their first 256 tokens at stride 32.
    Train docs (>=32 tok) are sampled at stride max(32, len // 4).
    Indexes val windows (small) and scans train docs to keep RAM bounded.
    Returns (overlapping_val_docs, eligible_val_docs).
    """
    val_index: dict[bytes, list[int]] = defaultdict(list)
    val_doc_idx = 0
    for docs in val_docs_by_domain.values():
        for doc in docs:
            n = int(doc.size)
            if n < 32:
                continue
            limit = min(n, 256) - 32
            for pos in range(0, limit + 1, 32):
                win = doc[pos : pos + 32].tobytes()
                val_index[win].append(val_doc_idx)
            val_doc_idx += 1

    eligible_val = val_doc_idx
    if eligible_val == 0:
        return 0, 0

    matched: set[int] = set()
    for docs in train_docs_by_domain.values():
        for doc in docs:
            n = int(doc.size)
            if n < 32:
                continue
            stride = max(32, n // 4)
            limit = n - 32
            for pos in range(0, limit + 1, stride):
                win = doc[pos : pos + 32].tobytes()
                hits = val_index.get(win)
                if hits is not None:
                    matched.update(hits)
                    if len(matched) == eligible_val:
                        return eligible_val, eligible_val

    return len(matched), eligible_val


def format_pct(count: int, total: int) -> str:
    if total <= 0:
        return "0.00%"
    return f"{(100.0 * count / total):.2f}%"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CPU-only dataset shard quality audit")
    parser.add_argument("--train-dir", default="/content/work/shards", help="Training shards directory")
    parser.add_argument("--val-dir", default="/content/work/val_shards", help="Validation shards directory")
    parser.add_argument(
        "--tokenizer",
        default="/content/work/tokenizer/tokenizer.json",
        help="Path to tokenizer.json",
    )
    parser.add_argument("--sample-size", type=int, default=200, help="Quality sample size per domain")
    parser.add_argument("--syntax-samples", type=int, default=30, help="Syntax check samples per code lang")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rng = random.Random(args.seed)

    train_dir = Path(args.train_dir)
    val_dir = Path(args.val_dir)
    tok_path = Path(args.tokenizer)

    if not tok_path.is_file():
        print(f"ERROR: tokenizer not found: {tok_path}")
        return 1

    print("=" * 72)
    print("DATASET SHARD QUALITY AUDIT (CPU-only)")
    print("=" * 72)

    load_manifest_summary(train_dir, "train")
    if (val_dir / "manifest.json").is_file():
        load_manifest_summary(val_dir, "val")

    train_shards = find_bin_shards(train_dir)
    val_shards = find_bin_shards(val_dir)
    print(f"SHARD_FILES: train={len(train_shards)} val={len(val_shards)}")

    if not train_shards:
        print(f"ERROR: no *.bin shards found under --train-dir {train_dir}")
        return 1

    tokenizer = Tokenizer.from_file(str(tok_path))

    train_memmaps: list[np.memmap] = []
    val_memmaps: list[np.memmap] = []
    try:
        train_tokens, train_docs, train_memmaps = parse_shards(train_shards)
        val_tokens, val_docs, val_memmaps = parse_shards(val_shards) if val_shards else (0, {}, [])

        print(f"TRAIN_TOKENS: {train_tokens:,}")
        print(f"VAL_TOKENS: {val_tokens:,}")

        # Per-domain token length table (training docs, body tokens excluding header/EOS)
        domains = ordered_domains(train_docs)
        total_body_tokens = sum(int(doc.size) for docs in train_docs.values() for doc in docs)
        print()
        print("PER-DOMAIN TRAIN DISTRIBUTION (body tokens, excl. [tag, 1] and EOS 2):")
        header = f"{'domain':<8} {'docs':>10} {'tokens':>14} {'share':>8} {'min':>7} {'med':>8} {'p90':>8} {'max':>9}"
        print(header)
        print("-" * len(header))
        total_docs = 0
        for dom in domains:
            docs = train_docs[dom]
            n_docs = len(docs)
            total_docs += n_docs
            lengths = np.fromiter((int(d.size) for d in docs), dtype=np.int64, count=n_docs)
            dom_tokens = int(lengths.sum()) if n_docs else 0
            share = (100.0 * dom_tokens / total_body_tokens) if total_body_tokens > 0 else 0.0
            if n_docs > 0:
                l_min = int(lengths.min())
                l_med = int(np.median(lengths))
                l_p90 = int(np.percentile(lengths, 90))
                l_max = int(lengths.max())
            else:
                l_min = l_med = l_p90 = l_max = 0
            print(
                f"{dom:<8} {n_docs:>10,} {dom_tokens:>14,} {share:>7.2f}% "
                f"{l_min:>7,} {l_med:>8,} {l_p90:>8,} {l_max:>9,}"
            )
        print("-" * len(header))
        print(f"{'TOTAL':<8} {total_docs:>10,} {total_body_tokens:>14,} {100.0 if total_body_tokens else 0.0:>7.2f}%")

        # Duplicate 64-token prefixes across all training docs
        print()
        dup_count, eligible_64, all_train_docs = compute_dup_prefix_64(train_docs)
        print(
            f"DUP_PREFIX_64: {dup_count:,} / {eligible_64:,} "
            f"({format_pct(dup_count, eligible_64)}) "
            f"[eligible >=64 tok out of {all_train_docs:,} train docs]"
        )

        # Syntax check binary availability
        binaries: dict[str, str | None] = {
            "py": "ast.parse",
            "js": shutil.which("node"),
            "c": shutil.which("gcc"),
            "cpp": shutil.which("g++"),
        }
        print()
        print(
            "SYNTAX_TOOLS: "
            f"py=ast.parse, "
            f"js={'node' if binaries['js'] else 'MISSING'}, "
            f"c={'gcc' if binaries['c'] else 'MISSING'}, "
            f"cpp={'g++' if binaries['cpp'] else 'MISSING'}"
        )

        # Per-domain quality checks
        print()
        print(f"PER-DOMAIN QUALITY (sample_size={args.sample_size}, syntax_samples={args.syntax_samples}):")
        q_header = (
            f"{'domain':<8} {'n':>5} {'tiny':>16} {'bad_utf':>16} "
            f"{'ctrl':>16} {'non_ascii':>16} {'loop8':>16} {'syntax':>18}"
        )
        print(q_header)
        print("-" * len(q_header))

        snippets_by_domain: dict[str, list[str]] = {}

        for dom in domains:
            docs = train_docs[dom]
            n_sample = min(args.sample_size, len(docs))
            sampled_docs = rng.sample(docs, n_sample) if n_sample > 0 else []

            tiny = bad_utf = ctrl = non_ascii = loop8 = 0
            for doc in sampled_docs:
                if has_loop8(doc):
                    loop8 += 1
                text = tokenizer.decode(doc.tolist(), skip_special_tokens=False)
                if len(text.strip()) < 40:
                    tiny += 1
                if "\ufffd" in text:
                    bad_utf += 1
                if is_ctrl_heavy(text):
                    ctrl += 1
                if text:
                    non_ascii_chars = sum(1 for ch in text if ord(ch) > 127)
                    if (non_ascii_chars / len(text)) > 0.25:
                        non_ascii += 1

            # Syntax/compile check for code langs
            syntax_str = "n/a"
            if dom in CODE_LANGS:
                if not binaries.get(dom):
                    syntax_str = "skipped (missing)"
                elif len(docs) == 0 or args.syntax_samples <= 0:
                    syntax_str = "skipped (0 docs)"
                else:
                    n_syn = min(args.syntax_samples, len(docs))
                    syn_docs = rng.sample(docs, n_syn)
                    ok = 0
                    checked = 0
                    for doc in syn_docs:
                        text = tokenizer.decode(doc.tolist(), skip_special_tokens=False)
                        res = check_syntax(dom, text, binaries)
                        if res is None:
                            continue
                        checked += 1
                        if res:
                            ok += 1
                    syntax_str = f"{ok}/{checked} ({format_pct(ok, checked)})" if checked else "skipped"

            def _fmt(val: int, denom: int) -> str:
                return f"{val}/{denom} ({100.0 * val / denom:.1f}%)" if denom else "0/0"

            print(
                f"{dom:<8} {n_sample:>5} {_fmt(tiny, n_sample):>16} {_fmt(bad_utf, n_sample):>16} "
                f"{_fmt(ctrl, n_sample):>16} {_fmt(non_ascii, n_sample):>16} "
                f"{_fmt(loop8, n_sample):>16} {syntax_str:>18}"
            )

            # 2 random decoded sample snippets per domain (first 180 tokens, repr(...[:240]))
            n_snip = min(2, len(docs))
            snip_docs = rng.sample(docs, n_snip) if n_snip > 0 else []
            snippets_by_domain[dom] = [
                repr(tokenizer.decode(d[:180].tolist(), skip_special_tokens=False)[:240])
                for d in snip_docs
            ]

        # Validation overlap check
        print()
        if val_docs:
            val_total_docs = sum(len(v) for v in val_docs.values())
            overlap_count, eligible_val = compute_val_overlap_32(train_docs, val_docs)
            frac = (overlap_count / eligible_val) if eligible_val > 0 else 0.0
            print(
                f"VAL_OVERLAP_32: {overlap_count:,} / {eligible_val:,} "
                f"({frac:.4f}, {format_pct(overlap_count, eligible_val)}) "
                f"[val docs >=32 tok out of {val_total_docs:,} val docs]"
            )
        else:
            print("VAL_OVERLAP_32: skipped (no validation shards found)")

        # Decoded sample snippets
        print()
        print("SAMPLE SNIPPETS (2 random docs/domain, first 180 tokens, [:240]):")
        for dom in domains:
            for idx, snip in enumerate(snippets_by_domain.get(dom, []), start=1):
                print(f"[{dom} #{idx}] {snip}")

        print()
        print("AUDIT_COMPLETE")
        return 0
    finally:
        close_memmaps(train_memmaps)
        close_memmaps(val_memmaps)


if __name__ == "__main__":
    raise SystemExit(main())
