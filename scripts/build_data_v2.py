#!/usr/bin/env python3
"""Data v2 Builder: Global-deduped 300M-token STEM & Code corpus pipeline.

Features:
- `--probe-schemas-only`: inspect HF dataset column names, config names, and
  gating status before downloading any large data.
- Builds held-out validation FIRST across 6 isolated folders
  (`py`, `c`, `cpp`, `js`, `math`, `sci`), feeds every val doc into the global
  `ExactAndNearDeduplicator(never_flush_window=True)`, then streams train
  sources with `.shuffle(seed=42, buffer_size=10_000)`.
- Enforces hard per-source token quotas (fails loudly with non-zero exit if any
  source misses its quota; zero silent spill-over).
- Saves per-source shards, per-source manifest JSON, and global dedup state
  atomically after each source so Colab disconnects resume cleanly; merges into
  one canonical `manifest.json` at the end.
- Optional `--drive-checkpoint-dir` syncs shards, manifests, and dedup state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import (  # noqa: E402
    ALLOWED_EXTENSIONS,
    DEFAULT_COSMOPEDIA_MIN_DISTINCT_SCIENCE_TERMS,
    DEFAULT_MATH_MIN_HITS,
    MATH_POSITIVE_SIGNALS,
    SCIENCE_POSITIVE_SIGNALS,
    SPECIAL_TOKEN_IDS,
    ExactAndNearDeduplicator,
    FilterConfig,
    FilterResult,
    ShardWriter,
    filter_code_document,
    filter_stem_text_document,
    sha256_bytes,
    sha256_file,
    strip_leading_license_comments,
)

VAL_DOMAINS: tuple[str, ...] = ("py", "c", "cpp", "js", "math", "sci")

_STORY_FORMAT_RE = re.compile(
    r"\b(story|stories|short[_\s-]?story|fiction|fictional|tale|novel|fairy|"
    r"narrative|dialogue|script|poem|poetry|play|comic)\b",
    re.IGNORECASE,
)

_CHILDREN_AUDIENCE_RE = re.compile(
    r"\b(child|children|kid|kids|toddler|toddlers|preschool|kindergarten|"
    r"elementary|primary[_\s-]?school|grade[_\s-]?school|middle[_\s-]?school|"
    r"young[_\s-]?(?:child|kid|reader|learner|student))\b",
    re.IGNORECASE,
)

_PES2O_ALLOWED_STEM_FIELDS: frozenset[str] = frozenset(
    {
        "physics",
        "chemistry",
        "biology",
        "materials science",
        "materials",
    }
)

_PES2O_REJECTED_NON_STEM_FIELDS: frozenset[str] = frozenset(
    {
        "history",
        "art",
        "arts",
        "humanities",
        "law",
        "business",
        "economics",
        "sociology",
        "psychology",
        "political science",
        "philosophy",
        "education",
        "linguistics",
        "literature",
        "geography",
        "journalism",
        "archaeology",
        "anthropology",
        "theology",
        "religion",
        "music",
        "film",
        "theater",
        "sports",
        "marketing",
        "management",
        "finance",
        "accounting",
    }
)

_REFERENCES_HEADING_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:#{1,6}[ \t]*)?(?:\d+\.?[ \t]*)?"
    r"(?:references|bibliography|works[ \t]+cited|literature[ \t]+cited)"
    r"[ \t]*:?[ \t]*(?:\n|$)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Atomic IO & Drive Sync Helpers
# ---------------------------------------------------------------------------

def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    text = json.dumps(dict(payload), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)
    return path


def _atomic_copy_file(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(dst.name + ".tmp")
    with src.open("rb") as f_src, tmp_path.open("wb") as f_dst:
        shutil.copyfileobj(f_src, f_dst, length=8 * 1024 * 1024)
        f_dst.flush()
        os.fsync(f_dst.fileno())
    os.replace(tmp_path, dst)
    return dst


def _sync_to_drive(files: Sequence[Path], base_dir: Path, drive_dir: Path | None) -> None:
    if drive_dir is None:
        return
    if not drive_dir.exists():
        return
    for src in files:
        if not src.is_file():
            continue
        rel = src.relative_to(base_dir)
        _atomic_copy_file(src, drive_dir / rel)


# ---------------------------------------------------------------------------
# Config Loading
# ---------------------------------------------------------------------------

def load_v2_config(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(raw).__name__}")
    sources = raw.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError(f"Expected non-empty 'sources' list in {cfg_path}")
    return raw


def _build_filter_config(raw: Mapping[str, Any]) -> FilterConfig:
    rf = raw.get("filters", {})
    return FilterConfig(
        min_chars=int(rf.get("min_chars", 100)),
        max_chars=int(rf.get("max_chars", 100_000)),
        max_line_length=int(rf.get("max_line_length", 200)),
        avg_line_length=float(rf.get("avg_line_length", 100.0)),
        min_alnum_ratio=float(rf.get("min_alnum_ratio", 0.25)),
        min_stem_hits=int(rf.get("min_stem_hits", DEFAULT_MATH_MIN_HITS)),
        min_stem_density=float(rf.get("min_stem_density", 0.01)),
        minhash_ngram=int(rf.get("minhash_ngram", 5)),
        minhash_num_perm=int(rf.get("minhash_num_perm", 128)),
        minhash_threshold=float(rf.get("minhash_threshold", 0.85)),
        dedup_window_size=int(rf.get("dedup_window_size") or 10_000),
        shard_tokens=int(rf.get("shard_tokens", raw.get("shard_tokens", 25_000_000))),
        val_tokens_target=int(rf.get("val_tokens_per_domain", 300_000)),
        audit_kept_samples=int(rf.get("audit_kept_samples", 50)),
        audit_rejected_samples=int(rf.get("audit_rejected_samples", 50)),
    )


def _extract_token_ids(encoded: Any) -> list[int]:
    if hasattr(encoded, "ids"):
        return [int(x) for x in encoded.ids]
    return [int(x) for x in encoded]


# ---------------------------------------------------------------------------
# Source-Specific Formatters & Filters
# ---------------------------------------------------------------------------

def extract_filename(row: Mapping[str, Any], preferred_field: str | None = None) -> str | None:
    """Resolve source filename using preferred_field, then file_path/path/filename."""
    candidates: list[str] = []
    if preferred_field:
        candidates.append(preferred_field)
    for fallback in ("file_path", "path", "filename"):
        if fallback not in candidates:
            candidates.append(fallback)
    for key in candidates:
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return None


def format_camel_ai_row(row: Mapping[str, Any]) -> tuple[str, str]:
    """Format a camel-ai row into 'Problem: ...\\nSolution: ...' and extract topic key.

    Reads `sub_topic` (or `topic;`, falling back to `topic`), `message_1`, and `message_2`.
    Returns ("", topic_key) if either message is missing/empty.
    """
    raw_topic = row.get("sub_topic")
    if raw_topic is None or not str(raw_topic).strip():
        raw_topic = row.get("topic;")
    if raw_topic is None or not str(raw_topic).strip():
        raw_topic = row.get("topic", "")
    topic_key = str(raw_topic or "").strip()

    m1 = str(row.get("message_1") or "").strip()
    m2 = str(row.get("message_2") or "").strip()
    if not m1 or not m2:
        return "", topic_key
    return f"Problem: {m1}\nSolution: {m2}", topic_key


def is_topic_in_val(topic: str, mod: int = 20) -> bool:
    """Deterministically assign camel-ai topics to val by SHA-256 hash bucket."""
    if mod <= 0:
        raise ValueError(f"mod must be > 0, got {mod}")
    digest = sha256_bytes(topic.strip().lower().encode("utf-8"))
    return (int(digest[:8], 16) % mod) == 0


def is_cosmopedia_science_allowed(row: Mapping[str, Any]) -> tuple[bool, str]:
    """Drop story formats and children's audiences from cosmopedia-v2 rows."""
    fmt = re.sub(r"[_-]+", " ", str(row.get("format") or "")).strip()
    audience = re.sub(r"[_-]+", " ", str(row.get("audience") or "")).strip()
    if fmt and _STORY_FORMAT_RE.search(fmt):
        return False, "rejected_cosmopedia_story_format"
    if audience and _CHILDREN_AUDIENCE_RE.search(audience):
        return False, "rejected_cosmopedia_children_audience"
    return True, "ok"


def _normalize_s2_fields(raw_fields: Any) -> list[str]:
    if raw_fields is None:
        return []
    if isinstance(raw_fields, str):
        text = raw_fields.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                return _normalize_s2_fields(parsed)
            except json.JSONDecodeError:
                pass
        return [part.strip().lower() for part in re.split(r"[,;/|]", text) if part.strip()]
    if isinstance(raw_fields, Mapping):
        for key in ("category", "name", "field"):
            if key in raw_fields:
                return _normalize_s2_fields(raw_fields[key])
        return []
    if isinstance(raw_fields, (list, tuple, set)):
        out: list[str] = []
        for item in raw_fields:
            out.extend(_normalize_s2_fields(item))
        return out
    return [str(raw_fields).strip().lower()]


def check_pes2o_fields(row: Mapping[str, Any]) -> tuple[bool, str]:
    """Require physics/chemistry/biology/materials and reject non-STEM labels."""
    raw = row.get("s2fieldsofstudy")
    if raw is None and isinstance(row.get("metadata"), Mapping):
        meta = row["metadata"]
        raw = meta.get("s2fieldsofstudy") or meta.get("fields_of_study")
    if raw is None:
        raw = row.get("fields_of_study")

    labels = _normalize_s2_fields(raw)
    if not labels:
        return False, "rejected_pes2o_missing_fields"

    has_allowed_stem = any(
        any(allowed in lbl for allowed in _PES2O_ALLOWED_STEM_FIELDS)
        for lbl in labels
    )
    if not has_allowed_stem:
        return False, "rejected_pes2o_non_target_field"

    for lbl in labels:
        for bad in _PES2O_REJECTED_NON_STEM_FIELDS:
            if re.search(rf"\b{re.escape(bad)}\b", lbl):
                return False, "rejected_pes2o_non_stem_field"
    return True, "ok"


def format_pes2o_text(text: str, max_chars: int = 24_000) -> str:
    """Strip references section and truncate at a paragraph boundary near max_chars."""
    if not text:
        return ""
    cleaned = text.strip()

    # Only strip a references section that begins after the first 25% of the document
    # (avoids cutting off an intro table of contents or stray mention).
    search_start = min(len(cleaned) // 4, 2_000)
    match = _REFERENCES_HEADING_RE.search(cleaned, pos=search_start)
    if match is not None:
        cleaned = cleaned[: match.start()].rstrip()

    if len(cleaned) <= max_chars:
        return cleaned

    # Prefer truncating cleanly at the last paragraph boundary before max_chars.
    cut = cleaned.rfind("\n\n", 0, max_chars)
    if cut < max_chars // 2:
        # Try slightly past max_chars (up to +10%) so paragraphs stay whole.
        nxt_cut = cleaned.find("\n\n", max_chars, int(max_chars * 1.1))
        if nxt_cut != -1:
            cut = nxt_cut
        else:
            nl_cut = cleaned.rfind("\n", 0, max_chars)
            if nl_cut >= max_chars // 2:
                cut = nl_cut
            else:
                ws_cut = cleaned.rfind(" ", 0, max_chars)
                cut = ws_cut if ws_cut > 0 else max_chars
    return cleaned[:cut].rstrip()


def filter_and_prepare_v2_row(
    row: Mapping[str, Any],
    source: Mapping[str, Any],
    filter_cfg: FilterConfig,
    allowed_extensions: frozenset[str] = ALLOWED_EXTENSIONS,
    *,
    cosmo_min_distinct: int = DEFAULT_COSMOPEDIA_MIN_DISTINCT_SCIENCE_TERMS,
    pes2o_max_chars: int = 24_000,
) -> tuple[FilterResult, str]:
    """Apply source-specific formatting & strict v2 filtering.

    Returns (FilterResult, text_ready_for_dedup_and_tokenizing).
    """
    kind = str(source.get("filter_kind", source.get("domain", ""))).lower().strip()
    domain = str(source.get("domain", "")).lower().strip()
    text_field = str(source.get("text_field", "text"))
    filename = extract_filename(row, source.get("filename_field"))

    if kind == "code":
        raw_text = str(row.get(text_field) or "")
        fres = filter_code_document(
            text=raw_text,
            domain=domain,
            filename=filename,
            config=filter_cfg,
            allowed_extensions=allowed_extensions,
        )
        if not fres.kept:
            return fres, ""
        stripped = strip_leading_license_comments(raw_text)
        return fres, stripped

    if kind == "math":
        raw_text = str(row.get(text_field) or "")
        fres = filter_stem_text_document(
            text=raw_text,
            domain="math",
            config=filter_cfg,
            signals=MATH_POSITIVE_SIGNALS,
            min_hits=max(DEFAULT_MATH_MIN_HITS, filter_cfg.min_stem_hits),
            apply_negative_blocklist=True,
        )
        return fres, raw_text if fres.kept else ""

    if kind == "camel_ai":
        formatted, topic_key = format_camel_ai_row(row)
        if not formatted:
            return FilterResult(False, "rejected_empty_camel_ai", "sci", 0.0, {"topic": topic_key}), ""
        fres = filter_stem_text_document(
            text=formatted,
            domain="science",
            config=filter_cfg,
            signals=SCIENCE_POSITIVE_SIGNALS,
            min_hits=1,
            apply_negative_blocklist=True,
        )
        return fres, formatted if fres.kept else ""

    if kind == "cosmopedia_sci":
        ok, reason = is_cosmopedia_science_allowed(row)
        if not ok:
            return FilterResult(False, reason, "sci", 0.0, {}), ""
        raw_text = str(row.get(text_field) or "")
        fres = filter_stem_text_document(
            text=raw_text,
            domain="cosmopedia_sci",
            config=filter_cfg,
            signals=SCIENCE_POSITIVE_SIGNALS,
            min_hits=cosmo_min_distinct,
            min_distinct_signals=cosmo_min_distinct,
            apply_negative_blocklist=True,
        )
        return fres, raw_text if fres.kept else ""

    if kind == "pes2o_sci":
        ok, reason = check_pes2o_fields(row)
        if not ok:
            return FilterResult(False, reason, "sci", 0.0, {}), ""
        raw_text = str(row.get(text_field) or "")
        formatted = format_pes2o_text(raw_text, max_chars=pes2o_max_chars)
        if len(formatted) < filter_cfg.min_chars:
            return FilterResult(False, "rejected_too_short", "sci", 0.0, {"char_length": len(formatted)}), ""
        # peS2o scientific papers are already filtered by s2fieldsofstudy; still check bounds
        # and avoid false-rejecting technical papers with topic regexes.
        fres = filter_stem_text_document(
            text=formatted,
            domain="science",
            config=filter_cfg,
            signals=SCIENCE_POSITIVE_SIGNALS,
            min_hits=1,
            apply_negative_blocklist=False,
        )
        return fres, formatted if fres.kept else ""

    raise ValueError(f"Unsupported filter_kind {kind!r} for source {source.get('id')!r}")


# ---------------------------------------------------------------------------
# Hugging Face Schema Probe (zero large downloads)
# ---------------------------------------------------------------------------

def probe_schemas(sources: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Inspect HF dataset column names, config names, and gating status without downloading data."""
    report: dict[str, Any] = {"sources": {}, "any_errors": False}
    try:
        import datasets as hf_datasets  # type: ignore[import-not-found]
    except ImportError as exc:
        report["any_errors"] = True
        report["error"] = f"datasets library not installed: {exc}"
        return report

    hf_api: Any = None
    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]

        hf_api = HfApi()
    except ImportError:
        hf_api = None

    for src in sources:
        src_id = str(src["id"])
        name = str(src["name"])
        config = src.get("config")
        split = str(src.get("split", "train"))
        revision = str(src.get("revision", "main"))

        entry: dict[str, Any] = {
            "id": src_id,
            "name": name,
            "config": config,
            "split": split,
            "revision": revision,
            "accessible": False,
            "gated": None,
            "status": "unknown",
            "config_names": None,
            "columns": None,
            "splits": None,
            "license": None,
            "data_file_count": None,
            "error": None,
        }

        if hf_api is not None:
            try:
                ds_info = hf_api.dataset_info(name, revision=revision)
                entry["gated"] = bool(getattr(ds_info, "gated", False))
                siblings = getattr(ds_info, "siblings", None) or []
                data_files = [
                    s.rfilename
                    for s in siblings
                    if getattr(s, "rfilename", "").endswith((".parquet", ".jsonl", ".jsonl.gz", ".json", ".zip"))
                ]
                entry["data_file_count"] = len(data_files)
            except Exception as exc:
                msg = str(exc)
                if "401" in msg or "403" in msg or "gated" in msg.lower():
                    entry["gated"] = True
                    entry["status"] = "gated"
                entry["error"] = f"HfApi: {type(exc).__name__}: {msg}"

        try:
            entry["config_names"] = list(
                hf_datasets.get_dataset_config_names(name, revision=revision)
            )
        except Exception as exc:
            if entry["error"] is None:
                entry["error"] = f"get_dataset_config_names: {type(exc).__name__}: {exc}"

        try:
            builder = hf_datasets.load_dataset_builder(
                name,
                name=config,
                revision=revision,
            )
            info = builder.info
            entry["license"] = getattr(info, "license", None)
            features = getattr(info, "features", None)
            if features is not None:
                entry["columns"] = list(features.keys())
            splits = getattr(info, "splits", None)
            if splits is not None:
                entry["splits"] = {k: getattr(v, "num_examples", None) for k, v in splits.items()}
            entry["accessible"] = True
            entry["status"] = "accessible"
            if entry["gated"] is None:
                entry["gated"] = False
        except Exception as exc:
            msg = str(exc)
            lower_msg = msg.lower()
            if "gated" in lower_msg or "401" in msg or "403" in msg or "authorized" in lower_msg:
                entry["gated"] = True
                entry["status"] = "gated"
            elif "404" in msg or "not found" in lower_msg or "doesn't exist" in lower_msg:
                entry["status"] = "unavailable"
            else:
                entry["status"] = "error"
            entry["error"] = f"load_dataset_builder: {type(exc).__name__}: {msg}"
            report["any_errors"] = True

        report["sources"][src_id] = entry
    return report


# ---------------------------------------------------------------------------
# HF File Listing & Streaming (strict train/val file isolation)
# ---------------------------------------------------------------------------

def _list_repo_data_files(
    name: str,
    config: str | None,
    revision: str,
    data_file_prefix: str | None = None,
) -> list[str]:
    """List sorted parquet/jsonl data files in an HF dataset repo for a config."""
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    api = HfApi()
    all_files = api.list_repo_files(repo_id=name, repo_type="dataset", revision=revision)
    candidates = [
        f
        for f in sorted(all_files)
        if f.endswith((".parquet", ".jsonl", ".jsonl.gz", ".json.gz"))
    ]
    if data_file_prefix:
        prefix_lower = data_file_prefix.lower()
        candidates = [f for f in candidates if f.lower().startswith(prefix_lower)]
    if config:
        cfg_lower = config.lower()
        # Match directory prefix (e.g. `data/cosmopedia-v2/...` or `python/...`)
        dir_matches = [
            f
            for f in candidates
            if f"/{cfg_lower}/" in f"/{f.lower()}"
        ]
        if dir_matches:
            return dir_matches
        stem_matches = [
            f for f in candidates if cfg_lower in Path(f).name.lower()
        ]
        if stem_matches:
            return stem_matches
    return candidates


def split_train_val_files(files: Sequence[str], val_files: int) -> tuple[list[str], list[str]]:
    """Reserve the last `val_files` files for validation and exclude them from train."""
    ordered = sorted(files)
    if val_files <= 0:
        return list(ordered), []
    if len(ordered) <= val_files:
        raise RuntimeError(
            f"Not enough data files ({len(ordered)}) to hold out last {val_files} for validation."
        )
    return list(ordered[:-val_files]), list(ordered[-val_files:])


def _iter_camel_ai_zip(
    name: str,
    revision: str,
    zip_filename: str,
) -> Iterator[dict[str, Any]]:
    """Download (via HF hub cache) and stream JSON dict entries from a camel-ai zip archive."""
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    zip_path = hf_hub_download(
        repo_id=name,
        filename=zip_filename,
        repo_type="dataset",
        revision=revision,
    )
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = sorted(
            n for n in zf.namelist() if n.endswith(".json") and not n.startswith("__MACOSX/")
        )
        for member in members:
            try:
                raw = zf.read(member).decode("utf-8")
                obj = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(obj, dict):
                continue
            yield obj


def open_source_stream(
    source: Mapping[str, Any],
    *,
    is_val: bool,
    shuffle_seed: int = 42,
    shuffle_buffer_size: int = 10_000,
) -> Iterator[dict[str, Any]]:
    """Open a streaming HF dataset iterator with strict train/val isolation."""
    name = str(source["name"])
    config = source.get("config")
    split = str(source.get("split", "train"))
    revision = str(source.get("revision", "main"))
    val_strategy = str(source.get("val_strategy", "last_n_files"))

    if val_strategy == "last_n_files":
        import datasets as hf_datasets  # type: ignore[import-not-found]

        val_files = int(source.get("val_files", 1))
        data_file_prefix = source.get("data_file_prefix")
        all_files = _list_repo_data_files(
            name,
            config,
            revision,
            data_file_prefix=data_file_prefix,
        )
        if not all_files:
            raise RuntimeError(
                f"Source {source['id']} ({name}, config={config}, rev={revision}) "
                "returned zero parquet/jsonl files for last_n_files split."
            )
        train_files, reserved_val_files = split_train_val_files(all_files, val_files)
        if is_val:
            ordered_files = list(reserved_val_files)
        else:
            ordered_files = list(train_files)
            random.Random(shuffle_seed).shuffle(ordered_files)
        for file_idx, rel_path in enumerate(ordered_files):
            url = f"hf://datasets/{name}@{revision}/{rel_path}"
            fmt = "parquet" if rel_path.endswith(".parquet") else "json"
            ds = hf_datasets.load_dataset(
                fmt,
                data_files={"split": [url]},
                split="split",
                streaming=True,
            )
            if not is_val and shuffle_buffer_size > 0:
                ds = ds.shuffle(seed=shuffle_seed + file_idx, buffer_size=shuffle_buffer_size)
            for row in ds:
                yield dict(row)
        return

    if val_strategy == "topic_hash":
        mod = int(source.get("val_topic_mod", 20))
        filter_kind = str(source.get("filter_kind", "")).lower().strip()
        zip_filename = source.get("zip_file") or f"{name.split('/')[-1]}.zip"
        if zip_filename and (filter_kind == "camel_ai" or source.get("zip_file")):
            rows_iter = _iter_camel_ai_zip(name, revision, str(zip_filename))
            if is_val:
                for row in rows_iter:
                    _, topic_key = format_camel_ai_row(row)
                    if is_topic_in_val(topic_key, mod=mod):
                        yield row
            else:
                train_rows: list[dict[str, Any]] = []
                for row in rows_iter:
                    _, topic_key = format_camel_ai_row(row)
                    if not is_topic_in_val(topic_key, mod=mod):
                        train_rows.append(row)
                random.Random(shuffle_seed).shuffle(train_rows)
                yield from train_rows
            return

        import datasets as hf_datasets  # type: ignore[import-not-found]

        ds = hf_datasets.load_dataset(
            name,
            name=config,
            split=split,
            revision=revision,
            streaming=True,
        )
        if not is_val and shuffle_buffer_size > 0:
            ds = ds.shuffle(seed=shuffle_seed, buffer_size=shuffle_buffer_size)
        for row in ds:
            _, topic_key = format_camel_ai_row(row)
            row_in_val = is_topic_in_val(topic_key, mod=mod)
            if row_in_val == is_val:
                yield dict(row)
        return

    raise ValueError(f"Unknown val_strategy {val_strategy!r} for source {source.get('id')!r}")


# ---------------------------------------------------------------------------
# Manifest Merging
# ---------------------------------------------------------------------------

def merge_source_manifests(
    output_dir: Path,
    source_ids: Sequence[str],
    *,
    tokenizer_sha256: str,
    special_tokens: Mapping[str, int],
    version: int = 2,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Merge per-source manifest JSON files into one canonical manifest.json."""
    manifests_dir = output_dir / "source_manifests"
    shards: list[dict[str, Any]] = []
    source_datasets: set[str] = set()
    domain_token_counts: dict[str, int] = {}
    rejection_reasons: dict[str, int] = {}
    source_token_counts: dict[str, int] = {}
    kept_count = 0
    rejected_count = 0
    total_tokens = 0

    for sid in source_ids:
        mpath = manifests_dir / f"{sid}.json"
        if not mpath.is_file():
            raise FileNotFoundError(f"Missing per-source manifest for {sid}: {mpath}")
        with mpath.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        if not meta.get("completed", False):
            raise RuntimeError(f"Source {sid} manifest is incomplete: {mpath}")
        shards.extend(meta.get("shards", []))
        for sname in meta.get("source_datasets", []):
            source_datasets.add(str(sname))
        for dom, cnt in meta.get("domain_token_counts", {}).items():
            domain_token_counts[dom] = domain_token_counts.get(dom, 0) + int(cnt)
        for reason, cnt in meta.get("rejection_reasons", {}).items():
            rejection_reasons[reason] = rejection_reasons.get(reason, 0) + int(cnt)
        src_tok = int(meta.get("total_tokens", 0))
        source_token_counts[sid] = src_tok
        total_tokens += src_tok
        kept_count += int(meta.get("kept_count", 0))
        rejected_count += int(meta.get("rejected_count", 0))

    merged: dict[str, Any] = {
        "version": version,
        "dtype": "uint16",
        "tokenizer_sha256": tokenizer_sha256,
        "source_datasets": sorted(source_datasets),
        "source_token_counts": source_token_counts,
        "total_tokens": int(total_tokens),
        "kept_count": int(kept_count),
        "rejected_count": int(rejected_count),
        "domain_token_counts": dict(sorted(domain_token_counts.items())),
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
        "special_tokens": dict(sorted(special_tokens.items())),
        "shards": shards,
    }
    if extra:
        merged.update(dict(extra))
    return _atomic_write_json(output_dir / "manifest.json", merged)


# ---------------------------------------------------------------------------
# Per-Source Build Runner (with hard quota + resume)
# ---------------------------------------------------------------------------

def _source_manifest_valid(manifest_path: Path, shard_dir: Path) -> dict[str, Any] | None:
    if not manifest_path.is_file():
        return None
    try:
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not meta.get("completed", False):
        return None
    for s in meta.get("shards", []):
        if not (shard_dir / s["file"]).is_file():
            return None
    return meta


def _build_one_source(
    *,
    source: Mapping[str, Any],
    rows_iter: Iterable[Mapping[str, Any]],
    out_dir: Path,
    prefix: str,
    quota_tokens: int,
    tokenizer: Any,
    tokenizer_sha256: str,
    special_tokens: dict[str, int],
    filter_cfg: FilterConfig,
    allowed_extensions: frozenset[str],
    deduper: ExactAndNearDeduplicator,
    shard_tokens: int,
    cosmo_min_distinct: int,
    pes2o_max_chars: int,
    label: str,
) -> dict[str, Any]:
    """Stream rows for one source until quota_tokens is met; fail loudly if short."""
    writer = ShardWriter(
        output_dir=out_dir,
        shard_tokens=shard_tokens,
        prefix=prefix,
        tokenizer_sha256=tokenizer_sha256,
        special_tokens=special_tokens,
    )
    # Keep ShardWriter from overwriting a merged manifest.json during flushes.
    writer.write_manifest = lambda: out_dir / "source_manifests" / f"{prefix}.json"  # type: ignore[method-assign]

    tokens_added = 0
    processed = 0
    kept = 0
    next_pct_milestone = 10
    source_id = str(source["id"])
    for row in rows_iter:
        if tokens_added >= quota_tokens:
            break
        processed += 1
        fres, clean_text = filter_and_prepare_v2_row(
            row=row,
            source=source,
            filter_cfg=filter_cfg,
            allowed_extensions=allowed_extensions,
            cosmo_min_distinct=cosmo_min_distinct,
            pes2o_max_chars=pes2o_max_chars,
        )
        if not fres.kept:
            writer.record_rejection(fres.reason)
        else:
            unique, dup_reason = deduper.check_and_add(clean_text)
            if not unique:
                writer.record_rejection(dup_reason)
            else:
                tok_ids = _extract_token_ids(tokenizer.encode(clean_text))
                if not tok_ids:
                    writer.record_rejection("rejected_empty_tokens")
                else:
                    added = writer.add_document(
                        tok_ids,
                        domain=fres.domain,
                        source_dataset=str(source["name"]),
                    )
                    tokens_added += added
                    kept += 1

        pct = (tokens_added * 100.0 / quota_tokens) if quota_tokens > 0 else 100.0
        crossed_milestone = pct >= next_pct_milestone
        if processed % 2_000 == 0 or crossed_milestone:
            if crossed_milestone:
                next_pct_milestone = (int(pct // 10) + 1) * 10
            print(
                f"[{label}] {source_id}: {tokens_added:,}/{quota_tokens:,} ({pct:.1f}%) "
                f"| processed={processed:,} | kept={kept:,}",
                flush=True,
            )

    writer.flush_shard()
    meta = writer.manifest_dict()
    meta["source_id"] = str(source["id"])
    meta["label"] = label
    meta["processed"] = processed
    meta["quota_tokens"] = int(quota_tokens)
    meta["completed"] = tokens_added >= quota_tokens

    if tokens_added < quota_tokens:
        raise RuntimeError(
            f"HARD QUOTA MISS [{label}] source={source['id']} ({source['name']}): "
            f"collected {tokens_added:,} tokens < required quota {quota_tokens:,} tokens "
            f"after processing {processed:,} rows. "
            f"Rejections: {json.dumps(meta['rejection_reasons'], sort_keys=True)}"
        )
    return meta


def build_data_v2(
    *,
    config_path: str | Path,
    tokenizer: Any,
    tokenizer_sha256: str,
    output_dir: str | Path,
    val_dir: str | Path,
    scale: float = 1.0,
    drive_checkpoint_dir: str | Path | None = None,
    seed_override: int | None = None,
    buffer_size_override: int | None = None,
    stream_factory: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run full Data v2 build: val FIRST -> global dedup -> shuffled train sources."""
    if scale <= 0.0:
        raise ValueError(f"--scale must be > 0, got {scale}")

    raw_cfg = load_v2_config(config_path)
    filter_cfg = _build_filter_config(raw_cfg)
    special_tokens = dict(SPECIAL_TOKEN_IDS)
    for entry in raw_cfg.get("special_tokens", {}).values():
        if isinstance(entry, dict) and "token" in entry and "id" in entry:
            special_tokens[str(entry["token"])] = int(entry["id"])

    allowed_exts = frozenset(
        str(e).lower() for e in raw_cfg.get("allowed_extensions", ALLOWED_EXTENSIONS)
    )
    rf = raw_cfg.get("filters", {})
    cosmo_min_distinct = int(
        rf.get("cosmopedia_min_distinct_science_terms", DEFAULT_COSMOPEDIA_MIN_DISTINCT_SCIENCE_TERMS)
    )
    pes2o_max_chars = int(rf.get("pes2o_max_chars", 24_000))
    shard_tokens = int(raw_cfg.get("shard_tokens", filter_cfg.shard_tokens))

    shuffle_cfg = raw_cfg.get("shuffle", {})
    shuffle_seed = int(seed_override if seed_override is not None else shuffle_cfg.get("seed", 42))
    shuffle_buffer_size = int(
        buffer_size_override if buffer_size_override is not None else shuffle_cfg.get("buffer_size", 10_000)
    )

    out_path = Path(output_dir)
    val_path = Path(val_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    val_path.mkdir(parents=True, exist_ok=True)
    drive_path = Path(drive_checkpoint_dir) if drive_checkpoint_dir else None

    dedup_state_path = out_path / "dedup_state.pkl"
    if dedup_state_path.is_file():
        deduper = ExactAndNearDeduplicator.load_state(dedup_state_path)
        print(f"Resumed dedup state from {dedup_state_path} | stats={deduper.stats()}", flush=True)
    else:
        deduper = ExactAndNearDeduplicator(
            ngram=filter_cfg.minhash_ngram,
            num_perm=filter_cfg.minhash_num_perm,
            threshold=filter_cfg.minhash_threshold,
            window_size=None,
            never_flush_window=True,
        )

    opener = stream_factory or (
        lambda source, is_val: open_source_stream(
            source,
            is_val=is_val,
            shuffle_seed=shuffle_seed,
            shuffle_buffer_size=shuffle_buffer_size,
        )
    )

    sources: list[dict[str, Any]] = list(raw_cfg["sources"])
    val_ids_by_domain: dict[str, list[str]] = {d: [] for d in VAL_DOMAINS}

    # --- Phase 1: Build validation FIRST (6 folders: py, c, cpp, js, math, sci) ---
    for src in sources:
        sid = str(src["id"])
        dom = str(src["domain"]).lower().strip()
        if dom not in val_ids_by_domain:
            raise ValueError(f"Unknown val domain {dom!r} in source {sid}")
        val_ids_by_domain[dom].append(sid)

        dom_dir = val_path / dom
        dom_dir.mkdir(parents=True, exist_ok=True)
        mpath = dom_dir / "source_manifests" / f"{sid}.json"
        existing = _source_manifest_valid(mpath, dom_dir)
        if existing is not None:
            print(f"[VAL SKIP] {dom}/{sid} already complete ({existing['total_tokens']:,} tokens)", flush=True)
            continue

        scaled_val_quota = max(1, int(round(int(src["val_quota_tokens"]) * scale)))
        print(f"[VAL START] {dom}/{sid} | quota={scaled_val_quota:,} tokens", flush=True)
        meta = _build_one_source(
            source=src,
            rows_iter=opener(src, is_val=True),
            out_dir=dom_dir,
            prefix=sid,
            quota_tokens=scaled_val_quota,
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
            special_tokens=special_tokens,
            filter_cfg=filter_cfg,
            allowed_extensions=allowed_exts,
            deduper=deduper,
            shard_tokens=max(shard_tokens, scaled_val_quota),
            cosmo_min_distinct=cosmo_min_distinct,
            pes2o_max_chars=pes2o_max_chars,
            label=f"val/{dom}",
        )
        _atomic_write_json(mpath, meta)
        deduper.save_state(dedup_state_path)
        sync_files = [dom_dir / s["file"] for s in meta["shards"]] + [mpath]
        _sync_to_drive(sync_files, val_path, drive_path / "val" if drive_path else None)
        _sync_to_drive([dedup_state_path], out_path, drive_path)
        print(f"[VAL DONE] {dom}/{sid} | tokens={meta['total_tokens']:,} | kept={meta['kept_count']:,}", flush=True)

    val_manifests: dict[str, str] = {}
    for dom in VAL_DOMAINS:
        dom_dir = val_path / dom
        mp = merge_source_manifests(
            dom_dir,
            val_ids_by_domain[dom],
            tokenizer_sha256=tokenizer_sha256,
            special_tokens=special_tokens,
            version=2,
            extra={"split": "val", "domain": dom, "scale": scale},
        )
        _sync_to_drive([mp], val_path, drive_path / "val" if drive_path else None)
        val_manifests[dom] = str(mp)

    # --- Phase 2: Build train sources sequentially with hard per-source quotas ---
    train_ids: list[str] = []
    for src in sources:
        sid = str(src["id"])
        train_ids.append(sid)
        mpath = out_path / "source_manifests" / f"{sid}.json"
        existing = _source_manifest_valid(mpath, out_path)
        if existing is not None:
            print(f"[TRAIN SKIP] {sid} already complete ({existing['total_tokens']:,} tokens)", flush=True)
            continue

        scaled_quota = max(1, int(round(int(src["quota_tokens"]) * scale)))
        print(f"[TRAIN START] {sid} | quota={scaled_quota:,} tokens | rev={src.get('revision', 'main')}", flush=True)
        meta = _build_one_source(
            source=src,
            rows_iter=opener(src, is_val=False),
            out_dir=out_path,
            prefix=sid,
            quota_tokens=scaled_quota,
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
            special_tokens=special_tokens,
            filter_cfg=filter_cfg,
            allowed_extensions=allowed_exts,
            deduper=deduper,
            shard_tokens=shard_tokens,
            cosmo_min_distinct=cosmo_min_distinct,
            pes2o_max_chars=pes2o_max_chars,
            label="train",
        )
        _atomic_write_json(mpath, meta)
        deduper.save_state(dedup_state_path)
        sync_files = [out_path / s["file"] for s in meta["shards"]] + [mpath, dedup_state_path]
        _sync_to_drive(sync_files, out_path, drive_path)
        print(f"[TRAIN DONE] {sid} | tokens={meta['total_tokens']:,} | kept={meta['kept_count']:,}", flush=True)

    train_manifest_path = merge_source_manifests(
        out_path,
        train_ids,
        tokenizer_sha256=tokenizer_sha256,
        special_tokens=special_tokens,
        version=2,
        extra={
            "split": "train",
            "scale": scale,
            "shuffle_seed": shuffle_seed,
            "shuffle_buffer_size": shuffle_buffer_size,
            "dedup_stats": deduper.stats(),
        },
    )
    _sync_to_drive([train_manifest_path], out_path, drive_path)

    return {
        "train_manifest": str(train_manifest_path),
        "val_manifests": val_manifests,
        "dedup": deduper.stats(),
        "scale": scale,
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def verify_tokenizer_sha256(actual_sha: str, expected_sha: str | None) -> None:
    """Assert tokenizer SHA-256 matches expected_sha (case-insensitive) when provided."""
    if not expected_sha:
        return
    actual = actual_sha.strip().lower()
    expected = str(expected_sha).strip().lower()
    if actual != expected:
        raise RuntimeError(
            f"Tokenizer SHA-256 mismatch: got {actual}, expected {expected}. "
            "Refusing to build Data v2 shards with an unexpected tokenizer."
        )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Data v2 global-deduped STEM & Code shards")
    parser.add_argument("--config", default="configs/data_mixture_v2.yaml", help="Path to data_mixture_v2.yaml")
    parser.add_argument("--tokenizer", default=None, help="Path to tokenizer.json")
    parser.add_argument(
        "--expected-tokenizer-sha256",
        default=None,
        help="Optional expected SHA-256 hex digest for tokenizer.json (defaults to config value)",
    )
    parser.add_argument("--output-dir", default="data/shards_v2", help="Output directory for train shards")
    parser.add_argument("--val-dir", default="data/val_shards_v2", help="Output directory for 6 val domain folders")
    parser.add_argument("--drive-checkpoint-dir", default=None, help="Optional Google Drive sync dir")
    parser.add_argument("--scale", type=float, default=1.0, help="Quota scale factor (e.g. 0.01 for slice gate)")
    parser.add_argument("--seed", type=int, default=None, help="Override streaming shuffle seed")
    parser.add_argument("--buffer-size", type=int, default=None, help="Override streaming shuffle buffer size")
    parser.add_argument(
        "--probe-schemas-only",
        action="store_true",
        help="Inspect HF dataset column names, config names, and gating status then exit",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    raw_cfg = load_v2_config(args.config)

    if args.probe_schemas_only:
        report = probe_schemas(raw_cfg["sources"])
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    if not args.tokenizer:
        raise ValueError("--tokenizer path is required when not using --probe-schemas-only")

    from tokenizers import Tokenizer  # type: ignore[import-not-found]

    tok_path = Path(args.tokenizer)
    tokenizer = Tokenizer.from_file(str(tok_path))
    tok_sha = sha256_file(tok_path)

    expected_sha = (
        args.expected_tokenizer_sha256
        if args.expected_tokenizer_sha256 is not None
        else raw_cfg.get("expected_tokenizer_sha256")
    )
    verify_tokenizer_sha256(tok_sha, expected_sha)

    summary = build_data_v2(
        config_path=args.config,
        tokenizer=tokenizer,
        tokenizer_sha256=tok_sha,
        output_dir=args.output_dir,
        val_dir=args.val_dir,
        scale=args.scale,
        drive_checkpoint_dir=args.drive_checkpoint_dir,
        seed_override=args.seed,
        buffer_size_override=args.buffer_size,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
