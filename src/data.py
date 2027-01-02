"""Stage 3: Curated High-Density STEM & Code Data Pipeline.

Implements strict domain allowlists, syntax/quality gates, zero-tolerance
negative blocklists, two-level deduplication (exact SHA-256 + rolling
MinHash LSH), uint16 binary shard packing with SHA-256 manifests, audit
JSONL sampling, and non-crashing Hugging Face dataset availability probes.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import pickle
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Protocol, Sequence

import numpy as np
import yaml

try:
    from datasketch import MinHash as _DSMinHash  # type: ignore[import-untyped]
    from datasketch import MinHashLSH as _DSMinHashLSH  # type: ignore[import-untyped]

    _HAS_DATASKETCH = True
except ImportError:
    _DSMinHash = None
    _DSMinHashLSH = None
    _HAS_DATASKETCH = False


# ---------------------------------------------------------------------------
# Constants & Domain Definitions (aligned with PLAN.md Sections 5 & 7)
# ---------------------------------------------------------------------------

ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {".py", ".c", ".h", ".cpp", ".hpp", ".cc", ".js", ".mjs"}
)

EXTENSION_TO_DOMAIN: dict[str, str] = {
    ".py": "python",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cc": "cpp",
    ".js": "js",
    ".mjs": "js",
}

SPECIAL_TOKEN_IDS: dict[str, int] = {
    "<|pad|>": 0,
    "<|bos|>": 1,
    "<|eos|>": 2,
    "<|unk|>": 3,
    "<|lang_py|>": 14,
    "<|lang_c|>": 15,
    "<|lang_cpp|>": 16,
    "<|lang_js|>": 17,
    "<|lang_math|>": 18,
    "<|lang_sci|>": 19,
}

DOMAIN_TO_TAG_TOKEN: dict[str, str] = {
    "python": "<|lang_py|>",
    "py": "<|lang_py|>",
    "c": "<|lang_c|>",
    "cpp": "<|lang_cpp|>",
    "c++": "<|lang_cpp|>",
    "c_cpp": "<|lang_cpp|>",
    "javascript": "<|lang_js|>",
    "js": "<|lang_js|>",
    "math": "<|lang_math|>",
    "science": "<|lang_sci|>",
    "sci": "<|lang_sci|>",
}

DEFAULT_TARGET_MIXTURE: dict[str, float] = {
    "python": 0.25,
    "c_cpp": 0.22,
    "javascript": 0.13,
    "math": 0.25,
    "science": 0.15,
    "fluff": 0.0,
}

DEFAULT_STEM_POSITIVE_SIGNALS: tuple[str, ...] = (
    "$",
    r"\frac",
    "=",
    "∑",
    "∫",
    "theorem",
    "proof",
    "derivation",
    "equation",
    "algorithm",
    "complexity",
    "molecule",
    "velocity",
    "force",
    "probability",
    "matrix",
    "derivative",
    "O(",
)

# Split Data v2 positive signals: bare '=' and '$' removed for math.
MATH_POSITIVE_SIGNALS: tuple[str, ...] = (
    r"\frac",
    r"\int",
    r"\sum",
    r"\prod",
    r"\sqrt",
    r"\lim",
    r"\partial",
    r"\nabla",
    r"\infty",
    r"\approx",
    r"\neq",
    r"\leq",
    r"\geq",
    r"\pm",
    r"\cdot",
    r"\times",
    r"\alpha",
    r"\beta",
    r"\gamma",
    r"\theta",
    r"\lambda",
    r"\sigma",
    r"\pi",
    r"\vec",
    r"\mathbf",
    r"\mathbb",
    r"\begin{",
    r"\end{",
    r"\left",
    r"\right",
    r"\boxed",
    r"\binom",
    r"\log",
    r"\sin",
    r"\cos",
    r"\tan",
    r"\exp",
    "∑",
    "∫",
    "∂",
    "∇",
    "√",
    "≠",
    "≤",
    "≥",
    "±",
    "∞",
    "theorem",
    "lemma",
    "corollary",
    "proposition",
    "proof",
    "derivation",
    "equation",
    "inequality",
    "polynomial",
    "matrix",
    "matrices",
    "eigenvalue",
    "eigenvector",
    "vector",
    "derivative",
    "integral",
    "gradient",
    "probability",
    "variance",
    "distribution",
    "hypothesis",
    "algorithm",
    "complexity",
    "convergence",
    "series",
    "function",
    "manifold",
    "topology",
    "algebra",
    "calculus",
    "geometry",
    "combinatorics",
    "modulo",
    "prime",
    "factorial",
    "O(",
)

SCIENCE_POSITIVE_SIGNALS: tuple[str, ...] = (
    "atom",
    "atomic",
    "molecule",
    "molecular",
    "electron",
    "proton",
    "neutron",
    "photon",
    "quantum",
    "wavefunction",
    "orbital",
    "nucleus",
    "isotope",
    "ion",
    "ionic",
    "covalent",
    "bond",
    "bonding",
    "reaction",
    "catalyst",
    "catalysis",
    "equilibrium",
    "entropy",
    "enthalpy",
    "thermodynamics",
    "kinetics",
    "velocity",
    "acceleration",
    "force",
    "momentum",
    "energy",
    "potential",
    "kinetic",
    "mass",
    "density",
    "pressure",
    "temperature",
    "gravity",
    "gravitational",
    "electromagnetic",
    "magnetic",
    "electric",
    "voltage",
    "current",
    "frequency",
    "wavelength",
    "optics",
    "refraction",
    "diffraction",
    "interference",
    "relativity",
    "fluid",
    "viscosity",
    "stress",
    "strain",
    "crystal",
    "crystalline",
    "lattice",
    "semiconductor",
    "alloy",
    "polymer",
    "material",
    "composite",
    "ceramic",
    "oxidation",
    "reduction",
    "acid",
    "base",
    "molar",
    "stoichiometry",
    "solution",
    "solvent",
    "solute",
    "synthesis",
    "cell",
    "cellular",
    "membrane",
    "organelle",
    "mitochondria",
    "ribosome",
    "protein",
    "enzyme",
    "amino",
    "dna",
    "rna",
    "gene",
    "genetic",
    "genome",
    "chromosome",
    "transcription",
    "translation",
    "mutation",
    "allele",
    "phenotype",
    "genotype",
    "metabolism",
    "atp",
    "photosynthesis",
    "respiration",
    "hormone",
    "neuron",
    "synapse",
    "receptor",
    "antibody",
    "antigen",
    "immune",
    "bacteria",
    "virus",
    "organism",
    "species",
    "evolution",
    "ecosystem",
    "ecology",
    "tissue",
    "diffusion",
    "osmosis",
    "equation",
    "derivation",
    "hypothesis",
    "experiment",
    "experimental",
    "measurement",
    "spectrum",
    "spectroscopy",
    "concentration",
    "theorem",
    "matrix",
    "derivative",
    "integral",
    "probability",
    "butterfly",
    "larva",
    "habitat",
    "milkweed",
    "migration",
)

DEFAULT_MATH_MIN_HITS: int = 3
DEFAULT_COSMOPEDIA_MIN_DISTINCT_SCIENCE_TERMS: int = 5

_LOCKFILE_NAMES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "cargo.lock",
        "poetry.lock",
        "gemfile.lock",
        "composer.lock",
        "pipfile.lock",
        "uv.lock",
        "go.sum",
    }
)

_VENDORED_PATH_PARTS: tuple[str, ...] = (
    "/node_modules/",
    "/vendor/",
    "/third_party/",
    "/third-party/",
    "/bower_components/",
    "/dist/",
    "/build/",
)

_AUTOGEN_FILENAME_RE = re.compile(
    r"(^(?:moc|ui|qrc)_|_pb2\.py$|\.pb\.(h|cc|cpp)$|\.generated\.\w+$|\.g\.(py|js|cpp|h)$)",
    re.IGNORECASE,
)

_MINIFIED_FILENAME_RE = re.compile(
    r"(\.min\.js|\.min\.mjs|\.bundle\.js|\.chunk\.js)$",
    re.IGNORECASE,
)

_AUTOGEN_HEADER_RE = re.compile(
    r"("
    r"@generated\b"
    r"|auto[- ]?generated"
    r"|do\s+not\s+edit"
    r"|generated\s+by\s+the\s+protocol\s+buffer\s+compiler"
    r"|protoc-gen-"
    r"|this\s+file\s+was\s+automatically\s+generated"
    r"|code\s+generated\s+by"
    r"|qt\s+meta\s+object\s+compiler"
    r"|meta\s+object\s+compiler"
    r"|form\s+generated\s+from\s+reading\s+ui\s+file"
    r"|resource\s+object\s+code"
    r"|generated\s+by\s+(?:uic|rcc|moc)\b"
    r"|//\s*\{\{AFX"
    r"|^\s*#\s*(?:ifndef|define)\s+(?:moc|ui|qrc)_[A-Za-z0-9_]+"
    r")",
    re.IGNORECASE | re.MULTILINE,
)

_AFX_BLOCK_RE = re.compile(r"//\s*\{\{AFX", re.IGNORECASE)

_CPP_HEADER_HINT_RE = re.compile(
    r"(\bclass\s+[A-Za-z_]\w*\b|\bnamespace\b|\btemplate\s*<|\bstd::|\bpublic\s*:)"
)

_LOCKFILE_CONTENT_RE = re.compile(
    r'("lockfileVersion"\s*:|"resolved"\s*:\s*"https?://registry\.npmjs\.org|'
    r'^\s*# THIS IS AN AUTOGENERATED FILE\. DO NOT EDIT THIS FILE DIRECTLY\.)',
    re.IGNORECASE | re.MULTILINE,
)

_LICENSE_KEYWORD_RE = re.compile(
    r"\b(copyright|apache\s+license|mit\s+license|bsd\s+license|"
    r"gnu\s+general\s+public\s+license|permission\s+is\s+hereby\s+granted|"
    r"all\s+rights\s+reserved|spdx-license-identifier)\b",
    re.IGNORECASE,
)

_C_CPP_STRUCTURAL_TOKENS: tuple[str, ...] = (
    "#include",
    "int ",
    "void ",
    "char ",
    "double ",
    "float ",
    "bool ",
    "long ",
    "short ",
    "unsigned ",
    "struct ",
    "class ",
    "template",
    "namespace ",
    "std::",
    "return ",
    "return;",
    "typedef ",
    "using ",
    "static ",
    "const ",
    "auto ",
    "size_t",
    "uint",
    "int32_t",
    "int64_t",
    "for (",
    "for(",
    "while (",
    "while(",
    "if (",
    "if(",
)

_JS_STRUCTURAL_TOKENS: tuple[str, ...] = (
    "function",
    "=>",
    "const ",
    "let ",
    "var ",
    "class ",
    "import ",
    "export ",
    "async ",
    "await ",
    "return ",
    "return;",
    "module.exports",
    "require(",
    "for (",
    "for(",
    "while (",
    "while(",
    "if (",
    "if(",
)

_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_URL_LINE_RE = re.compile(r"^\s*https?://\S+\s*$", re.IGNORECASE)

# Strict zero-tolerance negative blocklist (reason_code -> compiled regex)
NEGATIVE_BLOCKLIST: dict[str, re.Pattern[str]] = {
    "rejected_history": re.compile(
        r"\b("
        r"dynast(?:y|ies)|emperor|monarch(?:y|s)?|medieval|renaissance|"
        r"world\s+war\s+(?:i|ii|1|2)|civil\s+war|pharaoh|feudalism|"
        r"ottoman\s+empire|roman\s+empire|ming\s+dynasty|tudor|napoleon|"
        r"julius\s+caesar|shogun|treaty\s+of\s+[a-z]+|colonial\s+era|"
        r"ancient\s+(?:greece|rome|egypt|mesopotamia)|battle\s+of\s+[a-z]+|"
        r"\d+(?:st|nd|rd|th)\s+century\s+(?:bce?|ce|ad)|bronze\s+age|"
        r"historians?|historical\s+(?:era|event|period)|archaeolog(?:y|ical)"
        r")\b",
        re.IGNORECASE,
    ),
    "rejected_humanities": re.compile(
        r"\b("
        r"humanities|literary\s+(?:analysis|criticism|theory|device)|"
        r"classical\s+literature|world\s+literature|poetry|sonnets?|stanzas?|"
        r"shakespeare|playwright|novel\s+by|postmodernism|existentialism|"
        r"hermeneutics|art\s+history|baroque\s+(?:art|painting)|impressionism|"
        r"mythology|theology|biblical\s+(?:studies|text|scholarship)|"
        r"sociology|anthropology|cultural\s+studies|epic\s+poem|"
        r"aristotelian\s+ethics|renaissance\s+art|philosopher['’]?s\s+essay"
        r")\b",
        re.IGNORECASE,
    ),
    "rejected_trivia": re.compile(
        r"\b("
        r"trivia(?:\s+quiz|\s+question|\s+night|\s+facts?)?|"
        r"fun\s+facts?|did\s+you\s+know|random\s+facts?|useless\s+facts?|"
        r"guinness\s+world\s+records?|pub\s+quiz|quiz\s+questions?|"
        r"crossword\s+clues?|jeopardy|riddle\s+me|"
        r"capital\s+city\s+of|world['’]s\s+(?:largest|tallest|longest|smallest|fastest)|"
        r"longest\s+river|highest\s+mountain|fastest\s+animal"
        r")\b",
        re.IGNORECASE,
    ),
    "rejected_politics": re.compile(
        r"\b("
        r"elections?|senators?|congress(?:man|woman|ional)|parliament(?:ary)?|"
        r"presidential\s+(?:campaign|election|race|debate)|prime\s+minister|"
        r"political\s+part(?:y|ies)|democrats?|republicans?|ballot\s+box|"
        r"voter\s+turnout|impeachment|geopolitical|campaign\s+rally|"
        r"opinion\s+poll|polling\s+numbers|referendum|legislation\s+bill"
        r")\b",
        re.IGNORECASE,
    ),
    "rejected_pop_culture": re.compile(
        r"\b("
        r"celebrit(?:y|ies)|academy\s+awards?|oscar\s+(?:nominee|winner|awards?)|"
        r"grammy\s+awards?|emmy\s+awards?|box\s+office|red\s+carpet|"
        r"reality\s+tv|hollywood|billboard\s+hot\s+100|pop\s+star|"
        r"album\s+release|paparazzi|tabloid|gossip\s+column|sitcom|"
        r"movie\s+review|season\s+finale|fandom|tiktok\s+trend"
        r")\b",
        re.IGNORECASE,
    ),
    "rejected_recipes": re.compile(
        r"\b("
        r"preheat\s+(?:the\s+)?oven|tablespoons?|teaspoons?|"
        r"cups?\s+of\s+flour|baking\s+(?:sheet|powder|soda|pan)|"
        r"simmer\s+for\s+\d+|saut[eé]|olive\s+oil|minced\s+garlic|"
        r"chopped\s+onions?|stir\s+until|marinade|serving\s+size|"
        r"ingredients\s*:|prep\s+time\s*:|cook\s+time\s*:"
        r")\b",
        re.IGNORECASE,
    ),
    "rejected_fiction": re.compile(
        r"\b("
        r"once\s+upon\s+a\s+time|whispered\s+softly|sighed\s+heavily|"
        r"gazed\s+into\s+(?:his|her)\s+eyes|heart\s+pounded|"
        r"romance\s+novel|plot\s+twist|dragon['’]s\s+roar|"
        r"she\s+smiled\s+warmly|he\s+muttered\s+under\s+his\s+breath|"
        r"murmured\s+softly|chapter\s+(?:one|\d+)\s*[:\-]"
        r")\b",
        re.IGNORECASE,
    ),
    "rejected_seo_shopping": re.compile(
        r"\b("
        r"buy\s+now|add\s+to\s+cart|discount\s+code|promo\s+code|"
        r"free\s+shipping|limited[- ]time\s+offer|best\s+deals|"
        r"affiliate\s+link|click\s+here\s+to\s+buy|customer\s+reviews|"
        r"top\s+10\s+best|checkout\s+now|price\s+drop|shop\s+now|"
        r"sponsored\s+post|money[- ]back\s+guarantee|save\s+\d+%"
        r")\b",
        re.IGNORECASE,
    ),
    "rejected_boilerplate": re.compile(
        r"\b("
        r"accept\s+all\s+cookies|we\s+use\s+cookies|cookie\s+policy|"
        r"cookie\s+settings|manage\s+cookie\s+preferences|"
        r"privacy\s+policy|terms\s+of\s+service|terms\s+and\s+conditions|"
        r"all\s+rights\s+reserved|subscribe\s+to\s+our\s+newsletter|"
        r"sign\s+up\s+for\s+our\s+newsletter|skip\s+to\s+main\s+content|"
        r"toggle\s+navigation|navigation\s+menu"
        r")\b",
        re.IGNORECASE,
    ),
}


# Boilerplate check for code excludes "all rights reserved" (handled by license stripper)
_CODE_BOILERPLATE_RE = re.compile(
    r"\b("
    r"accept\s+all\s+cookies|we\s+use\s+cookies|cookie\s+policy|"
    r"cookie\s+settings|manage\s+cookie\s+preferences|"
    r"privacy\s+policy|terms\s+of\s+service|terms\s+and\s+conditions|"
    r"subscribe\s+to\s+our\s+newsletter|"
    r"sign\s+up\s+for\s+our\s+newsletter|skip\s+to\s+main\s+content|"
    r"toggle\s+navigation|navigation\s+menu"
    r")\b",
    re.IGNORECASE,
)

_BIOLOGY_CONTEXT_RE = re.compile(
    r"\b("
    r"butterfl(?:y|ies)|danaus|plexippus|caterpillar|larv(?:a|ae)|pupa|"
    r"chrysalis|milkweed|migration|migratory|lepidoptera|insect|pollinat(?:e|ion|or)|"
    r"species|habitat|ecosystem|ecology|gene|genome|biology|biological|"
    r"organism|metamorphosis|wing(?:s|span)?|population"
    r")\b",
    re.IGNORECASE,
)

MATH_NEGATIVE_BLOCKLIST: dict[str, re.Pattern[str]] = dict(NEGATIVE_BLOCKLIST)
SCIENCE_NEGATIVE_BLOCKLIST: dict[str, re.Pattern[str]] = {
    **NEGATIVE_BLOCKLIST,
    "rejected_history": re.compile(
        r"\b("
        r"dynast(?:y|ies)|emperor|monarchy|medieval|renaissance|"
        r"world\s+war\s+(?:i|ii|1|2)|civil\s+war|pharaoh|feudalism|"
        r"ottoman\s+empire|roman\s+empire|ming\s+dynasty|tudor|napoleon|"
        r"julius\s+caesar|shogun|treaty\s+of\s+[a-z]+|colonial\s+era|"
        r"ancient\s+(?:greece|rome|egypt|mesopotamia)|battle\s+of\s+[a-z]+|"
        r"\d+(?:st|nd|rd|th)\s+century\s+(?:bce?|ce|ad)|bronze\s+age|"
        r"historians?|historical\s+(?:era|event|period)|archaeolog(?:y|ical)"
        r")\b",
        re.IGNORECASE,
    ),
}

@dataclass(frozen=True)
class FilterConfig:
    """Threshold configuration for filtering, deduplication, and sharding."""

    min_chars: int = 100
    max_chars: int = 100_000
    max_line_length: int = 200
    avg_line_length: float = 100.0
    min_alnum_ratio: float = 0.25
    min_stem_hits: int = 2
    min_stem_density: float = 0.01
    minhash_ngram: int = 5
    minhash_num_perm: int = 128
    minhash_threshold: float = 0.85
    dedup_window_size: int = 10_000
    shard_tokens: int = 50_000_000
    val_tokens_target: int = 2_000_000
    audit_kept_samples: int = 50
    audit_rejected_samples: int = 50


@dataclass(frozen=True)
class DatasetCandidate:
    """Metadata for a single candidate Hugging Face dataset."""

    name: str
    config: str | None = None
    split: str = "train"
    text_field: str = "text"
    streaming: bool = True
    gated: bool = False
    license_note: str = ""


@dataclass(frozen=True)
class DataMixtureConfig:
    """Parsed contents of configs/data_mixture.yaml."""

    target_mixture: dict[str, float]
    allowed_extensions: frozenset[str]
    special_tokens: dict[str, int]
    filters: FilterConfig
    datasets: dict[str, list[DatasetCandidate]]
    stem_positive_signals: tuple[str, ...] = DEFAULT_STEM_POSITIVE_SIGNALS


@dataclass(frozen=True)
class FilterResult:
    """Decision returned by document filtering gates."""

    kept: bool
    reason: str
    domain: str
    score: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


class TokenizerProtocol(Protocol):
    """Minimal tokenizer interface used by ShardWriter / streaming pipeline."""

    def encode(self, text: str) -> Any: ...


def load_data_mixture(config_path: str | Path) -> DataMixtureConfig:
    """Load and validate data mixture configuration from YAML."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    target_mixture = {str(k): float(v) for k, v in raw["target_mixture"].items()}
    total_share = sum(target_mixture.values())
    if abs(total_share - 1.0) > 1e-6:
        raise ValueError(f"target_mixture must sum to 1.0, got {total_share:.6f}")
    if target_mixture.get("fluff", 0.0) != 0.0:
        raise ValueError("fluff share must be strictly 0.0")

    allowed_exts = frozenset(str(e).lower() for e in raw.get("allowed_extensions", ALLOWED_EXTENSIONS))

    special_tokens: dict[str, int] = dict(SPECIAL_TOKEN_IDS)
    raw_special = raw.get("special_tokens", {})
    for entry in raw_special.values():
        if isinstance(entry, dict) and "token" in entry and "id" in entry:
            special_tokens[str(entry["token"])] = int(entry["id"])

    raw_filters = raw.get("filters", {})
    filters = FilterConfig(
        min_chars=int(raw_filters.get("min_chars", 100)),
        max_chars=int(raw_filters.get("max_chars", 100_000)),
        max_line_length=int(raw_filters.get("max_line_length", 200)),
        avg_line_length=float(raw_filters.get("avg_line_length", 100.0)),
        min_alnum_ratio=float(raw_filters.get("min_alnum_ratio", 0.25)),
        min_stem_hits=int(raw_filters.get("min_stem_hits", 2)),
        min_stem_density=float(raw_filters.get("min_stem_density", 0.01)),
        minhash_ngram=int(raw_filters.get("minhash_ngram", 5)),
        minhash_num_perm=int(raw_filters.get("minhash_num_perm", 128)),
        minhash_threshold=float(raw_filters.get("minhash_threshold", 0.85)),
        dedup_window_size=int(raw_filters.get("dedup_window_size", 10_000)),
        shard_tokens=int(raw_filters.get("shard_tokens", 50_000_000)),
        val_tokens_target=int(raw_filters.get("val_tokens_target", 2_000_000)),
        audit_kept_samples=int(raw_filters.get("audit_kept_samples", 50)),
        audit_rejected_samples=int(raw_filters.get("audit_rejected_samples", 50)),
    )

    datasets_map: dict[str, list[DatasetCandidate]] = {}
    for domain, items in raw.get("datasets", {}).items():
        datasets_map[str(domain)] = [
            DatasetCandidate(
                name=str(item["name"]),
                config=item.get("config"),
                split=str(item.get("split", "train")),
                text_field=str(item.get("text_field", "text")),
                streaming=bool(item.get("streaming", True)),
                gated=bool(item.get("gated", False)),
                license_note=str(item.get("license_note", "")),
            )
            for item in items
        ]

    signals = tuple(str(s) for s in raw.get("stem_positive_signals", DEFAULT_STEM_POSITIVE_SIGNALS))
    return DataMixtureConfig(
        target_mixture=target_mixture,
        allowed_extensions=allowed_exts,
        special_tokens=special_tokens,
        filters=filters,
        datasets=datasets_map,
        stem_positive_signals=signals,
    )


# ---------------------------------------------------------------------------
# Helpers: Text Normalization, Checksums & Delimiter Balance
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Normalize whitespace for exact SHA-256 deduplication."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_alnum_ratio(text: str) -> float:
    """Compute fraction of alphanumeric characters in text."""
    if not text:
        return 0.0
    alnum = sum(1 for ch in text if ch.isalnum())
    return alnum / len(text)


def _line_length_stats(text: str) -> tuple[int, float]:
    lines = text.splitlines()
    if not lines:
        return 0, 0.0
    lengths = [len(line) for line in lines]
    return max(lengths), sum(lengths) / len(lengths)


def detect_header_language(stripped_code: str) -> str:
    """Route a .h header file to 'cpp' or 'c' based on stripped code tokens."""
    if _CPP_HEADER_HINT_RE.search(stripped_code):
        return "cpp"
    return "c"


def strip_leading_license_comments(text: str) -> str:
    """Strip leading /* ... */ or consecutive # / // license comment blocks.

    Only strips a block when it mentions license/copyright/all rights reserved/SPDX.
    """
    if not text:
        return text

    n = len(text)
    pos = 0

    # Preserve an optional leading shebang line while scanning beneath it.
    shebang = ""
    if text.startswith("#!"):
        nl = text.find("\n")
        if nl == -1:
            return text
        shebang = text[: nl + 1]
        pos = nl + 1

    stripped_any = False
    while pos < n:
        # Advance past blank lines before checking the next candidate comment block.
        ws_pos = pos
        while ws_pos < n and text[ws_pos] in " \t\r\n":
            ws_pos += 1
        if ws_pos >= n:
            if stripped_any:
                pos = n
            break

        # Case 1: Leading /* ... */ block comment.
        if text.startswith("/*", ws_pos):
            end_idx = text.find("*/", ws_pos + 2)
            if end_idx == -1:
                break
            block = text[ws_pos : end_idx + 2]
            if not _LICENSE_KEYWORD_RE.search(block):
                break
            pos = end_idx + 2
            while pos < n and text[pos] in " \t\r\n":
                pos += 1
            stripped_any = True
            continue

        # Case 2: Consecutive // or # comment lines.
        if text.startswith("//", ws_pos) or text.startswith("#", ws_pos):
            prefix = "//" if text.startswith("//", ws_pos) else "#"
            scan = ws_pos
            while scan < n:
                nl = text.find("\n", scan)
                line_end = n if nl == -1 else nl
                line = text[scan:line_end]
                lstrip = line.lstrip(" \t")
                if lstrip.startswith(prefix):
                    scan = n if nl == -1 else nl + 1
                    continue
                break
            block = text[ws_pos:scan]
            if not _LICENSE_KEYWORD_RE.search(block):
                break
            pos = scan
            while pos < n and text[pos] in " \t\r\n":
                pos += 1
            stripped_any = True
            continue

        break

    if not stripped_any:
        return text
    return shebang + text[pos:]


def _resolve_code_domain(
    domain: str,
    filename: str | None,
    stripped_code: str | None = None,
) -> str:
    norm = domain.lower().strip()
    if filename:
        ext = Path(filename).suffix.lower()
        if ext == ".h":
            if stripped_code is not None:
                return detect_header_language(stripped_code)
            return "c"
        if ext in EXTENSION_TO_DOMAIN:
            return EXTENSION_TO_DOMAIN[ext]
    if norm in ("py", "python"):
        return "python"
    if norm in ("c",):
        return "c"
    if norm in ("cpp", "c++", "c_cpp"):
        return "cpp"
    if norm in ("js", "javascript"):
        return "js"
    return norm


def _strip_c_like_comments_and_strings(
    text: str, *, allow_backtick: bool = False
) -> tuple[str, bool, str]:
    """Strip comments and string literals from C/C++/JS source.

    Returns (code_without_comments_strings, balanced_literals, detail_msg).
    """
    out: list[str] = []
    i = 0
    n = len(text)
    in_line_comment = False
    in_block_comment = False
    in_string: str | None = None
    template_expr_depth: list[int] = []

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue

        if in_string is not None:
            if ch == "\\":
                i += 2
                continue
            if in_string == "`" and ch == "$" and nxt == "{":
                template_expr_depth.append(1)
                in_string = None
                out.append("{")
                i += 2
                continue
            if ch == in_string:
                in_string = None
            elif ch == "\n":
                out.append("\n")
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == '"':
            in_string = '"'
            i += 1
            continue
        if ch == "'":
            # Skip C++14 numeric digit separators like 1'000'000
            prev_ch = text[i - 1] if i > 0 else ""
            if not allow_backtick and prev_ch.isalnum() and nxt.isalnum():
                out.append(ch)
                i += 1
                continue
            in_string = "'"
            i += 1
            continue
        if allow_backtick and ch == "`":
            in_string = "`"
            i += 1
            continue

        if template_expr_depth:
            if ch == "{":
                template_expr_depth[-1] += 1
            elif ch == "}":
                template_expr_depth[-1] -= 1
                if template_expr_depth[-1] == 0:
                    template_expr_depth.pop()
                    out.append("}")
                    in_string = "`"
                    i += 1
                    continue

        out.append(ch)
        i += 1

    if in_block_comment:
        return "".join(out), False, "unclosed_block_comment"
    if in_string is not None:
        return "".join(out), False, "unclosed_string_literal"
    return "".join(out), True, "ok"


def check_delimiter_balance(
    text: str, *, allow_backtick: bool = False
) -> tuple[bool, str, str]:
    """Verify balanced {}, (), [] in C/C++/JS source after stripping comments/strings."""
    stripped, literals_ok, detail = _strip_c_like_comments_and_strings(
        text, allow_backtick=allow_backtick
    )
    if not literals_ok:
        return False, detail, stripped

    pairs = {")": "(", "]": "[", "}": "{"}
    openers = set(pairs.values())
    stack: list[str] = []
    for ch in stripped:
        if ch in openers:
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False, f"mismatched_{ch}", stripped
            stack.pop()
    if stack:
        return False, f"unclosed_{stack[-1]}", stripped
    return True, "ok", stripped


def _is_license_or_comment_only_python(tree: ast.Module) -> str | None:
    meaningful = []
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, ast.Pass):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and node.value.value is Ellipsis:
            continue
        meaningful.append(node)
    if not meaningful:
        return "rejected_stub_or_comment_only"
    # Reject files containing only imports with no executable logic or definitions
    if all(isinstance(node, (ast.Import, ast.ImportFrom)) for node in meaningful):
        return "rejected_stub_or_comment_only"
    return None


def _check_filename_rules(
    filename: str, allowed_extensions: frozenset[str]
) -> str | None:
    normalized_path = filename.replace("\\", "/")
    lower_path = normalized_path.lower()
    basename = os.path.basename(lower_path)

    if basename in _LOCKFILE_NAMES or basename.endswith(".lock"):
        return "rejected_lockfile"
    if _MINIFIED_FILENAME_RE.search(basename):
        return "rejected_minified_bundle"
    if any(part in f"/{lower_path}" for part in _VENDORED_PATH_PARTS):
        return "rejected_vendored_file"
    if _AUTOGEN_FILENAME_RE.search(basename):
        return "rejected_autogenerated"

    ext = Path(basename).suffix.lower()
    if ext not in allowed_extensions:
        return "rejected_disallowed_extension"
    return None


# ---------------------------------------------------------------------------
# Strict Code & STEM Filtering Gates
# ---------------------------------------------------------------------------

def _check_common_bounds(text: str, cfg: FilterConfig) -> tuple[str | None, dict[str, Any]]:
    if not text or not text.strip():
        return "rejected_empty", {"char_length": 0}
    length = len(text)
    if length < cfg.min_chars:
        return "rejected_too_short", {"char_length": length}
    if length > cfg.max_chars:
        return "rejected_too_long", {"char_length": length}

    alnum_ratio = compute_alnum_ratio(text)
    if alnum_ratio < cfg.min_alnum_ratio:
        return "rejected_low_alnum_ratio", {
            "char_length": length,
            "alnum_ratio": round(alnum_ratio, 4),
        }
    return None, {"char_length": length, "alnum_ratio": round(alnum_ratio, 4)}


def filter_code_document(
    text: str,
    domain: str,
    filename: str | None = None,
    config: FilterConfig | None = None,
    allowed_extensions: frozenset[str] = ALLOWED_EXTENSIONS,
) -> FilterResult:
    """Apply strict extension, quality, and syntax gates to a code document."""
    cfg = config or FilterConfig()
    resolved_domain = _resolve_code_domain(domain, filename)

    if filename is not None:
        fname_err = _check_filename_rules(filename, allowed_extensions)
        if fname_err is not None:
            return FilterResult(False, fname_err, resolved_domain, 0.0, {"filename": filename})

    # Check autogen banners on the raw header before stripping license comments
    # (in case a copyright line shares or precedes an autogen marker), and also
    # reject //{{AFX blocks anywhere in the file.
    raw_header = "\n".join(text.splitlines()[:12])
    if _AUTOGEN_HEADER_RE.search(raw_header) or _AFX_BLOCK_RE.search(text):
        return FilterResult(False, "rejected_autogenerated", resolved_domain, 0.0, {"filename": filename})

    # Strip leading license comment blocks before bounds, filtering, and dedup.
    cleaned_text = strip_leading_license_comments(text)
    if cleaned_text != text and not cleaned_text.strip():
        return FilterResult(False, "rejected_license_only", resolved_domain, 0.0, {"char_length": 0})
    text = cleaned_text

    bounds_err, details = _check_common_bounds(text, cfg)
    if bounds_err is not None:
        return FilterResult(False, bounds_err, resolved_domain, 0.0, details)

    max_line, avg_line = _line_length_stats(text)
    details["max_line_length"] = max_line
    details["avg_line_length"] = round(avg_line, 2)
    if max_line > cfg.max_line_length:
        return FilterResult(False, "rejected_minified_bundle", resolved_domain, 0.0, details)
    if avg_line > cfg.avg_line_length:
        return FilterResult(False, "rejected_minified_bundle", resolved_domain, 0.0, details)

    if _LOCKFILE_CONTENT_RE.search(text[:2000]):
        return FilterResult(False, "rejected_lockfile", resolved_domain, 0.0, details)

    header = "\n".join(text.splitlines()[:12])
    if _AUTOGEN_HEADER_RE.search(header):
        return FilterResult(False, "rejected_autogenerated", resolved_domain, 0.0, details)

    # Code only runs boilerplate/autogenerated checks (never topic/web blocklist).
    boilerplate_match = _CODE_BOILERPLATE_RE.search(text)
    if boilerplate_match:
        details["matched_term"] = boilerplate_match.group(0)
        return FilterResult(False, "rejected_boilerplate", resolved_domain, 0.0, details)

    if resolved_domain == "python":
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError) as exc:
            details["syntax_error"] = str(exc)
            return FilterResult(False, "rejected_python_syntax_error", resolved_domain, 0.0, details)

        stub_err = _is_license_or_comment_only_python(tree)
        if stub_err is not None:
            if _LICENSE_KEYWORD_RE.search(text):
                return FilterResult(False, "rejected_license_only", resolved_domain, 0.0, details)
            return FilterResult(False, stub_err, resolved_domain, 0.0, details)

        has_docstring = any(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module))
            and ast.get_docstring(n)
            for n in ast.walk(tree)
        )
        has_comment = "#" in text
        score = 0.6 + (0.2 if has_docstring else 0.0) + (0.2 if has_comment else 0.0)
        return FilterResult(True, "kept_python_code", resolved_domain, round(score, 3), details)

    if resolved_domain in ("c", "cpp", "js"):
        allow_backtick = resolved_domain == "js"
        balanced, balance_detail, stripped = check_delimiter_balance(
            text, allow_backtick=allow_backtick
        )
        if filename is not None and Path(filename).suffix.lower() == ".h":
            resolved_domain = detect_header_language(stripped)
        if not balanced:
            details["balance_error"] = balance_detail
            return FilterResult(False, "rejected_unbalanced_delimiters", resolved_domain, 0.0, details)

        non_empty_code_lines = [line for line in stripped.splitlines() if line.strip()]
        if not non_empty_code_lines:
            if _LICENSE_KEYWORD_RE.search(text):
                return FilterResult(False, "rejected_license_only", resolved_domain, 0.0, details)
            return FilterResult(False, "rejected_stub_or_comment_only", resolved_domain, 0.0, details)

        tokens = _JS_STRUCTURAL_TOKENS if resolved_domain == "js" else _C_CPP_STRUCTURAL_TOKENS
        matched_tokens = [tok for tok in tokens if tok in stripped]
        details["structural_token_count"] = len(matched_tokens)
        if not matched_tokens:
            return FilterResult(False, "rejected_missing_structural_tokens", resolved_domain, 0.0, details)

        # Reject trivial stubs that contain no body or meaningful statements
        if len("".join(non_empty_code_lines).strip()) < 30:
            return FilterResult(False, "rejected_stub_or_comment_only", resolved_domain, 0.0, details)

        has_comment = ("//" in text) or ("/*" in text)
        score = min(1.0, 0.5 + 0.05 * len(matched_tokens) + (0.2 if has_comment else 0.0))
        return FilterResult(True, f"kept_{resolved_domain}_code", resolved_domain, round(score, 3), details)

    return FilterResult(False, "rejected_disallowed_domain", resolved_domain, 0.0, details)


def count_stem_signals(
    text: str, signals: Sequence[str] = DEFAULT_STEM_POSITIVE_SIGNALS
) -> tuple[int, list[str]]:
    """Count positive math/science notation and keyword occurrences."""
    lower_text = text.lower()
    total_hits = 0
    matched: list[str] = []

    for sig in signals:
        if sig.isalpha():
            matches = re.findall(rf"\b{re.escape(sig.lower())}\b", lower_text)
            count = len(matches)
        elif sig == "O(":
            matches = re.findall(r"\bO\(", text)
            count = len(matches)
        else:
            count = text.count(sig)
        if count > 0:
            total_hits += count
            matched.append(sig)
    return total_hits, matched


def check_negative_blocklist(
    text: str,
    domain: str | None = None,
) -> tuple[str | None, str | None]:
    """Return (reason_code, matched_phrase) on zero-tolerance blocklist hit.

    Splits math vs science cleanly and exempts 'monarch' in biology context.
    """
    norm = (domain or "").lower().strip()
    is_science = norm in ("science", "sci", "cosmopedia_sci", "cosmopedia", "biology", "physics", "chemistry")
    blocklist = SCIENCE_NEGATIVE_BLOCKLIST if is_science else MATH_NEGATIVE_BLOCKLIST
    has_bio_ctx = bool(_BIOLOGY_CONTEXT_RE.search(text))

    for reason_code, pattern in blocklist.items():
        if reason_code == "rejected_history" and has_bio_ctx:
            for match in pattern.finditer(text):
                phrase = match.group(0)
                if phrase.lower() in ("monarch", "monarchs"):
                    continue
                return reason_code, phrase
            continue
        match = pattern.search(text)
        if match:
            return reason_code, match.group(0)
    return None, None


def filter_stem_text_document(
    text: str,
    domain: str,
    config: FilterConfig | None = None,
    signals: Sequence[str] | None = None,
    *,
    min_hits: int | None = None,
    min_distinct_signals: int | None = None,
    apply_negative_blocklist: bool = True,
) -> FilterResult:
    """Apply zero-tolerance negative blocklist and split math/science density gate."""
    cfg = config or FilterConfig()
    raw_domain = domain.lower().strip()
    is_cosmopedia = raw_domain in ("cosmopedia_sci", "cosmopedia")
    norm_domain = "math" if raw_domain == "math" else "science"

    bounds_err, details = _check_common_bounds(text, cfg)
    if bounds_err is not None:
        return FilterResult(False, bounds_err, norm_domain, 0.0, details)

    # Check URL-list / navigation boilerplate
    lines = [line for line in text.splitlines() if line.strip()]
    if lines:
        url_lines = sum(1 for line in lines if _URL_LINE_RE.match(line))
        if len(lines) >= 3 and (url_lines / len(lines)) >= 0.4:
            details["url_line_ratio"] = round(url_lines / len(lines), 3)
            return FilterResult(False, "rejected_boilerplate", norm_domain, 0.0, details)

    # Strict zero-tolerance negative blocklist (split math vs science, monarch bio exemption)
    if apply_negative_blocklist:
        neg_reason, matched_phrase = check_negative_blocklist(text, domain=raw_domain)
        if neg_reason is not None:
            details["matched_term"] = matched_phrase
            return FilterResult(False, neg_reason, norm_domain, 0.0, details)

    # Positive STEM notation/keyword check (split math vs science defaults)
    if signals is not None:
        active_signals = signals
    elif norm_domain == "math":
        active_signals = MATH_POSITIVE_SIGNALS
    elif is_cosmopedia:
        active_signals = SCIENCE_POSITIVE_SIGNALS
    else:
        active_signals = DEFAULT_STEM_POSITIVE_SIGNALS

    hit_count, matched_signals = count_stem_signals(text, active_signals)
    distinct_count = len(matched_signals)
    word_count = max(len(_WORD_RE.findall(text)), 1)
    density = hit_count / word_count
    details["stem_hits"] = hit_count
    details["stem_distinct"] = distinct_count
    details["stem_density"] = round(density, 4)
    details["matched_signals"] = matched_signals

    req_hits = min_hits if min_hits is not None else (
        DEFAULT_MATH_MIN_HITS if (norm_domain == "math" and config is None) else cfg.min_stem_hits
    )
    req_distinct = min_distinct_signals if min_distinct_signals is not None else (
        DEFAULT_COSMOPEDIA_MIN_DISTINCT_SCIENCE_TERMS if is_cosmopedia else 0
    )

    if hit_count < req_hits or distinct_count < req_distinct or density < cfg.min_stem_density:
        return FilterResult(False, "rejected_low_stem_density", norm_domain, round(density, 4), details)

    score = min(1.0, 0.4 + density * 3.0 + 0.05 * distinct_count)
    return FilterResult(True, f"kept_{norm_domain}_text", norm_domain, round(score, 3), details)


def filter_document(
    text: str,
    domain: str,
    filename: str | None = None,
    config: FilterConfig | None = None,
    allowed_extensions: frozenset[str] = ALLOWED_EXTENSIONS,
    signals: Sequence[str] | None = None,
) -> FilterResult:
    """Route a document to the appropriate code or STEM-text filter gate."""
    norm = domain.lower().strip()
    if norm in ("python", "py", "c", "cpp", "c++", "c_cpp", "javascript", "js"):
        return filter_code_document(
            text=text,
            domain=norm,
            filename=filename,
            config=config,
            allowed_extensions=allowed_extensions,
        )
    if norm in ("math", "science", "sci", "cosmopedia_sci", "cosmopedia"):
        return filter_stem_text_document(
            text=text,
            domain=norm,
            config=config,
            signals=signals,
        )
    return FilterResult(False, "rejected_disallowed_domain", norm, 0.0, {})


# ---------------------------------------------------------------------------
# Two-Level Deduplication (Exact SHA-256 + Rolling MinHash LSH)
# ---------------------------------------------------------------------------

def make_shingles(text: str, ngram: int = 5) -> set[bytes]:
    """Build normalized n-gram shingles for MinHash."""
    normalized = normalize_text(text).lower()
    words = normalized.split()
    if len(words) >= ngram:
        return {
            " ".join(words[i : i + ngram]).encode("utf-8")
            for i in range(len(words) - ngram + 1)
        }
    if len(normalized) >= ngram:
        return {
            normalized[i : i + ngram].encode("utf-8")
            for i in range(len(normalized) - ngram + 1)
        }
    return {normalized.encode("utf-8")} if normalized else set()


_MERSENNE_PRIME = (1 << 61) - 1
_MAX_HASH = (1 << 32) - 1


class _FallbackMinHash:
    """Pure-Python MinHash matching datasketch's universal hash signature scheme."""

    def __init__(self, num_perm: int = 128, seed: int = 42) -> None:
        self.num_perm = num_perm
        rng = np.random.default_rng(seed)
        self._a = rng.integers(1, _MERSENNE_PRIME - 1, size=num_perm, dtype=np.uint64)
        self._b = rng.integers(0, _MERSENNE_PRIME - 1, size=num_perm, dtype=np.uint64)
        self.hashvalues = np.full(num_perm, _MAX_HASH, dtype=np.uint64)

    def update(self, shingle: bytes) -> None:
        hv = int.from_bytes(hashlib.blake2b(shingle, digest_size=4).digest(), "big")
        # Vectorized modular hashing without uint64 overflow (hv < 2^32, split prime safe via Python/object? No, mask to 61-bit via Python ints)
        for idx in range(self.num_perm):
            val = (int(self._a[idx]) * hv + int(self._b[idx])) % _MERSENNE_PRIME & _MAX_HASH
            if val < self.hashvalues[idx]:
                self.hashvalues[idx] = val

    def update_batch(self, shingles: Iterable[bytes]) -> None:
        hvs = [
            int.from_bytes(hashlib.blake2b(s, digest_size=4).digest(), "big")
            for s in shingles
        ]
        if not hvs:
            return
        # Fast NumPy computation using float-free 64-bit safe modulo via Python big-int per perm
        a_list = self._a.tolist()
        b_list = self._b.tolist()
        cur = self.hashvalues.tolist()
        for idx in range(self.num_perm):
            ai = a_list[idx]
            bi = b_list[idx]
            best = cur[idx]
            for hv in hvs:
                val = (ai * hv + bi) % _MERSENNE_PRIME & _MAX_HASH
                if val < best:
                    best = val
            cur[idx] = best
        self.hashvalues = np.asarray(cur, dtype=np.uint64)

    def jaccard(self, other: "_FallbackMinHash") -> float:
        return float(np.mean(self.hashvalues == other.hashvalues))


def _choose_bands(num_perm: int, threshold: float) -> tuple[int, int]:
    """Select (bands, rows) with high recall at threshold for exact verification."""
    # Pick smallest b dividing num_perm where approximate inflection (1/b)^(1/r) <= threshold.
    # For num_perm=128, threshold=0.85 this selects (16, 8): ~99.6% recall at J=0.85.
    for b in range(1, num_perm + 1):
        if num_perm % b != 0:
            continue
        r = num_perm // b
        approx_t = (1.0 / b) ** (1.0 / r)
        if approx_t <= threshold:
            return (b, r)
    return (num_perm, 1)


class _FallbackMinHashLSH:
    """Pure-Python banded MinHash LSH with exact signature Jaccard verification."""

    def __init__(self, threshold: float = 0.85, num_perm: int = 128) -> None:
        self.threshold = threshold
        self.num_perm = num_perm
        self.bands, self.rows = _choose_bands(num_perm, threshold)
        self._buckets: list[dict[bytes, list[str]]] = [{} for _ in range(self.bands)]
        self._signatures: dict[str, _FallbackMinHash] = {}

    def query(self, mh: _FallbackMinHash) -> list[str]:
        candidates: set[str] = set()
        raw = mh.hashvalues.tobytes()
        step = self.rows * 8  # uint64 = 8 bytes
        for b_idx in range(self.bands):
            band_key = raw[b_idx * step : (b_idx + 1) * step]
            bucket = self._buckets[b_idx].get(band_key)
            if bucket:
                candidates.update(bucket)
        return [
            key
            for key in candidates
            if mh.jaccard(self._signatures[key]) >= self.threshold
        ]

    def insert(self, key: str, mh: _FallbackMinHash) -> None:
        self._signatures[key] = mh
        raw = mh.hashvalues.tobytes()
        step = self.rows * 8
        for b_idx in range(self.bands):
            band_key = raw[b_idx * step : (b_idx + 1) * step]
            self._buckets[b_idx].setdefault(band_key, []).append(key)


class ExactAndNearDeduplicator:
    """Two-level deduplicator: exact SHA-256 + rolling window MinHash LSH.

    Uses ``datasketch`` when installed (e.g., Colab/production), and falls back
    to an equivalent pure-Python MinHash LSH implementation otherwise.
    """

    def __init__(
        self,
        ngram: int = 5,
        num_perm: int = 128,
        threshold: float = 0.85,
        window_size: int | None = 10_000,
        max_exact_hashes: int | None = None,
        use_datasketch: bool | None = None,
        never_flush_window: bool = False,
    ) -> None:
        if ngram < 1:
            raise ValueError("ngram must be >= 1")
        if num_perm < 1:
            raise ValueError("num_perm must be >= 1")
        if not (0.0 < threshold <= 1.0):
            raise ValueError("threshold must be in (0, 1]")
        if window_size is not None and window_size < 1:
            raise ValueError("window_size must be >= 1")

        self.ngram = ngram
        self.num_perm = num_perm
        self.threshold = threshold
        self.window_size = window_size
        self.never_flush_window = bool(never_flush_window) or (window_size is None)
        self.max_exact_hashes = max_exact_hashes
        self._use_datasketch = _HAS_DATASKETCH if use_datasketch is None else (use_datasketch and _HAS_DATASKETCH)
        self.backend = "datasketch" if self._use_datasketch else "pure_python_fallback"

        self._exact_hashes: set[str] = set()
        self._lsh: Any = self._new_lsh()
        self._window_count = 0
        self._doc_counter = 0

        # Telemetry counters
        self.seen = 0
        self.kept = 0
        self.exact_dups = 0
        self.near_dups = 0
        self.window_flushes = 0

    def _new_lsh(self) -> Any:
        if self._use_datasketch:
            return _DSMinHashLSH(threshold=self.threshold, num_perm=self.num_perm)
        return _FallbackMinHashLSH(threshold=self.threshold, num_perm=self.num_perm)

    def _build_minhash(self, text: str) -> Any:
        shingles = make_shingles(text, ngram=self.ngram)
        if self._use_datasketch:
            mh = _DSMinHash(num_perm=self.num_perm)
            if shingles:
                if hasattr(mh, "update_batch"):
                    mh.update_batch(list(shingles))
                else:
                    for s in shingles:
                        mh.update(s)
            return mh
        mh = _FallbackMinHash(num_perm=self.num_perm)
        mh.update_batch(shingles)
        return mh

    @property
    def window_count(self) -> int:
        return self._window_count

    def flush_window(self, *, flush_exact: bool = False) -> None:
        """Flush bounded MinHash LSH window to keep RAM usage low."""
        self._lsh = self._new_lsh()
        self._window_count = 0
        self.window_flushes += 1
        if flush_exact:
            self._exact_hashes.clear()

    def check_and_add(self, text: str) -> tuple[bool, str]:
        """Return (is_unique, status_reason) and record unique documents."""
        self.seen += 1
        normalized = normalize_text(text)
        digest = sha256_bytes(normalized.encode("utf-8"))

        if digest in self._exact_hashes:
            self.exact_dups += 1
            return False, "rejected_exact_duplicate"

        mh = self._build_minhash(normalized)
        matches = self._lsh.query(mh)
        if matches:
            self.near_dups += 1
            return False, "rejected_near_duplicate"

        if self.max_exact_hashes is not None and len(self._exact_hashes) >= self.max_exact_hashes:
            self._exact_hashes.clear()

        if (
            not self.never_flush_window
            and self.window_size is not None
            and self._window_count >= self.window_size
        ):
            self.flush_window(flush_exact=False)

        key = f"doc_{self._doc_counter}"
        self._doc_counter += 1
        self._exact_hashes.add(digest)
        self._lsh.insert(key, mh)
        self._window_count += 1
        self.kept += 1
        return True, "unique"

    def save_state(self, path: str | Path) -> Path:
        """Atomically persist exact hashes, MinHash LSH state, and counters."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(target.name + ".tmp")
        state = {
            "ngram": self.ngram,
            "num_perm": self.num_perm,
            "threshold": self.threshold,
            "window_size": self.window_size,
            "never_flush_window": self.never_flush_window,
            "max_exact_hashes": self.max_exact_hashes,
            "backend": self.backend,
            "exact_hashes": self._exact_hashes,
            "lsh": self._lsh,
            "window_count": self._window_count,
            "doc_counter": self._doc_counter,
            "seen": self.seen,
            "kept": self.kept,
            "exact_dups": self.exact_dups,
            "near_dups": self.near_dups,
            "window_flushes": self.window_flushes,
        }
        with tmp_path.open("wb") as fh:
            pickle.dump(state, fh, protocol=pickle.HIGHEST_PROTOCOL)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        return target

    @classmethod
    def load_state(cls, path: str | Path) -> "ExactAndNearDeduplicator":
        """Restore deduplicator state saved by :meth:`save_state`."""
        with Path(path).open("rb") as fh:
            state = pickle.load(fh)
        use_ds = state.get("backend") == "datasketch"
        obj = cls(
            ngram=int(state["ngram"]),
            num_perm=int(state["num_perm"]),
            threshold=float(state["threshold"]),
            window_size=state["window_size"],
            max_exact_hashes=state.get("max_exact_hashes"),
            use_datasketch=use_ds,
            never_flush_window=bool(state.get("never_flush_window", False)),
        )
        obj._exact_hashes = state["exact_hashes"]
        obj._lsh = state["lsh"]
        obj._window_count = int(state["window_count"])
        obj._doc_counter = int(state["doc_counter"])
        obj.seen = int(state["seen"])
        obj.kept = int(state["kept"])
        obj.exact_dups = int(state["exact_dups"])
        obj.near_dups = int(state["near_dups"])
        obj.window_flushes = int(state["window_flushes"])
        return obj

    def is_duplicate(self, text: str) -> bool:
        """Convenience wrapper returning True when text is an exact or near duplicate."""
        unique, _ = self.check_and_add(text)
        return not unique

    def stats(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "seen": self.seen,
            "kept": self.kept,
            "exact_dups": self.exact_dups,
            "near_dups": self.near_dups,
            "window_size": self.window_size,
            "never_flush_window": self.never_flush_window,
            "window_count": self._window_count,
            "window_flushes": self.window_flushes,
            "exact_hashes_cached": len(self._exact_hashes),
        }


# ---------------------------------------------------------------------------
# Audit Sample Writer (artifacts/data_audit_sample.jsonl)
# ---------------------------------------------------------------------------

class AuditSampleWriter:
    """Writes bounded kept/rejected inspection samples as JSONL."""

    def __init__(
        self,
        output_path: str | Path = "artifacts/data_audit_sample.jsonl",
        max_kept: int = 50,
        max_rejected: int = 50,
        preview_chars: int = 500,
    ) -> None:
        self.output_path = Path(output_path)
        self.max_kept = max_kept
        self.max_rejected = max_rejected
        self.preview_chars = preview_chars
        self.kept_count = 0
        self.rejected_count = 0
        self._records: list[dict[str, Any]] = []

    def record(
        self,
        *,
        text: str,
        kept: bool,
        domain: str,
        reason: str,
        score: float = 0.0,
        source: str | None = None,
    ) -> bool:
        """Buffer a sample if under the kept/rejected cap. Returns True if stored."""
        if kept:
            if self.kept_count >= self.max_kept:
                return False
            self.kept_count += 1
        else:
            if self.rejected_count >= self.max_rejected:
                return False
            self.rejected_count += 1

        digest = sha256_bytes(normalize_text(text).encode("utf-8"))
        self._records.append(
            {
                "status": "kept" if kept else "rejected",
                "domain": domain,
                "reason": reason,
                "source": source,
                "score": round(float(score), 4),
                "char_length": len(text),
                "sha256": digest,
                "text_preview": text[: self.preview_chars],
            }
        )
        return True

    def write(self) -> Path:
        """Atomically write buffered audit records to JSONL."""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.output_path.with_suffix(self.output_path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            for item in self._records:
                fh.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, self.output_path)
        return self.output_path

    def __enter__(self) -> "AuditSampleWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.write()


# ---------------------------------------------------------------------------
# uint16 Binary Shard Writer & np.memmap Reader
# ---------------------------------------------------------------------------

def wrap_document_tokens(
    token_ids: Sequence[int],
    domain: str,
    special_tokens: dict[str, int] | None = None,
) -> list[int]:
    """Wrap token IDs with [<|lang_x|>, <|bos|>, ..., <|eos|>]."""
    toks = special_tokens or SPECIAL_TOKEN_IDS
    norm = domain.lower().strip()
    if norm not in DOMAIN_TO_TAG_TOKEN:
        raise ValueError(f"Unknown domain for wrapping: {domain!r}")
    tag_name = DOMAIN_TO_TAG_TOKEN[norm]
    tag_id = int(toks[tag_name])
    bos_id = int(toks["<|bos|>"])
    eos_id = int(toks["<|eos|>"])

    wrapped = [tag_id, bos_id, *(int(t) for t in token_ids), eos_id]
    for tid in wrapped:
        if tid < 0 or tid > 65535:
            raise ValueError(f"Token ID {tid} out of uint16 range [0, 65535]")
    return wrapped


class ShardWriter:
    """Packs uint16 token arrays into contiguous .bin shards + manifest.json."""

    def __init__(
        self,
        output_dir: str | Path,
        shard_tokens: int = 50_000_000,
        prefix: str = "shard",
        tokenizer_sha256: str = "",
        special_tokens: dict[str, int] | None = None,
    ) -> None:
        if shard_tokens < 1:
            raise ValueError("shard_tokens must be >= 1")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.shard_tokens = shard_tokens
        self.prefix = prefix
        self.tokenizer_sha256 = tokenizer_sha256
        self.special_tokens = dict(special_tokens or SPECIAL_TOKEN_IDS)

        self._buffer: list[int] = []
        self._shard_idx = 0
        self._shards_meta: list[dict[str, Any]] = []
        self._source_datasets: set[str] = set()
        self._domain_token_counts: dict[str, int] = {}
        self._rejection_reasons: dict[str, int] = {}
        self._kept_count = 0
        self._rejected_count = 0
        self._total_tokens = 0
        self._shard_domain_tokens: dict[str, int] = {}
        self._shard_docs = 0

    def add_document(
        self,
        token_ids: Sequence[int],
        domain: str,
        source_dataset: str | None = None,
        *,
        wrap_special: bool = True,
    ) -> int:
        """Append a document's tokens to the shard stream. Returns tokens added."""
        if wrap_special:
            packed = wrap_document_tokens(token_ids, domain, self.special_tokens)
        else:
            packed = [int(t) for t in token_ids]
            for tid in packed:
                if tid < 0 or tid > 65535:
                    raise ValueError(f"Token ID {tid} out of uint16 range [0, 65535]")

        if source_dataset:
            self._source_datasets.add(source_dataset)

        self._kept_count += 1
        offset = 0
        while offset < len(packed):
            remaining_space = self.shard_tokens - len(self._buffer)
            take = min(remaining_space, len(packed) - offset)
            self._buffer.extend(packed[offset : offset + take])
            self._domain_token_counts[domain] = self._domain_token_counts.get(domain, 0) + take
            self._shard_domain_tokens[domain] = self._shard_domain_tokens.get(domain, 0) + take
            self._total_tokens += take
            offset += take
            if len(self._buffer) >= self.shard_tokens:
                self._shard_docs += 1
                self.flush_shard()
        if offset > 0 and self._buffer:
            self._shard_docs += 1
        return len(packed)

    def record_rejection(self, reason: str) -> None:
        """Record a rejected document reason for manifest accounting."""
        self._rejected_count += 1
        self._rejection_reasons[reason] = self._rejection_reasons.get(reason, 0) + 1

    def flush_shard(self) -> dict[str, Any] | None:
        """Write current buffer atomically as a uint16 .bin shard."""
        if not self._buffer:
            return None

        filename = f"{self.prefix}_{self._shard_idx:05d}.bin"
        shard_path = self.output_dir / filename
        tmp_path = shard_path.with_suffix(".bin.tmp")
        arr = np.asarray(self._buffer, dtype=np.uint16)
        raw_bytes = arr.tobytes()

        with tmp_path.open("wb") as fh:
            fh.write(raw_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, shard_path)

        meta = {
            "file": filename,
            "dtype": "uint16",
            "tokens": int(arr.size),
            "bytes": int(len(raw_bytes)),
            "documents": int(self._shard_docs),
            "domain_token_counts": dict(sorted(self._shard_domain_tokens.items())),
            "sha256": sha256_bytes(raw_bytes),
        }
        self._shards_meta.append(meta)
        self._shard_idx += 1
        self._buffer.clear()
        self._shard_domain_tokens.clear()
        self._shard_docs = 0
        self.write_manifest()
        return meta

    def manifest_dict(self) -> dict[str, Any]:
        """Return deterministic manifest dictionary."""
        return {
            "version": 1,
            "dtype": "uint16",
            "tokenizer_sha256": self.tokenizer_sha256,
            "source_datasets": sorted(self._source_datasets),
            "total_tokens": int(self._total_tokens),
            "kept_count": int(self._kept_count),
            "rejected_count": int(self._rejected_count),
            "domain_token_counts": dict(sorted(self._domain_token_counts.items())),
            "rejection_reasons": dict(sorted(self._rejection_reasons.items())),
            "special_tokens": dict(sorted(self.special_tokens.items())),
            "shards": list(self._shards_meta),
        }

    def write_manifest(self) -> Path:
        """Atomically write manifest.json."""
        manifest_path = self.output_dir / "manifest.json"
        tmp_path = manifest_path.with_suffix(".json.tmp")
        payload = json.dumps(self.manifest_dict(), indent=2, sort_keys=True) + "\n"
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, manifest_path)
        return manifest_path

    def close(self) -> Path:
        """Flush trailing buffer and write final manifest.json."""
        self.flush_shard()
        return self.write_manifest()

    def __enter__(self) -> "ShardWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class ShardDataset:
    """Zero-copy np.memmap reader for uint16 binary shards + manifest validation."""

    def __init__(
        self,
        shard_dir: str | Path,
        seq_len: int = 2048,
        *,
        verify_checksum: bool = True,
    ) -> None:
        if seq_len < 1:
            raise ValueError("seq_len must be >= 1")
        self.shard_dir = Path(shard_dir)
        self.seq_len = seq_len
        self.manifest_path = self.shard_dir / "manifest.json"
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"manifest.json not found in {self.shard_dir}")

        with self.manifest_path.open("r", encoding="utf-8") as fh:
            self.manifest: dict[str, Any] = json.load(fh)

        if self.manifest.get("dtype") != "uint16":
            raise ValueError(f"Unsupported shard dtype: {self.manifest.get('dtype')!r}")

        self._mmaps: list[np.memmap] = []
        self._offsets: list[int] = [0]
        total = 0
        for shard_meta in self.manifest.get("shards", []):
            path = self.shard_dir / shard_meta["file"]
            if not path.is_file():
                raise FileNotFoundError(f"Missing shard file: {path}")
            if verify_checksum:
                actual_sha = sha256_file(path)
                expected_sha = shard_meta["sha256"]
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"SHA-256 mismatch for {shard_meta['file']}: "
                        f"expected {expected_sha}, got {actual_sha}"
                    )
            mm = np.memmap(path, dtype=np.uint16, mode="r")
            if mm.size != int(shard_meta["tokens"]):
                raise ValueError(
                    f"Token count mismatch for {shard_meta['file']}: "
                    f"expected {shard_meta['tokens']}, got {mm.size}"
                )
            self._mmaps.append(mm)
            total += int(mm.size)
            self._offsets.append(total)

        self.total_tokens = total

    def __len__(self) -> int:
        if self.total_tokens < self.seq_len + 1:
            return 0
        return (self.total_tokens - 1) // self.seq_len

    def get_tokens(self, start: int, end: int) -> np.ndarray:
        """Read contiguous token slice [start, end) across shard boundaries."""
        if start < 0 or end > self.total_tokens or start > end:
            raise IndexError(f"Invalid slice [{start}, {end}) for total_tokens={self.total_tokens}")
        length = end - start
        if length == 0:
            return np.empty(0, dtype=np.uint16)

        parts: list[np.ndarray] = []
        pos = start
        for idx, mm in enumerate(self._mmaps):
            s_start = self._offsets[idx]
            s_end = self._offsets[idx + 1]
            if pos >= s_end:
                continue
            local_start = pos - s_start
            local_end = min(end - s_start, s_end - s_start)
            parts.append(np.asarray(mm[local_start:local_end], dtype=np.uint16))
            pos += local_end - local_start
            if pos >= end:
                break
        return parts[0].copy() if len(parts) == 1 else np.concatenate(parts)

    def read_all(self) -> np.ndarray:
        """Materialize all tokens across shards (use only for small tests/val sets)."""
        return self.get_tokens(0, self.total_tokens)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of range for {len(self)} sequences")
        start = idx * self.seq_len
        chunk = self.get_tokens(start, start + self.seq_len + 1)
        return chunk[:-1], chunk[1:]

    def close(self) -> None:
        """Close underlying np.memmap handles (important on Windows)."""
        for mm in self._mmaps:
            mmap_obj = getattr(mm, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()
        self._mmaps.clear()

    def __enter__(self) -> "ShardDataset":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def iter_documents(self, eos_id: int | None = None) -> Iterator[np.ndarray]:
        """Yield individual documents split at exact <|eos|> token boundaries."""
        eos = int(self.manifest.get("special_tokens", SPECIAL_TOKEN_IDS)["<|eos|>"]) if eos_id is None else eos_id
        current: list[np.ndarray] = []
        for mm in self._mmaps:
            data = np.asarray(mm, dtype=np.uint16)
            eos_positions = np.nonzero(data == eos)[0]
            start = 0
            for pos in eos_positions:
                end = int(pos) + 1
                piece = data[start:end]
                if current:
                    current.append(piece)
                    yield np.concatenate(current)
                    current = []
                else:
                    yield piece.copy()
                start = end
            if start < data.size:
                current.append(data[start:].copy())
        if current:
            yield np.concatenate(current)


# ---------------------------------------------------------------------------
# Live Hugging Face Dataset Probe & Streaming Pipeline Entry Point
# ---------------------------------------------------------------------------

def check_dataset_access(
    dataset_name: str,
    config_name: str | None = None,
    split: str = "train",
) -> dict[str, Any]:
    """Probe HF dataset availability and gating status without crashing.

    Returns a structured dict describing accessibility, gating, license, and
    any error encountered. Never fabricates counts or raises on network/auth failure.
    """
    result: dict[str, Any] = {
        "dataset": dataset_name,
        "config": config_name,
        "split": split,
        "accessible": False,
        "gated": False,
        "status": "unknown",
        "license": None,
        "features": None,
        "error": None,
    }

    try:
        import datasets as hf_datasets  # type: ignore[import-not-found]
    except ImportError as exc:
        result["status"] = "missing_dependency"
        result["error"] = f"datasets library not installed: {exc}"
        return result

    try:
        if config_name and config_name.startswith("data/"):
            builder = hf_datasets.load_dataset_builder(dataset_name, data_dir=config_name)
        else:
            builder = hf_datasets.load_dataset_builder(dataset_name, name=config_name)
        info = builder.info
        result["license"] = getattr(info, "license", None)
        features = getattr(info, "features", None)
        if features is not None:
            result["features"] = list(features.keys())
        result["accessible"] = True
        result["status"] = "accessible"
        return result
    except Exception as exc:
        msg = str(exc)
        lower_msg = msg.lower()
        exc_name = type(exc).__name__.lower()
        if "gated" in exc_name or "gated" in lower_msg or "401" in msg or "403" in msg or "authorized" in lower_msg:
            result["gated"] = True
            result["status"] = "gated"
        elif "not found" in lower_msg or "404" in msg or "doesn't exist" in lower_msg:
            result["status"] = "unavailable"
        else:
            result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {msg}"
        return result


def resolve_domain_datasets(
    mixture: DataMixtureConfig,
    probe_fn: Callable[..., dict[str, Any]] = check_dataset_access,
) -> dict[str, dict[str, Any]]:
    """Probe candidates per domain in fallback order and report live status."""
    resolved: dict[str, dict[str, Any]] = {}
    for domain, candidates in mixture.datasets.items():
        probe_reports: list[dict[str, Any]] = []
        selected: DatasetCandidate | None = None
        for cand in candidates:
            report = probe_fn(cand.name, cand.config, cand.split)
            probe_reports.append(report)
            if report.get("accessible"):
                selected = cand
                break
        resolved[domain] = {
            "selected": asdict(selected) if selected is not None else None,
            "probes": probe_reports,
        }
    return resolved


def _extract_token_ids(encoded: Any) -> list[int]:
    if hasattr(encoded, "ids"):
        return [int(x) for x in encoded.ids]
    return [int(x) for x in encoded]


def iter_jsonl_records(
    paths: str | Path | Sequence[str | Path],
    *,
    default_domain: str | None = None,
    text_field: str = "text",
    domain_field: str = "domain",
    filename_field: str = "filename",
    source_field: str = "source",
    skip_malformed: bool = False,
) -> Iterator[dict[str, Any]]:
    """Stream normalized document records from one or more local JSONL files.

    Reads one line at a time to keep RAM usage bounded regardless of file size.
    """
    path_list = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    if not path_list:
        raise ValueError("paths must contain at least one JSONL file")

    for path in path_list:
        if not path.is_file():
            raise FileNotFoundError(f"JSONL file not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    if skip_malformed:
                        continue
                    raise ValueError(f"Malformed JSON in {path}:{line_no}: {exc}") from exc
                if not isinstance(row, dict):
                    if skip_malformed:
                        continue
                    raise ValueError(f"Expected JSON object in {path}:{line_no}, got {type(row).__name__}")

                text = str(row.get(text_field, "") or "")
                filename = row.get(filename_field) or row.get("path") or row.get("file_path")
                if filename is not None:
                    filename = str(filename)

                raw_domain = row.get(domain_field)
                if raw_domain:
                    domain = str(raw_domain)
                elif default_domain:
                    domain = str(default_domain)
                elif filename:
                    domain = EXTENSION_TO_DOMAIN.get(Path(filename).suffix.lower(), "")
                else:
                    domain = ""

                source = row.get(source_field)
                yield {
                    "text": text,
                    "domain": domain,
                    "filename": filename,
                    "source": str(source) if source else str(path),
                }


def run_streaming_pipeline(
    mixture: DataMixtureConfig,
    output_dir: str | Path,
    tokenizer: TokenizerProtocol,
    *,
    tokenizer_sha256: str = "",
    audit_path: str | Path = "artifacts/data_audit_sample.jsonl",
    records_iter: Iterable[dict[str, Any]] | None = None,
    jsonl_paths: str | Path | Sequence[str | Path] | None = None,
    default_domain: str | None = None,
    text_field: str = "text",
    max_docs: int | None = None,
    prefix: str = "shard",
) -> dict[str, Any]:
    """Execute filtering, two-level dedup, audit sampling, and uint16 shard packing.

    Source precedence:
    1. ``records_iter`` if provided (in-memory/custom generator)
    2. ``jsonl_paths`` if provided (streaming local JSONL loader)
    3. Otherwise probes configured HF datasets and streams via
       ``datasets.load_dataset(..., streaming=True)``.
    """
    cfg = mixture.filters
    deduper = ExactAndNearDeduplicator(
        ngram=cfg.minhash_ngram,
        num_perm=cfg.minhash_num_perm,
        threshold=cfg.minhash_threshold,
        window_size=cfg.dedup_window_size,
    )
    audit = AuditSampleWriter(
        output_path=audit_path,
        max_kept=cfg.audit_kept_samples,
        max_rejected=cfg.audit_rejected_samples,
    )
    writer = ShardWriter(
        output_dir=output_dir,
        shard_tokens=cfg.shard_tokens,
        prefix=prefix,
        tokenizer_sha256=tokenizer_sha256,
        special_tokens=mixture.special_tokens,
    )

    source_iter: Iterable[dict[str, Any]]
    probe_summary: dict[str, Any] = {}
    if records_iter is not None:
        source_iter = records_iter
    elif jsonl_paths is not None:
        source_iter = iter_jsonl_records(
            jsonl_paths,
            default_domain=default_domain,
            text_field=text_field,
        )
    else:
        import datasets as hf_datasets  # type: ignore[import-not-found]

        probe_summary = resolve_domain_datasets(mixture)

        def _hf_stream() -> Iterator[dict[str, Any]]:
            for domain, info in probe_summary.items():
                sel = info["selected"]
                if sel is None:
                    continue
                cfg_name = sel["config"]
                if cfg_name and cfg_name.startswith("data/"):
                    ds = hf_datasets.load_dataset(
                        sel["name"],
                        data_dir=cfg_name,
                        split=sel["split"],
                        streaming=True,
                    )
                else:
                    ds = hf_datasets.load_dataset(
                        sel["name"],
                        name=cfg_name,
                        split=sel["split"],
                        streaming=True,
                    )
                text_field = sel["text_field"]
                for row in ds:
                    text = str(row.get(text_field, "") or "")
                    filename = row.get("path") or row.get("filename") or row.get("file_path")
                    yield {
                        "text": text,
                        "domain": domain,
                        "filename": filename,
                        "source": sel["name"],
                    }

        source_iter = _hf_stream()

    processed = 0
    try:
        for rec in source_iter:
            if max_docs is not None and processed >= max_docs:
                break
            processed += 1
            text = str(rec.get("text", "") or "")
            domain = str(rec.get("domain", "") or "")
            filename = rec.get("filename")
            source = rec.get("source")

            fres = filter_document(
                text=text,
                domain=domain,
                filename=filename,
                config=cfg,
                allowed_extensions=mixture.allowed_extensions,
                signals=mixture.stem_positive_signals,
            )
            if not fres.kept:
                writer.record_rejection(fres.reason)
                audit.record(
                    text=text,
                    kept=False,
                    domain=fres.domain,
                    reason=fres.reason,
                    score=fres.score,
                    source=source,
                )
                continue

            if domain.lower().strip() in ("python", "py", "c", "cpp", "c++", "c_cpp", "javascript", "js"):
                text = strip_leading_license_comments(text)

            unique, dup_reason = deduper.check_and_add(text)
            if not unique:
                writer.record_rejection(dup_reason)
                audit.record(
                    text=text,
                    kept=False,
                    domain=fres.domain,
                    reason=dup_reason,
                    score=fres.score,
                    source=source,
                )
                continue

            token_ids = _extract_token_ids(tokenizer.encode(text))
            writer.add_document(token_ids, domain=fres.domain, source_dataset=source)
            audit.record(
                text=text,
                kept=True,
                domain=fres.domain,
                reason=fres.reason,
                score=fres.score,
                source=source,
            )
    finally:
        manifest_path = writer.close()
        audit_written_path = audit.write()

    return {
        "processed": processed,
        "manifest_path": str(manifest_path),
        "audit_path": str(audit_written_path),
        "manifest": writer.manifest_dict(),
        "dedup": deduper.stats(),
        "probes": probe_summary,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3 STEM & Code data pipeline")
    parser.add_argument("--config", default="configs/data_mixture.yaml", help="Path to data_mixture.yaml")
    parser.add_argument("--output-dir", default="artifacts/shards", help="Output directory for uint16 shards")
    parser.add_argument("--audit-path", default="artifacts/data_audit_sample.jsonl", help="Audit JSONL output path")
    parser.add_argument("--tokenizer", default=None, help="Path to Stage 1 tokenizer.json")
    parser.add_argument(
        "--jsonl",
        nargs="+",
        default=None,
        help="Optional local JSONL file(s) to stream instead of Hugging Face datasets",
    )
    parser.add_argument("--default-domain", default=None, help="Fallback domain for JSONL records missing 'domain'")
    parser.add_argument("--text-field", default="text", help="JSON field containing document text (default: text)")
    parser.add_argument("--max-docs", type=int, default=None, help="Optional max documents to process")
    parser.add_argument("--probe-only", action="store_true", help="Only probe HF dataset accessibility")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    mixture = load_data_mixture(args.config)
    if args.probe_only:
        report = resolve_domain_datasets(mixture)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    if not args.tokenizer:
        raise ValueError("--tokenizer path is required when not using --probe-only")

    from tokenizers import Tokenizer  # type: ignore[import-not-found]

    tok_path = Path(args.tokenizer)
    tokenizer = Tokenizer.from_file(str(tok_path))
    tok_sha = sha256_file(tok_path)
    summary = run_streaming_pipeline(
        mixture=mixture,
        output_dir=args.output_dir,
        tokenizer=tokenizer,
        tokenizer_sha256=tok_sha,
        audit_path=args.audit_path,
        jsonl_paths=args.jsonl,
        default_domain=args.default_domain,
        text_field=args.text_field,
        max_docs=args.max_docs,
    )
    print(json.dumps({"processed": summary["processed"], "dedup": summary["dedup"], "manifest_path": summary["manifest_path"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
