"""Stage 5 sandboxed verification harness for Python, C, C++, JavaScript, and Math."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import tokenize
from typing import Any

MAX_OUTPUT_BYTES = 64 * 1024  # 64 KB
DEFAULT_TIMEOUT_S = 5.0
COMPILE_TIMEOUT_S = 30.0

_SANITIZER_OUTPUT_RE = re.compile(
    r"(?:AddressSanitizer|UndefinedBehaviorSanitizer|LeakSanitizer|"
    r"runtime error:|SUMMARY:\s*(?:Address|UndefinedBehavior|Leak)Sanitizer)"
)
_UNSAFE_MATH_ATTR_RE = re.compile(r"(?:[A-Za-z_]\s*\.|\.\s*[A-Za-z_])")
_UNSAFE_MATH_TOKEN_RE = re.compile(
    r"\b(?:import|eval|exec|open|compile|getattr|setattr|delattr|globals|locals|"
    r"vars|input|breakpoint|system|popen|subprocess|lambda|class|def|del|raise|"
    r"yield|await|async|builtins|os|sys)\b"
)
_MAIN_DEF_RE = re.compile(r"\bmain\s*\(")
_MAIN_WITH_ARGS_RE = re.compile(r"\bmain\s*\(\s*int\b")

_SYMPY_SUBPROCESS_SCRIPT = r"""
import ast
import json
import math
import re
import sys

payload = json.loads(sys.stdin.read())
pred_norm = payload["pred_norm"]
ref_norm = payload["ref_norm"]
tol = float(payload["tol"])

unsafe_attr = re.compile(r"(?:[A-Za-z_]\s*\.|\.\s*[A-Za-z_])")
unsafe_tok = re.compile(
    r"\b(?:import|eval|exec|open|compile|getattr|setattr|delattr|globals|locals|"
    r"vars|input|breakpoint|system|popen|subprocess|lambda|class|def|del|raise|"
    r"yield|await|async|builtins|os|sys)\b"
)

for expr in (pred_norm, ref_norm):
    if "__" in expr or unsafe_attr.search(expr) or unsafe_tok.search(expr):
        print(json.dumps({"status": "unsafe", "error": "Unsafe math expression rejected"}))
        sys.exit(0)
    try:
        tree = ast.parse(expr.replace("^", "**"), mode="eval")
    except SyntaxError:
        tree = None
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(
                node,
                (
                    ast.Attribute,
                    ast.Lambda,
                    ast.ListComp,
                    ast.DictComp,
                    ast.SetComp,
                    ast.GeneratorExp,
                    ast.Subscript,
                ),
            ):
                print(json.dumps({"status": "unsafe", "error": f"Disallowed syntax: {type(node).__name__}"}))
                sys.exit(0)
            if isinstance(node, ast.Name) and node.id.startswith("_"):
                print(json.dumps({"status": "unsafe", "error": f"Disallowed identifier: {node.id}"}))
                sys.exit(0)

try:
    import sympy
    from sympy.parsing.sympy_parser import (
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )
except ImportError:
    print(json.dumps({"status": "no_sympy"}))
    sys.exit(0)

safe_globals = {
    "__builtins__": {},
    "Integer": sympy.Integer,
    "Float": sympy.Float,
    "Rational": sympy.Rational,
    "Symbol": sympy.Symbol,
    "pi": sympy.pi,
    "E": sympy.E,
    "I": sympy.I,
    "oo": sympy.oo,
    "sqrt": sympy.sqrt,
    "sin": sympy.sin,
    "cos": sympy.cos,
    "tan": sympy.tan,
    "asin": sympy.asin,
    "acos": sympy.acos,
    "atan": sympy.atan,
    "sinh": sympy.sinh,
    "cosh": sympy.cosh,
    "tanh": sympy.tanh,
    "log": sympy.log,
    "ln": sympy.log,
    "exp": sympy.exp,
    "abs": sympy.Abs,
    "Abs": sympy.Abs,
    "floor": sympy.floor,
    "ceiling": sympy.ceiling,
    "factorial": sympy.factorial,
}

transforms = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)
try:
    p_expr = parse_expr(pred_norm, global_dict=safe_globals, transformations=transforms)
    r_expr = parse_expr(ref_norm, global_dict=safe_globals, transformations=transforms)
    diff = sympy.simplify(p_expr - r_expr)
    if diff == 0 or diff.equals(0) is True:
        print(json.dumps({"status": "match"}))
        sys.exit(0)
    if getattr(diff, "is_number", False):
        val = complex(diff.evalf())
        if math.isfinite(val.real) and math.isfinite(val.imag) and abs(val) <= tol:
            print(json.dumps({"status": "match"}))
            sys.exit(0)
    print(json.dumps({"status": "mismatch"}))
except Exception as exc:
    print(json.dumps({"status": "parse_error", "error": str(exc)}))
"""

_DOMAIN_ALIASES: dict[str, str] = {
    "py": "python",
    "python": "python",
    "python3": "python",
    "c": "c",
    "cpp": "cpp",
    "c++": "cpp",
    "cc": "cpp",
    "cxx": "cpp",
    "js": "js",
    "javascript": "js",
    "node": "js",
    "mjs": "js",
    "cjs": "js",
    "math": "math",
    "mathematics": "math",
    "latex": "math",
}

_COMMON_DANGEROUS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("os.system", re.compile(r"\bos\.system\b")),
    ("subprocess", re.compile(r"\bsubprocess\b")),
    ("socket", re.compile(r"\bsocket\b")),
    ("urllib", re.compile(r"\burllib\b")),
    ("requests", re.compile(r"\brequests\b")),
    ("shutil.rmtree", re.compile(r"\bshutil\.rmtree\b")),
    ("eval(", re.compile(r"\beval\s*\(")),
    ("exec(", re.compile(r"\bexec\s*\(")),
    ("system(", re.compile(r"\bsystem\s*\(")),
    ("popen(", re.compile(r"\bpopen\s*\(")),
    ("child_process", re.compile(r"\bchild_process\b")),
    ("fs.rmSync", re.compile(r"\bfs\.rmSync\b")),
)

_LANG_DANGEROUS_PATTERNS: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    "python": (
        ("os.system", re.compile(r"\bos\.system\b")),
        ("subprocess", re.compile(r"\bsubprocess\b")),
        ("socket", re.compile(r"\bsocket\b")),
        ("urllib", re.compile(r"\burllib\b")),
        ("requests", re.compile(r"\brequests\b")),
        ("shutil.rmtree", re.compile(r"\bshutil\.rmtree\b")),
        ("eval(", re.compile(r"\beval\s*\(")),
        ("exec(", re.compile(r"\bexec\s*\(")),
        ("system(", re.compile(r"\bsystem\s*\(")),
        ("popen(", re.compile(r"\bpopen\s*\(")),
    ),
    "c": (
        ("system(", re.compile(r"\bsystem\s*\(")),
        ("popen(", re.compile(r"\bpopen\s*\(")),
        ("eval(", re.compile(r"\beval\s*\(")),
        ("exec(", re.compile(r"\bexec\s*\(")),
        ("socket", re.compile(r"\bsocket\s*\(|<\s*sys/socket\.h\s*>")),
    ),
    "cpp": (
        ("system(", re.compile(r"\bsystem\s*\(")),
        ("popen(", re.compile(r"\bpopen\s*\(")),
        ("eval(", re.compile(r"\beval\s*\(")),
        ("exec(", re.compile(r"\bexec\s*\(")),
        ("socket", re.compile(r"\bsocket\s*\(|<\s*sys/socket\.h\s*>")),
    ),
    "js": (
        ("child_process", re.compile(r"\bchild_process\b")),
        ("fs.rmSync", re.compile(r"\bfs\.rmSync\b")),
        ("eval(", re.compile(r"\beval\s*\(")),
        ("exec(", re.compile(r"\bexec\s*\(")),
        ("system(", re.compile(r"\bsystem\s*\(")),
        ("popen(", re.compile(r"\bpopen\s*\(")),
        ("socket", re.compile(r"\bsocket\b")),
    ),
}

_BOXED_RE = re.compile(r"\\boxed\s*\{")
_FRAC_CMD_RE = re.compile(r"\\(?:d|t)?frac\s*\{")
_SQRT_CMD_RE = re.compile(r"\\sqrt\s*\{")


@dataclass
class VerificationResult:
    """Structured result returned by all Stage 5 verifiers."""

    passed: bool
    domain: str
    compiled: bool
    stdout: str
    stderr: str
    error: str | None
    elapsed_s: float


def _normalize_domain(domain: str) -> str:
    key = domain.strip().lower()
    return _DOMAIN_ALIASES.get(key, key)


def _strip_python_comments(code: str) -> str:
    """Remove Python # comments while keeping string literals and code intact."""
    out: list[str] = []
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError):
        return re.sub(r"#.*$", "", code, flags=re.MULTILINE)

    prev_end = (1, 0)
    for tok in tokens:
        if tok.type in (tokenize.ENCODING, tokenize.ENDMARKER):
            continue
        start_line, start_col = tok.start
        if start_line > prev_end[0]:
            out.append("\n" * (start_line - prev_end[0]))
            out.append(" " * start_col)
        elif start_col > prev_end[1]:
            out.append(" " * (start_col - prev_end[1]))
        if tok.type != tokenize.COMMENT:
            out.append(tok.string)
        prev_end = tok.end
    return "".join(out)


def _strip_c_style_comments(code: str, *, allow_backtick: bool = False) -> str:
    """Remove // and /* */ comments while preserving string/char literals."""
    out: list[str] = []
    n = len(code)
    i = 0
    while i < n:
        ch = code[i]
        # String or character literal
        if ch in ('"', "'") or (allow_backtick and ch == "`"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = code[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(code[i + 1])
                    i += 2
                    continue
                i += 1
                if c == quote:
                    break
            continue
        # Line comment //
        if ch == "/" and i + 1 < n and code[i + 1] == "/":
            i += 2
            while i < n and code[i] != "\n":
                i += 1
            out.append(" ")
            continue
        # Block comment /* ... */
        if ch == "/" and i + 1 < n and code[i + 1] == "*":
            i += 2
            while i + 1 < n and not (code[i] == "*" and code[i + 1] == "/"):
                if code[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_comments(code: str, norm_lang: str) -> str:
    if norm_lang == "python":
        return _strip_python_comments(code)
    if norm_lang in ("c", "cpp"):
        return _strip_c_style_comments(code, allow_backtick=False)
    if norm_lang == "js":
        return _strip_c_style_comments(code, allow_backtick=True)
    return code


def check_dangerous_code(code: str, lang: str) -> str | None:
    """Statically screen code (comments stripped) for disallowed imports/calls.

    Returns a descriptive error string if blocked, or ``None`` if allowed.
    """
    norm_lang = _normalize_domain(lang)
    stripped = _strip_comments(code, norm_lang)
    patterns = _LANG_DANGEROUS_PATTERNS.get(norm_lang, _COMMON_DANGEROUS_PATTERNS)
    for label, pattern in patterns:
        if pattern.search(stripped):
            return f"Blocked dangerous code pattern in {norm_lang}: {label}"
    return None


def _make_sentinel() -> str:
    return f"__VERIFY_OK_{secrets.token_hex(12)}__"


def _extract_and_strip_sentinel(stdout: str, sentinel: str) -> tuple[bool, str]:
    """Verify sentinel appears at the end of stdout and strip it from returned output."""
    norm = stdout.replace("\r\n", "\n")
    trimmed = norm.rstrip("\n")
    if not trimmed.endswith(sentinel):
        return False, stdout
    prefix = trimmed[: -len(sentinel)]
    if prefix.endswith("\n"):
        prefix = prefix[:-1]
    return True, prefix


def _check_math_safety(expr: str) -> str | None:
    """Reject dunder identifiers, attribute access, and unsafe names in math expressions."""
    if "__" in expr:
        return "Unsafe math expression rejected: dunder identifier"
    if _UNSAFE_MATH_ATTR_RE.search(expr):
        return "Unsafe math expression rejected: attribute access"
    match = _UNSAFE_MATH_TOKEN_RE.search(expr)
    if match is not None:
        return f"Unsafe math expression rejected: disallowed token {match.group(0)!r}"
    try:
        tree = ast.parse(expr.replace("^", "**"), mode="eval")
    except SyntaxError:
        tree = None
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(
                node,
                (
                    ast.Attribute,
                    ast.Lambda,
                    ast.ListComp,
                    ast.DictComp,
                    ast.SetComp,
                    ast.GeneratorExp,
                    ast.Subscript,
                ),
            ):
                return f"Unsafe math expression rejected: disallowed AST node {type(node).__name__}"
            if isinstance(node, ast.Name) and node.id.startswith("_"):
                return f"Unsafe math expression rejected: disallowed identifier {node.id!r}"
    return None


def _truncate_output(data: bytes | str | None, max_bytes: int = MAX_OUTPUT_BYTES) -> str:
    if data is None:
        return ""
    if isinstance(data, str):
        raw = data.encode("utf-8", errors="replace")
    else:
        raw = data
    if len(raw) <= max_bytes:
        return raw.decode("utf-8", errors="replace")
    marker = b"\n...[truncated]"
    keep = max(0, max_bytes - len(marker))
    return (raw[:keep] + marker).decode("utf-8", errors="replace")


def _build_safe_env(tmpdir: str) -> dict[str, str]:
    env: dict[str, str] = {
        "HOME": tmpdir,
        "TMPDIR": tmpdir,
        "TEMP": tmpdir,
        "TMP": tmpdir,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }
    if os.name == "nt":
        for key in ("SYSTEMROOT", "WINDIR", "PATH", "COMSPEC", "PATHEXT"):
            val = os.environ.get(key)
            if val is not None:
                env[key] = val
    else:
        env["PATH"] = os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")
        env["LC_ALL"] = "C.UTF-8"
    return env


def _make_preexec_fn(timeout: float) -> Any:
    if os.name == "nt":
        return None
    try:
        import resource
    except ImportError:
        return None

    cpu_limit = max(2, int(math.ceil(timeout)) + 1)

    def _apply_limits() -> None:
        # Intentionally do NOT set RLIMIT_AS: AddressSanitizer reserves large
        # virtual shadow memory and fails immediately if RLIMIT_AS is capped.
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
        except (ValueError, OSError):
            pass

    return _apply_limits


def _run_subprocess(
    cmd: list[str],
    cwd: str,
    env: dict[str, str],
    timeout: float,
) -> tuple[int | None, str, str, str | None, bool]:
    """Execute a command safely with explicit pipes and timeout.

    Returns ``(returncode, stdout, stderr, error, timed_out)``.
    """
    preexec_fn = _make_preexec_fn(timeout)
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            preexec_fn=preexec_fn,
            check=False,
        )
        return (
            proc.returncode,
            _truncate_output(proc.stdout),
            _truncate_output(proc.stderr),
            None,
            False,
        )
    except subprocess.TimeoutExpired as exc:
        return (
            None,
            _truncate_output(exc.stdout),
            _truncate_output(exc.stderr),
            f"Execution timed out after {timeout:.2f}s",
            True,
        )
    except FileNotFoundError as exc:
        return (None, "", "", f"Executable not found: {exc}", False)
    except OSError as exc:
        return (None, "", "", f"Subprocess OS error: {exc}", False)


def _stdout_matches(actual: str, expected: str | None) -> bool:
    if expected is None:
        return True
    norm_actual = actual.replace("\r\n", "\n").strip()
    norm_expected = expected.replace("\r\n", "\n").strip()
    return norm_actual == norm_expected


def verify_python(
    code: str,
    test_code: str = "",
    expected_stdout: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> VerificationResult:
    """Verify Python code with required tests and sentinel in an isolated subprocess."""
    start = time.monotonic()

    blocked = check_dangerous_code(code, "python")
    if blocked is None and test_code.strip():
        blocked = check_dangerous_code(test_code, "python")
    if blocked is not None:
        return VerificationResult(
            passed=False,
            domain="python",
            compiled=False,
            stdout="",
            stderr="",
            error=blocked,
            elapsed_s=time.monotonic() - start,
        )

    if not test_code or not test_code.strip():
        return VerificationResult(
            passed=False,
            domain="python",
            compiled=False,
            stdout="",
            stderr="",
            error="Non-empty test_code is required for python verification",
            elapsed_s=time.monotonic() - start,
        )

    sentinel = _make_sentinel()
    full_code = (
        f"{code}\n\n"
        f"{test_code}\n\n"
        f"import sys as _verify_sys\n"
        f"_verify_sys.stdout.write('\\n' + {sentinel!r} + '\\n')\n"
        f"_verify_sys.stdout.flush()\n"
    )

    try:
        compile(full_code, "<verify>", "exec")
    except SyntaxError as exc:
        return VerificationResult(
            passed=False,
            domain="python",
            compiled=False,
            stdout="",
            stderr=f"{type(exc).__name__}: {exc}",
            error=f"SyntaxError: {exc.msg} (line {exc.lineno})",
            elapsed_s=time.monotonic() - start,
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = Path(tmpdir) / "prog.py"
        script_path.write_text(full_code, encoding="utf-8")
        env = _build_safe_env(tmpdir)
        rc, stdout, stderr, err, _timed_out = _run_subprocess(
            [sys.executable, "-I", str(script_path)],
            cwd=tmpdir,
            env=env,
            timeout=timeout,
        )

    elapsed = time.monotonic() - start
    if err is not None:
        return VerificationResult(
            passed=False,
            domain="python",
            compiled=True,
            stdout=stdout,
            stderr=stderr,
            error=err,
            elapsed_s=elapsed,
        )
    if rc != 0:
        return VerificationResult(
            passed=False,
            domain="python",
            compiled=True,
            stdout=stdout,
            stderr=stderr,
            error=f"Exited with non-zero status {rc}",
            elapsed_s=elapsed,
        )
    sentinel_ok, clean_stdout = _extract_and_strip_sentinel(stdout, sentinel)
    if not sentinel_ok:
        return VerificationResult(
            passed=False,
            domain="python",
            compiled=True,
            stdout=stdout,
            stderr=stderr,
            error="Verification sentinel missing from stdout (possible early exit)",
            elapsed_s=elapsed,
        )
    if not _stdout_matches(clean_stdout, expected_stdout):
        return VerificationResult(
            passed=False,
            domain="python",
            compiled=True,
            stdout=clean_stdout,
            stderr=stderr,
            error=f"Stdout mismatch: expected {expected_stdout!r}, got {clean_stdout.strip()!r}",
            elapsed_s=elapsed,
        )
    return VerificationResult(
        passed=True,
        domain="python",
        compiled=True,
        stdout=clean_stdout,
        stderr=stderr,
        error=None,
        elapsed_s=elapsed,
    )


def _wrap_c_family_source(
    domain: str,
    code: str,
    test_code: str,
    sentinel: str,
) -> str:
    """Combine user code, test code, and post-test sentinel for C/C++."""
    stdio_header = "#include <stdio.h>" if domain == "c" else "#include <cstdio>"
    test_has_main = bool(_MAIN_DEF_RE.search(test_code))
    code_has_main = bool(_MAIN_DEF_RE.search(code))

    if test_has_main:
        has_args = bool(_MAIN_WITH_ARGS_RE.search(test_code))
        if has_args:
            driver = (
                f"int main(int argc, char **argv) {{\n"
                f"    int __verify_rc = __verify_test_main(argc, argv);\n"
                f"    if (__verify_rc != 0) return __verify_rc;\n"
                f'    puts("{sentinel}");\n'
                f"    fflush(stdout);\n"
                f"    return 0;\n"
                f"}}\n"
            )
        else:
            driver = (
                f"int main(void) {{\n"
                f"    int __verify_rc = __verify_test_main();\n"
                f"    if (__verify_rc != 0) return __verify_rc;\n"
                f'    puts("{sentinel}");\n'
                f"    fflush(stdout);\n"
                f"    return 0;\n"
                f"}}\n"
            )
        return (
            f"{stdio_header}\n"
            f"{code}\n\n"
            f"#define main __verify_test_main\n"
            f"{test_code}\n"
            f"#undef main\n\n"
            f"{driver}"
        )

    if code_has_main:
        has_args = bool(_MAIN_WITH_ARGS_RE.search(code))
        if has_args:
            driver = (
                f"int main(int argc, char **argv) {{\n"
                f"    int __verify_rc = __verify_user_main(argc, argv);\n"
                f"    if (__verify_rc != 0) return __verify_rc;\n"
                f"    {test_code}\n"
                f'    puts("{sentinel}");\n'
                f"    fflush(stdout);\n"
                f"    return 0;\n"
                f"}}\n"
            )
        else:
            driver = (
                f"int main(void) {{\n"
                f"    int __verify_rc = __verify_user_main();\n"
                f"    if (__verify_rc != 0) return __verify_rc;\n"
                f"    {test_code}\n"
                f'    puts("{sentinel}");\n'
                f"    fflush(stdout);\n"
                f"    return 0;\n"
                f"}}\n"
            )
        return (
            f"{stdio_header}\n"
            f"#define main __verify_user_main\n"
            f"{code}\n"
            f"#undef main\n\n"
            f"{driver}"
        )

    return (
        f"{stdio_header}\n"
        f"{code}\n\n"
        f"int main(void) {{\n"
        f"    {test_code}\n"
        f'    puts("{sentinel}");\n'
        f"    fflush(stdout);\n"
        f"    return 0;\n"
        f"}}\n"
    )


def _verify_compiled_c_family(
    domain: str,
    compiler_name: str,
    filename: str,
    compile_flags: list[str],
    code: str,
    test_code: str,
    expected_stdout: str | None,
    timeout: float,
) -> VerificationResult:
    start = time.monotonic()
    blocked = check_dangerous_code(code, domain)
    if blocked is None and test_code.strip():
        blocked = check_dangerous_code(test_code, domain)
    if blocked is not None:
        return VerificationResult(
            passed=False,
            domain=domain,
            compiled=False,
            stdout="",
            stderr="",
            error=blocked,
            elapsed_s=time.monotonic() - start,
        )

    if not test_code or not test_code.strip():
        return VerificationResult(
            passed=False,
            domain=domain,
            compiled=False,
            stdout="",
            stderr="",
            error=f"Non-empty test_code is required for {domain} verification",
            elapsed_s=time.monotonic() - start,
        )

    compiler = shutil.which(compiler_name)
    if compiler is None:
        return VerificationResult(
            passed=False,
            domain=domain,
            compiled=False,
            stdout="",
            stderr="",
            error=f"Compiler unavailable: {compiler_name} is not installed",
            elapsed_s=time.monotonic() - start,
        )

    sentinel = _make_sentinel()
    full_source = _wrap_c_family_source(domain, code, test_code, sentinel)
    compile_timeout = max(timeout, COMPILE_TIMEOUT_S)

    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = Path(tmpdir) / filename
        exe_path = Path(tmpdir) / ("prog.exe" if os.name == "nt" else "prog")
        src_path.write_text(full_source, encoding="utf-8")
        env = _build_safe_env(tmpdir)

        compile_cmd = [compiler, *compile_flags, str(src_path)]
        if domain == "c":
            compile_cmd.append("-lm")
        compile_cmd.extend(["-o", str(exe_path)])

        rc, c_out, c_err, err, _timed_out = _run_subprocess(
            compile_cmd,
            cwd=tmpdir,
            env=env,
            timeout=compile_timeout,
        )
        if err is not None or rc != 0:
            return VerificationResult(
                passed=False,
                domain=domain,
                compiled=False,
                stdout=c_out,
                stderr=c_err,
                error=err or f"Compilation failed with status {rc}",
                elapsed_s=time.monotonic() - start,
            )

        rc, r_out, r_err, err, _timed_out = _run_subprocess(
            [str(exe_path)],
            cwd=tmpdir,
            env=env,
            timeout=timeout,
        )

    elapsed = time.monotonic() - start
    if err is not None:
        return VerificationResult(
            passed=False,
            domain=domain,
            compiled=True,
            stdout=r_out,
            stderr=r_err,
            error=err,
            elapsed_s=elapsed,
        )
    if _SANITIZER_OUTPUT_RE.search(r_err) or _SANITIZER_OUTPUT_RE.search(r_out):
        return VerificationResult(
            passed=False,
            domain=domain,
            compiled=True,
            stdout=r_out,
            stderr=r_err,
            error="Sanitizer error detected",
            elapsed_s=elapsed,
        )
    if rc != 0:
        return VerificationResult(
            passed=False,
            domain=domain,
            compiled=True,
            stdout=r_out,
            stderr=r_err,
            error=f"Exited with non-zero status {rc}",
            elapsed_s=elapsed,
        )
    sentinel_ok, clean_stdout = _extract_and_strip_sentinel(r_out, sentinel)
    if not sentinel_ok:
        return VerificationResult(
            passed=False,
            domain=domain,
            compiled=True,
            stdout=r_out,
            stderr=r_err,
            error="Verification sentinel missing from stdout (possible early exit)",
            elapsed_s=elapsed,
        )
    if not _stdout_matches(clean_stdout, expected_stdout):
        return VerificationResult(
            passed=False,
            domain=domain,
            compiled=True,
            stdout=clean_stdout,
            stderr=r_err,
            error=f"Stdout mismatch: expected {expected_stdout!r}, got {clean_stdout.strip()!r}",
            elapsed_s=elapsed,
        )
    return VerificationResult(
        passed=True,
        domain=domain,
        compiled=True,
        stdout=clean_stdout,
        stderr=r_err,
        error=None,
        elapsed_s=elapsed,
    )


def verify_c(
    code: str,
    test_code: str = "",
    expected_stdout: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> VerificationResult:
    """Compile C11 code strictly with gcc + ASan/UBSan and execute it."""
    return _verify_compiled_c_family(
        domain="c",
        compiler_name="gcc",
        filename="prog.c",
        compile_flags=[
            "-std=c11",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
        ],
        code=code,
        test_code=test_code,
        expected_stdout=expected_stdout,
        timeout=timeout,
    )


def verify_cpp(
    code: str,
    test_code: str = "",
    expected_stdout: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> VerificationResult:
    """Compile C++17 code strictly with g++ + ASan/UBSan and execute it."""
    return _verify_compiled_c_family(
        domain="cpp",
        compiler_name="g++",
        filename="prog.cpp",
        compile_flags=[
            "-std=c++17",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
        ],
        code=code,
        test_code=test_code,
        expected_stdout=expected_stdout,
        timeout=timeout,
    )


def verify_js(
    code: str,
    test_code: str = "",
    expected_stdout: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> VerificationResult:
    """Syntax-check JavaScript with ``node --check`` and execute with required tests."""
    start = time.monotonic()
    blocked = check_dangerous_code(code, "js")
    if blocked is None and test_code.strip():
        blocked = check_dangerous_code(test_code, "js")
    if blocked is not None:
        return VerificationResult(
            passed=False,
            domain="js",
            compiled=False,
            stdout="",
            stderr="",
            error=blocked,
            elapsed_s=time.monotonic() - start,
        )

    if not test_code or not test_code.strip():
        return VerificationResult(
            passed=False,
            domain="js",
            compiled=False,
            stdout="",
            stderr="",
            error="Non-empty test_code is required for javascript verification",
            elapsed_s=time.monotonic() - start,
        )

    node = shutil.which("node")
    if node is None:
        return VerificationResult(
            passed=False,
            domain="js",
            compiled=False,
            stdout="",
            stderr="",
            error="Runtime unavailable: node is not installed",
            elapsed_s=time.monotonic() - start,
        )

    sentinel = _make_sentinel()
    full_code = (
        f"{code}\n\n"
        f"{test_code}\n\n"
        f'process.stdout.write("\\n" + {json.dumps(sentinel)} + "\\n");\n'
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = Path(tmpdir) / "prog.js"
        src_path.write_text(full_code, encoding="utf-8")
        env = _build_safe_env(tmpdir)

        rc, c_out, c_err, err, _timed_out = _run_subprocess(
            [node, "--check", str(src_path)],
            cwd=tmpdir,
            env=env,
            timeout=timeout,
        )
        if err is not None or rc != 0:
            return VerificationResult(
                passed=False,
                domain="js",
                compiled=False,
                stdout=c_out,
                stderr=c_err,
                error=err or f"Syntax check failed with status {rc}",
                elapsed_s=time.monotonic() - start,
            )

        rc, r_out, r_err, err, _timed_out = _run_subprocess(
            [node, str(src_path)],
            cwd=tmpdir,
            env=env,
            timeout=timeout,
        )

    elapsed = time.monotonic() - start
    if err is not None:
        return VerificationResult(
            passed=False,
            domain="js",
            compiled=True,
            stdout=r_out,
            stderr=r_err,
            error=err,
            elapsed_s=elapsed,
        )
    if rc != 0:
        return VerificationResult(
            passed=False,
            domain="js",
            compiled=True,
            stdout=r_out,
            stderr=r_err,
            error=f"Exited with non-zero status {rc}",
            elapsed_s=elapsed,
        )
    sentinel_ok, clean_stdout = _extract_and_strip_sentinel(r_out, sentinel)
    if not sentinel_ok:
        return VerificationResult(
            passed=False,
            domain="js",
            compiled=True,
            stdout=r_out,
            stderr=r_err,
            error="Verification sentinel missing from stdout (possible early exit)",
            elapsed_s=elapsed,
        )
    if not _stdout_matches(clean_stdout, expected_stdout):
        return VerificationResult(
            passed=False,
            domain="js",
            compiled=True,
            stdout=clean_stdout,
            stderr=r_err,
            error=f"Stdout mismatch: expected {expected_stdout!r}, got {clean_stdout.strip()!r}",
            elapsed_s=elapsed,
        )
    return VerificationResult(
        passed=True,
        domain="js",
        compiled=True,
        stdout=clean_stdout,
        stderr=r_err,
        error=None,
        elapsed_s=elapsed,
    )


def _extract_brace_group(text: str, open_brace_idx: int) -> tuple[str, int] | None:
    if open_brace_idx >= len(text) or text[open_brace_idx] != "{":
        return None
    depth = 0
    for idx in range(open_brace_idx, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : idx], idx + 1
    return None


def extract_boxed_answer(text: str) -> str | None:
    """Extract the last balanced ``\\boxed{...}`` expression from text."""
    last_match: str | None = None
    pos = 0
    while True:
        match = _BOXED_RE.search(text, pos)
        if match is None:
            break
        open_idx = match.end() - 1
        extracted = _extract_brace_group(text, open_idx)
        if extracted is None:
            pos = match.end()
            continue
        inner, end_idx = extracted
        last_match = inner.strip()
        pos = end_idx
    return last_match


def _replace_latex_frac(expr: str) -> str:
    while True:
        match = _FRAC_CMD_RE.search(expr)
        if match is None:
            break
        num_open = match.end() - 1
        num_group = _extract_brace_group(expr, num_open)
        if num_group is None:
            break
        num, after_num = num_group
        den_open = after_num
        while den_open < len(expr) and expr[den_open].isspace():
            den_open += 1
        den_group = _extract_brace_group(expr, den_open)
        if den_group is None:
            break
        den, after_den = den_group
        replacement = f"(({num})/({den}))"
        expr = expr[: match.start()] + replacement + expr[after_den:]
    return expr


def _replace_latex_sqrt(expr: str) -> str:
    while True:
        match = _SQRT_CMD_RE.search(expr)
        if match is None:
            break
        open_idx = match.end() - 1
        group = _extract_brace_group(expr, open_idx)
        if group is None:
            break
        inner, after = group
        expr = expr[: match.start()] + f"sqrt({inner})" + expr[after:]
    return expr


def _normalize_math_expr(expr: str) -> str:
    s = expr.strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    elif s.startswith(r"\(") and s.endswith(r"\)") and len(s) >= 4:
        s = s[2:-2].strip()
    elif s.startswith(r"\[") and s.endswith(r"\]") and len(s) >= 4:
        s = s[2:-2].strip()

    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\,", "").replace(r"\;", "").replace(r"\!", "")
    s = s.replace(r"\cdot", "*").replace(r"\times", "*")
    s = s.replace(r"\pi", "pi")
    s = _replace_latex_frac(s)
    s = _replace_latex_sqrt(s)
    s = s.replace("{", "(").replace("}", ")")
    return s.strip()


def _eval_numeric_ast(expr: str) -> Fraction | float | None:
    py_expr = expr.replace("^", "**")
    try:
        tree = ast.parse(py_expr, mode="eval")
    except SyntaxError:
        return None

    def _eval_node(node: ast.AST) -> Fraction | float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            if isinstance(node.value, int):
                return Fraction(node.value)
            if not math.isfinite(node.value):
                raise ValueError("Non-finite constant")
            return float(node.value)
        if isinstance(node, ast.UnaryOp):
            val = _eval_node(node.operand)
            if isinstance(node.op, ast.UAdd):
                return val
            if isinstance(node.op, ast.USub):
                return -val
            raise ValueError("Unsupported unary operator")
        if isinstance(node, ast.BinOp):
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise ZeroDivisionError("Division by zero")
                if isinstance(left, Fraction) and isinstance(right, Fraction):
                    return left / right
                return float(left) / float(right)
            if isinstance(node.op, ast.Pow):
                if abs(float(right)) > 1000:
                    raise ValueError("Exponent magnitude too large")
                if isinstance(left, Fraction) and isinstance(right, Fraction) and right.denominator == 1:
                    return left ** int(right.numerator)
                result = float(left) ** float(right)
                if not math.isfinite(result):
                    raise ValueError("Non-finite power result")
                return result
            raise ValueError("Unsupported binary operator")
        raise ValueError("Unsupported AST node")

    try:
        return _eval_node(tree)
    except (ValueError, ZeroDivisionError, OverflowError, TypeError):
        return None


def verify_math(
    pred: str,
    ref: str,
    tol: float = 1e-6,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> VerificationResult:
    """Compare math expressions using isolated SymPy subprocess or numeric fallback."""
    start = time.monotonic()

    pred_extracted = extract_boxed_answer(pred)
    ref_extracted = extract_boxed_answer(ref)
    pred_norm = _normalize_math_expr(pred_extracted if pred_extracted is not None else pred)
    ref_norm = _normalize_math_expr(ref_extracted if ref_extracted is not None else ref)

    if not pred_norm or not ref_norm:
        return VerificationResult(
            passed=False,
            domain="math",
            compiled=False,
            stdout=pred_norm,
            stderr="",
            error="Empty math expression",
            elapsed_s=time.monotonic() - start,
        )

    for label, expr in (("pred", pred_norm), ("ref", ref_norm)):
        safety_err = _check_math_safety(expr)
        if safety_err is not None:
            return VerificationResult(
                passed=False,
                domain="math",
                compiled=False,
                stdout=pred_norm,
                stderr="",
                error=f"{safety_err} ({label})",
                elapsed_s=time.monotonic() - start,
            )

    # Collapse interior whitespace runs to single spaces rather than stripping all
    # whitespace so distinct tokens like "1 2" never match "12".
    if " ".join(pred_norm.split()) == " ".join(ref_norm.split()):
        return VerificationResult(
            passed=True,
            domain="math",
            compiled=True,
            stdout=pred_norm,
            stderr="",
            error=None,
            elapsed_s=time.monotonic() - start,
        )

    sympy_available = True
    payload = json.dumps({"pred_norm": pred_norm, "ref_norm": ref_norm, "tol": tol})
    with tempfile.TemporaryDirectory() as tmpdir:
        env = _build_safe_env(tmpdir)
        preexec_fn = _make_preexec_fn(timeout)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _SYMPY_SUBPROCESS_SCRIPT],
                input=payload.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=tmpdir,
                env=env,
                timeout=timeout,
                preexec_fn=preexec_fn,
                check=False,
            )
            sub_out = _truncate_output(proc.stdout)
            sub_err = _truncate_output(proc.stderr)
        except subprocess.TimeoutExpired:
            return VerificationResult(
                passed=False,
                domain="math",
                compiled=False,
                stdout=pred_norm,
                stderr="",
                error=f"Math verification timed out after {timeout:.2f}s",
                elapsed_s=time.monotonic() - start,
            )

    if proc.returncode == 0 and sub_out.strip():
        try:
            result_data = json.loads(sub_out.strip().splitlines()[-1])
        except json.JSONDecodeError:
            result_data = {}
        status = result_data.get("status")
        if status == "unsafe":
            return VerificationResult(
                passed=False,
                domain="math",
                compiled=False,
                stdout=pred_norm,
                stderr=sub_err,
                error=str(result_data.get("error", "Unsafe math expression rejected")),
                elapsed_s=time.monotonic() - start,
            )
        if status == "match":
            return VerificationResult(
                passed=True,
                domain="math",
                compiled=True,
                stdout=pred_norm,
                stderr=sub_err,
                error=None,
                elapsed_s=time.monotonic() - start,
            )
        if status == "mismatch":
            return VerificationResult(
                passed=False,
                domain="math",
                compiled=True,
                stdout=pred_norm,
                stderr=sub_err,
                error=f"Math mismatch: {pred_norm!r} != {ref_norm!r}",
                elapsed_s=time.monotonic() - start,
            )
        if status == "no_sympy":
            sympy_available = False

    p_num = _eval_numeric_ast(pred_norm)
    r_num = _eval_numeric_ast(ref_norm)
    if p_num is not None and r_num is not None:
        if isinstance(p_num, Fraction) and isinstance(r_num, Fraction) and p_num == r_num:
            passed = True
        else:
            passed = abs(float(p_num) - float(r_num)) <= tol
        return VerificationResult(
            passed=passed,
            domain="math",
            compiled=True,
            stdout=pred_norm,
            stderr="",
            error=None if passed else f"Numeric mismatch: {pred_norm!r} != {ref_norm!r}",
            elapsed_s=time.monotonic() - start,
        )

    reason = (
        f"Could not parse expressions with SymPy or numeric fallback: {pred_norm!r} vs {ref_norm!r}"
        if sympy_available
        else f"SymPy is not installed and expressions are not numerically evaluable: {pred_norm!r} vs {ref_norm!r}"
    )
    return VerificationResult(
        passed=False,
        domain="math",
        compiled=False,
        stdout=pred_norm,
        stderr="",
        error=reason,
        elapsed_s=time.monotonic() - start,
    )


def verify_sample(domain: str, code_or_text: str, **kwargs: Any) -> VerificationResult:
    """Dispatch verification for a single sample across supported domains."""
    norm = _normalize_domain(domain)
    if norm == "python":
        return verify_python(code_or_text, **kwargs)
    if norm == "c":
        return verify_c(code_or_text, **kwargs)
    if norm == "cpp":
        return verify_cpp(code_or_text, **kwargs)
    if norm == "js":
        return verify_js(code_or_text, **kwargs)
    if norm == "math":
        ref = kwargs.pop("ref", None)
        if ref is None:
            ref = kwargs.pop("expected", None)
        if ref is None:
            ref = kwargs.pop("reference", None)
        if ref is None:
            return VerificationResult(
                passed=False,
                domain="math",
                compiled=False,
                stdout="",
                stderr="",
                error="Missing 'ref' argument for math verification",
                elapsed_s=0.0,
            )
        return verify_math(code_or_text, ref, **kwargs)
    return VerificationResult(
        passed=False,
        domain=norm,
        compiled=False,
        stdout="",
        stderr="",
        error=f"Unsupported domain: {domain}",
        elapsed_s=0.0,
    )
