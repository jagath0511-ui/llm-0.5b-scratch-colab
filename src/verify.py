"""Stage 5 sandboxed verification harness for Python, C, C++, JavaScript, and Math."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

MAX_OUTPUT_BYTES = 64 * 1024  # 64 KB
DEFAULT_TIMEOUT_S = 5.0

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


def check_dangerous_code(code: str, lang: str) -> str | None:
    """Statically screen code for disallowed imports/calls before execution.

    Returns a descriptive error string if blocked, or ``None`` if allowed.
    """
    norm_lang = _normalize_domain(lang)
    patterns = _LANG_DANGEROUS_PATTERNS.get(norm_lang, _COMMON_DANGEROUS_PATTERNS)
    for label, pattern in patterns:
        if pattern.search(code):
            return f"Blocked dangerous code pattern in {norm_lang}: {label}"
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

    cpu_limit = max(1, int(math.ceil(timeout)))

    def _apply_limits() -> None:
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
    """Verify Python code in an isolated temp directory using ``sys.executable -I``."""
    start = time.monotonic()
    full_code = f"{code}\n\n{test_code}" if test_code.strip() else code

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
    if not _stdout_matches(stdout, expected_stdout):
        return VerificationResult(
            passed=False,
            domain="python",
            compiled=True,
            stdout=stdout,
            stderr=stderr,
            error=f"Stdout mismatch: expected {expected_stdout!r}, got {stdout.strip()!r}",
            elapsed_s=elapsed,
        )
    return VerificationResult(
        passed=True,
        domain="python",
        compiled=True,
        stdout=stdout,
        stderr=stderr,
        error=None,
        elapsed_s=elapsed,
    )


def _verify_compiled_c_family(
    domain: str,
    compiler_name: str,
    filename: str,
    compile_flags: list[str],
    code: str,
    expected_stdout: str | None,
    timeout: float,
) -> VerificationResult:
    start = time.monotonic()
    blocked = check_dangerous_code(code, domain)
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

    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = Path(tmpdir) / filename
        exe_path = Path(tmpdir) / ("prog.exe" if os.name == "nt" else "prog")
        src_path.write_text(code, encoding="utf-8")
        env = _build_safe_env(tmpdir)

        compile_cmd = [compiler, *compile_flags, str(src_path)]
        if domain == "c":
            compile_cmd.append("-lm")
        compile_cmd.extend(["-o", str(exe_path)])

        rc, c_out, c_err, err, _timed_out = _run_subprocess(
            compile_cmd,
            cwd=tmpdir,
            env=env,
            timeout=timeout,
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
    if not _stdout_matches(r_out, expected_stdout):
        return VerificationResult(
            passed=False,
            domain=domain,
            compiled=True,
            stdout=r_out,
            stderr=r_err,
            error=f"Stdout mismatch: expected {expected_stdout!r}, got {r_out.strip()!r}",
            elapsed_s=elapsed,
        )
    return VerificationResult(
        passed=True,
        domain=domain,
        compiled=True,
        stdout=r_out,
        stderr=r_err,
        error=None,
        elapsed_s=elapsed,
    )


def verify_c(
    code: str,
    expected_stdout: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> VerificationResult:
    """Compile C11 code strictly with gcc and execute it in a temp directory."""
    return _verify_compiled_c_family(
        domain="c",
        compiler_name="gcc",
        filename="prog.c",
        compile_flags=["-std=c11", "-Wall", "-Wextra", "-Werror", "-O2"],
        code=code,
        expected_stdout=expected_stdout,
        timeout=timeout,
    )


def verify_cpp(
    code: str,
    expected_stdout: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> VerificationResult:
    """Compile C++17 code strictly with g++ and execute it in a temp directory."""
    return _verify_compiled_c_family(
        domain="cpp",
        compiler_name="g++",
        filename="prog.cpp",
        compile_flags=["-std=c++17", "-Wall", "-Wextra", "-Werror", "-O2"],
        code=code,
        expected_stdout=expected_stdout,
        timeout=timeout,
    )


def verify_js(
    code: str,
    expected_stdout: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> VerificationResult:
    """Syntax-check JavaScript with ``node --check`` and execute with ``node``."""
    start = time.monotonic()
    blocked = check_dangerous_code(code, "js")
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

    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = Path(tmpdir) / "prog.js"
        src_path.write_text(code, encoding="utf-8")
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
    if not _stdout_matches(r_out, expected_stdout):
        return VerificationResult(
            passed=False,
            domain="js",
            compiled=True,
            stdout=r_out,
            stderr=r_err,
            error=f"Stdout mismatch: expected {expected_stdout!r}, got {r_out.strip()!r}",
            elapsed_s=elapsed,
        )
    return VerificationResult(
        passed=True,
        domain="js",
        compiled=True,
        stdout=r_out,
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


def verify_math(pred: str, ref: str, tol: float = 1e-6) -> VerificationResult:
    """Compare predicted and reference math expressions via SymPy or numeric fallback."""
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

    if re.sub(r"\s+", "", pred_norm) == re.sub(r"\s+", "", ref_norm):
        return VerificationResult(
            passed=True,
            domain="math",
            compiled=True,
            stdout=pred_norm,
            stderr="",
            error=None,
            elapsed_s=time.monotonic() - start,
        )

    # Try SymPy first when installed.
    sympy_available = False
    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            convert_xor,
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )

        sympy_available = True
        transforms = standard_transformations + (
            implicit_multiplication_application,
            convert_xor,
        )
        p_expr = parse_expr(pred_norm, transformations=transforms)
        r_expr = parse_expr(ref_norm, transformations=transforms)
        diff = sympy.simplify(p_expr - r_expr)
        if diff == 0 or diff.equals(0) is True:
            return VerificationResult(
                passed=True,
                domain="math",
                compiled=True,
                stdout=pred_norm,
                stderr="",
                error=None,
                elapsed_s=time.monotonic() - start,
            )
        if getattr(diff, "is_number", False):
            val = complex(diff.evalf())
            if math.isfinite(val.real) and math.isfinite(val.imag) and abs(val) <= tol:
                return VerificationResult(
                    passed=True,
                    domain="math",
                    compiled=True,
                    stdout=pred_norm,
                    stderr="",
                    error=None,
                    elapsed_s=time.monotonic() - start,
                )
        return VerificationResult(
            passed=False,
            domain="math",
            compiled=True,
            stdout=pred_norm,
            stderr="",
            error=f"Math mismatch: {pred_norm!r} != {ref_norm!r}",
            elapsed_s=time.monotonic() - start,
        )
    except ImportError:
        pass
    except Exception:
        # Fall through to exact Fraction/float fallback.
        pass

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
