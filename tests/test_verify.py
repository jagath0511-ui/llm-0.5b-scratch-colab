"""Tests for Stage 5 sandboxed verification harness (src/verify.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import sys

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.verify import (
    VerificationResult,
    check_dangerous_code,
    extract_boxed_answer,
    verify_c,
    verify_cpp,
    verify_js,
    verify_math,
    verify_python,
    verify_sample,
)

HAS_NODE = shutil.which("node") is not None
HAS_GCC = shutil.which("gcc") is not None
HAS_GXX = shutil.which("g++") is not None
HAS_SYMPY = importlib.util.find_spec("sympy") is not None


class TestPythonVerifier:
    def test_pass_with_tests_and_stdout(self) -> None:
        code = "def add(a, b):\n    return a + b\nprint(add(2, 3))\n"
        res = verify_python(code, test_code="assert add(10, -4) == 6", expected_stdout="5")
        assert isinstance(res, VerificationResult)
        assert res.passed is True
        assert res.compiled is True
        assert res.domain == "python"
        assert res.error is None
        assert res.stdout.strip() == "5"

    def test_syntax_error_fail(self) -> None:
        res = verify_python("def broken(:\n    pass\n")
        assert res.passed is False
        assert res.compiled is False
        assert res.domain == "python"
        assert res.error is not None

    def test_runtime_error_fail(self) -> None:
        res = verify_python("x = 1 / 0\n")
        assert res.passed is False
        assert res.compiled is True
        assert "ZeroDivisionError" in res.stderr

    def test_infinite_loop_timeout(self) -> None:
        res = verify_python("while True:\n    pass\n", timeout=1.0)
        assert res.passed is False
        assert res.compiled is True
        assert res.error is not None
        assert "timed out" in res.error.lower()
        assert res.elapsed_s >= 0.8

    @pytest.mark.parametrize(
        "snippet",
        [
            "import os\nos.system('echo hi')\n",
            "import subprocess\nsubprocess.run(['echo', 'hi'])\n",
        ],
    )
    def test_dangerous_code_blocked(self, snippet: str) -> None:
        assert check_dangerous_code(snippet, "python") is not None
        res = verify_python(snippet)
        assert res.passed is False
        assert res.compiled is False
        assert res.error is not None
        assert "blocked" in res.error.lower()


class TestJavaScriptVerifier:
    @pytest.mark.skipif(not HAS_NODE, reason="node is not installed")
    def test_pass(self) -> None:
        res = verify_js("console.log([1, 2, 3].reduce((a, b) => a + b, 0));", expected_stdout="6")
        assert res.passed is True
        assert res.compiled is True
        assert res.domain == "js"
        assert res.error is None

    @pytest.mark.skipif(not HAS_NODE, reason="node is not installed")
    def test_syntax_error_fail(self) -> None:
        res = verify_js("function broken( { console.log(1); }")
        assert res.passed is False
        assert res.compiled is False
        assert res.domain == "js"

    def test_dangerous_code_blocked(self) -> None:
        snippet = "const cp = require('child_process'); cp.execSync('echo hi');"
        assert check_dangerous_code(snippet, "js") is not None
        res = verify_js(snippet)
        assert res.passed is False
        assert res.compiled is False
        assert res.error is not None
        assert "blocked" in res.error.lower()


class TestCandCppVerifiers:
    def test_static_dangerous_checks(self) -> None:
        assert check_dangerous_code('system("ls");', "c") is not None
        assert check_dangerous_code('popen("ls", "r");', "cpp") is not None
        c_res = verify_c('#include <stdlib.h>\nint main(void) { return system("ls"); }\n')
        cpp_res = verify_cpp('#include <cstdio>\nint main() { popen("ls", "r"); return 0; }\n')
        assert c_res.passed is False and c_res.error is not None and "blocked" in c_res.error.lower()
        assert cpp_res.passed is False and cpp_res.error is not None and "blocked" in cpp_res.error.lower()

    def test_missing_compiler_handled_gracefully(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(shutil, "which", lambda _name: None)
        c_res = verify_c('#include <stdio.h>\nint main(void) { puts("ok"); return 0; }\n')
        cpp_res = verify_cpp('#include <iostream>\nint main() { std::cout << "ok\\n"; return 0; }\n')
        assert c_res.passed is False and c_res.compiled is False
        assert c_res.error is not None and "unavailable" in c_res.error.lower()
        assert cpp_res.passed is False and cpp_res.compiled is False
        assert cpp_res.error is not None and "unavailable" in cpp_res.error.lower()

    @pytest.mark.skipif(not HAS_GCC, reason="gcc is not installed")
    def test_c_compile_and_run(self) -> None:
        code = '#include <stdio.h>\nint main(void) { printf("%d\\n", 2 + 3); return 0; }\n'
        res = verify_c(code, expected_stdout="5")
        assert res.passed is True
        assert res.compiled is True
        assert res.domain == "c"

    @pytest.mark.skipif(not HAS_GXX, reason="g++ is not installed")
    def test_cpp_compile_and_run(self) -> None:
        code = '#include <iostream>\nint main() { std::cout << 2 + 3 << "\\n"; return 0; }\n'
        res = verify_cpp(code, expected_stdout="5")
        assert res.passed is True
        assert res.compiled is True
        assert res.domain == "cpp"


class TestMathVerifier:
    def test_extract_boxed_answer_nested_and_last(self) -> None:
        assert extract_boxed_answer(r"The answer is \boxed{42}.") == "42"
        assert extract_boxed_answer(r"First \boxed{1}, final \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"
        assert extract_boxed_answer(r"Nested \boxed{\frac{x^{2}+1}{\sqrt{3}}}") == r"\frac{x^{2}+1}{\sqrt{3}}"
        assert extract_boxed_answer("No boxed expression here.") is None

    def test_numeric_equivalence(self) -> None:
        assert verify_math("0.5", "1/2").passed is True
        assert verify_math(r"\boxed{\frac{1}{2}}", "0.5").passed is True
        assert verify_math("0.3333333", "1/3", tol=1e-6).passed is True
        assert verify_math("2^3", "8").passed is True

    @pytest.mark.skipif(not HAS_SYMPY, reason="sympy is not installed")
    def test_symbolic_equivalence(self) -> None:
        assert verify_math("x^2 - 1", "(x-1)(x+1)").passed is True

    def test_mismatch_fail(self) -> None:
        res = verify_math("0.5", "0.75")
        assert res.passed is False
        assert res.domain == "math"


class TestDispatcher:
    def test_verify_sample_python_and_math(self) -> None:
        py_res = verify_sample("python", "print('ok')", expected_stdout="ok")
        assert py_res.passed is True
        math_res = verify_sample("math", r"\boxed{1/2}", ref="0.5")
        assert math_res.passed is True

    def test_verify_sample_unsupported_domain(self) -> None:
        res = verify_sample("fortran", "program main\nend program main")
        assert res.passed is False
        assert res.error is not None and "unsupported" in res.error.lower()
