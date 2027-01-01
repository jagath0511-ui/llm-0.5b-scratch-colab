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
        res = verify_python("def broken(:\n    pass\n", test_code="assert True")
        assert res.passed is False
        assert res.compiled is False
        assert res.domain == "python"
        assert res.error is not None

    def test_runtime_error_fail(self) -> None:
        res = verify_python("x = 1 / 0\n", test_code="assert True")
        assert res.passed is False
        assert res.compiled is True
        assert "ZeroDivisionError" in res.stderr

    def test_infinite_loop_timeout(self) -> None:
        res = verify_python("while True:\n    pass\n", test_code="assert True", timeout=1.0)
        assert res.passed is False
        assert res.compiled is True
        assert res.error is not None
        assert "timed out" in res.error.lower()
        assert res.elapsed_s >= 0.8

    def test_early_exit_before_failing_test_rejected(self) -> None:
        res = verify_python("import sys\nsys.exit(0)\n", test_code="assert False")
        assert res.passed is False
        assert res.error is not None
        assert "sentinel" in res.error.lower()

    def test_empty_test_code_rejected(self) -> None:
        res = verify_python("print('ok')", test_code="")
        assert res.passed is False
        assert res.error is not None
        assert "test_code" in res.error.lower()

    def test_requests_in_comment_allowed(self) -> None:
        code = "# Handles HTTP requests description without importing requests\nx = 1 + 1\n"
        assert check_dangerous_code(code, "python") is None
        res = verify_python(code, test_code="assert x == 2")
        assert res.passed is True
        assert check_dangerous_code("import requests\n", "python") is not None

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
        res = verify_js(
            "console.log([1, 2, 3].reduce((a, b) => a + b, 0));",
            test_code="if (1 + 1 !== 2) throw new Error('fail');",
            expected_stdout="6",
        )
        assert res.passed is True
        assert res.compiled is True
        assert res.domain == "js"
        assert res.error is None

    @pytest.mark.skipif(not HAS_NODE, reason="node is not installed")
    def test_syntax_error_fail(self) -> None:
        res = verify_js(
            "function broken( { console.log(1); }",
            test_code="if (false) throw new Error('fail');",
        )
        assert res.passed is False
        assert res.compiled is False
        assert res.domain == "js"

    def test_empty_test_code_rejected(self) -> None:
        res = verify_js("console.log(1);", test_code="   ")
        assert res.passed is False
        assert res.error is not None
        assert "test_code" in res.error.lower()

    def test_comments_do_not_trigger_static_block(self) -> None:
        assert check_dangerous_code("// mentions requests and child_process\nconst x = 1;", "js") is None
        assert check_dangerous_code("/* requests socket */ int main(void) { return 0; }", "c") is None
        assert check_dangerous_code("// system( is banned here\nint main() { return 0; }", "cpp") is None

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

    def test_empty_test_code_rejected(self) -> None:
        c_res = verify_c('#include <stdio.h>\nint main(void) { puts("ok"); return 0; }\n', test_code="")
        cpp_res = verify_cpp('#include <iostream>\nint main() { std::cout << "ok\\n"; return 0; }\n', test_code="")
        assert c_res.passed is False and c_res.error is not None and "test_code" in c_res.error.lower()
        assert cpp_res.passed is False and cpp_res.error is not None and "test_code" in cpp_res.error.lower()

    def test_c_cpp_sanitizer_flags_and_failure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from src import verify as verify_mod

        seen_cmds: list[list[str]] = []

        def fake_run(cmd: list[str], cwd: str, env: dict[str, str], timeout: float):
            seen_cmds.append(cmd)
            if len(seen_cmds) == 1:
                assert timeout >= 30.0
                return 0, "", "", None, False
            return 0, "", "SUMMARY: AddressSanitizer: heap-use-after-free", None, False

        monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
        monkeypatch.setattr(verify_mod, "_run_subprocess", fake_run)

        c_res = verify_c("int add(int a, int b) { return a + b; }", test_code="if (add(1, 2) != 3) return 1;")
        assert c_res.passed is False
        assert c_res.error is not None and "sanitizer" in c_res.error.lower()
        compile_cmd = seen_cmds[0]
        for flag in ("-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"):
            assert flag in compile_cmd

    def test_missing_compiler_handled_gracefully(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(shutil, "which", lambda _name: None)
        c_res = verify_c('#include <stdio.h>\nint add(int a, int b) { return a + b; }\n', test_code="if (add(1, 2) != 3) return 1;")
        cpp_res = verify_cpp('#include <iostream>\nint add(int a, int b) { return a + b; }\n', test_code="if (add(1, 2) != 3) return 1;")
        assert c_res.passed is False and c_res.compiled is False
        assert c_res.error is not None and "unavailable" in c_res.error.lower()
        assert cpp_res.passed is False and cpp_res.compiled is False
        assert cpp_res.error is not None and "unavailable" in cpp_res.error.lower()

    @pytest.mark.skipif(not HAS_GCC, reason="gcc is not installed")
    def test_c_compile_and_run(self) -> None:
        code = '#include <stdio.h>\nint add(int a, int b) { printf("%d\\n", a + b); return a + b; }\n'
        res = verify_c(code, test_code="if (add(2, 3) != 5) return 1;", expected_stdout="5")
        assert res.passed is True
        assert res.compiled is True
        assert res.domain == "c"

    @pytest.mark.skipif(not HAS_GXX, reason="g++ is not installed")
    def test_cpp_compile_and_run(self) -> None:
        code = '#include <iostream>\nint add(int a, int b) { std::cout << (a + b) << "\\n"; return a + b; }\n'
        res = verify_cpp(code, test_code="if (add(2, 3) != 5) return 1;", expected_stdout="5")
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

    def test_rejects_dunder_import_and_whitespace_merge(self) -> None:
        unsafe_res = verify_math("__import__('os')", "0")
        assert unsafe_res.passed is False
        assert unsafe_res.error is not None and "unsafe" in unsafe_res.error.lower()

        same_unsafe = verify_math("__import__('os')", "__import__('os')")
        assert same_unsafe.passed is False

        ws_res = verify_math("1 2", "12")
        assert ws_res.passed is False


class TestDispatcher:
    def test_verify_sample_python_and_math(self) -> None:
        py_res = verify_sample("python", "print('ok')", test_code="assert True", expected_stdout="ok")
        assert py_res.passed is True
        math_res = verify_sample("math", r"\boxed{1/2}", ref="0.5")
        assert math_res.passed is True

    def test_verify_sample_unsupported_domain(self) -> None:
        res = verify_sample("fortran", "program main\nend program main")
        assert res.passed is False
        assert res.error is not None and "unsupported" in res.error.lower()
