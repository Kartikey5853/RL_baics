"""Isolated subprocess sandbox for running untrusted LLM-generated Python code."""

import ast
import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass

# Modules that have no place in self-contained coding exercises and risk host escape.
FORBIDDEN_MODULES = frozenset(
    {
        "ctypes",
        "fcntl",
        "http",
        "multiprocessing",
        "pickle",
        "pty",
        "requests",
        "shutil",
        "socket",
        "subprocess",
        "urllib",
        "webbrowser",
    }
)

# Calls commonly abused for RL reward hacking (e.g., exiting early with code 0) or host mutation.
FORBIDDEN_QUALIFIED_CALLS = frozenset(
    {
        ("os", "_exit"),
        ("os", "fork"),
        ("os", "kill"),
        ("os", "popen"),
        ("os", "remove"),
        ("os", "rmdir"),
        ("os", "system"),
        ("os", "unlink"),
        ("sys", "exit"),
    }
)
FORBIDDEN_BARE_CALLS = frozenset({"__import__", "exit", "quit"})

# Unique marker printed only when our runner loop completes normally.
# Prevents sys.exit(0) / os._exit(0) tricks from masquerading as passing tests.
_SENTINEL = "__RL_GYM_VERIFIER_DONE__"


@dataclass(frozen=True)
class ExecutionResult:
    """Structured outcome from executing candidate code against unit tests."""

    status: str  # passed | assertion_error | runtime_error | timeout | syntax_error | missing_entry_point | blocked_cheat
    passed_count: int
    total_count: int
    error_msg: str | None = None


def check_code_safety(code: str) -> str | None:
    """Run static AST inspection to reject dangerous primitives and exit-cheat attempts."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg} (line {exc.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in FORBIDDEN_MODULES:
                    return f"Forbidden import: {root_mod}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_mod = node.module.split(".")[0]
            if root_mod in FORBIDDEN_MODULES:
                return f"Forbidden import: {root_mod}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_BARE_CALLS:
                return f"Forbidden call: {node.func.id}()"
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                pair = (node.func.value.id, node.func.attr)
                if pair in FORBIDDEN_QUALIFIED_CALLS:
                    return f"Forbidden call: {pair[0]}.{pair[1]}()"
    return None


def extract_test_function_names(test_suite: str) -> list[str]:
    """Return top-level `def test_*()` function names in definition order."""
    tree = ast.parse(test_suite)
    return [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    ]


def _build_assert_runner_script(code: str, test_cases: list[str], max_mem_mb: int) -> str:
    """Construct a runner script for list-of-assert tests (MBPP / HumanEval style)."""
    mem_bytes = max_mem_mb * 1024 * 1024
    tests_json = json.dumps(test_cases)
    code_json = json.dumps(code)
    return textwrap.dedent(
        f"""\
        import json
        import resource
        import traceback

        try:
            resource.setrlimit(resource.RLIMIT_AS, ({mem_bytes}, {mem_bytes}))
        except (ValueError, OSError):
            pass

        _CODE = {code_json}
        _TESTS = {tests_json}

        _ns = {{"__name__": "__main__"}}
        try:
            exec(compile(_CODE, "<candidate>", "exec"), _ns)
        except Exception:
            print(json.dumps({{
                "stage": "compile_exec",
                "passed": 0,
                "total": len(_TESTS),
                "error_type": "runtime_error",
                "error_msg": traceback.format_exc(limit=3),
            }}))
            print("{_SENTINEL}")
            raise SystemExit(0)

        passed = 0
        first_error_type = None
        first_error_msg = None

        for idx, stmt in enumerate(_TESTS):
            try:
                exec(compile(stmt, f"<test_{{idx}}>", "exec"), _ns)
                passed += 1
            except AssertionError as exc:
                if first_error_type is None:
                    first_error_type = "assertion_error"
                    first_error_msg = f"Failed test {{idx}}: {{stmt}} ({{exc}})"
            except Exception:
                if first_error_type is None:
                    first_error_type = "runtime_error"
                    first_error_msg = f"Test {{idx}} raised: " + traceback.format_exc(limit=3)

        print(json.dumps({{
            "stage": "tests",
            "passed": passed,
            "total": len(_TESTS),
            "error_type": first_error_type,
            "error_msg": first_error_msg,
        }}))
        print("{_SENTINEL}")
        """
    )


def _build_suite_runner_script(test_suite: str, test_names: list[str], max_mem_mb: int) -> str:
    """Construct a runner script for `def test_*()` test modules (KodCode style).

    Writes candidate code as `solution.py`, adds tmpdir to sys.path (since `python -I`
    isolates sys.path), preloads symbols for direct-call suites, and runs each `test_*`.
    """
    mem_bytes = max_mem_mb * 1024 * 1024
    suite_json = json.dumps(test_suite)
    names_json = json.dumps(test_names)
    total_count = max(1, len(test_names))
    return textwrap.dedent(
        f"""\
        import json
        import os
        import resource
        import sys
        import traceback

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

        try:
            resource.setrlimit(resource.RLIMIT_AS, ({mem_bytes}, {mem_bytes}))
        except (ValueError, OSError):
            pass

        _SUITE = {suite_json}
        _TEST_NAMES = {names_json}
        _TOTAL = {total_count}

        try:
            import solution
        except Exception:
            print(json.dumps({{
                "stage": "import_solution",
                "passed": 0,
                "total": _TOTAL,
                "error_type": "runtime_error",
                "error_msg": traceback.format_exc(limit=3),
            }}))
            print("{_SENTINEL}")
            raise SystemExit(0)

        _ns = {{"__name__": "__main__"}}
        for _k, _v in vars(solution).items():
            if not _k.startswith("__"):
                _ns[_k] = _v

        try:
            exec(compile(_SUITE, "<test_suite>", "exec"), _ns)
        except AssertionError as exc:
            print(json.dumps({{
                "stage": "suite_exec",
                "passed": 0,
                "total": _TOTAL,
                "error_type": "assertion_error",
                "error_msg": f"Suite assertion failed: {{exc}}",
            }}))
            print("{_SENTINEL}")
            raise SystemExit(0)
        except Exception:
            print(json.dumps({{
                "stage": "suite_exec",
                "passed": 0,
                "total": _TOTAL,
                "error_type": "runtime_error",
                "error_msg": traceback.format_exc(limit=3),
            }}))
            print("{_SENTINEL}")
            raise SystemExit(0)

        if not _TEST_NAMES:
            print(json.dumps({{
                "stage": "tests",
                "passed": 1,
                "total": 1,
                "error_type": None,
                "error_msg": None,
            }}))
            print("{_SENTINEL}")
            raise SystemExit(0)

        passed = 0
        first_error_type = None
        first_error_msg = None

        for fn_name in _TEST_NAMES:
            try:
                _ns[fn_name]()
                passed += 1
            except AssertionError as exc:
                if first_error_type is None:
                    first_error_type = "assertion_error"
                    first_error_msg = f"Failed {{fn_name}}(): {{exc}}"
            except Exception:
                if first_error_type is None:
                    first_error_type = "runtime_error"
                    first_error_msg = f"{{fn_name}}() raised: " + traceback.format_exc(limit=3)

        print(json.dumps({{
            "stage": "tests",
            "passed": passed,
            "total": _TOTAL,
            "error_type": first_error_type,
            "error_msg": first_error_msg,
        }}))
        print("{_SENTINEL}")
        """
    )


def _execute_in_sandbox(
    code: str,
    runner_src: str,
    total: int,
    timeout_s: float,
    extra_files: dict[str, str] | None = None,
) -> ExecutionResult:
    """Run static safety check + isolated subprocess execution with process-group timeout."""
    safety_issue = check_code_safety(code)
    if safety_issue is not None:
        status = "syntax_error" if safety_issue.startswith("SyntaxError:") else "blocked_cheat"
        return ExecutionResult(
            status=status,
            passed_count=0,
            total_count=total,
            error_msg=safety_issue,
        )

    with tempfile.TemporaryDirectory(prefix="rl_gym_") as tmpdir:
        if extra_files:
            for rel_name, content in extra_files.items():
                with open(os.path.join(tmpdir, rel_name), "w", encoding="utf-8") as fh:
                    fh.write(content)

        runner_path = os.path.join(tmpdir, "run_tests.py")
        with open(runner_path, "w", encoding="utf-8") as fh:
            fh.write(runner_src)

        proc = subprocess.Popen(
            [sys.executable, "-I", runner_path],
            cwd=tmpdir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            # Kill the entire process group so spawned child processes cannot linger.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            return ExecutionResult(
                status="timeout",
                passed_count=0,
                total_count=total,
                error_msg=f"Execution timed out after {timeout_s:.1f}s",
            )

    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if _SENTINEL not in lines:
        err = stderr.strip() or stdout.strip() or f"Process exited prematurely (code {proc.returncode})"
        return ExecutionResult(
            status="runtime_error",
            passed_count=0,
            total_count=total,
            error_msg=err[:500],
        )

    sentinel_idx = lines.index(_SENTINEL)
    if sentinel_idx == 0:
        return ExecutionResult(
            status="runtime_error",
            passed_count=0,
            total_count=total,
            error_msg="Missing JSON summary before sentinel",
        )

    try:
        payload = json.loads(lines[sentinel_idx - 1])
    except json.JSONDecodeError as exc:
        return ExecutionResult(
            status="runtime_error",
            passed_count=0,
            total_count=total,
            error_msg=f"Malformed verifier output: {exc}",
        )

    passed = int(payload.get("passed", 0))
    if passed == total and payload.get("error_type") is None:
        return ExecutionResult(status="passed", passed_count=passed, total_count=total)

    return ExecutionResult(
        status=payload.get("error_type") or "assertion_error",
        passed_count=passed,
        total_count=total,
        error_msg=(payload.get("error_msg") or "")[:500] or None,
    )


def run_python_tests(
    code: str,
    test_cases: list[str],
    timeout_s: float = 2.0,
    max_mem_mb: int = 512,
) -> ExecutionResult:
    """Execute candidate Python code against a list of assert statements."""
    total = len(test_cases)
    if total == 0:
        raise ValueError("test_cases must be non-empty")

    runner_src = _build_assert_runner_script(code, test_cases, max_mem_mb=max_mem_mb)
    return _execute_in_sandbox(code, runner_src, total=total, timeout_s=timeout_s)


def run_python_test_suite(
    code: str,
    test_suite: str,
    timeout_s: float = 2.0,
    max_mem_mb: int = 512,
) -> ExecutionResult:
    """Execute candidate Python code (as `solution.py`) against a `def test_*()` suite."""
    if not test_suite or not test_suite.strip():
        raise ValueError("test_suite must be non-empty")

    try:
        test_names = extract_test_function_names(test_suite)
    except SyntaxError as exc:
        return ExecutionResult(
            status="runtime_error",
            passed_count=0,
            total_count=1,
            error_msg=f"Invalid test suite syntax: {exc.msg}",
        )

    total = max(1, len(test_names))
    runner_src = _build_suite_runner_script(test_suite, test_names, max_mem_mb=max_mem_mb)
    return _execute_in_sandbox(
        code,
        runner_src,
        total=total,
        timeout_s=timeout_s,
        extra_files={"solution.py": code},
    )
