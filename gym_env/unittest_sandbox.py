"""Subprocess unittest sandbox, quality gates, and decontamination for multi-library tasks."""

from __future__ import annotations

import ast
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable

from gym_env.extractor import extract_and_validate
from gym_env.rewards import _completion_to_text
from gym_env.sandbox import ExecutionResult

_SENTINEL = "__RL_UNITTEST_DONE__"
_TOKEN_RE = re.compile(r"[a-z0-9_]+")

_BLOCKED_CALLS = frozenset(
    {
        ("os", "_exit"),
        ("os", "fork"),
        ("os", "kill"),
        ("os", "system"),
        ("sys", "exit"),
    }
)
_BLOCKED_BARE = frozenset({"__import__", "exit", "quit"})


@dataclass(frozen=True)
class TaskCheckResult:
    """Outcome of canonical + mutation-kill verification on a candidate RL task."""

    ok: bool
    reason: str
    tests_run: int = 0
    error_msg: str | None = None


def check_unittest_safety(code: str) -> str | None:
    """Reject syntax errors and process-exit/kill cheat primitives while allowing stdlib/data libs."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg} (line {exc.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _BLOCKED_BARE:
                return f"Forbidden call: {node.func.id}()"
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                pair = (node.func.value.id, node.func.attr)
                if pair in _BLOCKED_CALLS:
                    return f"Forbidden call: {pair[0]}.{pair[1]}()"
    return None


def extract_code_prompt_imports(code_prompt: str) -> list[str]:
    """Extract top-level import statements from a header-only `code_prompt`."""
    for candidate in (code_prompt, code_prompt.rstrip() + "\n    pass"):
        try:
            tree = ast.parse(candidate)
            lines = candidate.splitlines()
            stmts: list[str] = []
            for node in tree.body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    stmt = "\n".join(lines[node.lineno - 1 : node.end_lineno]).strip()
                    if stmt:
                        stmts.append(stmt)
            return stmts
        except SyntaxError:
            continue
    return []


def prepare_unittest_solution(
    completion: str,
    code_prompt: str = "",
    entry_point: str = "task_func",
) -> tuple[str, str, bool]:
    """Extract code from an LLM completion and repair missing imports or signature if needed."""
    extracted = extract_and_validate(completion, entry_point=entry_point)
    if extracted.syntax_ok and extracted.has_entry_point:
        missing = [stmt for stmt in extract_code_prompt_imports(code_prompt) if stmt not in extracted.code]
        if missing:
            return "\n".join(missing) + "\n\n" + extracted.code, "ok_with_imports", extracted.had_code_block
        return extracted.code, "ok", extracted.had_code_block

    if code_prompt:
        candidates = (
            (extracted.code,)
            if extracted.syntax_ok
            else (extracted.code, textwrap.indent(extracted.code.lstrip("\r\n"), "    "))
        )
        for body in candidates:
            combined = code_prompt.rstrip() + "\n" + body
            check = extract_and_validate(combined, entry_point=entry_point)
            if check.syntax_ok and check.has_entry_point:
                return check.code, "ok_prepended_sig", extracted.had_code_block

    status = "syntax_error" if not extracted.syntax_ok else "missing_entry_point"
    return extracted.code, status, extracted.had_code_block


def build_instruct_chat_prompt(instruct_prompt: str) -> str:
    """Format an instruct task prompt consistently across eval, curation, and GRPO."""
    return (
        "Solve the following Python problem. Return a self-contained Python "
        "implementation inside a ```python ... ``` code block, preserving the exact "
        "function signature.\n\n"
        f"{instruct_prompt.strip()}"
    )


def build_canonical_code(code_prompt: str, canonical_solution: str) -> str:
    """Combine `code_prompt` header with `canonical_solution` body or standalone function."""
    if canonical_solution.lstrip().startswith(("def ", "import ", "from ")):
        try:
            ast.parse(canonical_solution)
            missing = [stmt for stmt in extract_code_prompt_imports(code_prompt) if stmt not in canonical_solution]
            return ("\n".join(missing) + "\n\n" + canonical_solution) if missing else canonical_solution
        except SyntaxError:
            pass

    joined = code_prompt.rstrip() + "\n" + canonical_solution
    try:
        ast.parse(joined)
        return joined
    except IndentationError:
        return code_prompt.rstrip() + "\n" + textwrap.indent(canonical_solution.lstrip("\r\n"), "    ")


def run_unittest_suite(
    code: str,
    test_code: str,
    timeout_s: float = 12.0,
) -> ExecutionResult:
    """Execute candidate Python code against a `unittest.TestCase` suite in a fresh temp dir."""
    safety = check_unittest_safety(code)
    if safety is not None:
        status = "syntax_error" if safety.startswith("SyntaxError:") else "blocked_cheat"
        return ExecutionResult(status=status, passed_count=0, total_count=1, error_msg=safety)

    runner = textwrap.dedent(
        f"""\
        import io
        import json
        import traceback
        import unittest

        _CODE = {json.dumps(code)}
        _TEST = {json.dumps(test_code)}
        _ns = {{"__name__": "bcb_eval"}}

        try:
            exec(compile(_CODE, "<solution>", "exec"), _ns)
            _pre_vals = dict(_ns)
            exec(compile(_TEST, "<test>", "exec"), _ns)
        except ModuleNotFoundError as exc:
            print(json.dumps({{"status": "missing_dep", "passed": 0, "total": 1, "error": str(exc)}}))
            print({json.dumps(_SENTINEL)})
            raise SystemExit(0)
        except Exception:
            print(json.dumps({{"status": "runtime_error", "passed": 0, "total": 1, "error": traceback.format_exc(limit=3)}}))
            print({json.dumps(_SENTINEL)})
            raise SystemExit(0)

        _suite = unittest.TestSuite()
        _loader = unittest.defaultTestLoader
        for _k, _v in list(_ns.items()):
            if (
                _v is not _pre_vals.get(_k)
                and isinstance(_v, type)
                and issubclass(_v, unittest.TestCase)
                and _v is not unittest.TestCase
            ):
                _suite.addTests(_loader.loadTestsFromTestCase(_v))

        if _suite.countTestCases() == 0:
            print(json.dumps({{"status": "runtime_error", "passed": 0, "total": 1, "error": "No unittest.TestCase found"}}))
            print({json.dumps(_SENTINEL)})
            raise SystemExit(0)

        _buf = io.StringIO()
        _res = unittest.TextTestRunner(stream=_buf, verbosity=0).run(_suite)
        _total = max(1, int(_res.testsRun))
        _failed = len(_res.failures) + len(_res.errors)
        _ok = _res.wasSuccessful() and _res.testsRun > 0
        _passed = _total if _ok else max(0, _total - _failed)
        _err = ""
        if not _ok:
            _msgs = [t[1] for t in (_res.failures + _res.errors)]
            _err = _msgs[0][-500:] if _msgs else "Test failed"

        if _ok:
            _status = "passed"
        elif "ModuleNotFoundError" in _err:
            _status = "missing_dep"
        elif _res.failures:
            _status = "assertion_error"
        else:
            _status = "runtime_error"

        print(json.dumps({{"status": _status, "passed": _passed, "total": _total, "error": _err}}))
        print({json.dumps(_SENTINEL)})
        """
    )

    with tempfile.TemporaryDirectory(prefix="rl_bcb_", ignore_cleanup_errors=True) as tmpdir:
        env = {
            **os.environ,
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": tmpdir,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        script_path = os.path.join(tmpdir, "run_tests.py")
        with open(script_path, "w", encoding="utf-8") as fh:
            fh.write(runner)

        proc = subprocess.Popen(
            [sys.executable, script_path],
            cwd=tmpdir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            return ExecutionResult(
                status="timeout",
                passed_count=0,
                total_count=1,
                error_msg=f"Execution timed out after {timeout_s:.1f}s",
            )

    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    if _SENTINEL not in lines:
        msg = (stderr or stdout or f"Process exited prematurely ({proc.returncode})").strip()
        return ExecutionResult(status="runtime_error", passed_count=0, total_count=1, error_msg=msg[-500:])
    idx = lines.index(_SENTINEL)
    if idx == 0:
        return ExecutionResult(status="runtime_error", passed_count=0, total_count=1, error_msg="Missing JSON summary")

    payload = json.loads(lines[idx - 1])
    return ExecutionResult(
        status=str(payload["status"]),
        passed_count=int(payload["passed"]),
        total_count=max(1, int(payload["total"])),
        error_msg=payload.get("error") or None,
    )


def verify_task_quality(
    code_prompt: str,
    canonical_solution: str,
    test_code: str,
    entry_point: str = "task_func",
    timeout_s: float = 12.0,
    min_tests: int = 2,
) -> TaskCheckResult:
    """Verify canonical passes 100% AND a trivial stub (`return None`) fails tests."""
    canon_code = build_canonical_code(code_prompt, canonical_solution)
    canon_res = run_unittest_suite(canon_code, test_code, timeout_s=timeout_s)
    if canon_res.status != "passed":
        return TaskCheckResult(
            ok=False,
            reason=f"canonical_{canon_res.status}",
            tests_run=canon_res.total_count,
            error_msg=canon_res.error_msg,
        )
    if canon_res.total_count < min_tests:
        return TaskCheckResult(
            ok=False,
            reason="too_few_tests",
            tests_run=canon_res.total_count,
            error_msg=f"Expected >= {min_tests} test methods, got {canon_res.total_count}",
        )

    stub_code = code_prompt.rstrip() + "\n    return None\n"
    try:
        ast.parse(stub_code)
    except SyntaxError:
        stub_code = f"def {entry_point}(*args, **kwargs):\n    return None\n"

    stub_res = run_unittest_suite(stub_code, test_code, timeout_s=timeout_s)
    if stub_res.status == "passed":
        return TaskCheckResult(
            ok=False,
            reason="weak_tests_stub_passed",
            tests_run=canon_res.total_count,
            error_msg="Dummy `return None` stub passed the test suite.",
        )
    return TaskCheckResult(ok=True, reason="ok", tests_run=canon_res.total_count)


def build_prompt_fingerprints(texts: list[str]) -> tuple[list[set[str]], set[tuple[str, ...]]]:
    """Build token sets and 7-grams from held-out eval prompts for decontamination."""
    token_sets: list[set[str]] = []
    seven_grams: set[tuple[str, ...]] = set()
    for text in texts:
        toks = _TOKEN_RE.findall(text.lower())
        if toks:
            token_sets.append(set(toks))
            if len(toks) >= 7:
                for i in range(len(toks) - 6):
                    seven_grams.add(tuple(toks[i : i + 7]))
    return token_sets, seven_grams


def is_prompt_contaminated(
    candidate_prompt: str,
    eval_token_sets: list[set[str]],
    eval_7grams: set[tuple[str, ...]],
    jaccard_threshold: float = 0.50,
) -> str | None:
    """Reject candidate tasks sharing a 7-gram or >= 0.50 Jaccard similarity with eval."""
    toks = _TOKEN_RE.findall(candidate_prompt.lower())
    if len(toks) >= 7:
        for i in range(len(toks) - 6):
            if tuple(toks[i : i + 7]) in eval_7grams:
                return "7gram_match"
    cand_set = set(toks)
    if len(cand_set) >= 12:
        for e_set in eval_token_sets:
            inter = len(cand_set & e_set)
            if inter / max(1, len(cand_set | e_set)) >= jaccard_threshold:
                return "jaccard_match"
    return None


def make_unittest_trl_reward_func(
    mode: str = "binary",
    timeout_s: float = 12.0,
    max_workers: int = 4,
) -> Callable[..., list[float]]:
    """Build a TRL `GRPOTrainer`-compatible reward function for BigCodeBench-style `unittest` tasks."""
    if mode not in ("binary", "shaped"):
        raise ValueError(f"Unsupported reward mode: {mode}")

    def _score_one(item: tuple[Any, str, str, str]) -> tuple[float, str]:
        comp, t_code, c_prompt, ep = item
        text = _completion_to_text(comp)
        code, prep_status, had_block = prepare_unittest_solution(
            text,
            code_prompt=c_prompt,
            entry_point=ep,
        )
        if prep_status in ("syntax_error", "missing_entry_point"):
            r = 0.05 if (mode == "shaped" and prep_status == "missing_entry_point" and had_block) else 0.0
            return r, prep_status

        exec_res = run_unittest_suite(code, t_code, timeout_s=timeout_s)
        if exec_res.status == "blocked_cheat":
            return 0.0, "blocked_cheat"
        if mode == "binary":
            return (1.0 if exec_res.status == "passed" else 0.0), exec_res.status

        r = 0.10 + (0.05 if had_block else 0.0)
        r += 0.65 * (exec_res.passed_count / max(1, exec_res.total_count))
        if exec_res.status == "passed":
            r += 0.20
        return round(r, 6), exec_res.status

    def unittest_gym_reward(
        completions: list[Any],
        test: list[str],
        code_prompt: list[str] | None = None,
        entry_point: list[str] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        n = len(completions)
        cp_list = code_prompt if code_prompt is not None else [""] * n
        ep_list = entry_point if entry_point is not None else ["task_func"] * n
        log_metric = kwargs.get("log_metric")

        items = list(zip(completions, test, cp_list, ep_list))
        if max_workers > 1 and n > 1:
            with ThreadPoolExecutor(max_workers=min(max_workers, n)) as pool:
                scored = list(pool.map(_score_one, items))
        else:
            scored = [_score_one(it) for it in items]

        rewards = [r for r, _ in scored]
        statuses = [st for _, st in scored]

        if callable(log_metric) and n > 0:
            log_metric("gym/exact_pass_rate", sum(s == "passed" for s in statuses) / n)
            log_metric("gym/syntax_error_rate", sum(s == "syntax_error" for s in statuses) / n)
            log_metric("gym/timeout_rate", sum(s == "timeout" for s in statuses) / n)
            log_metric("gym/blocked_cheat_rate", sum(s == "blocked_cheat" for s in statuses) / n)

        return rewards

    unittest_gym_reward.__name__ = f"unittest_gym_{mode}"
    return unittest_gym_reward
