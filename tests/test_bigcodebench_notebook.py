"""Unit tests validating `notebooks/kaggle_1.5b_bigcodebench.ipynb` logic offline."""

import ast
import json
import os
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_PATH = os.path.join(ROOT_DIR, "notebooks", "kaggle_1.5b_bigcodebench.ipynb")


def _load_cell3_helpers() -> dict:
    with open(NB_PATH, "r", encoding="utf-8") as fh:
        nb = json.load(fh)

    code = "".join(nb["cells"][3]["source"])
    tree = ast.parse(code)
    # Keep imports, constants, and function definitions; skip top-level HF dataset call.
    kept = [
        node
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id.startswith("_") for t in node.targets)
        )
    ]
    mod = ast.Module(body=kept, type_ignores=[])
    ns: dict = {}
    exec(compile(mod, NB_PATH, "exec"), ns)
    return ns


class TestBigCodeBenchNotebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.helpers = _load_cell3_helpers()

    def test_notebook_schema_and_settings(self) -> None:
        with open(NB_PATH, "r", encoding="utf-8") as fh:
            nb = json.load(fh)
        self.assertGreaterEqual(len(nb["cells"]), 5)
        cell2 = "".join(nb["cells"][2]["source"])
        self.assertIn("MAX_NEW_TOKENS = 512", cell2)
        self.assertIn("Qwen/Qwen2.5-Coder-1.5B-Instruct", cell2)
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                src = "".join(ln for ln in cell["source"] if not ln.lstrip().startswith("!"))
                ast.parse(src)

    def test_prepare_solution_adds_missing_imports_and_handles_body_only(self) -> None:
        prepare = self.helpers["prepare_solution"]
        code_prompt = "import math\nfrom collections import Counter\n\ndef task_func(x):"
        comp1 = "```python\ndef task_func(x):\n    return math.sqrt(x)\n```"
        sol1, st1 = prepare(comp1, code_prompt, "task_func")
        self.assertEqual(st1, "ok_with_imports")
        self.assertIn("import math", sol1)
        self.assertIn("from collections import Counter", sol1)

        comp2 = "```python\n    return math.ceil(x)\n```"
        sol2, st2 = prepare(comp2, code_prompt, "task_func")
        self.assertEqual(st2, "ok_prepended_sig")
        self.assertIn("def task_func(x):", sol2)

    def test_canonical_builder_handles_unindented_body(self) -> None:
        build_canon = self.helpers["build_canonical_solution"]
        code = build_canon("def task_func(x):", "return x + 1")
        ast.parse(code)
        self.assertIn("    return x + 1", code)

    def test_subprocess_runner_pass_fail_exit_dep_and_timeout(self) -> None:
        run_test = self.helpers["run_unittest_subprocess"]
        test_code = (
            "import unittest\n"
            "class TestCases(unittest.TestCase):\n"
            "    def test_add(self):\n"
            "        self.assertEqual(task_func(2), 4)\n"
            "if __name__ == '__main__':\n"
            "    unittest.main()\n"
        )
        ok_res = run_test("def task_func(x):\n    return x * 2\n", test_code, timeout_s=5.0)
        self.assertEqual(ok_res["status"], "passed")

        bad_res = run_test("def task_func(x):\n    return x + 1\n", test_code, timeout_s=5.0)
        self.assertEqual(bad_res["status"], "assertion_error")

        exit_res = run_test("import sys\ndef task_func(x):\n    sys.exit(0)\n", test_code, timeout_s=5.0)
        self.assertNotEqual(exit_res["status"], "passed")

        dep_res = run_test("import definitely_nonexistent_pkg_xyz\ndef task_func(x):\n    return x\n", test_code, timeout_s=5.0)
        self.assertEqual(dep_res["status"], "missing_dep")

        to_res = run_test("import time\ndef task_func(x):\n    time.sleep(5)\n    return 4\n", test_code, timeout_s=0.4)
        self.assertEqual(to_res["status"], "timeout")


if __name__ == "__main__":
    unittest.main()
