"""Unit tests for non-oracle SWE-bench retrieval and SEARCH/REPLACE diff pipeline."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import __name__ as _scripts_pkg  # noqa: F401
import importlib.util


def _load_swebench_module():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "09_swebench_7b_predict.py")
    spec = importlib.util.spec_from_file_location("swebench_predict", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["swebench_predict"] = mod
    spec.loader.exec_module(mod)
    return mod


swe = _load_swebench_module()


class TestSweBenchTools(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="swe_test_")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _init_git_repo(self, files: dict[str, str]) -> str:
        repo = os.path.join(self.tmpdir, "repo")
        os.makedirs(repo, exist_ok=True)
        for rel, content in files.items():
            full = os.path.join(repo, rel)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as fh:
                fh.write(content)
        subprocess.run(["git", "-C", repo, "init", "-q"], check=True)
        subprocess.run(["git", "-C", repo, "config", "user.email", "test@example.com"], check=True)
        subprocess.run(["git", "-C", repo, "config", "user.name", "Tester"], check=True)
        subprocess.run(["git", "-C", repo, "add", "."], check=True)
        subprocess.run(["git", "-C", repo, "commit", "-q", "-m", "base"], check=True)
        return repo

    def test_bm25_ranks_target_source_ahead_of_tests(self) -> None:
        repo = self._init_git_repo(
            {
                "pkg/parser.py": "def parse_query(expr):\n    return expr.strip()\n",
                "pkg/other.py": "def helper():\n    return 42\n",
                "tests/test_parser.py": "from pkg.parser import parse_query\ndef test_parse_query():\n    assert parse_query('a') == 'a'\n",
            }
        )
        ranked, syms = swe.rank_files_bm25(repo, "Bug in `pkg/parser.py`: `parse_query` fails on empty input.", top_k=5)
        self.assertTrue(ranked)
        self.assertEqual(ranked[0][0], "pkg/parser.py")
        self.assertIn("parse_query", syms)

    def test_parse_search_replace_handles_markdown_and_delete(self) -> None:
        resp = (
            "**FILE: `pkg/mod.py`**\n"
            "```python\n"
            "<<<<<<< SEARCH\n"
            "def f(x):\n"
            "    return x + 1\n"
            "=======\n"
            "def f(x):\n"
            "    return x + 2\n"
            ">>>>>>> REPLACE\n"
            "```\n"
            "<<<<<<< SEARCH\n"
            "DEAD = 1\n"
            "=======\n"
            ">>>>>>> REPLACE\n"
        )
        blocks = swe.parse_search_replace_blocks(resp, default_files=[])
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0].file_path, "pkg/mod.py")
        self.assertEqual(blocks[1].file_path, "pkg/mod.py")
        self.assertEqual(blocks[1].replace, "")

    def test_apply_edits_produces_valid_git_diff_and_blocks_syntax_errors(self) -> None:
        repo = self._init_git_repo({"pkg/calc.py": "def add(a, b):\n    return a - b\n"})
        bad = [swe.EditBlock(file_path="pkg/calc.py", search="    return a - b", replace="    return a +")]
        ok_bad, msg_bad = swe.apply_edits_in_repo(repo, bad)
        self.assertFalse(ok_bad)
        self.assertIn("SyntaxError", msg_bad)

        good = [swe.EditBlock(file_path="pkg/calc.py", search="    return a - b", replace="    return a + b")]
        ok_good, msg_good = swe.apply_edits_in_repo(repo, good)
        self.assertTrue(ok_good, msg_good)
        diff = swe.run_git(repo, ["diff"])
        self.assertIn("diff --git a/pkg/calc.py b/pkg/calc.py", diff)
        self.assertIn("+    return a + b", diff)

    def test_ambiguous_or_empty_search_is_rejected(self) -> None:
        src = "x = 1\nx = 1\n"
        updated, err = swe.apply_edit_block(src, swe.EditBlock("a.py", "x = 1", "x = 2"))
        self.assertIsNone(updated)
        self.assertIn("Ambiguous", err)

        updated2, err2 = swe.apply_edit_block(src, swe.EditBlock("a.py", "   ", "x = 2"))
        self.assertIsNone(updated2)
        self.assertIn("Empty", err2)


if __name__ == "__main__":
    unittest.main()
