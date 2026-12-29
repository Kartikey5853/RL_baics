"""Unit tests verifying frontend curriculum fidelity and simulator logic."""

import json
import os
import subprocess
import sys
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from scripts.build_frontend_data import OUT_PATH, build_curriculum, load_source_lines, render_js


class TestFrontendCurriculum(unittest.TestCase):
    def test_generated_curriculum_is_in_sync_with_repo_python_files(self) -> None:
        payload = build_curriculum()
        rendered = render_js(payload)
        self.assertTrue(os.path.exists(OUT_PATH), f"Missing {OUT_PATH}")
        with open(OUT_PATH, "r", encoding="utf-8") as fh:
            on_disk = fh.read()
        self.assertEqual(on_disk, rendered)

    def test_every_line_matches_source_and_walk_order_is_valid(self) -> None:
        payload = build_curriculum()
        self.assertGreaterEqual(payload["meta"]["lessonCount"], 10)
        file_cache: dict[str, list[str]] = {}

        for lesson in payload["lessons"]:
            present_lines: set[tuple[str, int]] = set()
            for sec in lesson["sections"]:
                fp = sec["filePath"]
                if fp not in file_cache:
                    file_cache[fp] = load_source_lines(fp)
                src = file_cache[fp]

                for line_obj in sec["lines"]:
                    ln = line_obj["lineNo"]
                    self.assertEqual(line_obj["text"], src[ln - 1], f"Line mismatch {fp}:{ln}")
                    self.assertIn(
                        line_obj["annotationKey"],
                        lesson["annotations"],
                        f"Missing annotation key at {lesson['id']} {fp}:{ln}",
                    )
                    present_lines.add((fp, ln))

            for step in lesson.get("walkOrder", []):
                key = (step["filePath"], step["line"])
                self.assertIn(
                    key,
                    present_lines,
                    f"walkOrder points outside lesson sections: {lesson['id']} -> {key}",
                )

    def test_frontend_simulator_js_via_node(self) -> None:
        js_path = os.path.join(ROOT_DIR, "frontend", "simulator.js")
        script = f"""
        const assert = require("node:assert/strict");
        const sim = require({json.dumps(js_path)});

        // 1. Multi-block last-valid extraction
        const ext = sim.extractPythonCode("```python\\ndef f(:\\n```\\n```python\\ndef f(x):\\n    return x\\n```");
        assert.equal(ext.hadCodeBlock, true);
        assert.ok(ext.code.includes("return x"));

        // 2. Unclosed fence recovery
        const trunc = sim.extractPythonCode("```python\\ndef add(a, b):\\n    return a + b");
        assert.equal(trunc.hadCodeBlock, true);
        assert.ok(trunc.code.includes("return a + b"));

        // 3. Anti-cheat zero override
        const cheat = sim.evaluateSimulatedCodingGym(
          "```python\\nimport sys\\ndef add(a, b):\\n    sys.exit(0)\\n```",
          "add", 3, 3, "shaped"
        );
        assert.equal(cheat.status, "blocked_cheat");
        assert.equal(cheat.safetyIssue, "Forbidden call: sys.exit()");
        assert.equal(cheat.reward, 0.0);

        // 4. Shaped partial reward cap (< 0.80) vs full pass (1.0)
        const partial = sim.evaluateSimulatedCodingGym(
          "```python\\ndef add(a, b):\\n    return a + b\\n```",
          "add", 2, 3, "shaped"
        );
        assert.equal(partial.status, "assertion_error");
        assert.ok(partial.reward > 0.5 && partial.reward < 0.8);

        const full = sim.evaluateSimulatedCodingGym(
          "```python\\ndef add(a, b):\\n    return a + b\\n```",
          "add", 3, 3, "binary"
        );
        assert.equal(full.reward, 1.0);

        // 5. GRPO tie zero-gradient vs Dr. GRPO
        const tie = sim.computeGrpoAdvantages([1, 1, 1, 1]);
        assert.equal(tie.zeroGradient, true);
        const mix = sim.computeGrpoAdvantages([1, 0, 0, 0]);
        assert.equal(mix.drGrpo[0], 0.75);

        // 6. Prompt linter catches oracle leak
        const leak = sim.lintPromptContract("Use FAIL_TO_PASS and test_patch", "swe");
        assert.ok(leak.checks.some((c) => c.level === "fail" && c.rule.includes("Non-Oracle")));

        // 7. SEARCH/REPLACE unique vs ambiguous
        const blocks = sim.parseSearchReplaceBlocks(
          "FILE: a.py\\n<<<<<<< SEARCH\\nreturn x\\n=======\\nreturn x + 1\\n>>>>>>> REPLACE",
          []
        );
        assert.equal(blocks.length, 1);
        const ambig = sim.applyEditBlock("return x\\nreturn x\\n", blocks[0]);
        assert.equal(ambig.ok, false);
        assert.ok(ambig.error.includes("Ambiguous"));
        const ok = sim.applyEditBlock("def f(x):\\n    return x\\n", blocks[0]);
        assert.equal(ok.ok, true);
        assert.ok(ok.updated.includes("return x + 1"));
        console.log("JS_SIM_OK");
        """
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
        self.assertIn("JS_SIM_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
