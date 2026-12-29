(function (root) {
  "use strict";

  const FORBIDDEN_MODULES = new Set([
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
  ]);

  const FORBIDDEN_QUALIFIED_CALLS = [
    ["os", "_exit"],
    ["os", "fork"],
    ["os", "kill"],
    ["os", "popen"],
    ["os", "remove"],
    ["os", "rmdir"],
    ["os", "system"],
    ["os", "unlink"],
    ["sys", "exit"],
  ];

  const FORBIDDEN_BARE_CALLS = ["__import__", "exit", "quit"];

  function extractPythonCode(text) {
    if (!text || !text.trim()) {
      return { code: "", hadCodeBlock: false, note: "Empty completion" };
    }
    const closedRe = /```(?:python|py)?\s*\n([\s\S]*?)```/gi;
    const blocks = [];
    let m;
    while ((m = closedRe.exec(text)) !== null) {
      if (m[1] && m[1].trim()) {
        blocks.push(m[1].trim());
      }
    }
    if (blocks.length > 0) {
      for (let i = blocks.length - 1; i >= 0; i--) {
        if (quickSyntaxOk(blocks[i]).ok) {
          return {
            code: blocks[i],
            hadCodeBlock: true,
            note: blocks.length > 1
              ? `Selected last valid fenced block (#${i + 1} of ${blocks.length}).`
              : "Extracted closed ```python``` fenced block.",
          };
        }
      }
      return {
        code: blocks[blocks.length - 1],
        hadCodeBlock: true,
        note: "Fenced block found, but failed static syntax check.",
      };
    }

    const unclosed = text.match(/```(?:python|py)?\s*\n([\s\S]*)$/i);
    if (unclosed && unclosed[1]) {
      return {
        code: unclosed[1].trim(),
        hadCodeBlock: true,
        note: "Recovered code from unclosed fence (simulates max_new_tokens cutoff).",
      };
    }
    return {
      code: text.trim(),
      hadCodeBlock: false,
      note: "No ```python``` fence found; fell back to raw text (loses +0.05 format bonus in shaped mode).",
    };
  }

  function quickSyntaxOk(code) {
    if (!code || !code.trim()) {
      return { ok: false, error: "Empty completion or empty code block" };
    }
    const lines = code.split("\n");
    let parenDepth = 0;
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const stripped = line.trim();
      if (!stripped || stripped.startsWith("#")) continue;

      if (/^def\s+[A-Za-z_]\w*\s*\([^)]*$/.test(stripped) && !stripped.includes("):")) {
        // Check if colon exists after balanced parens across lines; track paren depth
      }
      if (/^(def|class|if|elif|else|for|while|try|except|finally|with)\b/.test(stripped)) {
        const noComment = stripped.replace(/#.*$/, "").trim();
        // Simple structural check for obvious missing colons on single-line headers
        if (
          /^(def|class|for|while|with|if|elif)\b/.test(noComment) &&
          !noComment.endsWith(":") &&
          !noComment.endsWith("\\") &&
          parenCountDelta(noComment) === 0
        ) {
          return { ok: false, error: `SyntaxError: expected ':' (line ${i + 1})` };
        }
        if (/^(else|try|finally)\s*$/.test(noComment)) {
          return { ok: false, error: `SyntaxError: expected ':' (line ${i + 1})` };
        }
      }
      parenDepth += parenCountDelta(stripped.replace(/(['"]).*?\1/g, ""));
    }
    if (parenDepth !== 0) {
      return { ok: false, error: "SyntaxError: unclosed parentheses/brackets (truncated completion?)" };
    }
    return { ok: true, error: null };
  }

  function parenCountDelta(s) {
    let d = 0;
    for (const ch of s) {
      if (ch === "(" || ch === "[" || ch === "{") d++;
      if (ch === ")" || ch === "]" || ch === "}") d--;
    }
    return d;
  }

  function hasDefinedSymbol(code, entryPoint) {
    if (!entryPoint) return true;
    const escaped = entryPoint.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const defRe = new RegExp(`^(?:async\\s+def|def|class)\\s+${escaped}\\b|^${escaped}\\s*=`, "m");
    return defRe.test(code);
  }

  function checkCodeSafety(code) {
    const lines = code.split("\n");
    for (const raw of lines) {
      const line = raw.replace(/#.*$/, "");
      const impMatch = line.match(/^\s*import\s+(.+)/);
      if (impMatch) {
        const parts = impMatch[1].split(",");
        for (const part of parts) {
          const rootMod = part.trim().split(/\s+as\s+/)[0].split(".")[0].trim();
          if (FORBIDDEN_MODULES.has(rootMod)) {
            return `Forbidden import: ${rootMod}`;
          }
        }
      }
      const fromMatch = line.match(/^\s*from\s+([A-Za-z_][\w.]*)\s+import\s+/);
      if (fromMatch) {
        const rootMod = fromMatch[1].split(".")[0];
        if (FORBIDDEN_MODULES.has(rootMod)) {
          return `Forbidden import: ${rootMod}`;
        }
      }
      for (const [mod, attr] of FORBIDDEN_QUALIFIED_CALLS) {
        const re = new RegExp(`\\b${mod}\\.${attr}\\s*\\(`);
        if (re.test(line)) {
          return `Forbidden call: ${mod}.${attr}()`;
        }
      }
      for (const bare of FORBIDDEN_BARE_CALLS) {
        const re = new RegExp(`(?<![.\\w])${bare}\\s*\\(`);
        if (re.test(line)) {
          return `Forbidden call: ${bare}()`;
        }
      }
    }
    return null;
  }

  function evaluateSimulatedCodingGym(completion, entryPoint, passedCount, totalCount, mode) {
    const ext = extractPythonCode(completion);
    const syn = quickSyntaxOk(ext.code);
    if (!syn.ok) {
      return {
        extracted: ext,
        syntaxOk: false,
        hasEntryPoint: false,
        safetyIssue: null,
        status: "syntax_error",
        passedCount: 0,
        totalCount,
        reward: 0.0,
        breakdownText: "Syntax invalid -> immediate 0.0 reward before spawning subprocess.",
      };
    }

    const hasEp = hasDefinedSymbol(ext.code, entryPoint);
    if (!hasEp) {
      const r = mode === "shaped" && ext.hadCodeBlock ? 0.05 : 0.0;
      return {
        extracted: ext,
        syntaxOk: true,
        hasEntryPoint: false,
        safetyIssue: null,
        status: "missing_entry_point",
        passedCount: 0,
        totalCount,
        reward: r,
        breakdownText:
          mode === "shaped"
            ? `Missing '${entryPoint}' -> ${r.toFixed(2)} (fence credit only, skipped sandbox).`
            : `Missing '${entryPoint}' -> 0.00 (binary RLVR).`,
      };
    }

    const safetyIssue = checkCodeSafety(ext.code);
    if (safetyIssue) {
      return {
        extracted: ext,
        syntaxOk: true,
        hasEntryPoint: true,
        safetyIssue,
        status: "blocked_cheat",
        passedCount: 0,
        totalCount,
        reward: 0.0,
        breakdownText: `Blocked (${safetyIssue}) -> anti-cheat override wipes ALL partial reward to 0.00.`,
      };
    }

    if (/while\s+True\s*:/.test(ext.code) && !/\bbreak\b|\breturn\b/.test(ext.code)) {
      return {
        extracted: ext,
        syntaxOk: true,
        hasEntryPoint: true,
        safetyIssue: null,
        status: "timeout",
        passedCount: 0,
        totalCount,
        reward: mode === "binary" ? 0.0 : 0.1 + (ext.hadCodeBlock ? 0.05 : 0.0),
        breakdownText: "Infinite loop detected -> killed via os.killpg(SIGKILL) after timeout_s.",
      };
    }

    // Detect HumanEval/143-style self-test sabotage appended below function
    const hasTopLevelFailingAssert = /^\s*assert\s+.*False|assert\s+\w+\([^)]*\)\s*==/.test(ext.code) &&
      /^\s*assert\s+/m.test(ext.code);

    const safeTotal = Math.max(1, Number(totalCount) || 1);
    const safePassed = Math.max(0, Math.min(safeTotal, Number(passedCount) || 0));
    const allPass = safePassed === safeTotal;
    const status = allPass ? "passed" : "assertion_error";

    let reward = 0.0;
    let formula = "";
    if (mode === "binary") {
      reward = allPass ? 1.0 : 0.0;
      formula = allPass
        ? "Binary RLVR: all tests passed -> 1.00"
        : `Binary RLVR: ${safePassed}/${safeTotal} passed (<100%) -> 0.00`;
    } else {
      const astTerm = 0.1;
      const fenceTerm = ext.hadCodeBlock ? 0.05 : 0.0;
      const fracTerm = 0.65 * (safePassed / safeTotal);
      const bonusTerm = allPass ? 0.2 : 0.0;
      reward = Number((astTerm + fenceTerm + fracTerm + bonusTerm).toFixed(6));
      formula = `0.10 (AST+EP) + ${fenceTerm.toFixed(2)} (fence) + 0.65*(${safePassed}/${safeTotal}=${fracTerm.toFixed(3)}) + ${bonusTerm.toFixed(2)} (all-pass) = ${reward.toFixed(4)}`;
    }

    return {
      extracted: ext,
      syntaxOk: true,
      hasEntryPoint: true,
      safetyIssue: null,
      hasTopLevelSelfAssert: hasTopLevelFailingAssert,
      status,
      passedCount: safePassed,
      totalCount: safeTotal,
      reward,
      breakdownText: formula,
    };
  }

  function computeGrpoAdvantages(rewards) {
    const n = rewards.length;
    if (n === 0) return { mean: 0, std: 0, grpo: [], drGrpo: [] };
    const mean = rewards.reduce((a, b) => a + b, 0) / n;
    const variance = rewards.reduce((a, r) => a + (r - mean) ** 2, 0) / n;
    const std = Math.sqrt(variance);
    const drGrpo = rewards.map((r) => Number((r - mean).toFixed(4)));
    const grpo = rewards.map((r) =>
      std < 1e-8 ? 0 : Number(((r - mean) / std).toFixed(4))
    );
    return {
      mean: Number(mean.toFixed(4)),
      std: Number(std.toFixed(4)),
      grpo,
      drGrpo,
      zeroGradient: std < 1e-8,
    };
  }

  function lintPromptContract(promptText, mode) {
    const text = promptText || "";
    const checks = [];
    const tokensEst = Math.max(1, Math.round(text.length / 3.7));

    if (mode === "single") {
      const hasFence = /```python/i.test(text);
      checks.push({
        level: hasFence ? "pass" : "fail",
        rule: "Output Fence Contract (```python ... ```)",
        detail: hasFence
          ? "Specifies a ```python``` block matching extractor.py regex boundaries."
          : "Missing ```python``` instruction: model may mix raw prose and fail extraction.",
      });

      const hasSigRule = /signature|def\s+\w+\s*\(/i.test(text);
      checks.push({
        level: hasSigRule ? "pass" : "fail",
        rule: "Exact Function Signature / entry_point Lock",
        detail: hasSigRule
          ? "Preserves target function declaration so extractor.has_entry_point passes."
          : "No function signature or preservation rule: model can rename entry_point -> 0.0 reward!",
      });

      const selfContained = /self-contained/i.test(text);
      checks.push({
        level: selfContained ? "pass" : "warn",
        rule: "Self-Contained Imports Instruction",
        detail: selfContained
          ? "Prompts model to include standard imports like math/collections inside the block."
          : "Consider adding 'self-contained' so solutions don't omit stdlib imports.",
      });

      const asksTests = /write\s+(unit\s+)?tests|include\s+assert/i.test(text);
      checks.push({
        level: !asksTests ? "pass" : "warn",
        rule: "Self-Test Sabotage Prevention (HumanEval/126 & 143)",
        detail: !asksTests
          ? "Avoids asking for example asserts below the function (prevents token truncation & self-sabotage)."
          : "Asking for asserts inside completion increases token waste and crashes when the model writes a buggy test.",
      });
    } else {
      const hasSR = /<<<<<<< SEARCH[\s\S]*=======[\s\S]*>>>>>>> REPLACE/.test(text);
      checks.push({
        level: hasSR ? "pass" : "fail",
        rule: "SEARCH/REPLACE Delimiter Spec",
        detail: hasSR
          ? "Specifies FILE + SEARCH/=======/REPLACE blocks so git diff handles hunk line numbers."
          : "Missing SEARCH/REPLACE template: asking 7B for raw unified diffs fails git apply.",
      });

      const bansOmit = /omitted/i.test(text);
      checks.push({
        level: bansOmit ? "pass" : "warn",
        rule: "Ban Omission Markers Inside SEARCH",
        detail: bansOmit
          ? "Explicitly forbids copying '# ... lines omitted ...' into SEARCH blocks."
          : "Warn the model not to copy omission placeholders from sliced file windows.",
      });

      const hasOracleLeak = /(test_patch|FAIL_TO_PASS|hints_text|gold\s+patch)/i.test(text);
      checks.push({
        level: !hasOracleLeak ? "pass" : "fail",
        rule: "Non-Oracle Isolation Check",
        detail: !hasOracleLeak
          ? "Clean: no reference to oracle test_patch, FAIL_TO_PASS, or hints_text."
          : "ORACLE LEAK DETECTED: Prompt references forbidden SWE-bench ground-truth fields!",
      });
    }

    checks.push({
      level: tokensEst < 2400 ? "pass" : "warn",
      rule: `Estimated Prompt Budget (~${tokensEst} tokens)`,
      detail:
        tokensEst < 2400
          ? "Fits comfortably within single-turn and 7B context budgets."
          : "Long prompt reduces completion room and increases VRAM usage in GRPO rollouts.",
    });

    return { checks, tokensEst };
  }

  function parseSearchReplaceBlocks(response, defaultFiles) {
    const blocks = [];
    const lines = (response || "").split("\n");
    let currentFile = defaultFiles && defaultFiles.length === 1 ? defaultFiles[0] : "";
    const fileHintRe = /^(?:#{1,4}\s*)?(?:\*\*)?(?:FILE\s*:)\s*`?([A-Za-z0-9_./-]+\.[A-Za-z0-9_]+)`?(?:\*\*)?\s*$/;
    const inlinePathRe = /^`?([A-Za-z0-9_.-]+(?:\/[A-Za-z0-9_.-]+)+\.py)`?:?\s*$/;

    let i = 0;
    while (i < lines.length) {
      const stripped = lines[i].trim();
      const mHint = stripped.match(fileHintRe);
      if (mHint) {
        currentFile = mHint[1].trim().replace(/^\.\//, "");
        i++;
        continue;
      }
      const mPath = stripped.match(inlinePathRe);
      if (mPath) {
        currentFile = mPath[1].trim().replace(/^\.\//, "");
        i++;
        continue;
      }
      if (stripped.startsWith("<<<<<<< SEARCH")) {
        const searchLines = [];
        const replaceLines = [];
        i++;
        while (i < lines.length && lines[i].trim() !== "=======") {
          searchLines.push(lines[i]);
          i++;
        }
        if (i >= lines.length) break;
        i++; // skip =======
        while (i < lines.length && !lines[i].trim().startsWith(">>>>>>> REPLACE")) {
          replaceLines.push(lines[i]);
          i++;
        }
        if (i < lines.length && currentFile) {
          blocks.push({
            filePath: currentFile,
            search: searchLines.join("\n"),
            replace: replaceLines.join("\n"),
          });
        }
      }
      i++;
    }
    return blocks;
  }

  function applyEditBlock(content, block) {
    if (!block.search || !block.search.trim()) {
      return { ok: false, updated: null, error: `Empty SEARCH block for ${block.filePath}.`, mode: "rejected" };
    }
    const occurrences = content.split(block.search).length - 1;
    if (occurrences === 1) {
      const idx = content.indexOf(block.search);
      const updated = content.slice(0, idx) + block.replace + content.slice(idx + block.search.length);
      return { ok: true, updated, error: null, mode: "exact" };
    }
    if (occurrences > 1) {
      return {
        ok: false,
        updated: null,
        error: `Ambiguous SEARCH block in ${block.filePath} (${occurrences} matches); include more surrounding context.`,
        mode: "rejected",
      };
    }

    const srcLines = content.split("\n");
    const srchLines = block.search.split("\n").map((l) => l.replace(/\s+$/, ""));
    const matches = [];
    const n = srchLines.length;
    for (let i = 0; i <= srcLines.length - n; i++) {
      let allMatch = true;
      for (let j = 0; j < n; j++) {
        if (srcLines[i + j].replace(/\s+$/, "") !== srchLines[j]) {
          allMatch = false;
          break;
        }
      }
      if (allMatch) matches.push(i);
    }
    if (matches.length === 1) {
      const idx = matches[0];
      const repLines = block.replace ? block.replace.split("\n") : [];
      const newLines = srcLines.slice(0, idx).concat(repLines, srcLines.slice(idx + n));
      return { ok: true, updated: newLines.join("\n"), error: null, mode: "rstrip_fallback" };
    }

    return {
      ok: false,
      updated: null,
      error: `SEARCH block did not match verbatim in ${block.filePath}. Ensure exact indentation and lines from the provided source.`,
      mode: "rejected",
    };
  }

  function buildLineDiffPreview(beforeText, afterText, filePath) {
    const a = beforeText.split("\n");
    const b = afterText.split("\n");
    const out = [`diff --git a/${filePath} b/${filePath}`, `--- a/${filePath}`, `+++ b/${filePath}`];
    const maxLen = Math.max(a.length, b.length);
    for (let i = 0; i < maxLen; i++) {
      if (a[i] === b[i]) {
        if (a[i] !== undefined) out.push(` ${a[i]}`);
      } else {
        if (a[i] !== undefined) out.push(`-${a[i]}`);
        if (b[i] !== undefined) out.push(`+${b[i]}`);
      }
    }
    return out.join("\n");
  }

  const api = {
    extractPythonCode,
    quickSyntaxOk,
    hasDefinedSymbol,
    checkCodeSafety,
    evaluateSimulatedCodingGym,
    computeGrpoAdvantages,
    lintPromptContract,
    parseSearchReplaceBlocks,
    applyEditBlock,
    buildLineDiffPreview,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.RLSimulator = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
