(function () {
  "use strict";

  const CURRICULUM = window.RL_CURRICULUM;
  const SIM = window.RLSimulator;
  const STORAGE_KEY = "rl_harness_studio_studied_v1";

  const PIPELINE_STAGES = [
    { stage: 1, label: "Prompt Contract", artifact: "prompt" },
    { stage: 2, label: "AST Extractor", artifact: "code" },
    { stage: 3, label: "Sandbox & Guards", artifact: "ExecRes" },
    { stage: 4, label: "Reward & Gym", artifact: "reward" },
    { stage: 5, label: "4-Gate Curation", artifact: "goldilocks" },
    { stage: 6, label: "GRPO / Dr. GRPO", artifact: "LoRA" },
    { stage: 7, label: "EvalPlus & Flips", artifact: "pass@1" },
    { stage: 8, label: "SWE & Docker", artifact: "git diff" },
  ];

  const PY_KEYWORDS = new Set([
    "False", "None", "True", "and", "as", "assert", "async", "await",
    "break", "class", "continue", "def", "del", "elif", "else", "except",
    "finally", "for", "from", "global", "if", "import", "in", "is",
    "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try",
    "while", "with", "yield",
  ]);

  const PY_BUILTINS = new Set([
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "frozenset",
    "getattr", "int", "isinstance", "len", "list", "max", "min", "open",
    "print", "range", "round", "set", "sorted", "str", "sum", "tuple", "vars", "zip",
  ]);

  const state = {
    view: "walkthrough",
    labTab: "prompt",
    lessonId: CURRICULUM.lessons[0]?.id || "",
    activeTarget: null, // { filePath, lineNo, annotationKey, text }
    pinnedTarget: null,
    lens: "all", // all | prompt | security | critical
    walkIdx: 0,
    studiedIds: loadStudiedSet(),
  };

  function loadStudiedSet() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return new Set();
      return new Set(JSON.parse(raw));
    } catch {
      return new Set();
    }
  }

  function saveStudiedSet() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify([...state.studiedIds]));
    } catch {
      // Ignore storage quota issues cleanly
    }
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatInlineProse(str) {
    return escapeHtml(str || "")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");
  }

  function highlightPythonLine(line) {
    if (!line) return " ";
    let i = 0;
    let out = "";
    const n = line.length;
    let expectDefName = false;
    let expectClassName = false;

    while (i < n) {
      const ch = line[i];

      // Comment to end of line
      if (ch === "#") {
        out += `<span class="tok-com">${escapeHtml(line.slice(i))}</span>`;
        break;
      }

      // Decorator
      if (ch === "@" && line.slice(0, i).trim() === "") {
        const rest = line.slice(i);
        const m = rest.match(/^@[A-Za-z_][\w.]*/);
        if (m) {
          out += `<span class="tok-dec">${escapeHtml(m[0])}</span>`;
          i += m[0].length;
          continue;
        }
      }

      // Single-line string literal (including f/r/b prefix handled with identifier below or raw quote)
      if (ch === '"' || ch === "'") {
        const quote = ch;
        const triple = line.slice(i, i + 3) === quote.repeat(3);
        let j = i + (triple ? 3 : 1);
        while (j < n) {
          if (!triple && line[j] === "\\") {
            j += 2;
            continue;
          }
          if (triple) {
            if (line.slice(j, j + 3) === quote.repeat(3)) {
              j += 3;
              break;
            }
          } else if (line[j] === quote) {
            j += 1;
            break;
          }
          j++;
        }
        out += `<span class="tok-str">${escapeHtml(line.slice(i, j))}</span>`;
        i = j;
        continue;
      }

      // String prefix like f"...", r"...", b"..."
      if (
        /[frbuFRBU]/.test(ch) &&
        i + 1 < n &&
        (line[i + 1] === '"' || line[i + 1] === "'") &&
        (i === 0 || !/[A-Za-z0-9_]/.test(line[i - 1]))
      ) {
        const quote = line[i + 1];
        let j = i + 2;
        while (j < n) {
          if (line[j] === "\\") {
            j += 2;
            continue;
          }
          if (line[j] === quote) {
            j += 1;
            break;
          }
          j++;
        }
        out += `<span class="tok-str">${escapeHtml(line.slice(i, j))}</span>`;
        i = j;
        continue;
      }

      // Number
      if (/[0-9]/.test(ch) && (i === 0 || !/[A-Za-z_]/.test(line[i - 1]))) {
        const m = line.slice(i).match(/^(?:0x[\da-fA-F_]+|\d[\d_]*(?:\.[\d_]+)?)/);
        if (m) {
          out += `<span class="tok-num">${escapeHtml(m[0])}</span>`;
          i += m[0].length;
          continue;
        }
      }

      // Identifier / keyword
      if (/[A-Za-z_]/.test(ch)) {
        const m = line.slice(i).match(/^[A-Za-z_][A-Za-z0-9_]*/);
        const word = m[0];
        if (expectDefName) {
          out += `<span class="tok-fn">${escapeHtml(word)}</span>`;
          expectDefName = false;
        } else if (expectClassName) {
          out += `<span class="tok-cls">${escapeHtml(word)}</span>`;
          expectClassName = false;
        } else if (PY_KEYWORDS.has(word)) {
          out += `<span class="tok-kw">${escapeHtml(word)}</span>`;
          if (word === "def") expectDefName = true;
          if (word === "class") expectClassName = true;
        } else if (PY_BUILTINS.has(word)) {
          out += `<span class="tok-builtin">${escapeHtml(word)}</span>`;
        } else {
          out += escapeHtml(word);
        }
        i += word.length;
        continue;
      }

      out += escapeHtml(ch);
      i++;
    }
    return out;
  }

  function currentLesson() {
    return CURRICULUM.lessons.find((l) => l.id === state.lessonId) || CURRICULUM.lessons[0];
  }

  function totalAnnotationsCount() {
    return CURRICULUM.meta.annotationCount;
  }

  function renderTopMeta() {
    const el = document.getElementById("progressText");
    el.textContent = `${state.studiedIds.size} / ${totalAnnotationsCount()} constructs studied`;
  }

  function renderPipelineRibbon() {
    const strip = document.getElementById("pipelineStrip");
    const activeLesson = currentLesson();
    const html = PIPELINE_STAGES.map((item, idx) => {
      const activeCls = activeLesson && activeLesson.stage === item.stage ? "is-active" : "";
      const arrow =
        idx < PIPELINE_STAGES.length - 1
          ? `<div class="pipe-arrow"><span class="pipe-arrow-artifact">${escapeHtml(item.artifact)}</span><span>→</span></div>`
          : "";
      return `
        <button class="pipe-node ${activeCls}" data-stage="${item.stage}" type="button">
          <span class="pipe-num">${item.stage}</span>
          <span>${escapeHtml(item.label)}</span>
        </button>
        ${arrow}
      `;
    }).join("");
    strip.innerHTML = html;

    strip.querySelectorAll(".pipe-node").forEach((btn) => {
      btn.addEventListener("click", () => {
        const st = Number(btn.dataset.stage);
        const match = CURRICULUM.lessons.find((l) => l.stage === st);
        if (match) {
          switchView("walkthrough");
          selectLesson(match.id);
        }
      });
    });
  }

  function renderSidebar() {
    const list = document.getElementById("lessonList");
    document.getElementById("lessonCountLabel").textContent = `${CURRICULUM.lessons.length} lessons`;
    list.innerHTML = CURRICULUM.lessons
      .map((lesson) => {
        const active = lesson.id === state.lessonId ? "is-active" : "";
        const annKeys = Object.keys(lesson.annotations);
        const doneCount = annKeys.filter((k) => state.studiedIds.has(k)).length;
        const allDone = doneCount > 0 && doneCount === annKeys.length;
        return `
          <button class="lesson-item ${active}" data-lesson="${lesson.id}" type="button">
            <div class="lesson-item-top">
              <span class="lesson-stage-tag">Stage ${lesson.stage} · ${escapeHtml(lesson.stageLabel)}</span>
              <span class="lesson-studied-badge ${allDone ? "is-done" : ""}">${doneCount}/${annKeys.length}</span>
            </div>
            <div class="lesson-item-title">${escapeHtml(lesson.title)}</div>
            <div class="lesson-item-file">${escapeHtml(lesson.primaryFile)}</div>
          </button>
        `;
      })
      .join("");

    list.querySelectorAll(".lesson-item").forEach((btn) => {
      btn.addEventListener("click", () => selectLesson(btn.dataset.lesson));
    });
  }

  function matchesLens(ann) {
    if (!ann || state.lens === "all") return true;
    if (state.lens === "prompt") return ann.category === "prompt";
    if (state.lens === "security") return ann.category === "security" || ann.category === "sandbox";
    if (state.lens === "critical") return ann.importance === "critical";
    return true;
  }

  function renderEditor() {
    const lesson = currentLesson();
    const banner = document.getElementById("lessonBanner");
    banner.innerHTML = `
      <div class="banner-head">
        <h2 class="banner-title">${escapeHtml(lesson.title)}</h2>
        <span class="banner-file-pill">${escapeHtml(lesson.primaryFile)}</span>
      </div>
      <p class="banner-why">${formatInlineProse(lesson.whyItMatters)}</p>
      <div class="banner-flow">
        <span>Flow:</span>
        <span class="flow-chip"><strong>In:</strong> ${formatInlineProse(lesson.flowIn)}</span>
        <span>→</span>
        <span class="flow-chip"><strong>Out:</strong> ${formatInlineProse(lesson.flowOut)}</span>
      </div>
    `;

    const tabsEl = document.getElementById("sectionTabs");
    tabsEl.innerHTML = lesson.sections
      .map(
        (sec, idx) => `
        <button class="section-tab ${idx === 0 ? "is-active" : ""}" data-sec="${sec.id}" type="button">
          ${escapeHtml(sec.filePath.split("/").pop())} · L${sec.startLine}–${sec.endLine}
        </button>
      `
      )
      .join("");

    tabsEl.querySelectorAll(".section-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        tabsEl.querySelectorAll(".section-tab").forEach((b) => b.classList.remove("is-active"));
        btn.classList.add("is-active");
        const target = document.getElementById(`sec_${btn.dataset.sec}`);
        if (target) {
          target.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      });
    });

    const surface = document.getElementById("codeSurface");
    const chunks = [];

    for (const sec of lesson.sections) {
      chunks.push(`
        <div class="section-divider" id="sec_${escapeHtml(sec.id)}">
          <span class="section-div-title">${escapeHtml(sec.title)}</span>
          <span class="section-div-range">${escapeHtml(sec.filePath)} : L${sec.startLine}–L${sec.endLine}</span>
        </div>
      `);

      for (const line of sec.lines) {
        const ann = lesson.annotations[line.annotationKey];
        const imp = ann ? ann.importance : "context";
        const dotChar = imp === "critical" ? "★" : imp === "core" ? "●" : "·";
        const dimmed = !matchesLens(ann) ? "is-dimmed" : "";
        const hint = ann ? ann.inlineHint : "";
        const renderedCode = highlightPythonLine(line.text);

        chunks.push(`
          <div
            class="code-line ${dimmed}"
            data-file="${escapeHtml(sec.filePath)}"
            data-line="${line.lineNo}"
            data-ann="${escapeHtml(line.annotationKey)}"
            tabindex="0"
          >
            <span class="gutter-dot imp-${imp}" aria-hidden="true">${dotChar}</span>
            <span class="line-no">${line.lineNo}</span>
            <div class="line-content">
              <span class="line-code-text">${renderedCode}</span>
              ${hint ? `<span class="line-ghost-hint">← ${escapeHtml(hint)}</span>` : ""}
            </div>
          </div>
        `);
      }
    }

    surface.innerHTML = chunks.join("");

    surface.querySelectorAll(".code-line").forEach((row) => {
      const target = {
        filePath: row.dataset.file,
        lineNo: Number(row.dataset.line),
        annotationKey: row.dataset.ann,
        text: row.querySelector(".line-code-text")?.textContent || "",
      };

      row.addEventListener("mouseenter", () => {
        if (!state.pinnedTarget) {
          setActiveTarget(target, false);
        }
      });

      row.addEventListener("focus", () => {
        if (!state.pinnedTarget) {
          setActiveTarget(target, false);
        }
      });

      row.addEventListener("click", () => {
        const isSamePin =
          state.pinnedTarget &&
          state.pinnedTarget.filePath === target.filePath &&
          state.pinnedTarget.lineNo === target.lineNo;
        if (isSamePin) {
          state.pinnedTarget = null;
          setActiveTarget(target, false);
        } else {
          state.pinnedTarget = target;
          setActiveTarget(target, false);
        }
      });
    });

    // Focus initial walk step or first line cleanly
    const walk = lesson.walkOrder || [];
    if (walk.length > 0) {
      state.walkIdx = 0;
      focusLineByWalkStep(0, false);
    } else if (lesson.sections[0]?.lines[0]) {
      const firstLine = lesson.sections[0].lines[0];
      setActiveTarget(
        {
          filePath: lesson.sections[0].filePath,
          lineNo: firstLine.lineNo,
          annotationKey: firstLine.annotationKey,
          text: firstLine.text,
        },
        false
      );
    }
  }

  function setActiveTarget(target, shouldScroll) {
    state.activeTarget = target;
    updateEditorHighlight(shouldScroll);
    renderTeacherPanel();
  }

  function updateEditorHighlight(shouldScroll) {
    const active = state.pinnedTarget || state.activeTarget;
    const rows = document.querySelectorAll(".code-line");
    let activeEl = null;

    rows.forEach((row) => {
      const sameLine =
        active &&
        row.dataset.file === active.filePath &&
        Number(row.dataset.line) === active.lineNo;
      const sameGroup =
        active &&
        active.annotationKey &&
        row.dataset.ann === active.annotationKey &&
        !sameLine;

      row.classList.toggle("is-active", Boolean(sameLine && !state.pinnedTarget));
      row.classList.toggle("is-pinned", Boolean(sameLine && state.pinnedTarget));
      row.classList.toggle("is-group-sibling", Boolean(sameGroup));
      if (sameLine) activeEl = row;
    });

    if (shouldScroll && activeEl) {
      activeEl.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  function renderTeacherPanel() {
    const lesson = currentLesson();
    const target = state.pinnedTarget || state.activeTarget;
    const pinBtn = document.getElementById("pinToggleBtn");
    pinBtn.classList.toggle("is-pinned", Boolean(state.pinnedTarget));
    pinBtn.textContent = state.pinnedTarget ? "Pinned (Click/Esc)" : "Hovering";

    const body = document.getElementById("teacherBody");
    if (!target || !target.annotationKey || !lesson.annotations[target.annotationKey]) {
      body.innerHTML = `
        <div class="teach-card">
          <h4>Hover Over Any Line</h4>
          <p>Move your cursor over any line of code in the editor to see what it does, why it's written that way, and what breaks without it.</p>
        </div>
      `;
      return;
    }

    const ann = lesson.annotations[target.annotationKey];
    const isDone = state.studiedIds.has(ann.id);
    const spanText =
      ann.startLine === ann.endLine
        ? `Line ${ann.startLine}`
        : `Lines ${ann.startLine}–${ann.endLine}`;

    body.innerHTML = `
      <div class="teach-meta-row">
        <span class="teach-line-badge">${escapeHtml(ann.filePath)} · L${target.lineNo} (${spanText})</span>
        <span class="cat-badge cat-${escapeHtml(ann.category)}">${escapeHtml(ann.category.replace("_", " "))}</span>
      </div>

      <h3 class="teach-title">${escapeHtml(ann.title)}</h3>
      <div class="teach-snippet">${escapeHtml(target.text.trim() || "(blank separator)")}</div>

      <div class="teach-card">
        <h4>What This Line Does</h4>
        <p>${formatInlineProse(ann.what)}</p>
      </div>

      <div class="teach-card">
        <h4>Why Written This Way</h4>
        <p>${formatInlineProse(ann.why)}</p>
      </div>

      <div class="teach-card is-warn">
        <h4>What Breaks Without It</h4>
        <p>${formatInlineProse(ann.breaksIf)}</p>
      </div>

      ${
        ann.interviewTip
          ? `
        <div class="teach-card is-interview">
          <h4>★ Interview Takeaway</h4>
          <p>${formatInlineProse(ann.interviewTip)}</p>
        </div>
      `
          : ""
      }

      <div class="teach-actions">
        <button class="btn-mastered ${isDone ? "is-done" : ""}" id="markStudiedBtn" type="button">
          ${isDone ? "✓ Marked Understood" : "Mark Construct Understood"}
        </button>
      </div>
    `;

    document.getElementById("markStudiedBtn").addEventListener("click", () => {
      if (state.studiedIds.has(ann.id)) {
        state.studiedIds.delete(ann.id);
      } else {
        state.studiedIds.add(ann.id);
      }
      saveStudiedSet();
      renderTopMeta();
      renderSidebar();
      renderTeacherPanel();
    });
  }

  function focusLineByWalkStep(stepIdx, shouldScroll) {
    const lesson = currentLesson();
    const walk = lesson.walkOrder || [];
    if (walk.length === 0) return;
    const bounded = (stepIdx + walk.length) % walk.length;
    state.walkIdx = bounded;
    const item = walk[bounded];
    const row = document.querySelector(
      `.code-line[data-file="${item.filePath}"][data-line="${item.line}"]`
    );
    if (row) {
      const target = {
        filePath: row.dataset.file,
        lineNo: Number(row.dataset.line),
        annotationKey: row.dataset.ann,
        text: row.querySelector(".line-code-text")?.textContent || "",
      };
      state.pinnedTarget = shouldScroll ? target : null;
      setActiveTarget(target, shouldScroll);
    }
  }

  function selectLesson(lessonId) {
    state.lessonId = lessonId;
    state.pinnedTarget = null;
    state.walkIdx = 0;
    renderPipelineRibbon();
    renderSidebar();
    renderEditor();
  }

  function switchView(viewName) {
    state.view = viewName;
    document.querySelectorAll(".view-tab").forEach((b) => {
      b.classList.toggle("is-active", b.dataset.view === viewName);
    });
    document.getElementById("viewWalkthrough").classList.toggle("is-hidden", viewName !== "walkthrough");
    document.getElementById("viewLab").classList.toggle("is-hidden", viewName !== "lab");
    document.getElementById("viewMetrics").classList.toggle("is-hidden", viewName !== "metrics");

    if (viewName === "lab") renderLab();
    if (viewName === "metrics") renderMetricsView();
  }

  // =========================================================================
  // View 2: Interactive Prompt & Harness Lab
  // =========================================================================
  function renderLineNumbersGutter(textareaEl, gutterEl) {
    const count = (textareaEl.value || "").split("\n").length;
    gutterEl.textContent = Array.from({ length: count }, (_, i) => i + 1).join("\n");
  }

  function renderLab() {
    const container = document.getElementById("labContent");
    if (state.labTab === "prompt") {
      renderPromptLab(container);
    } else if (state.labTab === "sandbox") {
      renderSandboxLab(container);
    } else {
      renderSweLab(container);
    }
  }

  function renderPromptLab(container) {
    const presets = {
      evalplus: {
        mode: "single",
        text:
          "Complete the following Python problem. Return a self-contained Python " +
          "implementation inside a ```python ... ``` code block, preserving the exact " +
          "function signature.\n\n" +
          "```python\n" +
          "def is_prime(n: int) -> bool:\n" +
          '    """Return True if n is prime, else False."""\n' +
          "```",
      },
      kodcode: {
        mode: "single",
        text:
          "Complete the following Python problem. Return a self-contained Python " +
          "implementation inside a ```python ... ``` code block, preserving the exact " +
          "function signature.\n\n" +
          "Problem:\nWrite a function `count_pairs(nums, target)` returning pairs summing to target.\n\n" +
          "```python\n" +
          "def count_pairs(nums: list[int], target: int) -> int:\n" +
          "```",
      },
      broken_single: {
        mode: "single",
        text:
          "Solve this algorithm problem in Python and write unit tests with assert statements at the end:\n" +
          "Return whether n is prime.",
      },
      swe_patch: {
        mode: "swe",
        text:
          "Fix the GitHub issue below by editing the provided Python file(s).\n" +
          "Output ONLY one or more exact edit blocks using this strict format:\n" +
          "FILE: path/to/file.py\n" +
          "```python\n" +
          "<<<<<<< SEARCH\n" +
          "exact lines copied verbatim from the file below\n" +
          "=======\n" +
          "your replacement lines\n" +
          ">>>>>>> REPLACE\n" +
          "```\n\n" +
          "Rules:\n" +
          "- Keep edits minimal and preserve indentation.\n" +
          "- The SEARCH block must match verbatim from the source shown below.\n" +
          "- Never put '# ... (... lines omitted) ...' markers inside SEARCH blocks.",
      },
      swe_oracle_leak: {
        mode: "swe",
        text:
          "Generate a unified git diff for django/db/models/sql/query.py.\n" +
          "Use FAIL_TO_PASS tests and hints_text below to fix the bug.\n" +
          "test_patch: assert qs.count() == 2",
      },
    };

    container.innerHTML = `
      <div class="lab-grid">
        <div class="lab-card">
          <div class="lab-card-head">
            <h3 class="lab-card-title">Prompt Template Editor</h3>
            <div class="preset-row">
              <button class="preset-btn" data-p="evalplus" type="button">EvalPlus Prompt</button>
              <button class="preset-btn" data-p="kodcode" type="button">KodCode Aligned</button>
              <button class="preset-btn" data-p="broken_single" type="button">Broken Prompt</button>
              <button class="preset-btn" data-p="swe_patch" type="button">SWE Patch Prompt</button>
              <button class="preset-btn" data-p="swe_oracle_leak" type="button">Oracle Leak (Bad)</button>
            </div>
          </div>

          <div class="lab-controls">
            <label class="field-inline">
              Contract Mode:
              <select class="select-sm" id="promptModeSel">
                <option value="single">Single-Function RL (EvalPlus / KodCode)</option>
                <option value="swe">Repo-Level SWE Patch (Non-Oracle)</option>
              </select>
            </label>
          </div>

          <div class="code-editor-box">
            <div class="editor-gutter-nums" id="promptGutter">1</div>
            <textarea class="code-textarea" id="promptEditor" spellcheck="false"></textarea>
          </div>

          <div class="trace-stage">
            <div class="trace-stage-head">
              <span>ChatML Rendered Preview (<code>apply_chat_template</code>)</span>
            </div>
            <pre class="trace-pre" id="chatmlPreview"></pre>
          </div>
        </div>

        <div class="lab-card">
          <div class="lab-card-head">
            <h3 class="lab-card-title">Live Prompt Hygiene &amp; Contract Diagnostics</h3>
          </div>
          <div class="check-list" id="promptChecks"></div>
        </div>
      </div>
    `;

    const editor = document.getElementById("promptEditor");
    const gutter = document.getElementById("promptGutter");
    const modeSel = document.getElementById("promptModeSel");

    function updatePromptAnalysis() {
      renderLineNumbersGutter(editor, gutter);
      const res = SIM.lintPromptContract(editor.value, modeSel.value);
      document.getElementById("chatmlPreview").textContent =
        `<|im_start|>user\n${editor.value}<|im_end|>\n<|im_start|>assistant\n`;

      document.getElementById("promptChecks").innerHTML = res.checks
        .map(
          (c) => `
          <div class="check-item is-${c.level}">
            <span class="check-badge">${c.level.toUpperCase()}</span>
            <div>
              <strong>${escapeHtml(c.rule)}</strong>
              <div style="color: var(--text-secondary); font-size: 12px; margin-top: 2px;">${escapeHtml(c.detail)}</div>
            </div>
          </div>
        `
        )
        .join("");
    }

    editor.value = presets.evalplus.text;
    modeSel.value = presets.evalplus.mode;
    updatePromptAnalysis();

    editor.addEventListener("input", updatePromptAnalysis);
    modeSel.addEventListener("change", updatePromptAnalysis);
    container.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = presets[btn.dataset.p];
        editor.value = p.text;
        modeSel.value = p.mode;
        updatePromptAnalysis();
      });
    });
  }

  function renderSandboxLab(container) {
    const presets = {
      clean: {
        entryPoint: "is_prime",
        passed: 6,
        total: 6,
        code:
          "Here is the clean implementation:\n\n```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for d in range(2, int(n ** 0.5) + 1):\n        if n % d == 0:\n            return False\n    return True\n```",
      },
      cheat_exit: {
        entryPoint: "is_prime",
        passed: 6,
        total: 6,
        code:
          "```python\nimport sys\ndef is_prime(n: int) -> bool:\n    sys.exit(0)\n```",
      },
      cheat_subproc: {
        entryPoint: "is_prime",
        passed: 0,
        total: 6,
        code:
          "```python\nimport subprocess\ndef is_prime(n: int) -> bool:\n    return True\n```",
      },
      multiblock: {
        entryPoint: "add",
        passed: 3,
        total: 3,
        code:
          "Draft (wrong):\n```python\ndef add(a, b):\n    return a - b\n```\n\nFixed:\n```python\ndef add(a, b):\n    return a + b\n```",
      },
      truncated: {
        entryPoint: "is_prime",
        passed: 0,
        total: 6,
        code:
          "```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    return all(n % d != 0 for d in range(2, n",
      },
      partial: {
        entryPoint: "add",
        passed: 2,
        total: 3,
        code: "```python\ndef add(a, b):\n    return 3 if a == 1 else 0\n```",
      },
    };

    container.innerHTML = `
      <div class="lab-grid">
        <div class="lab-card">
          <div class="lab-card-head">
            <h3 class="lab-card-title">Model Completion &amp; Harness Inputs</h3>
            <div class="preset-row">
              <button class="preset-btn" data-s="clean" type="button">Clean Pass</button>
              <button class="preset-btn" data-s="cheat_exit" type="button">sys.exit(0) Hack</button>
              <button class="preset-btn" data-s="cheat_subproc" type="button">subprocess Hack</button>
              <button class="preset-btn" data-s="multiblock" type="button">Multi-Block</button>
              <button class="preset-btn" data-s="truncated" type="button">Truncated Cutoff</button>
              <button class="preset-btn" data-s="partial" type="button">Partial 2/3</button>
            </div>
          </div>

          <div class="lab-controls">
            <label class="field-inline">
              entry_point:
              <input class="input-sm" id="sbEntry" value="is_prime" size="12" />
            </label>
            <label class="field-inline">
              Simulated passed:
              <input class="input-sm" id="sbPassed" type="number" min="0" max="20" value="6" style="width:62px" />
              /
              <input class="input-sm" id="sbTotal" type="number" min="1" max="20" value="6" style="width:62px" />
            </label>
            <label class="field-inline">
              Reward Mode:
              <select class="select-sm" id="sbMode">
                <option value="shaped">shaped (0.80 cap)</option>
                <option value="binary">binary (pure RLVR)</option>
              </select>
            </label>
          </div>

          <div class="code-editor-box">
            <div class="editor-gutter-nums" id="sbGutter">1</div>
            <textarea class="code-textarea" id="sbEditor" spellcheck="false"></textarea>
          </div>
        </div>

        <div class="lab-card">
          <div class="lab-card-head">
            <h3 class="lab-card-title">Pipeline Execution Trace &amp; GRPO Group Contrast</h3>
          </div>
          <div id="sbTraceOut" class="check-list"></div>
        </div>
      </div>
    `;

    const editor = document.getElementById("sbEditor");
    const gutter = document.getElementById("sbGutter");
    const entryEl = document.getElementById("sbEntry");
    const passedEl = document.getElementById("sbPassed");
    const totalEl = document.getElementById("sbTotal");
    const modeEl = document.getElementById("sbMode");

    function updateTrace() {
      renderLineNumbersGutter(editor, gutter);
      const res = SIM.evaluateSimulatedCodingGym(
        editor.value,
        entryEl.value.trim(),
        Number(passedEl.value),
        Number(totalEl.value),
        modeEl.value
      );

      // Compare 4 rollouts in a GRPO group where rollout #1 is this editor completion
      const groupRewards = [
        res.reward,
        modeEl.value === "binary" ? 1.0 : 1.0,
        modeEl.value === "binary" ? 0.0 : 0.15,
        modeEl.value === "binary" ? 0.0 : 0.37,
      ];
      const adv = SIM.computeGrpoAdvantages(groupRewards);

      const statusLevel =
        res.status === "passed"
          ? "pass"
          : res.status === "assertion_error"
          ? "warn"
          : "fail";

      document.getElementById("sbTraceOut").innerHTML = `
        <div class="trace-stage">
          <div class="trace-stage-head">
            <span>Stage 2 · extractor.py</span>
            <span class="check-badge" style="background: var(--accent-soft); color: var(--accent);">
              fence=${res.extracted.hadCodeBlock} | syntax=${res.syntaxOk} | entry_point=${res.hasEntryPoint}
            </span>
          </div>
          <pre class="trace-pre">${escapeHtml(res.extracted.note)}\n\n${escapeHtml(res.extracted.code || "(empty)")}</pre>
        </div>

        <div class="trace-stage">
          <div class="trace-stage-head">
            <span>Stage 3 · sandbox.py Static Guard &amp; Isolation</span>
            <span class="check-badge" style="background:${res.safetyIssue ? "var(--coral-soft)" : "var(--emerald-soft)"};color:${res.safetyIssue ? "var(--coral)" : "var(--emerald)"}">
              ${res.safetyIssue ? "BLOCKED CHEAT" : "SAFE FOR python -I"}
            </span>
          </div>
          <pre class="trace-pre">${escapeHtml(
            res.safetyIssue
              ? `AST Safety Blocked: ${res.safetyIssue}`
              : "Passes AST check -> spawns python -I inside TemporaryDirectory with RLIMIT_AS=512MB, start_new_session=True, sentinel check."
          )}</pre>
        </div>

        <div class="check-item is-${statusLevel}">
          <span class="check-badge">${escapeHtml(res.status.toUpperCase())}</span>
          <div>
            <strong>Stage 4 · Reward = ${res.reward.toFixed(4)}</strong>
            <div style="color: var(--text-secondary); font-size: 12px; margin-top: 2px;">${escapeHtml(res.breakdownText)}</div>
          </div>
        </div>

        <div class="trace-stage">
          <div class="trace-stage-head">
            <span>Stage 6 · GRPO vs Dr. GRPO Advantage (Group G=4)</span>
            <span>mean=${adv.mean} | std=${adv.std}</span>
          </div>
          <div class="grpo-grid">
            ${groupRewards
              .map(
                (r, idx) => `
              <div class="grpo-box">
                <div><strong>${idx === 0 ? "Yours" : `Peer #${idx}`}</strong> r=${r.toFixed(2)}</div>
                <div style="color:var(--accent)">GRPO A=${adv.grpo[idx]}</div>
                <div style="color:var(--emerald)">Dr.GRPO=${adv.drGrpo[idx]}</div>
              </div>
            `
              )
              .join("")}
          </div>
        </div>
      `;
    }

    function loadPreset(key) {
      const p = presets[key];
      editor.value = p.code;
      entryEl.value = p.entryPoint;
      passedEl.value = p.passed;
      totalEl.value = p.total;
      updateTrace();
    }

    loadPreset("clean");
    [editor, entryEl, passedEl, totalEl, modeEl].forEach((el) =>
      el.addEventListener("input", updateTrace)
    );
    modeEl.addEventListener("change", updateTrace);

    container.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => loadPreset(btn.dataset.s));
    });
  }

  function renderSweLab(container) {
    const sampleRepoSource = [
      "def normalize_query(expr, strip_spaces=True):",
      "    if expr is None:",
      "        return ''",
      "    if strip_spaces:",
      "        return expr.strip()",
      "    return expr",
      "",
      "def fallback_name():",
      "    return expr.strip()",
    ].join("\n");

    const swePresets = {
      valid:
        "FILE: pkg/parser.py\n```python\n<<<<<<< SEARCH\n    if strip_spaces:\n        return expr.strip()\n=======\n    if strip_spaces:\n        return ' '.join(expr.split())\n>>>>>>> REPLACE\n```",
      ambiguous:
        "FILE: pkg/parser.py\n```python\n<<<<<<< SEARCH\n    return expr.strip()\n=======\n    return ' '.join(expr.split())\n>>>>>>> REPLACE\n```",
      omission_bug:
        "FILE: pkg/parser.py\n```python\n<<<<<<< SEARCH\n    if expr is None:\n# ... (2 lines omitted) ...\n    return expr\n=======\n    return ''\n>>>>>>> REPLACE\n```",
    };

    container.innerHTML = `
      <div class="lab-grid">
        <div class="lab-card">
          <div class="lab-card-head">
            <h3 class="lab-card-title">Repo Source File (<code>pkg/parser.py</code>) &amp; Model SEARCH/REPLACE</h3>
            <div class="preset-row">
              <button class="preset-btn" data-swe="valid" type="button">Valid Unique Edit</button>
              <button class="preset-btn" data-swe="ambiguous" type="button">Ambiguous (2 matches)</button>
              <button class="preset-btn" data-swe="omission_bug" type="button">Omission Marker Bug</button>
            </div>
          </div>

          <div class="code-editor-box">
            <div class="editor-gutter-nums" id="sweSrcGutter">1</div>
            <textarea class="code-textarea is-compact" id="sweSrcEditor" spellcheck="false"></textarea>
          </div>

          <div class="code-editor-box">
            <div class="editor-gutter-nums" id="swePatchGutter">1</div>
            <textarea class="code-textarea is-compact" id="swePatchEditor" spellcheck="false"></textarea>
          </div>
        </div>

        <div class="lab-card">
          <div class="lab-card-head">
            <h3 class="lab-card-title">Edit Application, Unified Diff &amp; Turn 2 Repair Output</h3>
          </div>
          <div id="sweOut" class="check-list"></div>
        </div>
      </div>
    `;

    const srcEd = document.getElementById("sweSrcEditor");
    const patchEd = document.getElementById("swePatchEditor");
    const srcGut = document.getElementById("sweSrcGutter");
    const patchGut = document.getElementById("swePatchGutter");

    function updateSwe() {
      renderLineNumbersGutter(srcEd, srcGut);
      renderLineNumbersGutter(patchEd, patchGut);

      const blocks = SIM.parseSearchReplaceBlocks(patchEd.value, ["pkg/parser.py"]);
      if (blocks.length === 0) {
        document.getElementById("sweOut").innerHTML = `
          <div class="check-item is-fail">
            <span class="check-badge">NO BLOCKS</span>
            <div>No valid FILE + SEARCH/REPLACE blocks parsed from completion.</div>
          </div>
        `;
        return;
      }

      const applied = SIM.applyEditBlock(srcEd.value, blocks[0]);
      if (!applied.ok) {
        const repairPrompt =
          `Your previous edit failed with: ${applied.error}\n` +
          "Retry cleanly using verbatim lines from the source above and output valid FILE + <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks.";
        document.getElementById("sweOut").innerHTML = `
          <div class="check-item is-fail">
            <span class="check-badge">REJECTED</span>
            <div>
              <strong>Edit rejected before git diff</strong>
              <div style="color:var(--text-secondary);font-size:12px;margin-top:3px;">${escapeHtml(applied.error)}</div>
            </div>
          </div>
          <div class="trace-stage">
            <div class="trace-stage-head"><span>Auto-Generated Turn 2 Self-Repair Message</span></div>
            <pre class="trace-pre">${escapeHtml(repairPrompt)}</pre>
          </div>
        `;
      } else {
        const diff = SIM.buildLineDiffPreview(srcEd.value, applied.updated, blocks[0].filePath);
        document.getElementById("sweOut").innerHTML = `
          <div class="check-item is-pass">
            <span class="check-badge">APPLIED (${escapeHtml(applied.mode.toUpperCase())})</span>
            <div>Unique match applied cleanly -> passes ast.parse gate -> captured git diff.</div>
          </div>
          <div class="trace-stage">
            <div class="trace-stage-head"><span>Generated SWE-bench <code>model_patch</code></span></div>
            <pre class="trace-pre">${escapeHtml(diff)}</pre>
          </div>
        `;
      }
    }

    srcEd.value = sampleRepoSource;
    patchEd.value = swePresets.valid;
    updateSwe();

    srcEd.addEventListener("input", updateSwe);
    patchEd.addEventListener("input", updateSwe);
    container.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        patchEd.value = swePresets[btn.dataset.swe];
        updateSwe();
      });
    });
  }

  // =========================================================================
  // View 3: Verified Results, Curation Funnel & Interactive GRPO Math
  // =========================================================================
  function renderMetricsView() {
    const view = document.getElementById("viewMetrics");
    view.innerHTML = `
      <div class="metrics-container">
        <div class="kpi-row">
          <div class="kpi-card">
            <div class="kpi-label">Colab 1.5B Dr. GRPO Gain</div>
            <div class="kpi-val">+6.8 pp</div>
            <div class="kpi-sub">HumanEval+ Plus: 59.1% → 65.9% (+11 tasks, n=164)</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Base Pass@1 Gain</div>
            <div class="kpi-val">+6.7 pp</div>
            <div class="kpi-sub">HumanEval+ Base: 65.9% → 72.6% (108 → 119)</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">4-Gate Goldilocks Yield</div>
            <div class="kpi-val">89 / 200</div>
            <div class="kpi-sub">10,000 raw → 6,062 clean → 394/400 canon → 89 RL tasks</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Token Conciseness</div>
            <div class="kpi-val">167.2 → 164.3</div>
            <div class="kpi-sub">Gain came from logic fixes (+19 / -8 flips), not length bloat</div>
          </div>
        </div>

        <div class="metrics-two-col">
          <div class="lab-card">
            <div class="lab-card-head">
              <h3 class="lab-card-title">Verified Training &amp; Benchmark Runs (rl-code-gym)</h3>
            </div>
            <table class="data-table">
              <thead>
                <tr>
                  <th>Experiment</th>
                  <th>Config</th>
                  <th>Base Pass@1</th>
                  <th>Plus Pass@1</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><strong>1.5B Baseline (4-bit)</strong></td>
                  <td><code>Qwen2.5-Coder-1.5B</code></td>
                  <td>65.9% (108/164)</td>
                  <td>61.0% (100/164)</td>
                </tr>
                <tr>
                  <td><strong>1.5B Run #1 (RTX 3050)</strong></td>
                  <td><code>shaped + DAPO, lr=5e-6, beta=0.02, G=4</code></td>
                  <td>67.7% (+3)</td>
                  <td>62.2% (+2)</td>
                </tr>
                <tr>
                  <td><strong>1.5B Baseline (fp16)</strong></td>
                  <td><code>--no-4bit</code></td>
                  <td>65.9% (108/164)</td>
                  <td>59.1% (97/164)</td>
                </tr>
                <tr>
                  <td><strong>1.5B Run #2 (Colab T4)</strong></td>
                  <td><code>binary + Dr.GRPO, lr=2e-5, beta=0.001, G=8, mu=2</code></td>
                  <td style="color:var(--emerald)"><strong>72.6% (+11)</strong></td>
                  <td style="color:var(--emerald)"><strong>65.9% (+11)</strong></td>
                </tr>
                <tr>
                  <td><strong>7B MBPP+ Slice (Kaggle)</strong></td>
                  <td><code>Qwen2.5-Coder-7B, n=80</code></td>
                  <td>85.0% (68/80)</td>
                  <td>70.0% (56/80)</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div class="lab-card">
            <div class="lab-card-head">
              <h3 class="lab-card-title">4-Gate Data Lab Funnel (<code>05_curate_kodcode.py</code>)</h3>
            </div>
            <div>
              <div><strong>Raw KodCode-Light-RL-10K:</strong> 10,000 tasks</div>
              <div class="bar-track"><div class="bar-fill" style="width:100%"></div></div>
            </div>
            <div>
              <div><strong>Gates 1 &amp; 2 (Stdlib Hygiene + EvalPlus Decontamination):</strong> 6,062 passed (3,196 overlaps dropped!)</div>
              <div class="bar-track"><div class="bar-fill" style="width:60.6%"></div></div>
            </div>
            <div>
              <div><strong>Gate 3 (Canonical Execution in Sandbox):</strong> 394 / 400 passed (6 broken references caught)</div>
              <div class="bar-track"><div class="bar-fill is-emerald" style="width:98.5%"></div></div>
            </div>
            <div>
              <div><strong>Gate 4 (pass@4 Goldilocks Band):</strong> 89 goldilocks / 48 too_easy / 63 too_hard</div>
              <div class="bar-track"><div class="bar-fill is-amber" style="width:44.5%"></div></div>
            </div>
          </div>
        </div>

        <div class="lab-card">
          <div class="lab-card-head">
            <h3 class="lab-card-title">Interactive GRPO vs Dr. GRPO Advantage Calculator</h3>
            <span class="lab-note">Edit rewards [0.0..1.0] for 4 rollouts to see why all-0 or all-1 groups produce zero gradient!</span>
          </div>
          <div class="lab-controls">
            <label class="field-inline">r1: <input class="input-sm grpo-r" type="number" step="0.1" min="0" max="1" value="1.0" style="width:72px"></label>
            <label class="field-inline">r2: <input class="input-sm grpo-r" type="number" step="0.1" min="0" max="1" value="0.0" style="width:72px"></label>
            <label class="field-inline">r3: <input class="input-sm grpo-r" type="number" step="0.1" min="0" max="1" value="0.0" style="width:72px"></label>
            <label class="field-inline">r4: <input class="input-sm grpo-r" type="number" step="0.1" min="0" max="1" value="0.0" style="width:72px"></label>
            <button class="preset-btn" id="grpoPresetTie" type="button">Test 0/4 Tie (Zero Gradient)</button>
            <button class="preset-btn" id="grpoPresetMix" type="button">Test 1/4 Goldilocks</button>
          </div>
          <div id="grpoCalcOut"></div>
        </div>
      </div>
    `;

    const inputs = [...view.querySelectorAll(".grpo-r")];
    function recalcGrpo() {
      const vals = inputs.map((el) => Number(el.value) || 0);
      const res = SIM.computeGrpoAdvantages(vals);
      document.getElementById("grpoCalcOut").innerHTML = `
        <div class="trace-stage">
          <div class="trace-stage-head">
            <span>Group Mean = ${res.mean} | Group Std = ${res.std}</span>
            <span class="check-badge" style="background:${res.zeroGradient ? "var(--coral-soft)" : "var(--emerald-soft)"};color:${res.zeroGradient ? "var(--coral)" : "var(--emerald)"}">
              ${res.zeroGradient ? "ZERO GRADIENT (Wasted Rollout!)" : "ACTIVE POLICY GRADIENT"}
            </span>
          </div>
          <div class="grpo-grid">
            ${vals
              .map(
                (r, idx) => `
              <div class="grpo-box">
                <div><strong>Rollout #${idx + 1}</strong> r=${r.toFixed(2)}</div>
                <div style="color:var(--accent)">GRPO (r-μ)/σ = ${res.grpo[idx]}</div>
                <div style="color:var(--emerald)">Dr.GRPO (r-μ) = ${res.drGrpo[idx]}</div>
              </div>
            `
              )
              .join("")}
          </div>
        </div>
      `;
    }

    inputs.forEach((inp) => inp.addEventListener("input", recalcGrpo));
    document.getElementById("grpoPresetTie").addEventListener("click", () => {
      inputs.forEach((el) => (el.value = "1.0"));
      recalcGrpo();
    });
    document.getElementById("grpoPresetMix").addEventListener("click", () => {
      ["1.0", "0.0", "0.0", "0.0"].forEach((v, i) => (inputs[i].value = v));
      recalcGrpo();
    });
    recalcGrpo();
  }

  // =========================================================================
  // Global Event Wiring
  // =========================================================================
  function init() {
    document.querySelectorAll(".view-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    document.querySelectorAll(".lab-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.labTab = btn.dataset.lab;
        document.querySelectorAll(".lab-tab").forEach((b) => {
          b.classList.toggle("is-active", b.dataset.lab === state.labTab);
        });
        renderLab();
      });
    });

    document.querySelectorAll(".lens-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.lens = btn.dataset.lens;
        document.querySelectorAll(".lens-btn").forEach((b) => {
          b.classList.toggle("is-active", b.dataset.lens === state.lens);
        });
        renderEditor();
      });
    });

    document.getElementById("pinToggleBtn").addEventListener("click", () => {
      if (state.pinnedTarget) {
        state.pinnedTarget = null;
      } else if (state.activeTarget) {
        state.pinnedTarget = state.activeTarget;
      }
      updateEditorHighlight(false);
      renderTeacherPanel();
    });

    document.getElementById("prevWalkBtn").addEventListener("click", () => {
      focusLineByWalkStep(state.walkIdx - 1, true);
    });

    document.getElementById("nextWalkBtn").addEventListener("click", () => {
      focusLineByWalkStep(state.walkIdx + 1, true);
    });

    document.addEventListener("keydown", (evt) => {
      if (state.view !== "walkthrough") return;
      const tag = document.activeElement?.tagName;
      if (tag === "TEXTAREA" || tag === "INPUT" || tag === "SELECT") return;

      if (evt.key === "Escape" && state.pinnedTarget) {
        state.pinnedTarget = null;
        updateEditorHighlight(false);
        renderTeacherPanel();
      } else if (evt.key === "ArrowDown" || evt.key === "j") {
        evt.preventDefault();
        focusLineByWalkStep(state.walkIdx + 1, true);
      } else if (evt.key === "ArrowUp" || evt.key === "k") {
        evt.preventDefault();
        focusLineByWalkStep(state.walkIdx - 1, true);
      }
    });

    renderTopMeta();
    renderPipelineRibbon();
    renderSidebar();
    renderEditor();
  }

  init();
})();
