// Browser UI controller for the klongpy.org WebAssembly playground.
// Resolves all WASM and JS assets relative to import.meta.url with zero external network calls.

import {
  PRESETS,
  STATIC_DEMOS,
  createKlongSession,
  readTextAsset,
  runStaticDemo,
} from "./playground_core.mjs";

function formatBytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MiB`;
}

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "className") {
      node.className = v;
    } else if (k === "textContent") {
      node.textContent = v;
    } else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else {
      node.setAttribute(k, v);
    }
  }
  for (const child of children) {
    if (typeof child === "string") {
      node.appendChild(document.createTextNode(child));
    } else if (child) {
      node.appendChild(child);
    }
  }
  return node;
}

export async function mountPlayground(root, options = {}) {
  root.innerHTML = "";

  let session = null;
  let activeTab = "repl";
  let currentStatic = "mavg";
  let staticSourceSeq = 0;
  let staticRunSeq = 0;
  const readAsset = options.readTextAsset ?? readTextAsset;
  const runStatic = options.runStaticDemo ?? runStaticDemo;
  const createSession = options.createKlongSession ?? createKlongSession;

  const statusPill = el("span", {
    className: "kg-pg-status kg-pg-status--loading",
    textContent: "Loading klong_wasm.wasm…",
  });
  const memBadge = el("span", {
    className: "kg-pg-mem",
    textContent: "Heap: —",
  });

  // Tab buttons
  const tabReplBtn = el("button", {
    type: "button",
    className: "kg-pg-tab kg-pg-tab--active",
    textContent: "Interactive Klong (WASM)",
  });
  const tabStaticBtn = el("button", {
    type: "button",
    className: "kg-pg-tab",
    textContent: "Static Profile (kg compile wasm)",
  });

  // REPL controls
  const presetSelect = el("select", { className: "kg-pg-select", "aria-label": "Example preset" });
  for (const p of PRESETS) {
    presetSelect.appendChild(el("option", { value: p.id, textContent: p.label }));
  }

  const presetDesc = el("p", {
    className: "kg-pg-desc",
    textContent: PRESETS[0].description,
  });

  const editor = el("textarea", {
    className: "kg-pg-editor",
    rows: "7",
    spellcheck: "false",
    "aria-label": "Klong source code",
  });
  editor.value = PRESETS[0].code;

  const runBtn = el("button", {
    type: "button",
    className: "kg-pg-btn kg-pg-btn--primary",
    textContent: "Run (Ctrl/Cmd+Enter)",
    disabled: "true",
  });
  const resetBtn = el("button", {
    type: "button",
    className: "kg-pg-btn",
    textContent: "Reset Session",
    disabled: "true",
  });
  const clearBtn = el("button", {
    type: "button",
    className: "kg-pg-btn",
    textContent: "Clear Console",
  });

  const consoleEl = el("div", { className: "kg-pg-console", role: "log", "aria-live": "polite" });

  // Static compile demo controls
  const staticSelect = el("select", { className: "kg-pg-select", "aria-label": "Static module example" });
  for (const key of Object.keys(STATIC_DEMOS)) {
    staticSelect.appendChild(el("option", { value: key, textContent: STATIC_DEMOS[key].label }));
  }
  const staticDesc = el("p", {
    className: "kg-pg-desc",
    textContent: STATIC_DEMOS.mavg.description,
  });
  const runStaticBtn = el("button", {
    type: "button",
    className: "kg-pg-btn kg-pg-btn--primary",
    textContent: "Run Compiled .wasm",
  });
  const staticOutput = el("pre", {
    className: "kg-pg-static-out",
    textContent: "Click \"Run Compiled .wasm\" to execute the compiled WebAssembly module.",
  });
  const staticCodeC = el("pre", { className: "kg-pg-code", textContent: "Loading generated C99…" });
  const staticCodeH = el("pre", { className: "kg-pg-code", textContent: "Loading generated header…" });

  const replPanel = el("div", { className: "kg-pg-panel" }, [
    el("div", { className: "kg-pg-toolbar" }, [
      el("label", { className: "kg-pg-label", textContent: "Preset:" }),
      presetSelect,
      runBtn,
      resetBtn,
      clearBtn,
    ]),
    presetDesc,
    editor,
    el("div", { className: "kg-pg-console-header" }, [
      el("span", { textContent: "Output & Session Log (definitions persist until Reset)" }),
      memBadge,
    ]),
    consoleEl,
  ]);

  const staticPanel = el("div", { className: "kg-pg-panel kg-pg-hidden" }, [
    el("div", { className: "kg-pg-toolbar" }, [
      el("label", { className: "kg-pg-label", textContent: "Module:" }),
      staticSelect,
      runStaticBtn,
    ]),
    staticDesc,
    staticOutput,
    el("div", { className: "kg-pg-code-grid" }, [
      el("div", { className: "kg-pg-code-col" }, [
        el("div", { className: "kg-pg-code-title", textContent: "Generated C99 (.c)" }),
        staticCodeC,
      ]),
      el("div", { className: "kg-pg-code-col" }, [
        el("div", { className: "kg-pg-code-title", textContent: "Generated Header (.h)" }),
        staticCodeH,
      ]),
    ]),
  ]);

  const header = el("div", { className: "kg-pg-header" }, [
    el("div", { className: "kg-pg-tabs" }, [tabReplBtn, tabStaticBtn]),
    statusPill,
  ]);

  root.appendChild(header);
  root.appendChild(replPanel);
  root.appendChild(staticPanel);

  function appendEntry(kind, inputCode, stdout, result, error) {
    const entry = el("div", { className: `kg-pg-entry kg-pg-entry--${kind}` });
    entry.appendChild(el("pre", { className: "kg-pg-in", textContent: `?> ${inputCode}` }));
    if (stdout) {
      entry.appendChild(el("pre", { className: "kg-pg-stdout", textContent: stdout }));
    }
    if (error) {
      entry.appendChild(el("pre", { className: "kg-pg-err", textContent: error }));
    } else if (result) {
      entry.appendChild(el("pre", { className: "kg-pg-res", textContent: result }));
    }
    consoleEl.appendChild(entry);
    consoleEl.scrollTop = consoleEl.scrollHeight;
  }

  function updateMem(stats) {
    if (!stats) return;
    memBadge.textContent = `Heap: ${formatBytes(stats.memUsed)} (peak ${formatBytes(stats.memPeak)})`;
  }

  async function loadStaticSources(name) {
    const seq = ++staticSourceSeq;
    const base = new URL("./static/", import.meta.url);
    try {
      const [cSrc, hSrc] = await Promise.all([
        readAsset(new URL(`./${name}.c`, base)),
        readAsset(new URL(`./${name}.h`, base)),
      ]);
      if (seq !== staticSourceSeq) return;
      staticCodeC.textContent = cSrc;
      staticCodeH.textContent = hSrc;
    } catch (err) {
      if (seq !== staticSourceSeq) return;
      staticCodeC.textContent = `Failed to load ${name}.c: ${err.message}`;
      staticCodeH.textContent = `Failed to load ${name}.h: ${err.message}`;
    }
  }

  function runCurrent() {
    if (!session) return;
    const code = editor.value.trim();
    if (!code) return;
    const res = session.eval(code);
    appendEntry(res.ok ? "ok" : "err", code, res.stdout, res.result, res.error);
    updateMem(res);
  }

  tabReplBtn.addEventListener("click", () => {
    activeTab = "repl";
    tabReplBtn.classList.add("kg-pg-tab--active");
    tabStaticBtn.classList.remove("kg-pg-tab--active");
    replPanel.classList.remove("kg-pg-hidden");
    staticPanel.classList.add("kg-pg-hidden");
  });

  tabStaticBtn.addEventListener("click", () => {
    activeTab = "static";
    tabStaticBtn.classList.add("kg-pg-tab--active");
    tabReplBtn.classList.remove("kg-pg-tab--active");
    staticPanel.classList.remove("kg-pg-hidden");
    replPanel.classList.add("kg-pg-hidden");
    loadStaticSources(currentStatic);
  });

  presetSelect.addEventListener("change", () => {
    const preset = PRESETS.find((p) => p.id === presetSelect.value);
    if (preset) {
      editor.value = preset.code;
      presetDesc.textContent = preset.description;
    }
  });

  editor.addEventListener("keydown", (ev) => {
    if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
      ev.preventDefault();
      runCurrent();
    }
  });

  runBtn.addEventListener("click", runCurrent);
  resetBtn.addEventListener("click", () => {
    if (!session) return;
    const stats = session.reset();
    updateMem(stats);
    appendEntry("info", "; session reset", "", "Session reset (MemFs and variables cleared).", "");
  });
  clearBtn.addEventListener("click", () => {
    consoleEl.innerHTML = "";
  });

  staticSelect.addEventListener("change", () => {
    currentStatic = staticSelect.value;
    staticRunSeq += 1;
    staticDesc.textContent = STATIC_DEMOS[currentStatic].description;
    staticOutput.textContent = "Click \"Run Compiled .wasm\" to execute the compiled WebAssembly module.";
    loadStaticSources(currentStatic);
  });

  runStaticBtn.addEventListener("click", async () => {
    const name = currentStatic;
    const seq = ++staticRunSeq;
    staticOutput.textContent = `Running ${name}.wasm…`;
    try {
      const out = await runStatic(name, new URL("./static/", import.meta.url));
      if (seq !== staticRunSeq) return;
      if (out.name === "mavg") {
        staticOutput.textContent =
          `Inputs:  [${out.inputs.join(", ")}]\n` +
          `Outputs: [${out.outputs.map((x) => Number(x.toFixed(6))).join(", ")}]`;
      } else if (out.name === "fir") {
        staticOutput.textContent =
          `run(256 ones) -> ${out.onesLen} outputs: first=${out.onesFirst.toFixed(6)}, last=${out.onesLast.toFixed(6)}\n` +
          `run(0.5*!256)  -> first=${out.rampFirst.toFixed(6)}, last=${out.rampLast.toFixed(6)}`;
      } else if (out.name === "pid") {
        staticOutput.textContent =
          `Extern mocks: read_adc(0)=0.3, write_pwm(ch, duty) logged\n` +
          `Setpoints: [${out.setpoints.join(", ")}]\n` +
          `Outputs:   [${out.outputs.map((x) => Number(x.toFixed(6))).join(", ")}]\n` +
          `PWM calls: ${JSON.stringify(out.pwmWrites.map((w) => ({ ch: w.channel, duty: Number(w.duty.toFixed(6)) })))}`;
      }
    } catch (err) {
      if (seq !== staticRunSeq) return;
      staticOutput.textContent = `Error executing ${name}.wasm: ${err.message}`;
    }
  });

  try {
    session = await createSession(new URL("./klong_wasm.wasm", import.meta.url));
    statusPill.textContent = "WASM Ready (offline)";
    statusPill.className = "kg-pg-status kg-pg-status--ready";
    runBtn.disabled = false;
    resetBtn.disabled = false;
    updateMem(session.memoryStats());
    runCurrent();
  } catch (err) {
    statusPill.textContent = "Failed to initialize WASM";
    statusPill.className = "kg-pg-status kg-pg-status--err";
    appendEntry("err", "init", "", "", `Failed to load klong_wasm.wasm: ${err.message}`);
  }
}

if (typeof document !== "undefined") {
  const root = document.getElementById("klong-playground");
  if (root) {
    mountPlayground(root);
  }
}
