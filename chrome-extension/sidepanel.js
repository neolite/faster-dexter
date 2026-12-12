const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const reconnectBtn = document.getElementById("reconnectBtn");
const promptInput = document.getElementById("promptInput");
const runBtn = document.getElementById("runBtn");
const stopBtn = document.getElementById("stopBtn");
const clearOverlayBtn = document.getElementById("clearOverlayBtn");
const copyLogBtn = document.getElementById("copyLogBtn");
const downloadLogBtn = document.getElementById("downloadLogBtn");
const clearLogBtn = document.getElementById("clearLogBtn");
const logList = document.getElementById("logList");
const modeBadge = document.getElementById("modeBadge");

const dryRunToggle = document.getElementById("dryRunToggle");
const stopOnClickToggle = document.getElementById("stopOnClickToggle");
const staticQueueToggle = document.getElementById("staticQueueToggle");
const liveCaptureToggle = document.getElementById("liveCaptureToggle");
const overlayToggle = document.getElementById("overlayToggle");

const wsUrlInput = document.getElementById("wsUrlInput");
const maxStepsInput = document.getElementById("maxStepsInput");
const settlePxInput = document.getElementById("settlePxInput");
const minProbInput = document.getElementById("minProbInput");

const mHz = document.getElementById("mHz");
const mEngine = document.getElementById("mEngine");
const mCap = document.getElementById("mCap");
const mEp = document.getElementById("mEp");

let clickGate = "settle";
let isRunning = false;
let isConnected = false;
let traceEntries = [];
let traceLines = [];

function updateUiState({ connected, running, bridgeMeta, wsUrl }) {
  isConnected = Boolean(connected);
  isRunning = Boolean(running);

  statusDot.className = "status-dot";
  if (isRunning) {
    statusDot.classList.add("running");
    statusText.textContent = "Running episode…";
  } else if (isConnected) {
    statusDot.classList.add("connected");
    const modelName = bridgeMeta?.model || "Dexter-1-0.8B";
    statusText.textContent = `Connected · ${modelName}`;
  } else {
    statusText.textContent = "Disconnected · start local bridge";
  }

  runBtn.disabled = isRunning;
  stopBtn.disabled = !isRunning;
  if (wsUrl && !wsUrlInput.matches(":focus")) {
    wsUrlInput.value = wsUrl;
  }
}

function clearEmptyPlaceholder() {
  const empty = logList.querySelector(".log-empty");
  if (empty) empty.remove();
}

function appendLog(html, cls = "") {
  clearEmptyPlaceholder();
  const div = document.createElement("div");
  div.className = `log-row ${cls}`.trim();
  div.innerHTML = html;
  logList.appendChild(div);
  logList.scrollTop = logList.scrollHeight;
}

function setClickGate(gate) {
  clickGate = gate;
  document.querySelectorAll("#gateModeGroup .seg").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.gate === gate);
  });
  if (gate === "hires") {
    modeBadge.textContent = "128→384";
  } else if (gate === "settle") {
    modeBadge.textContent = "128→192";
  } else {
    modeBadge.textContent = "raw 17Hz";
  }
  saveSettings();
}

function saveSettings() {
  chrome.storage.local.set({
    wsUrl: wsUrlInput.value.trim() || "ws://127.0.0.1:8765",
    clickGate,
    dryRun: dryRunToggle.checked,
    stopOnClick: stopOnClickToggle.checked,
    staticQueue: staticQueueToggle.checked,
    liveCapture: liveCaptureToggle.checked,
    showOverlay: overlayToggle.checked,
    maxSteps: Number(maxStepsInput.value) || 12,
    settlePx: Number(settlePxInput.value) || 16,
    minClickProb: Number(minProbInput.value) || 0.35,
    lastPrompt: promptInput.value,
  });
}

function loadSettings() {
  chrome.storage.local.get(
    [
      "wsUrl",
      "clickGate",
      "dryRun",
      "stopOnClick",
      "staticQueue",
      "liveCapture",
      "showOverlay",
      "maxSteps",
      "settlePx",
      "minClickProb",
      "lastPrompt",
    ],
    (st) => {
      if (st.wsUrl) wsUrlInput.value = st.wsUrl;
      if (st.clickGate) setClickGate(st.clickGate);
      if (typeof st.dryRun === "boolean") dryRunToggle.checked = st.dryRun;
      if (typeof st.stopOnClick === "boolean") stopOnClickToggle.checked = st.stopOnClick;
      if (typeof st.staticQueue === "boolean") staticQueueToggle.checked = st.staticQueue;
      if (typeof st.liveCapture === "boolean") liveCaptureToggle.checked = st.liveCapture;
      if (typeof st.showOverlay === "boolean") overlayToggle.checked = st.showOverlay;
      if (st.maxSteps) maxStepsInput.value = st.maxSteps;
      if (st.settlePx) settlePxInput.value = st.settlePx;
      if (st.minClickProb) minProbInput.value = st.minClickProb;
      if (st.lastPrompt) promptInput.value = st.lastPrompt;

      // Auto-connect to local bridge on panel open
      connectBridge();
    }
  );
}

function connectBridge() {
  statusText.textContent = "Connecting…";
  chrome.runtime.sendMessage(
    { type: "connect", wsUrl: wsUrlInput.value.trim() || "ws://127.0.0.1:8765" },
    (resp) => {
      if (resp?.ok) {
        updateUiState({
          connected: true,
          running: isRunning,
          bridgeMeta: resp.bridgeMeta,
          wsUrl: wsUrlInput.value.trim(),
        });
      } else {
        updateUiState({ connected: false, running: false });
      }
    }
  );
}

function startRun() {
  const prompt = promptInput.value.trim();
  if (!prompt) {
    promptInput.focus();
    return;
  }
  saveSettings();
  mHz.textContent = "—";
  mEngine.textContent = "—";
  mCap.textContent = "—";
  mEp.textContent = "…";

  chrome.runtime.sendMessage(
    {
      type: "start_episode",
      options: {
        prompt,
        wsUrl: wsUrlInput.value.trim() || "ws://127.0.0.1:8765",
        clickGate,
        dryRun: dryRunToggle.checked,
        stopOnClick: stopOnClickToggle.checked,
        staticQueue: staticQueueToggle.checked,
        liveCapture: liveCaptureToggle.checked,
        showOverlay: overlayToggle.checked,
        maxSteps: Number(maxStepsInput.value) || 12,
        settlePx: Number(settlePxInput.value) || 16,
        minClickProb: Number(minProbInput.value) || 0.35,
      },
    },
    (resp) => {
      if (resp && !resp.ok && resp.error) {
        appendLog(`Error: ${resp.error}`, "err");
      }
    }
  );
}

function stopRun() {
  chrome.runtime.sendMessage({ type: "stop_episode" });
}

document.querySelectorAll("#gateModeGroup .seg").forEach((btn) => {
  btn.addEventListener("click", () => setClickGate(btn.dataset.gate));
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    promptInput.value = chip.dataset.prompt || "";
    saveSettings();
    promptInput.focus();
  });
});

[
  dryRunToggle,
  stopOnClickToggle,
  staticQueueToggle,
  liveCaptureToggle,
  overlayToggle,
  wsUrlInput,
  maxStepsInput,
  settlePxInput,
  minProbInput,
].forEach((el) => el.addEventListener("change", saveSettings));

reconnectBtn.addEventListener("click", connectBridge);
runBtn.addEventListener("click", startRun);
stopBtn.addEventListener("click", stopRun);
clearOverlayBtn.addEventListener("click", () => {
  chrome.runtime.sendMessage({ type: "clear_overlay" });
});
clearLogBtn.addEventListener("click", () => {
  traceEntries = [];
  traceLines = [];
  logList.innerHTML = "";
});

copyLogBtn.addEventListener("click", async () => {
  if (!traceLines.length) return;
  const text = traceLines.join("\n");
  try {
    await navigator.clipboard.writeText(text);
    const prev = copyLogBtn.textContent;
    copyLogBtn.textContent = "Copied!";
    setTimeout(() => {
      copyLogBtn.textContent = prev;
    }, 1200);
  } catch (err) {
    appendLog(`Clipboard error: ${err.message}`, "err");
  }
});

downloadLogBtn.addEventListener("click", () => {
  if (!traceEntries.length) return;
  const payload = JSON.stringify(
    {
      exported_at: new Date().toISOString(),
      entries: traceEntries,
    },
    null,
    2
  );
  const blob = new Blob([payload], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
  const a = document.createElement("a");
  a.href = url;
  a.download = `dexter-trace-${stamp}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

promptInput.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
    e.preventDefault();
    if (!isRunning) startRun();
  } else if (e.key === "Escape" && isRunning) {
    e.preventDefault();
    stopRun();
  }
});

chrome.runtime.onMessage.addListener((msg) => {
  if (!msg || !msg.type) return;

  if (msg.type === "status") {
    updateUiState(msg);
    return;
  }

  if (msg.type === "episode_start") {
    const vp = msg.viewport;
    traceEntries.push({ ts: new Date().toISOString(), ...msg });
    traceLines.push(`▶ ${msg.prompt} | ${vp.width}x${vp.height}@${vp.dpr}x | ${msg.tabTitle}`);
    appendLog(
      `<div class="log-top"><span>▶ ${msg.prompt}</span><span>${vp.width}×${vp.height}@${vp.dpr}x</span></div>` +
        `<div class="log-sub">${msg.tabTitle}</div>`,
      "meta"
    );
    return;
  }

  if (msg.type === "queue_step") {
    traceEntries.push({ ts: new Date().toISOString(), ...msg });
    traceLines.push(`[${msg.index}/${msg.total}] ${msg.raw}`);
    appendLog(
      `<div class="log-top"><span>[${msg.index}/${msg.total}] ${msg.raw}</span><span>${msg.kind}</span></div>`,
      "meta"
    );
    return;
  }

  if (msg.type === "queue_step_done") {
    traceEntries.push({ ts: new Date().toISOString(), ...msg });
    traceLines.push(`  ✓ ${msg.detail} (${msg.ms}ms)`);
    appendLog(
      `<div class="log-top"><span>✓ ${msg.detail}</span><span>${msg.ms}ms</span></div>`,
      "ok"
    );
    return;
  }

  if (msg.type === "step_update") {
    const r = msg.stepRes;
    const t = r.timings || {};
    mHz.textContent = `${msg.hz} Hz`;
    mEngine.textContent = `${t.engine_ms ?? 0}ms`;
    mCap.textContent = `${msg.captureMs}ms`;

    let cls = "";
    if (r.is_click && r.execute_gesture) cls = "ok";
    else if (r.is_click && !r.execute_gesture) cls = "gated";

    const cacheTag = t.prefix_hit ? "hit" : "cold";
    const confirmTag = t.confirm_ms > 0 ? ` +${t.confirm_ms}ms hr` : "";
    const dryTag = msg.dryRun ? " [DRY]" : "";
    const hitElTag = msg.hitElement ? ` → ${msg.hitElement}` : "";
    traceEntries.push({ ts: new Date().toISOString(), ...msg });
    traceLines.push(
      `#${r.step} ${r.gesture} (${r.gate_reason} exec=${r.execute_gesture})${dryTag} xy=(${r.css_xy[0].toFixed(0)},${r.css_xy[1].toFixed(0)}) ` +
        `eng=${t.engine_ms}ms${confirmTag} cap=${msg.captureMs}ms act=${msg.actionMs}ms loop=${msg.loopMs}ms (${msg.hz}Hz) ` +
        `jump=${r.jump_px}px p=${r.gesture_prob} cache=${cacheTag}${hitElTag}`
    );
    appendLog(
      `<div class="log-top"><span>#${r.step} <b>${r.gesture}</b> (${r.gate_reason})${dryTag}</span>` +
        `<span>${r.css_xy[0].toFixed(0)}, ${r.css_xy[1].toFixed(0)}</span></div>` +
        `<div class="log-sub">eng=${t.engine_ms}ms${confirmTag} cap=${msg.captureMs}ms jump=${r.jump_px}px p=${r.gesture_prob} cache=${cacheTag}${hitElTag}</div>`,
      cls
    );
    return;
  }

  if (msg.type === "episode_end") {
    mEp.textContent = `${Math.round(msg.elapsedMs)}ms`;
    traceEntries.push({ ts: new Date().toISOString(), ...msg });
    traceLines.push(`■ Done (${msg.reason}) | ${msg.steps} steps | ${msg.elapsedMs}ms`);
    appendLog(
      `<div class="log-top"><span>■ Done (${msg.reason})</span><span>${msg.steps} steps · ${msg.elapsedMs}ms</span></div>`,
      "meta"
    );
    return;
  }

  if (msg.type === "episode_error") {
    traceEntries.push({ ts: new Date().toISOString(), ...msg });
    traceLines.push(`✖ Error: ${msg.error}`);
    appendLog(`Error: ${msg.error}`, "err");
  }
});

chrome.runtime.sendMessage({ type: "get_status" }, (st) => {
  if (st) updateUiState(st);
});
loadSettings();
