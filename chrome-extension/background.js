// Background service worker for Inkling Dexter Chrome MV3 extension.
// Captures the active tab via CDP Page.captureScreenshot (no 2 req/s quota),
// streams frames to the local ws://127.0.0.1:8765 inkling_dexter bridge,
// and dispatches mouse/scroll events via CDP Input.dispatchMouseEvent.

const DEFAULT_WS_URL = "ws://127.0.0.1:8765";

let ws = null;
let wsUrl = DEFAULT_WS_URL;
let wsConnected = false;
let bridgeMeta = null;
let pendingResolve = null;
let pendingReject = null;

let activeRun = null; // { abort: boolean, tabId: number, attached: boolean, isMouseDown: boolean }

chrome.sidePanel?.setPanelBehavior?.({ openPanelOnActionClick: true }).catch(() => {});

function broadcast(msg) {
  chrome.runtime.sendMessage(msg).catch(() => {
    // Side panel might not be open yet
  });
}

function sendStatus() {
  broadcast({
    type: "status",
    connected: wsConnected,
    wsUrl,
    bridgeMeta,
    running: Boolean(activeRun && !activeRun.abort),
  });
}

function disconnectWs() {
  if (ws) {
    try {
      ws.close();
    } catch (_) {}
    ws = null;
  }
  wsConnected = false;
  bridgeMeta = null;
  if (pendingReject) {
    pendingReject(new Error("WebSocket disconnected"));
    pendingResolve = null;
    pendingReject = null;
  }
  sendStatus();
}

function connectWs(url = wsUrl) {
  wsUrl = url || DEFAULT_WS_URL;
  return new Promise((resolve, reject) => {
    if (ws && ws.readyState === WebSocket.OPEN && wsUrl === url) {
      resolve();
      return;
    }
    disconnectWs();
    try {
      ws = new WebSocket(wsUrl);
    } catch (err) {
      reject(err);
      return;
    }

    let settled = false;
    const timeout = setTimeout(() => {
      if (!settled) {
        settled = true;
        disconnectWs();
        reject(new Error(`Timeout connecting to ${wsUrl}`));
      }
    }, 3500);

    ws.onopen = () => {
      wsConnected = true;
      ws.send(JSON.stringify({ type: "ping" }));
    };

    ws.onmessage = (ev) => {
      let data;
      try {
        data = JSON.parse(ev.data);
      } catch (_) {
        return;
      }
      if (data.type === "pong") {
        bridgeMeta = data;
        sendStatus();
        if (!settled) {
          settled = true;
          clearTimeout(timeout);
          resolve();
        }
        return;
      }
      if (pendingResolve) {
        const resFn = pendingResolve;
        pendingResolve = null;
        pendingReject = null;
        resFn(data);
      }
    };

    ws.onerror = () => {
      if (!settled) {
        settled = true;
        clearTimeout(timeout);
        reject(new Error(`Could not connect to ${wsUrl}`));
      }
    };

    ws.onclose = () => {
      const wasConnected = wsConnected;
      ws = null;
      wsConnected = false;
      bridgeMeta = null;
      if (pendingReject) {
        pendingReject(new Error("Bridge connection closed"));
        pendingResolve = null;
        pendingReject = null;
      }
      if (!settled) {
        settled = true;
        clearTimeout(timeout);
        reject(new Error(`Connection closed (${wsUrl})`));
      }
      if (wasConnected) {
        sendStatus();
      }
    };
  });
}

function wsRequest(payload, timeoutMs = 15000) {
  return new Promise((resolve, reject) => {
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      reject(new Error("Bridge not connected"));
      return;
    }
    const timer = setTimeout(() => {
      if (pendingReject) {
        pendingResolve = null;
        pendingReject = null;
        reject(new Error("Bridge request timed out"));
      }
    }, timeoutMs);

    pendingResolve = (data) => {
      clearTimeout(timer);
      resolve(data);
    };
    pendingReject = (err) => {
      clearTimeout(timer);
      reject(err);
    };
    ws.send(JSON.stringify(payload));
  });
}

function cdpAttach(tabId) {
  return new Promise((resolve, reject) => {
    chrome.debugger.attach({ tabId }, "1.3", () => {
      if (chrome.runtime.lastError) {
        reject(new Error(chrome.runtime.lastError.message));
      } else {
        resolve();
      }
    });
  });
}

function cdpDetach(tabId) {
  return new Promise((resolve) => {
    chrome.debugger.detach({ tabId }, () => {
      resolve();
    });
  });
}

function cdpSend(tabId, method, params = {}) {
  return new Promise((resolve, reject) => {
    chrome.debugger.sendCommand({ tabId }, method, params, (result) => {
      if (chrome.runtime.lastError) {
        reject(new Error(chrome.runtime.lastError.message));
      } else {
        resolve(result);
      }
    });
  });
}

async function getViewportMetrics(tabId) {
  const [{ result }] = await chrome.scripting.executeScript({
    target: { tabId },
    func: () => ({
      width: window.innerWidth,
      height: window.innerHeight,
      dpr: window.devicePixelRatio || 1,
    }),
  });
  return result || { width: 1280, height: 720, dpr: 1 };
}

async function ensureOverlay(tabId) {
  try {
    await chrome.scripting.executeScript({
      target: { tabId },
      files: ["content_overlay.js"],
    });
  } catch (_) {
    // Restricted pages (chrome://, Web Store) cannot inject scripts
  }
}

async function sendOverlay(tabId, payload) {
  try {
    await chrome.tabs.sendMessage(tabId, { target: "dexter-overlay", ...payload });
  } catch (_) {}
}

async function captureFrame(tabId, showOverlay) {
  // The cursor, trail and HUD change every step, even on a static page.
  if (showOverlay) await sendOverlay(tabId, { action: "capture", hidden: true });
  try {
    const shot = await cdpSend(tabId, "Page.captureScreenshot", {
      format: "jpeg",
      quality: 80,
      optimizeForSpeed: true,
    });
    if (!shot?.data) throw new Error("Empty screenshot");
    return shot.data;
  } finally {
    if (showOverlay) await sendOverlay(tabId, { action: "capture", hidden: false });
  }
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function getElementAtPoint(tabId, x, y) {
  try {
    const [{ result }] = await chrome.scripting.executeScript({
      target: { tabId },
      args: [x, y],
      func: (px, py) => {
        const el = document.elementFromPoint(px, py);
        if (!el) return null;
        const tag = el.tagName.toLowerCase();
        const txt = (el.innerText || el.getAttribute("aria-label") || el.getAttribute("placeholder") || el.value || "")
          .replace(/\s+/g, " ")
          .trim()
          .slice(0, 36);
        return txt ? `<${tag}> "${txt}"` : `<${tag}>`;
      },
    });
    return result;
  } catch (_) {
    return null;
  }
}

async function dispatchCdpAction(tabId, stepRes, runState, forceButton = null) {
  const x = Math.round(stepRes.css_xy[0]);
  const y = Math.round(stepRes.css_xy[1]);
  const g = forceButton === "right" && stepRes.is_click ? "right_click" : stepRes.gesture;
  const exec = Boolean(stepRes.execute_gesture);

  // Always move pointer to predicted position
  await cdpSend(tabId, "Input.dispatchMouseEvent", {
    type: "mouseMoved",
    x,
    y,
    pointerType: "mouse",
    button: runState.isMouseDown ? "left" : "none",
    buttons: runState.isMouseDown ? 1 : 0,
  });

  if (!exec) {
    return;
  }

  if (g === "click") {
    await cdpSend(tabId, "Input.dispatchMouseEvent", {
      type: "mousePressed",
      x,
      y,
      pointerType: "mouse",
      button: "left",
      buttons: 1,
      clickCount: 1,
    });
    await sleep(10);
    await cdpSend(tabId, "Input.dispatchMouseEvent", {
      type: "mouseReleased",
      x,
      y,
      pointerType: "mouse",
      button: "left",
      buttons: 0,
      clickCount: 1,
    });
    runState.isMouseDown = false;
  } else if (g === "double_click") {
    for (let c = 1; c <= 2; c++) {
      await cdpSend(tabId, "Input.dispatchMouseEvent", {
        type: "mousePressed",
        x,
        y,
        pointerType: "mouse",
        button: "left",
        buttons: 1,
        clickCount: c,
      });
      await sleep(10);
      await cdpSend(tabId, "Input.dispatchMouseEvent", {
        type: "mouseReleased",
        x,
        y,
        pointerType: "mouse",
        button: "left",
        buttons: 0,
        clickCount: c,
      });
      await sleep(10);
    }
    runState.isMouseDown = false;
  } else if (g === "right_click") {
    await cdpSend(tabId, "Input.dispatchMouseEvent", {
      type: "mousePressed",
      x,
      y,
      pointerType: "mouse",
      button: "right",
      buttons: 2,
      clickCount: 1,
    });
    await sleep(10);
    await cdpSend(tabId, "Input.dispatchMouseEvent", {
      type: "mouseReleased",
      x,
      y,
      pointerType: "mouse",
      button: "right",
      buttons: 0,
      clickCount: 1,
    });
  } else if (g === "hold") {
    if (!runState.isMouseDown) {
      await cdpSend(tabId, "Input.dispatchMouseEvent", {
        type: "mousePressed",
        x,
        y,
        pointerType: "mouse",
        button: "left",
        buttons: 1,
        clickCount: 1,
      });
      runState.isMouseDown = true;
    }
  } else if (g === "up") {
    if (runState.isMouseDown) {
      await cdpSend(tabId, "Input.dispatchMouseEvent", {
        type: "mouseReleased",
        x,
        y,
        pointerType: "mouse",
        button: "left",
        buttons: 0,
        clickCount: 1,
      });
      runState.isMouseDown = false;
    }
  } else if (g === "scroll_up" || g === "scroll_down") {
    await cdpSend(tabId, "Input.dispatchMouseEvent", {
      type: "mouseWheel",
      x,
      y,
      deltaX: 0,
      deltaY: g === "scroll_up" ? -260 : 260,
    });
    await sleep(40);
  }
}

function parseQueueSteps(rawPrompt) {
  return String(rawPrompt || "")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0 && !line.startsWith("#") && !line.startsWith("//"))
    .map((line) => {
      const m = line.match(/^(auto|rclick|type\+enter|type|key|scroll|wait|goto)\s*:\s*(.*)$/i);
      if (!m) {
        return { kind: "dexter", prompt: line, button: "left", raw: line };
      }
      const kind = m[1].toLowerCase();
      if (kind === "rclick") {
        return { kind: "dexter", prompt: m[2].trim(), button: "right", raw: line };
      }
      return { kind, arg: m[2].trim(), raw: line };
    });
}

async function waitForPageSettle(tabId, maxWaitMs = 2500) {
  // Fast settle: 30ms for same-page clicks, full wait if navigation starts loading.
  await sleep(30);
  try {
    const tab = await chrome.tabs.get(tabId);
    if (tab.status !== "loading") {
      return;
    }
  } catch (_) {
    return;
  }

  await new Promise((resolve) => {
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      chrome.tabs.onUpdated.removeListener(onUpd);
      clearTimeout(timer);
      setTimeout(resolve, 180);
    };
    const onUpd = (id, info) => {
      if (id === tabId && info.status === "complete") finish();
    };
    const timer = setTimeout(finish, maxWaitMs);
    chrome.tabs.onUpdated.addListener(onUpd);
  });
}

const KEY_DEFS = {
  enter: { key: "Enter", code: "Enter", keyCode: 13, text: "\r" },
  escape: { key: "Escape", code: "Escape", keyCode: 27 },
  esc: { key: "Escape", code: "Escape", keyCode: 27 },
  tab: { key: "Tab", code: "Tab", keyCode: 9 },
  backspace: { key: "Backspace", code: "Backspace", keyCode: 8 },
  space: { key: " ", code: "Space", keyCode: 32, text: " " },
  arrowdown: { key: "ArrowDown", code: "ArrowDown", keyCode: 40 },
  down: { key: "ArrowDown", code: "ArrowDown", keyCode: 40 },
  arrowup: { key: "ArrowUp", code: "ArrowUp", keyCode: 38 },
  up: { key: "ArrowUp", code: "ArrowUp", keyCode: 38 },
  pagedown: { key: "PageDown", code: "PageDown", keyCode: 34 },
  pageup: { key: "PageUp", code: "PageUp", keyCode: 33 },
  end: { key: "End", code: "End", keyCode: 35 },
  home: { key: "Home", code: "Home", keyCode: 36 },
};

async function dispatchCdpKey(tabId, keyName) {
  const def = KEY_DEFS[String(keyName || "").toLowerCase()] || {
    key: keyName,
    code: keyName,
    keyCode: 0,
    text: keyName.length === 1 ? keyName : undefined,
  };
  await cdpSend(tabId, "Input.dispatchKeyEvent", {
    type: "rawKeyDown",
    key: def.key,
    code: def.code,
    windowsVirtualKeyCode: def.keyCode,
    nativeVirtualKeyCode: def.keyCode,
    ...(def.text ? { text: def.text, unmodifiedText: def.text } : {}),
  });
  await sleep(20);
  await cdpSend(tabId, "Input.dispatchKeyEvent", {
    type: "keyUp",
    key: def.key,
    code: def.code,
    windowsVirtualKeyCode: def.keyCode,
    nativeVirtualKeyCode: def.keyCode,
  });
}

async function runCommandStep(tabId, step, dryRun) {
  if (step.kind === "wait") {
    const ms = Math.max(50, Math.min(15000, Number(step.arg) || 500));
    await sleep(ms);
    return `waited ${ms}ms`;
  }
  if (dryRun) {
    return `[DRY] skipped ${step.raw}`;
  }
  if (step.kind === "type" || step.kind === "type+enter") {
    await cdpSend(tabId, "Input.insertText", { text: step.arg });
    if (step.kind === "type+enter") {
      await sleep(30);
      await dispatchCdpKey(tabId, "Enter");
      await waitForPageSettle(tabId);
      return `typed "${step.arg}" + Enter`;
    }
    return `typed "${step.arg}"`;
  }
  if (step.kind === "key") {
    await dispatchCdpKey(tabId, step.arg || "Enter");
    if (String(step.arg || "").toLowerCase() === "enter") {
      await waitForPageSettle(tabId);
    }
    return `pressed ${step.arg}`;
  }
  if (step.kind === "scroll") {
    const arg = String(step.arg || "down").toLowerCase();
    await chrome.scripting.executeScript({
      target: { tabId },
      args: [arg],
      func: (dir) => {
        if (dir === "bottom" || dir === "end") {
          window.scrollTo({ top: document.documentElement.scrollHeight, behavior: "instant" });
        } else if (dir === "top" || dir === "home") {
          window.scrollTo({ top: 0, behavior: "instant" });
        } else if (dir === "down") {
          window.scrollBy({ top: Math.round(window.innerHeight * 0.75), behavior: "instant" });
        } else if (dir === "up") {
          window.scrollBy({ top: -Math.round(window.innerHeight * 0.75), behavior: "instant" });
        } else {
          const dy = Number(dir);
          if (!Number.isNaN(dy)) window.scrollBy({ top: dy, behavior: "instant" });
        }
      },
    });
    await sleep(150);
    return `scrolled ${arg}`;
  }
  if (step.kind === "goto") {
    const url = /^https?:\/\//i.test(step.arg) ? step.arg : `https://${step.arg}`;
    await cdpSend(tabId, "Page.navigate", { url });
    await waitForPageSettle(tabId, 5000);
    return `navigated to ${url}`;
  }
  return `unknown command: ${step.kind}`;
}

async function runEpisode(opts) {
  if (activeRun && !activeRun.abort) {
    throw new Error("An episode is already running");
  }

  const queue = parseQueueSteps(opts.prompt);
  if (!queue.length) {
    throw new Error("Empty prompt");
  }

  const [tab] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
  if (!tab || !tab.id) {
    throw new Error("No active tab found");
  }
  if (tab.url && (tab.url.startsWith("chrome://") || tab.url.startsWith("chrome-extension://"))) {
    throw new Error("Chrome blocks debugger/capture on internal chrome:// pages. Switch to a regular web tab.");
  }

  const needsDexter = queue.some((q) => q.kind === "dexter" || q.kind === "auto");
  if (needsDexter) {
    await connectWs(opts.wsUrl || wsUrl);
  }

  const runState = {
    abort: false,
    tabId: tab.id,
    attached: false,
    isMouseDown: false,
  };
  activeRun = runState;
  sendStatus();

  const maxSteps = Math.max(1, Math.min(60, Number(opts.maxSteps) || 12));
  const dryRun = Boolean(opts.dryRun);
  const stopOnClick = opts.stopOnClick !== false;
  const liveCapture = Boolean(opts.liveCapture);
  const staticQueue = Boolean(opts.staticQueue);
  const showOverlay = opts.showOverlay !== false;
  const clickGate = opts.clickGate || "settle";
  const settlePx = Number(opts.settlePx ?? 16.0);
  const minClickProb = Number(opts.minClickProb ?? 0.35);

  const epStart = performance.now();
  let totalStepsDone = 0;
  let stopReason = "completed";
  let sharedFrameCaptured = false;
  let sharedLastFrame = null;
  let sharedMetrics = null;

  try {
    await cdpAttach(tab.id);
    runState.attached = true;
    try {
      await cdpSend(tab.id, "Page.bringToFront");
    } catch (_) {}

    const initialMetrics = await getViewportMetrics(tab.id);
    broadcast({
      type: "episode_start",
      tabTitle: tab.title || tab.url || "Active Tab",
      viewport: initialMetrics,
      prompt: queue.length > 1 ? `${queue.length} queued steps` : queue[0].raw,
      queueLen: queue.length,
    });

    for (let qi = 0; qi < queue.length; qi++) {
      if (runState.abort) {
        stopReason = "stopped_by_user";
        break;
      }

      const item = queue[qi];
      if (queue.length > 1) {
        broadcast({
          type: "queue_step",
          index: qi + 1,
          total: queue.length,
          kind: item.kind,
          raw: item.raw,
        });
      }

      if (item.kind === "auto" && item.arg.toLowerCase() === "minesweeper") {
        // Closed-loop System-2 solver + System-1 Dexter wave runner
        let prevMoves = -1;
        let stagnantWaves = 0;
        for (let wave = 1; wave <= 45; wave++) {
          if (runState.abort) {
            stopReason = "stopped_by_user";
            break;
          }
          const [{ result: st }] = await chrome.scripting.executeScript({
            target: { tabId: tab.id },
            world: "MAIN",
            func: () => {
              const s = window.__MINESWEEPER_SOLVER__;
              if (!s) return { missing: true };
              return { status: s.getStatus(), batch: s.getNextBatch(6) };
            },
          });
          if (!st || st.missing) {
            throw new Error("Open http://127.0.0.1:8766/minesweeper_demo.html first.");
          }
          if (st.status.over) {
            stopReason = st.status.won ? "minesweeper_victory" : "minesweeper_boom";
            broadcast({
              type: "queue_step_done",
              index: wave,
              total: wave,
              detail: st.status.won ? `VICTORY in ${st.status.moves} moves!` : `BOOM at move ${st.status.moves}`,
              ms: 0,
            });
            break;
          }
          if (st.status.moves === prevMoves) {
            stagnantWaves++;
            if (stagnantWaves >= 2) {
              stopReason = "stagnant_board";
              break;
            }
          } else {
            stagnantWaves = 0;
            prevMoves = st.status.moves;
          }
          const batch = st.batch || [];
          if (!batch.length) {
            stopReason = "no_moves";
            break;
          }

          // Capture 1 fresh board screenshot per wave and reuse its ViT frame across all moves in this wave!
          const metrics = await getViewportMetrics(tab.id);
          if (showOverlay) {
            await ensureOverlay(tab.id);
          }
          let waveLastFrame = null;
          let waveCaptured = false;

          for (let bi = 0; bi < batch.length; bi++) {
            if (runState.abort) {
              stopReason = "stopped_by_user";
              break;
            }
            const mv = batch[bi];
            const tag = mv.button === "right" ? "FLAG" : "OPEN";
            broadcast({
              type: "queue_step",
              index: bi + 1,
              total: batch.length,
              kind: `W${wave} ${tag}`,
              raw: `${mv.prompt} (${mv.reason})`,
            });

            let cursorXy = [0.5, 0.5];
            await wsRequest({ type: "reset", cursor_xy: cursorXy });

            for (let s = 0; s < maxSteps; s++) {
              if (runState.abort) break;
              const tCap0 = performance.now();
              let imageB64 = null;
              let reuseFrame = false;
              if (!waveCaptured) {
                const data = await captureFrame(tab.id, showOverlay);
                imageB64 = data;
                waveCaptured = true;
              } else {
                reuseFrame = true;
              }
              const captureMs = performance.now() - tCap0;

              const tReq0 = performance.now();
              const stepRes = await wsRequest({
                type: "step",
                prompt: mv.prompt,
                image_b64: imageB64,
                reuse_frame: reuseFrame,
                viewport_w: metrics.width,
                viewport_h: metrics.height,
                dpr: metrics.dpr,
                cursor_xy: cursorXy,
                click_gate: clickGate,
                settle_px: settlePx,
                min_click_prob: minClickProb,
              });
              const rpcMs = performance.now() - tReq0;
              if (stepRes.type === "error") throw new Error(stepRes.error || "Inference error");
              if (imageB64) waveLastFrame = imageB64;

              totalStepsDone += 1;
              cursorXy = stepRes.pointer_xy;

              const hitElement =
                stepRes.is_click && stepRes.execute_gesture
                  ? await getElementAtPoint(tab.id, Math.round(stepRes.css_xy[0]), Math.round(stepRes.css_xy[1]))
                  : null;

              const tAct0 = performance.now();
              const alreadyFlagged = mv.button === "right" && hitElement && hitElement.includes("🚩");
              if (!dryRun && !alreadyFlagged) {
                await dispatchCdpAction(tab.id, stepRes, runState, mv.button);
              }
              const actionMs = performance.now() - tAct0;
              const loopMs = captureMs + rpcMs + actionMs;
              const hz = loopMs > 0 ? 1000.0 / loopMs : 0;

              if (showOverlay) {
                sendOverlay(tab.id, {
                  action: "update",
                  x: stepRes.css_xy[0],
                  y: stepRes.css_xy[1],
                  step: stepRes.step,
                  gesture: mv.button === "right" && stepRes.is_click ? "right_click" : stepRes.gesture,
                  execute: stepRes.execute_gesture,
                  isClick: stepRes.is_click,
                  gateReason: stepRes.gate_reason,
                  hz: Number(hz.toFixed(1)),
                  engineMs: stepRes.timings?.engine_ms ?? 0,
                  dryRun,
                });
              }

              broadcast({
                type: "step_update",
                stepRes,
                hitElement,
                captureMs: Number(captureMs.toFixed(1)),
                actionMs: Number(actionMs.toFixed(1)),
                loopMs: Number(loopMs.toFixed(1)),
                hz: Number(hz.toFixed(1)),
                dryRun,
              });

              if (stepRes.is_click && stepRes.execute_gesture) {
                break;
              }
            }
          }
          await sleep(60);
        }
        continue;
      }

      if (item.kind !== "dexter") {
        const tCmd0 = performance.now();
        const detail = await runCommandStep(tab.id, item, dryRun);
        const cmdMs = Number((performance.now() - tCmd0).toFixed(1));
        broadcast({
          type: "queue_step_done",
          index: qi + 1,
          total: queue.length,
          detail,
          ms: cmdMs,
        });
        continue;
      }

      // Dexter visual sub-episode
      const reuseAcrossQueue = staticQueue && sharedFrameCaptured && !liveCapture;
      const metrics = reuseAcrossQueue && sharedMetrics ? sharedMetrics : await getViewportMetrics(tab.id);
      sharedMetrics = metrics;
      if (showOverlay) {
        if (!reuseAcrossQueue) {
          await ensureOverlay(tab.id);
          await sendOverlay(tab.id, { action: "start", prompt: item.prompt });
        }
      } else {
        await sendOverlay(tab.id, { action: "clear" });
      }

      let cursorXy = [0.5, 0.5];
      let lastFrame = reuseAcrossQueue ? sharedLastFrame : null;
      let needRecapture = !reuseAcrossQueue;
      let subStopReason = "max_steps";

      await wsRequest({ type: "reset", cursor_xy: cursorXy });

      for (let s = 0; s < maxSteps; s++) {
        if (runState.abort) {
          stopReason = "stopped_by_user";
          subStopReason = "stopped_by_user";
          break;
        }

        const tCap0 = performance.now();
        let imageB64 = null;
        let reuseFrame = false;

        if (needRecapture || liveCapture) {
          const data = await captureFrame(tab.id, showOverlay);
          reuseFrame = lastFrame?.socket === ws && lastFrame.data === data;
          if (!reuseFrame) imageB64 = data;
          needRecapture = false;
        } else {
          reuseFrame = true;
        }
        const captureMs = performance.now() - tCap0;

        const tReq0 = performance.now();
        const requestSocket = ws;
        const stepRes = await wsRequest({
          type: "step",
          prompt: item.prompt,
          image_b64: imageB64,
          reuse_frame: reuseFrame,
          viewport_w: metrics.width,
          viewport_h: metrics.height,
          dpr: metrics.dpr,
          cursor_xy: cursorXy,
          click_gate: clickGate,
          settle_px: settlePx,
          min_click_prob: minClickProb,
        });
        const rpcMs = performance.now() - tReq0;

        if (stepRes.type === "error") {
          throw new Error(stepRes.error || "Inference error");
        }
        if (imageB64) {
          lastFrame = { socket: requestSocket, data: imageB64 };
          sharedLastFrame = lastFrame;
          sharedFrameCaptured = true;
        }

        totalStepsDone += 1;
        cursorXy = stepRes.pointer_xy;

        const hitElement =
          stepRes.is_click && stepRes.execute_gesture
            ? await getElementAtPoint(tab.id, Math.round(stepRes.css_xy[0]), Math.round(stepRes.css_xy[1]))
            : null;

        const tAct0 = performance.now();
        if (!dryRun) {
          await dispatchCdpAction(tab.id, stepRes, runState, item.button || null);
          if (stepRes.execute_gesture) {
            needRecapture = true;
          }
        }
        const actionMs = performance.now() - tAct0;

        const loopMs = captureMs + rpcMs + actionMs;
        const hz = loopMs > 0 ? 1000.0 / loopMs : 0;

        if (showOverlay) {
          sendOverlay(tab.id, {
            action: "update",
            x: stepRes.css_xy[0],
            y: stepRes.css_xy[1],
            step: stepRes.step,
            gesture: stepRes.gesture,
            execute: stepRes.execute_gesture,
            isClick: stepRes.is_click,
            gateReason: stepRes.gate_reason,
            hz: Number(hz.toFixed(1)),
            engineMs: stepRes.timings?.engine_ms ?? 0,
            dryRun,
          });
        }

        broadcast({
          type: "step_update",
          stepRes,
          hitElement,
          captureMs: Number(captureMs.toFixed(1)),
          actionMs: Number(actionMs.toFixed(1)),
          loopMs: Number(loopMs.toFixed(1)),
          hz: Number(hz.toFixed(1)),
          dryRun,
        });

        const shouldStopSub = (stopOnClick || queue.length > 1) && stepRes.is_click && stepRes.execute_gesture;
        if (shouldStopSub) {
          subStopReason = dryRun ? "confirmed_click_dryrun" : "confirmed_click";
          break;
        }
      }

      if (queue.length === 1) {
        stopReason = subStopReason;
      } else if (qi + 1 < queue.length && !runState.abort && !dryRun && !staticQueue) {
        // Wait briefly for navigation/UI update before next queued step
        await waitForPageSettle(tab.id);
      }
    }
  } finally {
    if (runState.isMouseDown && runState.attached) {
      try {
        await cdpSend(runState.tabId, "Input.dispatchMouseEvent", {
          type: "mouseReleased",
          x: 0,
          y: 0,
          button: "left",
          buttons: 0,
          clickCount: 1,
        });
      } catch (_) {}
    }
    if (runState.attached) {
      await sleep(60);
      await cdpDetach(runState.tabId);
      runState.attached = false;
    }
    if (showOverlay) {
      await sendOverlay(runState.tabId, { action: "finish", reason: stopReason });
    }
    const elapsedMs = performance.now() - epStart;
    activeRun = null;
    sendStatus();
    broadcast({
      type: "episode_end",
      reason: stopReason,
      steps: totalStepsDone,
      elapsedMs: Number(elapsedMs.toFixed(1)),
    });
  }
}

chrome.debugger.onDetach.addListener((source) => {
  if (activeRun && source.tabId === activeRun.tabId) {
    activeRun.attached = false;
    activeRun.abort = true;
  }
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || !msg.type) return;

  if (msg.type === "get_status") {
    sendResponse({
      connected: wsConnected,
      wsUrl,
      bridgeMeta,
      running: Boolean(activeRun && !activeRun.abort),
    });
    return;
  }

  if (msg.type === "connect") {
    connectWs(msg.wsUrl || DEFAULT_WS_URL)
      .then(() => sendResponse({ ok: true, bridgeMeta }))
      .catch((err) => sendResponse({ ok: false, error: err.message }));
    return true;
  }

  if (msg.type === "start_episode") {
    runEpisode(msg.options || {})
      .then(() => sendResponse({ ok: true }))
      .catch((err) => {
        broadcast({ type: "episode_error", error: err.message });
        sendResponse({ ok: false, error: err.message });
      });
    return true;
  }

  if (msg.type === "stop_episode") {
    if (activeRun) {
      activeRun.abort = true;
    }
    sendResponse({ ok: true });
    return;
  }

  if (msg.type === "clear_overlay") {
    chrome.tabs.query({ active: true, lastFocusedWindow: true }, async ([tab]) => {
      if (tab?.id) {
        await sendOverlay(tab.id, { action: "clear" });
      }
      sendResponse({ ok: true });
    });
    return true;
  }
});
