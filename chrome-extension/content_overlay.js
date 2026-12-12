// Lightweight Shadow-DOM visual overlay for Inkling Dexter.
// Shows predicted cursor position, trajectory trail, click ripples, and live Hz HUD.
// Completely non-interactive (pointer-events: none) so it never blocks page clicks.

(() => {
  if (window.__INKLING_DEXTER_OVERLAY_INSTALLED__) return;
  window.__INKLING_DEXTER_OVERLAY_INSTALLED__ = true;

  const HOST_ID = "inkling-dexter-overlay-host";
  let host = null;
  let shadow = null;
  let cursorEl = null;
  let hudEl = null;
  let trailPath = null;
  let rippleContainer = null;
  let points = [];

  function ensureDom() {
    if (host && document.documentElement.contains(host)) return;
    host = document.createElement("div");
    host.id = HOST_ID;
    host.style.cssText =
      "position:fixed;inset:0;z-index:2147483647;pointer-events:none;margin:0;padding:0;";
    shadow = host.attachShadow({ mode: "open" });

    shadow.innerHTML = `
      <style>
        :host { all: initial; }
        .wrap { position: fixed; inset: 0; pointer-events: none; overflow: hidden; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif; }
        svg.trail { position: fixed; inset: 0; width: 100vw; height: 100vh; pointer-events: none; }
        .cursor {
          position: fixed;
          width: 24px;
          height: 24px;
          margin-left: -12px;
          margin-top: -12px;
          border-radius: 999px;
          border: 2px solid #22d3ee;
          background: rgba(34, 211, 238, 0.14);
          box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.45), 0 0 14px rgba(34, 211, 238, 0.45);
          transition: transform 45ms linear, border-color 80ms ease;
          display: none;
        }
        .cursor::after {
          content: "";
          position: absolute;
          left: 50%;
          top: 50%;
          width: 4px;
          height: 4px;
          margin-left: -2px;
          margin-top: -2px;
          border-radius: 999px;
          background: #ffffff;
        }
        .cursor.click-ok { border-color: #34d399; background: rgba(52, 211, 153, 0.25); }
        .cursor.click-gated { border-color: #f59e0b; background: rgba(245, 158, 11, 0.2); }
        .ripple {
          position: fixed;
          width: 14px;
          height: 14px;
          margin-left: -7px;
          margin-top: -7px;
          border-radius: 999px;
          border: 2.5px solid #34d399;
          animation: dexter-ripple 480ms ease-out forwards;
        }
        .ripple.gated { border-color: #f59e0b; }
        @keyframes dexter-ripple {
          0% { transform: scale(1); opacity: 0.95; }
          100% { transform: scale(3.4); opacity: 0; }
        }
        .hud {
          position: fixed;
          top: 12px;
          right: 12px;
          padding: 6px 10px;
          border-radius: 8px;
          background: rgba(15, 23, 42, 0.88);
          color: #e2e8f0;
          font-size: 12px;
          line-height: 1.3;
          border: 1px solid rgba(56, 189, 248, 0.35);
          box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
          backdrop-filter: blur(8px);
          display: none;
        }
        .hud .dot {
          display: inline-block;
          width: 7px;
          height: 7px;
          border-radius: 999px;
          background: #22d3ee;
          margin-right: 6px;
          vertical-align: middle;
        }
        .hud.done .dot { background: #34d399; }
      </style>
      <div class="wrap">
        <svg class="trail">
          <polyline fill="none" stroke="rgba(34, 211, 238, 0.65)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" points=""></polyline>
        </svg>
        <div class="ripples"></div>
        <div class="cursor"></div>
        <div class="hud"></div>
      </div>
    `;

    cursorEl = shadow.querySelector(".cursor");
    hudEl = shadow.querySelector(".hud");
    trailPath = shadow.querySelector("polyline");
    rippleContainer = shadow.querySelector(".ripples");
    document.documentElement.appendChild(host);
  }

  function spawnRipple(x, y, gated) {
    if (!rippleContainer) return;
    const el = document.createElement("div");
    el.className = gated ? "ripple gated" : "ripple";
    el.style.left = `${x}px`;
    el.style.top = `${y}px`;
    rippleContainer.appendChild(el);
    setTimeout(() => el.remove(), 520);
  }

  function clearDom() {
    points = [];
    if (host) {
      host.remove();
      host = null;
      shadow = null;
      cursorEl = null;
      hudEl = null;
      trailPath = null;
      rippleContainer = null;
    }
  }

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || msg.target !== "dexter-overlay") return;

    if (msg.action === "capture") {
      if (host) {
        if (msg.hidden) {
          host.style.setProperty("display", "none", "important");
          requestAnimationFrame(() => requestAnimationFrame(() => sendResponse({ ok: true })));
          return true;
        }
        host.style.removeProperty("display");
      }
      sendResponse({ ok: true });
      return;
    }

    if (msg.action === "clear") {
      clearDom();
      sendResponse({ ok: true });
      return;
    }

    ensureDom();

    if (msg.action === "start") {
      points = [];
      trailPath.setAttribute("points", "");
      hudEl.className = "hud";
      hudEl.style.display = "block";
      hudEl.innerHTML = `<span class="dot"></span>Dexter · starting…`;
      return;
    }

    if (msg.action === "update") {
      const { x, y, step, gesture, execute, isClick, gateReason, hz, engineMs, dryRun } = msg;
      points.push(`${x.toFixed(1)},${y.toFixed(1)}`);
      if (points.length > 24) points = points.slice(-24);
      trailPath.setAttribute("points", points.join(" "));

      cursorEl.style.display = "block";
      cursorEl.style.transform = `translate3d(${x}px, ${y}px, 0)`;
      cursorEl.className = "cursor";
      if (isClick && execute) {
        cursorEl.classList.add("click-ok");
        spawnRipple(x, y, false);
      } else if (isClick && !execute) {
        cursorEl.classList.add("click-gated");
        spawnRipple(x, y, true);
      }

      hudEl.style.display = "block";
      const tag = dryRun ? "DRY" : "LIVE";
      const gateTxt = isClick ? ` [${gateReason}]` : "";
      hudEl.innerHTML = `<span class="dot"></span>${tag} · #${step} · ${hz} Hz (${engineMs}ms) · <b>${gesture}</b>${gateTxt}`;
      return;
    }

    if (msg.action === "finish") {
      if (hudEl) {
        hudEl.classList.add("done");
        hudEl.innerHTML = `<span class="dot"></span>Dexter · done (${msg.reason || "ok"})`;
      }
    }
  });
})();
