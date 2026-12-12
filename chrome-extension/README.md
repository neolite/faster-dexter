# Inkling Dexter — Chrome MV3 Extension

Sub-second (`~16 Hz` warm step, `~465 ms` episode) local browser control powered by **`inkling_dexter`** on Apple Silicon Metal — 100% local, zero cloud API calls, zero screenshots leaving your Mac.

## Architecture

```text
Chrome Tab (CDP Page.captureScreenshot + Input.dispatchMouseEvent)
       │
       ▼  ws://127.0.0.1:8765  (JSON + JPEG frame)
scripts/dexter_chrome_bridge.py  (Click-Gating: settle / hires / off)
       │
       ▼  stdin/stdout DXFD delta packets
./inkling_dexter --model models/Dexter-1-0.8B --daemon  (Apple Silicon Metal)
```

- Uses **CDP `Page.captureScreenshot`** (`format: "jpeg", quality: 80, optimizeForSpeed: true`) instead of `chrome.tabs.captureVisibleTab`, bypassing Chrome's 2 captures/sec quota.
- Uses **Settle Click-Gating** (`128→192`, `settle_px=16`, `min_click_prob=0.35`) by default to suppress premature in-flight clicks while keeping episodes under ~0.5 s.
- Renders a non-blocking Shadow-DOM cursor crosshair, trajectory trail, click ripples, and live Hz HUD on the active tab.

## Quick Start

### 1. Start the local Dexter bridge
From the repo root:

```sh
./scripts/start_dexter_chrome.sh
```

By default this loads `models/Dexter-1-0.8B` into `./inkling_dexter --daemon` and listens on `ws://127.0.0.1:8765`.

### 2. Load the extension in Chrome
1. Open `chrome://extensions`
2. Enable **Developer mode** (top right)
3. Click **Load unpacked** and select the `chrome-extension/` folder
4. Click the **Inkling Dexter** toolbar icon to open the Side Panel

### 3. Run on any web tab
- Type a visual instruction (e.g. `"Click the Search input box"` or `"Click the Sign in button"`).
- Optionally enable **Dry Run** first to watch the cursor trajectory overlay without dispatching real clicks.
- Press `Cmd+Enter` (or click **Run on Active Tab**). Press `Esc` or **Stop** at any time.
