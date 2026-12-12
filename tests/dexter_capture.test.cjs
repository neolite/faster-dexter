// Run the extension's dry-run loop without attaching a debugger to a real tab.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

function worker(frames) {
  const captures = [];
  const requests = [];
  let hidden = false;
  const listener = { addListener() {} };
  const chrome = {
    tabs: {
      query: async () => [{ id: 1 }],
      sendMessage: async (_, msg) => {
        if (msg.action === "capture") hidden = msg.hidden;
      },
    },
    runtime: { onMessage: listener, sendMessage: async () => {} },
    scripting: { executeScript: async () => [{ result: { width: 800, height: 600, dpr: 1 } }] },
    debugger: {
      onDetach: listener,
      attach: (_, version, cb) => cb(),
      detach: (_, cb) => cb(),
      sendCommand: (_, method, params, cb) => {
        assert.equal(method, "Page.captureScreenshot");
        captures.push(hidden);
        cb({ data: frames.shift() });
      },
    },
  };
  const context = vm.createContext({ chrome, performance, setTimeout, clearTimeout });
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../chrome-extension/background.js"), "utf8"), context);
  context.connectWs = async () => {};
  context.wsRequest = async (msg) => {
    if (msg.type === "reset") return { type: "reset_ok" };
    requests.push([msg.image_b64, msg.reuse_frame]);
    return { type: "step_result", step: requests.length, css_xy: [0, 0], pointer_xy: [0, 0] };
  };
  const run = (options) => context.runEpisode({ dryRun: true, prompt: "Click", ...options });
  return { run, captures, requests, hidden: () => hidden };
}

test("live capture skips only exact repeats, resets on each episode", async () => {
  const bridge = worker(["A", "A", "B", "A", "A"]);
  await bridge.run({ maxSteps: 4, liveCapture: true });
  await bridge.run({ maxSteps: 1, liveCapture: true });
  assert.deepEqual(bridge.captures, [true, true, true, true, true]);
  assert.deepEqual(bridge.requests, [["A", false], [null, true], ["B", false], ["A", false], ["A", false]]);
  assert.equal(bridge.hidden(), false);
});

test("one-shot capture sends exactly one frame", async () => {
  const bridge = worker(["A"]);
  await bridge.run({ maxSteps: 3, liveCapture: false, showOverlay: false });
  assert.deepEqual(bridge.captures, [false]);
  assert.deepEqual(bridge.requests, [["A", false], [null, true], [null, true]]);
});

test("capture failure restores overlay without reusing a stale frame", async () => {
  const bridge = worker(["A", ""]);
  await assert.rejects(bridge.run({ maxSteps: 2, liveCapture: true }), /Empty screenshot/);
  assert.equal(bridge.hidden(), false);
  assert.deepEqual(bridge.requests, [["A", false]]);
});
