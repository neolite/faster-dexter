#!/usr/bin/env python3
"""
Drop-in MCP server for faster-dexter matching Steelman-Labs/dexter's MCP tool contract.

Exposes the same two MCP tools (`act` and `close`) over stdio JSON-RPC 2.0 so any
MCP client (Claude Code, Codex, Cursor, Antigravity, Pi) can use faster-dexter as a
16 Hz Apple Silicon Metal replacement for Steelman-Labs/dexter's 700+ ms MLX path.

Usage:
    ./scripts/start_dexter_mcp.sh
    # or:
    .venv/bin/python scripts/dexter_mcp.py --bin ./faster_dexter --model models/Dexter-1-0.8B
"""

import argparse
import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field

from PIL import Image
from tokenizers import Tokenizer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from dexter_macos_test import (  # noqa: E402
    CLICK_GESTURES,
    GESTURE_NAMES,
    MAX_PIXELS,
    DexterDaemonClient,
    add_frame_limit_argument,
    evaluate_click_gate,
)

try:
    import Quartz  # type: ignore
except Exception:
    Quartz = None


MCP_PROTOCOL_VERSION = "2024-11-05"

ACTION_ITEM_SCHEMA = {
    "oneOf": [
        {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Action identifier."},
                "tool": {"const": "pointer"},
                "instruction": {"type": "string", "description": "Short visual instruction for Dexter-1."},
                "view": {
                    "oneOf": [
                        {"type": "integer"},
                        {
                            "type": "object",
                            "properties": {
                                "x": {"type": "integer"},
                                "y": {"type": "integer"},
                                "w": {"type": "integer"},
                                "h": {"type": "integer"},
                            },
                            "required": ["x", "y", "w", "h"],
                        },
                        {"type": "null"},
                    ]
                },
                "timeout_s": {"type": "number", "default": 15.0},
                "end": {"type": "string", "enum": ["release", "status"], "default": "release"},
            },
            "required": ["id", "tool", "instruction"],
        },
        {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "tool": {"const": "click"},
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "button": {"type": "string", "enum": ["left", "right"], "default": "left"},
                "count": {"type": "integer", "minimum": 1, "maximum": 3, "default": 1},
            },
            "required": ["id", "tool", "x", "y"],
        },
        {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "tool": {"const": "drag"},
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "to_x": {"type": "integer"},
                "to_y": {"type": "integer"},
            },
            "required": ["id", "tool", "x", "y", "to_x", "to_y"],
        },
        {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "tool": {"const": "move"},
                "x": {"type": "integer"},
                "y": {"type": "integer"},
            },
            "required": ["id", "tool", "x", "y"],
        },
        {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "tool": {"const": "scroll"},
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "notches": {"type": "integer", "description": "Wheel notches. Negative scrolls down."},
            },
            "required": ["id", "tool", "x", "y", "notches"],
        },
        {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "tool": {"const": "type"},
                "text": {"type": "string"},
            },
            "required": ["id", "tool", "text"],
        },
        {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "tool": {"const": "key"},
                "keys": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["id", "tool", "keys"],
        },
        {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "tool": {"const": "wait"},
                "seconds": {"type": "number", "minimum": 0.0, "maximum": 30.0},
            },
            "required": ["id", "tool", "seconds"],
        },
    ]
}

TOOL_DEFINITIONS = [
    {
        "name": "act",
        "description": (
            "Open the session when none is held, execute queued actions (pointer via 16 Hz Metal Dexter-1, "
            "click, drag, move, scroll, type, key, wait), and return the status and newest JPEG frame."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "items": ACTION_ITEM_SCHEMA,
                    "default": [],
                    "description": "Actions to execute in order.",
                },
                "remove": {"type": "array", "items": {"type": "string"}, "default": []},
                "stop": {"type": "boolean", "default": False},
                "wait_s": {"type": "number", "default": 0.25},
                "watch": {
                    "oneOf": [
                        {"type": "integer"},
                        {
                            "type": "object",
                            "properties": {
                                "x": {"type": "integer"},
                                "y": {"type": "integer"},
                                "w": {"type": "integer"},
                                "h": {"type": "integer"},
                            },
                            "required": ["x", "y", "w", "h"],
                        },
                        {"type": "null"},
                    ]
                },
            },
        },
    },
    {
        "name": "close",
        "description": "End the session and free the screen.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _main_display_points() -> tuple[int, int]:
    if Quartz is not None:
        b = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
        return int(b.size.width), int(b.size.height)
    return 1440, 900


def _capture_screen(watch: dict | None = None) -> tuple[bytes, dict]:
    disp_w, disp_h = _main_display_points()
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
        tmp_path = tf.name
    try:
        cmd = ["screencapture", "-x", "-t", "jpg"]
        rect = {"x": 0, "y": 0, "w": disp_w, "h": disp_h}
        if isinstance(watch, dict) and all(k in watch for k in ("x", "y", "w", "h")):
            rect = {k: int(watch[k]) for k in ("x", "y", "w", "h")}
            cmd.extend(["-R", f"{rect['x']},{rect['y']},{rect['w']},{rect['h']}"])
        cmd.append(tmp_path)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with open(tmp_path, "rb") as capture:
            jpeg = capture.read()
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    return jpeg, rect


def _cg_move(x: float, y: float):
    if Quartz is None:
        return
    ev = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, (x, y), Quartz.kCGMouseButtonLeft)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def _cg_click(x: float, y: float, button: str = "left", count: int = 1):
    if Quartz is None:
        return
    is_right = button == "right"
    down = Quartz.kCGEventRightMouseDown if is_right else Quartz.kCGEventLeftMouseDown
    up = Quartz.kCGEventRightMouseUp if is_right else Quartz.kCGEventLeftMouseUp
    btn = Quartz.kCGMouseButtonRight if is_right else Quartz.kCGMouseButtonLeft
    _cg_move(x, y)
    time.sleep(0.015)
    for c in range(1, max(1, count) + 1):
        e1 = Quartz.CGEventCreateMouseEvent(None, down, (x, y), btn)
        Quartz.CGEventSetIntegerValueField(e1, Quartz.kCGMouseEventClickState, c)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, e1)
        time.sleep(0.025)
        e2 = Quartz.CGEventCreateMouseEvent(None, up, (x, y), btn)
        Quartz.CGEventSetIntegerValueField(e2, Quartz.kCGMouseEventClickState, c)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, e2)
        time.sleep(0.025)


def _cg_drag(x1: float, y1: float, x2: float, y2: float):
    if Quartz is None:
        return
    _cg_move(x1, y1)
    time.sleep(0.02)
    e1 = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, (x1, y1), Quartz.kCGMouseButtonLeft)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, e1)
    steps = 8
    for i in range(1, steps + 1):
        t = i / steps
        xi = x1 + (x2 - x1) * t
        yi = y1 + (y2 - y1) * t
        ed = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDragged, (xi, yi), Quartz.kCGMouseButtonLeft)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ed)
        time.sleep(0.012)
    e2 = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, (x2, y2), Quartz.kCGMouseButtonLeft)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, e2)


def _cg_scroll(x: float, y: float, notches: int):
    if Quartz is None:
        return
    _cg_move(x, y)
    ev = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 1, int(notches))
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def _type_text(text: str):
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    subprocess.run(
        ["osascript", "-e", f'tell application "System Events" to keystroke "{escaped}"'],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _press_keys(keys: list[str]):
    if not keys:
        return
    key_map = {
        "enter": "return",
        "return": "return",
        "esc": "escape",
        "escape": "escape",
        "tab": "tab",
        "space": "space",
        "backspace": "delete",
        "delete": "delete",
        "up": "up arrow",
        "down": "down arrow",
        "left": "left arrow",
        "right": "right arrow",
    }
    mod_map = {
        "cmd": "command down",
        "command": "command down",
        "meta": "command down",
        "ctrl": "control down",
        "control": "control down",
        "alt": "option down",
        "option": "option down",
        "shift": "shift down",
    }
    mods = []
    main_key = None
    for k in keys:
        kl = k.lower().strip()
        if kl in mod_map:
            mods.append(mod_map[kl])
        else:
            main_key = kl
    if main_key is None:
        return
    using_clause = f" using {{{', '.join(mods)}}}" if mods else ""
    if main_key in key_map:
        code_map = {
            "return": 36, "escape": 53, "tab": 48, "space": 49, "delete": 51,
            "up arrow": 126, "down arrow": 125, "left arrow": 123, "right arrow": 124,
        }
        code = code_map[key_map[main_key]]
        script = f'tell application "System Events" to key code {code}{using_clause}'
    else:
        script = f'tell application "System Events" to keystroke "{main_key}"{using_clause}'
    subprocess.run(["osascript", "-e", script], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@dataclass
class DexterMcpServer:
    bin_path: str
    model_path: str
    gemm_mode: int = 1
    fovea_crop: int = 128
    fovea_render: int = 192
    n_states: int = 8
    click_gate: str = "settle"
    settle_px: float = 16.0
    min_click_prob: float = 0.35
    max_steps: int = 8
    max_frame_pixels: int = MAX_PIXELS
    native_jpeg: bool = False

    session_open: bool = False
    actions_played: int = 0
    last_frame_size: tuple[int, int] | None = None
    last_frame_rect: dict | None = None
    frame_cache: dict = field(default_factory=dict)
    frame_version: int = 0
    _pointer_capture: tuple[bytes, dict, Image.Image] | None = field(default=None, init=False, repr=False)
    tok: Tokenizer | None = None
    client: DexterDaemonClient | None = None

    def _ensure_engine(self):
        if self.client is not None:
            return
        tok_path = os.path.join(self.model_path, "processor", "tokenizer.json")
        self.tok = Tokenizer.from_file(tok_path)
        self.client = DexterDaemonClient(self.bin_path, self.model_path, gemm_mode=self.gemm_mode, max_frame_pixels=self.max_frame_pixels)

    def _frame_to_screen_point(self, px: int, py: int) -> tuple[float, float]:
        if not self.last_frame_size or not self.last_frame_rect:
            return float(px), float(py)
        fw, fh = self.last_frame_size
        r = self.last_frame_rect
        return r["x"] + (px / max(1, fw)) * r["w"], r["y"] + (py / max(1, fh)) * r["h"]

    def _pointer_frame(self, view: dict | None) -> tuple[Image.Image, dict]:
        # Always recapture. Compare the compressed bytes before decoding or patchifying.
        jpeg, rect = _capture_screen(view)
        previous = self._pointer_capture
        if previous is not None and rect == previous[1] and jpeg == previous[0]:
            return previous[2], rect
        with Image.open(io.BytesIO(jpeg)) as source:
            img = source.convert("RGB")
        self._pointer_capture = (jpeg, rect, img)
        self.frame_version += 1
        return img, rect

    def _run_pointer(self, instruction: str, view: dict | None, timeout_s: float) -> str:
        self._ensure_engine()
        assert self.client is not None and self.tok is not None
        img, rect = self._pointer_frame(view)
        orig_w, orig_h = img.size
        logical_1x = (orig_w > rect["w"] * 1.5) or (orig_w > 2200 or orig_h > 1400)

        cursor = (0.5, 0.5)
        t0 = time.perf_counter()
        steps_used = 0
        final_gesture = "up"
        final_pt = (rect["x"] + rect["w"] * 0.5, rect["y"] + rect["h"] * 0.5)

        for _ in range(self.max_steps):
            if time.perf_counter() - t0 >= timeout_s:
                break
            res, _, _ = self.client.infer(
                self.tok,
                img,
                instruction,
                cursor,
                frame_cache=self.frame_cache,
                fovea_crop_px=self.fovea_crop,
                fovea_render_px=self.fovea_render,
                include_fovea=True,
                n_states=self.n_states,
                logical_1x=logical_1x,
                states_history=None,
                frame_version=self.frame_version,
                use_delta=True,
            )
            confirmed, final_xy, final_g_idx, _, _, _, gate_reason, _, _ = evaluate_click_gate(
                self.client,
                self.tok,
                img,
                instruction,
                cursor,
                res,
                frame_cache=self.frame_cache,
                n_states=self.n_states,
                logical_1x=logical_1x,
                click_gate=self.click_gate,
                settle_px=self.settle_px,
                min_click_prob=self.min_click_prob,
                confirm_crop=128,
                confirm_render=384,
                frame_version=self.frame_version,
                states_history=None,
            )
            steps_used += 1
            cursor = (max(0.0, min(1.0, float(final_xy[0]))), max(0.0, min(1.0, float(final_xy[1]))))
            sx = rect["x"] + cursor[0] * rect["w"]
            sy = rect["y"] + cursor[1] * rect["h"]
            final_pt = (sx, sy)
            final_gesture = GESTURE_NAMES[final_g_idx] if 0 <= final_g_idx < len(GESTURE_NAMES) else "up"
            _cg_move(sx, sy)

            if final_g_idx in CLICK_GESTURES and confirmed:
                if final_gesture == "double_click":
                    _cg_click(sx, sy, "left", 2)
                elif final_gesture == "right_click":
                    _cg_click(sx, sy, "right", 1)
                else:
                    _cg_click(sx, sy, "left", 1)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return f"pointer({instruction!r}): {final_gesture} at ({sx:.0f}, {sy:.0f}) in {steps_used} steps ({elapsed_ms:.0f} ms, {gate_reason})"
            if final_gesture == "scroll_up":
                _cg_scroll(sx, sy, 4)
            elif final_gesture == "scroll_down":
                _cg_scroll(sx, sy, -4)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return f"pointer({instruction!r}): ended ({final_gesture}) at ({final_pt[0]:.0f}, {final_pt[1]:.0f}) in {steps_used} steps ({elapsed_ms:.0f} ms)"

    def handle_act(self, arguments: dict) -> list[dict]:
        actions = arguments.get("actions") or []
        watch = arguments.get("watch")
        wait_s = float(arguments.get("wait_s", 0.0) or 0.0)

        opened = not self.session_open
        self.session_open = True
        news: list[str] = []

        for act in actions:
            tool = act.get("tool")
            aid = act.get("id", "step")
            if tool == "pointer":
                msg = self._run_pointer(
                    str(act.get("instruction", "")),
                    act.get("view") if isinstance(act.get("view"), dict) else None,
                    float(act.get("timeout_s", 15.0)),
                )
                news.append(f"{aid}: {msg}")
            elif tool == "click":
                sx, sy = self._frame_to_screen_point(int(act["x"]), int(act["y"]))
                _cg_click(sx, sy, str(act.get("button", "left")), int(act.get("count", 1)))
                news.append(f"{aid}: clicked ({sx:.0f}, {sy:.0f})")
            elif tool == "drag":
                x1, y1 = self._frame_to_screen_point(int(act["x"]), int(act["y"]))
                x2, y2 = self._frame_to_screen_point(int(act["to_x"]), int(act["to_y"]))
                _cg_drag(x1, y1, x2, y2)
                news.append(f"{aid}: dragged ({x1:.0f},{y1:.0f})->({x2:.0f},{y2:.0f})")
            elif tool == "move":
                sx, sy = self._frame_to_screen_point(int(act["x"]), int(act["y"]))
                _cg_move(sx, sy)
                news.append(f"{aid}: moved to ({sx:.0f}, {sy:.0f})")
            elif tool == "scroll":
                sx, sy = self._frame_to_screen_point(int(act["x"]), int(act["y"]))
                _cg_scroll(sx, sy, int(act.get("notches", -3)))
                news.append(f"{aid}: scrolled {act.get('notches', -3)} at ({sx:.0f}, {sy:.0f})")
            elif tool == "type":
                _type_text(str(act.get("text", "")))
                news.append(f"{aid}: typed {len(str(act.get('text', '')))} chars")
            elif tool == "key":
                _press_keys(list(act.get("keys") or []))
                news.append(f"{aid}: pressed {act.get('keys')}")
            elif tool == "wait":
                secs = max(0.0, min(30.0, float(act.get("seconds", 0.5))))
                time.sleep(secs)
                news.append(f"{aid}: waited {secs:.2f} s")
            self.actions_played += 1

        if wait_s > 0 and not actions:
            time.sleep(min(wait_s, 5.0))

        # The response must show the fresh post-action frame, even on a pointer cache hit.
        jpeg, rect = _capture_screen(watch if isinstance(watch, dict) else None)
        with Image.open(io.BytesIO(jpeg)) as source:
            width, height = source.size
            if not self.native_jpeg:
                buf = io.BytesIO()
                source.convert("RGB").save(buf, format="JPEG", quality=75)
                jpeg = buf.getvalue()
        self.last_frame_size = (width, height)
        self.last_frame_rect = rect

        lines = ["session: live (faster-dexter Metal 16 Hz)"]
        lines.extend(f"news: {n}" for n in news)
        lines.append("playing: nothing")
        lines.append(
            f"frame: {width}x{height} pixels showing {rect['w']}x{rect['h']} at ({rect['x']}, {rect['y']}) "
            "in screen points. x and y of click, drag, move and scroll are pixels of this frame"
        )
        if opened:
            dw, dh = _main_display_points()
            lines.append(f"display 0: {dw}x{dh} at (0, 0)")

        return [
            {"type": "text", "text": "\n".join(lines)},
            {"type": "image", "data": base64.b64encode(jpeg).decode("ascii"), "mimeType": "image/jpeg"},
        ]

    def handle_close(self) -> list[dict]:
        if not self.session_open:
            return [{"type": "text", "text": "no session was open"}]
        self.session_open = False
        self._pointer_capture = None
        self.frame_cache.clear()
        played = self.actions_played
        self.actions_played = 0
        return [{"type": "text", "text": f"session closed ({played} actions played)"}]

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None


def write_rpc(msg: dict):
    sys.stdout.write(json.dumps(msg, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main():
    p = argparse.ArgumentParser(description="Drop-in MCP server for faster-dexter (Steelman-Labs/dexter compatible)")
    add_frame_limit_argument(p)
    p.add_argument("--native-jpeg", action="store_true",
                   help="Return the captured JPEG without re-encoding (may increase response size)")
    p.add_argument("--bin", default="./faster_dexter")
    p.add_argument("--model", default="models/Dexter-1-0.8B")
    p.add_argument("--gemm-mode", type=int, default=1)
    p.add_argument("--click-gate", choices=["off", "settle", "hires"], default="settle")
    args = p.parse_args()

    srv = DexterMcpServer(
        bin_path=args.bin,
        model_path=args.model,
        gemm_mode=args.gemm_mode,
        max_frame_pixels=args.max_frame_pixels,
        native_jpeg=args.native_jpeg,
        click_gate=args.click_gate,
    )
    try:
        for raw in sys.stdin:
            raw = raw.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
            except json.JSONDecodeError:
                continue

            req_id = req.get("id")
            method = req.get("method", "")
            params = req.get("params") or {}

            if method == "initialize":
                write_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": MCP_PROTOCOL_VERSION,
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "faster-dexter", "version": "0.1.0"},
                        },
                    }
                )
            elif method == "notifications/initialized":
                continue
            elif method == "ping":
                write_rpc({"jsonrpc": "2.0", "id": req_id, "result": {}})
            elif method == "tools/list":
                write_rpc({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFINITIONS}})
            elif method == "tools/call":
                name = params.get("name")
                arguments = params.get("arguments") or {}
                try:
                    if name == "act":
                        content = srv.handle_act(arguments)
                    elif name == "close":
                        content = srv.handle_close()
                    else:
                        raise ValueError(f"Unknown tool: {name}")
                    write_rpc({"jsonrpc": "2.0", "id": req_id, "result": {"content": content, "isError": False}})
                except Exception as exc:
                    write_rpc(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [{"type": "text", "text": f"error: {exc}"}],
                                "isError": True,
                            },
                        }
                    )
            elif req_id is not None:
                write_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Method not found: {method}"},
                    }
                )
    finally:
        srv.close()


if __name__ == "__main__":
    main()
