#!/usr/bin/env python3
"""
Local WebSocket bridge connecting the Dexter Chrome MV3 extension to `./inkling_dexter --daemon`.

Usage:
    .venv-mlx/bin/python scripts/dexter_chrome_bridge.py \
        --bin ./inkling_dexter \
        --model models/Dexter-1-0.8B \
        --port 8765
"""

import argparse
import asyncio
import base64
import hashlib
import io
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field

from PIL import Image
from tokenizers import Tokenizer
import websockets

# Allow importing directly from scripts/dexter_macos_test.py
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


@dataclass
class SessionState:
    frame_cache: dict = field(default_factory=dict)
    states_history: list[tuple[float, float]] = field(default_factory=list)
    cursor_xy: tuple[float, float] = (0.5, 0.5)
    step_idx: int = 0
    last_pil_img: Image.Image | None = None
    last_frame_hash: str | None = None
    last_frame_version: int = 0

    def reset(self, cursor_xy: tuple[float, float] = (0.5, 0.5)):
        self.states_history = [cursor_xy]
        self.cursor_xy = cursor_xy
        self.step_idx = 0


class DexterBridgeServer:
    def __init__(
        self,
        bin_path: str,
        model_path: str,
        gemm_mode: int | None = 1,
        no_cache: bool = False,
        default_crop: int = 128,
        default_render: int = 192,
        default_n_states: int = 8,
        default_click_gate: str = "settle",
        default_settle_px: float = 16.0,
        default_min_click_prob: float = 0.35,
        default_confirm_crop: int = 128,
        default_confirm_render: int = 384,
        max_frame_pixels: int = MAX_PIXELS,
    ):
        self.bin_path = bin_path
        self.model_path = model_path
        self.default_crop = default_crop
        self.default_render = default_render
        self.default_n_states = default_n_states
        self.default_click_gate = default_click_gate
        self.default_settle_px = default_settle_px
        self.default_min_click_prob = default_min_click_prob
        self.default_confirm_crop = default_confirm_crop
        self.default_confirm_render = default_confirm_render

        tok_path = os.path.join(model_path, "processor", "tokenizer.json")
        if not os.path.exists(tok_path):
            raise FileNotFoundError(f"Tokenizer not found: {tok_path}")

        print(f"[dexter-bridge] loading tokenizer from {tok_path} ...", flush=True)
        self.tok = Tokenizer.from_file(tok_path)

        print(f"[dexter-bridge] starting {bin_path} --model {model_path} --daemon ...", flush=True)
        t0 = time.perf_counter()
        self.client = DexterDaemonClient(bin_path, model_path, gemm_mode=gemm_mode, no_cache=no_cache, max_frame_pixels=max_frame_pixels)
        load_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[dexter-bridge] daemon READY in {load_ms:.0f} ms", flush=True)

        self.infer_lock = asyncio.Lock()
        self.sessions: dict[str, SessionState] = {}

    def get_session(self, session_id: str) -> SessionState:
        sess = self.sessions.get(session_id)
        if sess is None:
            sess = SessionState()
            self.sessions[session_id] = sess
        return sess

    def _run_step_sync(self, sess: SessionState, msg: dict) -> dict:
        t_start = time.perf_counter()

        prompt = str(msg.get("prompt", "")).strip()
        if not prompt:
            return {"type": "error", "error": "empty_prompt"}

        viewport_w = float(msg.get("viewport_w") or 1280)
        viewport_h = float(msg.get("viewport_h") or 720)
        dpr = float(msg.get("dpr") or 1.0)
        reuse_frame = bool(msg.get("reuse_frame", False))
        image_b64 = msg.get("image_b64")

        t_dec0 = time.perf_counter()
        if image_b64:
            if "," in image_b64[:64]:
                image_b64 = image_b64.split(",", 1)[1]
            raw_bytes = base64.b64decode(image_b64)
            frame_hash = hashlib.blake2b(raw_bytes, digest_size=12).hexdigest()
            if frame_hash == sess.last_frame_hash and sess.last_pil_img is not None:
                pil_img = sess.last_pil_img
            else:
                pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                sess.last_pil_img = pil_img
                sess.last_frame_hash = frame_hash
                sess.last_frame_version += 1
        elif reuse_frame and sess.last_pil_img is not None:
            pil_img = sess.last_pil_img
        else:
            return {"type": "error", "error": "missing_image"}
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0

        orig_w, orig_h = pil_img.size
        # Detect Retina/HiDPI capture vs CSS viewport
        logical_1x = (dpr >= 1.5) or (orig_w > viewport_w * 1.5) or (orig_w > 2200 or orig_h > 1400)

        if "cursor_xy" in msg and isinstance(msg["cursor_xy"], list) and len(msg["cursor_xy"]) == 2:
            cursor_xy = (
                max(0.0, min(1.0, float(msg["cursor_xy"][0]))),
                max(0.0, min(1.0, float(msg["cursor_xy"][1]))),
            )
        else:
            cursor_xy = sess.cursor_xy

        if not sess.states_history:
            sess.states_history.append(cursor_xy)

        fovea_crop = int(msg.get("fovea_crop") or self.default_crop)
        fovea_render = int(msg.get("fovea_render") or self.default_render)
        n_states = int(msg.get("n_states") or self.default_n_states)
        click_gate = str(msg.get("click_gate") or self.default_click_gate)
        settle_px = float(msg.get("settle_px") if msg.get("settle_px") is not None else self.default_settle_px)
        min_click_prob = float(
            msg.get("min_click_prob") if msg.get("min_click_prob") is not None else self.default_min_click_prob
        )
        confirm_crop = int(msg.get("confirm_crop") or self.default_confirm_crop)
        confirm_render = int(msg.get("confirm_render") or self.default_confirm_render)

        res, wall_ms, pkt_bytes = self.client.infer(
            self.tok,
            pil_img,
            prompt,
            cursor_xy,
            frame_cache=sess.frame_cache,
            fovea_crop_px=fovea_crop,
            fovea_render_px=fovea_render,
            include_fovea=True,
            n_states=n_states,
            logical_1x=logical_1x,
            states_history=None,
            frame_version=sess.last_frame_version,
            use_delta=True,
        )

        if "error" in res:
            return {"type": "error", "error": res["error"]}

        confirmed, final_xy, final_g_idx, final_res, confirm_ms, hires_checks, gate_reason, jump_logical, g_prob = (
            evaluate_click_gate(
                self.client,
                self.tok,
                pil_img,
                prompt,
                cursor_xy,
                res,
                frame_cache=sess.frame_cache,
                n_states=n_states,
                logical_1x=logical_1x,
                click_gate=click_gate,
                settle_px=settle_px,
                min_click_prob=min_click_prob,
                confirm_crop=confirm_crop,
                confirm_render=confirm_render,
                frame_version=sess.last_frame_version,
                states_history=None,
            )
        )

        px, py = final_xy
        px = max(0.0, min(1.0, float(px)))
        py = max(0.0, min(1.0, float(py)))

        sess.cursor_xy = (px, py)
        sess.states_history.append((px, py))
        if len(sess.states_history) > 64:
            sess.states_history = sess.states_history[-64:]
        sess.step_idx += 1

        gesture_name = GESTURE_NAMES[final_g_idx] if 0 <= final_g_idx < len(GESTURE_NAMES) else f"g{final_g_idx}"
        is_click = final_g_idx in CLICK_GESTURES
        # A rejected high-resolution check may have changed the gesture to a scroll/hold.
        # It can refine the cursor position, but never authorize a different action.
        execute_gesture = confirmed if is_click else (final_g_idx != 0 and gate_reason != "hires_rejected")

        # Compute CSS viewport coordinates directly from the captured image size and DPR.
        # Chrome/Brave's "started debugging this browser" infobar shrinks the viewport height
        # right after debugger.attach (after getViewportMetrics ran), so orig_h / dpr is exact.
        actual_css_w = (orig_w / dpr) if dpr > 0 else viewport_w
        actual_css_h = (orig_h / dpr) if dpr > 0 else viewport_h
        css_x = px * actual_css_w
        css_y = py * actual_css_h

        task_status = final_res.get("task_status", [0.0, 0.0, 0.0])
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return {
            "type": "step_result",
            "step": sess.step_idx,
            "pointer_xy": [px, py],
            "css_xy": [round(css_x, 2), round(css_y, 2)],
            "image_size": [orig_w, orig_h],
            "gesture": gesture_name,
            "gesture_id": final_g_idx,
            "is_click": is_click,
            "execute_gesture": execute_gesture,
            "gate_reason": gate_reason,
            "jump_px": round(jump_logical, 2),
            "gesture_prob": round(g_prob, 4),
            "click_prob": round(float(final_res.get("click_prob", 0.0)), 4),
            "gesture_probs": final_res.get("gesture_probs", []),
            "task_status": task_status,
            "hires_checks": hires_checks,
            "packet_bytes": pkt_bytes,
            "timings": {
                "decode_ms": round(decode_ms, 2),
                "prep_ms": round(float(res.get("prep_ms", 0.0)), 2),
                "engine_ms": round(float(res.get("total_ms", 0.0)), 2),
                "confirm_ms": round(float(confirm_ms), 2),
                "wall_infer_ms": round(float(wall_ms), 2),
                "total_ms": round(total_ms, 2),
                "vit_frame_ms": round(float(res.get("vit_frame_ms", 0.0)), 2),
                "vit_fovea_ms": round(float(res.get("vit_fovea_ms", 0.0)), 2),
                "decoder_ms": round(float(res.get("decoder_ms", 0.0)), 2),
                "cache_hit": bool(res.get("cache_hit", False)),
                "vit_frame_hit": bool(res.get("vit_frame_hit", False)),
                "vit_fovea_hit": bool(res.get("vit_fovea_hit", False)),
                "prefix_hit": bool(res.get("prefix_hit", False)),
            },
        }

    async def handle_ws(self, ws):
        peer = getattr(ws, "remote_address", ("?", 0))
        session_id = f"ws-{id(ws)}"
        sess = self.get_session(session_id)
        print(f"[dexter-bridge] client connected: {peer} ({session_id})", flush=True)
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    await ws.send(json.dumps({"type": "error", "error": "invalid_json"}))
                    continue

                mtype = msg.get("type", "")
                if mtype == "ping":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "pong",
                                "ready": True,
                                "model": os.path.basename(self.model_path.rstrip("/")),
                                "defaults": {
                                    "fovea_crop": self.default_crop,
                                    "fovea_render": self.default_render,
                                    "n_states": self.default_n_states,
                                    "click_gate": self.default_click_gate,
                                    "settle_px": self.default_settle_px,
                                    "min_click_prob": self.default_min_click_prob,
                                },
                            }
                        )
                    )
                elif mtype == "reset":
                    cxy = msg.get("cursor_xy", [0.5, 0.5])
                    cursor = (
                        max(0.0, min(1.0, float(cxy[0]))),
                        max(0.0, min(1.0, float(cxy[1]))),
                    )
                    sess.reset(cursor)
                    await ws.send(json.dumps({"type": "reset_ok", "cursor_xy": [cursor[0], cursor[1]]}))
                elif mtype == "step":
                    async with self.infer_lock:
                        out = await asyncio.to_thread(self._run_step_sync, sess, msg)
                    await ws.send(json.dumps(out))
                else:
                    await ws.send(json.dumps({"type": "error", "error": f"unknown_type:{mtype}"}))
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            self.sessions.pop(session_id, None)
            print(f"[dexter-bridge] client disconnected: {peer} ({session_id})", flush=True)

    def close(self):
        self.client.close()


async def main_async(args):
    server = DexterBridgeServer(
        bin_path=args.bin,
        model_path=args.model,
        gemm_mode=args.gemm_mode,
        max_frame_pixels=args.max_frame_pixels,
        no_cache=args.no_cache,
        default_crop=args.fovea_crop,
        default_render=args.fovea_render,
        default_n_states=args.n_states,
        default_click_gate=args.click_gate,
        default_settle_px=args.settle_px,
        default_min_click_prob=args.min_click_prob,
        default_confirm_crop=args.confirm_crop,
        default_confirm_render=args.confirm_render,
    )
    try:
        async with websockets.serve(
            server.handle_ws,
            args.host,
            args.port,
            max_size=32 * 1024 * 1024,
            ping_interval=20,
            ping_timeout=20,
        ):
            print(f"[dexter-bridge] listening on ws://{args.host}:{args.port}", flush=True)
            await asyncio.Future()  # run forever
    finally:
        server.close()


def main():
    p = argparse.ArgumentParser(description="Local WebSocket bridge for inkling_dexter Chrome extension")
    add_frame_limit_argument(p)
    p.add_argument("--bin", default="./faster_dexter", help="Path to faster_dexter binary")
    p.add_argument("--model", default="models/Dexter-1-0.8B", help="Path to Dexter-1-0.8B model dir")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p.add_argument("--gemm-mode", type=int, default=1, help="Metal GEMM mode (default: 1)")
    p.add_argument("--no-cache", action="store_true", help="Disable recurrent prefix cache")
    p.add_argument("--fovea-crop", type=int, default=128)
    p.add_argument("--fovea-render", type=int, default=192)
    p.add_argument("--n-states", type=int, default=8)
    p.add_argument("--click-gate", choices=["off", "settle", "hires"], default="settle")
    p.add_argument("--settle-px", type=float, default=16.0)
    p.add_argument("--min-click-prob", type=float, default=0.35)
    p.add_argument("--confirm-crop", type=int, default=128)
    p.add_argument("--confirm-render", type=int, default=384)
    args = p.parse_args()

    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        print("\n[dexter-bridge] shutting down.", flush=True)


if __name__ == "__main__":
    main()
