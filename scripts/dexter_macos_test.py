#!/usr/bin/env python3
"""
macOS dry-run & cached-prefix loop test for faster_dexter --daemon.

Captures the live screen via `screencapture -x` (or uses `--image`),
builds Dexter-1 DXFR packets, queries `./faster_dexter --daemon`,
prints step timings & cache_hit status, and draws a red crosshair at
the predicted `(x, y)` coordinate onto `--out`.
"""

import argparse
import hashlib
import math
import json
import os
import statistics
import struct
import subprocess
import tempfile
import time
import numpy as np
from PIL import Image, ImageDraw
from tokenizers import Tokenizer

PIXEL_MEAN_XY = np.array([650.0169387569567, 382.25309131441554], dtype=np.float32)
PIXEL_SCALE_PX = 296.3851072094528
VISION_START_ID = 248053
VISION_END_ID = 248054
PATCH_SIZE = 16
TEMPORAL_PATCH = 2
MERGE_SIZE = 2
FACTOR = 32
MIN_PIXELS = 65536
MAX_PIXELS = 518400
FOVEA_CROP_PX = 224
FOVEA_RENDER_PX = 672
ACTION_OFFSET = 2
CHUNK_SIZE = 4
N_STATES = 60

GESTURE_NAMES = [
    "up",
    "hold",
    "click",
    "double_click",
    "right_click",
    "scroll_up",
    "scroll_down",
]
CLICK_GESTURES = {2, 3, 4}

# Global timestamp token ID cache keyed by (id(tok), N_STATES, ACTION_OFFSET, CHUNK_SIZE, float(dt))
_TS_TOKEN_CACHE = {}


def add_frame_limit_argument(parser: argparse.ArgumentParser):
    def frame_limit(value: str) -> int:
        limit = int(value)
        if not MIN_PIXELS <= limit <= MAX_PIXELS:
            raise argparse.ArgumentTypeError(f"expected {MIN_PIXELS}..{MAX_PIXELS} pixels")
        return limit

    parser.add_argument(
        "--max-frame-pixels", type=frame_limit, default=MAX_PIXELS,
        help=f"Full-frame pixel budget before patch alignment (default {MAX_PIXELS}, try 425984 for speed)",
    )


def smart_resize(height: int, width: int, factor: int = FACTOR, min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS):
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def flat_patchify(imgs_tchw: np.ndarray):
    t, c, h, w = imgs_tchw.shape
    if t == 1:
        # A still image fills both temporal planes. Copy only into the final patch layout.
        imgs_tchw = np.broadcast_to(imgs_tchw, (TEMPORAL_PATCH, c, h, w))
    gh, gw = h // PATCH_SIZE, w // PATCH_SIZE
    x = imgs_tchw.reshape(TEMPORAL_PATCH, c, gh // MERGE_SIZE, MERGE_SIZE, PATCH_SIZE, gw // MERGE_SIZE, MERGE_SIZE, PATCH_SIZE)
    flat = x.transpose(2, 5, 3, 6, 1, 0, 4, 7).reshape(gh * gw, c * TEMPORAL_PATCH * PATCH_SIZE * PATCH_SIZE)
    return np.ascontiguousarray(flat, dtype=np.float32), gh, gw


def image_patches(image: Image.Image, size: tuple[int, int]):
    pixels = np.array(image.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    # Match the original float32 rounding at each step without allocating temporaries.
    pixels /= 255.0
    pixels -= 0.5
    pixels /= 0.5
    return flat_patchify(pixels.transpose(2, 0, 1)[None])


def build_patch_geometry(grid_h: int, grid_w: int, box: np.ndarray):
    ys = np.repeat(np.arange(grid_h, dtype=np.float32), grid_w)
    xs = np.tile(np.arange(grid_w, dtype=np.float32), grid_h)
    xy = np.stack([xs, ys], axis=1)
    size = np.array([box[2] / grid_w, box[3] / grid_h], dtype=np.float32)
    centres = box[:2] + (xy + 0.5) * size
    sizes = np.broadcast_to(size, (grid_h * grid_w, 2)).copy()
    return centres, sizes


def patch_under(points_xy: np.ndarray, grid_h: int, grid_w: int):
    cr = np.floor(np.clip(points_xy, 0.0, 1.0) * np.array([grid_w, grid_h], dtype=np.float32)).astype(np.int32)
    cr = np.minimum(cr, np.array([grid_w - 1, grid_h - 1], dtype=np.int32))
    return cr[:, ::-1]


def build_packet(
    tok: Tokenizer,
    pil_img: Image.Image,
    prompt: str,
    cursor_xy: tuple[float, float],
    frame_cache: dict | None = None,
    fovea_crop_px: int = FOVEA_CROP_PX,
    fovea_render_px: int = FOVEA_RENDER_PX,
    include_fovea: bool = True,
    n_states: int = N_STATES,
    logical_1x: bool = True,
    states_history: list[tuple[float, float]] | None = None,
    use_delta: bool = False,
    last_sent_frame_key: int | None = None,
    last_sent_fovea_key: int | None = None,
    frame_version: int | str | None = None,
    max_frame_pixels: int = MAX_PIXELS,
) -> tuple[bytes, int, int]:
    task_str = prompt if prompt.endswith("\n") else prompt + "\n"
    orig_w, orig_h = pil_img.size
    retina_scale = 2.0 if (logical_1x and (orig_w > 2200 or orig_h > 1400)) else 1.0
    logical_w = orig_w / retina_scale
    logical_h = orig_h / retina_scale

    raw_digest = None
    frame_hit = False
    grid_h_px, grid_w_px = smart_resize(orig_h, orig_w, max_pixels=max_frame_pixels)
    if (frame_cache is not None and frame_cache.get("size") == (orig_w, orig_h)
            and frame_cache.get("grid") == (grid_h_px, grid_w_px)):
        if frame_version is not None:
            frame_hit = frame_cache.get("frame_version") == frame_version
        elif frame_cache.get("frame_version") is None:
            raw_digest = hashlib.blake2b(pil_img.tobytes(), digest_size=8).digest()
            frame_hit = frame_cache.get("raw_digest") == raw_digest

    if frame_hit:
        frame_patches = frame_cache["patches"]
        f_gh, f_gw = frame_cache["gh"], frame_cache["gw"]
        frame_key = frame_cache["frame_key"]
    else:
        if frame_version is None and raw_digest is None:
            raw_digest = hashlib.blake2b(pil_img.tobytes(), digest_size=8).digest()
        frame_patches, f_gh, f_gw = image_patches(pil_img, (grid_w_px, grid_h_px))
        digest = hashlib.blake2b(frame_patches, digest_size=8).digest()
        frame_key = int.from_bytes(digest, "little") or 1
        if frame_cache is not None:
            frame_cache["size"] = (orig_w, orig_h)
            frame_cache["grid"] = (grid_h_px, grid_w_px)
            frame_cache["frame_version"] = frame_version
            frame_cache["raw_digest"] = raw_digest
            frame_cache["patches"] = frame_patches
            frame_cache["gh"] = f_gh
            frame_cache["gw"] = f_gw
            frame_cache["frame_key"] = frame_key

    frame_mh, frame_mw = f_gh // MERGE_SIZE, f_gw // MERGE_SIZE

    fovea_key = 0
    if include_fovea:
        crop_phys = max(1, min(orig_w, orig_h, int(round(fovea_crop_px * retina_scale))))
        cx_px = int(round(cursor_xy[0] * orig_w))
        cy_px = int(round(cursor_xy[1] * orig_h))
        x0 = max(0, min(cx_px - crop_phys // 2, orig_w - crop_phys))
        y0 = max(0, min(cy_px - crop_phys // 2, orig_h - crop_phys))
        fovea_box = np.array([x0 / orig_w, y0 / orig_h, crop_phys / orig_w, crop_phys / orig_h], dtype=np.float32)
        crop_im = pil_img.crop((x0, y0, x0 + crop_phys, y0 + crop_phys))
        h_fov = hashlib.blake2b(digest_size=8)
        h_fov.update(struct.pack("<4I", x0, y0, crop_phys, int(fovea_render_px)))
        h_fov.update(crop_im.tobytes())
        fovea_key = int.from_bytes(h_fov.digest(), "little") or 1
        if use_delta and fovea_key == last_sent_fovea_key:
            fovea_patches = np.empty(0, dtype=np.float32)
            fv_gh = int(fovea_render_px) // PATCH_SIZE
            fv_gw = int(fovea_render_px) // PATCH_SIZE
        else:
            fovea_patches, fv_gh, fv_gw = image_patches(crop_im, (fovea_render_px, fovea_render_px))
        fovea_mh, fovea_mw = fv_gh // MERGE_SIZE, fv_gw // MERGE_SIZE
    else:
        fv_gh, fv_gw = 0, 0
        fovea_patches = np.empty(0, dtype=np.float32)
        fovea_mh, fovea_mw = 0, 0
        fovea_box = np.zeros(4, dtype=np.float32)

    n_states = max(1, int(n_states))
    states = np.zeros((n_states, 5), dtype=np.float32)
    if states_history and len(states_history) > 0:
        hist = states_history[-n_states:]
        pad = n_states - len(hist)
        for i in range(pad):
            states[i, 0] = hist[0][0]
            states[i, 1] = hist[0][1]
        for i, (hx, hy) in enumerate(hist):
            states[pad + i, 0] = hx
            states[pad + i, 1] = hy
    else:
        states[:, 0] = cursor_xy[0]
        states[:, 1] = cursor_xy[1]
    state_norm = 2.0 * states - 1.0
    states_proj = state_norm.copy()
    states_proj[:, 0] = (states[:, 0] * logical_w - PIXEL_MEAN_XY[0]) / PIXEL_SCALE_PX
    states_proj[:, 1] = (states[:, 1] * logical_h - PIXEL_MEAN_XY[1]) / PIXEL_SCALE_PX

    obs_dt = np.linspace(0.0, 1.0, n_states, dtype=np.float32) if n_states > 1 else np.array([1.0], dtype=np.float32)
    prompt_ids = tok.encode(task_str, add_special_tokens=False).ids
    prompt_len = len(prompt_ids)

    tok_id_val = id(tok)
    ts_cache_key_base = (tok_id_val, n_states, ACTION_OFFSET, CHUNK_SIZE)

    text_tok_chunks = [np.array(prompt_ids, dtype=np.uint32)]
    text_tok_count = len(prompt_ids)

    p_len = len(prompt_ids)
    p_segments = np.zeros(p_len, dtype=np.uint8)
    p_indices = np.arange(p_len, dtype=np.uint32)
    p_pos0 = np.arange(p_len, dtype=np.int32)
    p_pos1 = np.arange(p_len, dtype=np.int32)
    p_pos2 = np.arange(p_len, dtype=np.int32)
    p_img_pos = np.zeros((p_len, 2), dtype=np.float32)
    p_img_sz = np.zeros((p_len, 2), dtype=np.float32)
    cur_pos = p_len

    text_tok_chunks.append(np.array([VISION_START_ID], dtype=np.uint32))
    vs1_segments = np.array([0], dtype=np.uint8)
    vs1_indices = np.array([text_tok_count], dtype=np.uint32)
    text_tok_count += 1
    vs1_pos0 = np.array([cur_pos], dtype=np.int32)
    vs1_pos1 = np.array([cur_pos], dtype=np.int32)
    vs1_pos2 = np.array([cur_pos], dtype=np.int32)
    vs1_img_pos = np.zeros((1, 2), dtype=np.float32)
    vs1_img_sz = np.zeros((1, 2), dtype=np.float32)
    cur_pos += 1

    n_frame_patches = frame_mh * frame_mw
    frame_start_pos = cur_pos
    f_centres, f_sizes = build_patch_geometry(frame_mh, frame_mw, np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32))
    f_r = np.repeat(np.arange(frame_mh, dtype=np.int32), frame_mw)
    f_c = np.tile(np.arange(frame_mw, dtype=np.int32), frame_mh)

    fp_segments = np.full(n_frame_patches, 5, dtype=np.uint8)
    fp_indices = np.arange(n_frame_patches, dtype=np.uint32)
    fp_pos0 = np.full(n_frame_patches, frame_start_pos, dtype=np.int32)
    fp_pos1 = frame_start_pos + f_r
    fp_pos2 = frame_start_pos + f_c
    fp_img_pos = f_centres
    fp_img_sz = f_sizes
    cur_pos += max(frame_mh, frame_mw)

    text_tok_chunks.append(np.array([VISION_END_ID], dtype=np.uint32))
    ve1_segments = np.array([0], dtype=np.uint8)
    ve1_indices = np.array([text_tok_count], dtype=np.uint32)
    text_tok_count += 1
    ve1_pos0 = np.array([cur_pos], dtype=np.int32)
    ve1_pos1 = np.array([cur_pos], dtype=np.int32)
    ve1_pos2 = np.array([cur_pos], dtype=np.int32)
    ve1_img_pos = np.zeros((1, 2), dtype=np.float32)
    ve1_img_sz = np.zeros((1, 2), dtype=np.float32)
    cur_pos += 1

    blocks_seg = [p_segments, vs1_segments, fp_segments, ve1_segments]
    blocks_ind = [p_indices, vs1_indices, fp_indices, ve1_indices]
    blocks_p0 = [p_pos0, vs1_pos0, fp_pos0, ve1_pos0]
    blocks_p1 = [p_pos1, vs1_pos1, fp_pos1, ve1_pos1]
    blocks_p2 = [p_pos2, vs1_pos2, fp_pos2, ve1_pos2]
    blocks_ipos = [p_img_pos, vs1_img_pos, fp_img_pos, ve1_img_pos]
    blocks_isz = [p_img_sz, vs1_img_sz, fp_img_sz, ve1_img_sz]

    if include_fovea:
        text_tok_chunks.append(np.array([VISION_START_ID], dtype=np.uint32))
        vs2_segments = np.array([0], dtype=np.uint8)
        vs2_indices = np.array([text_tok_count], dtype=np.uint32)
        text_tok_count += 1
        vs2_pos0 = np.array([cur_pos], dtype=np.int32)
        vs2_pos1 = np.array([cur_pos], dtype=np.int32)
        vs2_pos2 = np.array([cur_pos], dtype=np.int32)
        vs2_img_pos = np.zeros((1, 2), dtype=np.float32)
        vs2_img_sz = np.zeros((1, 2), dtype=np.float32)
        cur_pos += 1

        n_fovea_patches = fovea_mh * fovea_mw
        f_centres_fov, f_sizes_fov = build_patch_geometry(fovea_mh, fovea_mw, fovea_box)
        f_rc_fov = patch_under(f_centres_fov, frame_mh, frame_mw)

        fv_segments = np.full(n_fovea_patches, 2, dtype=np.uint8)
        fv_indices = np.arange(n_fovea_patches, dtype=np.uint32)
        fv_pos0 = np.full(n_fovea_patches, frame_start_pos, dtype=np.int32)
        fv_pos1 = frame_start_pos + f_rc_fov[:, 0].astype(np.int32)
        fv_pos2 = frame_start_pos + f_rc_fov[:, 1].astype(np.int32)
        fv_img_pos = f_centres_fov
        fv_img_sz = f_sizes_fov
        cur_pos += max(fovea_mh, fovea_mw)

        text_tok_chunks.append(np.array([VISION_END_ID], dtype=np.uint32))
        ve2_segments = np.array([0], dtype=np.uint8)
        ve2_indices = np.array([text_tok_count], dtype=np.uint32)
        text_tok_count += 1
        ve2_pos0 = np.array([cur_pos], dtype=np.int32)
        ve2_pos1 = np.array([cur_pos], dtype=np.int32)
        ve2_pos2 = np.array([cur_pos], dtype=np.int32)
        ve2_img_pos = np.zeros((1, 2), dtype=np.float32)
        ve2_img_sz = np.zeros((1, 2), dtype=np.float32)
        cur_pos += 1

        blocks_seg.extend([vs2_segments, fv_segments, ve2_segments])
        blocks_ind.extend([vs2_indices, fv_indices, ve2_indices])
        blocks_p0.extend([vs2_pos0, fv_pos0, ve2_pos0])
        blocks_p1.extend([vs2_pos1, fv_pos1, ve2_pos1])
        blocks_p2.extend([vs2_pos2, fv_pos2, ve2_pos2])
        blocks_ipos.extend([vs2_img_pos, fv_img_pos, ve2_img_pos])
        blocks_isz.extend([vs2_img_sz, fv_img_sz, ve2_img_sz])

    s_rc = patch_under(states[:, :2], frame_mh, frame_mw)
    for row in range(n_states):
        rows_before = n_states - 1 - row
        if rows_before and ((rows_before - ACTION_OFFSET) % CHUNK_SIZE == 0):
            dt_val = float(obs_dt[row])
            ts_key = ts_cache_key_base + (dt_val,)
            ts_ids = _TS_TOKEN_CACHE.get(ts_key)
            if ts_ids is None:
                ts_ids = np.array(tok.encode(f"<{dt_val:.2f} seconds>", add_special_tokens=False).ids, dtype=np.uint32)
                _TS_TOKEN_CACHE[ts_key] = ts_ids
            ts_len = len(ts_ids)
            text_tok_chunks.append(ts_ids)
            blocks_seg.append(np.zeros(ts_len, dtype=np.uint8))
            blocks_ind.append(np.arange(text_tok_count, text_tok_count + ts_len, dtype=np.uint32))
            text_tok_count += ts_len
            blocks_p0.append(np.arange(cur_pos, cur_pos + ts_len, dtype=np.int32))
            blocks_p1.append(np.arange(cur_pos, cur_pos + ts_len, dtype=np.int32))
            blocks_p2.append(np.arange(cur_pos, cur_pos + ts_len, dtype=np.int32))
            blocks_ipos.append(np.zeros((ts_len, 2), dtype=np.float32))
            blocks_isz.append(np.zeros((ts_len, 2), dtype=np.float32))
            cur_pos += ts_len

        blocks_seg.append(np.array([1], dtype=np.uint8))
        blocks_ind.append(np.array([row], dtype=np.uint32))
        blocks_p0.append(np.array([frame_start_pos], dtype=np.int32))
        blocks_p1.append(np.array([frame_start_pos + int(s_rc[row, 0])], dtype=np.int32))
        blocks_p2.append(np.array([frame_start_pos + int(s_rc[row, 1])], dtype=np.int32))
        blocks_ipos.append(np.zeros((1, 2), dtype=np.float32))
        blocks_isz.append(np.zeros((1, 2), dtype=np.float32))

    head_seg = np.full(4, 4, dtype=np.uint8)
    head_ind = np.arange(4, dtype=np.uint32)
    head_p0 = np.arange(cur_pos, cur_pos + 4, dtype=np.int32)
    head_p1 = np.arange(cur_pos, cur_pos + 4, dtype=np.int32)
    head_p2 = np.arange(cur_pos, cur_pos + 4, dtype=np.int32)
    head_ipos = np.zeros((4, 2), dtype=np.float32)
    head_isz = np.zeros((4, 2), dtype=np.float32)
    cur_pos += 4

    blocks_seg.append(head_seg)
    blocks_ind.append(head_ind)
    blocks_p0.append(head_p0)
    blocks_p1.append(head_p1)
    blocks_p2.append(head_p2)
    blocks_ipos.append(head_ipos)
    blocks_isz.append(head_isz)

    segments = np.concatenate(blocks_seg).astype(np.uint8, copy=False)
    seq_len = len(segments)
    token_ids_padded = np.zeros(seq_len, dtype=np.uint32)
    if text_tok_count > 0:
        token_ids_padded[:text_tok_count] = np.concatenate(text_tok_chunks).astype(np.uint32, copy=False)
    indices = np.concatenate(blocks_ind).astype(np.uint32, copy=False)
    pos0 = np.concatenate(blocks_p0).astype(np.int32, copy=False)
    pos1 = np.concatenate(blocks_p1).astype(np.int32, copy=False)
    pos2 = np.concatenate(blocks_p2).astype(np.int32, copy=False)
    img_pos = np.concatenate(blocks_ipos).astype(np.float32, copy=False)
    img_sz = np.concatenate(blocks_isz).astype(np.float32, copy=False)

    send_frame = (not use_delta) or (frame_key != last_sent_frame_key)
    send_fovea = include_fovea and ((not use_delta) or (fovea_key != last_sent_fovea_key))
    chunks = []
    if use_delta:
        flags = (1 if send_frame else 0) | (2 if send_fovea else 0)
        chunks.append(b"DXFD")
        chunks.append(struct.pack("<IQQ", flags, frame_key, fovea_key))
    else:
        chunks.append(b"DXFR")
    chunks.append(struct.pack("<7I", seq_len, prompt_len, n_states, f_gh, f_gw, fv_gh, fv_gw))
    chunks.append(struct.pack("<5f", *state_norm[-1].tolist()))
    chunks.append(token_ids_padded.tobytes())
    chunks.append(segments.tobytes())
    pad_len = (4 - (seq_len % 4)) % 4
    if pad_len:
        chunks.append(b"\x00" * pad_len)
    chunks.append(indices.tobytes())
    chunks.append(pos0.tobytes())
    chunks.append(pos1.tobytes())
    chunks.append(pos2.tobytes())
    chunks.append(img_pos.tobytes())
    chunks.append(img_sz.tobytes())
    chunks.append(np.ascontiguousarray(states_proj, dtype=np.float32).tobytes())
    # Both patch arrays are contiguous buffers. Let join copy their bytes once.
    if send_frame:
        chunks.append(frame_patches)
    if send_fovea:
        chunks.append(fovea_patches)
    return b"".join(chunks), frame_key, fovea_key


def write_dxfr(
    out_path: str,
    tok: Tokenizer,
    pil_img: Image.Image,
    prompt: str,
    cursor_xy: tuple[float, float],
    frame_cache: dict | None = None,
    fovea_crop_px: int = FOVEA_CROP_PX,
    fovea_render_px: int = FOVEA_RENDER_PX,
    include_fovea: bool = True,
    n_states: int = N_STATES,
    logical_1x: bool = True,
    states_history: list[tuple[float, float]] | None = None,
    frame_version: int | str | None = None,
):
    payload, _, _ = build_packet(
        tok,
        pil_img,
        prompt,
        cursor_xy,
        frame_cache=frame_cache,
        fovea_crop_px=fovea_crop_px,
        fovea_render_px=fovea_render_px,
        include_fovea=include_fovea,
        n_states=n_states,
        logical_1x=logical_1x,
        states_history=states_history,
        use_delta=False,
        frame_version=frame_version,
    )
    with open(out_path, "wb") as f:
        f.write(payload)


class DexterDaemonClient:
    def __init__(self, bin_path: str, model_path: str, gemm_mode: int | None = None,
                 no_cache: bool = False, max_frame_pixels: int = MAX_PIXELS):
        self.max_frame_pixels = max_frame_pixels
        cmd = [bin_path, "--model", model_path, "--daemon"]
        self.no_cache = no_cache
        if no_cache:
            cmd.append("--no-cache")
        if gemm_mode is not None:
            cmd.extend(["--gemm-mode", str(gemm_mode)])
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        assert self.proc.stdout is not None and self.proc.stdin is not None
        ready = self.proc.stdout.readline().decode("utf-8").strip()
        if ready != "READY":
            raise RuntimeError(f"Unexpected daemon handshake: {ready!r}")
        self.last_frame_key: int | None = None
        self.last_fovea_key: int | None = None

    def infer(
        self,
        tok: Tokenizer,
        pil_img: Image.Image,
        prompt: str,
        cursor_xy: tuple[float, float],
        frame_cache: dict,
        fovea_crop_px: int,
        fovea_render_px: int,
        include_fovea: bool,
        n_states: int,
        logical_1x: bool = True,
        states_history: list[tuple[float, float]] | None = None,
        frame_version: int | str | None = None,
        use_delta: bool = True,
    ) -> tuple[dict, float, int]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        t0 = time.perf_counter()
        payload, fk, fvk = build_packet(
            tok,
            pil_img,
            prompt,
            cursor_xy,
            frame_cache=frame_cache,
            fovea_crop_px=fovea_crop_px,
            fovea_render_px=fovea_render_px,
            include_fovea=include_fovea,
            n_states=n_states,
            logical_1x=logical_1x,
            states_history=states_history,
            use_delta=use_delta and not self.no_cache,
            max_frame_pixels=self.max_frame_pixels,
            last_sent_frame_key=self.last_frame_key,
            last_sent_fovea_key=self.last_fovea_key,
            frame_version=frame_version,
        )
        t_prep = (time.perf_counter() - t0) * 1000.0
        header = f"INLINE {len(payload)}\n".encode("ascii")
        self.proc.stdin.write(header)
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()
        res_line = self.proc.stdout.readline().decode("utf-8").strip()
        res = json.loads(res_line)
        if "error" not in res:
            self.last_frame_key = fk
            if include_fovea:
                self.last_fovea_key = fvk
        t_wall = (time.perf_counter() - t0) * 1000.0
        res["wall_ms"] = t_wall
        res["prep_ms"] = t_prep
        return res, t_wall, len(payload)

    def close(self):
        if self.proc.stdin is not None:
            try:
                self.proc.stdin.write(b"QUIT\n")
                self.proc.stdin.flush()
            except BrokenPipeError:
                pass
        self.proc.wait(timeout=5)


def run_benchmark_mode(
    bin_path: str,
    model_path: str,
    prompt: str,
    pil_img: Image.Image,
    crop_px: int,
    render_px: int,
    coarse_first: bool,
    loop_steps: int = 3,
    n_states: int = N_STATES,
    gemm_mode: int | None = None,
    logical_1x: bool = True,
    max_frame_pixels: int = MAX_PIXELS,
):
    tok = Tokenizer.from_file(os.path.join(model_path, "processor/tokenizer.json"))
    client = DexterDaemonClient(bin_path, model_path, gemm_mode=gemm_mode, max_frame_pixels=max_frame_pixels)
    orig_w, orig_h = pil_img.size
    cursor = (0.5, 0.5)
    timings = []
    final_px = (0.0, 0.0)
    frame_cache = {}
    try:
        for step in range(loop_steps):
            inc_fov = not (coarse_first and step == 0)
            res, wall_ms, _ = client.infer(
                tok,
                pil_img,
                prompt,
                cursor,
                frame_cache=frame_cache,
                fovea_crop_px=crop_px,
                fovea_render_px=render_px,
                include_fovea=inc_fov,
                n_states=n_states,
                logical_1x=logical_1x,
                frame_version=1,  # One immutable image and a fresh cache per benchmark.
            )
            timings.append((res["cache_hit"], wall_ms))
            px, py = res["pointer_xy"]
            cursor = (float(px), float(py))
            if step == loop_steps - 1:
                final_px = (px * orig_w, py * orig_h)
    finally:
        client.close()
    return timings, final_px


def p95_rank(vals: list[float]) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(0.95 * len(s)) - 1))
    return s[idx]


def evaluate_click_gate(
    client: DexterDaemonClient,
    tok: Tokenizer,
    pil_img: Image.Image,
    prompt: str,
    cursor: tuple[float, float],
    res: dict,
    frame_cache: dict,
    n_states: int,
    logical_1x: bool,
    click_gate: str,
    settle_px: float,
    min_click_prob: float,
    confirm_crop: int,
    confirm_render: int,
    frame_version: int | str | None = None,
    states_history: list[tuple[float, float]] | None = None,
):
    """Apply click confirmation gating without changing engine outputs when disabled."""
    orig_w, orig_h = pil_img.size
    retina_scale = 2.0 if (logical_1x and (orig_w > 2200 or orig_h > 1400)) else 1.0
    px, py = res["pointer_xy"]
    g_idx = int(res["gesture"])
    jump_logical = math.hypot((px - cursor[0]) * orig_w, (py - cursor[1]) * orig_h) / retina_scale
    g_probs = res.get("gesture_probs")
    g_prob = float(g_probs[g_idx]) if (isinstance(g_probs, list) and 0 <= g_idx < len(g_probs)) else float(res.get("click_prob", 1.0))

    if g_idx not in CLICK_GESTURES:
        return False, (float(px), float(py)), g_idx, res, 0.0, 0, "none", jump_logical, g_prob

    if click_gate == "off":
        return True, (float(px), float(py)), g_idx, res, 0.0, 0, "direct", jump_logical, g_prob

    if jump_logical > settle_px:
        return False, (float(px), float(py)), g_idx, res, 0.0, 0, "inflight", jump_logical, g_prob

    if g_prob < min_click_prob:
        return False, (float(px), float(py)), g_idx, res, 0.0, 0, "low_prob", jump_logical, g_prob

    if click_gate == "settle":
        return True, (float(px), float(py)), g_idx, res, 0.0, 0, "confirmed", jump_logical, g_prob

    hr_res, hr_wall_ms, _ = client.infer(
        tok,
        pil_img,
        prompt,
        (float(px), float(py)),
        frame_cache=frame_cache,
        fovea_crop_px=confirm_crop,
        fovea_render_px=confirm_render,
        include_fovea=True,
        n_states=n_states,
        logical_1x=logical_1x,
        states_history=states_history,
        frame_version=frame_version,
    )
    hpx, hpy = hr_res["pointer_xy"]
    hg = int(hr_res["gesture"])
    hr_shift_logical = math.hypot((hpx - px) * orig_w, (hpy - py) * orig_h) / retina_scale
    hr_probs = hr_res.get("gesture_probs")
    hr_prob = float(hr_probs[hg]) if (isinstance(hr_probs, list) and 0 <= hg < len(hr_probs)) else float(hr_res.get("click_prob", 1.0))
    if hg == g_idx and hr_shift_logical <= settle_px and hr_prob >= min_click_prob:
        return True, (float(hpx), float(hpy)), hg, hr_res, hr_wall_ms, 1, "hires_confirmed", jump_logical, hr_prob
    return False, (float(hpx), float(hpy)), hg, hr_res, hr_wall_ms, 1, "hires_rejected", jump_logical, hr_prob


def run_suite(
    bin_path: str,
    model_path: str,
    pil_img: Image.Image,
    tok: Tokenizer,
    crop_px: int,
    render_px: int,
    n_states: int,
    steps: int = 4,
    gemm_mode: int | None = None,
    logical_1x: bool = True,
    adaptive: bool = False,
    click_gate: str = "off",
    settle_px: float = 16.0,
    min_click_prob: float = 0.35,
    max_steps: int = 6,
    confirm_crop: int = 128,
    confirm_render: int = 384,
    cursor_history: bool = False,
    max_frame_pixels: int = MAX_PIXELS,
):
    orig_w, orig_h = pil_img.size
    client = DexterDaemonClient(bin_path, model_path, gemm_mode=gemm_mode, max_frame_pixels=max_frame_pixels)
    frame_cache = {}

    # 12 real UI targets in 3600x2338 Retina coordinates: (name, category, prompt, bbox_x0y0x1y1)
    suite_targets = [
        ("Shell", "menu", "Click Shell in the top menu bar", (220, 8, 300, 62)),
        ("Window", "menu", "Click Window in the top menu bar", (1035, 8, 1150, 62)),
        ("Help", "menu", "Click Help in the top menu bar", (1170, 8, 1255, 62)),
        ("..saas-landing", "tab", "Click the ..saas-landing tab", (1005, 135, 1505, 195)),
        ("+ tab button", "tab", "Click the + button in the tab bar", (3505, 135, 3598, 195)),
        ("Finder", "dock", "Click the Finder icon in the Dock", (215, 2190, 325, 2310)),
        ("Calendar", "dock", "Click the Fri 11 Calendar icon in the Dock", (599, 2190, 709, 2310)),
        ("System Settings", "dock", "Click the System Settings icon in the Dock", (983, 2190, 1093, 2310)),
        ("Chrome", "dock", "Click the Chrome icon in the Dock", (1169, 2190, 1279, 2310)),
        ("Mail (visual)", "dock_vis", "Click the blue envelope Mail icon on the left side of the Dock", (471, 2190, 581, 2310)),
        ("Telegram (visual)", "dock_vis", "Click the blue paper airplane icon on the right side of the Dock", (2705, 2190, 2815, 2310)),
        ("Safari (visual)", "dock_vis", "Click the blue compass icon on the right side of the Dock", (2961, 2190, 3071, 2310)),
    ]
    bare_comparisons = [
        ("Mail (bare)", "Click the Mail icon in the Dock", (471, 2190, 581, 2310)),
        ("Telegram (bare)", "Click the Telegram icon in the Dock", (2705, 2190, 2815, 2310)),
        ("Safari (bare)", "Click the Safari icon in the Dock", (2961, 2190, 3071, 2310)),
    ]

    moving_wall_ms = []
    moving_eng_ms = []
    stabilized_wall_ms = []
    stabilized_eng_ms = []
    cross_prompt_vit_frame_ms = []
    hits = 0
    first_click_ok_cnt = 0
    early_wrong_click_cnt = 0
    no_click_cnt = 0
    suppressed_clicks_cnt = 0
    hires_checks_cnt = 0
    confirm_wall_ms = []
    episode_wall_ms = []
    time_to_click_ms = []
    steps_used_list = []
    tier_counts = {"vit_frame_hit": 0, "vit_fovea_hit": 0, "prefix_hit": 0, "fovea_slot1_hit": 0}
    eff_steps = max(steps, max_steps) if click_gate != "off" else steps

    try:
        det_pts = []
        for _ in range(5):
            res, _, _ = client.infer(
                tok, pil_img, "Click the Chrome icon in the Dock", (0.5, 0.5),
                frame_cache, crop_px, render_px, True, n_states, logical_1x=logical_1x, frame_version=1,
            )
            px, py = res["pointer_xy"]
            det_pts.append((px * orig_w, py * orig_h))
        max_det_l2 = max(math.hypot(p[0] - det_pts[0][0], p[1] - det_pts[0][1]) for p in det_pts)

        print(
            f"\n[suite] logical_1x={logical_1x} crop={crop_px} render={render_px} n_states={n_states} "
            f"steps={eff_steps} adaptive={adaptive} click_gate={click_gate} settle_px={settle_px:g} "
            f"gemm_mode={gemm_mode} cursor_history={cursor_history}"
        )
        print("| Target | Cat | final | 1st_click | vit_f0 | step1_wall | step1_eng | final_wall | final_px | bbox_err | gesture |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")

        all_runs = [(n, c, p, b, True) for (n, c, p, b) in suite_targets] + [
            (n, "dock_bare", p, b, False) for (n, p, b) in bare_comparisons
        ]

        for idx, (name, cat, prompt, bbox, count_in_main) in enumerate(all_runs):
            cursor = (0.5, 0.5)
            history = [cursor] if cursor_history else None
            prev_jump = 1.0
            last_res = None
            last_xy = cursor
            vit_f0 = 0.0
            step1_wall = 0.0
            step1_eng = 0.0
            final_wall = 0.0
            ep_ms = 0.0
            ep_steps = 0
            click_time_ms = None
            first_click_status = "none"
            x0, y0, x1, y1 = bbox
            for s in range(eff_steps):
                cur_crop = crop_px
                cur_render = render_px
                if adaptive:
                    if s == 0 or prev_jump > 0.08:
                        cur_crop, cur_render = 160, 256
                    else:
                        cur_crop, cur_render = 112, 288
                res, wall_ms, _ = client.infer(
                    tok, pil_img, prompt, cursor,
                    frame_cache, cur_crop, cur_render, True, n_states, logical_1x=logical_1x, frame_version=1,
                    states_history=history,
                )
                ep_ms += wall_ms
                ep_steps += 1
                last_res = res
                if count_in_main:
                    for tk in tier_counts:
                        if res.get(tk):
                            tier_counts[tk] += 1
                px, py = res["pointer_xy"]
                prev_jump = math.hypot(px - cursor[0], py - cursor[1])
                if s == 0:
                    vit_f0 = res["vit_frame_ms"]
                    if idx > 0:
                        cross_prompt_vit_frame_ms.append(vit_f0)
                else:
                    if s == 1:
                        step1_wall = wall_ms
                        step1_eng = res["total_ms"]
                    if count_in_main:
                        if res.get("fovea_slot1_hit") and res.get("vit_fovea_hit") and s >= 2:
                            stabilized_wall_ms.append(wall_ms)
                            stabilized_eng_ms.append(res["total_ms"])
                        else:
                            moving_wall_ms.append(wall_ms)
                            moving_eng_ms.append(res["total_ms"])
                confirmed, next_xy, eff_g, gate_res, hr_ms, hr_n, reason, _, _ = evaluate_click_gate(
                    client, tok, pil_img, prompt, cursor, res, frame_cache, n_states,
                    logical_1x, click_gate, settle_px, min_click_prob, confirm_crop, confirm_render,
                    frame_version=1, states_history=history,
                )
                if hr_n > 0:
                    ep_ms += hr_ms
                    if count_in_main:
                        hires_checks_cnt += hr_n
                        confirm_wall_ms.append(hr_ms)
                last_res = gate_res
                last_xy = next_xy
                final_wall = wall_ms + hr_ms
                if reason in ("inflight", "low_prob", "hires_rejected") and count_in_main:
                    suppressed_clicks_cnt += 1
                fx_s, fy_s = next_xy[0] * orig_w, next_xy[1] * orig_h
                if confirmed and first_click_status == "none":
                    if click_time_ms is None:
                        click_time_ms = ep_ms
                    # All suite prompts request one left click.
                    if eff_g == 2 and (x0 <= fx_s <= x1) and (y0 <= fy_s <= y1):
                        first_click_status = f"HIT@{s}"
                    else:
                        first_click_status = f"MISS@{s}"
                cursor = next_xy
                if history is not None:
                    history.append(cursor)
                if confirmed and click_gate != "off":
                    break

            fx = last_xy[0] * orig_w
            fy = last_xy[1] * orig_h
            in_box = (x0 <= fx <= x1) and (y0 <= fy <= y1)
            dx = max(x0 - fx, 0.0, fx - x1)
            dy = max(y0 - fy, 0.0, fy - y1)
            bbox_err = math.hypot(dx, dy)
            g_idx = int(last_res["gesture"])
            g_name = GESTURE_NAMES[g_idx] if 0 <= g_idx < len(GESTURE_NAMES) else str(g_idx)
            if count_in_main:
                episode_wall_ms.append(ep_ms)
                steps_used_list.append(ep_steps)
                if click_time_ms is not None:
                    time_to_click_ms.append(click_time_ms)
                if in_box:
                    hits += 1
                if first_click_status.startswith("HIT@"):
                    first_click_ok_cnt += 1
                elif first_click_status.startswith("MISS@"):
                    early_wrong_click_cnt += 1
                else:
                    no_click_cnt += 1
            print(
                f"| {name} | {cat} | {'PASS' if in_box else 'FAIL'} | {first_click_status} | {vit_f0:.1f}ms | "
                f"{step1_wall:.1f}ms | {step1_eng:.1f}ms | {final_wall:.1f}ms | "
                f"({fx:.0f}, {fy:.0f}) | {bbox_err:.1f}px | {g_name} |"
            )

        print("\n[suite summary]")
        print(f"  Determinism (5x Chrome cached): max L2 delta = {max_det_l2:.4f} px")
        print(f"  Cross-prompt vit_frame_ms (prompts 1..{len(all_runs)-1}): max = {max(cross_prompt_vit_frame_ms):.2f} ms")
        print(f"  Main 12-target final bbox accuracy: {hits}/{len(suite_targets)} ({100.0 * hits / len(suite_targets):.1f}%)")
        print(f"  First-click breakdown (12 targets): first_click_in_target={first_click_ok_cnt}/12, early_wrong_click={early_wrong_click_cnt}/12, no_click={no_click_cnt}/12")
        print(f"  Per-tier hits (main calls): {tier_counts}")
        if click_gate != "off":
            ep_med = statistics.median(episode_wall_ms) if episode_wall_ms else 0.0
            ttc_med = statistics.median(time_to_click_ms) if time_to_click_ms else 0.0
            avg_steps = statistics.mean(steps_used_list) if steps_used_list else 0.0
            hires_note = f", hires_checks={hires_checks_cnt} (median={statistics.median(confirm_wall_ms):.2f}ms)" if confirm_wall_ms else ""
            print(
                f"  Click gate ({click_gate}, settle_px={settle_px:g}, min_p={min_click_prob:g}): "
                f"suppressed_inflight_clicks={suppressed_clicks_cnt}, avg_steps_used={avg_steps:.2f}, "
                f"median_episode_ms={ep_med:.2f}ms, median_time_to_click_ms={ttc_med:.2f}ms{hires_note}"
            )
        if moving_wall_ms:
            med_w = statistics.median(moving_wall_ms)
            mean_w = statistics.mean(moving_wall_ms)
            p95_w = p95_rank(moving_wall_ms)
            le100 = sum(1 for v in moving_wall_ms if v <= 100.0)
            med_e = statistics.median(moving_eng_ms)
            print(f"  Warm moving step (vit_fovea miss): median_wall={med_w:.2f}ms ({1000.0/med_w:.2f} Hz), mean={mean_w:.2f}ms, p95={p95_w:.2f}ms, <=100ms={le100}/{len(moving_wall_ms)}, median_eng={med_e:.2f}ms")
        if stabilized_wall_ms:
            med_sw = statistics.median(stabilized_wall_ms)
            med_se = statistics.median(stabilized_eng_ms)
            print(f"  Warm stabilized step (slot1+fovea hit): median_wall={med_sw:.2f}ms ({1000.0/med_sw:.2f} Hz), median_eng={med_se:.2f}ms (n={len(stabilized_wall_ms)})")
    finally:
        client.close()


def run_self_test(bin_path: str, model_path: str, pil_img: Image.Image, tok: Tokenizer, max_frame_pixels: int = MAX_PIXELS):
    print("\n[self-test 1] Same-size frame switch & sub-pixel fovea invalidation")
    img_blk = Image.new("RGB", (320, 256), (0, 0, 0))
    img_wht = Image.new("RGB", (320, 256), (255, 255, 255))
    fc = {}
    p1, fk1, fvk1 = build_packet(tok, img_blk, "Click center", (0.5, 0.5), fc, 128, 288, True, 8, use_delta=True)
    fl1 = struct.unpack_from("<I", p1, 4)[0]
    p2, fk2, fvk2 = build_packet(
        tok, img_wht, "Click center", (0.5, 0.5), fc, 128, 288, True, 8,
        use_delta=True, last_sent_frame_key=fk1, last_sent_fovea_key=fvk1,
    )
    fl2 = struct.unpack_from("<I", p2, 4)[0]
    assert fl1 == 3 and fl2 == 3, f"Same-size frame change failed: fl1={fl1}, fl2={fl2}"
    print(f"  [PASS] same-size 320x256 black->white: flags={fl2}, bytes={len(p2)}")

    img_big_blk = Image.new("RGB", (3600, 2338), (0, 0, 0))
    img_big_pix = img_big_blk.copy()
    img_big_pix.putpixel((1800, 1169), (5, 0, 0))
    fc_big = {}
    pb1, fkb1, fvkb1 = build_packet(tok, img_big_blk, "Click center", (0.5, 0.5), fc_big, 128, 288, True, 8, use_delta=True, frame_version=1)
    pb2, fkb2, fvkb2 = build_packet(
        tok, img_big_pix, "Click center", (0.5, 0.5), fc_big, 128, 288, True, 8,
        use_delta=True, last_sent_frame_key=fkb1, last_sent_fovea_key=fvkb1, frame_version=1,
    )
    flb2 = struct.unpack_from("<I", pb2, 4)[0]
    assert (flb2 & 2) != 0 and fvkb2 != fvkb1, f"Sub-pixel fovea edit failed: flb2={flb2}"
    print(f"  [PASS] sub-pixel Retina (1800,1169) r=0->5 even with stale frame_version=1: flags={flb2}, bytes={len(pb2)}")

    p_rep, _, _ = build_packet(
        tok, img_big_pix, "Click center", (0.5, 0.5), fc_big, 128, 288, True, 8,
        use_delta=True, last_sent_frame_key=fkb2, last_sent_fovea_key=fvkb2, frame_version=2,
    )
    fl_rep = struct.unpack_from("<I", p_rep, 4)[0]
    assert fl_rep == 0 and len(p_rep) < 30000, f"Exact repeat failed: fl={fl_rep}, len={len(p_rep)}"
    print(f"  [PASS] exact repeat packet: flags={fl_rep}, bytes={len(p_rep)}")

    print("\n[self-test 2] Uncached determinism (20x --no-cache DXFR) & 30-pair DXFD vs DXFR parity")
    W, H = pil_img.size
    for gm in [0, 1]:
        c_nocache = DexterDaemonClient(bin_path, model_path, gemm_mode=gm, max_frame_pixels=max_frame_pixels, no_cache=True)
        c_cache = DexterDaemonClient(bin_path, model_path, gemm_mode=gm, max_frame_pixels=max_frame_pixels, no_cache=False)
        fc_t = {}
        try:
            pts = []
            for _ in range(20):
                r, _, _ = c_nocache.infer(
                    tok, pil_img, "Click the Chrome icon in the Dock", (0.5, 0.5),
                    fc_t, 128, 288, True, 8, frame_version=1, use_delta=False,
                )
                assert r["cache_hit"] is False
                pts.append((r["pointer_xy"][0] * W, r["pointer_xy"][1] * H))
            uniq = len(set(pts))
            max_jit = max(math.hypot(p[0] - pts[0][0], p[1] - pts[0][1]) for p in pts)

            # 30 diverse pairs comparing cached DXFD vs uncached DXFR
            pair_specs = []
            for i in range(10):
                pair_specs.append(("Click the Chrome icon in the Dock", (0.5, 0.5), 128, 288, None))
            for i in range(5):
                pair_specs.append(("Click the Chrome icon in the Dock", (0.50005, 0.50005), 128, 288, None))
            for i in range(5):
                hist = [(0.5, 0.5), (0.48, 0.55), (0.45, 0.65), (0.42, 0.75)] * 2
                pair_specs.append(("Click the Chrome icon in the Dock", (0.5, 0.5), 128, 288, hist))
            for i in range(4):
                pair_specs.append(("Click the Chrome icon in the Dock", (0.34, 0.962), 128, 288, None))
            for c_p, r_p in [(112, 288), (160, 256), (128, 384), (128, 192), (128, 192), (160, 256)]:
                pair_specs.append(("Click the Shell in the top menu bar", (0.34, 0.962), c_p, r_p, None))

            max_pair_diff = 0.0
            max_same_cache_diff = 0.0
            gest_diffs = 0
            for prm, cur, cp, rp, hist in pair_specs:
                ra, _, _ = c_cache.infer(tok, pil_img, prm, cur, fc_t, cp, rp, True, 8, states_history=hist, frame_version=1, use_delta=True)
                ra_rep, _, _ = c_cache.infer(tok, pil_img, prm, cur, fc_t, cp, rp, True, 8, states_history=hist, frame_version=1, use_delta=False)
                rb, _, _ = c_nocache.infer(tok, pil_img, prm, cur, fc_t, cp, rp, True, 8, states_history=hist, frame_version=1, use_delta=False)
                d_rep = math.hypot((ra["pointer_xy"][0] - ra_rep["pointer_xy"][0]) * W, (ra["pointer_xy"][1] - ra_rep["pointer_xy"][1]) * H)
                d = math.hypot((ra["pointer_xy"][0] - rb["pointer_xy"][0]) * W, (ra["pointer_xy"][1] - rb["pointer_xy"][1]) * H)
                if d_rep > max_same_cache_diff:
                    max_same_cache_diff = d_rep
                if d > max_pair_diff:
                    max_pair_diff = d
                if int(ra["gesture"]) != int(rb["gesture"]):
                    gest_diffs += 1
            print(f"  gemm_mode={gm}: 20x uncached uniq={uniq} max_jitter={max_jit:.6f}px | cached DXFD==DXFR max={max_same_cache_diff:.6f}px | cached vs no-cache max={max_pair_diff:.6f}px gest_diffs={gest_diffs}/30")
            assert uniq == 1 and max_jit == 0.0, f"gm={gm} jitter: uniq={uniq} max={max_jit}"
            assert max_same_cache_diff == 0.0, f"gm={gm} cached DXFD vs DXFR mismatch: {max_same_cache_diff}px"
            assert max_pair_diff < 0.25 and gest_diffs == 0, f"gm={gm} cached vs uncached drift: {max_pair_diff}px"
        finally:
            c_nocache.close()
            c_cache.close()


def run_ab_192(bin_path: str, model_path: str, pil_img: Image.Image, tok: Tokenizer, gemm_mode: int, max_frame_pixels: int = MAX_PIXELS):
    suite_targets = [
        ("Shell", "Click Shell in the top menu bar", (220, 8, 300, 62)),
        ("Window", "Click Window in the top menu bar", (1035, 8, 1150, 62)),
        ("Help", "Click Help in the top menu bar", (1170, 8, 1255, 62)),
        ("..saas-landing", "Click the ..saas-landing tab", (1005, 135, 1505, 195)),
        ("+ tab button", "Click the + button in the tab bar", (3505, 135, 3598, 195)),
        ("Finder", "Click the Finder icon in the Dock", (215, 2190, 325, 2310)),
        ("Calendar", "Click the Fri 11 Calendar icon in the Dock", (599, 2190, 709, 2310)),
        ("System Settings", "Click the System Settings icon in the Dock", (983, 2190, 1093, 2310)),
        ("Chrome", "Click the Chrome icon in the Dock", (1169, 2190, 1279, 2310)),
        ("Mail (visual)", "Click the blue envelope Mail icon on the left side of the Dock", (471, 2190, 581, 2310)),
        ("Telegram (visual)", "Click the blue paper airplane icon on the right side of the Dock", (2705, 2190, 2815, 2310)),
        ("Safari (visual)", "Click the blue compass icon on the right side of the Dock", (2961, 2190, 3071, 2310)),
    ]
    W, H = pil_img.size
    client = DexterDaemonClient(bin_path, model_path, gemm_mode=gemm_mode, max_frame_pixels=max_frame_pixels)
    fc = {}
    stats = {
        "A": {"s0": [], "mov": [], "fov": [], "dec": [], "tot4": [], "final_ok": 0, "first_click_ok": 0},
        "B": {"s0": [], "mov": [], "fov": [], "dec": [], "tot4": [], "final_ok": 0, "first_click_ok": 0},
    }
    try:
        # Warmup frame + both modes
        client.infer(tok, pil_img, "Warmup", (0.5, 0.5), fc, 128, 192, True, 8, frame_version=1)
        # Interleaved A(X), B(Y), B(X), A(Y) on pairs
        for i in range(0, len(suite_targets), 2):
            x = suite_targets[i]
            y = suite_targets[i + 1]
            schedule = [("A", x), ("B", y), ("B", x), ("A", y)]
            for mode_k, (name, prompt, bbox) in schedule:
                cursor = (0.5, 0.5)
                prev_jump = 1.0
                sum4 = 0.0
                fc_ok = None
                x0, y0, x1, y1 = bbox
                last_pt = (0.0, 0.0)
                for s in range(4):
                    if mode_k == "A":
                        cp, rp = (160, 256) if (s == 0 or prev_jump > 0.08) else (112, 288)
                    else:
                        cp, rp = 128, 192
                    r, wall_ms, _ = client.infer(tok, pil_img, prompt, cursor, fc, cp, rp, True, 8, frame_version=1)
                    sum4 += wall_ms
                    px, py = r["pointer_xy"]
                    fx, fy = px * W, py * H
                    last_pt = (fx, fy)
                    prev_jump = math.hypot(px - cursor[0], py - cursor[1])
                    if int(r["gesture"]) == 2 and fc_ok is None:
                        fc_ok = (x0 <= fx <= x1) and (y0 <= fy <= y1)
                    if s == 0:
                        stats[mode_k]["s0"].append(wall_ms)
                    else:
                        stats[mode_k]["mov"].append(wall_ms)
                        stats[mode_k]["fov"].append(r["vit_fovea_ms"])
                        stats[mode_k]["dec"].append(r["decoder_ms"])
                    cursor = (float(px), float(py))
                stats[mode_k]["tot4"].append(sum4)
                if (x0 <= last_pt[0] <= x1) and (y0 <= last_pt[1] <= y1):
                    stats[mode_k]["final_ok"] += 1
                if fc_ok:
                    stats[mode_k]["first_click_ok"] += 1

        print(f"\n[ab-192 interleaved A(adaptive) vs B(128->192), gemm_mode={gemm_mode}]")
        for k, label in [("A", "A adaptive 160->256 / 112->288"), ("B", "B fixed 128->192")]:
            st = stats[k]
            mov = st["mov"]
            le100 = sum(1 for v in mov if v <= 100.0)
            print(
                f"  {label}: s0_med={statistics.median(st['s0']):.1f}ms | mov_med={statistics.median(mov):.1f}ms "
                f"mean={statistics.mean(mov):.1f}ms p95={p95_rank(mov):.1f}ms <=100ms={le100}/{len(mov)} | "
                f"vit_f={statistics.median(st['fov']):.1f}ms dec={statistics.median(st['dec']):.1f}ms | "
                f"tot4_med={statistics.median(st['tot4']):.1f}ms p95={p95_rank(st['tot4']):.1f}ms | "
                f"final={st['final_ok']}/12 first_click={st['first_click_ok']}/12"
            )
    finally:
        client.close()


def main():
    ap = argparse.ArgumentParser()
    add_frame_limit_argument(ap)
    ap.add_argument("--bin", default="./faster_dexter")
    ap.add_argument("--model", default="models/Dexter-1-0.8B")
    ap.add_argument("--prompt", default="Click the Search bar")
    ap.add_argument("--image", default=None, help="Optional input image; otherwise captures macOS screen")
    ap.add_argument("--loop", type=int, default=None, help="Number of steps on same screenshot")
    ap.add_argument("--out", default="dexter_dryrun.png", help="Annotated output PNG path")
    ap.add_argument("--fovea-crop", type=int, help="Override the preset crop in logical pixels")
    ap.add_argument("--fovea-render", type=int, help="Override the preset ViT input side, in multiples of 32")
    ap.add_argument("--fast-fovea", action="store_true", help="Use a 128 crop rendered at 288")
    ap.add_argument("--coarse-first", action="store_true")
    ap.add_argument("--adaptive", action="store_true")
    ap.add_argument("--n-states", type=int, default=None)
    ap.add_argument("--cursor-history", action="store_true", help="Feed previous predicted positions as in the Chrome bridge (single prompt or --suite)")
    ap.add_argument("--fast", action="store_true", help="128 crop rendered at 192, 8 states, 4 steps. Use --fovea-render 288 for the previous size.")
    ap.add_argument("--logical-1x", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gemm-mode", type=int, default=None)
    ap.add_argument("--compare-modes", action="store_true")
    ap.add_argument("--suite", action="store_true", help="Run determinism, 10 Hz latency & 12-target accuracy suite")
    ap.add_argument("--self-test", action="store_true", help="Run frame/fovea invalidation, determinism & DXFD/DXFR parity tests")
    ap.add_argument("--ab-192", action="store_true", help="Run interleaved A(adaptive) vs B(128->192) test for gemm_mode 0 and 1")
    ap.add_argument("--click-gate", choices=["off", "settle", "hires"], default=None, help="Click confirmation policy")
    ap.add_argument("--click-confirm", action="store_true", help="Shortcut for --click-gate settle")
    ap.add_argument("--click-hires", action="store_true", help="Shortcut for --click-gate hires")
    ap.add_argument("--settle-px", type=float, default=16.0, help="Max logical 1x px jump allowed to confirm click")
    ap.add_argument("--min-click-prob", type=float, default=0.35, help="Minimum StepExpert probability for confirmed click")
    ap.add_argument("--max-steps", type=int, default=6, help="Max convergence steps when click gating is enabled")
    ap.add_argument("--confirm-crop", type=int, default=128, help="Hi-res confirm fovea crop size")
    ap.add_argument("--confirm-render", type=int, default=384, help="Hi-res confirm fovea render size")
    args = ap.parse_args()

    click_gate = args.click_gate if args.click_gate is not None else ("hires" if args.click_hires else ("settle" if args.click_confirm else "off"))
    fovea_crop = args.fovea_crop
    if fovea_crop is None:
        fovea_crop = 128 if (args.fast_fovea or args.fast) else FOVEA_CROP_PX
    fovea_render = args.fovea_render
    if fovea_render is None:
        fovea_render = 288 if args.fast_fovea else (192 if args.fast else FOVEA_RENDER_PX)
    if fovea_render <= 0 or fovea_render % FACTOR:
        ap.error(f"--fovea-render must be a positive multiple of {FACTOR}")
    n_states = args.n_states if args.n_states is not None else (8 if args.fast else N_STATES)
    loop_steps = args.loop if args.loop is not None else (4 if args.fast else 3)

    tok = Tokenizer.from_file(os.path.join(args.model, "processor/tokenizer.json"))

    with tempfile.TemporaryDirectory() as tmpd:
        if args.image:
            img_path = args.image
        else:
            img_path = os.path.join(tmpd, "screen.png")
            subprocess.run(["screencapture", "-x", img_path], check=True)
        pil_img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = pil_img.size

        if args.self_test:
            run_self_test(args.bin, args.model, pil_img, tok, args.max_frame_pixels)
            return

        if args.ab_192:
            modes_to_run = [args.gemm_mode] if args.gemm_mode is not None else [0, 1]
            for gm in modes_to_run:
                run_ab_192(args.bin, args.model, pil_img, tok, gm, args.max_frame_pixels)
            return

        if args.suite:
            run_suite(
                args.bin,
                args.model,
                pil_img,
                tok,
                fovea_crop,
                fovea_render,
                n_states,
                steps=loop_steps,
                gemm_mode=args.gemm_mode,
                logical_1x=args.logical_1x,
                adaptive=args.adaptive,
                click_gate=click_gate,
                settle_px=args.settle_px,
                min_click_prob=args.min_click_prob,
                max_steps=args.max_steps,
                confirm_crop=args.confirm_crop,
                confirm_render=args.confirm_render,
                cursor_history=args.cursor_history,
                max_frame_pixels=args.max_frame_pixels,
            )
            return

        if args.compare_modes:
            modes = [
                ("Baseline 224->672 (3.0x)", 224, 672, False, 60),
                ("128->384 + states=8", 128, 384, False, 8),
                ("128->288 + states=8", 128, 288, False, 8),
                ("96->288 + states=8", 96, 288, False, 8),
                ("128->256 + states=8", 128, 256, False, 8),
                ("coarse-first + 128->288 + st=8", 128, 288, True, 8),
            ]
            baseline_final = None
            results_table = []

            for mode_name, crop, render, cf, st_n in modes:
                timings, f_px = run_benchmark_mode(
                    args.bin, args.model, args.prompt, pil_img,
                    crop, render, cf, loop_steps=loop_steps, n_states=st_n,
                    gemm_mode=args.gemm_mode, logical_1x=args.logical_1x,
                    max_frame_pixels=args.max_frame_pixels,
                )
                step0_ms = timings[0][1]
                step1_ms = timings[1][1]
                step_last_ms = timings[-1][1]
                step1_hz = 1000.0 / step1_ms if step1_ms > 0 else 0.0
                if baseline_final is None:
                    baseline_final = f_px
                l2_err = math.sqrt((f_px[0] - baseline_final[0])**2 + (f_px[1] - baseline_final[1])**2)
                results_table.append((mode_name, step0_ms, step1_ms, step_last_ms, step1_hz, f_px, l2_err))

            print("\n| Mode | step0_ms | step1_ms | last_ms | step1_Hz | final_px | L2_px_err_vs_baseline |")
            print("|---|---|---|---|---|---|---|")
            for m_name, s0, s1, sl, hz, f_px, err in results_table:
                print(f"| {m_name} | {s0:.1f} | {s1:.1f} | {sl:.1f} | {hz:.2f} | ({f_px[0]:.0f}, {f_px[1]:.0f}) | {err:.2f} px |")
            return

        client = DexterDaemonClient(args.bin, args.model, gemm_mode=args.gemm_mode, max_frame_pixels=args.max_frame_pixels)
        frame_cache = {}
        # main captures/loads exactly once. Both passes share this immutable snapshot.
        frame_version = 1
        try:
            cursor = (0.5, 0.5)
            history = [cursor] if args.cursor_history else None
            prev_jump = 1.0
            last_res = None
            eff_loop = max(loop_steps, args.max_steps) if click_gate != "off" else loop_steps
            for step in range(eff_loop):
                inc_fov = not (args.coarse_first and step == 0)
                cur_crop, cur_render = fovea_crop, fovea_render
                if args.adaptive and inc_fov:
                    if step == 0 or prev_jump > 0.08:
                        cur_crop, cur_render = 160, 256
                    else:
                        cur_crop, cur_render = 112, 288
                res, wall_ms, pkt_bytes = client.infer(
                    tok,
                    pil_img,
                    args.prompt,
                    cursor,
                    frame_cache=frame_cache,
                    fovea_crop_px=cur_crop,
                    fovea_render_px=cur_render,
                    include_fovea=inc_fov,
                    n_states=n_states,
                    logical_1x=args.logical_1x,
                    frame_version=frame_version,
                    states_history=history,
                )
                confirmed, next_xy, eff_g, gate_res, hr_ms, _, reason, _, g_prob = evaluate_click_gate(
                    client, tok, pil_img, args.prompt, cursor, res, frame_cache, n_states,
                    args.logical_1x, click_gate, args.settle_px, args.min_click_prob,
                    args.confirm_crop, args.confirm_render,
                    frame_version=frame_version, states_history=history,
                )
                last_res = gate_res
                g_idx = int(gate_res["gesture"])
                g_name = GESTURE_NAMES[g_idx] if 0 <= g_idx < len(GESTURE_NAMES) else str(g_idx)
                px, py = next_xy
                prev_jump = math.hypot(px - cursor[0], py - cursor[1])
                jump_px = math.hypot((px - cursor[0]) * orig_w, (py - cursor[1]) * orig_h)
                extra = f" coarse_move_only={jump_px > 16.0}" if (args.coarse_first and step == 0) else ""
                if click_gate != "off":
                    gate_tag = "CONFIRMED" if confirmed else (f"SUPPRESSED({reason})" if reason != "none" else "move")
                    extra += f" click_prob={g_prob:.3f} gate={gate_tag}" + (f" hires={hr_ms:.1f}ms" if hr_ms > 0 else "")
                print(
                    f"step={step} cache_hit={res['cache_hit']} bytes={pkt_bytes} prep={res['prep_ms']:.1f}ms "
                    f"vit_frame={res['vit_frame_ms']:.1f}ms vit_fovea={res['vit_fovea_ms']:.1f}ms "
                    f"decoder={res['decoder_ms']:.1f}ms total={res['total_ms']:.1f}ms wall={wall_ms + hr_ms:.1f}ms "
                    f"xy=({px:.4f}, {py:.4f}) px=({int(px*orig_w)}, {int(py*orig_h)}) gesture={g_name}{extra}"
                )
                cursor = next_xy
                if history is not None:
                    history.append(cursor)
                if confirmed and click_gate != "off":
                    break
        finally:
            client.close()

        if last_res is not None:
            px, py = last_res["pointer_xy"]
            cx, cy = int(round(px * orig_w)), int(round(py * orig_h))
            vis = pil_img.copy()
            draw = ImageDraw.Draw(vis)
            r = 24
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(255, 40, 40), width=4)
            draw.line((cx - r - 10, cy, cx + r + 10, cy), fill=(255, 40, 40), width=3)
            draw.line((cx, cy - r - 10, cx, cy + r + 10), fill=(255, 40, 40), width=3)
            vis.save(args.out)
            print(f"Saved annotated dry-run image to {args.out}")


if __name__ == "__main__":
    main()
