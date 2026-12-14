<p align="center">
  <img src="assets/logo.jpg" alt="faster-dexter" width="240" />
</p>

<h1 align="center">faster-dexter</h1>

<p align="center">
  <strong>English</strong> | <a href="README.ru.md">Русский</a>
</p>

**16 Hz (`58–64 ms/step`) native Zig + Apple Metal & Portable CPU (`4–5 Hz` zero-GPU) inference engine for [SteelmanLabs/Dexter-1-0.8B](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B)** — plus a drop-in MCP server and Chrome/Brave MV3 extension for sub-second local computer use.

- **~12× faster** than Steelman Labs' official macOS inference (`700+ ms/step` on Apple Silicon)
- **~7–8× faster** than browser WebGPU (`437–505 ms/step` on a 38-core M2 Max)
- **~2.2× faster** than Dexter-1's `133 ms` (`7.5 Hz`) real-time target — **on a base 14-core M1 Pro**
- **Native Zero-GPU CPU Backend (`faster_dexter_cpu`):** **`249 ms/step` (`4.0 Hz`)** moving / **`177–199 ms` (`5.3 Hz`)** fovea-hit on M1 Pro CPU (Apple Accelerate AMX + chunked WY GDN), portable to **Linux / x86-64 / ARM** with **100% identical accuracy (`9/12` final, `7/12` first-click)**
- **~1.67 GiB** memory, **zero ML runtime dependencies** (no PyTorch, MLX, ONNX, or CUDA required for inference)

---

## Benchmarks (Apple M1 Pro, 14-core GPU, 16 GB)

| Runtime / Hardware | Warm Step | Full 4-Step Episode | Notes |
| :--- | ---: | ---: | :--- |
| Steelman Labs official (PyTorch, Apple Silicon) | `700+ ms` | `~3000+ ms` | *"quality suffers and some gestures will fail"* |
| `WaveCut/Dexterity` (WebGPU, 38-core M2 Max) | `437–505 ms` | `~2000 ms` | Full uncached step in Chrome |
| Native MLX `bf16` reference (38-core M2 Max) | `330 ms` | `~1320 ms` | Uncached reference |
| **`faster-dexter` (Zig + Metal, 14-core M1 Pro)** | **`58–64 ms` (`16 Hz`)** | **`442–465 ms`** | **4-tier prefix cache + `128→192` + `settle` gate** |
| **`faster_dexter_cpu` (Zig + CPU, M1 Pro, zero GPU)** | **`249 ms` (`4.0 Hz`)** | **`~1.1 s`** | **Accelerate AMX + chunked WY GDN (`130.7 ms` dec `--gemm-mode 2`), identical `9/12` accuracy** |

See [docs/DEXTER_INFERENCE_VERIFICATION.md](docs/DEXTER_INFERENCE_VERIFICATION.md) for full kernel profiles, 200× determinism checks, and 12-target click-gating results (`9/9` first-click accuracy on visually located targets, `0` motor misses, `0` leaked bytes).

---

## Key Optimizations

1. **Native Zig + Metal / MPS kernels:**
   - Single-encoder FP16 GEMM (`MPSMatrixMultiplication` with 512-slot cache + deterministic `32×64` MMA fallback)
   - SRAM-resident FP16-MMA Gated DeltaNet (`GDN`) WY prefill (`src/kernels/metal/dexter_gdn_fast.metal`)
   - Tiled `Br=64` FP16 ViT & QSA FlashAttention (`src/kernels/metal/dexter_attn_gemm_fast.metal`)
   - GPU PointerHead, StepExpert softmax probabilities, and last-layer pruning (`layer 23`)
2. **4-Tier Recurrent/KV Prefix Cache + `DXFD` Delta Protocol:**
   - Caches `vit_frame`, `vit_fovea`, `[prompt + frame]` GDN recurrent state (`S` + conv1d) & QSA KV, and post-fovea checkpoints in Metal RAM.
   - Binary `DXFD` framing over stdin/stdout skips re-uploading unchanged frames (`~22 KB` vs `~13 MB`).
3. **Zero-Overhead Click Verification (`settle` / `hires`):**
   - Suppresses premature clicks while the cursor is still in flight (`jump > settle_px` or `gesture_prob < min_click_prob`), with optional `128→384` hi-res confirmation.

---

## Quick Start (macOS Apple Silicon)

### 1. Prerequisites
- macOS 15+ on Apple Silicon (M1 / M2 / M3 / M4 / M5)
- Xcode Command Line Tools (`clang`, `xcrun`)
- [Zig 0.17.x](https://ziglang.org/)

### 2. Download Prebuilt Binary (Recommended) or Build from Source
Grab the prebuilt Apple Silicon binary (`macOS 15+`, zero Xcode/Zig needed) and Chrome extension ZIP from [**Releases**](https://github.com/neolite/faster-dexter/releases/latest), or build from source:
```sh
make
make test
```

Run the synthetic Metal or CPU benchmark (no weights required):
```sh
./faster_dexter --bench --warmup 3 --iters 10

# Pure CPU build (zero Metal/GPU dependencies — macOS Accelerate AMX or Linux/POSIX)
make faster_dexter_cpu                  # macOS / portable Linux SIMD
make faster_dexter_cpu USE_OPENBLAS=1   # Linux with OpenBLAS
./faster_dexter_cpu --profile
./faster_dexter_cpu --profile --gemm-mode 2   # optional FP32 weight cache (faster decoder)
```

Use `--bin ./faster_dexter_cpu` with `scripts/dexter_macos_test.py` or `scripts/dexter_android_test.py` to run the full daemon/suite on CPU.

### 3. Download `Dexter-1-0.8B` weights (~1.6 GB, Apache 2.0)
```sh
hf download SteelmanLabs/Dexter-1-0.8B --local-dir models/Dexter-1-0.8B
```

### 4. Run the Chrome / Brave MV3 Extension
Install the lightweight Python bridge dependencies (`numpy`, `pillow`, `tokenizers`, `websockets`):
```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./scripts/start_dexter_chrome.sh
```

Then in **Chrome** or **Brave**:
1. Open `chrome://extensions` (or `brave://extensions`) and enable **Developer mode**.
2. Click **Load unpacked** and select `chrome-extension/`.
3. Click the **Inkling Dexter** icon to open the Side Panel, enter a prompt (e.g. `Click the Search bar`), and press `Cmd+Enter`.

### 5. Drop-in MCP Server (Claude Code, Codex, Cursor, Antigravity, Pi)
`faster-dexter` exposes the exact same `act` (`pointer`, `click`, `drag`, `move`, `scroll`, `type`, `key`, `wait`) and `close` MCP tools as [`Steelman-Labs/dexter`](https://github.com/Steelman-Labs/dexter), backed by the 16 Hz native Metal engine:

```sh
# Claude Code
claude mcp add faster-dexter -- /path/to/faster-dexter/scripts/start_dexter_mcp.sh
```

Or in any MCP client config (`mcpServers`):
```json
{
  "mcpServers": {
    "dexter": {
      "command": "/path/to/faster-dexter/scripts/start_dexter_mcp.sh"
    }
  }
}
```

---

## Frame processing options

The runner, MCP server and Chrome bridge accept `--max-frame-pixels` (65536–518400, default 518400). Try 425984 for a smaller global frame. The fovea and screen coordinate system stay unchanged. On one 3600×2338 screenshot the grid changed from 864×576 to 800×512. The default hit 9 of 12 targets and the smaller frame hit 10. Other budgets are experimental. Check small controls on your own screens before switching.

MCP always captures a fresh image. It reuses decoded pixels and patches only for identical JPEG bytes and the same capture rectangle. With `--native-jpeg`, MCP returns the original post-action JPEG including its metadata, which can increase response size. Omit the flag for the default quality-75 output.

```sh
./scripts/start_dexter_mcp.sh --max-frame-pixels 425984 --native-jpeg
./scripts/start_dexter_chrome.sh --max-frame-pixels 425984
```

## Repository Layout

```text
src/
  dexter_engine.zig                # 24-layer hybrid GDN/QSA + ViT + 4-tier prefix cache
  dexter_run.zig                   # CLI (--bench, --profile, --daemon DXFR/DXFD)
  safetensors.zig                  # Zero-copy safetensors loader
  metal_compute.h / .m             # Objective-C Metal + MPS host runtime
  dexter_cpu_compute.c             # Portable zero-GPU CPU backend (Accelerate AMX / OpenBLAS / SIMD + chunked WY GDN)
  backend/                         # Backend abstraction (Metal active; CUDA/Vulkan/CPU stubs)
  kernels/metal/                   # Custom MSL kernels (FlashAttention, SRAM GDN, PointerHead)
scripts/
  dexter_chrome_bridge.py          # Local ws://127.0.0.1:8765 bridge + click-gating
  dexter_macos_test.py             # macOS benchmark, determinism & click-gate verification suite
  start_dexter_chrome.sh           # One-command launcher
chrome-extension/                  # MV3 extension (CDP capture/input, Side Panel, Shadow-DOM overlay)
tests/                             # Node & Python tests
docs/DEXTER_INFERENCE_VERIFICATION.md
```

---

## Roadmap
- [x] Native Zig + Apple Metal 16 Hz engine (`58–64 ms/step` on M1 Pro, 4-tier prefix cache, `DXFD` delta protocol, `settle`/`hires` click-gating)
- [x] Portable zero-GPU **CPU backend** (`faster_dexter_cpu`: `4–5 Hz` on M1 Pro CPU via Accelerate AMX + chunked WY GDN; Linux/POSIX + OpenBLAS support)
- [x] Chrome / Brave MV3 extension with live CDP capture, Side Panel, and Shadow-DOM trajectory overlay
- [x] Drop-in MCP server (`act` + `close`, compatible with `Steelman-Labs/dexter`)
- [ ] Pure-Zig BPE tokenizer + built-in WebSocket/HTTP server (single binary `faster_dexter serve` with zero Python)
- [ ] Native `ScreenCaptureKit` macOS capture (zero-disk-write frames for MCP/desktop mode)
- [ ] Native **CUDA** backend (`cuBLAS` + Tensor Cores → `40–100 Hz` on RTX 4060 / 5060 Ti)
- [ ] Universal **WGSL (`wgpu-native`)** backend for **Android** (on-device Vulkan), Windows/Linux (AMD/Intel), and browser WebGPU

## License

Apache License 2.0 (see [LICENSE](LICENSE)). Model weights by [Steelman Labs](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B) (Apache 2.0).
