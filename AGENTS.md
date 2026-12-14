# AGENTS.md — `faster-dexter`

Instructions for AI coding agents and contributors building, testing, and releasing **`faster-dexter`** (native Zig 0.17 + Apple Metal & Portable Zero-GPU CPU inference engine for **SteelmanLabs/Dexter-1-0.8B**).

---

## 1. Environment & Prerequisites

- **macOS (Metal + CPU AMX):** macOS 15+ on Apple Silicon (M1–M5), Xcode Command Line Tools (`clang`, `xcrun`), **Zig 0.17.1**, Node.js 22+ (for capture tests).
- **Linux / Windows (Zero-GPU CPU):** **Zig 0.17.1** + `clang` (optional `USE_OPENBLAS=1` on Linux for BLAS acceleration; zero external ML dependencies).

---

## 2. Build Targets

```sh
# macOS: builds faster_dexter (Metal) + faster_dexter_cpu (Accelerate AMX)
make faster_dexter faster_dexter_cpu

# Linux CPU (portable SIMD or OpenBLAS)
make faster_dexter_cpu
make faster_dexter_cpu USE_OPENBLAS=1

# Cross-compile stripped zero-GPU CPU binaries from macOS/Linux (requires src/metal_kernels.gen.metal)
make src/metal_kernels.gen.metal
zig build-exe -O ReleaseFast -fstrip -lc -target x86_64-windows-gnu -Isrc src/dexter_run.zig src/dexter_cpu_compute.c -femit-bin=dist/faster_dexter_cpu.exe
zig build-exe -O ReleaseFast -fstrip -lc -target x86_64-linux-musl  -Isrc src/dexter_run.zig src/dexter_cpu_compute.c -femit-bin=dist/faster_dexter_cpu-linux-x86_64
zig build-exe -O ReleaseFast -fstrip -lc -target aarch64-linux-musl -Isrc src/dexter_run.zig src/dexter_cpu_compute.c -femit-bin=dist/faster_dexter_cpu-linux-aarch64
```

---

## 3. Verification & Benchmark Gates

Run after any engine or backend change:

```sh
make test
./faster_dexter --profile
./faster_dexter_cpu --profile
```

Real-weights 12-target verification (`models/Dexter-1-0.8B`, `128→192`, `8` states):
```sh
# Metal (~58–64 ms/step, 16 Hz on M1 Pro; 9/12 final, 7/12 first-click)
python3 scripts/dexter_macos_test.py --bin ./faster_dexter --image dexter_dryrun.png --out /tmp/dexter_metal_suite.png \
  --suite --loop 4 --logical-1x --fovea-crop 128 --fovea-render 192 --n-states 8

# Zero-GPU CPU (~249 ms/step, 4.0 Hz moving / 177–199 ms fovea-hit; identical 9/12 final, 7/12 first-click)
python3 scripts/dexter_macos_test.py --bin ./faster_dexter_cpu --image dexter_dryrun.png --out /tmp/dexter_cpu_suite.png \
  --suite --loop 4 --logical-1x --fovea-crop 128 --fovea-render 192 --n-states 8
```

---

## 4. CI & Cross-Platform Releases (`.github/workflows/ci-release.yml`)

- Every `push` and `pull_request` to `main` runs:
  1. **`macos-arm64`** (`macos-15`): builds `faster_dexter` + `faster_dexter_cpu`, verifies `otool -L` (zero Metal dependency for CPU binary), runs `make test`, packages macOS tarball + Chrome Extension ZIP.
  2. **`cross-cpu`** (`ubuntu-latest`): cross-compiles stripped `linux-x86_64` (static musl), `linux-aarch64` (static musl), and `windows-x86_64.exe`, smoke-tests `linux-x86_64`.
  3. **`windows-smoke`** (`windows-latest`): unzips and executes `faster_dexter_cpu.exe` on a real Windows runner.
- **Cutting a new release:** push a version tag — CI automatically builds all platforms, generates `SHA256SUMS.txt`, and publishes/updates the GitHub Release:
  ```sh
  git tag v0.2.1 && git push origin v0.2.1
  ```

---

## 5. Architecture & File Map

| File | Role |
| :--- | :--- |
| `src/dexter_engine.zig` | 24-layer hybrid GDN/QSA + ViT + 4-tier prefix cache (`vit_frame`, `vit_fovea`, prefix checkpoint, `slot 1`) + `DXFR`/`DXFD`. |
| `src/dexter_run.zig` | CLI & stdin/stdout daemon (`--bench`, `--profile`, `--daemon`, `--gemm-mode 0\|1\|2`, `--no-cache`, `--no-prune`). |
| `src/metal_compute.h`, `src/metal_compute.m` | Apple Metal + MPS host runtime (`MPSMatrixMultiplication` 512-slot cache). |
| `src/dexter_cpu_compute.c` | Portable zero-GPU CPU backend implementing the `mc_*` C-ABI (Accelerate AMX / OpenBLAS / portable SIMD, chunked WY GDN, pthreads + Win32 threads + Win32 binary stdio/pread shim). |
| `src/kernels/metal/` | Custom MSL kernels (`dexter_ops.metal`, `dexter_gdn_fast.metal`, `dexter_attn_gemm_fast.metal`). |
| `.github/workflows/ci-release.yml` | Automated macOS/Linux/Windows CI, smoke tests, and GitHub Release publishing. |
