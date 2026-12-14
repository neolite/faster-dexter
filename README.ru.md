<p align="center">
  <img src="assets/logo.jpg" alt="faster-dexter" width="240" />
</p>

<h1 align="center">faster-dexter</h1>

<p align="center">
  <a href="README.md">English</a> | <strong>Русский</strong>
</p>

**Нативный Zig + Apple Metal движок на `16 Hz` (`58–64 ms/шаг`) + кроссплатформенный CPU-бэкенд (`4–5 Hz` без GPU) для [SteelmanLabs/Dexter-1-0.8B](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B)** — плюс drop-in MCP-сервер (1-в-1 с `Steelman-Labs/dexter`) и Chrome/Brave MV3 расширение для субсекундного локального Computer Use.

- **В ~12× быстрее** официального macOS-инференса Steelman Labs (`700+ ms/шаг` на Apple Silicon)
- **В ~7–8× быстрее** браузерного WebGPU (`437–505 ms/шаг` на 38-ядерном M2 Max)
- **В ~2.2× быстрее** целевого порога Dexter-1 (`133 ms` / `7.5 Hz`) — **на базовом 14-ядерном M1 Pro**
- **Нативный CPU-бэкенд без GPU (`faster_dexter_cpu`):** **`249 ms/шаг` (`4.0 Hz`)** при движении / **`177–199 ms` (`5.3 Hz`)** при `vit_fovea_hit` на M1 Pro CPU (Apple Accelerate AMX + чанковый WY GDN), собирается на **Linux / x86-64 / ARM** со **100% совпадением точности (`9/12` final, `7/12` first-click)**
- **`~1.67 GiB`** памяти, **ноль ML-зависимостей** для инференса (без PyTorch, MLX, ONNX и CUDA)

---

## Бенчмарки (Apple M1 Pro, 14-ядерный GPU, 16 GB)

| Рантайм / Железо | Тёплый шаг | Эпизод (4 шага) | Примечание |
| :--- | ---: | ---: | :--- |
| Steelman Labs official (PyTorch/MLX, Apple Silicon) | `700+ ms` | `~3000+ ms` | *«quality suffers and some gestures will fail»* |
| `WaveCut/Dexterity` (WebGPU, 38-ядерный M2 Max) | `437–505 ms` | `~2000 ms` | Полный шаг без кэша в Chrome |
| Нативный MLX `bf16` (38-ядерный M2 Max) | `330 ms` | `~1320 ms` | Референс без кэша |
| **`faster-dexter` (Zig + Metal, 14-ядерный M1 Pro)** | **`58–64 ms` (`16 Hz`)** | **`442–465 ms`** | **4-уровневый кэш + `128→192` + `settle` gate** |
| **`faster_dexter_cpu` (Zig + CPU, M1 Pro, без GPU)** | **`249 ms` (`4.0 Hz`)** | **`~1.1 s`** | **Accelerate AMX + чанковый WY GDN (`130.7 ms` dec `--gemm-mode 2`), точность `9/12`** |

Подробные профили кернелов, 200× проверки детерминизма и таблица по 12 реальным целям (`9/9` попаданий первым кликом на найденных целях, `0` моторных промахов, `0` байт утечек) — в [docs/DEXTER_INFERENCE_VERIFICATION.md](docs/DEXTER_INFERENCE_VERIFICATION.md).

---

## Ключевые оптимизации

1. **Нативные Zig + Metal / MPS кернелы:**
   - Single-encoder FP16 GEMM (`MPSMatrixMultiplication` с 512-слотовым кэшем + детерминированный `32×64` MMA fallback)
   - SRAM-резидентный FP16-MMA Gated DeltaNet (`GDN`) WY prefill (`src/kernels/metal/dexter_gdn_fast.metal`)
   - Тайл-FlashAttention `Br=64` FP16 для ViT и QSA (`src/kernels/metal/dexter_attn_gemm_fast.metal`)
   - GPU PointerHead, вероятности `StepExpert` и pruning последнего слоя (`layer 23`)
2. **4-уровневый кэш префикса + бинарный протокол `DXFD`:**
   - Кэширует `vit_frame`, `vit_fovea`, `[prompt + frame]` GDN state (`S` + conv1d) & QSA KV прямо в Metal RAM.
   - Дельта-протокол `DXFD` по stdin/stdout не пересылает неизменённые кадры (`~22 KB` вместо `~13 MB`).
3. **Верификация клика (`settle` / `hires`) без лишних прогонов:**
   - Подавляет преждевременные клики в полёте (`jump > settle_px` или `gesture_prob < min_click_prob`), с опциональной перепроверкой `128→384`.

---

## Быстрый старт (macOS Apple Silicon)

### 1. Требования
- macOS 15+ на Apple Silicon (M1 / M2 / M3 / M4 / M5)
- Xcode Command Line Tools (`clang`, `xcrun`)
- [Zig 0.17.x](https://ziglang.org/)

### 2. Скачать готовую сборку (рекомендуется) или собрать из исходников
Готовый бинарник под Apple Silicon (`macOS 15+`, без установки Zig и Xcode) и ZIP-архив расширения для Chrome/Brave лежат в [**Releases**](https://github.com/neolite/faster-dexter/releases/latest), либо соберите сами:
```sh
make
make test
```

Синтетический Metal- или CPU-бенчмарк (без скачивания весов):
```sh
./faster_dexter --bench --warmup 3 --iters 10

# Чистый CPU-билд (ноль зависимостей от Metal/GPU — macOS Accelerate AMX или Linux/POSIX)
make faster_dexter_cpu                  # macOS / портативный Linux SIMD
make faster_dexter_cpu USE_OPENBLAS=1   # Linux с OpenBLAS
./faster_dexter_cpu --profile
./faster_dexter_cpu --profile --gemm-mode 2   # опциональный кэш FP32-весов (быстрее декодер)
```

Для запуска тестовых скриптов на CPU передайте `--bin ./faster_dexter_cpu`.

### 3. Скачивание весов `Dexter-1-0.8B` (~1.6 GB, Apache 2.0)
```sh
hf download SteelmanLabs/Dexter-1-0.8B --local-dir models/Dexter-1-0.8B
```

### 4. Расширение для Chrome / Brave (MV3)
Установите лёгкие зависимости моста (`numpy`, `pillow`, `tokenizers`, `websockets`):
```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./scripts/start_dexter_chrome.sh
```

Затем в **Chrome** или **Brave**:
1. Откройте `chrome://extensions` (или `brave://extensions`) и включите **Developer mode**.
2. Нажмите **Load unpacked** и выберите папку `chrome-extension/`.
3. Нажмите на иконку расширения, чтобы открыть Side Panel, введите промпт (например, `Click the Search bar`) и нажмите `Cmd+Enter`.

### 5. Drop-in MCP-сервер (Claude Code, Codex, Cursor, Antigravity, Pi)
`faster-dexter` предоставляет ровно те же MCP-инструменты `act` (`pointer`, `click`, `drag`, `move`, `scroll`, `type`, `key`, `wait`) и `close`, что и [`Steelman-Labs/dexter`](https://github.com/Steelman-Labs/dexter), но на нативном Metal `16 Hz`:

```sh
# Claude Code
claude mcp add faster-dexter -- /path/to/faster-dexter/scripts/start_dexter_mcp.sh
```

Или в конфигурации любого MCP-клиента (`mcpServers`):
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

## Настройки обработки кадра

Раннер, MCP и мост Chrome принимают `--max-frame-pixels` (65536–518400, по умолчанию 518400). Значение 425984 уменьшает общий кадр, сохраняя размер фовеи и систему координат экрана. На одном снимке 3600×2338 сетка уменьшилась с 864×576 до 800×512. Базовый режим дал 9 попаданий из 12, уменьшенный кадр — 10. Остальные лимиты экспериментальные. Перед переключением проверьте мелкие элементы на своих экранах.

MCP каждый раз получает свежий снимок. Декодированные пиксели и патчи используются повторно только при совпадении байтов JPEG и области захвата. С флагом `--native-jpeg` MCP возвращает исходный JPEG после действия вместе с метаданными. Размер ответа может вырасти. Без флага сохраняется качество JPEG 75.

```sh
./scripts/start_dexter_mcp.sh --max-frame-pixels 425984 --native-jpeg
./scripts/start_dexter_chrome.sh --max-frame-pixels 425984
```

## План развития
- [x] Нативный Zig + Apple Metal движок на `16 Hz` (`58–64 ms/шаг` на M1 Pro, 4-уровневый кэш префикса, `DXFD`, `settle`/`hires` click-gating)
- [x] Кроссплатформенный **CPU-бэкенд без GPU** (`faster_dexter_cpu`: `4–5 Hz` на M1 Pro CPU через Accelerate AMX + чанковый WY GDN; поддержка Linux/POSIX и OpenBLAS)
- [x] Расширение для Chrome / Brave (MV3, CDP захват/клики, Side Panel, Shadow-DOM оверлей траектории)
- [x] Drop-in MCP-сервер (`act` + `close`, 1-в-1 совместимость с `Steelman-Labs/dexter`)
- [ ] Встроенный BPE-токенайзер + WebSocket/HTTP на чистом Zig (один бинарник `faster_dexter serve` без Python)
- [ ] Нативный `ScreenCaptureKit` захват экрана macOS (кадры напрямую в память без диска)
- [ ] Нативный **CUDA**-бэкенд (`cuBLAS` + Tensor Cores → `40–100 Hz` на RTX 4060 / 5060 Ti)
- [ ] Универсальный **WGSL (`wgpu-native`)** бэкенд для **Android** (on-device Vulkan), Windows/Linux (AMD/Intel) и браузерного WebGPU

## Лицензия

Apache License 2.0 (см. [LICENSE](LICENSE)). Веса модели принадлежат [Steelman Labs](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B) (Apache 2.0).
