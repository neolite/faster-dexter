// ============================================================================
// Portable CPU Compute Backend for Dexter-1-0.8B (`src/dexter_cpu_compute.c`)
// ============================================================================
// Implements the exact `mc_*` C-ABI surface used by `src/dexter_engine.zig`
// and `src/dexter_run.zig` with ZERO Metal/GPU dependencies.
//
// - macOS (Apple Silicon / Intel): uses Accelerate `cblas_sgemm` (AMX) + pthreads
// - Linux / Android / Windows: uses OpenBLAS (if -DUSE_OPENBLAS) or built-in
//   multithreaded tiled SIMD GEMM + pthreads
// - Preserves 100% of Dexter's prefix caching, slot 0/1 checkpoints, DXFD delta
//   packets, and daemon/CLI/benchmark interfaces.
// ============================================================================

#include "metal_compute.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <malloc.h>
#include <stdarg.h>
#include <sys/stat.h>

// Ensure binary stdin/stdout and binary open() default for DXFR/DXFD & safetensors on Windows
__attribute__((constructor)) static void dexter_win32_binary_stdio(void) {
    _fmode = _O_BINARY;
    _setmode(0, _O_BINARY);
    _setmode(1, _O_BINARY);
}

// Minimal POSIX shims missing from MinGW/Win32 CRT
intptr_t pread(int fd, void* buf, size_t nbyte, int64_t offset) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = (DWORD)(offset & 0xFFFFFFFFULL);
    ov.OffsetHigh = (DWORD)((uint64_t)offset >> 32);
    DWORD to_read = (nbyte > 0x40000000u) ? 0x40000000u : (DWORD)nbyte;
    DWORD got = 0;
    if (!ReadFile(h, buf, to_read, &got, &ov)) {
        if (GetLastError() == ERROR_HANDLE_EOF) return 0;
        return -1;
    }
    return (intptr_t)got;
}
int fcntl(int fd, int cmd, ...) { (void)fd; (void)cmd; return 0; }
#else
#include <pthread.h>
#include <sys/time.h>
#include <unistd.h>
#endif

#ifdef __APPLE__
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include <sys/sysctl.h>
#define DEXTER_HAS_CBLAS 1
#elif defined(USE_OPENBLAS)
#include <cblas.h>
#define DEXTER_HAS_CBLAS 1
#else
#define DEXTER_HAS_CBLAS 0
#endif

// ----------------------------------------------------------------------------
// FP16 conversion helpers
// ----------------------------------------------------------------------------
#if defined(__FLT16_MANT_DIG__)
typedef _Float16 dex_f16_t;
static inline float f16_to_f32(uint16_t bits) {
    dex_f16_t h;
    memcpy(&h, &bits, sizeof(h));
    return (float)h;
}
static inline uint16_t f32_to_f16(float f) {
    dex_f16_t h = (dex_f16_t)f;
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}
#else
static inline float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (e == 0u) {
        if (m == 0u) {
            f = s;
        } else {
            e = 127u - 14u;
            while ((m & 0x0400u) == 0u) { m <<= 1; e--; }
            m &= 0x03FFu;
            f = s | (e << 23) | (m << 13);
        }
    } else if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}
static inline uint16_t f32_to_f16(float x) {
    uint32_t f;
    memcpy(&f, &x, sizeof(f));
    uint32_t s = (f >> 16) & 0x8000u;
    int32_t e = (int32_t)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = f & 0x007FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t half = (1u << (shift - 1u));
        return (uint16_t)(s | ((m + half) >> shift));
    } else if (e >= 31) {
        return (uint16_t)(s | 0x7C00u | (m ? 0x0200u : 0u));
    }
    return (uint16_t)(s | ((uint32_t)e << 10) | ((m + 0x1000u) >> 13));
}
#endif

static inline float clampf_dex(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float dexter_erf_approx(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabsf(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t);
    return s * (1.0f - poly * expf(-ax * ax));
}

static inline float dexter_apply_epilogue(float v, uint32_t epilogue, float bias_val) {
    if (epilogue & 1u) v += bias_val;
    if (epilogue & 4u) {
        float inner = clampf_dex(0.7978845608f * (v + 0.044715f * v * v * v), -15.0f, 15.0f);
        v = 0.5f * v * (1.0f + tanhf(inner));
    } else if (epilogue & 8u) {
        v = 0.5f * v * (1.0f + dexter_erf_approx(v * 0.7071067811865475f));
    }
    return v;
}

static inline float sigmoidf_safe(float v) {
    return (v >= 0.0f) ? (1.0f / (1.0f + expf(-v))) : (expf(v) / (1.0f + expf(v)));
}

// ----------------------------------------------------------------------------
// Persistent low-latency pthread pool
// ----------------------------------------------------------------------------
typedef void (*DexTaskFn)(uint32_t tid, uint32_t n_threads, void* ctx);

#define DEXTER_MAX_THREADS 16

#ifdef _WIN32
typedef struct {
    HANDLE threads[DEXTER_MAX_THREADS];
    CRITICAL_SECTION mu;
    CONDITION_VARIABLE cv_work;
    CONDITION_VARIABLE cv_done;
    uint32_t n_threads;
    uint64_t gen;
    uint32_t active_workers;
    uint32_t done_workers;
    bool shutdown;
    DexTaskFn fn;
    void* ctx;
} CpuPool;

typedef struct {
    CpuPool* pool;
    uint32_t tid;
} WorkerArg;

static DWORD WINAPI cpu_worker_main(LPVOID argp) {
    WorkerArg arg = *(WorkerArg*)argp;
    free(argp);
    CpuPool* p = arg.pool;
    uint32_t tid = arg.tid;
    uint64_t my_gen = 0;

    EnterCriticalSection(&p->mu);
    for (;;) {
        while (!p->shutdown && p->gen == my_gen) {
            SleepConditionVariableCS(&p->cv_work, &p->mu, INFINITE);
        }
        if (p->shutdown) break;
        my_gen = p->gen;
        DexTaskFn fn = p->fn;
        void* ctx = p->ctx;
        uint32_t nt = p->active_workers;
        LeaveCriticalSection(&p->mu);

        if (tid < nt && fn) {
            fn(tid, nt, ctx);
        }

        EnterCriticalSection(&p->mu);
        p->done_workers++;
        if (p->done_workers + 1u >= p->n_threads) {
            WakeConditionVariable(&p->cv_done);
        }
    }
    LeaveCriticalSection(&p->mu);
    return 0;
}

static uint32_t detect_cpu_threads(void) {
    const char* env = getenv("DEXTER_CPU_THREADS");
    if (env && env[0] != '\0') {
        int v = atoi(env);
        if (v >= 1 && v <= DEXTER_MAX_THREADS) return (uint32_t)v;
    }
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    DWORD n = si.dwNumberOfProcessors;
    if (n < 1) n = 4;
    if (n > 8) n = 8;
    return (uint32_t)n;
}

static void pool_init(CpuPool* p) {
    memset(p, 0, sizeof(*p));
    p->n_threads = detect_cpu_threads();
    InitializeCriticalSection(&p->mu);
    InitializeConditionVariable(&p->cv_work);
    InitializeConditionVariable(&p->cv_done);
    for (uint32_t t = 1; t < p->n_threads; ++t) {
        WorkerArg* wa = (WorkerArg*)malloc(sizeof(WorkerArg));
        wa->pool = p;
        wa->tid = t;
        p->threads[t] = CreateThread(NULL, 0, cpu_worker_main, wa, 0, NULL);
    }
}

static void pool_destroy(CpuPool* p) {
    if (p->n_threads <= 1) {
        DeleteCriticalSection(&p->mu);
        return;
    }
    EnterCriticalSection(&p->mu);
    p->shutdown = true;
    WakeAllConditionVariable(&p->cv_work);
    LeaveCriticalSection(&p->mu);
    for (uint32_t t = 1; t < p->n_threads; ++t) {
        WaitForSingleObject(p->threads[t], INFINITE);
        CloseHandle(p->threads[t]);
    }
    DeleteCriticalSection(&p->mu);
}

static void pool_run(CpuPool* p, uint32_t n_tasks, DexTaskFn fn, void* ctx) {
    if (n_tasks == 0) return;
    if (p->n_threads <= 1 || n_tasks <= 1) {
        fn(0, 1, ctx);
        return;
    }
    uint32_t active = (n_tasks < p->n_threads) ? n_tasks : p->n_threads;
    EnterCriticalSection(&p->mu);
    p->fn = fn;
    p->ctx = ctx;
    p->active_workers = active;
    p->done_workers = 0;
    p->gen++;
    WakeAllConditionVariable(&p->cv_work);
    LeaveCriticalSection(&p->mu);

    fn(0, active, ctx);

    EnterCriticalSection(&p->mu);
    while (p->done_workers + 1u < p->n_threads) {
        SleepConditionVariableCS(&p->cv_done, &p->mu, INFINITE);
    }
    LeaveCriticalSection(&p->mu);
}
#else
typedef struct {
    pthread_t threads[DEXTER_MAX_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    uint32_t n_threads;
    uint64_t gen;
    uint32_t active_workers;
    uint32_t done_workers;
    bool shutdown;
    DexTaskFn fn;
    void* ctx;
} CpuPool;

typedef struct {
    CpuPool* pool;
    uint32_t tid;
} WorkerArg;

static void* cpu_worker_main(void* argp) {
    WorkerArg arg = *(WorkerArg*)argp;
    free(argp);
    CpuPool* p = arg.pool;
    uint32_t tid = arg.tid;
    uint64_t my_gen = 0;

    pthread_mutex_lock(&p->mu);
    for (;;) {
        while (!p->shutdown && p->gen == my_gen) {
            pthread_cond_wait(&p->cv_work, &p->mu);
        }
        if (p->shutdown) break;
        my_gen = p->gen;
        DexTaskFn fn = p->fn;
        void* ctx = p->ctx;
        uint32_t nt = p->active_workers;
        pthread_mutex_unlock(&p->mu);

        if (tid < nt && fn) {
            fn(tid, nt, ctx);
        }

        pthread_mutex_lock(&p->mu);
        p->done_workers++;
        if (p->done_workers + 1u >= p->n_threads) {
            pthread_cond_signal(&p->cv_done);
        }
    }
    pthread_mutex_unlock(&p->mu);
    return NULL;
}

static uint32_t detect_cpu_threads(void) {
    const char* env = getenv("DEXTER_CPU_THREADS");
    if (env && env[0] != '\0') {
        int v = atoi(env);
        if (v >= 1 && v <= DEXTER_MAX_THREADS) return (uint32_t)v;
    }
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 4;
    if (n > 8) n = 8; // sweet spot for L2/L3 cache + memory bandwidth
    return (uint32_t)n;
}

static void pool_init(CpuPool* p) {
    memset(p, 0, sizeof(*p));
    p->n_threads = detect_cpu_threads();
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    for (uint32_t t = 1; t < p->n_threads; ++t) {
        WorkerArg* wa = (WorkerArg*)malloc(sizeof(WorkerArg));
        wa->pool = p;
        wa->tid = t;
        pthread_create(&p->threads[t], NULL, cpu_worker_main, wa);
    }
}

static void pool_destroy(CpuPool* p) {
    if (p->n_threads <= 1) {
        pthread_mutex_destroy(&p->mu);
        pthread_cond_destroy(&p->cv_work);
        pthread_cond_destroy(&p->cv_done);
        return;
    }
    pthread_mutex_lock(&p->mu);
    p->shutdown = true;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);
    for (uint32_t t = 1; t < p->n_threads; ++t) {
        pthread_join(p->threads[t], NULL);
    }
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv_work);
    pthread_cond_destroy(&p->cv_done);
}

static void pool_run(CpuPool* p, uint32_t n_tasks, DexTaskFn fn, void* ctx) {
    if (n_tasks == 0) return;
    if (p->n_threads <= 1 || n_tasks <= 1) {
        fn(0, 1, ctx);
        return;
    }
    uint32_t active = (n_tasks < p->n_threads) ? n_tasks : p->n_threads;
    pthread_mutex_lock(&p->mu);
    p->fn = fn;
    p->ctx = ctx;
    p->active_workers = active;
    p->done_workers = 0;
    p->gen++;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);

    // Main thread executes slice 0
    fn(0, active, ctx);

    pthread_mutex_lock(&p->mu);
    while (p->done_workers + 1u < p->n_threads) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}
#endif

// ----------------------------------------------------------------------------
// Compute Context, Buffer, Command structures
// ----------------------------------------------------------------------------
struct MetalBuf {
    void* data;
    size_t len;
    float* fp32_cache;     // optional lazily-converted FP32 shadow for weight buffers
    size_t fp32_cache_elems;
};

struct MetalCmd {
    MetalCompute* mc;
    double t0_ms;
};

struct MetalCompute {
    uint64_t budget_bytes;
    uint64_t allocated_bytes;
    int dexter_gemm_mode;
    bool cache_fp32_weights;
    CpuPool pool;
    // Reusable aligned FP32 scratch buffers for on-the-fly FP16->FP32 conversion
    float* scratch_w;
    size_t scratch_w_cap;
    float* scratch_x;
    size_t scratch_x_cap;
    float* scratch_y;
    size_t scratch_y_cap;
    float* scratch_attn_q;
    size_t scratch_attn_q_cap;
    float* scratch_attn_k;
    size_t scratch_attn_k_cap;
    float* scratch_attn_v;
    size_t scratch_attn_v_cap;
    float* scratch_attn_s;
    size_t scratch_attn_s_cap;
    float* scratch_attn_o;
    size_t scratch_attn_o_cap;
    struct MetalCmd cmd_singleton;
};

static void* alloc_aligned64(size_t bytes) {
    size_t sz = (bytes == 0) ? 64 : ((bytes + 63u) & ~(size_t)63u);
#ifdef _WIN32
    void* ptr = _aligned_malloc(sz, 64);
    if (!ptr) return NULL;
#else
    void* ptr = NULL;
    if (posix_memalign(&ptr, 64, sz) != 0) return NULL;
#endif
    memset(ptr, 0, sz);
    return ptr;
}

static void free_aligned64(void* ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

static float* ensure_scratch(float** buf, size_t* cap, size_t need_elems) {
    if (need_elems <= *cap && *buf != NULL) return *buf;
    free_aligned64(*buf);
    size_t new_cap = (need_elems < 4096) ? 4096 : need_elems;
    *buf = (float*)alloc_aligned64(new_cap * sizeof(float));
    *cap = (*buf != NULL) ? new_cap : 0;
    return *buf;
}

double mc_now_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1000.0 + (double)tv.tv_usec * 0.001;
#endif
}

uint64_t mc_device_wired_max(void) {
#ifdef _WIN32
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st) && st.ullTotalPhys > 0) {
        return (uint64_t)((st.ullTotalPhys * 80ULL) / 100ULL);
    }
    return (uint64_t)8u * 1024u * 1024u * 1024u;
#elif defined(__APPLE__)
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0 && mem > 0) {
        return (mem * 80u) / 100u;
    }
    return (uint64_t)8u * 1024u * 1024u * 1024u;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psize > 0) {
        return ((uint64_t)pages * (uint64_t)psize * 80u) / 100u;
    }
    return (uint64_t)8u * 1024u * 1024u * 1024u;
#endif
}

MetalCompute* mc_create_from_source(const char* metal_source_utf8, size_t source_len, uint64_t max_budget_bytes, MetalComputeInfo* out_info) {
    (void)metal_source_utf8;
    (void)source_len;
    MetalCompute* mc = (MetalCompute*)calloc(1, sizeof(MetalCompute));
    if (!mc) return NULL;
    mc->budget_bytes = (max_budget_bytes > 0) ? max_budget_bytes : mc_device_wired_max();
    mc->dexter_gemm_mode = 1;
    const char* cache_env = getenv("DEXTER_CPU_FP32_CACHE");
    mc->cache_fp32_weights = (cache_env && cache_env[0] == '1');
    pool_init(&mc->pool);

    if (out_info) {
        memset(out_info, 0, sizeof(*out_info));
#if defined(__APPLE__)
        snprintf(out_info->device_name, sizeof(out_info->device_name), "CPU (Apple Accelerate AMX + %u threads)", mc->pool.n_threads);
#elif defined(USE_OPENBLAS)
        snprintf(out_info->device_name, sizeof(out_info->device_name), "CPU (OpenBLAS + %u threads)", mc->pool.n_threads);
#else
        snprintf(out_info->device_name, sizeof(out_info->device_name), "CPU (Portable SIMD + %u threads)", mc->pool.n_threads);
#endif
#ifdef FASTER_DEXTER_METAL_COMPUTE_H
        out_info->recommended_max_working_set = mc_device_wired_max();
        out_info->max_budget_bytes = mc->budget_bytes;
        out_info->has_residency_sets = 0;
#else
        out_info->wired_max_bytes = mc->budget_bytes;
        out_info->wired_allocated_bytes = 0;
#endif
    }
    return mc;
}

void mc_destroy(MetalCompute* mc) {
    if (!mc) return;
    pool_destroy(&mc->pool);
    free_aligned64(mc->scratch_w);
    free_aligned64(mc->scratch_x);
    free_aligned64(mc->scratch_y);
    free_aligned64(mc->scratch_attn_q);
    free_aligned64(mc->scratch_attn_k);
    free_aligned64(mc->scratch_attn_v);
    free_aligned64(mc->scratch_attn_s);
    free_aligned64(mc->scratch_attn_o);
    free(mc);
}

MetalBuf* mc_alloc_buf(MetalCompute* mc, size_t bytes, const char* tag) {
    (void)tag;
    if (!mc) return NULL;
    if (mc->budget_bytes > 0 && mc->allocated_bytes + bytes > mc->budget_bytes) {
        return NULL;
    }
    void* data = alloc_aligned64(bytes);
    if (!data) return NULL;
    MetalBuf* b = (MetalBuf*)calloc(1, sizeof(MetalBuf));
    if (!b) {
        free_aligned64(data);
        return NULL;
    }
    b->data = data;
    b->len = bytes;
    mc->allocated_bytes += bytes;
    return b;
}

void mc_free_buf(MetalCompute* mc, MetalBuf* buf) {
    if (!buf) return;
    if (mc) {
        if (mc->allocated_bytes >= buf->len) mc->allocated_bytes -= buf->len;
        else mc->allocated_bytes = 0;
    }
    free_aligned64(buf->fp32_cache);
    free_aligned64(buf->data);
    free(buf);
}

void* mc_buf_ptr(MetalBuf* buf) {
    return buf ? buf->data : NULL;
}

size_t mc_buf_len(MetalBuf* buf) {
    return buf ? buf->len : 0;
}

uint64_t mc_wired_allocated(MetalCompute* mc) {
    return mc ? mc->allocated_bytes : 0;
}

void mc_set_dexter_gemm_mode(MetalCompute* mc, int mode) {
    if (!mc) return;
    mc->dexter_gemm_mode = mode;
    if (mode == 2) mc->cache_fp32_weights = true;
}

int mc_get_dexter_gemm_mode(MetalCompute* mc) {
    return mc ? mc->dexter_gemm_mode : 0;
}

MetalCmd* mc_cmd_begin(MetalCompute* mc) {
    if (!mc) return NULL;
    mc->cmd_singleton.mc = mc;
    mc->cmd_singleton.t0_ms = mc_now_ms();
    return &mc->cmd_singleton;
}

void mc_cmd_commit(MetalCmd* cmd) { (void)cmd; }

double mc_cmd_wait(MetalCmd* cmd, int* out_err) {
    if (out_err) *out_err = 0;
    if (!cmd) return 0.0;
    double dt = mc_now_ms() - cmd->t0_ms;
    return dt > 0.0 ? dt : 0.0;
}

double mc_cmd_commit_and_wait(MetalCmd* cmd, int* out_err) {
    return mc_cmd_wait(cmd, out_err);
}

void mc_cmd_barrier(MetalCmd* cmd) { (void)cmd; }

// ----------------------------------------------------------------------------
// Parallel FP16 -> FP32 conversion helper
// ----------------------------------------------------------------------------
typedef struct {
    const uint16_t* src;
    float* dst;
    size_t count;
} CvtF16Ctx;

static void cvt_f16_to_f32_task(uint32_t tid, uint32_t nt, void* ctxp) {
    CvtF16Ctx* c = (CvtF16Ctx*)ctxp;
    size_t chunk = (c->count + nt - 1u) / nt;
    size_t s0 = (size_t)tid * chunk;
    size_t s1 = s0 + chunk;
    if (s1 > c->count) s1 = c->count;
    const uint16_t* src = c->src;
    float* dst = c->dst;
    for (size_t i = s0; i < s1; ++i) {
        dst[i] = f16_to_f32(src[i]);
    }
}

static void convert_f16_to_f32_parallel(CpuPool* pool, const uint16_t* src, float* dst, size_t count) {
    if (count < 16384u) {
        for (size_t i = 0; i < count; ++i) dst[i] = f16_to_f32(src[i]);
        return;
    }
    CvtF16Ctx ctx = { src, dst, count };
    pool_run(pool, pool->n_threads, cvt_f16_to_f32_task, &ctx);
}

// ----------------------------------------------------------------------------
// Core utility ops: copy, rmsnorm, zero, mul, add_bias, gelu
// ----------------------------------------------------------------------------
void mc_cmd_copy_f32(MetalCmd* cmd, MetalBuf* src, size_t src_off, MetalBuf* dst, size_t dst_off, uint32_t N) {
    (void)cmd;
    memcpy((uint8_t*)dst->data + dst_off, (const uint8_t*)src->data + src_off, (size_t)N * sizeof(float));
}

typedef struct {
    const float* x;
    const float* w;
    float* out_f32;
    uint16_t* out_f16;
    uint32_t D;
    uint32_t B;
    float eps;
    uint32_t has_weight;
} RmsNormCtx;

static void rmsnorm_task(uint32_t tid, uint32_t nt, void* ctxp) {
    RmsNormCtx* c = (RmsNormCtx*)ctxp;
    for (uint32_t b = tid; b < c->B; b += nt) {
        const float* xr = c->x + (size_t)b * c->D;
        float ss = 0.0f;
        for (uint32_t i = 0; i < c->D; ++i) ss += xr[i] * xr[i];
        float inv = 1.0f / sqrtf(ss / (float)c->D + c->eps);
        if (c->out_f16) {
            uint16_t* yr = c->out_f16 + (size_t)b * c->D;
            if (c->has_weight) {
                for (uint32_t i = 0; i < c->D; ++i) yr[i] = f32_to_f16(xr[i] * inv * c->w[i]);
            } else {
                for (uint32_t i = 0; i < c->D; ++i) yr[i] = f32_to_f16(xr[i] * inv);
            }
        } else {
            float* yr = c->out_f32 + (size_t)b * c->D;
            if (c->has_weight) {
                for (uint32_t i = 0; i < c->D; ++i) yr[i] = xr[i] * inv * c->w[i];
            } else {
                for (uint32_t i = 0; i < c->D; ++i) yr[i] = xr[i] * inv;
            }
        }
    }
}

void mc_cmd_rmsnorm_b(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* w, MetalBuf* out, size_t out_off, uint32_t N, float eps, uint32_t has_weight, uint32_t B) {
    RmsNormCtx ctx = {
        (const float*)((const uint8_t*)x->data + x_off),
        w ? (const float*)w->data : NULL,
        (float*)((uint8_t*)out->data + out_off),
        NULL,
        N, B, eps, has_weight
    };
    pool_run(&cmd->mc->pool, B, rmsnorm_task, &ctx);
}

void mc_cmd_dexter_rmsnorm_h_off(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* w, MetalBuf* out_h, size_t out_off, uint32_t B, uint32_t D, float eps) {
    RmsNormCtx ctx = {
        (const float*)((const uint8_t*)x->data + x_off),
        (const float*)w->data,
        NULL,
        (uint16_t*)((uint8_t*)out_h->data + out_off),
        D, B, eps, 1u
    };
    pool_run(&cmd->mc->pool, B, rmsnorm_task, &ctx);
}

void mc_cmd_dexter_rmsnorm_h(MetalCmd* cmd, MetalBuf* x, MetalBuf* w, MetalBuf* out_h, uint32_t B, uint32_t D, float eps) {
    mc_cmd_dexter_rmsnorm_h_off(cmd, x, 0, w, out_h, 0, B, D, eps);
}

void mc_cmd_dexter_zero(MetalCmd* cmd, MetalBuf* dst, uint32_t count) {
    (void)cmd;
    memset(dst->data, 0, (size_t)count * sizeof(float));
}

void mc_cmd_dexter_mul(MetalCmd* cmd, MetalBuf* dst, MetalBuf* src, uint32_t count) {
    (void)cmd;
    float* d = (float*)dst->data;
    const float* s = (const float*)src->data;
    for (uint32_t i = 0; i < count; ++i) d[i] *= s[i];
}

void mc_cmd_dexter_add_bias(MetalCmd* cmd, MetalBuf* y, MetalBuf* b, uint32_t N, uint32_t D) {
    (void)cmd;
    float* yp = (float*)y->data;
    const float* bp = (const float*)b->data;
    for (uint32_t n = 0; n < N; ++n) {
        float* row = yp + (size_t)n * D;
        for (uint32_t d = 0; d < D; ++d) row[d] += bp[d];
    }
}

void mc_cmd_dexter_gelu(MetalCmd* cmd, MetalBuf* x, uint32_t count, uint32_t approx) {
    (void)cmd;
    float* xp = (float*)x->data;
    if (approx) {
        for (uint32_t i = 0; i < count; ++i) {
            float v = xp[i];
            float inner = clampf_dex(0.7978845608f * (v + 0.044715f * v * v * v), -15.0f, 15.0f);
            xp[i] = 0.5f * v * (1.0f + tanhf(inner));
        }
    } else {
        for (uint32_t i = 0; i < count; ++i) {
            float v = xp[i];
            xp[i] = 0.5f * v * (1.0f + dexter_erf_approx(v * 0.7071067811865475f));
        }
    }
}

// ----------------------------------------------------------------------------
// Vision ops: add_pos, layernorm, qkv_rope, vit_attn
// ----------------------------------------------------------------------------
typedef struct {
    float* hidden;
    const float* bias;
    const float* pos_table;
    const uint32_t* indices;
    const float* weights;
    uint32_t N;
    uint32_t D;
} VitAddPosCtx;

static void vit_add_pos_task(uint32_t tid, uint32_t nt, void* ctxp) {
    VitAddPosCtx* c = (VitAddPosCtx*)ctxp;
    for (uint32_t n = tid; n < c->N; n += nt) {
        float* row = c->hidden + (size_t)n * c->D;
        uint32_t idx0 = c->indices[0u * c->N + n];
        uint32_t idx1 = c->indices[1u * c->N + n];
        uint32_t idx2 = c->indices[2u * c->N + n];
        uint32_t idx3 = c->indices[3u * c->N + n];
        float w0 = c->weights[0u * c->N + n];
        float w1 = c->weights[1u * c->N + n];
        float w2 = c->weights[2u * c->N + n];
        float w3 = c->weights[3u * c->N + n];
        const float* p0 = c->pos_table + (size_t)idx0 * c->D;
        const float* p1 = c->pos_table + (size_t)idx1 * c->D;
        const float* p2 = c->pos_table + (size_t)idx2 * c->D;
        const float* p3 = c->pos_table + (size_t)idx3 * c->D;
        for (uint32_t d = 0; d < c->D; ++d) {
            row[d] += c->bias[d] + p0[d] * w0 + p1[d] * w1 + p2[d] * w2 + p3[d] * w3;
        }
    }
}

void mc_cmd_dexter_vit_add_pos(MetalCmd* cmd, MetalBuf* hidden, MetalBuf* bias, MetalBuf* pos_table, MetalBuf* indices, MetalBuf* weights, uint32_t N, uint32_t D) {
    VitAddPosCtx ctx = {
        (float*)hidden->data, (const float*)bias->data, (const float*)pos_table->data,
        (const uint32_t*)indices->data, (const float*)weights->data, N, D
    };
    pool_run(&cmd->mc->pool, N, vit_add_pos_task, &ctx);
}

typedef struct {
    const float* x;
    const float* w;
    const float* b;
    float* out_f32;
    uint16_t* out_f16;
    uint32_t N;
    uint32_t D;
    float eps;
} VitLnCtx;

static void vit_ln_task(uint32_t tid, uint32_t nt, void* ctxp) {
    VitLnCtx* c = (VitLnCtx*)ctxp;
    for (uint32_t row = tid; row < c->N; row += nt) {
        const float* xr = c->x + (size_t)row * c->D;
        float s1 = 0.0f;
        for (uint32_t i = 0; i < c->D; ++i) s1 += xr[i];
        float mean = s1 / (float)c->D;
        float s2 = 0.0f;
        for (uint32_t i = 0; i < c->D; ++i) {
            float d = xr[i] - mean;
            s2 += d * d;
        }
        float inv = 1.0f / sqrtf(s2 / (float)c->D + c->eps);
        if (c->out_f16) {
            uint16_t* yr = c->out_f16 + (size_t)row * c->D;
            for (uint32_t i = 0; i < c->D; ++i) {
                yr[i] = f32_to_f16((xr[i] - mean) * inv * c->w[i] + c->b[i]);
            }
        } else {
            float* yr = c->out_f32 + (size_t)row * c->D;
            for (uint32_t i = 0; i < c->D; ++i) {
                yr[i] = (xr[i] - mean) * inv * c->w[i] + c->b[i];
            }
        }
    }
}

void mc_cmd_dexter_vit_layernorm(MetalCmd* cmd, MetalBuf* x, MetalBuf* w, MetalBuf* b, MetalBuf* out, uint32_t N, uint32_t D, float eps) {
    VitLnCtx ctx = { (const float*)x->data, (const float*)w->data, (const float*)b->data, (float*)out->data, NULL, N, D, eps };
    pool_run(&cmd->mc->pool, N, vit_ln_task, &ctx);
}

void mc_cmd_dexter_vit_layernorm_h(MetalCmd* cmd, MetalBuf* x, MetalBuf* w, MetalBuf* b, MetalBuf* out_h, uint32_t N, uint32_t D, float eps) {
    VitLnCtx ctx = { (const float*)x->data, (const float*)w->data, (const float*)b->data, NULL, (uint16_t*)out_h->data, N, D, eps };
    pool_run(&cmd->mc->pool, N, vit_ln_task, &ctx);
}

typedef struct {
    const float* qkv_raw;
    const float* qkv_bias;
    const float* cos_tab;
    const float* sin_tab;
    void* q_out;
    void* k_out;
    void* v_out;
    uint32_t N;
    uint32_t n_heads;
    uint32_t head_dim;
    bool f16_head_major;
} VitQkvCtx;

static void vit_qkv_rope_task(uint32_t tid, uint32_t nt, void* ctxp) {
    VitQkvCtx* c = (VitQkvCtx*)ctxp;
    uint32_t D = c->n_heads * c->head_dim;
    uint32_t half_d = c->head_dim >> 1;
    for (uint32_t n = tid; n < c->N; n += nt) {
        const float* row = c->qkv_raw + (size_t)n * 3u * D;
        const float* ct = c->cos_tab + (size_t)n * c->head_dim;
        const float* st = c->sin_tab + (size_t)n * c->head_dim;
        for (uint32_t h = 0; h < c->n_heads; ++h) {
            uint32_t hb = h * c->head_dim;
            if (c->f16_head_major) {
                size_t out_base = ((size_t)h * c->N + n) * c->head_dim;
                uint16_t* qo = (uint16_t*)c->q_out + out_base;
                uint16_t* ko = (uint16_t*)c->k_out + out_base;
                uint16_t* vo = (uint16_t*)c->v_out + out_base;
                for (uint32_t d = 0; d < half_d; ++d) {
                    float q0 = row[hb + d] + c->qkv_bias[hb + d];
                    float q1 = row[hb + d + half_d] + c->qkv_bias[hb + d + half_d];
                    qo[d] = f32_to_f16(q0 * ct[d] - q1 * st[d]);
                    qo[d + half_d] = f32_to_f16(q1 * ct[d + half_d] + q0 * st[d + half_d]);

                    float k0 = row[D + hb + d] + c->qkv_bias[D + hb + d];
                    float k1 = row[D + hb + d + half_d] + c->qkv_bias[D + hb + d + half_d];
                    ko[d] = f32_to_f16(k0 * ct[d] - k1 * st[d]);
                    ko[d + half_d] = f32_to_f16(k1 * ct[d + half_d] + k0 * st[d + half_d]);

                    vo[d] = f32_to_f16(row[2u * D + hb + d] + c->qkv_bias[2u * D + hb + d]);
                    vo[d + half_d] = f32_to_f16(row[2u * D + hb + d + half_d] + c->qkv_bias[2u * D + hb + d + half_d]);
                }
            } else {
                size_t out_base = ((size_t)n * c->n_heads + h) * c->head_dim;
                float* qo = (float*)c->q_out + out_base;
                float* ko = (float*)c->k_out + out_base;
                float* vo = (float*)c->v_out + out_base;
                for (uint32_t d = 0; d < half_d; ++d) {
                    float q0 = row[hb + d] + c->qkv_bias[hb + d];
                    float q1 = row[hb + d + half_d] + c->qkv_bias[hb + d + half_d];
                    qo[d] = q0 * ct[d] - q1 * st[d];
                    qo[d + half_d] = q1 * ct[d + half_d] + q0 * st[d + half_d];

                    float k0 = row[D + hb + d] + c->qkv_bias[D + hb + d];
                    float k1 = row[D + hb + d + half_d] + c->qkv_bias[D + hb + d + half_d];
                    ko[d] = k0 * ct[d] - k1 * st[d];
                    ko[d + half_d] = k1 * ct[d + half_d] + k0 * st[d + half_d];

                    vo[d] = row[2u * D + hb + d] + c->qkv_bias[2u * D + hb + d];
                    vo[d + half_d] = row[2u * D + hb + d + half_d] + c->qkv_bias[2u * D + hb + d + half_d];
                }
            }
        }
    }
}

void mc_cmd_dexter_vit_qkv_rope(MetalCmd* cmd, MetalBuf* qkv_raw, MetalBuf* qkv_bias, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_out, MetalBuf* v_out, uint32_t N, uint32_t n_heads, uint32_t head_dim) {
    VitQkvCtx ctx = { (const float*)qkv_raw->data, (const float*)qkv_bias->data, (const float*)cos_tab->data, (const float*)sin_tab->data, q_out->data, k_out->data, v_out->data, N, n_heads, head_dim, false };
    pool_run(&cmd->mc->pool, N, vit_qkv_rope_task, &ctx);
}

void mc_cmd_dexter_vit_qkv_rope_h(MetalCmd* cmd, MetalBuf* qkv_raw, MetalBuf* qkv_bias, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_out, MetalBuf* v_out, uint32_t N, uint32_t n_heads, uint32_t head_dim) {
    VitQkvCtx ctx = { (const float*)qkv_raw->data, (const float*)qkv_bias->data, (const float*)cos_tab->data, (const float*)sin_tab->data, q_out->data, k_out->data, v_out->data, N, n_heads, head_dim, true };
    pool_run(&cmd->mc->pool, N, vit_qkv_rope_task, &ctx);
}

// ViT bidirectional attention: Q, K, V are FP16 head-major [n_heads, N, head_dim], out is FP16 [N, n_heads, head_dim].
typedef struct {
    const uint16_t* Q;
    const uint16_t* K;
    const uint16_t* V;
    uint16_t* out;
    uint32_t N;
    uint32_t n_heads;
    uint32_t head_dim;
    float scale;
} VitAttnCtx;

static void vit_attn_task(uint32_t tid, uint32_t nt, void* ctxp) {
    VitAttnCtx* c = (VitAttnCtx*)ctxp;
    uint32_t N = c->N;
    uint32_t D = c->head_dim;
    float* q_buf = (float*)malloc((size_t)N * D * sizeof(float));
    float* k_buf = (float*)malloc((size_t)N * D * sizeof(float));
    float* v_buf = (float*)malloc((size_t)N * D * sizeof(float));
    float* s_buf = (float*)malloc((size_t)N * N * sizeof(float));
    float* o_buf = (float*)malloc((size_t)N * D * sizeof(float));
    if (!q_buf || !k_buf || !v_buf || !s_buf || !o_buf) {
        free(q_buf); free(k_buf); free(v_buf); free(s_buf); free(o_buf);
        return;
    }

    for (uint32_t h = tid; h < c->n_heads; h += nt) {
        size_t hoff = (size_t)h * N * D;
        const uint16_t* Qh = c->Q + hoff;
        const uint16_t* Kh = c->K + hoff;
        const uint16_t* Vh = c->V + hoff;
        size_t nd = (size_t)N * D;
        for (size_t i = 0; i < nd; ++i) {
            q_buf[i] = f16_to_f32(Qh[i]);
            k_buf[i] = f16_to_f32(Kh[i]);
            v_buf[i] = f16_to_f32(Vh[i]);
        }

#if DEXTER_HAS_CBLAS
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)N, (int)N, (int)D, c->scale, q_buf, (int)D, k_buf, (int)D, 0.0f, s_buf, (int)N);
#else
        for (uint32_t i = 0; i < N; ++i) {
            const float* qi = q_buf + (size_t)i * D;
            float* si = s_buf + (size_t)i * N;
            for (uint32_t j = 0; j < N; ++j) {
                const float* kj = k_buf + (size_t)j * D;
                float dot = 0.0f;
                for (uint32_t d = 0; d < D; ++d) dot += qi[d] * kj[d];
                si[j] = dot * c->scale;
            }
        }
#endif
        for (uint32_t i = 0; i < N; ++i) {
            float* si = s_buf + (size_t)i * N;
            float m = -1e30f;
            for (uint32_t j = 0; j < N; ++j) if (si[j] > m) m = si[j];
            float sum = 0.0f;
            for (uint32_t j = 0; j < N; ++j) {
                float e = expf(si[j] - m);
                si[j] = e;
                sum += e;
            }
            float inv = 1.0f / sum;
            for (uint32_t j = 0; j < N; ++j) si[j] *= inv;
        }
#if DEXTER_HAS_CBLAS
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)N, (int)D, (int)N, 1.0f, s_buf, (int)N, v_buf, (int)D, 0.0f, o_buf, (int)D);
#else
        memset(o_buf, 0, nd * sizeof(float));
        for (uint32_t i = 0; i < N; ++i) {
            const float* pi = s_buf + (size_t)i * N;
            float* oi = o_buf + (size_t)i * D;
            for (uint32_t j = 0; j < N; ++j) {
                float p = pi[j];
                const float* vj = v_buf + (size_t)j * D;
                for (uint32_t d = 0; d < D; ++d) oi[d] += p * vj[d];
            }
        }
#endif
        for (uint32_t i = 0; i < N; ++i) {
            const float* oi = o_buf + (size_t)i * D;
            uint16_t* dst = c->out + ((size_t)i * c->n_heads + h) * D;
            for (uint32_t d = 0; d < D; ++d) dst[d] = f32_to_f16(oi[d]);
        }
    }

    free(q_buf);
    free(k_buf);
    free(v_buf);
    free(s_buf);
    free(o_buf);
}

typedef struct {
    float* s_buf;
    uint32_t N;
} SoftmaxRowsCtx;

static void softmax_rows_task(uint32_t tid, uint32_t nt, void* ctxp) {
    SoftmaxRowsCtx* c = (SoftmaxRowsCtx*)ctxp;
    uint32_t N = c->N;
    for (uint32_t i = tid; i < N; i += nt) {
        float* si = c->s_buf + (size_t)i * N;
        float m = -1e30f;
        for (uint32_t j = 0; j < N; ++j) if (si[j] > m) m = si[j];
        float sum = 0.0f;
        for (uint32_t j = 0; j < N; ++j) {
            float e = expf(si[j] - m);
            si[j] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (uint32_t j = 0; j < N; ++j) si[j] *= inv;
    }
}

void mc_cmd_dexter_vit_attn(MetalCmd* cmd, MetalBuf* Q, MetalBuf* K, MetalBuf* V, MetalBuf* out, uint32_t N, uint32_t n_heads, uint32_t head_dim) {
#if DEXTER_HAS_CBLAS
    if (N >= 256u) {
        // Large N: avoid oversubscribing Accelerate BLAS & avoid per-call malloc/page-faults
        MetalCompute* mc = cmd->mc;
        size_t nd = (size_t)N * head_dim;
        size_t nn = (size_t)N * N;
        float* q_buf = ensure_scratch(&mc->scratch_attn_q, &mc->scratch_attn_q_cap, nd);
        float* k_buf = ensure_scratch(&mc->scratch_attn_k, &mc->scratch_attn_k_cap, nd);
        float* v_buf = ensure_scratch(&mc->scratch_attn_v, &mc->scratch_attn_v_cap, nd);
        float* s_buf = ensure_scratch(&mc->scratch_attn_s, &mc->scratch_attn_s_cap, nn);
        float* o_buf = ensure_scratch(&mc->scratch_attn_o, &mc->scratch_attn_o_cap, nd);
        float scale = 1.0f / sqrtf((float)head_dim);
        const uint16_t* Qp = (const uint16_t*)Q->data;
        const uint16_t* Kp = (const uint16_t*)K->data;
        const uint16_t* Vp = (const uint16_t*)V->data;
        uint16_t* Op = (uint16_t*)out->data;
        for (uint32_t h = 0; h < n_heads; ++h) {
            size_t hoff = (size_t)h * nd;
            convert_f16_to_f32_parallel(&mc->pool, Qp + hoff, q_buf, nd);
            convert_f16_to_f32_parallel(&mc->pool, Kp + hoff, k_buf, nd);
            convert_f16_to_f32_parallel(&mc->pool, Vp + hoff, v_buf, nd);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)N, (int)N, (int)head_dim, scale, q_buf, (int)head_dim, k_buf, (int)head_dim, 0.0f, s_buf, (int)N);
            SoftmaxRowsCtx sctx = { s_buf, N };
            pool_run(&mc->pool, N, softmax_rows_task, &sctx);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)N, (int)head_dim, (int)N, 1.0f, s_buf, (int)N, v_buf, (int)head_dim, 0.0f, o_buf, (int)head_dim);
            for (uint32_t i = 0; i < N; ++i) {
                const float* oi = o_buf + (size_t)i * head_dim;
                uint16_t* dst = Op + ((size_t)i * n_heads + h) * head_dim;
                for (uint32_t d = 0; d < head_dim; ++d) dst[d] = f32_to_f16(oi[d]);
            }
        }
        return;
    }
#endif
    VitAttnCtx ctx = {
        (const uint16_t*)Q->data, (const uint16_t*)K->data, (const uint16_t*)V->data,
        (uint16_t*)out->data, N, n_heads, head_dim, 1.0f / sqrtf((float)head_dim)
    };
    pool_run(&cmd->mc->pool, n_heads, vit_attn_task, &ctx);
}

// Legacy F32 ViT attention fallback (token-major F32 [N, n_heads, head_dim])
void mc_cmd_vit_attn(MetalCmd* cmd, MetalBuf* q, MetalBuf* k, MetalBuf* v, MetalBuf* out, uint32_t N, uint32_t n_heads, uint32_t head_dim) {
    (void)cmd;
    const float* Q = (const float*)q->data;
    const float* K = (const float*)k->data;
    const float* V = (const float*)v->data;
    float* O = (float*)out->data;
    float scale = 1.0f / sqrtf((float)head_dim);
    size_t stride = (size_t)n_heads * head_dim;
    float* scores = (float*)malloc((size_t)N * sizeof(float));
    if (!scores) return;
    for (uint32_t h = 0; h < n_heads; ++h) {
        for (uint32_t i = 0; i < N; ++i) {
            const float* qi = Q + (size_t)i * stride + (size_t)h * head_dim;
            float m = -1e30f;
            for (uint32_t j = 0; j < N; ++j) {
                const float* kj = K + (size_t)j * stride + (size_t)h * head_dim;
                float dot = 0.0f;
                for (uint32_t d = 0; d < head_dim; ++d) dot += qi[d] * kj[d];
                scores[j] = dot * scale;
                if (scores[j] > m) m = scores[j];
            }
            float sum = 0.0f;
            for (uint32_t j = 0; j < N; ++j) { scores[j] = expf(scores[j] - m); sum += scores[j]; }
            float inv = 1.0f / sum;
            float* oi = O + (size_t)i * stride + (size_t)h * head_dim;
            memset(oi, 0, (size_t)head_dim * sizeof(float));
            for (uint32_t j = 0; j < N; ++j) {
                float p = scores[j] * inv;
                const float* vj = V + (size_t)j * stride + (size_t)h * head_dim;
                for (uint32_t d = 0; d < head_dim; ++d) oi[d] += p * vj[d];
            }
        }
    }
    free(scores);
}

// ----------------------------------------------------------------------------
// GEMM (FP16 weights [M, K], FP32 or FP16 input [B, K] -> FP32 or FP16 out [B, M])
// ----------------------------------------------------------------------------
#if !DEXTER_HAS_CBLAS
typedef struct {
    const float* W;
    const float* X;
    float* Y;
    uint32_t M;
    uint32_t K;
    uint32_t B;
    bool accum;
} PortableGemmCtx;

static void portable_gemm_task(uint32_t tid, uint32_t nt, void* ctxp) {
    PortableGemmCtx* c = (PortableGemmCtx*)ctxp;
    uint32_t M = c->M, K = c->K, B = c->B;
    for (uint32_t m0 = tid * 4u; m0 < M; m0 += nt * 4u) {
        uint32_t m_end = (m0 + 4u < M) ? (m0 + 4u) : M;
        for (uint32_t b = 0; b < B; ++b) {
            const float* xb = c->X + (size_t)b * K;
            float* yb = c->Y + (size_t)b * M;
            if (m_end - m0 == 4u) {
                const float* w0 = c->W + (size_t)(m0 + 0u) * K;
                const float* w1 = c->W + (size_t)(m0 + 1u) * K;
                const float* w2 = c->W + (size_t)(m0 + 2u) * K;
                const float* w3 = c->W + (size_t)(m0 + 3u) * K;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    float xv = xb[k];
                    a0 += w0[k] * xv;
                    a1 += w1[k] * xv;
                    a2 += w2[k] * xv;
                    a3 += w3[k] * xv;
                }
                if (c->accum) {
                    yb[m0 + 0u] += a0; yb[m0 + 1u] += a1; yb[m0 + 2u] += a2; yb[m0 + 3u] += a3;
                } else {
                    yb[m0 + 0u] = a0;  yb[m0 + 1u] = a1;  yb[m0 + 2u] = a2;  yb[m0 + 3u] = a3;
                }
            } else {
                for (uint32_t m = m0; m < m_end; ++m) {
                    const float* wm = c->W + (size_t)m * K;
                    float a = 0.0f;
                    for (uint32_t k = 0; k < K; ++k) a += wm[k] * xb[k];
                    if (c->accum) yb[m] += a; else yb[m] = a;
                }
            }
        }
    }
}
#endif

typedef struct {
    const float* y_in;
    float* y_f32;
    uint16_t* y_f16;
    const float* bias;
    uint32_t M;
    uint32_t B;
    uint32_t epilogue;
    bool already_accum;
} EpilogueCtx;

static void epilogue_task(uint32_t tid, uint32_t nt, void* ctxp) {
    EpilogueCtx* c = (EpilogueCtx*)ctxp;
    for (uint32_t b = tid; b < c->B; b += nt) {
        const float* src = c->y_in + (size_t)b * c->M;
        if (c->epilogue & 16u) {
            uint16_t* dst = c->y_f16 + (size_t)b * c->M;
            for (uint32_t m = 0; m < c->M; ++m) {
                float bv = (c->epilogue & 1u) ? c->bias[m] : 0.0f;
                dst[m] = f32_to_f16(dexter_apply_epilogue(src[m], c->epilogue, bv));
            }
        } else {
            float* dst = c->y_f32 + (size_t)b * c->M;
            bool do_add = ((c->epilogue & 2u) != 0u) && !c->already_accum;
            for (uint32_t m = 0; m < c->M; ++m) {
                float bv = (c->epilogue & 1u) ? c->bias[m] : 0.0f;
                float v = dexter_apply_epilogue(src[m], c->epilogue, bv);
                if (do_add) dst[m] += v; else dst[m] = v;
            }
        }
    }
}

static const float* get_weight_f32(MetalCompute* mc, MetalBuf* W, size_t elems) {
    if (mc->cache_fp32_weights) {
        if (W->fp32_cache && W->fp32_cache_elems == elems) return W->fp32_cache;
        free_aligned64(W->fp32_cache);
        W->fp32_cache = (float*)alloc_aligned64(elems * sizeof(float));
        if (W->fp32_cache) {
            W->fp32_cache_elems = elems;
            convert_f16_to_f32_parallel(&mc->pool, (const uint16_t*)W->data, W->fp32_cache, elems);
            return W->fp32_cache;
        }
    }
    float* w_f32 = ensure_scratch(&mc->scratch_w, &mc->scratch_w_cap, elems);
    convert_f16_to_f32_parallel(&mc->pool, (const uint16_t*)W->data, w_f32, elems);
    return w_f32;
}

static void run_gemm_core(
    MetalCompute* mc,
    MetalBuf* W,
    const float* x_f32,
    float* y_f32,
    uint16_t* y_f16,
    const float* bias,
    uint32_t M,
    uint32_t K,
    uint32_t B,
    uint32_t epilogue
) {
    if (M == 0 || K == 0 || B == 0) return;
    const float* w_f32 = get_weight_f32(mc, W, (size_t)M * K);
    bool res_f16 = (epilogue & 16u) != 0u;
    bool has_gelu = (epilogue & (4u | 8u)) != 0u;
    bool has_bias = (epilogue & 1u) != 0u;
    bool is_accum = (!res_f16 && (epilogue & 2u) != 0u);
    bool direct_accum = is_accum && !has_gelu;

    float* gemm_dst = res_f16
        ? ensure_scratch(&mc->scratch_y, &mc->scratch_y_cap, (size_t)B * M)
        : (is_accum && !direct_accum ? ensure_scratch(&mc->scratch_y, &mc->scratch_y_cap, (size_t)B * M) : y_f32);

#if DEXTER_HAS_CBLAS
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasTrans,
        (int)B, (int)M, (int)K,
        1.0f, x_f32, (int)K, w_f32, (int)K,
        direct_accum ? 1.0f : 0.0f, gemm_dst, (int)M
    );
#else
    PortableGemmCtx gctx = { w_f32, x_f32, gemm_dst, M, K, B, direct_accum };
    pool_run(&mc->pool, (M + 3u) / 4u, portable_gemm_task, &gctx);
#endif

    if (res_f16 || has_bias || has_gelu || (is_accum && !direct_accum)) {
        EpilogueCtx ectx = { gemm_dst, y_f32, y_f16, bias, M, B, epilogue, direct_accum };
        pool_run(&mc->pool, B, epilogue_task, &ectx);
    }
}

void mc_cmd_dexter_gemm_f16_ex(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, MetalBuf* bias, uint32_t M, uint32_t K, uint32_t B, uint32_t epilogue) {
    const float* xf = (const float*)((const uint8_t*)x->data + x_off);
    float* yf = (float*)((uint8_t*)y->data + y_off);
    const float* bp = bias ? (const float*)bias->data : NULL;
    run_gemm_core(cmd->mc, W, xf, yf, NULL, bp, M, K, B, epilogue);
}

void mc_cmd_dexter_gemm_f16_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    mc_cmd_dexter_gemm_f16_ex(cmd, W, x, x_off, y, y_off, NULL, M, K, B, 0u);
}

void mc_cmd_dexter_gemm_f16_h_ex(MetalCmd* cmd, MetalBuf* W, MetalBuf* x_h, size_t x_off, MetalBuf* y_f32, size_t y_off, MetalBuf* bias, MetalBuf* y_f16, uint32_t M, uint32_t K, uint32_t B, uint32_t epilogue) {
    MetalCompute* mc = cmd->mc;
    const uint16_t* xh = (const uint16_t*)((const uint8_t*)x_h->data + x_off);
    float* xf = ensure_scratch(&mc->scratch_x, &mc->scratch_x_cap, (size_t)B * K);
    convert_f16_to_f32_parallel(&mc->pool, xh, xf, (size_t)B * K);
    float* yf = y_f32 ? (float*)((uint8_t*)y_f32->data + y_off) : NULL;
    uint16_t* yh = y_f16 ? (uint16_t*)((uint8_t*)y_f16->data + y_off) : NULL;
    const float* bp = bias ? (const float*)bias->data : NULL;
    run_gemm_core(mc, W, xf, yf, yh, bp, M, K, B, epilogue);
}

// ----------------------------------------------------------------------------
// Decoder ops: QK M-RoPE, QSA Attention, SwiGLU split, GDN conv + prefill
// ----------------------------------------------------------------------------
typedef struct {
    const float* q_raw;
    const float* q_gamma;
    const float* k_gamma;
    const float* cos_tab;
    const float* sin_tab;
    void* q_out;
    void* k_cache;
    void* v_cache;
    void* gate_out;
    uint32_t n_qheads;
    uint32_t n_kvheads;
    uint32_t dim;
    uint32_t B;
    uint32_t rotary_dim;
    float eps;
    uint32_t has_gate;
    uint32_t kv_offset;
    bool out_f16;
} QkMropeCtx;

static void qk_mrope_task(uint32_t tid, uint32_t nt, void* ctxp) {
    QkMropeCtx* c = (QkMropeCtx*)ctxp;
    uint32_t half_r = c->rotary_dim >> 1;
    uint32_t q_stride = c->dim * (1u + (c->has_gate ? 1u : 0u));
    size_t row_stride = (size_t)c->n_qheads * q_stride + 2u * (size_t)c->n_kvheads * c->dim;
    float xs[256];

    for (uint32_t b = tid; b < c->B; b += nt) {
        const float* row = c->q_raw + (size_t)b * row_stride;
        const float* ct = c->cos_tab + (size_t)b * c->rotary_dim;
        const float* st = c->sin_tab + (size_t)b * c->rotary_dim;

        for (uint32_t h = 0; h < c->n_qheads; ++h) {
            const float* qr = row + (size_t)h * q_stride;
            size_t out_base = ((size_t)b * c->n_qheads + h) * c->dim;
            float ss = 0.0f;
            for (uint32_t d = 0; d < c->dim; ++d) ss += qr[d] * qr[d];
            float inv = 1.0f / sqrtf(ss / (float)c->dim + c->eps);
            for (uint32_t d = 0; d < c->dim; ++d) xs[d] = qr[d] * inv * c->q_gamma[d];

            if (c->out_f16) {
                uint16_t* qo = (uint16_t*)c->q_out + out_base;
                if (c->has_gate && c->gate_out) {
                    uint16_t* go = (uint16_t*)c->gate_out + out_base;
                    for (uint32_t d = 0; d < c->dim; ++d) go[d] = f32_to_f16(qr[d + c->dim]);
                }
                for (uint32_t d = 0; d < half_r; ++d) {
                    float a = xs[d], b2 = xs[d + half_r];
                    qo[d] = f32_to_f16(a * ct[d] - b2 * st[d]);
                    qo[d + half_r] = f32_to_f16(b2 * ct[d + half_r] + a * st[d + half_r]);
                }
                for (uint32_t d = c->rotary_dim; d < c->dim; ++d) qo[d] = f32_to_f16(xs[d]);
            } else {
                float* qo = (float*)c->q_out + out_base;
                if (c->has_gate && c->gate_out) {
                    float* go = (float*)c->gate_out + out_base;
                    memcpy(go, qr + c->dim, (size_t)c->dim * sizeof(float));
                }
                for (uint32_t d = 0; d < half_r; ++d) {
                    float a = xs[d], b2 = xs[d + half_r];
                    qo[d] = a * ct[d] - b2 * st[d];
                    qo[d + half_r] = b2 * ct[d + half_r] + a * st[d + half_r];
                }
                for (uint32_t d = c->rotary_dim; d < c->dim; ++d) qo[d] = xs[d];
            }
        }

        for (uint32_t kvh = 0; kvh < c->n_kvheads; ++kvh) {
            const float* kr = row + (size_t)c->n_qheads * q_stride + (size_t)kvh * c->dim;
            const float* vr = kr + (size_t)c->n_kvheads * c->dim;
            size_t kv_base = ((size_t)(c->kv_offset + b) * c->n_kvheads + kvh) * c->dim;
            float ss = 0.0f;
            for (uint32_t d = 0; d < c->dim; ++d) ss += kr[d] * kr[d];
            float inv = 1.0f / sqrtf(ss / (float)c->dim + c->eps);
            for (uint32_t d = 0; d < c->dim; ++d) xs[d] = kr[d] * inv * c->k_gamma[d];

            if (c->out_f16) {
                uint16_t* ko = (uint16_t*)c->k_cache + kv_base;
                uint16_t* vo = (uint16_t*)c->v_cache + kv_base;
                for (uint32_t d = 0; d < c->dim; ++d) vo[d] = f32_to_f16(vr[d]);
                for (uint32_t d = 0; d < half_r; ++d) {
                    float a = xs[d], b2 = xs[d + half_r];
                    ko[d] = f32_to_f16(a * ct[d] - b2 * st[d]);
                    ko[d + half_r] = f32_to_f16(b2 * ct[d + half_r] + a * st[d + half_r]);
                }
                for (uint32_t d = c->rotary_dim; d < c->dim; ++d) ko[d] = f32_to_f16(xs[d]);
            } else {
                float* ko = (float*)c->k_cache + kv_base;
                float* vo = (float*)c->v_cache + kv_base;
                memcpy(vo, vr, (size_t)c->dim * sizeof(float));
                for (uint32_t d = 0; d < half_r; ++d) {
                    float a = xs[d], b2 = xs[d + half_r];
                    ko[d] = a * ct[d] - b2 * st[d];
                    ko[d + half_r] = b2 * ct[d + half_r] + a * st[d + half_r];
                }
                for (uint32_t d = c->rotary_dim; d < c->dim; ++d) ko[d] = xs[d];
            }
        }
    }
}

void mc_cmd_dexter_qk_mrope(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* gate_out, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rotary_dim, float eps, uint32_t has_gate, uint32_t kv_offset) {
    (void)k_raw; (void)v_raw;
    QkMropeCtx ctx = { (const float*)q_raw->data, (const float*)q_gamma->data, (const float*)k_gamma->data, (const float*)cos_tab->data, (const float*)sin_tab->data, q_out->data, k_cache->data, v_cache->data, gate_out ? gate_out->data : NULL, n_qheads, n_kvheads, dim, B, rotary_dim, eps, has_gate, kv_offset, false };
    pool_run(&cmd->mc->pool, B, qk_mrope_task, &ctx);
}

void mc_cmd_dexter_qk_mrope_h(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* gate_out, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rotary_dim, float eps, uint32_t has_gate, uint32_t kv_offset) {
    (void)k_raw; (void)v_raw;
    QkMropeCtx ctx = { (const float*)q_raw->data, (const float*)q_gamma->data, (const float*)k_gamma->data, (const float*)cos_tab->data, (const float*)sin_tab->data, q_out->data, k_cache->data, v_cache->data, gate_out ? gate_out->data : NULL, n_qheads, n_kvheads, dim, B, rotary_dim, eps, has_gate, kv_offset, true };
    pool_run(&cmd->mc->pool, B, qk_mrope_task, &ctx);
}

// QSA causal GQA attention (FP16 Q, K, V, gate, out)
typedef struct {
    const uint16_t* Q;
    const uint16_t* K;
    const uint16_t* V;
    const uint16_t* gate;
    uint16_t* out;
    uint32_t B;
    uint32_t n_qheads;
    uint32_t n_kvheads;
    uint32_t dim;
    float scale;
    uint32_t has_gate;
    uint32_t q_offset;
} QsaFastCtx;

static void qsa_fast_task(uint32_t tid, uint32_t nt, void* ctxp) {
    QsaFastCtx* c = (QsaFastCtx*)ctxp;
    uint32_t B = c->B;
    uint32_t D = c->dim;
    uint32_t total_kv = c->q_offset + B;
    uint32_t group = c->n_qheads / c->n_kvheads;
    size_t q_stride = (size_t)c->n_qheads * D;
    size_t kv_stride = (size_t)c->n_kvheads * D;

    float* q_mat = (float*)malloc((size_t)B * D * sizeof(float));
    float* k_mat = (float*)malloc((size_t)total_kv * D * sizeof(float));
    float* v_mat = (float*)malloc((size_t)total_kv * D * sizeof(float));
    float* s_mat = (float*)malloc((size_t)B * total_kv * sizeof(float));
    float* o_mat = (float*)malloc((size_t)B * D * sizeof(float));
    if (!q_mat || !k_mat || !v_mat || !s_mat || !o_mat) {
        free(q_mat); free(k_mat); free(v_mat); free(s_mat); free(o_mat);
        return;
    }

    for (uint32_t h = tid; h < c->n_qheads; h += nt) {
        uint32_t kvh = h / group;
        for (uint32_t b = 0; b < B; ++b) {
            const uint16_t* qb = c->Q + (size_t)b * q_stride + (size_t)h * D;
            float* qd = q_mat + (size_t)b * D;
            for (uint32_t d = 0; d < D; ++d) qd[d] = f16_to_f32(qb[d]);
        }
        for (uint32_t k = 0; k < total_kv; ++k) {
            const uint16_t* kk = c->K + (size_t)k * kv_stride + (size_t)kvh * D;
            const uint16_t* vk = c->V + (size_t)k * kv_stride + (size_t)kvh * D;
            float* kd = k_mat + (size_t)k * D;
            float* vd = v_mat + (size_t)k * D;
            for (uint32_t d = 0; d < D; ++d) {
                kd[d] = f16_to_f32(kk[d]);
                vd[d] = f16_to_f32(vk[d]);
            }
        }

#if DEXTER_HAS_CBLAS
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)B, (int)total_kv, (int)D, c->scale, q_mat, (int)D, k_mat, (int)D, 0.0f, s_mat, (int)total_kv);
#else
        for (uint32_t b = 0; b < B; ++b) {
            const float* qb = q_mat + (size_t)b * D;
            float* sb = s_mat + (size_t)b * total_kv;
            uint32_t k_end = c->q_offset + b + 1u;
            for (uint32_t k = 0; k < k_end; ++k) {
                const float* kk = k_mat + (size_t)k * D;
                float dot = 0.0f;
                for (uint32_t d = 0; d < D; ++d) dot += qb[d] * kk[d];
                sb[k] = dot * c->scale;
            }
        }
#endif
        for (uint32_t b = 0; b < B; ++b) {
            float* sb = s_mat + (size_t)b * total_kv;
            uint32_t k_end = c->q_offset + b + 1u;
            float m = -1e30f;
            for (uint32_t k = 0; k < k_end; ++k) if (sb[k] > m) m = sb[k];
            float sum = 0.0f;
            for (uint32_t k = 0; k < k_end; ++k) {
                float e = expf(sb[k] - m);
                sb[k] = e;
                sum += e;
            }
            float inv = 1.0f / sum;
            for (uint32_t k = 0; k < k_end; ++k) sb[k] *= inv;
            for (uint32_t k = k_end; k < total_kv; ++k) sb[k] = 0.0f;
        }

#if DEXTER_HAS_CBLAS
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)B, (int)D, (int)total_kv, 1.0f, s_mat, (int)total_kv, v_mat, (int)D, 0.0f, o_mat, (int)D);
#else
        memset(o_mat, 0, (size_t)B * D * sizeof(float));
        for (uint32_t b = 0; b < B; ++b) {
            const float* pb = s_mat + (size_t)b * total_kv;
            float* ob = o_mat + (size_t)b * D;
            uint32_t k_end = c->q_offset + b + 1u;
            for (uint32_t k = 0; k < k_end; ++k) {
                float p = pb[k];
                const float* vk = v_mat + (size_t)k * D;
                for (uint32_t d = 0; d < D; ++d) ob[d] += p * vk[d];
            }
        }
#endif
        for (uint32_t b = 0; b < B; ++b) {
            const float* ob = o_mat + (size_t)b * D;
            size_t out_off = (size_t)b * q_stride + (size_t)h * D;
            uint16_t* dst = c->out + out_off;
            if (c->has_gate && c->gate) {
                const uint16_t* gb = c->gate + out_off;
                for (uint32_t d = 0; d < D; ++d) {
                    float gv = f16_to_f32(gb[d]);
                    dst[d] = f32_to_f16(ob[d] * sigmoidf_safe(gv));
                }
            } else {
                for (uint32_t d = 0; d < D; ++d) dst[d] = f32_to_f16(ob[d]);
            }
        }
    }

    free(q_mat);
    free(k_mat);
    free(v_mat);
    free(s_mat);
    free(o_mat);
}

void mc_cmd_dexter_qsa_attn_fast_off(MetalCmd* cmd, MetalBuf* Q, size_t q_byte_off, MetalBuf* K, MetalBuf* V, MetalBuf* gate, size_t gate_byte_off, MetalBuf* out, size_t out_byte_off, uint32_t B, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, float scale, uint32_t has_gate, uint32_t q_offset) {
    QsaFastCtx ctx = {
        (const uint16_t*)((const uint8_t*)Q->data + q_byte_off),
        (const uint16_t*)K->data,
        (const uint16_t*)V->data,
        gate ? (const uint16_t*)((const uint8_t*)gate->data + gate_byte_off) : NULL,
        (uint16_t*)((uint8_t*)out->data + out_byte_off),
        B, n_qheads, n_kvheads, dim, scale, has_gate, q_offset
    };
    pool_run(&cmd->mc->pool, n_qheads, qsa_fast_task, &ctx);
}

void mc_cmd_dexter_qsa_attn_fast(MetalCmd* cmd, MetalBuf* Q, MetalBuf* K, MetalBuf* V, MetalBuf* gate, MetalBuf* out, uint32_t B, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, float scale, uint32_t has_gate, uint32_t q_offset) {
    mc_cmd_dexter_qsa_attn_fast_off(cmd, Q, 0, K, V, gate, 0, out, 0, B, n_qheads, n_kvheads, dim, scale, has_gate, q_offset);
}

void mc_cmd_dexter_qsa_attn(MetalCmd* cmd, MetalBuf* Q, MetalBuf* K, MetalBuf* V, MetalBuf* gate, MetalBuf* out, uint32_t B, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, float scale, uint32_t has_gate, uint32_t q_offset) {
    (void)cmd;
    const float* Qf = (const float*)Q->data;
    const float* Kf = (const float*)K->data;
    const float* Vf = (const float*)V->data;
    const float* Gf = gate ? (const float*)gate->data : NULL;
    float* Of = (float*)out->data;
    uint32_t group = n_qheads / n_kvheads;
    size_t q_stride = (size_t)n_qheads * dim;
    size_t kv_stride = (size_t)n_kvheads * dim;
    uint32_t total_kv = q_offset + B;
    float* scores = (float*)malloc((size_t)total_kv * sizeof(float));
    if (!scores) return;
    for (uint32_t h = 0; h < n_qheads; ++h) {
        uint32_t kvh = h / group;
        for (uint32_t b = 0; b < B; ++b) {
            const float* qb = Qf + (size_t)b * q_stride + (size_t)h * dim;
            uint32_t k_end = q_offset + b + 1u;
            float m = -1e30f;
            for (uint32_t k = 0; k < k_end; ++k) {
                const float* kk = Kf + (size_t)k * kv_stride + (size_t)kvh * dim;
                float dot = 0.0f;
                for (uint32_t d = 0; d < dim; ++d) dot += qb[d] * kk[d];
                scores[k] = dot * scale;
                if (scores[k] > m) m = scores[k];
            }
            float sum = 0.0f;
            for (uint32_t k = 0; k < k_end; ++k) { scores[k] = expf(scores[k] - m); sum += scores[k]; }
            float inv = 1.0f / sum;
            size_t out_off = (size_t)b * q_stride + (size_t)h * dim;
            float* ob = Of + out_off;
            memset(ob, 0, (size_t)dim * sizeof(float));
            for (uint32_t k = 0; k < k_end; ++k) {
                float p = scores[k] * inv;
                const float* vk = Vf + (size_t)k * kv_stride + (size_t)kvh * dim;
                for (uint32_t d = 0; d < dim; ++d) ob[d] += p * vk[d];
            }
            if (has_gate && Gf) {
                const float* gb = Gf + out_off;
                for (uint32_t d = 0; d < dim; ++d) ob[d] *= sigmoidf_safe(gb[d]);
            }
        }
    }
    free(scores);
}

void mc_cmd_qsa_attn(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t max_ctx, float scale, uint32_t has_gate) {
    (void)max_ctx;
    uint32_t q_offset = pos ? ((const uint32_t*)pos->data)[0] : 0u;
    mc_cmd_dexter_qsa_attn(cmd, q, k_cache, v_cache, gate, out, B, n_qheads, n_kvheads, dim, scale, has_gate, q_offset);
}

// SwiGLU split
typedef struct {
    const float* gu;
    float* out_f32;
    uint16_t* out_f16;
    uint32_t B;
    uint32_t inter;
} SwigluCtx;

static void swiglu_task(uint32_t tid, uint32_t nt, void* ctxp) {
    SwigluCtx* c = (SwigluCtx*)ctxp;
    for (uint32_t b = tid; b < c->B; b += nt) {
        const float* g = c->gu + (size_t)b * 2u * c->inter;
        const float* u = g + c->inter;
        if (c->out_f16) {
            uint16_t* o = c->out_f16 + (size_t)b * c->inter;
            for (uint32_t i = 0; i < c->inter; ++i) {
                float gv = g[i];
                o[i] = f32_to_f16((gv * sigmoidf_safe(gv)) * u[i]);
            }
        } else {
            float* o = c->out_f32 + (size_t)b * c->inter;
            for (uint32_t i = 0; i < c->inter; ++i) {
                float gv = g[i];
                o[i] = (gv * sigmoidf_safe(gv)) * u[i];
            }
        }
    }
}

void mc_cmd_dexter_swiglu_split(MetalCmd* cmd, MetalBuf* gu, MetalBuf* out, uint32_t B, uint32_t inter) {
    SwigluCtx ctx = { (const float*)gu->data, (float*)out->data, NULL, B, inter };
    pool_run(&cmd->mc->pool, B, swiglu_task, &ctx);
}

void mc_cmd_dexter_swiglu_split_h_off(MetalCmd* cmd, MetalBuf* gu, size_t gu_off, MetalBuf* out_h, size_t out_off, uint32_t B, uint32_t inter) {
    SwigluCtx ctx = { (const float*)((const uint8_t*)gu->data + gu_off), NULL, (uint16_t*)((uint8_t*)out_h->data + out_off), B, inter };
    pool_run(&cmd->mc->pool, B, swiglu_task, &ctx);
}

void mc_cmd_dexter_swiglu_split_h(MetalCmd* cmd, MetalBuf* gu, MetalBuf* out_h, uint32_t B, uint32_t inter) {
    mc_cmd_dexter_swiglu_split_h_off(cmd, gu, 0, out_h, 0, B, inter);
}

// GDN causal k=4 depthwise conv1d + SiLU with checkpointing
typedef struct {
    const float* qkv;
    const float* w;
    float* out;
    float* conv_state;
    float* conv_state_mid;
    uint32_t C;
    uint32_t B;
    uint32_t in_stride;
    uint32_t state_flags;
    uint32_t save_mid_len;
} GdnConvCtx;

static void gdn_conv_task(uint32_t tid, uint32_t nt, void* ctxp) {
    GdnConvCtx* p = (GdnConvCtx*)ctxp;
    bool load_st = (p->state_flags & 1u) != 0u && p->conv_state != NULL;
    bool save_st = (p->state_flags & 2u) != 0u && p->conv_state != NULL && p->B >= 3u;
    bool save_mid = (p->save_mid_len >= 3u) && (p->B >= p->save_mid_len) && (p->conv_state_mid != NULL);

    uint32_t chunk = (p->C + nt - 1u) / nt;
    uint32_t c0 = tid * chunk;
    uint32_t c1 = c0 + chunk;
    if (c1 > p->C) c1 = p->C;

    for (uint32_t b = 0; b < p->B; ++b) {
        const float* row3 = p->qkv + (size_t)b * p->in_stride;
        const float* row2 = (b >= 1u) ? (p->qkv + (size_t)(b - 1u) * p->in_stride) : (load_st ? (p->conv_state + (size_t)(b + 2u) * p->C) : NULL);
        const float* row1 = (b >= 2u) ? (p->qkv + (size_t)(b - 2u) * p->in_stride) : (load_st ? (p->conv_state + (size_t)(b + 1u) * p->C) : NULL);
        const float* row0 = (b >= 3u) ? (p->qkv + (size_t)(b - 3u) * p->in_stride) : (load_st ? (p->conv_state + (size_t)b * p->C) : NULL);
        float* out_b = p->out + (size_t)b * p->C;

        for (uint32_t c = c0; c < c1; ++c) {
            const float* wc = p->w + (size_t)c * 4u;
            float t0 = row0 ? row0[c] : 0.0f;
            float t1 = row1 ? row1[c] : 0.0f;
            float t2 = row2 ? row2[c] : 0.0f;
            float t3 = row3[c];
            float acc = wc[0] * t0 + wc[1] * t1 + wc[2] * t2 + wc[3] * t3;
            out_b[c] = acc * sigmoidf_safe(acc);
        }
    }

    if (save_st) {
        for (uint32_t k = 0; k < 3u; ++k) {
            const float* src = p->qkv + (size_t)(p->B - 3u + k) * p->in_stride;
            float* dst = p->conv_state + (size_t)k * p->C;
            memcpy(dst + c0, src + c0, (size_t)(c1 - c0) * sizeof(float));
        }
    }
    if (save_mid) {
        for (uint32_t k = 0; k < 3u; ++k) {
            const float* src = p->qkv + (size_t)(p->save_mid_len - 3u + k) * p->in_stride;
            float* dst = p->conv_state_mid + (size_t)k * p->C;
            memcpy(dst + c0, src + c0, (size_t)(c1 - c0) * sizeof(float));
        }
    }
}

void mc_cmd_dexter_gdn_conv_silu(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* w, MetalBuf* out, uint32_t C, uint32_t B, uint32_t in_stride, MetalBuf* conv_state, uint32_t state_flags, MetalBuf* conv_state_mid, uint32_t save_mid_len) {
    GdnConvCtx ctx = {
        (const float*)qkv->data, (const float*)w->data, (float*)out->data,
        conv_state ? (float*)conv_state->data : NULL,
        conv_state_mid ? (float*)conv_state_mid->data : NULL,
        C, B, in_stride, state_flags, save_mid_len
    };
    pool_run(&cmd->mc->pool, cmd->mc->pool.n_threads, gdn_conv_task, &ctx);
}

// GDN exact token-by-token recurrence in L1/L2 cache + fused RMSNorm * ssm_norm * silu(z) -> FP16
typedef struct {
    const float* qkv;
    const float* z;
    const float* ba;
    const float* dt_bias;
    const float* ssm_a;
    const float* ssm_norm;
    float* out_f32;
    uint16_t* out_h;
    uint16_t* s_state;
    uint16_t* s_state_mid;
    uint32_t n_kheads;
    uint32_t n_vheads;
    uint32_t dim;
    uint32_t B;
    float eps;
    float qscale;
    uint32_t z_stride;
    uint32_t z_offset;
    uint32_t ba_stride;
    uint32_t ba_offset;
    uint32_t state_flags;
    uint32_t save_mid_chunks;
} GdnFastCtx;

static void gdn_prefill_task(uint32_t tid, uint32_t nt, void* ctxp) {
    GdnFastCtx* p = (GdnFastCtx*)ctxp;
    const uint32_t D = p->dim; // 128
    size_t qkv_stride = (size_t)(2u * p->n_kheads + p->n_vheads) * D;
    size_t out_stride = (size_t)p->n_vheads * D;
    bool load_st = (p->state_flags & 1u) != 0u && p->s_state != NULL;
    bool save_st = (p->state_flags & 2u) != 0u && p->s_state != NULL;
    uint32_t n_chunks = (p->B + 15u) / 16u;

    float* S = (float*)alloc_aligned64((size_t)D * D * sizeof(float));
    float* K_c = (float*)alloc_aligned64(16u * D * sizeof(float));
    float* Q_c = (float*)alloc_aligned64(16u * D * sizeof(float));
    float* V_c = (float*)alloc_aligned64(16u * D * sizeof(float));
    float* K_sc = (float*)alloc_aligned64(16u * D * sizeof(float));
    float* V_sc = (float*)alloc_aligned64(16u * D * sizeof(float));
    float* W_c = (float*)alloc_aligned64(16u * D * sizeof(float));
    float* U_c = (float*)alloc_aligned64(16u * D * sizeof(float));
    float* Q_dec = (float*)alloc_aligned64(16u * D * sizeof(float));
    float* K_dec = (float*)alloc_aligned64(16u * D * sizeof(float));
    float* O_c = (float*)alloc_aligned64(16u * D * sizeof(float));
    if (!S || !K_c || !Q_c || !V_c || !K_sc || !V_sc || !W_c || !U_c || !Q_dec || !K_dec || !O_c) {
        free_aligned64(S); free_aligned64(K_c); free_aligned64(Q_c); free_aligned64(V_c); free_aligned64(K_sc); free_aligned64(V_sc);
        free_aligned64(W_c); free_aligned64(U_c); free_aligned64(Q_dec); free_aligned64(K_dec); free_aligned64(O_c);
        return;
    }

    float A_mat[16 * 16];
    float T_mat[16 * 16];
    float M_mat[16 * 16];
    float beta_c[16];
    float G_c[16];

    for (uint32_t h = tid; h < p->n_vheads; h += nt) {
        uint32_t kh = h % p->n_kheads;
        float h_dt_bias = p->dt_bias[h];
        float h_ssm_a = p->ssm_a[h];
        size_t s_base = (size_t)h * D * D;

        if (load_st) {
            const uint16_t* src_s = p->s_state + s_base;
            for (size_t i = 0; i < (size_t)D * D; ++i) S[i] = f16_to_f32(src_s[i]);
        } else {
            memset(S, 0, (size_t)D * D * sizeof(float));
        }

        for (uint32_t chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
            uint32_t b0 = chunk_idx * 16u;
            uint32_t L = (b0 + 16u <= p->B) ? 16u : (p->B - b0);
            bool first_chunk = (chunk_idx == 0u) && !load_st;
            bool last_chunk = (chunk_idx + 1u >= n_chunks);
            bool save_mid = (p->save_mid_chunks > 0u) && (chunk_idx + 1u == p->save_mid_chunks) && (p->s_state_mid != NULL);

            float acc_g = 0.0f;
            for (uint32_t t = 0; t < L; ++t) {
                const float* qkv_b = p->qkv + (size_t)(b0 + t) * qkv_stride;
                const float* qr = qkv_b + (size_t)kh * D;
                const float* kr = qkv_b + (size_t)(p->n_kheads + kh) * D;
                const float* vr = qkv_b + (size_t)(2u * p->n_kheads + h) * D;

                float qss = 0.0f, kss = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    qss += qr[d] * qr[d];
                    kss += kr[d] * kr[d];
                }
                float qinv = p->qscale / sqrtf(qss + p->eps);
                float kinv = 1.0f / sqrtf(kss + p->eps);
                float* qt = Q_c + (size_t)t * D;
                float* kt = K_c + (size_t)t * D;
                float* vt = V_c + (size_t)t * D;
                for (uint32_t d = 0; d < D; ++d) {
                    qt[d] = qr[d] * qinv;
                    kt[d] = kr[d] * kinv;
                    vt[d] = vr[d];
                }

                const float* ba_b = p->ba + (size_t)(b0 + t) * p->ba_stride + p->ba_offset;
                float bt = sigmoidf_safe(ba_b[h]);
                float sp = ba_b[p->n_vheads + h] + h_dt_bias;
                sp = (sp > 20.0f) ? sp : logf(1.0f + expf(sp));
                acc_g += sp * h_ssm_a;
                beta_c[t] = bt;
                G_c[t] = acc_g;

                float eg = expf(acc_g);
                float bg = bt * eg;
                float* kst = K_sc + (size_t)t * D;
                float* vst = V_sc + (size_t)t * D;
                float* qdt = Q_dec + (size_t)t * D;
                for (uint32_t d = 0; d < D; ++d) {
                    kst[d] = kt[d] * bg;
                    vst[d] = vt[d] * bt;
                    qdt[d] = qt[d] * eg;
                }
            }

            // A = K @ K^T (strictly lower triangular, scaled by beta[r]*exp(G[r]-G[s]))
#if DEXTER_HAS_CBLAS
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)L, (int)L, (int)D, 1.0f, K_c, (int)D, K_c, (int)D, 0.0f, A_mat, (int)L);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)L, (int)L, (int)D, 1.0f, Q_c, (int)D, K_c, (int)D, 0.0f, M_mat, (int)L);
#else
            for (uint32_t r = 0; r < L; ++r) {
                const float* kr = K_c + (size_t)r * D;
                const float* qr = Q_c + (size_t)r * D;
                for (uint32_t s = 0; s <= r; ++s) {
                    const float* ks = K_c + (size_t)s * D;
                    float da = 0.0f, dm = 0.0f;
                    for (uint32_t d = 0; d < D; ++d) { da += kr[d] * ks[d]; dm += qr[d] * ks[d]; }
                    A_mat[r * L + s] = da;
                    M_mat[r * L + s] = dm;
                }
            }
#endif
            for (uint32_t r = 0; r < L; ++r) {
                for (uint32_t s = 0; s < L; ++s) {
                    if (r > s) {
                        float eg = expf(G_c[r] - G_c[s]);
                        A_mat[r * L + s] = beta_c[r] * eg * A_mat[r * L + s];
                        M_mat[r * L + s] = eg * M_mat[r * L + s];
                    } else if (r == s) {
                        A_mat[r * L + s] = 0.0f;
                    } else {
                        A_mat[r * L + s] = 0.0f;
                        M_mat[r * L + s] = 0.0f;
                    }
                }
            }

            // Invert (I + A) -> T (unit lower triangular L x L)
            memset(T_mat, 0, (size_t)L * L * sizeof(float));
            for (uint32_t r = 0; r < L; ++r) {
                T_mat[r * L + r] = 1.0f;
                for (uint32_t s = 0; s < r; ++s) {
                    float sum = 0.0f;
                    for (uint32_t k = s; k < r; ++k) sum += A_mat[r * L + k] * T_mat[k * L + s];
                    T_mat[r * L + s] = -sum;
                }
            }

            // U = T @ V_sc - (T @ K_sc) @ S^T
#if DEXTER_HAS_CBLAS
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)L, (int)D, (int)L, 1.0f, T_mat, (int)L, V_sc, (int)D, 0.0f, U_c, (int)D);
            if (!first_chunk) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)L, (int)D, (int)L, 1.0f, T_mat, (int)L, K_sc, (int)D, 0.0f, W_c, (int)D);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)L, (int)D, (int)D, -1.0f, W_c, (int)D, S, (int)D, 1.0f, U_c, (int)D);
            }
            // O = M @ U + Q_dec @ S^T
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)L, (int)D, (int)L, 1.0f, M_mat, (int)L, U_c, (int)D, 0.0f, O_c, (int)D);
            if (!first_chunk) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)L, (int)D, (int)D, 1.0f, Q_dec, (int)D, S, (int)D, 1.0f, O_c, (int)D);
            }
#else
            for (uint32_t r = 0; r < L; ++r) {
                float* ur = U_c + (size_t)r * D;
                float* wr = W_c + (size_t)r * D;
                memset(ur, 0, (size_t)D * sizeof(float));
                memset(wr, 0, (size_t)D * sizeof(float));
                for (uint32_t s = 0; s <= r; ++s) {
                    float trs = T_mat[r * L + s];
                    const float* vs = V_sc + (size_t)s * D;
                    const float* ks = K_sc + (size_t)s * D;
                    for (uint32_t d = 0; d < D; ++d) { ur[d] += trs * vs[d]; wr[d] += trs * ks[d]; }
                }
                if (!first_chunk) {
                    for (uint32_t v = 0; v < D; ++v) {
                        const float* sv = S + (size_t)v * D;
                        float dot = 0.0f;
                        for (uint32_t k = 0; k < D; ++k) dot += wr[k] * sv[k];
                        ur[v] -= dot;
                    }
                }
            }
            for (uint32_t r = 0; r < L; ++r) {
                float* orow = O_c + (size_t)r * D;
                memset(orow, 0, (size_t)D * sizeof(float));
                for (uint32_t s = 0; s <= r; ++s) {
                    float mrs = M_mat[r * L + s];
                    const float* us = U_c + (size_t)s * D;
                    for (uint32_t d = 0; d < D; ++d) orow[d] += mrs * us[d];
                }
                if (!first_chunk) {
                    const float* qdr = Q_dec + (size_t)r * D;
                    for (uint32_t v = 0; v < D; ++v) {
                        const float* sv = S + (size_t)v * D;
                        float dot = 0.0f;
                        for (uint32_t k = 0; k < D; ++k) dot += qdr[k] * sv[k];
                        orow[v] += dot;
                    }
                }
            }
#endif
            // RMSNorm + ssm_norm + silu(z) -> out_h / out_f32
            for (uint32_t t = 0; t < L; ++t) {
                const float* orow = O_c + (size_t)t * D;
                float oss = 0.0f;
                for (uint32_t v = 0; v < D; ++v) oss += orow[v] * orow[v];
                float oinv = 1.0f / sqrtf(oss / (float)D + p->eps);
                const float* zb = p->z + (size_t)(b0 + t) * p->z_stride + p->z_offset + (size_t)h * D;
                size_t ob_off = (size_t)(b0 + t) * out_stride + (size_t)h * D;
                if (p->out_h) {
                    uint16_t* oh = p->out_h + ob_off;
                    for (uint32_t v = 0; v < D; ++v) {
                        float zv = zb[v];
                        float sig = 1.0f / (1.0f + expf(-clampf_dex(zv, -20.0f, 20.0f)));
                        oh[v] = f32_to_f16((orow[v] * oinv) * p->ssm_norm[v] * (zv * sig));
                    }
                } else if (p->out_f32) {
                    float* of = p->out_f32 + ob_off;
                    for (uint32_t v = 0; v < D; ++v) {
                        float zv = zb[v];
                        float sig = 1.0f / (1.0f + expf(-clampf_dex(zv, -20.0f, 20.0f)));
                        of[v] = (orow[v] * oinv) * p->ssm_norm[v] * (zv * sig);
                    }
                }
            }

            // State update S = exp(G_last) * S + U^T @ K_dec
            if (!last_chunk || save_st || save_mid) {
                float g_last = G_c[L - 1u];
                float s_decay = first_chunk ? 0.0f : expf(g_last);
                for (uint32_t t = 0; t < L; ++t) {
                    float kd_scale = expf(g_last - G_c[t]);
                    const float* kt = K_c + (size_t)t * D;
                    float* kdt = K_dec + (size_t)t * D;
                    for (uint32_t d = 0; d < D; ++d) kdt[d] = kt[d] * kd_scale;
                }
#if DEXTER_HAS_CBLAS
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)D, (int)D, (int)L, 1.0f, U_c, (int)D, K_dec, (int)D, s_decay, S, (int)D);
#else
                if (first_chunk) {
                    memset(S, 0, (size_t)D * D * sizeof(float));
                } else {
                    for (size_t i = 0; i < (size_t)D * D; ++i) S[i] *= s_decay;
                }
                for (uint32_t t = 0; t < L; ++t) {
                    const float* ut = U_c + (size_t)t * D;
                    const float* kdt = K_dec + (size_t)t * D;
                    for (uint32_t v = 0; v < D; ++v) {
                        float uv = ut[v];
                        float* sv = S + (size_t)v * D;
                        for (uint32_t k = 0; k < D; ++k) sv[k] += uv * kdt[k];
                    }
                }
#endif
                if (save_mid) {
                    uint16_t* dst_mid = p->s_state_mid + s_base;
                    for (size_t i = 0; i < (size_t)D * D; ++i) dst_mid[i] = f32_to_f16(S[i]);
                }
            }
        }

        if (save_st) {
            uint16_t* dst_s = p->s_state + s_base;
            for (size_t i = 0; i < (size_t)D * D; ++i) dst_s[i] = f32_to_f16(S[i]);
        }
    }

    free_aligned64(S); free_aligned64(K_c); free_aligned64(Q_c); free_aligned64(V_c); free_aligned64(K_sc); free_aligned64(V_sc);
    free_aligned64(W_c); free_aligned64(U_c); free_aligned64(Q_dec); free_aligned64(K_dec); free_aligned64(O_c);
}

void mc_cmd_dexter_gdn_prefill_fast(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* z, MetalBuf* ba, MetalBuf* dt_bias, MetalBuf* ssm_a, MetalBuf* ssm_norm, MetalBuf* out_f32, MetalBuf* out_h, MetalBuf* wy_w, MetalBuf* wy_u0, MetalBuf* wy_qdec, MetalBuf* wy_kdec, MetalBuf* wy_m, MetalBuf* wy_decay, uint32_t n_kheads, uint32_t n_vheads, uint32_t dim, uint32_t B, float eps, float qscale, uint32_t z_stride, uint32_t z_offset, uint32_t ba_stride, uint32_t ba_offset, MetalBuf* s_state, uint32_t state_flags, MetalBuf* s_state_mid, uint32_t save_mid_chunks) {
    (void)wy_w; (void)wy_u0; (void)wy_qdec; (void)wy_kdec; (void)wy_m; (void)wy_decay;
    GdnFastCtx ctx = {
        (const float*)qkv->data, (const float*)z->data, (const float*)ba->data,
        (const float*)dt_bias->data, (const float*)ssm_a->data, (const float*)ssm_norm->data,
        out_f32 ? (float*)out_f32->data : NULL,
        out_h ? (uint16_t*)out_h->data : NULL,
        s_state ? (uint16_t*)s_state->data : NULL,
        s_state_mid ? (uint16_t*)s_state_mid->data : NULL,
        n_kheads, n_vheads, dim, B, eps, qscale,
        z_stride, z_offset, ba_stride, ba_offset, state_flags, save_mid_chunks
    };
    pool_run(&cmd->mc->pool, n_vheads, gdn_prefill_task, &ctx);
}

void mc_cmd_dexter_gdn_prefill_sram(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* z, MetalBuf* ba, MetalBuf* dt_bias, MetalBuf* ssm_a, MetalBuf* ssm_norm, MetalBuf* out_f32, MetalBuf* out_h, uint32_t n_kheads, uint32_t n_vheads, uint32_t dim, uint32_t B, float eps, float qscale, uint32_t z_stride, uint32_t z_offset, uint32_t ba_stride, uint32_t ba_offset, MetalBuf* s_state, uint32_t state_flags) {
    mc_cmd_dexter_gdn_prefill_fast(cmd, qkv, z, ba, dt_bias, ssm_a, ssm_norm, out_f32, out_h, NULL, NULL, NULL, NULL, NULL, NULL, n_kheads, n_vheads, dim, B, eps, qscale, z_stride, z_offset, ba_stride, ba_offset, s_state, state_flags, NULL, 0u);
}

void mc_cmd_dexter_gdn_prefill(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* z, MetalBuf* ba, MetalBuf* dt_bias, MetalBuf* ssm_a, MetalBuf* state, MetalBuf* ssm_norm, MetalBuf* out, uint32_t n_kheads, uint32_t n_vheads, uint32_t dim, uint32_t B, float eps, float qscale, uint32_t z_stride, uint32_t z_offset) {
    (void)state;
    mc_cmd_dexter_gdn_prefill_fast(cmd, qkv, z, ba, dt_bias, ssm_a, ssm_norm, out, NULL, NULL, NULL, NULL, NULL, NULL, NULL, n_kheads, n_vheads, dim, B, eps, qscale, z_stride, z_offset, 2u * n_vheads, 0u, NULL, 0u, NULL, 0u);
}

// ----------------------------------------------------------------------------
// PointerHead ops: pointer_queries, pointer_prep_keys, pointer_lse, pointer_scores
// ----------------------------------------------------------------------------
void mc_cmd_dexter_pointer_queries(MetalCmd* cmd, MetalBuf* hidden, MetalBuf* query_w, MetalBuf* query_b, MetalBuf* prompt_w, MetalBuf* prompt_b, MetalBuf* queries_out, uint32_t seq_len, uint32_t prompt_len, uint32_t D, uint32_t act_cnt, uint32_t H_p, float eps) {
    (void)cmd;
    const float* H = (const float*)hidden->data;
    const float* QW = (const float*)query_w->data;
    const float* QB = (const float*)query_b->data;
    const float* PW = (const float*)prompt_w->data;
    const float* PB = (const float*)prompt_b->data;
    float* out = (float*)queries_out->data;

    float norm_buf[4096];
    for (uint32_t q = 0; q <= prompt_len; ++q) {
        bool is_act = (q == 0u);
        uint32_t width = is_act ? (act_cnt * D) : D;
        const float* src = is_act ? (H + (size_t)(seq_len - act_cnt) * D) : (H + (size_t)(q - 1u) * D);

        float s1 = 0.0f;
        for (uint32_t i = 0; i < width; ++i) s1 += src[i];
        float mean = s1 / (float)width;
        float s2 = 0.0f;
        for (uint32_t i = 0; i < width; ++i) { float d = src[i] - mean; s2 += d * d; }
        float inv = 1.0f / sqrtf(s2 / (float)width + eps);
        for (uint32_t i = 0; i < width; ++i) norm_buf[i] = (src[i] - mean) * inv;

        const float* W = is_act ? QW : PW;
        const float* B = is_act ? QB : PB;
        float* dst = out + (size_t)q * H_p;
        for (uint32_t h = 0; h < H_p; ++h) {
            const float* wr = W + (size_t)h * width;
            float acc = B[h];
            for (uint32_t k = 0; k < width; ++k) acc += wr[k] * norm_buf[k];
            dst[h] = acc;
        }
    }
}

typedef struct {
    const float* hidden;
    const float* img_pos;
    float* out;
    uint32_t seq_len;
    uint32_t D;
    uint32_t K_pad;
    float eps;
} PtrPrepCtx;

static void ptr_prep_task(uint32_t tid, uint32_t nt, void* ctxp) {
    PtrPrepCtx* c = (PtrPrepCtx*)ctxp;
    for (uint32_t t = tid; t < c->seq_len; t += nt) {
        const float* src = c->hidden + (size_t)t * c->D;
        float* dst = c->out + (size_t)t * c->K_pad;
        float s1 = 0.0f;
        for (uint32_t i = 0; i < c->D; ++i) s1 += src[i];
        float mean = s1 / (float)c->D;
        float s2 = 0.0f;
        for (uint32_t i = 0; i < c->D; ++i) { float d = src[i] - mean; s2 += d * d; }
        float inv = 1.0f / sqrtf(s2 / (float)c->D + c->eps);
        for (uint32_t i = 0; i < c->D; ++i) dst[i] = (src[i] - mean) * inv;
        if (c->D < c->K_pad) dst[c->D] = c->img_pos[(size_t)t * 2u + 0u];
        if (c->D + 1u < c->K_pad) dst[c->D + 1u] = c->img_pos[(size_t)t * 2u + 1u];
        for (uint32_t i = c->D + 2u; i < c->K_pad; ++i) dst[i] = 0.0f;
    }
}

void mc_cmd_dexter_pointer_prep_keys(MetalCmd* cmd, MetalBuf* hidden, MetalBuf* img_pos, MetalBuf* out, uint32_t seq_len, uint32_t D, uint32_t K_pad, float eps) {
    PtrPrepCtx ctx = { (const float*)hidden->data, (const float*)img_pos->data, (float*)out->data, seq_len, D, K_pad, eps };
    pool_run(&cmd->mc->pool, seq_len, ptr_prep_task, &ctx);
}

typedef struct {
    const float* keys;
    const float* queries;
    float* scores_out;
    uint32_t seq_len;
    uint32_t n_queries;
    uint32_t H_p;
    float inv_sqrt_hp;
} PtrLseCtx;

static void ptr_lse_task(uint32_t tid, uint32_t nt, void* ctxp) {
    PtrLseCtx* c = (PtrLseCtx*)ctxp;
    for (uint32_t t = tid; t < c->seq_len; t += nt) {
        const float* kt = c->keys + (size_t)t * c->H_p;
        float gm = -1e30f;
        float gs = 0.0f;
        for (uint32_t q = 0; q < c->n_queries; ++q) {
            const float* qv = c->queries + (size_t)q * c->H_p;
            float dot = 0.0f;
            for (uint32_t k = 0; k < c->H_p; ++k) dot += qv[k] * kt[k];
            dot *= c->inv_sqrt_hp;
            if (gs == 0.0f) {
                gm = dot;
                gs = 1.0f;
            } else if (dot > gm) {
                gs = gs * expf(gm - dot) + 1.0f;
                gm = dot;
            } else {
                gs += expf(dot - gm);
            }
        }
        c->scores_out[t] = (gs > 0.0f) ? (gm + logf(gs)) : -1e30f;
    }
}

void mc_cmd_dexter_pointer_lse(MetalCmd* cmd, MetalBuf* keys, MetalBuf* queries, MetalBuf* scores_out, uint32_t seq_len, uint32_t n_queries, uint32_t H_p, float inv_sqrt_hp) {
    PtrLseCtx ctx = { (const float*)keys->data, (const float*)queries->data, (float*)scores_out->data, seq_len, n_queries, H_p, inv_sqrt_hp };
    pool_run(&cmd->mc->pool, seq_len, ptr_lse_task, &ctx);
}

void mc_cmd_dexter_pointer_scores(MetalCmd* cmd, MetalBuf* hidden, MetalBuf* img_pos, MetalBuf* key_w, MetalBuf* key_b, MetalBuf* queries, MetalBuf* scores_out, uint32_t seq_len, uint32_t n_queries, uint32_t D, uint32_t H_p, float eps, float inv_sqrt_hp) {
    (void)cmd;
    const float* H = (const float*)hidden->data;
    const float* IP = (const float*)img_pos->data;
    const float* KW = (const float*)key_w->data;
    const float* KB = (const float*)key_b->data;
    const float* Q = (const float*)queries->data;
    float* out = (float*)scores_out->data;
    float x_buf[2050];
    float k_buf[512];
    uint32_t kw_stride = D + 2u;
    for (uint32_t t = 0; t < seq_len; ++t) {
        const float* src = H + (size_t)t * D;
        float s1 = 0.0f;
        for (uint32_t i = 0; i < D; ++i) s1 += src[i];
        float mean = s1 / (float)D;
        float s2 = 0.0f;
        for (uint32_t i = 0; i < D; ++i) { float d = src[i] - mean; s2 += d * d; }
        float inv = 1.0f / sqrtf(s2 / (float)D + eps);
        for (uint32_t i = 0; i < D; ++i) x_buf[i] = (src[i] - mean) * inv;
        x_buf[D] = IP[(size_t)t * 2u + 0u];
        x_buf[D + 1u] = IP[(size_t)t * 2u + 1u];
        for (uint32_t h = 0; h < H_p; ++h) {
            const float* wr = KW + (size_t)h * kw_stride;
            float acc = KB[h];
            for (uint32_t i = 0; i < kw_stride; ++i) acc += wr[i] * x_buf[i];
            k_buf[h] = acc;
        }
        float gm = -1e30f, gs = 0.0f;
        for (uint32_t q = 0; q < n_queries; ++q) {
            const float* qv = Q + (size_t)q * H_p;
            float dot = 0.0f;
            for (uint32_t h = 0; h < H_p; ++h) dot += qv[h] * k_buf[h];
            dot *= inv_sqrt_hp;
            if (gs == 0.0f) { gm = dot; gs = 1.0f; }
            else if (dot > gm) { gs = gs * expf(gm - dot) + 1.0f; gm = dot; }
            else { gs += expf(dot - gm); }
        }
        out[t] = (gs > 0.0f) ? (gm + logf(gs)) : -1e30f;
    }
}
