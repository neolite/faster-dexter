#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "metal_compute.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DEXTER_MPS_CACHE_CAP 512

typedef struct {
    uint32_t B;
    uint32_t M;
    uint32_t K;
    uint32_t is_accum;
    uint32_t res_f16;
    MPSMatrixMultiplication* op;
} DexterMpsEntry;

struct MetalCompute {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    uint64_t max_budget_bytes;
    uint64_t wired_allocated;
    int dexter_gemm_mode;

    id<MTLComputePipelineState> pso_rmsnorm;
    id<MTLComputePipelineState> pso_copy_f32;
    id<MTLComputePipelineState> pso_vit_attn;
    id<MTLComputePipelineState> pso_qsa_attn;

    id<MTLComputePipelineState> pso_dexter_vit_add_pos;
    id<MTLComputePipelineState> pso_dexter_vit_ln_h;
    id<MTLComputePipelineState> pso_dexter_rmsnorm_h;
    id<MTLComputePipelineState> pso_dexter_vit_qkv_rope;
    id<MTLComputePipelineState> pso_dexter_vit_qkv_rope_h;
    id<MTLComputePipelineState> pso_dexter_qk_mrope;
    id<MTLComputePipelineState> pso_dexter_qk_mrope_h;
    id<MTLComputePipelineState> pso_dexter_gdn_conv_silu;
    id<MTLComputePipelineState> pso_dexter_gdn_wy_prep;
    id<MTLComputePipelineState> pso_dexter_gdn_state_scan;
    id<MTLComputePipelineState> pso_dexter_gdn_norm_silu_h;
    id<MTLComputePipelineState> pso_dexter_gemv_f16_b;
    id<MTLComputePipelineState> pso_dexter_gemm_f16_mma;
    id<MTLComputePipelineState> pso_dexter_gemv_f16_h_b;
    id<MTLComputePipelineState> pso_dexter_gemm_f16_h_mma;
    id<MTLComputePipelineState> pso_dexter_gemm_f16_h_mma_b32;
    id<MTLComputePipelineState> pso_dexter_mps_epilogue;
    id<MTLComputePipelineState> pso_dexter_vit_attn_tiled;
    id<MTLComputePipelineState> pso_dexter_qsa_attn_fast;
    id<MTLComputePipelineState> pso_dexter_swiglu_split_h;
    id<MTLComputePipelineState> pso_dexter_ptr_queries;
    id<MTLComputePipelineState> pso_dexter_ptr_prep_keys;
    id<MTLComputePipelineState> pso_dexter_ptr_lse;

    DexterMpsEntry mps_cache[DEXTER_MPS_CACHE_CAP];
    uint32_t mps_cache_count;
    uint32_t mps_cache_next;
};

struct MetalBuf {
    id<MTLBuffer> buf;
    // One non-copying view per buffer. Weight layouts stay fixed across batch sizes.
    MPSMatrix* matrix;
    size_t matrix_offset;
    uint32_t matrix_rows;
    uint32_t matrix_columns;
    MPSDataType matrix_type;
    size_t size;
    int resident;
};

struct MetalCmd {
    MetalCompute* mc;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;
};

double mc_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

uint64_t mc_device_wired_max(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 0;
        return (uint64_t)[dev recommendedMaxWorkingSetSize];
    }
}

static id<MTLComputePipelineState> build_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name, NSUInteger max_tg) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "[faster-dexter] missing Metal function: %s\n", [name UTF8String]);
        return nil;
    }
    MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    if (max_tg > 0) desc.maxTotalThreadsPerThreadgroup = max_tg;
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
    if (!pso) {
        fprintf(stderr, "[faster-dexter] PSO failed for %s: %s\n", [name UTF8String], err ? [[err localizedDescription] UTF8String] : "unknown");
    }
    return pso;
}

MetalCompute* mc_create_from_source(const char* metal_source_utf8, size_t source_len, uint64_t max_budget_bytes, MetalComputeInfo* out_info) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) return NULL;

        NSString* src = [[NSString alloc] initWithBytes:metal_source_utf8 length:source_len encoding:NSUTF8StringEncoding];
        if (!src) return NULL;

        MTLCompileOptions* opts = [MTLCompileOptions new];
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        }
#endif
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[faster-dexter] Metal compile error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
            return NULL;
        }

        MetalCompute* mc = (MetalCompute*)calloc(1, sizeof(MetalCompute));
        if (!mc) return NULL;
        mc->device = dev;
        mc->queue = q;
        mc->library = lib;
        uint64_t rec = (uint64_t)[dev recommendedMaxWorkingSetSize];
        mc->max_budget_bytes = max_budget_bytes ? max_budget_bytes : (rec * 93ULL / 100ULL);
        mc->dexter_gemm_mode = 1;

        mc->pso_rmsnorm                  = build_pso(dev, lib, @"rmsnorm_f32", 256);
        mc->pso_copy_f32                 = build_pso(dev, lib, @"copy_f32", 256);
        mc->pso_vit_attn                 = build_pso(dev, lib, @"vit_attn_f32", 32);
        mc->pso_qsa_attn                 = build_pso(dev, lib, @"qsa_attn_f32", 256);
        mc->pso_dexter_vit_add_pos       = build_pso(dev, lib, @"dexter_vit_add_pos_f32", 256);
        mc->pso_dexter_vit_ln_h          = build_pso(dev, lib, @"dexter_vit_layernorm_f16out", 256);
        mc->pso_dexter_rmsnorm_h         = build_pso(dev, lib, @"dexter_rmsnorm_f16out", 256);
        mc->pso_dexter_vit_qkv_rope      = build_pso(dev, lib, @"dexter_vit_qkv_rope_f32", 256);
        mc->pso_dexter_vit_qkv_rope_h    = build_pso(dev, lib, @"dexter_vit_qkv_rope_f16", 256);
        mc->pso_dexter_qk_mrope          = build_pso(dev, lib, @"dexter_qk_mrope_f32", 256);
        mc->pso_dexter_qk_mrope_h        = build_pso(dev, lib, @"dexter_qk_mrope_f16", 256);
        mc->pso_dexter_gdn_conv_silu     = build_pso(dev, lib, @"dexter_gdn_conv_silu_f32", 256);
        mc->pso_dexter_gdn_wy_prep       = build_pso(dev, lib, @"dexter_gdn_wy_prep_f32", 128);
        mc->pso_dexter_gdn_state_scan    = build_pso(dev, lib, @"dexter_gdn_state_scan_f32", 128);
        mc->pso_dexter_gdn_norm_silu_h   = build_pso(dev, lib, @"dexter_gdn_norm_silu_f16out", 32);
        mc->pso_dexter_gemv_f16_b        = build_pso(dev, lib, @"dexter_gemv_f16_b_f32", 256);
        mc->pso_dexter_gemm_f16_mma      = build_pso(dev, lib, @"dexter_gemm_f16_mma_f32", 128);
        mc->pso_dexter_gemv_f16_h_b      = build_pso(dev, lib, @"dexter_gemv_f16_h_b_f32", 256);
        mc->pso_dexter_gemm_f16_h_mma    = build_pso(dev, lib, @"dexter_gemm_f16_h_mma_f32", 128);
        mc->pso_dexter_gemm_f16_h_mma_b32 = build_pso(dev, lib, @"dexter_gemm_f16_h_mma_b32", 128);
        mc->pso_dexter_mps_epilogue      = build_pso(dev, lib, @"dexter_mps_epilogue_inplace", 256);
        mc->pso_dexter_vit_attn_tiled    = build_pso(dev, lib, @"dexter_vit_attn_fast_f16", 128);
        mc->pso_dexter_qsa_attn_fast     = build_pso(dev, lib, @"dexter_qsa_attn_fast_f16", 128);
        mc->pso_dexter_swiglu_split_h    = build_pso(dev, lib, @"dexter_swiglu_split_f16out", 256);
        mc->pso_dexter_ptr_queries       = build_pso(dev, lib, @"dexter_pointer_queries_f32", 256);
        mc->pso_dexter_ptr_prep_keys     = build_pso(dev, lib, @"dexter_pointer_prep_keys_f32", 256);
        mc->pso_dexter_ptr_lse           = build_pso(dev, lib, @"dexter_pointer_lse_f32", 256);

        if (!mc->pso_rmsnorm || !mc->pso_copy_f32 || !mc->pso_vit_attn || !mc->pso_qsa_attn ||
            !mc->pso_dexter_vit_add_pos || !mc->pso_dexter_vit_ln_h || !mc->pso_dexter_rmsnorm_h ||
            !mc->pso_dexter_vit_qkv_rope || !mc->pso_dexter_vit_qkv_rope_h || !mc->pso_dexter_qk_mrope ||
            !mc->pso_dexter_qk_mrope_h || !mc->pso_dexter_gdn_conv_silu || !mc->pso_dexter_gdn_wy_prep ||
            !mc->pso_dexter_gdn_state_scan || !mc->pso_dexter_gdn_norm_silu_h || !mc->pso_dexter_gemv_f16_b ||
            !mc->pso_dexter_gemm_f16_mma || !mc->pso_dexter_gemv_f16_h_b || !mc->pso_dexter_gemm_f16_h_mma ||
            !mc->pso_dexter_gemm_f16_h_mma_b32 || !mc->pso_dexter_mps_epilogue || !mc->pso_dexter_vit_attn_tiled ||
            !mc->pso_dexter_qsa_attn_fast || !mc->pso_dexter_swiglu_split_h || !mc->pso_dexter_ptr_queries ||
            !mc->pso_dexter_ptr_prep_keys || !mc->pso_dexter_ptr_lse) {
            mc_destroy(mc);
            return NULL;
        }

        if (out_info) {
            memset(out_info, 0, sizeof(*out_info));
            out_info->recommended_max_working_set = rec;
            out_info->max_budget_bytes = mc->max_budget_bytes;
            out_info->has_residency_sets = 0;
            const char* name = [[dev name] UTF8String];
            if (name) strncpy(out_info->device_name, name, sizeof(out_info->device_name) - 1);
        }
        return mc;
    }
}

void mc_destroy(MetalCompute* mc) {
    if (!mc) return;
    @autoreleasepool {
        for (uint32_t i = 0; i < DEXTER_MPS_CACHE_CAP; ++i) mc->mps_cache[i].op = nil;
        mc->pso_rmsnorm = nil;
        mc->pso_copy_f32 = nil;
        mc->pso_vit_attn = nil;
        mc->pso_qsa_attn = nil;
        mc->pso_dexter_vit_add_pos = nil;
        mc->pso_dexter_vit_ln_h = nil;
        mc->pso_dexter_rmsnorm_h = nil;
        mc->pso_dexter_vit_qkv_rope = nil;
        mc->pso_dexter_vit_qkv_rope_h = nil;
        mc->pso_dexter_qk_mrope = nil;
        mc->pso_dexter_qk_mrope_h = nil;
        mc->pso_dexter_gdn_conv_silu = nil;
        mc->pso_dexter_gdn_wy_prep = nil;
        mc->pso_dexter_gdn_state_scan = nil;
        mc->pso_dexter_gdn_norm_silu_h = nil;
        mc->pso_dexter_gemv_f16_b = nil;
        mc->pso_dexter_gemm_f16_mma = nil;
        mc->pso_dexter_gemv_f16_h_b = nil;
        mc->pso_dexter_gemm_f16_h_mma = nil;
        mc->pso_dexter_gemm_f16_h_mma_b32 = nil;
        mc->pso_dexter_mps_epilogue = nil;
        mc->pso_dexter_vit_attn_tiled = nil;
        mc->pso_dexter_qsa_attn_fast = nil;
        mc->pso_dexter_swiglu_split_h = nil;
        mc->pso_dexter_ptr_queries = nil;
        mc->pso_dexter_ptr_prep_keys = nil;
        mc->pso_dexter_ptr_lse = nil;
        mc->library = nil;
        mc->queue = nil;
        mc->device = nil;
    }
    free(mc);
}

MetalBuf* mc_alloc_buf(MetalCompute* mc, size_t size_bytes, const char* tag) {
    if (!mc || size_bytes == 0) return NULL;
    if (mc->wired_allocated + size_bytes > mc->max_budget_bytes) return NULL;
    @autoreleasepool {
        id<MTLBuffer> buf = [mc->device newBufferWithLength:size_bytes options:MTLResourceStorageModeShared];
        if (!buf) return NULL;
        if (tag) buf.label = [NSString stringWithUTF8String:tag];
        MetalBuf* mb = (MetalBuf*)calloc(1, sizeof(MetalBuf));
        if (!mb) return NULL;
        mb->buf = buf;
        mb->size = size_bytes;
        mb->resident = 1;
        mc->wired_allocated += size_bytes;
        return mb;
    }
}

void mc_free_buf(MetalCompute* mc, MetalBuf* buf) {
    if (!buf) return;
    if (mc && mc->wired_allocated >= buf->size) mc->wired_allocated -= buf->size;
    @autoreleasepool {
        buf->matrix = nil;
        buf->buf = nil;
    }
    free(buf);
}

void* mc_buf_ptr(MetalBuf* buf) {
    return buf ? [buf->buf contents] : NULL;
}

uint64_t mc_wired_allocated(MetalCompute* mc) {
    return mc ? mc->wired_allocated : 0;
}

MetalCmd* mc_cmd_begin(MetalCompute* mc) {
    if (!mc) return NULL;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [mc->queue commandBufferWithUnretainedReferences];
        if (!cb) return NULL;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return NULL;
        MetalCmd* cmd = (MetalCmd*)calloc(1, sizeof(MetalCmd));
        if (!cmd) return NULL;
        cmd->mc = mc;
        cmd->cb = cb;
        cmd->enc = enc;
        return cmd;
    }
}

double mc_cmd_commit_and_wait(MetalCmd* cmd, int* out_err) {
    if (!cmd) {
        if (out_err) *out_err = -1;
        return 0.0;
    }
    double t0 = mc_now_ms();
    int err = 0;
    @autoreleasepool {
        if (cmd->enc) {
            [cmd->enc endEncoding];
            cmd->enc = nil;
        }
        [cmd->cb commit];
        [cmd->cb waitUntilCompleted];
        if ([cmd->cb status] != MTLCommandBufferStatusCompleted) err = -1;
        cmd->cb = nil;
    }
    free(cmd);
    if (out_err) *out_err = err;
    return mc_now_ms() - t0;
}

void mc_set_dexter_gemm_mode(MetalCompute* mc, int mode) {
    if (mc) mc->dexter_gemm_mode = mode;
}

int mc_get_dexter_gemm_mode(MetalCompute* mc) {
    return mc ? mc->dexter_gemm_mode : 0;
}

void mc_cmd_copy_f32(MetalCmd* cmd, MetalBuf* src, size_t src_off, MetalBuf* dst, size_t dst_off, uint32_t N) {
    if (N == 0) return;
    [cmd->enc setComputePipelineState:cmd->mc->pso_copy_f32];
    [cmd->enc setBuffer:src->buf offset:src_off atIndex:0];
    [cmd->enc setBuffer:dst->buf offset:dst_off atIndex:1];
    [cmd->enc setBytes:&N length:sizeof(N) atIndex:2];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_rmsnorm_b(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* w, MetalBuf* out, size_t out_off, uint32_t N, float eps, uint32_t has_weight, uint32_t B) {
    struct { uint32_t N; float eps; uint32_t has_weight; uint32_t in_stride; } p = { N, eps, has_weight, N };
    [cmd->enc setComputePipelineState:cmd->mc->pso_rmsnorm];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:0];
    [cmd->enc setBuffer:(w ? w->buf : x->buf) offset:0 atIndex:1];
    [cmd->enc setBuffer:out->buf offset:out_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_vit_attn(MetalCmd* cmd, MetalBuf* q, MetalBuf* k, MetalBuf* v, MetalBuf* out, uint32_t N, uint32_t n_heads, uint32_t head_dim) {
    struct { uint32_t N, n_heads, head_dim, _pad; } p = { N, n_heads, head_dim, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_vit_attn];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(N, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void mc_cmd_qsa_attn(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t max_ctx, float scale, uint32_t has_gate) {
    struct { uint32_t n_qheads, n_kvheads, dim, B, max_ctx; float scale; uint32_t has_gate, _pad; } p = { n_qheads, n_kvheads, dim, B, max_ctx, scale, has_gate, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_qsa_attn];
    [cmd->enc setBuffer:q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_cache->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_cache->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:pos->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc setBuffer:(gate ? gate->buf : q->buf) offset:0 atIndex:6];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_dexter_vit_add_pos(MetalCmd* cmd, MetalBuf* hidden, MetalBuf* bias, MetalBuf* pos_table, MetalBuf* indices, MetalBuf* weights, uint32_t N, uint32_t D) {
    struct { uint32_t N, D; } p = { N, D };
    uint32_t total = N * D;
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_vit_add_pos];
    [cmd->enc setBuffer:hidden->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:bias->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:pos_table->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:indices->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:weights->buf offset:0 atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_vit_layernorm_h(MetalCmd* cmd, MetalBuf* x, MetalBuf* w, MetalBuf* b, MetalBuf* out_h, uint32_t N, uint32_t D, float eps) {
    struct { uint32_t N, D; float eps; uint32_t _pad; } p = { N, D, eps, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_vit_ln_h];
    [cmd->enc setBuffer:x->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:w->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:b->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:out_h->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_rmsnorm_h_off(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* w, MetalBuf* out_h, size_t out_off, uint32_t B, uint32_t D, float eps) {
    struct { uint32_t D, B; float eps; uint32_t _pad; } p = { D, B, eps, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_rmsnorm_h];
    [cmd->enc setBuffer:x->buf offset:x_off atIndex:0];
    [cmd->enc setBuffer:w->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:out_h->buf offset:out_off atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_rmsnorm_h(MetalCmd* cmd, MetalBuf* x, MetalBuf* w, MetalBuf* out_h, uint32_t B, uint32_t D, float eps) {
    mc_cmd_dexter_rmsnorm_h_off(cmd, x, 0, w, out_h, 0, B, D, eps);
}

void mc_cmd_dexter_vit_qkv_rope(MetalCmd* cmd, MetalBuf* qkv_raw, MetalBuf* qkv_bias, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_out, MetalBuf* v_out, uint32_t N, uint32_t n_heads, uint32_t head_dim) {
    struct { uint32_t N, n_heads, head_dim, _pad; } p = { N, n_heads, head_dim, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_vit_qkv_rope];
    [cmd->enc setBuffer:qkv_raw->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:qkv_bias->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:cos_tab->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:sin_tab->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:k_out->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:v_out->buf offset:0 atIndex:6];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:7];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(N, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
}

void mc_cmd_dexter_vit_qkv_rope_h(MetalCmd* cmd, MetalBuf* qkv_raw, MetalBuf* qkv_bias, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_out, MetalBuf* v_out, uint32_t N, uint32_t n_heads, uint32_t head_dim) {
    struct { uint32_t N, n_heads, head_dim, _pad; } p = { N, n_heads, head_dim, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_vit_qkv_rope_h];
    [cmd->enc setBuffer:qkv_raw->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:qkv_bias->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:cos_tab->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:sin_tab->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:k_out->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:v_out->buf offset:0 atIndex:6];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:7];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(N, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
}

void mc_cmd_dexter_qk_mrope(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* gate_out, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rotary_dim, float eps, uint32_t has_gate, uint32_t kv_offset) {
    struct { uint32_t n_qheads, n_kvheads, dim, B, rotary_dim; float eps; uint32_t has_gate, kv_offset; } p = { n_qheads, n_kvheads, dim, B, rotary_dim, eps, has_gate, kv_offset };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_qk_mrope];
    [cmd->enc setBuffer:q_raw->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_raw->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_raw->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:q_gamma->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:k_gamma->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:cos_tab->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:sin_tab->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:k_cache->buf offset:0 atIndex:8];
    [cmd->enc setBuffer:v_cache->buf offset:0 atIndex:9];
    [cmd->enc setBuffer:(gate_out ? gate_out->buf : q_out->buf) offset:0 atIndex:10];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:11];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads + n_kvheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_dexter_qk_mrope_h(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* gate_out, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rotary_dim, float eps, uint32_t has_gate, uint32_t kv_offset) {
    struct { uint32_t n_qheads, n_kvheads, dim, B, rotary_dim; float eps; uint32_t has_gate, kv_offset; } p = { n_qheads, n_kvheads, dim, B, rotary_dim, eps, has_gate, kv_offset };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_qk_mrope_h];
    [cmd->enc setBuffer:q_raw->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:k_raw->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:v_raw->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:q_gamma->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:k_gamma->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:cos_tab->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:sin_tab->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:q_out->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:k_cache->buf offset:0 atIndex:8];
    [cmd->enc setBuffer:v_cache->buf offset:0 atIndex:9];
    [cmd->enc setBuffer:(gate_out ? gate_out->buf : q_out->buf) offset:0 atIndex:10];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:11];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_qheads + n_kvheads, B, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

void mc_cmd_dexter_gdn_conv_silu(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* w, MetalBuf* out, uint32_t C, uint32_t B, uint32_t in_stride, MetalBuf* conv_state, uint32_t state_flags, MetalBuf* conv_state_mid, uint32_t save_mid_len) {
    struct { uint32_t C, B, in_stride, state_flags, save_mid_len; } p = { C, B, in_stride, state_flags, save_mid_len };
    MetalBuf* cs_buf = conv_state ? conv_state : qkv;
    MetalBuf* mid_buf = conv_state_mid ? conv_state_mid : cs_buf;
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gdn_conv_silu];
    [cmd->enc setBuffer:qkv->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:w->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc setBuffer:cs_buf->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:mid_buf->buf offset:0 atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((C + 255u) / 256u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_gdn_prefill_fast(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* z, MetalBuf* ba, MetalBuf* dt_bias, MetalBuf* ssm_a, MetalBuf* ssm_norm, MetalBuf* out_f32, MetalBuf* out_h, MetalBuf* wy_w, MetalBuf* wy_u0, MetalBuf* wy_qdec, MetalBuf* wy_kdec, MetalBuf* wy_m, MetalBuf* wy_decay, uint32_t n_kheads, uint32_t n_vheads, uint32_t dim, uint32_t B, float eps, float qscale, uint32_t z_stride, uint32_t z_offset, uint32_t ba_stride, uint32_t ba_offset, MetalBuf* s_state, uint32_t state_flags, MetalBuf* s_state_mid, uint32_t save_mid_chunks) {
    uint32_t n_chunks = (B + 15u) / 16u;
    struct { uint32_t n_kheads, n_vheads, dim, B; float eps, qscale; uint32_t ba_stride, ba_offset, state_flags, n_chunks, save_mid_chunks; } fp = { n_kheads, n_vheads, dim, B, eps, qscale, ba_stride, ba_offset, state_flags, n_chunks, save_mid_chunks };
    MetalBuf* st_buf = s_state ? s_state : out_f32;
    MetalBuf* st_mid_buf = s_state_mid ? s_state_mid : st_buf;

    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gdn_wy_prep];
    [cmd->enc setBuffer:qkv->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:ba->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:dt_bias->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:ssm_a->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:wy_w->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:wy_u0->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:wy_qdec->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:wy_kdec->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:wy_m->buf offset:0 atIndex:8];
    [cmd->enc setBuffer:wy_decay->buf offset:0 atIndex:9];
    [cmd->enc setBytes:&fp length:sizeof(fp) atIndex:10];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_vheads, n_chunks, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gdn_state_scan];
    [cmd->enc setBuffer:wy_w->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:wy_u0->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:wy_qdec->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:wy_kdec->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:wy_m->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:wy_decay->buf offset:0 atIndex:5];
    [cmd->enc setBuffer:out_f32->buf offset:0 atIndex:6];
    [cmd->enc setBuffer:st_buf->buf offset:0 atIndex:7];
    [cmd->enc setBuffer:st_mid_buf->buf offset:0 atIndex:8];
    [cmd->enc setBytes:&fp length:sizeof(fp) atIndex:9];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_vheads, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    struct { uint32_t n_vheads, B; float eps; uint32_t z_stride, z_offset, _pad; } np = { n_vheads, B, eps, z_stride, z_offset, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gdn_norm_silu_h];
    [cmd->enc setBuffer:out_f32->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:z->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:ssm_norm->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:out_h->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&np length:sizeof(np) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(n_vheads, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void mc_cmd_dexter_gemm_f16_ex(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, MetalBuf* bias, uint32_t M, uint32_t K, uint32_t B, uint32_t epilogue) {
    struct { uint32_t M, K, B, epilogue; } p = { M, K, B, epilogue };
    id<MTLBuffer> b_buf = (bias ? bias->buf : y->buf);
    if (B >= 16u && (K & 31u) == 0u) {
        [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gemm_f16_mma];
        [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
        [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
        [cmd->enc setBuffer:b_buf offset:0 atIndex:4];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 63u) / 64u, (B + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gemv_f16_b];
        [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:x->buf offset:x_off atIndex:1];
        [cmd->enc setBuffer:y->buf offset:y_off atIndex:2];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
        [cmd->enc setBuffer:b_buf offset:0 atIndex:4];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 7u) / 8u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void mc_cmd_dexter_gemm_f16_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B) {
    mc_cmd_dexter_gemm_f16_ex(cmd, W, x, x_off, y, y_off, NULL, M, K, B, 0u);
}

static MPSMatrix* dexter_matrix_view(MetalBuf* buf, size_t offset, uint32_t rows, uint32_t columns, MPSDataType type) {
    if (buf->matrix && buf->matrix_offset == offset && buf->matrix_rows == rows &&
        buf->matrix_columns == columns && buf->matrix_type == type) {
        return buf->matrix;
    }
    NSUInteger stride = (NSUInteger)columns * (type == MPSDataTypeFloat16 ? sizeof(uint16_t) : sizeof(float));
    MPSMatrixDescriptor* desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:columns rowBytes:stride dataType:type];
    buf->matrix = [[MPSMatrix alloc] initWithBuffer:buf->buf offset:offset descriptor:desc];
    buf->matrix_offset = offset;
    buf->matrix_rows = rows;
    buf->matrix_columns = columns;
    buf->matrix_type = type;
    return buf->matrix;
}

static MPSMatrixMultiplication* get_dexter_mps_matmul(MetalCompute* mc, uint32_t B, uint32_t M, uint32_t K, uint32_t is_accum, uint32_t res_f16) {
    for (uint32_t i = 0; i < mc->mps_cache_count; ++i) {
        DexterMpsEntry* e = &mc->mps_cache[i];
        if (e->B == B && e->M == M && e->K == K && e->is_accum == is_accum && e->res_f16 == res_f16 && e->op != nil) {
            return e->op;
        }
    }
    MPSMatrixMultiplication* op = [[MPSMatrixMultiplication alloc]
        initWithDevice:mc->device
         transposeLeft:NO
        transposeRight:YES
            resultRows:B
         resultColumns:M
       interiorColumns:K
                 alpha:1.0
                  beta:(is_accum ? 1.0 : 0.0)];
    uint32_t slot = (mc->mps_cache_count < DEXTER_MPS_CACHE_CAP) ? mc->mps_cache_count++ : ((mc->mps_cache_next++) % DEXTER_MPS_CACHE_CAP);
    mc->mps_cache[slot].B = B;
    mc->mps_cache[slot].M = M;
    mc->mps_cache[slot].K = K;
    mc->mps_cache[slot].is_accum = is_accum;
    mc->mps_cache[slot].res_f16 = res_f16;
    mc->mps_cache[slot].op = op;
    return op;
}

void mc_cmd_dexter_gemm_f16_h_ex(MetalCmd* cmd, MetalBuf* W, MetalBuf* x_h, size_t x_off, MetalBuf* y_f32, size_t y_off, MetalBuf* bias, MetalBuf* y_f16, uint32_t M, uint32_t K, uint32_t B, uint32_t epilogue) {
    struct { uint32_t M, K, B, epilogue; } p = { M, K, B, epilogue };
    id<MTLBuffer> b_buf = (bias ? bias->buf : x_h->buf);
    id<MTLBuffer> yf_buf = (y_f32 ? y_f32->buf : y_f16->buf);
    id<MTLBuffer> yh_buf = (y_f16 ? y_f16->buf : y_f32->buf);
    if (B >= 16u && (K & 31u) == 0u) {
        int gm = cmd->mc->dexter_gemm_mode;
        if (gm == 1 && ((epilogue & 16u) ? (y_f16 != NULL) : (y_f32 != NULL))) {
            uint32_t res_f16 = (epilogue & 16u) ? 1u : 0u;
            uint32_t is_accum = (!res_f16 && (epilogue & 2u)) ? 1u : 0u;
            @autoreleasepool {
                MPSMatrixMultiplication* mpsOp = get_dexter_mps_matmul(cmd->mc, B, M, K, is_accum, res_f16);
                MPSMatrix* mLeft = dexter_matrix_view(x_h, x_off, B, K, MPSDataTypeFloat16);
                MPSMatrix* mRight = dexter_matrix_view(W, 0, M, K, MPSDataTypeFloat16);
                MPSMatrix* mRes = dexter_matrix_view(res_f16 ? y_f16 : y_f32, y_off, B, M,
                                                    res_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32);
                if (cmd->enc) {
                    [cmd->enc endEncoding];
                    cmd->enc = nil;
                }
                [mpsOp encodeToCommandBuffer:cmd->cb leftMatrix:mLeft rightMatrix:mRight resultMatrix:mRes];
                cmd->enc = [cmd->cb computeCommandEncoder];
            }
            if ((epilogue & (1u | 4u | 8u)) != 0u) {
                uint32_t total = B * M;
                [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_mps_epilogue];
                [cmd->enc setBuffer:yf_buf offset:y_off atIndex:0];
                [cmd->enc setBuffer:yh_buf offset:y_off atIndex:1];
                [cmd->enc setBuffer:b_buf offset:0 atIndex:2];
                [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
                [cmd->enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            return;
        }
        if (B < 128u) {
            [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gemm_f16_h_mma_b32];
            [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
            [cmd->enc setBuffer:x_h->buf offset:x_off atIndex:1];
            [cmd->enc setBuffer:yf_buf offset:y_off atIndex:2];
            [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
            [cmd->enc setBuffer:b_buf offset:0 atIndex:4];
            [cmd->enc setBuffer:yh_buf offset:y_off atIndex:5];
            [cmd->enc dispatchThreadgroups:MTLSizeMake((B + 31u) / 32u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gemm_f16_h_mma];
            [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
            [cmd->enc setBuffer:x_h->buf offset:x_off atIndex:1];
            [cmd->enc setBuffer:yf_buf offset:y_off atIndex:2];
            [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
            [cmd->enc setBuffer:b_buf offset:0 atIndex:4];
            [cmd->enc setBuffer:yh_buf offset:y_off atIndex:5];
            [cmd->enc dispatchThreadgroups:MTLSizeMake((B + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else {
        [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_gemv_f16_h_b];
        [cmd->enc setBuffer:W->buf offset:0 atIndex:0];
        [cmd->enc setBuffer:x_h->buf offset:x_off atIndex:1];
        [cmd->enc setBuffer:yf_buf offset:y_off atIndex:2];
        [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
        [cmd->enc setBuffer:b_buf offset:0 atIndex:4];
        [cmd->enc setBuffer:yh_buf offset:y_off atIndex:5];
        [cmd->enc dispatchThreadgroups:MTLSizeMake((M + 7u) / 8u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void mc_cmd_dexter_vit_attn(MetalCmd* cmd, MetalBuf* Q, MetalBuf* K, MetalBuf* V, MetalBuf* out, uint32_t N, uint32_t n_heads, uint32_t head_dim) {
    struct { uint32_t N, n_heads, head_dim; float scale; } p = { N, n_heads, head_dim, 1.0f / sqrtf((float)head_dim) };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_vit_attn_tiled];
    [cmd->enc setBuffer:Q->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:K->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:V->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:3];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:4];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_dexter_qsa_attn_fast_off(MetalCmd* cmd, MetalBuf* Q, size_t q_byte_off, MetalBuf* K, MetalBuf* V, MetalBuf* gate, size_t gate_byte_off, MetalBuf* out, size_t out_byte_off, uint32_t B, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, float scale, uint32_t has_gate, uint32_t q_offset) {
    struct { uint32_t B, n_qheads, n_kvheads, dim; float scale; uint32_t has_gate, q_offset, _pad; } p = { B, n_qheads, n_kvheads, dim, scale, has_gate, q_offset, 0 };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_qsa_attn_fast];
    [cmd->enc setBuffer:Q->buf offset:q_byte_off atIndex:0];
    [cmd->enc setBuffer:K->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:V->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:(gate ? gate->buf : Q->buf) offset:(gate ? gate_byte_off : q_byte_off) atIndex:3];
    [cmd->enc setBuffer:out->buf offset:out_byte_off atIndex:4];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:5];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((B + 31u) / 32u, n_qheads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void mc_cmd_dexter_qsa_attn_fast(MetalCmd* cmd, MetalBuf* Q, MetalBuf* K, MetalBuf* V, MetalBuf* gate, MetalBuf* out, uint32_t B, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, float scale, uint32_t has_gate, uint32_t q_offset) {
    mc_cmd_dexter_qsa_attn_fast_off(cmd, Q, 0, K, V, gate, 0, out, 0, B, n_qheads, n_kvheads, dim, scale, has_gate, q_offset);
}

void mc_cmd_dexter_swiglu_split_h_off(MetalCmd* cmd, MetalBuf* gu, size_t gu_off, MetalBuf* out_h, size_t out_off, uint32_t B, uint32_t inter) {
    struct { uint32_t B, inter; } p = { B, inter };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_swiglu_split_h];
    [cmd->enc setBuffer:gu->buf offset:gu_off atIndex:0];
    [cmd->enc setBuffer:out_h->buf offset:out_off atIndex:1];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:2];
    [cmd->enc dispatchThreadgroups:MTLSizeMake((inter + 255u) / 256u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_swiglu_split_h(MetalCmd* cmd, MetalBuf* gu, MetalBuf* out_h, uint32_t B, uint32_t inter) {
    mc_cmd_dexter_swiglu_split_h_off(cmd, gu, 0, out_h, 0, B, inter);
}

void mc_cmd_dexter_pointer_queries(MetalCmd* cmd, MetalBuf* hidden, MetalBuf* query_w, MetalBuf* query_b, MetalBuf* prompt_w, MetalBuf* prompt_b, MetalBuf* queries_out, uint32_t seq_len, uint32_t prompt_len, uint32_t D, uint32_t act_cnt, uint32_t H_p, float eps) {
    struct { uint32_t seq_len, prompt_len, D, act_cnt, H_p; float eps; } p = { seq_len, prompt_len, D, act_cnt, H_p, eps };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_ptr_queries];
    [cmd->enc setBuffer:hidden->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:query_w->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:query_b->buf offset:0 atIndex:2];
    [cmd->enc setBuffer:prompt_w->buf offset:0 atIndex:3];
    [cmd->enc setBuffer:prompt_b->buf offset:0 atIndex:4];
    [cmd->enc setBuffer:queries_out->buf offset:0 atIndex:5];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:6];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(1u + prompt_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_pointer_prep_keys(MetalCmd* cmd, MetalBuf* hidden, MetalBuf* img_pos, MetalBuf* out, uint32_t seq_len, uint32_t D, uint32_t K_pad, float eps) {
    struct { uint32_t seq_len, D, K_pad; float eps; } p = { seq_len, D, K_pad, eps };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_ptr_prep_keys];
    [cmd->enc setBuffer:hidden->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:img_pos->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:out->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void mc_cmd_dexter_pointer_lse(MetalCmd* cmd, MetalBuf* keys, MetalBuf* queries, MetalBuf* scores_out, uint32_t seq_len, uint32_t n_queries, uint32_t H_p, float inv_sqrt_hp) {
    struct { uint32_t seq_len, n_queries, H_p; float inv_sqrt_hp; } p = { seq_len, n_queries, H_p, inv_sqrt_hp };
    [cmd->enc setComputePipelineState:cmd->mc->pso_dexter_ptr_lse];
    [cmd->enc setBuffer:keys->buf offset:0 atIndex:0];
    [cmd->enc setBuffer:queries->buf offset:0 atIndex:1];
    [cmd->enc setBuffer:scores_out->buf offset:0 atIndex:2];
    [cmd->enc setBytes:&p length:sizeof(p) atIndex:3];
    [cmd->enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
