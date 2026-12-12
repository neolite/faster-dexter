#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// faster-dexter — Core shared Metal primitives for Dexter-1-0.8B
// ============================================================================

struct RmsNormParams {
    uint N;
    float eps;
    uint has_weight;
    uint in_stride;
};

kernel void rmsnorm_f32(
    device const float* x      [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant RmsNormParams& p  [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size_v.x;
    threadgroup float smem[32];
    device const float* xr = x + size_t(tgid.y) * size_t(p.in_stride);
    device float* orow = out + size_t(tgid.y) * size_t(p.N);
    float ss = 0.0f;
    for (uint i = tid; i < p.N; i += tg_size) {
        float v = xr[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) smem[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_simds = tg_size >> 5;
    float total_ss = (tid < n_simds) ? smem[tid] : 0.0f;
    if (simd_id == 0u) {
        total_ss = simd_sum(total_ss);
        if (lane == 0u) smem[0] = rsqrt(total_ss / float(p.N) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = smem[0];
    for (uint i = tid; i < p.N; i += tg_size) {
        float v = xr[i] * inv;
        orow[i] = p.has_weight ? (v * weight[i]) : v;
    }
}

kernel void copy_f32(
    device const uint* src [[buffer(0)]],
    device uint* dst       [[buffer(1)]],
    constant uint& N       [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    dst[gid] = src[gid];
}

struct VitParams {
    uint N;
    uint n_heads;
    uint head_dim;
    uint _pad;
};

kernel void vit_attn_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out     [[buffer(3)]],
    constant VitParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qi = tgid.x;
    uint hi = tgid.y;
    if (qi >= p.N || hi >= p.n_heads) return;

    float scale = rsqrt(float(p.head_dim));
    size_t q_off = (size_t(qi) * size_t(p.n_heads) + size_t(hi)) * size_t(p.head_dim);
    float q0 = q[q_off + lane];
    float q1 = q[q_off + lane + 32u];

    float m = -INFINITY;
    float denom = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    size_t head_stride = size_t(p.n_heads) * size_t(p.head_dim);
    size_t k_base = size_t(hi) * size_t(p.head_dim);
    for (uint kj = 0u; kj < p.N; ++kj) {
        size_t koff = k_base + size_t(kj) * head_stride;
        float k0 = k[koff + lane];
        float k1 = k[koff + lane + 32u];
        float dot_val = simd_sum(q0 * k0 + q1 * k1) * scale;
        float m_new = max(m, dot_val);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        float prob = exp(dot_val - m_new);
        float v0 = v[koff + lane];
        float v1 = v[koff + lane + 32u];
        acc0 = fma(alpha, acc0, prob * v0);
        acc1 = fma(alpha, acc1, prob * v1);
        denom = fma(alpha, denom, prob);
        m = m_new;
    }

    float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    out[q_off + lane]       = acc0 * inv_d;
    out[q_off + lane + 32u] = acc1 * inv_d;
}

struct GdnPrefillParams {
    uint n_kheads;
    uint n_vheads;
    uint dim;
    uint B;
    float eps;
    float qscale;
    uint z_stride;
    uint z_offset;
};

struct QsaAttnParams {
    uint n_qheads;
    uint n_kvheads;
    uint dim;
    uint B;
    uint max_ctx;
    float scale;
    uint has_gate;
    uint _pad;
};

kernel void qsa_attn_f32(
    device const float* q       [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device const uint* pos      [[buffer(3)]],
    device float* out           [[buffer(4)]],
    constant QsaAttnParams& p   [[buffer(5)]],
    device const float* gate    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint b = tgid.y;
    uint t = pos[b];
    uint kvh = h / (p.n_qheads / p.n_kvheads);
    threadgroup float qs[256];
    threadgroup float scores[2048];
    threadgroup float red[8];

    qs[tid] = q[(size_t(b) * p.n_qheads + h) * p.dim + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pp = tid; pp <= t; pp += 256u) {
        device const float* kr = k_cache + (size_t(pp) * p.n_kvheads + kvh) * p.dim;
        float acc = 0.0f;
        for (uint i = 0u; i < p.dim; ++i) acc = fma(qs[i], kr[i], acc);
        scores[pp] = acc * p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m = -3.0e38f;
    for (uint pp = tid; pp <= t; pp += 256u) m = max(m, scores[pp]);
    m = simd_max(m);
    if (lane == 0u) red[simd_id] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = max(max(max(red[0], red[1]), max(red[2], red[3])), max(max(red[4], red[5]), max(red[6], red[7])));
    float lsum = 0.0f;
    for (uint pp = tid; pp <= t; pp += 256u) {
        float e = exp(scores[pp] - gmax);
        scores[pp] = e;
        lsum += e;
    }
    lsum = simd_sum(lsum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[simd_id] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gsum = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    for (uint pp = tid; pp <= t; pp += 256u) scores[pp] /= gsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint pp = 0u; pp <= t; ++pp) {
        acc = fma(scores[pp], v_cache[(size_t(pp) * p.n_kvheads + kvh) * p.dim + tid], acc);
    }
    size_t oi = (size_t(b) * p.n_qheads + h) * p.dim + tid;
    if (p.has_gate != 0u) acc *= 1.0f / (1.0f + exp(-gate[oi]));
    out[oi] = acc;
}
