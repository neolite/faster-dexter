// ============================================================================
// Dexter-1 / Qwen3.5-0.8B Native Metal Kernels
// ============================================================================

struct DexterVitPosParams {
    uint N;
    uint D;
};

// Add patch_embed bias + bilinearly interpolated pos_embed[4, N] to hidden[N, D].
// Dispatch: grid=(ceil((N * D) / 256), 1, 1), threads=(256, 1, 1).
kernel void dexter_vit_add_pos_f32(
    device float* hidden          [[buffer(0)]],
    device const float* bias      [[buffer(1)]],
    device const float* pos_table [[buffer(2)]],
    device const uint* indices    [[buffer(3)]], // [4, N]
    device const float* weights   [[buffer(4)]], // [4, N]
    constant DexterVitPosParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    size_t total = size_t(p.N) * size_t(p.D);
    if (gid >= total) return;
    uint n = gid / p.D;
    uint d = gid - n * p.D;
    float acc = hidden[gid] + bias[d];
    for (uint k = 0u; k < 4u; ++k) {
        uint idx = indices[size_t(k) * p.N + n];
        float w = weights[size_t(k) * p.N + n];
        acc = fma(pos_table[size_t(idx) * p.D + d], w, acc);
    }
    hidden[gid] = acc;
}

struct DexterLnParams {
    uint N;
    uint D;
    float eps;
    uint _pad;
};

// F32 LayerNorm over N rows of width D with F32 weight and bias.
// Dispatch: grid=(N, 1, 1), threads=(256, 1, 1).
kernel void dexter_vit_layernorm_f32(
    device const float* x      [[buffer(0)]],
    device const float* w      [[buffer(1)]],
    device const float* b      [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant DexterLnParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid;
    if (row >= p.N) return;
    device const float* xr = x + size_t(row) * size_t(p.D);
    device float* yr = out + size_t(row) * size_t(p.D);

    threadgroup float sm_s1[8];
    threadgroup float sm_s2[8];
    threadgroup float sm_mean;
    threadgroup float sm_inv;
    float s1 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) s1 += xr[i];
    s1 = simd_sum(s1);
    if (lane == 0u) sm_s1[simd_id] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sm_s1[lane] : 0.0f);
        if (lane == 0u) sm_mean = tot / float(p.D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm_mean;

    float s2 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float d = xr[i] - mean;
        s2 = fma(d, d, s2);
    }
    s2 = simd_sum(s2);
    if (lane == 0u) sm_s2[simd_id] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sm_s2[lane] : 0.0f);
        if (lane == 0u) sm_inv = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm_inv;

    for (uint i = tid; i < p.D; i += 256u) {
        yr[i] = fma((xr[i] - mean) * inv, w[i], b[i]);
    }
}

// LayerNorm over N rows of width D with F32 weight and bias -> FP16 out.
// Dispatch: grid=(N, 1, 1), threads=(256, 1, 1).
kernel void dexter_vit_layernorm_f16out(
    device const float* x      [[buffer(0)]],
    device const float* w      [[buffer(1)]],
    device const float* b      [[buffer(2)]],
    device half* out           [[buffer(3)]],
    constant DexterLnParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid;
    if (row >= p.N) return;
    device const float* xr = x + size_t(row) * size_t(p.D);
    device half* yr = out + size_t(row) * size_t(p.D);

    threadgroup float sm_s1[8];
    threadgroup float sm_s2[8];
    threadgroup float sm_mean;
    threadgroup float sm_inv;
    float s1 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) s1 += xr[i];
    s1 = simd_sum(s1);
    if (lane == 0u) sm_s1[simd_id] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sm_s1[lane] : 0.0f);
        if (lane == 0u) sm_mean = tot / float(p.D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm_mean;

    float s2 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float d = xr[i] - mean;
        s2 = fma(d, d, s2);
    }
    s2 = simd_sum(s2);
    if (lane == 0u) sm_s2[simd_id] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sm_s2[lane] : 0.0f);
        if (lane == 0u) sm_inv = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm_inv;

    for (uint i = tid; i < p.D; i += 256u) {
        yr[i] = half(fma((xr[i] - mean) * inv, w[i], b[i]));
    }
}

struct DexterRmsHParams {
    uint D;
    uint B;
    float eps;
    uint _pad;
};

// RMSNorm over B rows of width D (F32 input, F32 weight -> FP16 output).
// Dispatch: grid=(B, 1, 1), threads=(256, 1, 1).
kernel void dexter_rmsnorm_f16out(
    device const float* x       [[buffer(0)]],
    device const float* w       [[buffer(1)]],
    device half* out            [[buffer(2)]],
    constant DexterRmsHParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid;
    if (row >= p.B) return;
    device const float* xr = x + size_t(row) * size_t(p.D);
    device half* yr = out + size_t(row) * size_t(p.D);
    threadgroup float sm[8];
    threadgroup float sm_inv;
    float ss = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float v = xr[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sm[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm_inv = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm_inv;
    for (uint i = tid; i < p.D; i += 256u) {
        yr[i] = half(xr[i] * inv * w[i]);
    }
}

// Add F32 bias[D] to y[N, D] in-place.
// Dispatch: grid=(ceil((N * D) / 256), 1, 1), threads=(256, 1, 1).
kernel void dexter_add_bias_f32(
    device float* y                 [[buffer(0)]],
    device const float* b           [[buffer(1)]],
    constant DexterVitPosParams& p  [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    size_t total = size_t(p.N) * size_t(p.D);
    if (gid >= total) return;
    y[gid] += b[gid % p.D];
}

struct DexterGeluParams {
    uint count;
    uint approx; // 0 = exact erf GELU (merger), 1 = tanh GELU (VisionMlp gelu_pytorch_tanh)
};

inline float dexter_erf_approx(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = abs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t);
    return s * (1.0f - poly * exp(-ax * ax));
}

// In-place GELU over `count` elements.
// Dispatch: grid=(ceil(count / 256), 1, 1), threads=(256, 1, 1).
kernel void dexter_gelu_f32(
    device float* x             [[buffer(0)]],
    constant DexterGeluParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float v = x[gid];
    if (p.approx != 0u) {
        float inner = clamp(0.7978845608f * (v + 0.044715f * v * v * v), -15.0f, 15.0f);
        x[gid] = 0.5f * v * (1.0f + tanh(inner));
    } else {
        x[gid] = 0.5f * v * (1.0f + dexter_erf_approx(v * 0.7071067811865475f));
    }
}

struct DexterVitQkvParams {
    uint N;
    uint n_heads;
    uint head_dim;
    uint _pad;
};

// Split fused Vision QKV [N, 3, n_heads, head_dim] + bias[3*D] into separate Q, K, V [N, n_heads, head_dim]
// and apply half-split 2D RoPE to Q and K using precomputed cos_tab, sin_tab [N, head_dim].
// Dispatch: grid=(N, n_heads, 1), threads=(head_dim, 1, 1).
kernel void dexter_vit_qkv_rope_f32(
    device const float* qkv_raw  [[buffer(0)]],
    device const float* qkv_bias [[buffer(1)]],
    device const float* cos_tab  [[buffer(2)]],
    device const float* sin_tab  [[buffer(3)]],
    device float* q_out          [[buffer(4)]],
    device float* k_out          [[buffer(5)]],
    device float* v_out          [[buffer(6)]],
    constant DexterVitQkvParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    uint n = tgid.x;
    uint h = tgid.y;
    if (n >= p.N || h >= p.n_heads || d >= p.head_dim) return;

    uint D = p.n_heads * p.head_dim;
    uint half_d = p.head_dim >> 1;
    uint partner = (d < half_d) ? (d + half_d) : (d - half_d);
    float sign = (d < half_d) ? -1.0f : 1.0f;

    size_t row_in = size_t(n) * 3u * size_t(D);
    uint hb = h * p.head_dim;
    size_t out_off = (size_t(n) * size_t(p.n_heads) + h) * size_t(p.head_dim) + d;

    float c = cos_tab[size_t(n) * size_t(p.head_dim) + d];
    float s = sin_tab[size_t(n) * size_t(p.head_dim) + d];

    float qd = qkv_raw[row_in + hb + d] + qkv_bias[hb + d];
    float qp = qkv_raw[row_in + hb + partner] + qkv_bias[hb + partner];
    q_out[out_off] = qd * c + sign * qp * s;

    float kd = qkv_raw[row_in + D + hb + d] + qkv_bias[D + hb + d];
    float kp = qkv_raw[row_in + D + hb + partner] + qkv_bias[D + hb + partner];
    k_out[out_off] = kd * c + sign * kp * s;

    v_out[out_off] = qkv_raw[row_in + 2u * D + hb + d] + qkv_bias[2u * D + hb + d];
}

// Same as dexter_vit_qkv_rope_f32, but outputs head-major contiguous FP16 Q, K, V: [n_heads, N, head_dim].
// Dispatch: grid=(N, n_heads, 1), threads=(head_dim, 1, 1).
kernel void dexter_vit_qkv_rope_f16(
    device const float* qkv_raw  [[buffer(0)]],
    device const float* qkv_bias [[buffer(1)]],
    device const float* cos_tab  [[buffer(2)]],
    device const float* sin_tab  [[buffer(3)]],
    device half* q_out           [[buffer(4)]],
    device half* k_out           [[buffer(5)]],
    device half* v_out           [[buffer(6)]],
    constant DexterVitQkvParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    uint n = tgid.x;
    uint h = tgid.y;
    if (n >= p.N || h >= p.n_heads || d >= p.head_dim) return;

    uint D = p.n_heads * p.head_dim;
    uint half_d = p.head_dim >> 1;
    uint partner = (d < half_d) ? (d + half_d) : (d - half_d);
    float sign = (d < half_d) ? -1.0f : 1.0f;

    size_t row_in = size_t(n) * 3u * size_t(D);
    uint hb = h * p.head_dim;
    size_t out_off = (size_t(h) * size_t(p.N) + size_t(n)) * size_t(p.head_dim) + d;

    float c = cos_tab[size_t(n) * size_t(p.head_dim) + d];
    float s = sin_tab[size_t(n) * size_t(p.head_dim) + d];

    float qd = qkv_raw[row_in + hb + d] + qkv_bias[hb + d];
    float qp = qkv_raw[row_in + hb + partner] + qkv_bias[hb + partner];
    q_out[out_off] = half(qd * c + sign * qp * s);

    float kd = qkv_raw[row_in + D + hb + d] + qkv_bias[D + hb + d];
    float kp = qkv_raw[row_in + D + hb + partner] + qkv_bias[D + hb + partner];
    k_out[out_off] = half(kd * c + sign * kp * s);

    v_out[out_off] = half(qkv_raw[row_in + 2u * D + hb + d] + qkv_bias[2u * D + hb + d]);
}

struct DexterQkMropeParams {
    uint n_qheads;
    uint n_kvheads;
    uint dim;
    uint B;
    uint rotary_dim;
    float eps;
    uint has_gate;
    uint kv_offset;
};

// Q/K RMSNorm (with +1.0 already folded into gamma) + gate split + half-split 3D M-RoPE
// using precomputed cos_tab, sin_tab [B, rotary_dim], plus V copy to v_cache (offset by kv_offset).
// Dispatch: grid=(n_qheads + n_kvheads, B, 1), threads=(dim, 1, 1).
kernel void dexter_qk_mrope_f32(
    device const float* q_raw   [[buffer(0)]],
    device const float* k_raw   [[buffer(1)]],
    device const float* v_raw   [[buffer(2)]],
    device const float* q_gamma [[buffer(3)]],
    device const float* k_gamma [[buffer(4)]],
    device const float* cos_tab [[buffer(5)]],
    device const float* sin_tab [[buffer(6)]],
    device float* q_out         [[buffer(7)]],
    device float* k_cache       [[buffer(8)]],
    device float* v_cache       [[buffer(9)]],
    device float* gate_out      [[buffer(10)]],
    constant DexterQkMropeParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B || d >= p.dim) return;
    threadgroup float red[8];
    threadgroup float xs[256];

    uint half_r = p.rotary_dim >> 1;
    uint q_stride = p.dim * (1u + (p.has_gate != 0u ? 1u : 0u));
    size_t row_off = size_t(b) * (size_t(p.n_qheads) * q_stride + 2u * size_t(p.n_kvheads) * p.dim);

    if (tgid.x < p.n_qheads) {
        uint h = tgid.x;
        size_t ridx = row_off + size_t(h) * q_stride + d;
        size_t idx = (size_t(b) * p.n_qheads + h) * p.dim + d;
        float x = q_raw[ridx];
        if (p.has_gate != 0u) gate_out[idx] = q_raw[ridx + p.dim];
        float ss = simd_sum(x * x);
        if (lane == 0u) red[simd_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_simds = p.dim >> 5;
        float tot = 0.0f;
        for (uint s = 0u; s < n_simds; ++s) tot += red[s];
        float y = x * rsqrt(tot / float(p.dim) + p.eps) * q_gamma[d];
        xs[d] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float r = y;
        if (d < p.rotary_dim) {
            uint partner = (d < half_r) ? (d + half_r) : (d - half_r);
            float sign = (d < half_r) ? -1.0f : 1.0f;
            float c = cos_tab[size_t(b) * p.rotary_dim + d];
            float s = sin_tab[size_t(b) * p.rotary_dim + d];
            r = y * c + sign * xs[partner] * s;
        }
        q_out[idx] = r;
    } else {
        uint kvh = tgid.x - p.n_qheads;
        if (kvh >= p.n_kvheads) return;
        size_t k_off = row_off + size_t(p.n_qheads) * q_stride + size_t(kvh) * p.dim + d;
        size_t v_off = k_off + size_t(p.n_kvheads) * p.dim;
        size_t kv_idx = (size_t(p.kv_offset + b) * p.n_kvheads + kvh) * p.dim + d;
        float x = q_raw[k_off];
        v_cache[kv_idx] = q_raw[v_off];
        float ss = simd_sum(x * x);
        if (lane == 0u) red[simd_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_simds = p.dim >> 5;
        float tot = 0.0f;
        for (uint s = 0u; s < n_simds; ++s) tot += red[s];
        float y = x * rsqrt(tot / float(p.dim) + p.eps) * k_gamma[d];
        xs[d] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float r = y;
        if (d < p.rotary_dim) {
            uint partner = (d < half_r) ? (d + half_r) : (d - half_r);
            float sign = (d < half_r) ? -1.0f : 1.0f;
            float c = cos_tab[size_t(b) * p.rotary_dim + d];
            float s = sin_tab[size_t(b) * p.rotary_dim + d];
            r = y * c + sign * xs[partner] * s;
        }
        k_cache[kv_idx] = r;
    }
}

struct DexterGdnConvParams {
    uint C;
    uint B;
    uint in_stride;
    uint state_flags; // bit0: load conv_state[3, C], bit1: save conv_state[3, C]
    uint save_mid_len; // 0 = disabled; else save conv_state_mid[3, C] from tokens [save_mid_len - 3 .. save_mid_len)
};

// Causal k=4 depthwise conv1d + SiLU over [B, C] reading from packed [B, in_stride], w is [C, 4].
// Supports saving/restoring 3-tap history in conv_state[3, C] (plus optional mid-pass conv_state_mid[3, C]) for prefix checkpointing.
// Dispatch: grid=(ceil(C / 256), B, 1), threads=(256, 1, 1).
kernel void dexter_gdn_conv_silu_f32(
    device const float* qkv       [[buffer(0)]],
    device const float* w         [[buffer(1)]],
    device float* out             [[buffer(2)]],
    constant DexterGdnConvParams& p [[buffer(3)]],
    device float* conv_state      [[buffer(4)]],
    device float* conv_state_mid  [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x * 256u + tid;
    uint b = tgid.y;
    if (c >= p.C || b >= p.B) return;
    device const float* wc = w + size_t(c) * 4u;
    bool load_st = (p.state_flags & 1u) != 0u;
    float t0 = (b >= 3u) ? qkv[size_t(b - 3u) * p.in_stride + c] : (load_st ? conv_state[size_t(b) * p.C + c] : 0.0f);
    float t1 = (b >= 2u) ? qkv[size_t(b - 2u) * p.in_stride + c] : (load_st ? conv_state[size_t(b + 1u) * p.C + c] : 0.0f);
    float t2 = (b >= 1u) ? qkv[size_t(b - 1u) * p.in_stride + c] : (load_st ? conv_state[size_t(b + 2u) * p.C + c] : 0.0f);
    float t3 = qkv[size_t(b) * p.in_stride + c];
    if ((p.state_flags & 2u) != 0u && p.B >= 3u && b >= (p.B - 3u)) {
        conv_state[size_t(b - (p.B - 3u)) * p.C + c] = t3;
    }
    if (p.save_mid_len >= 3u && p.B >= p.save_mid_len && b >= (p.save_mid_len - 3u) && b < p.save_mid_len) {
        conv_state_mid[size_t(b - (p.save_mid_len - 3u)) * p.C + c] = t3;
    }
    float acc = fma(wc[0], t0, fma(wc[1], t1, fma(wc[2], t2, wc[3] * t3)));
    float sig = (acc >= 0.0f) ? (1.0f / (1.0f + exp(-acc))) : (exp(acc) / (1.0f + exp(acc)));
    out[size_t(b) * p.C + c] = acc * sig;
}

// Zero `count` floats in device buffer.
// Dispatch: grid=(ceil(count / 256), 1, 1), threads=(256, 1, 1).
kernel void dexter_zero_f32(
    device float* dst      [[buffer(0)]],
    constant uint& count   [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = 0.0f;
}

// Elementwise dst[i] *= src[i] (converts GDN sigmoid(z) output to Qwen3.5 silu(z) = z * sigmoid(z)).
// Dispatch: grid=(ceil(count / 256), 1, 1), threads=(256, 1, 1).
kernel void dexter_mul_f32(
    device float* dst       [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant uint& count    [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] *= src[gid];
}

struct DexterPtrQueryParams {
    uint seq_len;
    uint prompt_len;
    uint D;
    uint act_cnt;
    uint H_p;
    float eps;
};

// Compute PointerHead queries[1 + prompt_len, H_p] on GPU:
//   tgid == 0: LayerNorm(hidden[seq_len - act_cnt .. seq_len]) -> linear(query_w, query_b)
//   tgid >= 1: LayerNorm(hidden[tgid - 1])                     -> linear(prompt_w, prompt_b)
// Dispatch: grid=(1 + prompt_len, 1, 1), threads=(256, 1, 1).
kernel void dexter_pointer_queries_f32(
    device const float* hidden   [[buffer(0)]],
    device const float* query_w  [[buffer(1)]],
    device const float* query_b  [[buffer(2)]],
    device const float* prompt_w [[buffer(3)]],
    device const float* prompt_b [[buffer(4)]],
    device float* queries_out    [[buffer(5)]],
    constant DexterPtrQueryParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid > p.prompt_len) return;
    threadgroup float sm_x[4096];
    threadgroup float red_s1[8];
    threadgroup float red_s2[8];
    threadgroup float red_mean;
    threadgroup float red_inv;

    bool is_act = (tgid == 0u);
    uint width = is_act ? (p.act_cnt * p.D) : p.D;
    device const float* src = is_act
        ? (hidden + size_t(p.seq_len - p.act_cnt) * size_t(p.D))
        : (hidden + size_t(tgid - 1u) * size_t(p.D));

    float s1 = 0.0f;
    for (uint i = tid; i < width; i += 256u) s1 += src[i];
    s1 = simd_sum(s1);
    if (lane == 0u) red_s1[simd_id] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tot = simd_sum((lane < 8u) ? red_s1[lane] : 0.0f);
        if (lane == 0u) red_mean = tot / float(width);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = red_mean;

    float s2 = 0.0f;
    for (uint i = tid; i < width; i += 256u) {
        float d = src[i] - mean;
        s2 = fma(d, d, s2);
    }
    s2 = simd_sum(s2);
    if (lane == 0u) red_s2[simd_id] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tot = simd_sum((lane < 8u) ? red_s2[lane] : 0.0f);
        if (lane == 0u) red_inv = rsqrt(tot / float(width) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red_inv;

    for (uint i = tid; i < width; i += 256u) {
        sm_x[i] = (src[i] - mean) * inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* W = is_act ? query_w : prompt_w;
    device const float* B = is_act ? query_b : prompt_b;
    device float* dst = queries_out + size_t(tgid) * size_t(p.H_p);
    for (uint h = tid; h < p.H_p; h += 256u) {
        device const float* wrow = W + size_t(h) * size_t(width);
        float acc = B[h];
        for (uint k = 0u; k < width; ++k) acc = fma(wrow[k], sm_x[k], acc);
        dst[h] = acc;
    }
}

struct DexterPtrScoreParams {
    uint seq_len;
    uint n_queries;
    uint D;
    uint H_p;
    float eps;
    float inv_sqrt_hp;
};

// Compute PointerHead key projection + logsumexp over queries for each token t in 0..seq_len.
// Dispatch: grid=(seq_len, 1, 1), threads=(256, 1, 1).
kernel void dexter_pointer_scores_f32(
    device const float* hidden   [[buffer(0)]],
    device const float* img_pos  [[buffer(1)]], // [seq_len, 2]
    device const float* key_w    [[buffer(2)]], // [H_p, D + 2]
    device const float* key_b    [[buffer(3)]], // [H_p]
    device const float* queries  [[buffer(4)]], // [n_queries, H_p]
    device float* scores_out     [[buffer(5)]], // [seq_len]
    constant DexterPtrScoreParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    if (t >= p.seq_len) return;
    threadgroup float sm_x[2050];
    threadgroup float sm_k[512];
    threadgroup float red_s1[8];
    threadgroup float red_s2[8];
    threadgroup float red_mean;
    threadgroup float red_inv;
    threadgroup float red_m[8];
    threadgroup float red_s[8];

    device const float* src = hidden + size_t(t) * size_t(p.D);
    float s1 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) s1 += src[i];
    s1 = simd_sum(s1);
    if (lane == 0u) red_s1[simd_id] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tot = simd_sum((lane < 8u) ? red_s1[lane] : 0.0f);
        if (lane == 0u) red_mean = tot / float(p.D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = red_mean;

    float s2 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float d = src[i] - mean;
        s2 = fma(d, d, s2);
    }
    s2 = simd_sum(s2);
    if (lane == 0u) red_s2[simd_id] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tot = simd_sum((lane < 8u) ? red_s2[lane] : 0.0f);
        if (lane == 0u) red_inv = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red_inv;

    for (uint i = tid; i < p.D; i += 256u) {
        sm_x[i] = (src[i] - mean) * inv;
    }
    if (tid == 0u) {
        sm_x[p.D]      = img_pos[size_t(t) * 2u + 0u];
        sm_x[p.D + 1u] = img_pos[size_t(t) * 2u + 1u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint key_in_dim = p.D + 2u;
    for (uint h = tid; h < p.H_p; h += 256u) {
        device const float* wrow = key_w + size_t(h) * size_t(key_in_dim);
        float acc = key_b[h];
        for (uint k = 0u; k < key_in_dim; ++k) acc = fma(wrow[k], sm_x[k], acc);
        sm_k[h] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 simdgroups compute queries in parallel
    float local_m = -INFINITY;
    float local_s = 0.0f;
    for (uint q = simd_id; q < p.n_queries; q += 8u) {
        device const float* qv = queries + size_t(q) * size_t(p.H_p);
        float dot = 0.0f;
        for (uint k = lane; k < p.H_p; k += 32u) dot = fma(qv[k], sm_k[k], dot);
        dot = simd_sum(dot) * p.inv_sqrt_hp;
        if (lane == 0u) {
            if (local_s == 0.0f) {
                local_m = dot;
                local_s = 1.0f;
            } else if (dot > local_m) {
                local_s = local_s * exp(local_m - dot) + 1.0f;
                local_m = dot;
            } else {
                local_s += exp(dot - local_m);
            }
        }
    }
    if (lane == 0u) {
        red_m[simd_id] = local_m;
        red_s[simd_id] = local_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gm = -INFINITY;
        float gs = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            if (red_s[s] <= 0.0f) continue;
            if (gs == 0.0f) {
                gm = red_m[s];
                gs = red_s[s];
            } else if (red_m[s] > gm) {
                gs = gs * exp(gm - red_m[s]) + red_s[s];
                gm = red_m[s];
            } else {
                gs += red_s[s] * exp(red_m[s] - gm);
            }
        }
        scores_out[t] = (gs > 0.0f) ? (gm + log(gs)) : -INFINITY;
    }
}

struct DexterGemmParams {
    uint M;
    uint K;
    uint B;
    uint epilogue; // bit0: add_bias, bit1: add_resid, bit2: gelu_tanh, bit3: gelu_erf
};

inline float dexter_apply_epilogue(float v, uint epilogue, float bias_val) {
    if (epilogue & 1u) v += bias_val;
    if (epilogue & 4u) {
        float inner = clamp(0.7978845608f * (v + 0.044715f * v * v * v), -15.0f, 15.0f);
        v = 0.5f * v * (1.0f + tanh(inner));
    } else if (epilogue & 8u) {
        v = 0.5f * v * (1.0f + dexter_erf_approx(v * 0.7071067811865475f));
    }
    return v;
}

// Fallback FP16 batched GEMV for small B (< 16) or K % 32 != 0.
// Dispatch: grid=(ceil(M / 8), B, 1), threads=(256, 1, 1).
kernel void dexter_gemv_f16_b_f32(
    device const half* W        [[buffer(0)]], // [M, K]
    device const float* x       [[buffer(1)]], // [B, K]
    device float* y             [[buffer(2)]], // [B, M]
    constant DexterGemmParams& p [[buffer(3)]],
    device const float* bias    [[buffer(4)]], // [M] (optional)
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    uint row = tgid.x * simds_per_tg + simd_id;
    uint b_idx = tgid.y;
    if (row >= p.M || b_idx >= p.B) return;

    device const half* w_row = W + size_t(row) * size_t(p.K);
    device const float* x_row = x + size_t(b_idx) * size_t(p.K);
    float acc = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        acc = fma(float(w_row[k]), x_row[k], acc);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        float v = dexter_apply_epilogue(sum, p.epilogue, (p.epilogue & 1u) ? bias[row] : 0.0f);
        size_t y_idx = size_t(b_idx) * size_t(p.M) + row;
        if (p.epilogue & 2u) {
            y[y_idx] += v;
        } else {
            y[y_idx] = v;
        }
    }
}

// High-throughput FP16 64x64x32 simdgroup_half8x8 MMA GEMM with FP32 accumulation + fused epilogue.
// Computes y[B, M] = epilogue(x[B, K] @ W[M, K]^T). Requires K % 32 == 0.
// Dispatch: grid=(ceil(M / 64), ceil(B / 64), 1), threads=(128, 1, 1) (4 simdgroups).
kernel void dexter_gemm_f16_mma_f32(
    device const half* W        [[buffer(0)]], // [M, K]
    device const float* x       [[buffer(1)]], // [B, K]
    device float* y             [[buffer(2)]], // [B, M]
    constant DexterGemmParams& p [[buffer(3)]],
    device const float* bias    [[buffer(4)]], // [M] (optional)
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.x * 64u;
    uint b0 = tgid.y * 64u;
    if (m0 >= p.M || b0 >= p.B) return;

    uint n_blocks = p.K >> 5;
    uint sg_m = simd_id >> 1; // 0..1
    uint sg_b = simd_id & 1u; // 0..1

    threadgroup half sm_w[64 * 40];
    threadgroup half sm_x[64 * 40];
    threadgroup float sm_out[4 * 4 * 64];

    simdgroup_float8x8 acc[4][4];
    for (uint im = 0u; im < 4u; ++im) {
        for (uint jb = 0u; jb < 4u; ++jb) {
            acc[im][jb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint r0 = tid >> 1;        // 0..63
    uint c = (tid & 1u) << 4;  // 0 or 16
    uint g_m = m0 + r0;
    uint g_b = b0 + r0;
    bool w_valid = (g_m < p.M);
    bool x_valid = (g_b < p.B);
    device const half* w_row = w_valid ? (W + size_t(g_m) * size_t(p.K)) : nullptr;
    device const float* x_row = x_valid ? (x + size_t(g_b) * size_t(p.K)) : nullptr;

    for (uint blk = 0u; blk < n_blocks; ++blk) {
        uint k_base = blk << 5;

        threadgroup half* dst_w = sm_w + r0 * 40u + c;
        if (w_valid) {
            device const half* wp = w_row + k_base + c;
            *reinterpret_cast<threadgroup uint4*>(dst_w + 0u) = *reinterpret_cast<device const uint4*>(wp + 0u);
            *reinterpret_cast<threadgroup uint4*>(dst_w + 8u) = *reinterpret_cast<device const uint4*>(wp + 8u);
        } else {
            *reinterpret_cast<threadgroup uint4*>(dst_w + 0u) = uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(dst_w + 8u) = uint4(0u);
        }

        threadgroup half* dst_x = sm_x + r0 * 40u + c;
        if (x_valid) {
            device const float* xp = x_row + k_base + c;
            *reinterpret_cast<threadgroup half4*>(dst_x +  0u) = half4(*reinterpret_cast<device const float4*>(xp +  0u));
            *reinterpret_cast<threadgroup half4*>(dst_x +  4u) = half4(*reinterpret_cast<device const float4*>(xp +  4u));
            *reinterpret_cast<threadgroup half4*>(dst_x +  8u) = half4(*reinterpret_cast<device const float4*>(xp +  8u));
            *reinterpret_cast<threadgroup half4*>(dst_x + 12u) = half4(*reinterpret_cast<device const float4*>(xp + 12u));
        } else {
            *reinterpret_cast<threadgroup uint4*>(dst_x + 0u) = uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(dst_x + 8u) = uint4(0u);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 ma[4];
            simdgroup_half8x8 mb[4];
            for (uint im = 0u; im < 4u; ++im) {
                simdgroup_load(ma[im], sm_w + (sg_m * 32u + im * 8u) * 40u + kk, 40u);
            }
            for (uint jb = 0u; jb < 4u; ++jb) {
                simdgroup_load(mb[jb], sm_x + (sg_b * 32u + jb * 8u) * 40u + kk, 40u, 0, true);
            }
            for (uint im = 0u; im < 4u; ++im) {
                for (uint jb = 0u; jb < 4u; ++jb) {
                    simdgroup_multiply_accumulate(acc[im][jb], ma[im], mb[jb], acc[im][jb]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint im = 0u; im < 4u; ++im) {
        simdgroup_store(acc[im][0], sm_out + (simd_id * 4u + 0u) * 64u, 8u);
        simdgroup_store(acc[im][1], sm_out + (simd_id * 4u + 1u) * 64u, 8u);
        simdgroup_store(acc[im][2], sm_out + (simd_id * 4u + 2u) * 64u, 8u);
        simdgroup_store(acc[im][3], sm_out + (simd_id * 4u + 3u) * 64u, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 8u; ++pass) {
            uint idx = tid + pass * 128u;
            uint blk64 = idx >> 6;
            uint sg = blk64 >> 2;
            uint jb = blk64 & 3u;
            uint rem = idx & 63u;
            uint lm = rem & 7u;
            uint lb = rem >> 3;
            uint gm = m0 + (sg >> 1) * 32u + im * 8u + lm;
            uint gb = b0 + (sg & 1u) * 32u + jb * 8u + lb;
            if (gm < p.M && gb < p.B) {
                float v = dexter_apply_epilogue(sm_out[blk64 * 64u + lm * 8u + lb], p.epilogue, (p.epilogue & 1u) ? bias[gm] : 0.0f);
                size_t y_idx = size_t(gb) * size_t(p.M) + gm;
                if (p.epilogue & 2u) {
                    y[y_idx] += v;
                } else {
                    y[y_idx] = v;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fallback FP16-input batched GEMV for small B (< 16) or K % 32 != 0.
// Supports optional FP16 output when (epilogue & 16u) != 0.
// Dispatch: grid=(ceil(M / 8), B, 1), threads=(256, 1, 1).
kernel void dexter_gemv_f16_h_b_f32(
    device const half* W        [[buffer(0)]], // [M, K]
    device const half* x        [[buffer(1)]], // [B, K]
    device float* y_f32         [[buffer(2)]], // [B, M]
    constant DexterGemmParams& p [[buffer(3)]],
    device const float* bias    [[buffer(4)]], // [M] (optional)
    device half* y_f16          [[buffer(5)]], // [B, M] (optional when epilogue & 16u)
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    uint row = tgid.x * simds_per_tg + simd_id;
    uint b_idx = tgid.y;
    if (row >= p.M || b_idx >= p.B) return;

    device const half* w_row = W + size_t(row) * size_t(p.K);
    device const half* x_row = x + size_t(b_idx) * size_t(p.K);
    float acc = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        acc = fma(float(w_row[k]), float(x_row[k]), acc);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        float v = dexter_apply_epilogue(sum, p.epilogue, (p.epilogue & 1u) ? bias[row] : 0.0f);
        size_t y_idx = size_t(b_idx) * size_t(p.M) + row;
        if (p.epilogue & 16u) {
            y_f16[y_idx] = half(v);
        } else if (p.epilogue & 2u) {
            y_f32[y_idx] += v;
        } else {
            y_f32[y_idx] = v;
        }
    }
}

// High-throughput FP16-input 64x64x32 simdgroup_half8x8 MMA GEMM with FP32 accumulation + fused epilogue.
// L2-friendly B-first grid (tgid.x = B, tgid.y = M), aliased sm_out (10.0 KB total SRAM), 4-threads/row uint4 loads.
// Supports optional FP16 output when (epilogue & 16u) != 0. Requires K % 32 == 0.
// Dispatch: grid=(ceil(B / 64), ceil(M / 64), 1), threads=(128, 1, 1) (4 simdgroups).
kernel void dexter_gemm_f16_h_mma_f32(
    device const half* W        [[buffer(0)]], // [M, K]
    device const half* x        [[buffer(1)]], // [B, K]
    device float* y_f32         [[buffer(2)]], // [B, M]
    constant DexterGemmParams& p [[buffer(3)]],
    device const float* bias    [[buffer(4)]], // [M] (optional)
    device half* y_f16          [[buffer(5)]], // [B, M] (optional when epilogue & 16u)
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint b0 = tgid.x * 64u;
    uint m0 = tgid.y * 64u;
    if (m0 >= p.M || b0 >= p.B) return;

    uint n_blocks = p.K >> 5;
    uint sg_m = simd_id >> 1; // 0..1
    uint sg_b = simd_id & 1u; // 0..1

    threadgroup uint4 sm_w_raw[64 * 5];
    threadgroup uint4 sm_x_raw[64 * 5];
    threadgroup half* sm_w = reinterpret_cast<threadgroup half*>(sm_w_raw);
    threadgroup half* sm_x = reinterpret_cast<threadgroup half*>(sm_x_raw);

    simdgroup_float8x8 acc[4][4];
    for (uint im = 0u; im < 4u; ++im) {
        for (uint jb = 0u; jb < 4u; ++jb) {
            acc[im][jb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint r0 = tid >> 2;        // 0..31
    uint c = (tid & 3u) << 3;  // 0, 8, 16, 24 halfs (16B/thread -> 64B coalesced per 4 threads)
    uint g_m0 = m0 + r0;
    uint g_m1 = g_m0 + 32u;
    uint g_b0 = b0 + r0;
    uint g_b1 = g_b0 + 32u;
    bool w0_v = (g_m0 < p.M);
    bool w1_v = (g_m1 < p.M);
    bool x0_v = (g_b0 < p.B);
    bool x1_v = (g_b1 < p.B);
    device const half* w_row0 = w0_v ? (W + size_t(g_m0) * size_t(p.K)) : nullptr;
    device const half* w_row1 = w1_v ? (W + size_t(g_m1) * size_t(p.K)) : nullptr;
    device const half* x_row0 = x0_v ? (x + size_t(g_b0) * size_t(p.K)) : nullptr;
    device const half* x_row1 = x1_v ? (x + size_t(g_b1) * size_t(p.K)) : nullptr;

    for (uint blk = 0u; blk < n_blocks; ++blk) {
        uint k_base = blk << 5;

        *reinterpret_cast<threadgroup uint4*>(sm_w + (r0 +  0u) * 40u + c) =
            w0_v ? *reinterpret_cast<device const uint4*>(w_row0 + k_base + c) : uint4(0u);
        *reinterpret_cast<threadgroup uint4*>(sm_w + (r0 + 32u) * 40u + c) =
            w1_v ? *reinterpret_cast<device const uint4*>(w_row1 + k_base + c) : uint4(0u);

        *reinterpret_cast<threadgroup uint4*>(sm_x + (r0 +  0u) * 40u + c) =
            x0_v ? *reinterpret_cast<device const uint4*>(x_row0 + k_base + c) : uint4(0u);
        *reinterpret_cast<threadgroup uint4*>(sm_x + (r0 + 32u) * 40u + c) =
            x1_v ? *reinterpret_cast<device const uint4*>(x_row1 + k_base + c) : uint4(0u);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 ma[4];
            simdgroup_half8x8 mb[4];
            for (uint im = 0u; im < 4u; ++im) {
                simdgroup_load(ma[im], sm_w + (sg_m * 32u + im * 8u) * 40u + kk, 40u);
            }
            for (uint jb = 0u; jb < 4u; ++jb) {
                simdgroup_load(mb[jb], sm_x + (sg_b * 32u + jb * 8u) * 40u + kk, 40u, 0, true);
            }
            for (uint im = 0u; im < 4u; ++im) {
                for (uint jb = 0u; jb < 4u; ++jb) {
                    simdgroup_multiply_accumulate(acc[im][jb], ma[im], mb[jb], acc[im][jb]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sm_out = reinterpret_cast<threadgroup float*>(sm_w_raw);
    for (uint im = 0u; im < 4u; ++im) {
        simdgroup_store(acc[im][0], sm_out + (simd_id * 4u + 0u) * 64u, 8u);
        simdgroup_store(acc[im][1], sm_out + (simd_id * 4u + 1u) * 64u, 8u);
        simdgroup_store(acc[im][2], sm_out + (simd_id * 4u + 2u) * 64u, 8u);
        simdgroup_store(acc[im][3], sm_out + (simd_id * 4u + 3u) * 64u, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 8u; ++pass) {
            uint idx = tid + pass * 128u;
            uint blk64 = idx >> 6;
            uint sg = blk64 >> 2;
            uint jb = blk64 & 3u;
            uint rem = idx & 63u;
            uint lm = rem & 7u;
            uint lb = rem >> 3;
            uint gm = m0 + (sg >> 1) * 32u + im * 8u + lm;
            uint gb = b0 + (sg & 1u) * 32u + jb * 8u + lb;
            if (gm < p.M && gb < p.B) {
                float v = dexter_apply_epilogue(sm_out[blk64 * 64u + lm * 8u + lb], p.epilogue, (p.epilogue & 1u) ? bias[gm] : 0.0f);
                size_t y_idx = size_t(gb) * size_t(p.M) + gm;
                if (p.epilogue & 16u) {
                    y_f16[y_idx] = half(v);
                } else if (p.epilogue & 2u) {
                    y_f32[y_idx] += v;
                } else {
                    y_f32[y_idx] = v;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct DexterVitAttnParams {
    uint N;
    uint n_heads;
    uint head_dim;
    float scale;
};

// Tiled MMA FlashAttention for ViT (bidirectional, head_dim == 64).
// Q, K, V: FP16 head-major [n_heads, N, 64]; out: FP16 [N, n_heads, 64].
// Tile: Br=64, Bc=32, 4 simdgroups (128 threads, 16 rows/simdgroup), uint4 coalesced loads.
// Dispatch: grid=(ceil(N / 64), n_heads, 1), threads=(128, 1, 1).
kernel void dexter_vit_attn_tiled_f32(
    device const half* Q         [[buffer(0)]],
    device const half* K         [[buffer(1)]],
    device const half* V         [[buffer(2)]],
    device half* out             [[buffer(3)]],
    constant DexterVitAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint q0 = tgid.x * 64u;
    uint h = tgid.y;
    if (q0 >= p.N || h >= p.n_heads) return;

    threadgroup uint4 sm_kv_raw[32 * 9];
    threadgroup half* sm_kv = reinterpret_cast<threadgroup half*>(sm_kv_raw);
    threadgroup float sm_s[4 * 4 * 64];
    threadgroup half sm_p[64 * 40];
    threadgroup float sm_m[64];
    threadgroup float sm_l[64];
    threadgroup float sm_scale[64];
    threadgroup uint sm_sg_rescale[4];

    uint r = tid >> 2;        // 0..31
    uint c = (tid & 3u) << 4; // 0, 16, 32, 48 halfs
    size_t h_base = size_t(h) * size_t(p.N) * 64u;
    uint row_stride = p.n_heads * 64u;
    uint h_off = h * 64u;
    half hscale = half(p.scale);

    simdgroup_half8x8 mq[2][8];
    simdgroup_float8x8 mo[2][8];

    // 1a. Load Q[q0..q0+31, 0..63] * scale -> sm_kv -> simdgroups 0..1
    {
        uint gq = q0 + r;
        threadgroup half* dst = sm_kv + r * 72u + c;
        if (gq < p.N) {
            device const half* qp = Q + h_base + size_t(gq) * 64u + c;
            *reinterpret_cast<threadgroup half4*>(dst +  0u) = *reinterpret_cast<device const half4*>(qp +  0u) * hscale;
            *reinterpret_cast<threadgroup half4*>(dst +  4u) = *reinterpret_cast<device const half4*>(qp +  4u) * hscale;
            *reinterpret_cast<threadgroup half4*>(dst +  8u) = *reinterpret_cast<device const half4*>(qp +  8u) * hscale;
            *reinterpret_cast<threadgroup half4*>(dst + 12u) = *reinterpret_cast<device const half4*>(qp + 12u) * hscale;
        } else {
            *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0u);
        }
    }
    if (tid < 64u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id < 2u) {
        for (uint kd = 0u; kd < 8u; ++kd) {
            simdgroup_load(mq[0][kd], sm_kv + (simd_id * 16u + 0u) * 72u + kd * 8u, 72u);
            simdgroup_load(mq[1][kd], sm_kv + (simd_id * 16u + 8u) * 72u + kd * 8u, 72u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1b. Load Q[q0+32..q0+63, 0..63] * scale -> sm_kv -> simdgroups 2..3
    {
        uint gq = q0 + 32u + r;
        threadgroup half* dst = sm_kv + r * 72u + c;
        if (gq < p.N) {
            device const half* qp = Q + h_base + size_t(gq) * 64u + c;
            *reinterpret_cast<threadgroup half4*>(dst +  0u) = *reinterpret_cast<device const half4*>(qp +  0u) * hscale;
            *reinterpret_cast<threadgroup half4*>(dst +  4u) = *reinterpret_cast<device const half4*>(qp +  4u) * hscale;
            *reinterpret_cast<threadgroup half4*>(dst +  8u) = *reinterpret_cast<device const half4*>(qp +  8u) * hscale;
            *reinterpret_cast<threadgroup half4*>(dst + 12u) = *reinterpret_cast<device const half4*>(qp + 12u) * hscale;
        } else {
            *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id >= 2u) {
        uint ls = simd_id - 2u;
        for (uint kd = 0u; kd < 8u; ++kd) {
            simdgroup_load(mq[0][kd], sm_kv + (ls * 16u + 0u) * 72u + kd * 8u, 72u);
            simdgroup_load(mq[1][kd], sm_kv + (ls * 16u + 8u) * 72u + kd * 8u, 72u);
        }
    }
    for (uint im = 0u; im < 2u; ++im) {
        for (uint kd = 0u; kd < 8u; ++kd) {
            mo[im][kd] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Stream K, V in blocks of Bc = 32
    threadgroup uint4* dst_kv4 = reinterpret_cast<threadgroup uint4*>(sm_kv + r * 72u + c);
    for (uint k0 = 0u; k0 < p.N; k0 += 32u) {
        uint gk = k0 + r;
        if (gk < p.N) {
            device const uint4* kp4 = reinterpret_cast<device const uint4*>(K + h_base + size_t(gk) * 64u + c);
            dst_kv4[0] = kp4[0];
            dst_kv4[1] = kp4[1];
        } else {
            dst_kv4[0] = uint4(0u);
            dst_kv4[1] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q_sg @ K^T [2x8, 32] (load each K 8x8 tile once and reuse for both im=0,1)
        simdgroup_float8x8 ms[2][4];
        for (uint im = 0u; im < 2u; ++im) {
            for (uint jb = 0u; jb < 4u; ++jb) {
                ms[im][jb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        for (uint kd = 0u; kd < 8u; ++kd) {
            for (uint jb = 0u; jb < 4u; ++jb) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, sm_kv + (jb * 8u) * 72u + kd * 8u, 72u, 0, true);
                simdgroup_multiply_accumulate(ms[0][jb], mq[0][kd], mk, ms[0][jb]);
                simdgroup_multiply_accumulate(ms[1][jb], mq[1][kd], mk, ms[1][jb]);
            }
        }

        uint jb_l = lane >> 3;
        uint col_l = lane & 7u;
        bool k_in = (k0 + lane) < p.N;
        uint sg_need = 0u;

        for (uint im = 0u; im < 2u; ++im) {
            for (uint jb = 0u; jb < 4u; ++jb) {
                simdgroup_store(ms[im][jb], sm_s + (simd_id * 4u + jb) * 64u, 8u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint rr = 0u; rr < 8u; ++rr) {
                uint row = simd_id * 16u + im * 8u + rr;
                float s = k_in ? sm_s[(simd_id * 4u + jb_l) * 64u + rr * 8u + col_l] : -1e30f;
                float m_blk = simd_max(s);
                float m_old = sm_m[row];
                float m_new = (k0 == 0u) ? m_blk : max(m_old, m_blk);
                float pv = k_in ? exp(s - m_new) : 0.0f;
                float l_blk = simd_sum(pv);
                float rescale = (k0 == 0u) ? 0.0f : exp(m_old - m_new);
                if (lane == 0u) {
                    sm_m[row] = m_new;
                    sm_l[row] = sm_l[row] * rescale + l_blk;
                    sm_scale[row] = rescale;
                    if (rescale < 0.999999f) sg_need = 1u;
                }
                sm_p[row * 40u + lane] = half(pv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane == 0u) sm_sg_rescale[simd_id] = sg_need;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool any_rescale = (sm_sg_rescale[0] | sm_sg_rescale[1] | sm_sg_rescale[2] | sm_sg_rescale[3]) != 0u;
        if (k0 > 0u && any_rescale) {
            threadgroup float* sg_tmp = sm_s + simd_id * 256u;
            for (uint im = 0u; im < 2u; ++im) {
                for (uint base = 0u; base < 8u; base += 4u) {
                    simdgroup_store(mo[im][base + 0u], sg_tmp +   0u, 8u);
                    simdgroup_store(mo[im][base + 1u], sg_tmp +  64u, 8u);
                    simdgroup_store(mo[im][base + 2u], sg_tmp + 128u, 8u);
                    simdgroup_store(mo[im][base + 3u], sg_tmp + 192u, 8u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint pass = 0u; pass < 8u; ++pass) {
                        uint idx = lane + pass * 32u;
                        uint rr = (idx & 63u) >> 3;
                        sg_tmp[idx] *= sm_scale[simd_id * 16u + im * 8u + rr];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(mo[im][base + 0u], sg_tmp +   0u, 8u);
                    simdgroup_load(mo[im][base + 1u], sg_tmp +  64u, 8u);
                    simdgroup_load(mo[im][base + 2u], sg_tmp + 128u, 8u);
                    simdgroup_load(mo[im][base + 3u], sg_tmp + 192u, 8u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // Load V tile into sm_kv via uint4
        if (gk < p.N) {
            device const uint4* vp4 = reinterpret_cast<device const uint4*>(V + h_base + size_t(gk) * 64u + c);
            dst_kv4[0] = vp4[0];
            dst_kv4[1] = vp4[1];
        } else {
            dst_kv4[0] = uint4(0u);
            dst_kv4[1] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O += P_sg @ V [2x8, 64] (load each V 8x8 tile once and reuse for both im=0,1)
        for (uint jb = 0u; jb < 4u; ++jb) {
            simdgroup_half8x8 mp0, mp1;
            simdgroup_load(mp0, sm_p + (simd_id * 16u + 0u) * 40u + jb * 8u, 40u);
            simdgroup_load(mp1, sm_p + (simd_id * 16u + 8u) * 40u + jb * 8u, 40u);
            for (uint kd = 0u; kd < 8u; ++kd) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, sm_kv + (jb * 8u) * 72u + kd * 8u, 72u);
                simdgroup_multiply_accumulate(mo[0][kd], mp0, mv, mo[0][kd]);
                simdgroup_multiply_accumulate(mo[1][kd], mp1, mv, mo[1][kd]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Normalize and write out [N, n_heads, 64]
    threadgroup float* sg_tmp = sm_s + simd_id * 256u;
    for (uint im = 0u; im < 2u; ++im) {
        for (uint base = 0u; base < 8u; base += 4u) {
            simdgroup_store(mo[im][base + 0u], sg_tmp +   0u, 8u);
            simdgroup_store(mo[im][base + 1u], sg_tmp +  64u, 8u);
            simdgroup_store(mo[im][base + 2u], sg_tmp + 128u, 8u);
            simdgroup_store(mo[im][base + 3u], sg_tmp + 192u, 8u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint pass = 0u; pass < 8u; ++pass) {
                uint idx = lane + pass * 32u;
                uint blk = idx >> 6;
                uint rem = idx & 63u;
                uint rr = rem >> 3;
                uint cc = rem & 7u;
                uint gq = q0 + simd_id * 16u + im * 8u + rr;
                if (gq < p.N) {
                    float inv_l = 1.0f / sm_l[simd_id * 16u + im * 8u + rr];
                    out[size_t(gq) * size_t(row_stride) + h_off + (base + blk) * 8u + cc] = half(sg_tmp[idx] * inv_l);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct DexterQsaAttnParams {
    uint B;
    uint n_qheads;
    uint n_kvheads;
    uint dim;
    float scale;
    uint has_gate;
    uint q_offset;
    uint _pad1;
};

// Tiled MMA Causal GQA FlashAttention for QSA (dim == 256) with fused sigmoid(gate) epilogue.
// Q, gate, out: [B, n_qheads, 256]; K, V: [B, n_kvheads, 256].
// Tile: Br=32, Bc=32, 4 simdgroups (128 threads), D chunked by 64 into sm_q/sm_kv.
// Dispatch: grid=(ceil(B / 32), n_qheads, 1), threads=(128, 1, 1).
kernel void dexter_qsa_attn_tiled_f32(
    device const float* Q        [[buffer(0)]],
    device const float* K        [[buffer(1)]],
    device const float* V        [[buffer(2)]],
    device const float* gate     [[buffer(3)]],
    device half* out             [[buffer(4)]],
    constant DexterQsaAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint q0 = tgid.x * 32u;
    uint h = tgid.y;
    if (q0 >= p.B || h >= p.n_qheads) return;

    uint kvh = h / (p.n_qheads / p.n_kvheads);
    uint q_stride = p.n_qheads * 256u;
    uint kv_stride = p.n_kvheads * 256u;
    uint q_hoff = h * 256u;
    uint kv_hoff = kvh * 256u;

    threadgroup half sm_q[32 * 72];
    threadgroup half sm_kv[32 * 72];
    threadgroup float sm_s[4 * 4 * 64];
    threadgroup half sm_p[32 * 40];
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_scale[32];
    threadgroup uint sm_sg_rescale[4];

    if (tid < 32u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
    }

    simdgroup_float8x8 mo[32];
    for (uint i = 0u; i < 32u; ++i) {
        mo[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r = tid >> 2;        // 0..31
    uint c = (tid & 3u) << 4; // 0, 16, 32, 48
    uint gq_load = q0 + r;
    bool q_valid = (gq_load < p.B);
    uint total_kv = p.q_offset + p.B;
    uint k_end = min(p.q_offset + q0 + 32u, total_kv);

    for (uint k0 = 0u; k0 < k_end; k0 += 32u) {
        uint gk_load = k0 + r;
        bool k_valid = (gk_load < total_kv);

        // 1. S = Q @ K^T [8, 32], chunking D=256 in 4 blocks of 64
        simdgroup_float8x8 ms[4];
        for (uint jb = 0u; jb < 4u; ++jb) {
            ms[jb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint dc = 0u; dc < 256u; dc += 64u) {
            threadgroup half* dq = sm_q + r * 72u + c;
            if (q_valid) {
                device const float* qp = Q + size_t(gq_load) * size_t(q_stride) + q_hoff + dc + c;
                *reinterpret_cast<threadgroup half4*>(dq +  0u) = half4(*reinterpret_cast<device const float4*>(qp +  0u) * p.scale);
                *reinterpret_cast<threadgroup half4*>(dq +  4u) = half4(*reinterpret_cast<device const float4*>(qp +  4u) * p.scale);
                *reinterpret_cast<threadgroup half4*>(dq +  8u) = half4(*reinterpret_cast<device const float4*>(qp +  8u) * p.scale);
                *reinterpret_cast<threadgroup half4*>(dq + 12u) = half4(*reinterpret_cast<device const float4*>(qp + 12u) * p.scale);
            } else {
                *reinterpret_cast<threadgroup half4*>(dq +  0u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(dq +  4u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(dq +  8u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(dq + 12u) = half4(0.0h);
            }
            threadgroup half* dk = sm_kv + r * 72u + c;
            if (k_valid) {
                device const float* kp = K + size_t(gk_load) * size_t(kv_stride) + kv_hoff + dc + c;
                *reinterpret_cast<threadgroup half4*>(dk +  0u) = half4(*reinterpret_cast<device const float4*>(kp +  0u));
                *reinterpret_cast<threadgroup half4*>(dk +  4u) = half4(*reinterpret_cast<device const float4*>(kp +  4u));
                *reinterpret_cast<threadgroup half4*>(dk +  8u) = half4(*reinterpret_cast<device const float4*>(kp +  8u));
                *reinterpret_cast<threadgroup half4*>(dk + 12u) = half4(*reinterpret_cast<device const float4*>(kp + 12u));
            } else {
                *reinterpret_cast<threadgroup half4*>(dk +  0u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(dk +  4u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(dk +  8u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(dk + 12u) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kd = 0u; kd < 8u; ++kd) {
                simdgroup_half8x8 mq_tile;
                simdgroup_load(mq_tile, sm_q + (simd_id * 8u) * 72u + kd * 8u, 72u);
                for (uint jb = 0u; jb < 4u; ++jb) {
                    simdgroup_half8x8 mk_tile;
                    simdgroup_load(mk_tile, sm_kv + (jb * 8u) * 72u + kd * 8u, 72u, 0, true);
                    simdgroup_multiply_accumulate(ms[jb], mq_tile, mk_tile, ms[jb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint jb = 0u; jb < 4u; ++jb) {
            simdgroup_store(ms[jb], sm_s + (simd_id * 4u + jb) * 64u, 8u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Causal online softmax over this simdgroup's 8 rows
        uint jb_l = lane >> 3;
        uint col_l = lane & 7u;
        uint gk_col = k0 + lane;
        uint sg_need = 0u;
        for (uint rr = 0u; rr < 8u; ++rr) {
            uint row = simd_id * 8u + rr;
            uint gq = q0 + row;
            uint gq_pos = p.q_offset + gq;
            bool valid = (gq < p.B) && (gk_col <= gq_pos) && (gk_col < total_kv);
            float s = valid ? sm_s[(simd_id * 4u + jb_l) * 64u + rr * 8u + col_l] : -1e30f;
            float m_blk = simd_max(s);
            float m_old = sm_m[row];
            float m_new = (k0 == 0u) ? m_blk : max(m_old, m_blk);
            float pv = valid ? exp(s - m_new) : 0.0f;
            float l_blk = simd_sum(pv);
            float rescale = (k0 == 0u) ? 0.0f : exp(m_old - m_new);
            if (lane == 0u) {
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * rescale + l_blk;
                sm_scale[row] = rescale;
                if (rescale < 0.999999f) sg_need = 1u;
            }
            sm_p[row * 40u + lane] = half(pv);
        }
        if (lane == 0u) sm_sg_rescale[simd_id] = sg_need;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale mo[0..31] only when any row's max increased, 4 blocks at a time
        bool any_rescale = (sm_sg_rescale[0] | sm_sg_rescale[1] | sm_sg_rescale[2] | sm_sg_rescale[3]) != 0u;
        if (k0 > 0u && any_rescale) {
            threadgroup float* sg_tmp = sm_s + simd_id * 256u;
            for (uint base = 0u; base < 32u; base += 4u) {
                simdgroup_store(mo[base + 0u], sg_tmp +   0u, 8u);
                simdgroup_store(mo[base + 1u], sg_tmp +  64u, 8u);
                simdgroup_store(mo[base + 2u], sg_tmp + 128u, 8u);
                simdgroup_store(mo[base + 3u], sg_tmp + 192u, 8u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pass = 0u; pass < 8u; ++pass) {
                    uint idx = lane + pass * 32u;
                    uint rr = (idx & 63u) >> 3;
                    sg_tmp[idx] *= sm_scale[simd_id * 8u + rr];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(mo[base + 0u], sg_tmp +   0u, 8u);
                simdgroup_load(mo[base + 1u], sg_tmp +  64u, 8u);
                simdgroup_load(mo[base + 2u], sg_tmp + 128u, 8u);
                simdgroup_load(mo[base + 3u], sg_tmp + 192u, 8u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // 4. O += P @ V [8, 256], chunking D=256 in 4 blocks of 64
        for (uint ci = 0u; ci < 4u; ++ci) {
            uint dc = ci * 64u;
            threadgroup half* dv = sm_kv + r * 72u + c;
            if (k_valid) {
                device const float* vp = V + size_t(gk_load) * size_t(kv_stride) + kv_hoff + dc + c;
                *reinterpret_cast<threadgroup half4*>(dv +  0u) = half4(*reinterpret_cast<device const float4*>(vp +  0u));
                *reinterpret_cast<threadgroup half4*>(dv +  4u) = half4(*reinterpret_cast<device const float4*>(vp +  4u));
                *reinterpret_cast<threadgroup half4*>(dv +  8u) = half4(*reinterpret_cast<device const float4*>(vp +  8u));
                *reinterpret_cast<threadgroup half4*>(dv + 12u) = half4(*reinterpret_cast<device const float4*>(vp + 12u));
            } else {
                *reinterpret_cast<threadgroup half4*>(dv +  0u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(dv +  4u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(dv +  8u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(dv + 12u) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint jb = 0u; jb < 4u; ++jb) {
                simdgroup_half8x8 mp;
                simdgroup_load(mp, sm_p + (simd_id * 8u) * 40u + jb * 8u, 40u);
                for (uint kd = 0u; kd < 8u; ++kd) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, sm_kv + (jb * 8u) * 72u + kd * 8u, 72u);
                    simdgroup_multiply_accumulate(mo[ci * 8u + kd], mp, mv, mo[ci * 8u + kd]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 5. Normalize + optional sigmoid(gate) epilogue -> out [B, n_qheads, 256] (4 blocks per pass)
    threadgroup float* sg_tmp = sm_s + simd_id * 256u;
    for (uint base = 0u; base < 32u; base += 4u) {
        simdgroup_store(mo[base + 0u], sg_tmp +   0u, 8u);
        simdgroup_store(mo[base + 1u], sg_tmp +  64u, 8u);
        simdgroup_store(mo[base + 2u], sg_tmp + 128u, 8u);
        simdgroup_store(mo[base + 3u], sg_tmp + 192u, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint idx = lane + pass * 32u;
            uint blk = idx >> 6;
            uint rem = idx & 63u;
            uint rr = rem >> 3;
            uint cc = rem & 7u;
            uint gq = q0 + simd_id * 8u + rr;
            if (gq < p.B) {
                uint gd = (base + blk) * 8u + cc;
                size_t out_idx = size_t(gq) * size_t(q_stride) + q_hoff + gd;
                float val = sg_tmp[idx] / sm_l[simd_id * 8u + rr];
                if (p.has_gate != 0u) {
                    float gv = gate[out_idx];
                    float sig = (gv >= 0.0f) ? (1.0f / (1.0f + exp(-gv))) : (exp(gv) / (1.0f + exp(gv)));
                    val *= sig;
                }
                out[out_idx] = half(val);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct DexterPtrPrepParams {
    uint seq_len;
    uint D;
    uint K_pad;
    float eps;
};

// LayerNorm(hidden[t, 0..D]) + append img_pos[t, 0..1] + zero-pad to K_pad -> out[seq_len, K_pad].
// Dispatch: grid=(seq_len, 1, 1), threads=(256, 1, 1).
kernel void dexter_pointer_prep_keys_f32(
    device const float* hidden  [[buffer(0)]],
    device const float* img_pos [[buffer(1)]],
    device float* out           [[buffer(2)]],
    constant DexterPtrPrepParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    if (t >= p.seq_len) return;
    threadgroup float red_s1[8];
    threadgroup float red_s2[8];
    threadgroup float red_mean;
    threadgroup float red_inv;
    device const float* src = hidden + size_t(t) * size_t(p.D);
    device float* dst = out + size_t(t) * size_t(p.K_pad);

    float s1 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) s1 += src[i];
    s1 = simd_sum(s1);
    if (lane == 0u) red_s1[simd_id] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tot = simd_sum((lane < 8u) ? red_s1[lane] : 0.0f);
        if (lane == 0u) red_mean = tot / float(p.D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = red_mean;

    float s2 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float d = src[i] - mean;
        s2 = fma(d, d, s2);
    }
    s2 = simd_sum(s2);
    if (lane == 0u) red_s2[simd_id] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tot = simd_sum((lane < 8u) ? red_s2[lane] : 0.0f);
        if (lane == 0u) red_inv = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red_inv;

    for (uint i = tid; i < p.D; i += 256u) {
        dst[i] = (src[i] - mean) * inv;
    }
    for (uint i = p.D + tid; i < p.K_pad; i += 256u) {
        if (i == p.D) {
            dst[i] = img_pos[size_t(t) * 2u + 0u];
        } else if (i == p.D + 1u) {
            dst[i] = img_pos[size_t(t) * 2u + 1u];
        } else {
            dst[i] = 0.0f;
        }
    }
}

struct DexterPtrLseParams {
    uint seq_len;
    uint n_queries;
    uint H_p;
    float inv_sqrt_hp;
};

// Compute logsumexp_q (dot(queries[q], keys[t]) * inv_sqrt_hp) -> scores_out[t].
// Dispatch: grid=(seq_len, 1, 1), threads=(256, 1, 1).
kernel void dexter_pointer_lse_f32(
    device const float* keys    [[buffer(0)]], // [seq_len, H_p]
    device const float* queries [[buffer(1)]], // [n_queries, H_p]
    device float* scores_out    [[buffer(2)]], // [seq_len]
    constant DexterPtrLseParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    if (t >= p.seq_len) return;
    threadgroup float sm_k[512];
    threadgroup float red_m[8];
    threadgroup float red_s[8];

    device const float* kt = keys + size_t(t) * size_t(p.H_p);
    for (uint h = tid; h < p.H_p; h += 256u) sm_k[h] = kt[h];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_m = -1e30f;
    float local_s = 0.0f;
    for (uint q = simd_id; q < p.n_queries; q += 8u) {
        device const float* qv = queries + size_t(q) * size_t(p.H_p);
        float dot = 0.0f;
        for (uint k = lane; k < p.H_p; k += 32u) dot = fma(qv[k], sm_k[k], dot);
        dot = simd_sum(dot) * p.inv_sqrt_hp;
        if (lane == 0u) {
            if (local_s == 0.0f) {
                local_m = dot;
                local_s = 1.0f;
            } else if (dot > local_m) {
                local_s = local_s * exp(local_m - dot) + 1.0f;
                local_m = dot;
            } else {
                local_s += exp(dot - local_m);
            }
        }
    }
    if (lane == 0u) {
        red_m[simd_id] = local_m;
        red_s[simd_id] = local_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gm = -1e30f;
        float gs = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            if (red_s[s] <= 0.0f) continue;
            if (gs == 0.0f) {
                gm = red_m[s];
                gs = red_s[s];
            } else if (red_m[s] > gm) {
                gs = gs * exp(gm - red_m[s]) + red_s[s];
                gm = red_m[s];
            } else {
                gs += red_s[s] * exp(red_m[s] - gm);
            }
        }
        scores_out[t] = (gs > 0.0f) ? (gm + log(gs)) : -1e30f;
    }
}

struct DexterSwigluSplitParams {
    uint B;
    uint inter;
};

// SwiGLU over concatenated [B, 2 * inter] -> out[B, inter].
// Dispatch: grid=(ceil(inter / 256), B, 1), threads=(256, 1, 1).
kernel void dexter_swiglu_split_f32(
    device const float* gu [[buffer(0)]],
    device float* out      [[buffer(1)]],
    constant DexterSwigluSplitParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x * 256u + tid;
    uint b = tgid.y;
    if (c >= p.inter || b >= p.B) return;
    size_t row_in = size_t(b) * size_t(2u * p.inter);
    float g = gu[row_in + c];
    float u = gu[row_in + p.inter + c];
    float sig = (g >= 0.0f) ? (1.0f / (1.0f + exp(-g))) : (exp(g) / (1.0f + exp(g)));
    out[size_t(b) * size_t(p.inter) + c] = (g * sig) * u;
}

// SwiGLU over concatenated [B, 2 * inter] -> FP16 out[B, inter].
// Dispatch: grid=(ceil(inter / 256), B, 1), threads=(256, 1, 1).
kernel void dexter_swiglu_split_f16out(
    device const float* gu [[buffer(0)]],
    device half* out       [[buffer(1)]],
    constant DexterSwigluSplitParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x * 256u + tid;
    uint b = tgid.y;
    if (c >= p.inter || b >= p.B) return;
    size_t row_in = size_t(b) * size_t(2u * p.inter);
    float g = gu[row_in + c];
    float u = gu[row_in + p.inter + c];
    float sig = (g >= 0.0f) ? (1.0f / (1.0f + exp(-g))) : (exp(g) / (1.0f + exp(g)));
    out[size_t(b) * size_t(p.inter) + c] = half((g * sig) * u);
}

// Fused Dexter-1 GDN chunked WY prefill (zero-init S, silu(z) gating, skip S-update on final chunk).
// Dispatch: grid=(n_vheads, 1, 1), threads=(128, 1, 1).
kernel void dexter_gdn_prefill_wy_f32(
    device const float* qkv      [[buffer(0)]],
    device const float* z        [[buffer(1)]],
    device const float* ba       [[buffer(2)]],
    device const float* dt_bias  [[buffer(3)]],
    device const float* ssm_a    [[buffer(4)]],
    device float* state          [[buffer(5)]],
    device const float* ssm_norm [[buffer(6)]],
    device float* out            [[buffer(7)]],
    constant GdnPrefillParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    if (h >= p.n_vheads || tid >= 128u || p.dim != 128u) return;
    uint kh = h % p.n_kheads;
    size_t qkv_stride = size_t(2u * p.n_kheads + p.n_vheads) * 128u;
    size_t out_stride = size_t(p.n_vheads) * 128u;
    device float* S = state + size_t(h) * 128u * 128u;
    float h_dt_bias = dt_bias[h];
    float h_ssm_a = ssm_a[h];

    threadgroup float sm_K[16 * 128];
    threadgroup float sm_U[16 * 128];
    threadgroup float sm_WQ[16 * 128];
    threadgroup float sm_A[16 * 16];
    threadgroup float sm_tmp[16 * 16];
    threadgroup float sm_beta[16];
    threadgroup float sm_g[16];
    threadgroup float sm_G[16];

    for (uint b0 = 0u; b0 < p.B; b0 += 16u) {
        uint c_len = min(16u, p.B - b0);
        bool first_chunk = (b0 == 0u);
        bool last_chunk = (b0 + 16u >= p.B);

        // 1. Load & L2-normalize K, load V
        for (uint it = 0u; it < 4u; ++it) {
            uint t = it * 4u + simd_id;
            uint l4 = lane * 4u;
            if (t < c_len) {
                device const float* qkv_b = qkv + size_t(b0 + t) * qkv_stride;
                float4 kr4 = *reinterpret_cast<device const float4*>(qkv_b + (p.n_kheads + kh) * 128u + l4);
                float4 vv4 = *reinterpret_cast<device const float4*>(qkv_b + (2u * p.n_kheads + h) * 128u + l4);
                float kt = simd_sum(dot(kr4, kr4));
                float4 kn4 = kr4 * rsqrt(kt + p.eps);
                *reinterpret_cast<threadgroup float4*>(sm_K + t * 128u + l4) = kn4;
                *reinterpret_cast<threadgroup float4*>(sm_U + t * 128u + l4) = vv4;
            } else {
                *reinterpret_cast<threadgroup float4*>(sm_K + t * 128u + l4) = float4(0.0f);
                *reinterpret_cast<threadgroup float4*>(sm_U + t * 128u + l4) = float4(0.0f);
            }
        }
        if (tid < 16u) {
            uint t = tid;
            if (t < c_len) {
                device const float* ba_b = ba + size_t(b0 + t) * 2u * p.n_vheads;
                sm_beta[t] = 1.0f / (1.0f + exp(-ba_b[h]));
                float sp = ba_b[p.n_vheads + h] + h_dt_bias;
                sp = (sp > 20.0f) ? sp : log(1.0f + exp(sp));
                sm_g[t] = sp * h_ssm_a;
            } else {
                sm_beta[t] = 0.0f;
                sm_g[t] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float acc_g = 0.0f;
            for (uint t = 0u; t < 16u; ++t) {
                acc_g += sm_g[t];
                sm_G[t] = acc_g;
            }
        }

        // 2. A[16, 16] = K @ K^T
        {
            uint r0 = (simd_id >> 1) * 8u;
            uint c0 = (simd_id & 1u) * 8u;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k = 0u; k < 128u; k += 8u) {
                simdgroup_float8x8 mk1, mk2;
                simdgroup_load(mk1, sm_K + r0 * 128u + k, 128u);
                simdgroup_load(mk2, sm_K + c0 * 128u + k, 128u, 0, true);
                simdgroup_multiply_accumulate(acc, mk1, mk2, acc);
            }
            simdgroup_store(acc, sm_A + r0 * 16u + c0, 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 2u; ++pass) {
            uint k = tid + pass * 128u;
            uint r = k >> 4;
            uint s = k & 15u;
            sm_A[k] = (r > s && r < c_len) ? (sm_beta[r] * exp(sm_G[r] - sm_G[s]) * sm_A[k]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Unit lower-triangular inversion T = (I + A)^{-1}
        if (tid < 16u) {
            uint s = tid;
            for (uint r = 0u; r < 16u; ++r) {
                float val = (r == s) ? 1.0f : 0.0f;
                if (r > s) {
                    float sum = 0.0f;
                    for (uint m = s; m < r; ++m) {
                        sum = fma(sm_A[r * 16u + m], sm_tmp[m * 16u + s], sum);
                    }
                    val = -sum;
                }
                sm_tmp[r * 16u + s] = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Prepare -T*diag(beta*exp(G)) and T*diag(beta) -> -W and U0
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint k = tid + pass * 128u;
            uint r = k >> 4;
            uint s = k & 15u;
            float t_rs = (s <= r && r < c_len) ? sm_tmp[k] : 0.0f;
            float bs = sm_beta[s];
            sm_A[k] = -t_rs * bs * exp(sm_G[s]);
            sm_tmp[k] = t_rs * bs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!first_chunk) {
            uint r0 = (simd_id >> 1) * 8u;
            uint j_start = (simd_id & 1u) * 64u;
            simdgroup_float8x8 ma0, ma1;
            simdgroup_load(ma0, sm_A + r0 * 16u + 0u, 16u);
            simdgroup_load(ma1, sm_A + r0 * 16u + 8u, 16u);
            for (uint j0 = j_start; j0 < j_start + 64u; j0 += 8u) {
                simdgroup_float8x8 mk0, mk1;
                simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_load(mk0, sm_K + 0u * 128u + j0, 128u);
                simdgroup_load(mk1, sm_K + 8u * 128u + j0, 128u);
                simdgroup_multiply_accumulate(acc, ma0, mk0, acc);
                simdgroup_multiply_accumulate(acc, ma1, mk1, acc);
                simdgroup_store(acc, sm_WQ + r0 * 128u + j0, 128u);
            }
        }
        {
            uint j_base = simd_id * 32u;
            simdgroup_float8x8 mt00, mt01, mt10, mt11;
            simdgroup_load(mt00, sm_tmp + 0u * 16u + 0u, 16u);
            simdgroup_load(mt01, sm_tmp + 0u * 16u + 8u, 16u);
            simdgroup_load(mt10, sm_tmp + 8u * 16u + 0u, 16u);
            simdgroup_load(mt11, sm_tmp + 8u * 16u + 8u, 16u);
            for (uint j0 = j_base; j0 < j_base + 32u; j0 += 8u) {
                simdgroup_float8x8 mv0, mv1;
                simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_load(mv0, sm_U + 0u * 128u + j0, 128u);
                simdgroup_load(mv1, sm_U + 8u * 128u + j0, 128u);
                simdgroup_multiply_accumulate(acc0, mt00, mv0, acc0);
                simdgroup_multiply_accumulate(acc0, mt01, mv1, acc0);
                simdgroup_multiply_accumulate(acc1, mt10, mv0, acc1);
                simdgroup_multiply_accumulate(acc1, mt11, mv1, acc1);
                simdgroup_store(acc0, sm_U + 0u * 128u + j0, 128u);
                simdgroup_store(acc1, sm_U + 8u * 128u + j0, 128u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. U = U0 + (-W) @ S^T (skipped when first_chunk since S == 0)
        if (!first_chunk) {
            uint j_base = simd_id * 32u;
            for (uint j0 = j_base; j0 < j_base + 32u; j0 += 8u) {
                simdgroup_float8x8 acc0, acc1;
                simdgroup_load(acc0, sm_U + 0u * 128u + j0, 128u);
                simdgroup_load(acc1, sm_U + 8u * 128u + j0, 128u);
                for (uint k = 0u; k < 128u; k += 8u) {
                    simdgroup_float8x8 mw0, mw1, ms;
                    simdgroup_load(mw0, sm_WQ + 0u * 128u + k, 128u);
                    simdgroup_load(mw1, sm_WQ + 8u * 128u + k, 128u);
                    simdgroup_load(ms, S + j0 * 128u + k, 128u, 0, true);
                    simdgroup_multiply_accumulate(acc0, mw0, ms, acc0);
                    simdgroup_multiply_accumulate(acc1, mw1, ms, acc1);
                }
                simdgroup_store(acc0, sm_U + 0u * 128u + j0, 128u);
                simdgroup_store(acc1, sm_U + 8u * 128u + j0, 128u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 6. Load & L2-normalize Q * qscale into sm_WQ
        for (uint it = 0u; it < 4u; ++it) {
            uint t = it * 4u + simd_id;
            uint l4 = lane * 4u;
            if (t < c_len) {
                device const float* qkv_b = qkv + size_t(b0 + t) * qkv_stride;
                float4 qr4 = *reinterpret_cast<device const float4*>(qkv_b + kh * 128u + l4);
                float qt = simd_sum(dot(qr4, qr4));
                *reinterpret_cast<threadgroup float4*>(sm_WQ + t * 128u + l4) = qr4 * (rsqrt(qt + p.eps) * p.qscale);
            } else {
                *reinterpret_cast<threadgroup float4*>(sm_WQ + t * 128u + l4) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 7. M[16, 16] = causal_decay(Q @ K^T) -> sm_A
        {
            uint r0 = (simd_id >> 1) * 8u;
            uint c0 = (simd_id & 1u) * 8u;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k = 0u; k < 128u; k += 8u) {
                simdgroup_float8x8 mq, mk;
                simdgroup_load(mq, sm_WQ + r0 * 128u + k, 128u);
                simdgroup_load(mk, sm_K + c0 * 128u + k, 128u, 0, true);
                simdgroup_multiply_accumulate(acc, mq, mk, acc);
            }
            simdgroup_store(acc, sm_A + r0 * 16u + c0, 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 2u; ++pass) {
            uint k = tid + pass * 128u;
            uint r = k >> 4;
            uint s = k & 15u;
            sm_A[k] = (r >= s && r < c_len) ? (exp(sm_G[r] - sm_G[s]) * sm_A[k]) : 0.0f;
        }
        if (!first_chunk) {
            for (uint t = 0u; t < c_len; ++t) {
                sm_WQ[t * 128u + tid] *= exp(sm_G[t]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 8. O = (diag(exp(G)) @ Q) @ S^T + M @ U -> RMSNorm * ssm_norm * silu(z) -> out
        {
            uint j_base = simd_id * 32u;
            simdgroup_float8x8 ma00, ma01, ma10, ma11;
            simdgroup_load(ma00, sm_A + 0u * 16u + 0u, 16u);
            simdgroup_load(ma01, sm_A + 0u * 16u + 8u, 16u);
            simdgroup_load(ma10, sm_A + 8u * 16u + 0u, 16u);
            simdgroup_load(ma11, sm_A + 8u * 16u + 8u, 16u);
            simdgroup_float8x8 o_acc0[4];
            simdgroup_float8x8 o_acc1[4];
            for (uint tj = 0u; tj < 4u; ++tj) {
                uint j0 = j_base + tj * 8u;
                simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 mu0, mu1;
                simdgroup_load(mu0, sm_U + 0u * 128u + j0, 128u);
                simdgroup_load(mu1, sm_U + 8u * 128u + j0, 128u);
                simdgroup_multiply_accumulate(acc0, ma00, mu0, acc0);
                simdgroup_multiply_accumulate(acc0, ma01, mu1, acc0);
                simdgroup_multiply_accumulate(acc1, ma10, mu0, acc1);
                simdgroup_multiply_accumulate(acc1, ma11, mu1, acc1);
                if (!first_chunk) {
                    for (uint k = 0u; k < 128u; k += 8u) {
                        simdgroup_float8x8 mq0, mq1, ms;
                        simdgroup_load(mq0, sm_WQ + 0u * 128u + k, 128u);
                        simdgroup_load(mq1, sm_WQ + 8u * 128u + k, 128u);
                        simdgroup_load(ms, S + j0 * 128u + k, 128u, 0, true);
                        simdgroup_multiply_accumulate(acc0, mq0, ms, acc0);
                        simdgroup_multiply_accumulate(acc1, mq1, ms, acc1);
                    }
                }
                o_acc0[tj] = acc0;
                o_acc1[tj] = acc1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint tj = 0u; tj < 4u; ++tj) {
                uint j0 = j_base + tj * 8u;
                simdgroup_store(o_acc0[tj], sm_WQ + 0u * 128u + j0, 128u);
                simdgroup_store(o_acc1[tj], sm_WQ + 8u * 128u + j0, 128u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint it = 0u; it < 4u; ++it) {
            uint t = it * 4u + simd_id;
            if (t < c_len) {
                uint l4 = lane * 4u;
                float4 o4 = *reinterpret_cast<threadgroup const float4*>(sm_WQ + t * 128u + l4);
                float ot = simd_sum(dot(o4, o4));
                float inv = rsqrt(ot * (1.0f / 128.0f) + p.eps);
                float4 norm4 = *reinterpret_cast<device const float4*>(ssm_norm + l4);
                size_t zi = size_t(b0 + t) * p.z_stride + p.z_offset + size_t(h) * 128u + l4;
                float4 z4 = *reinterpret_cast<device const float4*>(z + zi);
                float4 sig4 = 1.0f / (1.0f + exp(-clamp(z4, -20.0f, 20.0f)));
                size_t oi = size_t(b0 + t) * out_stride + size_t(h) * 128u + l4;
                *reinterpret_cast<device float4*>(out + oi) = (o4 * inv) * norm4 * (z4 * sig4);
            }
        }

        // 9. Update S = exp(G[15]) * S + U^T @ K_dec (skip on last chunk)
        if (!last_chunk) {
            float g_end = sm_G[15];
            float chunk_decay = exp(g_end);
            for (uint t = 0u; t < c_len; ++t) {
                sm_K[t * 128u + tid] *= exp(g_end - sm_G[t]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint j_base = simd_id * 32u;
            uint r0_l = lane >> 3;
            uint c_l = lane & 7u;
            for (uint j0 = j_base; j0 < j_base + 32u; j0 += 8u) {
                simdgroup_float8x8 mu0, mu1;
                simdgroup_load(mu0, sm_U + 0u * 128u + j0, 128u, 0, true);
                simdgroup_load(mu1, sm_U + 8u * 128u + j0, 128u, 0, true);
                for (uint i0 = 0u; i0 < 128u; i0 += 8u) {
                    simdgroup_float8x8 mk0, mk1;
                    simdgroup_float8x8 s_upd = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_load(mk0, sm_K + 0u * 128u + i0, 128u);
                    simdgroup_load(mk1, sm_K + 8u * 128u + i0, 128u);
                    simdgroup_multiply_accumulate(s_upd, mu0, mk0, s_upd);
                    simdgroup_multiply_accumulate(s_upd, mu1, mk1, s_upd);
                    simdgroup_store(s_upd, sm_tmp + simd_id * 64u, 8u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    device float* S_tile0 = S + (j0 + r0_l) * 128u + i0 + c_l;
                    device float* S_tile1 = S + (j0 + 4u + r0_l) * 128u + i0 + c_l;
                    if (first_chunk) {
                        *S_tile0 = sm_tmp[simd_id * 64u + lane];
                        *S_tile1 = sm_tmp[simd_id * 64u + 32u + lane];
                    } else {
                        *S_tile0 = fma(*S_tile0, chunk_decay, sm_tmp[simd_id * 64u + lane]);
                        *S_tile1 = fma(*S_tile1, chunk_decay, sm_tmp[simd_id * 64u + 32u + lane]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct DexterGdnSramParams {
    uint n_kheads;
    uint n_vheads;
    uint dim;
    uint B;
    float eps;
    float qscale;
    uint ba_stride;
    uint ba_offset;
    uint state_flags; // bit0: load s_state, bit1: save s_state
    uint _pad;
};

// SRAM-resident FP16-MMA GDN prefill (2 threadgroups per v-head, each owns 64 V-cols in 16KB half SRAM).
// Zero global DRAM traffic during prefill; optional s_state load/save for prefix checkpointing.
// Dispatch: grid=(n_vheads, 2, 1), threads=(128, 1, 1). Followed by dexter_gdn_norm_silu_f16out.
kernel void dexter_gdn_prefill_sram_f32(
    device const float* qkv      [[buffer(0)]],
    device const float* ba       [[buffer(1)]],
    device const float* dt_bias  [[buffer(2)]],
    device const float* ssm_a    [[buffer(3)]],
    device float* out            [[buffer(4)]],
    constant DexterGdnSramParams& p [[buffer(5)]],
    device half* s_state         [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint v_half = tgid.y;
    if (h >= p.n_vheads || v_half >= 2u || tid >= 128u || p.dim != 128u) return;
    uint kh = h % p.n_kheads;
    uint v_off = v_half * 64u;
    size_t qkv_stride = size_t(2u * p.n_kheads + p.n_vheads) * 128u;
    size_t out_stride = size_t(p.n_vheads) * 128u;
    float h_dt_bias = dt_bias[h];
    float h_ssm_a = ssm_a[h];
    bool has_init = (p.state_flags & 1u) != 0u;
    bool save_st = (p.state_flags & 2u) != 0u;

    threadgroup half sm_S[64 * 128];   // 16 KB
    threadgroup half sm_K[16 * 128];   //  4 KB
    threadgroup half sm_WQ[16 * 128];  //  4 KB
    threadgroup half sm_U[16 * 64];    //  2 KB
    threadgroup float sm_A[16 * 16];   //  1 KB
    threadgroup float sm_tmp[16 * 16]; //  1 KB
    threadgroup half sm_Ah[16 * 16];   // 0.5 KB
    threadgroup float sm_beta[16];
    threadgroup float sm_g[16];
    threadgroup float sm_G[16];

    if (has_init) {
        size_t s_base = (size_t(h) * 128u + v_off) * 128u;
        for (uint i = tid; i < 64u * 128u; i += 128u) {
            sm_S[i] = s_state[s_base + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint b0 = 0u; b0 < p.B; b0 += 16u) {
        uint c_len = min(16u, p.B - b0);
        bool first_chunk = (b0 == 0u) && !has_init;
        bool last_chunk = (b0 + 16u >= p.B);

        // 1. Load & L2-normalize K -> sm_K (half), load V[v_off..v_off+63] -> sm_U (half)
        for (uint it = 0u; it < 4u; ++it) {
            uint t = it * 4u + simd_id;
            uint l4 = lane * 4u;
            if (t < c_len) {
                device const float* qkv_b = qkv + size_t(b0 + t) * qkv_stride;
                float4 kr4 = *reinterpret_cast<device const float4*>(qkv_b + (p.n_kheads + kh) * 128u + l4);
                float kt = simd_sum(dot(kr4, kr4));
                float4 kn4 = kr4 * rsqrt(kt + p.eps);
                *reinterpret_cast<threadgroup half4*>(sm_K + t * 128u + l4) = half4(kn4);
                if (lane < 16u) {
                    float4 vv4 = *reinterpret_cast<device const float4*>(qkv_b + (2u * p.n_kheads + h) * 128u + v_off + l4);
                    *reinterpret_cast<threadgroup half4*>(sm_U + t * 64u + l4) = half4(vv4);
                }
            } else {
                *reinterpret_cast<threadgroup half4*>(sm_K + t * 128u + l4) = half4(0.0h);
                if (lane < 16u) {
                    *reinterpret_cast<threadgroup half4*>(sm_U + t * 64u + l4) = half4(0.0h);
                }
            }
        }
        if (tid < 16u) {
            uint t = tid;
            if (t < c_len) {
                device const float* ba_b = ba + size_t(b0 + t) * size_t(p.ba_stride) + size_t(p.ba_offset);
                sm_beta[t] = 1.0f / (1.0f + exp(-ba_b[h]));
                float sp = ba_b[p.n_vheads + h] + h_dt_bias;
                sp = (sp > 20.0f) ? sp : log(1.0f + exp(sp));
                sm_g[t] = sp * h_ssm_a;
            } else {
                sm_beta[t] = 0.0f;
                sm_g[t] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float acc_g = 0.0f;
            for (uint t = 0u; t < 16u; ++t) {
                acc_g += sm_g[t];
                sm_G[t] = acc_g;
            }
        }

        // 2. A[16, 16] = K @ K^T via simdgroup_half8x8 -> float8x8
        {
            uint r0 = (simd_id >> 1) * 8u;
            uint c0 = (simd_id & 1u) * 8u;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k = 0u; k < 128u; k += 8u) {
                simdgroup_half8x8 mk1, mk2;
                simdgroup_load(mk1, sm_K + r0 * 128u + k, 128u);
                simdgroup_load(mk2, sm_K + c0 * 128u + k, 128u, 0, true);
                simdgroup_multiply_accumulate(acc, mk1, mk2, acc);
            }
            simdgroup_store(acc, sm_A + r0 * 16u + c0, 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 2u; ++pass) {
            uint k = tid + pass * 128u;
            uint r = k >> 4;
            uint s = k & 15u;
            sm_A[k] = (r > s && r < c_len) ? (sm_beta[r] * exp(sm_G[r] - sm_G[s]) * sm_A[k]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Unit lower-triangular inversion T = (I + A)^{-1} in FP32
        if (tid < 16u) {
            uint s = tid;
            for (uint r = 0u; r < 16u; ++r) {
                float val = (r == s) ? 1.0f : 0.0f;
                if (r > s) {
                    float sum = 0.0f;
                    for (uint m = s; m < r; ++m) {
                        sum = fma(sm_A[r * 16u + m], sm_tmp[m * 16u + s], sum);
                    }
                    val = -sum;
                }
                sm_tmp[r * 16u + s] = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4a. Compute -W = (-T * diag(beta * exp(G))) @ K -> sm_WQ (half)
        if (!first_chunk) {
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint k = tid + pass * 128u;
                uint r = k >> 4;
                uint s = k & 15u;
                float t_rs = (s <= r && r < c_len) ? sm_tmp[k] : 0.0f;
                sm_Ah[k] = half(-t_rs * sm_beta[s] * exp(sm_G[s]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint r0 = (simd_id >> 1) * 8u;
            uint j_start = (simd_id & 1u) * 64u;
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, sm_Ah + r0 * 16u + 0u, 16u);
            simdgroup_load(ma1, sm_Ah + r0 * 16u + 8u, 16u);
            for (uint j0 = j_start; j0 < j_start + 64u; j0 += 8u) {
                simdgroup_half8x8 mk0, mk1;
                simdgroup_half8x8 acc = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
                simdgroup_load(mk0, sm_K + 0u * 128u + j0, 128u);
                simdgroup_load(mk1, sm_K + 8u * 128u + j0, 128u);
                simdgroup_multiply_accumulate(acc, ma0, mk0, acc);
                simdgroup_multiply_accumulate(acc, ma1, mk1, acc);
                simdgroup_store(acc, sm_WQ + r0 * 128u + j0, 128u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 4b. Compute U0 = (T * diag(beta)) @ V and add (-W) @ S^T -> sm_U (half)
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint k = tid + pass * 128u;
            uint r = k >> 4;
            uint s = k & 15u;
            float t_rs = (s <= r && r < c_len) ? sm_tmp[k] : 0.0f;
            sm_Ah[k] = half(t_rs * sm_beta[s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint j_base = simd_id * 16u;
            simdgroup_half8x8 mt00, mt01, mt10, mt11;
            simdgroup_load(mt00, sm_Ah + 0u * 16u + 0u, 16u);
            simdgroup_load(mt01, sm_Ah + 0u * 16u + 8u, 16u);
            simdgroup_load(mt10, sm_Ah + 8u * 16u + 0u, 16u);
            simdgroup_load(mt11, sm_Ah + 8u * 16u + 8u, 16u);
            uint r0_l = lane >> 3;
            uint c_l = lane & 7u;
            for (uint tj = 0u; tj < 2u; ++tj) {
                uint j0 = j_base + tj * 8u;
                simdgroup_half8x8 mv0, mv1;
                simdgroup_half8x8 acc0 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
                simdgroup_half8x8 acc1 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
                simdgroup_load(mv0, sm_U + 0u * 64u + j0, 64u);
                simdgroup_load(mv1, sm_U + 8u * 64u + j0, 64u);
                simdgroup_multiply_accumulate(acc0, mt00, mv0, acc0);
                simdgroup_multiply_accumulate(acc0, mt01, mv1, acc0);
                simdgroup_multiply_accumulate(acc1, mt10, mv0, acc1);
                simdgroup_multiply_accumulate(acc1, mt11, mv1, acc1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (!first_chunk) {
                    simdgroup_float8x8 f0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_float8x8 f1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint k = 0u; k < 128u; k += 8u) {
                        simdgroup_half8x8 mw0, mw1, ms;
                        simdgroup_load(mw0, sm_WQ + 0u * 128u + k, 128u);
                        simdgroup_load(mw1, sm_WQ + 8u * 128u + k, 128u);
                        simdgroup_load(ms, sm_S + j0 * 128u + k, 128u, 0, true);
                        simdgroup_multiply_accumulate(f0, mw0, ms, f0);
                        simdgroup_multiply_accumulate(f1, mw1, ms, f1);
                    }
                    simdgroup_store(acc0, sm_U + 0u * 64u + j0, 64u);
                    simdgroup_store(acc1, sm_U + 8u * 64u + j0, 64u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_store(f0, sm_tmp + simd_id * 64u, 8u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    sm_U[(0u + r0_l) * 64u + j0 + c_l] = half(float(sm_U[(0u + r0_l) * 64u + j0 + c_l]) + sm_tmp[simd_id * 64u + lane]);
                    sm_U[(4u + r0_l) * 64u + j0 + c_l] = half(float(sm_U[(4u + r0_l) * 64u + j0 + c_l]) + sm_tmp[simd_id * 64u + 32u + lane]);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_store(f1, sm_tmp + simd_id * 64u, 8u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    sm_U[(8u + r0_l) * 64u + j0 + c_l] = half(float(sm_U[(8u + r0_l) * 64u + j0 + c_l]) + sm_tmp[simd_id * 64u + lane]);
                    sm_U[(12u + r0_l) * 64u + j0 + c_l] = half(float(sm_U[(12u + r0_l) * 64u + j0 + c_l]) + sm_tmp[simd_id * 64u + 32u + lane]);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    simdgroup_store(acc0, sm_U + 0u * 64u + j0, 64u);
                    simdgroup_store(acc1, sm_U + 8u * 64u + j0, 64u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // 6. Load & L2-normalize Q * qscale -> sm_WQ (half)
        for (uint it = 0u; it < 4u; ++it) {
            uint t = it * 4u + simd_id;
            uint l4 = lane * 4u;
            if (t < c_len) {
                device const float* qkv_b = qkv + size_t(b0 + t) * qkv_stride;
                float4 qr4 = *reinterpret_cast<device const float4*>(qkv_b + kh * 128u + l4);
                float qt = simd_sum(dot(qr4, qr4));
                *reinterpret_cast<threadgroup half4*>(sm_WQ + t * 128u + l4) = half4(qr4 * (rsqrt(qt + p.eps) * p.qscale));
            } else {
                *reinterpret_cast<threadgroup half4*>(sm_WQ + t * 128u + l4) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 7. M[16, 16] = causal_decay(Q @ K^T) -> sm_Ah (half)
        {
            uint r0 = (simd_id >> 1) * 8u;
            uint c0 = (simd_id & 1u) * 8u;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k = 0u; k < 128u; k += 8u) {
                simdgroup_half8x8 mq, mk;
                simdgroup_load(mq, sm_WQ + r0 * 128u + k, 128u);
                simdgroup_load(mk, sm_K + c0 * 128u + k, 128u, 0, true);
                simdgroup_multiply_accumulate(acc, mq, mk, acc);
            }
            simdgroup_store(acc, sm_A + r0 * 16u + c0, 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 2u; ++pass) {
            uint k = tid + pass * 128u;
            uint r = k >> 4;
            uint s = k & 15u;
            sm_Ah[k] = half((r >= s && r < c_len) ? (exp(sm_G[r] - sm_G[s]) * sm_A[k]) : 0.0f);
        }
        if (!first_chunk) {
            for (uint t = 0u; t < c_len; ++t) {
                sm_WQ[t * 128u + tid] = half(float(sm_WQ[t * 128u + tid]) * exp(sm_G[t]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 8. O = (diag(exp(G)) @ Q) @ S^T + M @ U -> write raw FP32 out[b0..b0+c_len-1, h, v_off..v_off+63]
        {
            uint j_base = simd_id * 16u;
            simdgroup_half8x8 ma00, ma01, ma10, ma11;
            simdgroup_load(ma00, sm_Ah + 0u * 16u + 0u, 16u);
            simdgroup_load(ma01, sm_Ah + 0u * 16u + 8u, 16u);
            simdgroup_load(ma10, sm_Ah + 8u * 16u + 0u, 16u);
            simdgroup_load(ma11, sm_Ah + 8u * 16u + 8u, 16u);
            uint r0_l = lane >> 3;
            uint c_l = lane & 7u;
            for (uint tj = 0u; tj < 2u; ++tj) {
                uint j0 = j_base + tj * 8u;
                simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_half8x8 mu0, mu1;
                simdgroup_load(mu0, sm_U + 0u * 64u + j0, 64u);
                simdgroup_load(mu1, sm_U + 8u * 64u + j0, 64u);
                simdgroup_multiply_accumulate(acc0, ma00, mu0, acc0);
                simdgroup_multiply_accumulate(acc0, ma01, mu1, acc0);
                simdgroup_multiply_accumulate(acc1, ma10, mu0, acc1);
                simdgroup_multiply_accumulate(acc1, ma11, mu1, acc1);
                if (!first_chunk) {
                    for (uint k = 0u; k < 128u; k += 8u) {
                        simdgroup_half8x8 mq0, mq1, ms;
                        simdgroup_load(mq0, sm_WQ + 0u * 128u + k, 128u);
                        simdgroup_load(mq1, sm_WQ + 8u * 128u + k, 128u);
                        simdgroup_load(ms, sm_S + j0 * 128u + k, 128u, 0, true);
                        simdgroup_multiply_accumulate(acc0, mq0, ms, acc0);
                        simdgroup_multiply_accumulate(acc1, mq1, ms, acc1);
                    }
                }
                simdgroup_store(acc0, sm_tmp + simd_id * 64u, 8u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (r0_l < c_len) {
                    out[size_t(b0 + r0_l) * out_stride + size_t(h) * 128u + v_off + j0 + c_l] = sm_tmp[simd_id * 64u + lane];
                }
                if (4u + r0_l < c_len) {
                    out[size_t(b0 + 4u + r0_l) * out_stride + size_t(h) * 128u + v_off + j0 + c_l] = sm_tmp[simd_id * 64u + 32u + lane];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_store(acc1, sm_tmp + simd_id * 64u, 8u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (8u + r0_l < c_len) {
                    out[size_t(b0 + 8u + r0_l) * out_stride + size_t(h) * 128u + v_off + j0 + c_l] = sm_tmp[simd_id * 64u + lane];
                }
                if (12u + r0_l < c_len) {
                    out[size_t(b0 + 12u + r0_l) * out_stride + size_t(h) * 128u + v_off + j0 + c_l] = sm_tmp[simd_id * 64u + 32u + lane];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // 9. Update sm_S[64, 128] = exp(G[c_len-1]) * sm_S + U^T @ K_dec (ZERO barriers inside loop!)
        if (!last_chunk || save_st) {
            float g_end = sm_G[c_len - 1u];
            float chunk_decay = exp(g_end);
            for (uint t = 0u; t < c_len; ++t) {
                sm_K[t * 128u + tid] = half(float(sm_K[t * 128u + tid]) * exp(g_end - sm_G[t]));
            }
            if (!first_chunk) {
                for (uint i = tid; i < 64u * 128u; i += 128u) {
                    sm_S[i] = half(float(sm_S[i]) * chunk_decay);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint j_base = simd_id * 16u;
            for (uint tj = 0u; tj < 2u; ++tj) {
                uint j0 = j_base + tj * 8u;
                simdgroup_half8x8 mu0, mu1;
                simdgroup_load(mu0, sm_U + 0u * 64u + j0, 64u, 0, true);
                simdgroup_load(mu1, sm_U + 8u * 64u + j0, 64u, 0, true);
                for (uint i0 = 0u; i0 < 128u; i0 += 8u) {
                    simdgroup_half8x8 mk0, mk1, s_acc;
                    if (first_chunk) {
                        s_acc = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
                    } else {
                        simdgroup_load(s_acc, sm_S + j0 * 128u + i0, 128u);
                    }
                    simdgroup_load(mk0, sm_K + 0u * 128u + i0, 128u);
                    simdgroup_load(mk1, sm_K + 8u * 128u + i0, 128u);
                    simdgroup_multiply_accumulate(s_acc, mu0, mk0, s_acc);
                    simdgroup_multiply_accumulate(s_acc, mu1, mk1, s_acc);
                    simdgroup_store(s_acc, sm_S + j0 * 128u + i0, 128u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (save_st) {
        size_t s_base = (size_t(h) * 128u + v_off) * 128u;
        for (uint i = tid; i < 64u * 128u; i += 128u) {
            s_state[s_base + i] = sm_S[i];
        }
    }
}

struct DexterGdnNormParams {
    uint n_vheads;
    uint B;
    float eps;
    uint z_stride;
    uint z_offset;
    uint _pad;
};

// In-place RMSNorm(out[b, h, 0..127]) * ssm_norm * silu(z[b * z_stride + z_offset + h*128 ..]).
// Dispatch: grid=(n_vheads, B, 1), threads=(32, 1, 1).
kernel void dexter_gdn_norm_silu_f32(
    device float* out            [[buffer(0)]],
    device const float* z        [[buffer(1)]],
    device const float* ssm_norm [[buffer(2)]],
    constant DexterGdnNormParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint b = tgid.y;
    if (h >= p.n_vheads || b >= p.B) return;
    uint l4 = lane * 4u;
    size_t idx = (size_t(b) * size_t(p.n_vheads) + h) * 128u + l4;
    size_t z_idx = size_t(b) * size_t(p.z_stride) + size_t(p.z_offset) + size_t(h) * 128u + l4;
    float4 o4 = *reinterpret_cast<device const float4*>(out + idx);
    float ot = simd_sum(dot(o4, o4));
    float inv = rsqrt(ot * (1.0f / 128.0f) + p.eps);
    float4 norm4 = *reinterpret_cast<device const float4*>(ssm_norm + l4);
    float4 z4 = *reinterpret_cast<device const float4*>(z + z_idx);
    float4 sig4 = 1.0f / (1.0f + exp(-clamp(z4, -20.0f, 20.0f)));
    *reinterpret_cast<device float4*>(out + idx) = (o4 * inv) * norm4 * (z4 * sig4);
}

// RMSNorm(raw_in[b, h, 0..127]) * ssm_norm * silu(z[b * z_stride + z_offset + h*128 ..]) -> FP16 out_h.
// Dispatch: grid=(n_vheads, B, 1), threads=(32, 1, 1).
kernel void dexter_gdn_norm_silu_f16out(
    device const float* raw_in   [[buffer(0)]],
    device const float* z        [[buffer(1)]],
    device const float* ssm_norm [[buffer(2)]],
    device half* out_h           [[buffer(3)]],
    constant DexterGdnNormParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint b = tgid.y;
    if (h >= p.n_vheads || b >= p.B) return;
    uint l4 = lane * 4u;
    size_t idx = (size_t(b) * size_t(p.n_vheads) + h) * 128u + l4;
    size_t z_idx = size_t(b) * size_t(p.z_stride) + size_t(p.z_offset) + size_t(h) * 128u + l4;
    float4 o4 = *reinterpret_cast<device const float4*>(raw_in + idx);
    float ot = simd_sum(dot(o4, o4));
    float inv = rsqrt(ot * (1.0f / 128.0f) + p.eps);
    float4 norm4 = *reinterpret_cast<device const float4*>(ssm_norm + l4);
    float4 z4 = *reinterpret_cast<device const float4*>(z + z_idx);
    float4 sig4 = 1.0f / (1.0f + exp(-clamp(z4, -20.0f, 20.0f)));
    *reinterpret_cast<device half4*>(out_h + idx) = half4((o4 * inv) * norm4 * (z4 * sig4));
}
