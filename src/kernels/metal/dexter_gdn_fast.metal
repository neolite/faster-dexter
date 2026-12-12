struct DexterGdnFastParams {
    uint n_kheads;
    uint n_vheads;
    uint dim;
    uint B;
    float eps;
    float qscale;
    uint ba_stride;
    uint ba_offset;
    uint state_flags; // bit0: load s_state, bit1: save s_state
    uint n_chunks;
    uint save_mid_chunks; // 0 = disabled; else save s_state_mid after chunk (save_mid_chunks - 1)
};

kernel void dexter_gdn_wy_prep_f32(
    device const float* qkv      [[buffer(0)]],
    device const float* ba       [[buffer(1)]],
    device const float* dt_bias  [[buffer(2)]],
    device const float* ssm_a    [[buffer(3)]],
    device half* wy_w            [[buffer(4)]],
    device half* wy_u0           [[buffer(5)]],
    device half* wy_qdec         [[buffer(6)]],
    device half* wy_kdec         [[buffer(7)]],
    device half* wy_m            [[buffer(8)]],
    device float* wy_decay       [[buffer(9)]],
    constant DexterGdnFastParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint chunk_idx = tgid.y;
    if (h >= p.n_vheads || chunk_idx >= p.n_chunks || tid >= 128u || p.dim != 128u) return;

    uint kh = h % p.n_kheads;
    uint b0 = chunk_idx * 16u;
    uint c_len = min(16u, p.B - b0);
    bool first_chunk = (chunk_idx == 0u) && ((p.state_flags & 1u) == 0u);

    size_t qkv_stride = size_t(2u * p.n_kheads + p.n_vheads) * 128u;
    size_t chunk_off = (size_t(h) * size_t(p.n_chunks) + size_t(chunk_idx)) * 2048u;
    size_t m_off = (size_t(h) * size_t(p.n_chunks) + size_t(chunk_idx)) * 256u;

    float h_dt_bias = dt_bias[h];
    float h_ssm_a = ssm_a[h];

    threadgroup half sm_K[16 * 128];   // 4 KB
    threadgroup half sm_V[16 * 128];   // 4 KB (reused as sm_Q)
    threadgroup float sm_A[16 * 16];   // 1 KB
    threadgroup float sm_tmp[16 * 16]; // 1 KB
    threadgroup half sm_Ah[16 * 16];   // 0.5 KB
    threadgroup float sm_beta[16];
    threadgroup float sm_g[16];
    threadgroup float sm_G[16];

    // 1. Load & L2-normalize K -> sm_K, load V -> sm_V
    for (uint it = 0u; it < 4u; ++it) {
        uint t = it * 4u + simd_id;
        uint l4 = lane * 4u;
        if (t < c_len) {
            device const float* qkv_b = qkv + size_t(b0 + t) * qkv_stride;
            float4 kr4 = *reinterpret_cast<device const float4*>(qkv_b + (p.n_kheads + kh) * 128u + l4);
            float kt = simd_sum(dot(kr4, kr4));
            float4 kn4 = kr4 * rsqrt(kt + p.eps);
            *reinterpret_cast<threadgroup half4*>(sm_K + t * 128u + l4) = half4(kn4);

            float4 vv4 = *reinterpret_cast<device const float4*>(qkv_b + (2u * p.n_kheads + h) * 128u + l4);
            *reinterpret_cast<threadgroup half4*>(sm_V + t * 128u + l4) = half4(vv4);
        } else {
            *reinterpret_cast<threadgroup half4*>(sm_K + t * 128u + l4) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sm_V + t * 128u + l4) = half4(0.0h);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. A[16, 16] = K @ K^T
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

    // Invert T = (I + A)^{-1} in FP32 into sm_tmp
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

    // If !first_chunk: compute -W[16, 128] and store to wy_w + chunk_off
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
            simdgroup_store(acc, wy_w + chunk_off + r0 * 128u + j0, 128u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Compute U0[16, 128] = half(t_rs * sm_beta[s]) @ sm_V (4 simdgroups handle 32 V-cols each: j_base = simd_id * 32u)
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint k = tid + pass * 128u;
        uint r = k >> 4;
        uint s = k & 15u;
        float t_rs = (s <= r && r < c_len) ? sm_tmp[k] : 0.0f;
        sm_Ah[k] = half(t_rs * sm_beta[s]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        uint j_base = simd_id * 32u;
        simdgroup_half8x8 mt00, mt01, mt10, mt11;
        simdgroup_load(mt00, sm_Ah + 0u * 16u + 0u, 16u);
        simdgroup_load(mt01, sm_Ah + 0u * 16u + 8u, 16u);
        simdgroup_load(mt10, sm_Ah + 8u * 16u + 0u, 16u);
        simdgroup_load(mt11, sm_Ah + 8u * 16u + 8u, 16u);

        for (uint tj = 0u; tj < 4u; ++tj) {
            uint j0 = j_base + tj * 8u;
            simdgroup_half8x8 mv0, mv1;
            simdgroup_half8x8 acc0 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
            simdgroup_half8x8 acc1 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
            simdgroup_load(mv0, sm_V + 0u * 128u + j0, 128u);
            simdgroup_load(mv1, sm_V + 8u * 128u + j0, 128u);
            simdgroup_multiply_accumulate(acc0, mt00, mv0, acc0);
            simdgroup_multiply_accumulate(acc0, mt01, mv1, acc0);
            simdgroup_multiply_accumulate(acc1, mt10, mv0, acc1);
            simdgroup_multiply_accumulate(acc1, mt11, mv1, acc1);
            simdgroup_store(acc0, wy_u0 + chunk_off + 0u * 128u + j0, 128u);
            simdgroup_store(acc1, wy_u0 + chunk_off + 8u * 128u + j0, 128u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load & L2-normalize Q * p.qscale into sm_V (reused as sm_Q)
    for (uint it = 0u; it < 4u; ++it) {
        uint t = it * 4u + simd_id;
        uint l4 = lane * 4u;
        if (t < c_len) {
            device const float* qkv_b = qkv + size_t(b0 + t) * qkv_stride;
            float4 qr4 = *reinterpret_cast<device const float4*>(qkv_b + kh * 128u + l4);
            float qt = simd_sum(dot(qr4, qr4));
            *reinterpret_cast<threadgroup half4*>(sm_V + t * 128u + l4) = half4(qr4 * (rsqrt(qt + p.eps) * p.qscale));
        } else {
            *reinterpret_cast<threadgroup half4*>(sm_V + t * 128u + l4) = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // M[16, 16] = half((r >= s && r < c_len) ? exp(sm_G[r] - sm_G[s]) * (sm_Q @ sm_K^T)[r, s] : 0.0f) -> wy_m + m_off
    {
        uint r0 = (simd_id >> 1) * 8u;
        uint c0 = (simd_id & 1u) * 8u;
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k = 0u; k < 128u; k += 8u) {
            simdgroup_half8x8 mq, mk;
            simdgroup_load(mq, sm_V + r0 * 128u + k, 128u);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Write M[16, 16] to device wy_m + m_off
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint k = tid + pass * 128u;
        wy_m[m_off + k] = sm_Ah[k];
    }

    float g_end = sm_G[c_len - 1u];
    if (tid == 0u) {
        wy_decay[size_t(h) * p.n_chunks + chunk_idx] = exp(g_end);
    }
    for (uint it = 0u; it < 4u; ++it) {
        uint t = it * 4u + simd_id;
        uint l4 = lane * 4u;
        if (t < c_len) {
            float ek = exp(g_end - sm_G[t]);
            half4 kh4 = half4(float4(*reinterpret_cast<threadgroup const half4*>(sm_K + t * 128u + l4)) * ek);
            *reinterpret_cast<device half4*>(wy_kdec + chunk_off + t * 128u + l4) = kh4;
            if (!first_chunk) {
                float eg = exp(sm_G[t]);
                half4 qh4 = half4(float4(*reinterpret_cast<threadgroup const half4*>(sm_V + t * 128u + l4)) * eg);
                *reinterpret_cast<device half4*>(wy_qdec + chunk_off + t * 128u + l4) = qh4;
            }
        } else {
            *reinterpret_cast<device half4*>(wy_kdec + chunk_off + t * 128u + l4) = half4(0.0h);
            if (!first_chunk) {
                *reinterpret_cast<device half4*>(wy_qdec + chunk_off + t * 128u + l4) = half4(0.0h);
            }
        }
    }
}

kernel void dexter_gdn_state_scan_f32(
    device const half* wy_w       [[buffer(0)]],
    device const half* wy_u0      [[buffer(1)]],
    device const half* wy_qdec    [[buffer(2)]],
    device const half* wy_kdec    [[buffer(3)]],
    device const half* wy_m       [[buffer(4)]],
    device const float* wy_decay  [[buffer(5)]],
    device float* out             [[buffer(6)]],
    device half* s_state          [[buffer(7)]],
    device half* s_state_mid      [[buffer(8)]],
    constant DexterGdnFastParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint v_stripe = tgid.y;
    if (h >= p.n_vheads || v_stripe >= 4u || tid >= 128u || p.dim != 128u) return;

    uint v_off = v_stripe * 32u;
    bool has_init = (p.state_flags & 1u) != 0u;
    bool save_st = (p.state_flags & 2u) != 0u;

    threadgroup half sm_S[32 * 128];   // 8192 B
    threadgroup half sm_U[16 * 32];    // 1024 B
    threadgroup half sm_M[16 * 16];    // 512 B
    threadgroup float sm_tmp[4 * 64];  // 1024 B

    size_t s_base = (size_t(h) * 128u + v_off) * 128u;
    if (has_init) {
        for (uint i = tid; i < 512u; i += 128u) {
            reinterpret_cast<threadgroup uint4*>(sm_S)[i] = reinterpret_cast<device const uint4*>(s_state + s_base)[i];
        }
    } else {
        for (uint i = tid; i < 512u; i += 128u) {
            reinterpret_cast<threadgroup uint4*>(sm_S)[i] = uint4(0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint j0 = simd_id * 8u; // each simdgroup (0..3) owns one 8-column slice

    for (uint chunk_idx = 0u; chunk_idx < p.n_chunks; ++chunk_idx) {
        uint b0 = chunk_idx * 16u;
        uint c_len = min(16u, p.B - b0);
        bool first_chunk = (chunk_idx == 0u) && !has_init;
        bool last_chunk = (chunk_idx + 1u >= p.n_chunks);

        size_t chunk_off = (size_t(h) * size_t(p.n_chunks) + size_t(chunk_idx)) * 2048u;
        size_t m_off = (size_t(h) * size_t(p.n_chunks) + size_t(chunk_idx)) * 256u;

        if (tid < 64u) {
            uint t = tid >> 2;
            uint ju = (tid & 3u) << 3;
            *reinterpret_cast<threadgroup uint4*>(sm_U + t * 32u + ju) =
                *reinterpret_cast<device const uint4*>(wy_u0 + chunk_off + t * 128u + v_off + ju);
        }
        if (tid < 32u) {
            reinterpret_cast<threadgroup uint4*>(sm_M)[tid] = reinterpret_cast<device const uint4*>(wy_m + m_off)[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 1 of 2

        if (!first_chunk) {
            simdgroup_float8x8 f0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 f1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            device const half* w_ptr = wy_w + chunk_off;
            for (uint k = 0u; k < 128u; k += 8u) {
                simdgroup_half8x8 mw0, mw1, ms;
                simdgroup_load(mw0, w_ptr + 0u * 128u + k, 128u);
                simdgroup_load(mw1, w_ptr + 8u * 128u + k, 128u);
                simdgroup_load(ms, sm_S + j0 * 128u + k, 128u, 0, true);
                simdgroup_multiply_accumulate(f0, mw0, ms, f0);
                simdgroup_multiply_accumulate(f1, mw1, ms, f1);
            }
            simdgroup_store(f0, sm_tmp + simd_id * 64u, 8u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint r0_l = lane >> 3;
            uint c_l = lane & 7u;
            sm_U[(0u + r0_l) * 32u + j0 + c_l] = half(float(sm_U[(0u + r0_l) * 32u + j0 + c_l]) + sm_tmp[simd_id * 64u + lane]);
            sm_U[(4u + r0_l) * 32u + j0 + c_l] = half(float(sm_U[(4u + r0_l) * 32u + j0 + c_l]) + sm_tmp[simd_id * 64u + 32u + lane]);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_store(f1, sm_tmp + simd_id * 64u, 8u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sm_U[(8u + r0_l) * 32u + j0 + c_l] = half(float(sm_U[(8u + r0_l) * 32u + j0 + c_l]) + sm_tmp[simd_id * 64u + lane]);
            sm_U[(12u + r0_l) * 32u + j0 + c_l] = half(float(sm_U[(12u + r0_l) * 32u + j0 + c_l]) + sm_tmp[simd_id * 64u + 32u + lane]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Output O
        simdgroup_half8x8 ma00, ma01, ma10, ma11;
        simdgroup_load(ma00, sm_M + 0u * 16u + 0u, 16u);
        simdgroup_load(ma01, sm_M + 0u * 16u + 8u, 16u);
        simdgroup_load(ma10, sm_M + 8u * 16u + 0u, 16u);
        simdgroup_load(ma11, sm_M + 8u * 16u + 8u, 16u);

        simdgroup_half8x8 mu0, mu1;
        simdgroup_load(mu0, sm_U + 0u * 32u + j0, 32u);
        simdgroup_load(mu1, sm_U + 8u * 32u + j0, 32u);

        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_multiply_accumulate(acc0, ma00, mu0, acc0);
        simdgroup_multiply_accumulate(acc0, ma01, mu1, acc0);
        simdgroup_multiply_accumulate(acc1, ma10, mu0, acc1);
        simdgroup_multiply_accumulate(acc1, ma11, mu1, acc1);

        if (!first_chunk) {
            device const half* q_ptr = wy_qdec + chunk_off;
            for (uint k = 0u; k < 128u; k += 8u) {
                simdgroup_half8x8 mq0, mq1, ms;
                simdgroup_load(mq0, q_ptr + 0u * 128u + k, 128u);
                simdgroup_load(mq1, q_ptr + 8u * 128u + k, 128u);
                simdgroup_load(ms, sm_S + j0 * 128u + k, 128u, 0, true);
                simdgroup_multiply_accumulate(acc0, mq0, ms, acc0);
                simdgroup_multiply_accumulate(acc1, mq1, ms, acc1);
            }
        }

        simdgroup_store(acc0, sm_tmp + simd_id * 64u, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r0_l = lane >> 3;
        uint c_l = lane & 7u;
        size_t out_stride = size_t(p.n_vheads) * 128u;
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

        // State update if (!last_chunk || save_st || save_mid)
        bool save_mid = (p.save_mid_chunks > 0u) && (chunk_idx + 1u == p.save_mid_chunks);
        if (!last_chunk || save_st || save_mid) {
            if (!first_chunk) {
                float decay_val = wy_decay[size_t(h) * p.n_chunks + chunk_idx];
                threadgroup half* my_S = sm_S + j0 * 128u;
                for (uint idx = lane * 4u; idx < 8u * 128u; idx += 128u) {
                    float4 sv = float4(*reinterpret_cast<threadgroup const half4*>(my_S + idx));
                    *reinterpret_cast<threadgroup half4*>(my_S + idx) = half4(sv * decay_val);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            device const half* k_ptr = wy_kdec + chunk_off;
            simdgroup_half8x8 mu0, mu1;
            simdgroup_load(mu0, sm_U + 0u * 32u + j0, 32u, 0, true);
            simdgroup_load(mu1, sm_U + 8u * 32u + j0, 32u, 0, true);

            for (uint i0 = 0u; i0 < 128u; i0 += 8u) {
                simdgroup_half8x8 s_cur;
                if (first_chunk) {
                    s_cur = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
                } else {
                    simdgroup_load(s_cur, sm_S + j0 * 128u + i0, 128u);
                }
                simdgroup_half8x8 mk0, mk1;
                simdgroup_load(mk0, k_ptr + 0u * 128u + i0, 128u);
                simdgroup_load(mk1, k_ptr + 8u * 128u + i0, 128u);
                simdgroup_multiply_accumulate(s_cur, mu0, mk0, s_cur);
                simdgroup_multiply_accumulate(s_cur, mu1, mk1, s_cur);
                simdgroup_store(s_cur, sm_S + j0 * 128u + i0, 128u);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 2 of 2
        if (save_mid) {
            for (uint i = tid; i < 512u; i += 128u) {
                reinterpret_cast<device uint4*>(s_state_mid + s_base)[i] = reinterpret_cast<threadgroup const uint4*>(sm_S)[i];
            }
        }
    }

    if (save_st) {
        for (uint i = tid; i < 512u; i += 128u) {
            reinterpret_cast<device uint4*>(s_state + s_base)[i] = reinterpret_cast<threadgroup const uint4*>(sm_S)[i];
        }
    }
}
