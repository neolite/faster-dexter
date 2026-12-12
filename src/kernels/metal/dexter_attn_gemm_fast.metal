// High-throughput optimized kernels for Dexter inference engine
// Note: Concatenated after common.metal and dexter_ops.metal. Do not include #include <metal_stdlib> or redeclare structs/helpers.

// 1. dexter_gemm_f16_h_mma_fast
kernel void dexter_gemm_f16_h_mma_fast(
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
    uint c = (tid & 3u) << 3;  // 0, 8, 16, 24 halfs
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
            for (uint im = 0u; im < 4u; ++im) {
                simdgroup_load(ma[im], sm_w + (sg_m * 32u + im * 8u) * 40u + kk, 40u);
            }
            for (uint jb = 0u; jb < 4u; ++jb) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sm_x + (sg_b * 32u + jb * 8u) * 40u + kk, 40u, 0, true);
                for (uint im = 0u; im < 4u; ++im) {
                    simdgroup_multiply_accumulate(acc[im][jb], ma[im], mb, acc[im][jb]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sg_out = reinterpret_cast<threadgroup float*>(sm_w_raw) + simd_id * 256u;
    uint lane = tid & 31u;
    for (uint im = 0u; im < 4u; ++im) {
        simdgroup_store(acc[im][0], sg_out +   0u, 8u);
        simdgroup_store(acc[im][1], sg_out +  64u, 8u);
        simdgroup_store(acc[im][2], sg_out + 128u, 8u);
        simdgroup_store(acc[im][3], sg_out + 192u, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint idx = lane + pass * 32u;
            uint jb = idx >> 6;
            uint rem = idx & 63u;
            uint lm = rem >> 3;
            uint lb = rem & 7u;
            uint gm = m0 + sg_m * 32u + im * 8u + lm;
            uint gb = b0 + sg_b * 32u + jb * 8u + lb;
            if (gm < p.M && gb < p.B) {
                float v = dexter_apply_epilogue(sg_out[idx], p.epilogue, (p.epilogue & 1u) ? bias[gm] : 0.0f);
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

// 1b. dexter_gemm_f16_h_mma_b32 (32 x 64 tile for B in [16 .. 127]: higher occupancy & deterministic single-encoder)
kernel void dexter_gemm_f16_h_mma_b32(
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
    uint b0 = tgid.x * 32u;
    uint m0 = tgid.y * 64u;
    if (m0 >= p.M || b0 >= p.B) return;

    uint n_blocks = p.K >> 5;
    uint sg_m = simd_id >> 1; // 0..1
    uint sg_b = simd_id & 1u; // 0..1

    threadgroup uint4 sm_w_raw[64 * 5];
    threadgroup uint4 sm_x_raw[32 * 5];
    threadgroup half* sm_w = reinterpret_cast<threadgroup half*>(sm_w_raw);
    threadgroup half* sm_x = reinterpret_cast<threadgroup half*>(sm_x_raw);

    simdgroup_float8x8 acc[4][2];
    for (uint im = 0u; im < 4u; ++im) {
        acc[im][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[im][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint r0 = tid >> 2;        // 0..31
    uint c = (tid & 3u) << 3;  // 0, 8, 16, 24 halfs
    uint g_m0 = m0 + r0;
    uint g_m1 = g_m0 + 32u;
    uint g_b0 = b0 + r0;
    bool w0_v = (g_m0 < p.M);
    bool w1_v = (g_m1 < p.M);
    bool x0_v = (g_b0 < p.B);
    device const half* w_row0 = w0_v ? (W + size_t(g_m0) * size_t(p.K)) : nullptr;
    device const half* w_row1 = w1_v ? (W + size_t(g_m1) * size_t(p.K)) : nullptr;
    device const half* x_row0 = x0_v ? (x + size_t(g_b0) * size_t(p.K)) : nullptr;

    for (uint blk = 0u; blk < n_blocks; ++blk) {
        uint k_base = blk << 5;

        *reinterpret_cast<threadgroup uint4*>(sm_w + (r0 +  0u) * 40u + c) =
            w0_v ? *reinterpret_cast<device const uint4*>(w_row0 + k_base + c) : uint4(0u);
        *reinterpret_cast<threadgroup uint4*>(sm_w + (r0 + 32u) * 40u + c) =
            w1_v ? *reinterpret_cast<device const uint4*>(w_row1 + k_base + c) : uint4(0u);

        *reinterpret_cast<threadgroup uint4*>(sm_x + r0 * 40u + c) =
            x0_v ? *reinterpret_cast<device const uint4*>(x_row0 + k_base + c) : uint4(0u);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 ma[4];
            for (uint im = 0u; im < 4u; ++im) {
                simdgroup_load(ma[im], sm_w + (sg_m * 32u + im * 8u) * 40u + kk, 40u);
            }
            for (uint jb = 0u; jb < 2u; ++jb) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sm_x + (sg_b * 16u + jb * 8u) * 40u + kk, 40u, 0, true);
                for (uint im = 0u; im < 4u; ++im) {
                    simdgroup_multiply_accumulate(acc[im][jb], ma[im], mb, acc[im][jb]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sg_out = reinterpret_cast<threadgroup float*>(sm_w_raw) + simd_id * 128u;
    uint lane = tid & 31u;
    for (uint im = 0u; im < 4u; ++im) {
        simdgroup_store(acc[im][0], sg_out +  0u, 8u);
        simdgroup_store(acc[im][1], sg_out + 64u, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint idx = lane + pass * 32u;
            uint jb = idx >> 6;
            uint rem = idx & 63u;
            uint lm = rem >> 3;
            uint lb = rem & 7u;
            uint gm = m0 + sg_m * 32u + im * 8u + lm;
            uint gb = b0 + sg_b * 16u + jb * 8u + lb;
            if (gm < p.M && gb < p.B) {
                float v = dexter_apply_epilogue(sg_out[idx], p.epilogue, (p.epilogue & 1u) ? bias[gm] : 0.0f);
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


// 2. dexter_vit_attn_fast_f16
kernel void dexter_vit_attn_fast_f16(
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
    uint q0 = tgid.x * 32u;
    uint h = tgid.y;
    if (q0 >= p.N || h >= p.n_heads) return;

    threadgroup uint4 sm_kv_raw[64 * 9]; // 64 * 72 halfs = 9216 B
    threadgroup half* sm_kv = reinterpret_cast<threadgroup half*>(sm_kv_raw);
    threadgroup float sm_s[4 * 256];     // 4096 B
    threadgroup half* sm_p = reinterpret_cast<threadgroup half*>(sm_s); // aliased [32 * 64] halfs = 4096 B
    threadgroup float sm_l[32];          // 128 B
    threadgroup float sm_scale[32];      // 128 B

    uint r = tid >> 2;        // 0..31
    uint c = (tid & 3u) << 4; // 0, 16, 32, 48
    size_t h_base = size_t(h) * size_t(p.N) * 64u;
    uint row_stride = p.n_heads * 64u;
    half hscale_log2 = half(p.scale * 1.4426950408889634f);

    // 1. Load Q[q0..q0+31, 0..63] * scale_log2 into sm_kv in ONE pass
    {
        uint gq = q0 + r;
        threadgroup half* dst = sm_kv + r * 72u + c;
        if (gq < p.N) {
            device const half* qp = Q + h_base + size_t(gq) * 64u + c;
            *reinterpret_cast<threadgroup half4*>(dst +  0u) = *reinterpret_cast<device const half4*>(qp +  0u) * hscale_log2;
            *reinterpret_cast<threadgroup half4*>(dst +  4u) = *reinterpret_cast<device const half4*>(qp +  4u) * hscale_log2;
            *reinterpret_cast<threadgroup half4*>(dst +  8u) = *reinterpret_cast<device const half4*>(qp +  8u) * hscale_log2;
            *reinterpret_cast<threadgroup half4*>(dst + 12u) = *reinterpret_cast<device const half4*>(qp + 12u) * hscale_log2;
        } else {
            *reinterpret_cast<threadgroup uint4*>(dst +  0u) = uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(dst +  8u) = uint4(0u);
        }
    }
    float m_row[8];
    float l_row[8];
    for (uint rr = 0u; rr < 8u; ++rr) {
        m_row[rr] = -1e30f;
        l_row[rr] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 mq[8];
    for (uint kd = 0u; kd < 8u; ++kd) {
        simdgroup_load(mq[kd], sm_kv + (simd_id * 8u) * 72u + kd * 8u, 72u);
    }
    simdgroup_float8x8 mo[8];
    for (uint kd = 0u; kd < 8u; ++kd) {
        mo[kd] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.N; k0 += 64u) {
        // Load 64 x 64 K into sm_kv
        uint gk0 = k0 + r;
        uint gk1 = k0 + 32u + r;
        threadgroup half* dst0 = sm_kv + r * 72u + c;
        threadgroup half* dst1 = sm_kv + (r + 32u) * 72u + c;
        if (gk0 < p.N) {
            device const uint4* kp0 = reinterpret_cast<device const uint4*>(K + h_base + size_t(gk0) * 64u + c);
            *reinterpret_cast<threadgroup uint4*>(dst0 + 0u) = kp0[0];
            *reinterpret_cast<threadgroup uint4*>(dst0 + 8u) = kp0[1];
        } else {
            *reinterpret_cast<threadgroup uint4*>(dst0 + 0u) = uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(dst0 + 8u) = uint4(0u);
        }
        if (gk1 < p.N) {
            device const uint4* kp1 = reinterpret_cast<device const uint4*>(K + h_base + size_t(gk1) * 64u + c);
            *reinterpret_cast<threadgroup uint4*>(dst1 + 0u) = kp1[0];
            *reinterpret_cast<threadgroup uint4*>(dst1 + 8u) = kp1[1];
        } else {
            *reinterpret_cast<threadgroup uint4*>(dst1 + 0u) = uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(dst1 + 8u) = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ms[8];
        for (uint jb = 0u; jb < 8u; ++jb) {
            ms[jb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint kd = 0u; kd < 8u; ++kd) {
            for (uint jb = 0u; jb < 8u; ++jb) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, sm_kv + (jb * 8u) * 72u + kd * 8u, 72u, 0, true);
                simdgroup_multiply_accumulate(ms[jb], mq[kd], mk, ms[jb]);
            }
        }

        threadgroup float* sg_tmp = sm_s + simd_id * 256u;
        uint jb_l = lane >> 3;
        uint col_l = lane & 7u;

        simdgroup_store(ms[0], sg_tmp +   0u, 8u);
        simdgroup_store(ms[1], sg_tmp +  64u, 8u);
        simdgroup_store(ms[2], sg_tmp + 128u, 8u);
        simdgroup_store(ms[3], sg_tmp + 192u, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_lo[8];
        bool k_in_lo = (k0 + lane) < p.N;
        for (uint rr = 0u; rr < 8u; ++rr) {
            s_lo[rr] = k_in_lo ? sg_tmp[jb_l * 64u + rr * 8u + col_l] : -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(ms[4], sg_tmp +   0u, 8u);
        simdgroup_store(ms[5], sg_tmp +  64u, 8u);
        simdgroup_store(ms[6], sg_tmp + 128u, 8u);
        simdgroup_store(ms[7], sg_tmp + 192u, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_hi[8];
        bool k_in_hi = (k0 + 32u + lane) < p.N;
        for (uint rr = 0u; rr < 8u; ++rr) {
            s_hi[rr] = k_in_hi ? sg_tmp[jb_l * 64u + rr * 8u + col_l] : -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half hp_lo[8], hp_hi[8];
        uint sg_need = 0u;
        for (uint rr = 0u; rr < 8u; ++rr) {
            uint row = simd_id * 8u + rr;
            float m_blk = simd_max(max(s_lo[rr], s_hi[rr]));
            float m_old = m_row[rr];
            float m_new = (k0 == 0u) ? m_blk : max(m_old, m_blk);
            float plo = k_in_lo ? fast::exp2(s_lo[rr] - m_new) : 0.0f;
            float phi = k_in_hi ? fast::exp2(s_hi[rr] - m_new) : 0.0f;
            float l_blk = simd_sum(plo + phi);
            float rescale = (k0 == 0u) ? 0.0f : fast::exp2(m_old - m_new);
            m_row[rr] = m_new;
            l_row[rr] = l_row[rr] * rescale + l_blk;
            if (lane == 0u) {
                sm_scale[row] = rescale;
                if (rescale < 0.999999f) sg_need = 1u;
            }
            hp_lo[rr] = half(plo);
            hp_hi[rr] = half(phi);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool tg_need = false;
        if (k0 > 0u) {
            for (uint ri = 0u; ri < 32u; ++ri) {
                if (sm_scale[ri] < 0.999999f) tg_need = true;
            }
        }
        if (tg_need) {
            bool my_need = (simd_broadcast_first(sg_need) != 0u);
            for (uint base = 0u; base < 8u; base += 4u) {
                if (my_need) {
                    simdgroup_store(mo[base + 0u], sg_tmp +   0u, 8u);
                    simdgroup_store(mo[base + 1u], sg_tmp +  64u, 8u);
                    simdgroup_store(mo[base + 2u], sg_tmp + 128u, 8u);
                    simdgroup_store(mo[base + 3u], sg_tmp + 192u, 8u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (my_need) {
                    for (uint pass = 0u; pass < 8u; ++pass) {
                        uint idx = lane + pass * 32u;
                        uint rr = (idx & 63u) >> 3;
                        sg_tmp[idx] *= sm_scale[simd_id * 8u + rr];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (my_need) {
                    simdgroup_load(mo[base + 0u], sg_tmp +   0u, 8u);
                    simdgroup_load(mo[base + 1u], sg_tmp +  64u, 8u);
                    simdgroup_load(mo[base + 2u], sg_tmp + 128u, 8u);
                    simdgroup_load(mo[base + 3u], sg_tmp + 192u, 8u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        for (uint rr = 0u; rr < 8u; ++rr) {
            sm_p[(simd_id * 8u + rr) * 64u + lane] = hp_lo[rr];
            sm_p[(simd_id * 8u + rr) * 64u + 32u + lane] = hp_hi[rr];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load 64 x 64 V into sm_kv
        if (gk0 < p.N) {
            device const uint4* vp0 = reinterpret_cast<device const uint4*>(V + h_base + size_t(gk0) * 64u + c);
            *reinterpret_cast<threadgroup uint4*>(dst0 + 0u) = vp0[0];
            *reinterpret_cast<threadgroup uint4*>(dst0 + 8u) = vp0[1];
        } else {
            *reinterpret_cast<threadgroup uint4*>(dst0 + 0u) = uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(dst0 + 8u) = uint4(0u);
        }
        if (gk1 < p.N) {
            device const uint4* vp1 = reinterpret_cast<device const uint4*>(V + h_base + size_t(gk1) * 64u + c);
            *reinterpret_cast<threadgroup uint4*>(dst1 + 0u) = vp1[0];
            *reinterpret_cast<threadgroup uint4*>(dst1 + 8u) = vp1[1];
        } else {
            *reinterpret_cast<threadgroup uint4*>(dst1 + 0u) = uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(dst1 + 8u) = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint jb = 0u; jb < 8u; ++jb) {
            simdgroup_half8x8 mp;
            simdgroup_load(mp, sm_p + (simd_id * 8u) * 64u + jb * 8u, 64u);
            for (uint kd = 0u; kd < 8u; ++kd) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, sm_kv + (jb * 8u) * 72u + kd * 8u, 72u);
                simdgroup_multiply_accumulate(mo[kd], mp, mv, mo[kd]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue
    if (lane == 0u) {
        for (uint rr = 0u; rr < 8u; ++rr) {
            sm_l[simd_id * 8u + rr] = l_row[rr];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sg_tmp = sm_s + simd_id * 256u;
    for (uint base = 0u; base < 8u; base += 4u) {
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
            if (gq < p.N) {
                float inv_l = 1.0f / sm_l[simd_id * 8u + rr];
                out[size_t(gq) * size_t(row_stride) + h * 64u + (base + blk) * 8u + cc] = half(sg_tmp[idx] * inv_l);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}


// 3. dexter_qk_mrope_f16
kernel void dexter_qk_mrope_f16(
    device const float* q_raw   [[buffer(0)]],
    device const float* k_raw   [[buffer(1)]],
    device const float* v_raw   [[buffer(2)]],
    device const float* q_gamma [[buffer(3)]],
    device const float* k_gamma [[buffer(4)]],
    device const float* cos_tab [[buffer(5)]],
    device const float* sin_tab [[buffer(6)]],
    device half* q_out          [[buffer(7)]],
    device half* k_cache        [[buffer(8)]],
    device half* v_cache        [[buffer(9)]],
    device half* gate_out       [[buffer(10)]],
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
        if (p.has_gate != 0u) gate_out[idx] = half(q_raw[ridx + p.dim]);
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
        q_out[idx] = half(r);
    } else {
        uint kvh = tgid.x - p.n_qheads;
        if (kvh >= p.n_kvheads) return;
        size_t k_off = row_off + size_t(p.n_qheads) * q_stride + size_t(kvh) * p.dim + d;
        size_t v_off = k_off + size_t(p.n_kvheads) * p.dim;
        size_t kv_idx = (size_t(p.kv_offset + b) * p.n_kvheads + kvh) * p.dim + d;
        float x = q_raw[k_off];
        v_cache[kv_idx] = half(q_raw[v_off]);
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
        k_cache[kv_idx] = half(r);
    }
}


// 4. dexter_qsa_attn_fast_f16
kernel void dexter_qsa_attn_fast_f16(
    device const half* Q         [[buffer(0)]],
    device const half* K         [[buffer(1)]],
    device const half* V         [[buffer(2)]],
    device const half* gate      [[buffer(3)]],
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

    threadgroup half sm_q[32 * 72];  // 4608 B
    threadgroup half sm_kv[32 * 72]; // 4608 B
    threadgroup float sm_s[4 * 4 * 64]; // 4096 B
    threadgroup half sm_p[32 * 40];  // 2560 B
    threadgroup float sm_l[32];      // 128 B
    threadgroup float sm_scale[32];  // 128 B
    // Total SRAM = 4608 + 4608 + 4096 + 2560 + 128 + 128 = 16,128 B < 16,384 B

    float m_row[8];
    float l_row[8];
    for (uint rr = 0u; rr < 8u; ++rr) {
        m_row[rr] = -1e30f;
        l_row[rr] = 0.0f;
    }

    simdgroup_float8x8 mo[32];
    for (uint i = 0u; i < 32u; ++i) {
        mo[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint r = tid >> 2;        // 0..31
    uint c = (tid & 3u) << 4; // 0, 16, 32, 48
    uint gq_load = q0 + r;
    bool q_valid = (gq_load < p.B);
    uint total_kv = p.q_offset + p.B;
    uint k_end = min(p.q_offset + q0 + 32u, total_kv);
    half hscale_log2 = half(p.scale * 1.4426950408889634f);

    for (uint k0 = 0u; k0 < k_end; k0 += 32u) {
        uint gk_load = k0 + r;
        bool k_valid = (gk_load < total_kv);

        simdgroup_float8x8 ms[4];
        for (uint jb = 0u; jb < 4u; ++jb) {
            ms[jb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint dc = 0u; dc < 256u; dc += 64u) {
            threadgroup half* dq = sm_q + r * 72u + c;
            if (q_valid) {
                device const half* qp = Q + size_t(gq_load) * size_t(q_stride) + q_hoff + dc + c;
                *reinterpret_cast<threadgroup half4*>(dq +  0u) = *reinterpret_cast<device const half4*>(qp +  0u) * hscale_log2;
                *reinterpret_cast<threadgroup half4*>(dq +  4u) = *reinterpret_cast<device const half4*>(qp +  4u) * hscale_log2;
                *reinterpret_cast<threadgroup half4*>(dq +  8u) = *reinterpret_cast<device const half4*>(qp +  8u) * hscale_log2;
                *reinterpret_cast<threadgroup half4*>(dq + 12u) = *reinterpret_cast<device const half4*>(qp + 12u) * hscale_log2;
            } else {
                *reinterpret_cast<threadgroup half4*>(dq +  0u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(dq +  4u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(dq +  8u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(dq + 12u) = half4(0.0h);
            }
            threadgroup half* dk = sm_kv + r * 72u + c;
            if (k_valid) {
                device const uint4* kp = reinterpret_cast<device const uint4*>(K + size_t(gk_load) * size_t(kv_stride) + kv_hoff + dc + c);
                *reinterpret_cast<threadgroup uint4*>(dk +  0u) = kp[0];
                *reinterpret_cast<threadgroup uint4*>(dk +  8u) = kp[1];
            } else {
                *reinterpret_cast<threadgroup uint4*>(dk +  0u) = uint4(0u);
                *reinterpret_cast<threadgroup uint4*>(dk +  8u) = uint4(0u);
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
            float m_old = m_row[rr];
            float m_new = (k0 == 0u) ? m_blk : max(m_old, m_blk);
            float pv = valid ? fast::exp2(s - m_new) : 0.0f;
            float l_blk = simd_sum(pv);
            float rescale = (k0 == 0u) ? 0.0f : fast::exp2(m_old - m_new);
            m_row[rr] = m_new;
            l_row[rr] = l_row[rr] * rescale + l_blk;
            if (lane == 0u) {
                sm_scale[row] = rescale;
                if (rescale < 0.999999f) sg_need = 1u;
            }
            sm_p[row * 40u + lane] = half(pv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool tg_need = false;
        if (k0 > 0u) {
            for (uint ri = 0u; ri < 32u; ++ri) {
                if (sm_scale[ri] < 0.999999f) tg_need = true;
            }
        }
        if (tg_need) {
            bool my_need = (simd_broadcast_first(sg_need) != 0u);
            threadgroup float* sg_tmp = sm_s + simd_id * 256u;
            for (uint base = 0u; base < 32u; base += 4u) {
                if (my_need) {
                    simdgroup_store(mo[base + 0u], sg_tmp +   0u, 8u);
                    simdgroup_store(mo[base + 1u], sg_tmp +  64u, 8u);
                    simdgroup_store(mo[base + 2u], sg_tmp + 128u, 8u);
                    simdgroup_store(mo[base + 3u], sg_tmp + 192u, 8u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (my_need) {
                    for (uint pass = 0u; pass < 8u; ++pass) {
                        uint idx = lane + pass * 32u;
                        uint rr = (idx & 63u) >> 3;
                        sg_tmp[idx] *= sm_scale[simd_id * 8u + rr];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (my_need) {
                    simdgroup_load(mo[base + 0u], sg_tmp +   0u, 8u);
                    simdgroup_load(mo[base + 1u], sg_tmp +  64u, 8u);
                    simdgroup_load(mo[base + 2u], sg_tmp + 128u, 8u);
                    simdgroup_load(mo[base + 3u], sg_tmp + 192u, 8u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ci = 0u; ci < 4u; ++ci) {
            uint dc = ci * 64u;
            threadgroup half* dv = sm_kv + r * 72u + c;
            if (k_valid) {
                device const uint4* vp = reinterpret_cast<device const uint4*>(V + size_t(gk_load) * size_t(kv_stride) + kv_hoff + dc + c);
                *reinterpret_cast<threadgroup uint4*>(dv +  0u) = vp[0];
                *reinterpret_cast<threadgroup uint4*>(dv +  8u) = vp[1];
            } else {
                *reinterpret_cast<threadgroup uint4*>(dv +  0u) = uint4(0u);
                *reinterpret_cast<threadgroup uint4*>(dv +  8u) = uint4(0u);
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

    if (lane == 0u) {
        for (uint rr = 0u; rr < 8u; ++rr) {
            sm_l[simd_id * 8u + rr] = l_row[rr];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
                    float gv = float(gate[out_idx]);
                    float sig = (gv >= 0.0f) ? (1.0f / (1.0f + exp(-gv))) : (exp(gv) / (1.0f + exp(gv)));
                    val *= sig;
                }
                out[out_idx] = half(val);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 5. Post-MPS in-place bias + optional GELU (tanh or erf) epilogue for FP32 or FP16 result buffers.
// Note: when (epilogue & 2u) != 0 (residual add into y_f32), MPS already ran with beta=1.0,
// so y_f32 already contains y_old + matmul and we only add bias (no GELU is ever combined with residual add).
kernel void dexter_mps_epilogue_inplace(
    device float* y_f32          [[buffer(0)]],
    device half* y_f16           [[buffer(1)]],
    device const float* bias     [[buffer(2)]],
    constant DexterGemmParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.B * p.M;
    if (gid >= total) return;
    uint gm = gid % p.M;
    float b = (p.epilogue & 1u) ? bias[gm] : 0.0f;
    if (p.epilogue & 16u) {
        float v = dexter_apply_epilogue(float(y_f16[gid]), p.epilogue, b);
        y_f16[gid] = half(v);
    } else {
        float v = dexter_apply_epilogue(y_f32[gid], p.epilogue, b);
        y_f32[gid] = v;
    }
}
