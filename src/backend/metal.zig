//! Metal compute backend FFI declarations for faster-dexter.

const std = @import("std");

pub const MetalCompute = opaque {};
pub const MetalBuf = opaque {};
pub const MetalCmd = opaque {};

pub const MetalComputeInfo = extern struct {
    recommended_max_working_set: u64,
    max_budget_bytes: u64,
    has_residency_sets: u32,
    device_name: [128]u8,
};

pub const METAL_KERNELS_SRC = @embedFile("../metal_kernels.gen.metal");

pub extern "c" fn mc_now_ms() f64;
pub extern "c" fn mc_device_wired_max() u64;
pub extern "c" fn mc_create_from_source(src: [*]const u8, len: usize, max_budget: u64, out_info: ?*MetalComputeInfo) ?*MetalCompute;
pub extern "c" fn mc_destroy(mc: *MetalCompute) void;
pub extern "c" fn mc_alloc_buf(mc: *MetalCompute, size: usize, tag: [*:0]const u8) ?*MetalBuf;
pub extern "c" fn mc_free_buf(mc: *MetalCompute, buf: *MetalBuf) void;
pub extern "c" fn mc_buf_ptr(buf: *MetalBuf) [*]u8;
pub extern "c" fn mc_wired_allocated(mc: *MetalCompute) u64;
pub extern "c" fn mc_cmd_begin(mc: *MetalCompute) ?*MetalCmd;
pub extern "c" fn mc_cmd_commit_and_wait(cmd: *MetalCmd, out_err: ?*c_int) f64;
pub extern "c" fn mc_set_dexter_gemm_mode(mc: *MetalCompute, mode: c_int) void;
pub extern "c" fn mc_get_dexter_gemm_mode(mc: *MetalCompute) c_int;

pub extern "c" fn mc_cmd_copy_f32(cmd: *MetalCmd, src: *MetalBuf, src_off: usize, dst: *MetalBuf, dst_off: usize, N: u32) void;
pub extern "c" fn mc_cmd_rmsnorm_b(cmd: *MetalCmd, x: *MetalBuf, x_off: usize, w: ?*MetalBuf, out: *MetalBuf, out_off: usize, N: u32, eps: f32, has_weight: u32, B: u32) void;
pub extern "c" fn mc_cmd_vit_attn(cmd: *MetalCmd, q: *MetalBuf, k: *MetalBuf, v: *MetalBuf, out: *MetalBuf, N: u32, n_heads: u32, head_dim: u32) void;
pub extern "c" fn mc_cmd_qsa_attn(cmd: *MetalCmd, q: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, pos: *MetalBuf, out: *MetalBuf, gate: ?*MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, max_ctx: u32, scale: f32, has_gate: u32) void;

pub extern "c" fn mc_cmd_dexter_vit_add_pos(cmd: *MetalCmd, hidden: *MetalBuf, bias: *MetalBuf, pos_table: *MetalBuf, indices: *MetalBuf, weights: *MetalBuf, N: u32, D: u32) void;
pub extern "c" fn mc_cmd_dexter_vit_layernorm_h(cmd: *MetalCmd, x: *MetalBuf, w: *MetalBuf, b: *MetalBuf, out_h: *MetalBuf, N: u32, D: u32, eps: f32) void;
pub extern "c" fn mc_cmd_dexter_rmsnorm_h_off(cmd: *MetalCmd, x: *MetalBuf, x_off: usize, w: *MetalBuf, out_h: *MetalBuf, out_off: usize, B: u32, D: u32, eps: f32) void;
pub extern "c" fn mc_cmd_dexter_rmsnorm_h(cmd: *MetalCmd, x: *MetalBuf, w: *MetalBuf, out_h: *MetalBuf, B: u32, D: u32, eps: f32) void;
pub extern "c" fn mc_cmd_dexter_vit_qkv_rope(cmd: *MetalCmd, qkv_raw: *MetalBuf, qkv_bias: *MetalBuf, cos_tab: *MetalBuf, sin_tab: *MetalBuf, q_out: *MetalBuf, k_out: *MetalBuf, v_out: *MetalBuf, N: u32, n_heads: u32, head_dim: u32) void;
pub extern "c" fn mc_cmd_dexter_vit_qkv_rope_h(cmd: *MetalCmd, qkv_raw: *MetalBuf, qkv_bias: *MetalBuf, cos_tab: *MetalBuf, sin_tab: *MetalBuf, q_out: *MetalBuf, k_out: *MetalBuf, v_out: *MetalBuf, N: u32, n_heads: u32, head_dim: u32) void;
pub extern "c" fn mc_cmd_dexter_qk_mrope(cmd: *MetalCmd, q_raw: *MetalBuf, k_raw: *MetalBuf, v_raw: *MetalBuf, q_gamma: *MetalBuf, k_gamma: *MetalBuf, cos_tab: *MetalBuf, sin_tab: *MetalBuf, q_out: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, gate_out: ?*MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, rotary_dim: u32, eps: f32, has_gate: u32, kv_offset: u32) void;
pub extern "c" fn mc_cmd_dexter_qk_mrope_h(cmd: *MetalCmd, q_raw: *MetalBuf, k_raw: *MetalBuf, v_raw: *MetalBuf, q_gamma: *MetalBuf, k_gamma: *MetalBuf, cos_tab: *MetalBuf, sin_tab: *MetalBuf, q_out: *MetalBuf, k_cache: *MetalBuf, v_cache: *MetalBuf, gate_out: ?*MetalBuf, n_qheads: u32, n_kvheads: u32, dim: u32, B: u32, rotary_dim: u32, eps: f32, has_gate: u32, kv_offset: u32) void;
pub extern "c" fn mc_cmd_dexter_gdn_conv_silu(cmd: *MetalCmd, qkv: *MetalBuf, w: *MetalBuf, out: *MetalBuf, C: u32, B: u32, in_stride: u32, conv_state: ?*MetalBuf, state_flags: u32, conv_state_mid: ?*MetalBuf, save_mid_len: u32) void;
pub extern "c" fn mc_cmd_dexter_gdn_prefill_fast(cmd: *MetalCmd, qkv: *MetalBuf, z: *MetalBuf, ba: *MetalBuf, dt_bias: *MetalBuf, ssm_a: *MetalBuf, ssm_norm: *MetalBuf, out_f32: *MetalBuf, out_h: *MetalBuf, wy_w: *MetalBuf, wy_u0: *MetalBuf, wy_qdec: *MetalBuf, wy_kdec: *MetalBuf, wy_m: *MetalBuf, wy_decay: *MetalBuf, n_kheads: u32, n_vheads: u32, dim: u32, B: u32, eps: f32, qscale: f32, z_stride: u32, z_offset: u32, ba_stride: u32, ba_offset: u32, s_state: ?*MetalBuf, state_flags: u32, s_state_mid: ?*MetalBuf, save_mid_chunks: u32) void;
pub extern "c" fn mc_cmd_dexter_gemm_f16_ex(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, x_off: usize, y: *MetalBuf, y_off: usize, bias: ?*MetalBuf, M: u32, K: u32, B: u32, epilogue: u32) void;
pub extern "c" fn mc_cmd_dexter_gemm_f16_b(cmd: *MetalCmd, W: *MetalBuf, x: *MetalBuf, x_off: usize, y: *MetalBuf, y_off: usize, M: u32, K: u32, B: u32) void;
pub extern "c" fn mc_cmd_dexter_gemm_f16_h_ex(cmd: *MetalCmd, W: *MetalBuf, x_h: *MetalBuf, x_off: usize, y_f32: ?*MetalBuf, y_off: usize, bias: ?*MetalBuf, y_f16: ?*MetalBuf, M: u32, K: u32, B: u32, epilogue: u32) void;
pub extern "c" fn mc_cmd_dexter_vit_attn(cmd: *MetalCmd, Q: *MetalBuf, K: *MetalBuf, V: *MetalBuf, out: *MetalBuf, N: u32, n_heads: u32, head_dim: u32) void;
pub extern "c" fn mc_cmd_dexter_qsa_attn_fast_off(cmd: *MetalCmd, Q: *MetalBuf, q_byte_off: usize, K: *MetalBuf, V: *MetalBuf, gate: ?*MetalBuf, gate_byte_off: usize, out: *MetalBuf, out_byte_off: usize, B: u32, n_qheads: u32, n_kvheads: u32, dim: u32, scale: f32, has_gate: u32, q_offset: u32) void;
pub extern "c" fn mc_cmd_dexter_qsa_attn_fast(cmd: *MetalCmd, Q: *MetalBuf, K: *MetalBuf, V: *MetalBuf, gate: ?*MetalBuf, out: *MetalBuf, B: u32, n_qheads: u32, n_kvheads: u32, dim: u32, scale: f32, has_gate: u32, q_offset: u32) void;
pub extern "c" fn mc_cmd_dexter_swiglu_split_h_off(cmd: *MetalCmd, gu: *MetalBuf, gu_off: usize, out_h: *MetalBuf, out_off: usize, B: u32, inter: u32) void;
pub extern "c" fn mc_cmd_dexter_swiglu_split_h(cmd: *MetalCmd, gu: *MetalBuf, out_h: *MetalBuf, B: u32, inter: u32) void;
pub extern "c" fn mc_cmd_dexter_pointer_queries(cmd: *MetalCmd, hidden: *MetalBuf, query_w: *MetalBuf, query_b: *MetalBuf, prompt_w: *MetalBuf, prompt_b: *MetalBuf, queries_out: *MetalBuf, seq_len: u32, prompt_len: u32, D: u32, act_cnt: u32, H_p: u32, eps: f32) void;
pub extern "c" fn mc_cmd_dexter_pointer_prep_keys(cmd: *MetalCmd, hidden: *MetalBuf, img_pos: *MetalBuf, out: *MetalBuf, seq_len: u32, D: u32, K_pad: u32, eps: f32) void;
pub extern "c" fn mc_cmd_dexter_pointer_lse(cmd: *MetalCmd, keys: *MetalBuf, queries: *MetalBuf, scores_out: *MetalBuf, seq_len: u32, n_queries: u32, H_p: u32, inv_sqrt_hp: f32) void;
