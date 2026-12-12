#ifndef FASTER_DEXTER_METAL_COMPUTE_H
#define FASTER_DEXTER_METAL_COMPUTE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MetalCompute MetalCompute;
typedef struct MetalBuf MetalBuf;
typedef struct MetalCmd MetalCmd;

typedef struct {
    uint64_t recommended_max_working_set;
    uint64_t max_budget_bytes;
    uint32_t has_residency_sets;
    char device_name[128];
} MetalComputeInfo;

double mc_now_ms(void);
uint64_t mc_device_wired_max(void);

MetalCompute* mc_create_from_source(const char* metal_source_utf8, size_t source_len, uint64_t max_budget_bytes, MetalComputeInfo* out_info);
void mc_destroy(MetalCompute* mc);

MetalBuf* mc_alloc_buf(MetalCompute* mc, size_t size_bytes, const char* tag);
void mc_free_buf(MetalCompute* mc, MetalBuf* buf);
void* mc_buf_ptr(MetalBuf* buf);
uint64_t mc_wired_allocated(MetalCompute* mc);

MetalCmd* mc_cmd_begin(MetalCompute* mc);
double mc_cmd_commit_and_wait(MetalCmd* cmd, int* out_err);

void mc_set_dexter_gemm_mode(MetalCompute* mc, int mode);
int mc_get_dexter_gemm_mode(MetalCompute* mc);

void mc_cmd_copy_f32(MetalCmd* cmd, MetalBuf* src, size_t src_off, MetalBuf* dst, size_t dst_off, uint32_t N);
void mc_cmd_rmsnorm_b(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* w, MetalBuf* out, size_t out_off, uint32_t N, float eps, uint32_t has_weight, uint32_t B);
void mc_cmd_vit_attn(MetalCmd* cmd, MetalBuf* q, MetalBuf* k, MetalBuf* v, MetalBuf* out, uint32_t N, uint32_t n_heads, uint32_t head_dim);
void mc_cmd_qsa_attn(MetalCmd* cmd, MetalBuf* q, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* pos, MetalBuf* out, MetalBuf* gate, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t max_ctx, float scale, uint32_t has_gate);

void mc_cmd_dexter_vit_add_pos(MetalCmd* cmd, MetalBuf* hidden, MetalBuf* bias, MetalBuf* pos_table, MetalBuf* indices, MetalBuf* weights, uint32_t N, uint32_t D);
void mc_cmd_dexter_vit_layernorm_h(MetalCmd* cmd, MetalBuf* x, MetalBuf* w, MetalBuf* b, MetalBuf* out_h, uint32_t N, uint32_t D, float eps);
void mc_cmd_dexter_rmsnorm_h_off(MetalCmd* cmd, MetalBuf* x, size_t x_off, MetalBuf* w, MetalBuf* out_h, size_t out_off, uint32_t B, uint32_t D, float eps);
void mc_cmd_dexter_rmsnorm_h(MetalCmd* cmd, MetalBuf* x, MetalBuf* w, MetalBuf* out_h, uint32_t B, uint32_t D, float eps);
void mc_cmd_dexter_vit_qkv_rope(MetalCmd* cmd, MetalBuf* qkv_raw, MetalBuf* qkv_bias, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_out, MetalBuf* v_out, uint32_t N, uint32_t n_heads, uint32_t head_dim);
void mc_cmd_dexter_vit_qkv_rope_h(MetalCmd* cmd, MetalBuf* qkv_raw, MetalBuf* qkv_bias, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_out, MetalBuf* v_out, uint32_t N, uint32_t n_heads, uint32_t head_dim);
void mc_cmd_dexter_qk_mrope(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* gate_out, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rotary_dim, float eps, uint32_t has_gate, uint32_t kv_offset);
void mc_cmd_dexter_qk_mrope_h(MetalCmd* cmd, MetalBuf* q_raw, MetalBuf* k_raw, MetalBuf* v_raw, MetalBuf* q_gamma, MetalBuf* k_gamma, MetalBuf* cos_tab, MetalBuf* sin_tab, MetalBuf* q_out, MetalBuf* k_cache, MetalBuf* v_cache, MetalBuf* gate_out, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, uint32_t B, uint32_t rotary_dim, float eps, uint32_t has_gate, uint32_t kv_offset);
void mc_cmd_dexter_gdn_conv_silu(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* w, MetalBuf* out, uint32_t C, uint32_t B, uint32_t in_stride, MetalBuf* conv_state, uint32_t state_flags, MetalBuf* conv_state_mid, uint32_t save_mid_len);
void mc_cmd_dexter_gdn_prefill_fast(MetalCmd* cmd, MetalBuf* qkv, MetalBuf* z, MetalBuf* ba, MetalBuf* dt_bias, MetalBuf* ssm_a, MetalBuf* ssm_norm, MetalBuf* out_f32, MetalBuf* out_h, MetalBuf* wy_w, MetalBuf* wy_u0, MetalBuf* wy_qdec, MetalBuf* wy_kdec, MetalBuf* wy_m, MetalBuf* wy_decay, uint32_t n_kheads, uint32_t n_vheads, uint32_t dim, uint32_t B, float eps, float qscale, uint32_t z_stride, uint32_t z_offset, uint32_t ba_stride, uint32_t ba_offset, MetalBuf* s_state, uint32_t state_flags, MetalBuf* s_state_mid, uint32_t save_mid_chunks);
void mc_cmd_dexter_gemm_f16_ex(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, MetalBuf* bias, uint32_t M, uint32_t K, uint32_t B, uint32_t epilogue);
void mc_cmd_dexter_gemm_f16_b(MetalCmd* cmd, MetalBuf* W, MetalBuf* x, size_t x_off, MetalBuf* y, size_t y_off, uint32_t M, uint32_t K, uint32_t B);
void mc_cmd_dexter_gemm_f16_h_ex(MetalCmd* cmd, MetalBuf* W, MetalBuf* x_h, size_t x_off, MetalBuf* y_f32, size_t y_off, MetalBuf* bias, MetalBuf* y_f16, uint32_t M, uint32_t K, uint32_t B, uint32_t epilogue);
void mc_cmd_dexter_vit_attn(MetalCmd* cmd, MetalBuf* Q, MetalBuf* K, MetalBuf* V, MetalBuf* out, uint32_t N, uint32_t n_heads, uint32_t head_dim);
void mc_cmd_dexter_qsa_attn_fast_off(MetalCmd* cmd, MetalBuf* Q, size_t q_byte_off, MetalBuf* K, MetalBuf* V, MetalBuf* gate, size_t gate_byte_off, MetalBuf* out, size_t out_byte_off, uint32_t B, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, float scale, uint32_t has_gate, uint32_t q_offset);
void mc_cmd_dexter_qsa_attn_fast(MetalCmd* cmd, MetalBuf* Q, MetalBuf* K, MetalBuf* V, MetalBuf* gate, MetalBuf* out, uint32_t B, uint32_t n_qheads, uint32_t n_kvheads, uint32_t dim, float scale, uint32_t has_gate, uint32_t q_offset);
void mc_cmd_dexter_swiglu_split_h_off(MetalCmd* cmd, MetalBuf* gu, size_t gu_off, MetalBuf* out_h, size_t out_off, uint32_t B, uint32_t inter);
void mc_cmd_dexter_swiglu_split_h(MetalCmd* cmd, MetalBuf* gu, MetalBuf* out_h, uint32_t B, uint32_t inter);
void mc_cmd_dexter_pointer_queries(MetalCmd* cmd, MetalBuf* hidden, MetalBuf* query_w, MetalBuf* query_b, MetalBuf* prompt_w, MetalBuf* prompt_b, MetalBuf* queries_out, uint32_t seq_len, uint32_t prompt_len, uint32_t D, uint32_t act_cnt, uint32_t H_p, float eps);
void mc_cmd_dexter_pointer_prep_keys(MetalCmd* cmd, MetalBuf* hidden, MetalBuf* img_pos, MetalBuf* out, uint32_t seq_len, uint32_t D, uint32_t K_pad, float eps);
void mc_cmd_dexter_pointer_lse(MetalCmd* cmd, MetalBuf* keys, MetalBuf* queries, MetalBuf* scores_out, uint32_t seq_len, uint32_t n_queries, uint32_t H_p, float inv_sqrt_hp);

#ifdef __cplusplus
}
#endif

#endif // FASTER_DEXTER_METAL_COMPUTE_H
