//! Compute backend abstraction for faster-dexter (Metal active; CUDA / Vulkan / WGSL planned).

const std = @import("std");

pub const metal = @import("metal.zig");
pub const cpu = @import("cpu.zig");
pub const cuda = @import("cuda.zig");
pub const vulkan = @import("vulkan.zig");

pub const Kind = enum {
    metal,
    cuda,
    vulkan,
    cpu,
};

pub const active_kind: Kind = if (@import("builtin").os.tag == .macos) .metal else .cpu;

pub const MetalCompute = metal.MetalCompute;
pub const MetalBuf = metal.MetalBuf;
pub const MetalCmd = metal.MetalCmd;
pub const MetalComputeInfo = metal.MetalComputeInfo;
pub const METAL_KERNELS_SRC = metal.METAL_KERNELS_SRC;

pub const mc_now_ms = metal.mc_now_ms;
pub const mc_device_wired_max = metal.mc_device_wired_max;
pub const mc_create_from_source = metal.mc_create_from_source;
pub const mc_destroy = metal.mc_destroy;
pub const mc_alloc_buf = metal.mc_alloc_buf;
pub const mc_free_buf = metal.mc_free_buf;
pub const mc_buf_ptr = metal.mc_buf_ptr;
pub const mc_wired_allocated = metal.mc_wired_allocated;
pub const mc_cmd_begin = metal.mc_cmd_begin;
pub const mc_cmd_commit_and_wait = metal.mc_cmd_commit_and_wait;
pub const mc_set_dexter_gemm_mode = metal.mc_set_dexter_gemm_mode;
pub const mc_get_dexter_gemm_mode = metal.mc_get_dexter_gemm_mode;

pub const mc_cmd_copy_f32 = metal.mc_cmd_copy_f32;
pub const mc_cmd_rmsnorm_b = metal.mc_cmd_rmsnorm_b;
pub const mc_cmd_vit_attn = metal.mc_cmd_vit_attn;
pub const mc_cmd_qsa_attn = metal.mc_cmd_qsa_attn;

pub const mc_cmd_dexter_vit_add_pos = metal.mc_cmd_dexter_vit_add_pos;
pub const mc_cmd_dexter_vit_layernorm_h = metal.mc_cmd_dexter_vit_layernorm_h;
pub const mc_cmd_dexter_rmsnorm_h_off = metal.mc_cmd_dexter_rmsnorm_h_off;
pub const mc_cmd_dexter_rmsnorm_h = metal.mc_cmd_dexter_rmsnorm_h;
pub const mc_cmd_dexter_vit_qkv_rope = metal.mc_cmd_dexter_vit_qkv_rope;
pub const mc_cmd_dexter_vit_qkv_rope_h = metal.mc_cmd_dexter_vit_qkv_rope_h;
pub const mc_cmd_dexter_qk_mrope = metal.mc_cmd_dexter_qk_mrope;
pub const mc_cmd_dexter_qk_mrope_h = metal.mc_cmd_dexter_qk_mrope_h;
pub const mc_cmd_dexter_gdn_conv_silu = metal.mc_cmd_dexter_gdn_conv_silu;
pub const mc_cmd_dexter_gdn_prefill_fast = metal.mc_cmd_dexter_gdn_prefill_fast;
pub const mc_cmd_dexter_gemm_f16_ex = metal.mc_cmd_dexter_gemm_f16_ex;
pub const mc_cmd_dexter_gemm_f16_b = metal.mc_cmd_dexter_gemm_f16_b;
pub const mc_cmd_dexter_gemm_f16_h_ex = metal.mc_cmd_dexter_gemm_f16_h_ex;
pub const mc_cmd_dexter_vit_attn = metal.mc_cmd_dexter_vit_attn;
pub const mc_cmd_dexter_qsa_attn_fast_off = metal.mc_cmd_dexter_qsa_attn_fast_off;
pub const mc_cmd_dexter_qsa_attn_fast = metal.mc_cmd_dexter_qsa_attn_fast;
pub const mc_cmd_dexter_swiglu_split_h_off = metal.mc_cmd_dexter_swiglu_split_h_off;
pub const mc_cmd_dexter_swiglu_split_h = metal.mc_cmd_dexter_swiglu_split_h;
pub const mc_cmd_dexter_pointer_queries = metal.mc_cmd_dexter_pointer_queries;
pub const mc_cmd_dexter_pointer_prep_keys = metal.mc_cmd_dexter_pointer_prep_keys;
pub const mc_cmd_dexter_pointer_lse = metal.mc_cmd_dexter_pointer_lse;

extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;

pub fn readEntireFile(alloc: std.mem.Allocator, path_z: [:0]const u8) ![]u8 {
    const fd = open(path_z.ptr, 0);
    if (fd < 0) return error.FileOpenFailed;
    defer _ = close(fd);
    const size = lseek(fd, 0, 2);
    if (size < 0) return error.SeekFailed;
    _ = lseek(fd, 0, 0);
    const buf = try alloc.alloc(u8, @intCast(size));
    errdefer alloc.free(buf);
    var off: usize = 0;
    while (off < buf.len) {
        const n = read(fd, buf.ptr + off, buf.len - off);
        if (n <= 0) return error.ReadFailed;
        off += @intCast(n);
    }
    return buf;
}

test "active backend is metal on macos" {
    try std.testing.expectEqual(Kind.metal, active_kind);
}
