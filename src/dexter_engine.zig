//! Native Metal inference engine for SteelmanLabs/Dexter-1-0.8B (Qwen3.5-0.8B VLA).
//! Single-pass prefix encoding (VisionTower + 24-layer GatedDeltaNet/FullAttn TextDecoder)
//! followed by exact F32 PointerHead, TaskStatusHead, and StepExpert readout.

const std = @import("std");
const safetensors = @import("safetensors.zig");
const backend = @import("backend/backend.zig");

const MetalCompute = backend.MetalCompute;
const MetalBuf = backend.MetalBuf;
const MetalCmd = backend.MetalCmd;
const MetalComputeInfo = backend.MetalComputeInfo;
const METAL_SRC = backend.METAL_KERNELS_SRC;

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

pub const MAX_VIT_PATCHES: usize = 4096;
pub const MAX_SEQ: usize = 2048;

pub const Segment = enum(u8) {
    text = 0,
    state = 1,
    fovea = 2,
    head = 4,
    frame = 5,
};

pub const StepGesture = enum(u8) {
    up = 0,
    hold = 1,
    click = 2,
    double_click = 3,
    right_click = 4,
    scroll_up = 5,
    scroll_down = 6,
};

pub const DexterConfig = struct {
    // Vision
    vit_depth: u32 = 12,
    vit_hidden: u32 = 768,
    vit_inter: u32 = 3072,
    vit_heads: u32 = 12,
    vit_head_dim: u32 = 64,
    vit_patch: u32 = 16,
    vit_temporal: u32 = 2,
    vit_merge: u32 = 2,
    vit_out_hidden: u32 = 1024,
    vit_pos_side: u32 = 48,
    vit_in_ch: u32 = 3,

    // Text
    n_layers: u32 = 24,
    hidden: u32 = 1024,
    inter: u32 = 3584,
    n_head: u32 = 8,
    n_kv: u32 = 2,
    head_dim: u32 = 256,
    rotary_dim: u32 = 64,
    rope_theta: f32 = 10_000_000.0,
    mrope_section: [3]u32 = .{ 11, 11, 10 },
    linear_k_heads: u32 = 16,
    linear_v_heads: u32 = 16,
    linear_k_dim: u32 = 128,
    linear_v_dim: u32 = 128,
    conv_kernel: u32 = 4,
    rms_eps: f32 = 1e-6,
    layer_is_full: []bool = &.{},

    // VLA heads & layout
    action_dim: u32 = 5,
    chunk_size: u32 = 4,
    status_token_count: u32 = 2,
    shared_action_token_count: u32 = 2,
    pointer_hidden: u32 = 256,
    head_tokens_count: u32 = 4,
    n_history_states: u32 = 60,
    pixel_mean_xy: [2]f32 = .{ 650.0169387569567, 382.25309131441554 },
    pixel_scale_px: f32 = 296.3851072094528,

    pub fn initDefault(alloc: std.mem.Allocator) !DexterConfig {
        var cfg = DexterConfig{};
        cfg.layer_is_full = try alloc.alloc(bool, cfg.n_layers);
        for (0..cfg.n_layers) |i| {
            cfg.layer_is_full[i] = ((i + 1) % 4 == 0);
        }
        return cfg;
    }

    pub fn deinit(self: *DexterConfig, alloc: std.mem.Allocator) void {
        if (self.layer_is_full.len > 0) alloc.free(self.layer_is_full);
        self.layer_is_full = &.{};
    }

    pub fn patchInputDim(self: DexterConfig) u32 {
        return self.vit_in_ch * self.vit_temporal * self.vit_patch * self.vit_patch;
    }

    pub fn linearKeyWidth(self: DexterConfig) u32 {
        return self.linear_k_heads * self.linear_k_dim;
    }

    pub fn linearValWidth(self: DexterConfig) u32 {
        return self.linear_v_heads * self.linear_v_dim;
    }

    pub fn linearConvWidth(self: DexterConfig) u32 {
        return 2 * self.linearKeyWidth() + self.linearValWidth();
    }
};

fn getJsonU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return if (v == .integer and v.integer >= 0) @intCast(v.integer) else null;
}

fn getJsonF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => @floatCast(v.float),
        .integer => @floatFromInt(v.integer),
        else => null,
    };
}

pub fn loadConfigFromDir(alloc: std.mem.Allocator, model_dir: []const u8) !DexterConfig {
    const trimmed = std.mem.trimEnd(u8, model_dir, "/");
    var cfg = DexterConfig{};
    errdefer cfg.deinit(alloc);

    // 1. processor/config.json (VLM architecture)
    const proc_path = try std.fmt.allocPrintSentinel(alloc, "{s}/processor/config.json", .{trimmed}, 0);
    defer alloc.free(proc_path);
    const proc_bytes = try backend.readEntireFile(alloc, proc_path);
    defer alloc.free(proc_bytes);

    var proc_parsed = try std.json.parseFromSlice(std.json.Value, alloc, proc_bytes, .{});
    defer proc_parsed.deinit();
    const proot = proc_parsed.value.object;

    if (proot.get("vision_config")) |vv| {
        const vo = vv.object;
        cfg.vit_depth = getJsonU32(vo, "depth") orelse cfg.vit_depth;
        cfg.vit_hidden = getJsonU32(vo, "hidden_size") orelse cfg.vit_hidden;
        cfg.vit_inter = getJsonU32(vo, "intermediate_size") orelse cfg.vit_inter;
        cfg.vit_heads = getJsonU32(vo, "num_heads") orelse cfg.vit_heads;
        cfg.vit_head_dim = cfg.vit_hidden / cfg.vit_heads;
        cfg.vit_patch = getJsonU32(vo, "patch_size") orelse cfg.vit_patch;
        cfg.vit_temporal = getJsonU32(vo, "temporal_patch_size") orelse cfg.vit_temporal;
        cfg.vit_merge = getJsonU32(vo, "spatial_merge_size") orelse cfg.vit_merge;
        cfg.vit_out_hidden = getJsonU32(vo, "out_hidden_size") orelse cfg.vit_out_hidden;
        cfg.vit_in_ch = getJsonU32(vo, "in_channels") orelse cfg.vit_in_ch;
        if (getJsonU32(vo, "num_position_embeddings")) |npe| {
            cfg.vit_pos_side = @intFromFloat(@sqrt(@as(f64, @floatFromInt(npe))));
        }
    }

    if (proot.get("text_config")) |tv| {
        const to = tv.object;
        cfg.n_layers = getJsonU32(to, "num_hidden_layers") orelse cfg.n_layers;
        cfg.hidden = getJsonU32(to, "hidden_size") orelse cfg.hidden;
        cfg.inter = getJsonU32(to, "intermediate_size") orelse cfg.inter;
        cfg.n_head = getJsonU32(to, "num_attention_heads") orelse cfg.n_head;
        cfg.n_kv = getJsonU32(to, "num_key_value_heads") orelse cfg.n_kv;
        cfg.head_dim = getJsonU32(to, "head_dim") orelse (cfg.hidden / cfg.n_head);
        cfg.linear_k_heads = getJsonU32(to, "linear_num_key_heads") orelse cfg.linear_k_heads;
        cfg.linear_v_heads = getJsonU32(to, "linear_num_value_heads") orelse cfg.linear_v_heads;
        cfg.linear_k_dim = getJsonU32(to, "linear_key_head_dim") orelse cfg.linear_k_dim;
        cfg.linear_v_dim = getJsonU32(to, "linear_value_head_dim") orelse cfg.linear_v_dim;
        cfg.conv_kernel = getJsonU32(to, "linear_conv_kernel_dim") orelse cfg.conv_kernel;
        cfg.rms_eps = getJsonF32(to, "rms_norm_eps") orelse cfg.rms_eps;
        if (to.get("rope_parameters")) |rv| {
            const ro = rv.object;
            cfg.rope_theta = getJsonF32(ro, "rope_theta") orelse cfg.rope_theta;
            const prf = getJsonF32(ro, "partial_rotary_factor") orelse 0.25;
            cfg.rotary_dim = @intFromFloat(@as(f32, @floatFromInt(cfg.head_dim)) * prf);
            if (ro.get("mrope_section")) |ms| {
                if (ms == .array and ms.array.items.len == 3) {
                    for (0..3) |i| cfg.mrope_section[i] = @intCast(ms.array.items[i].integer);
                }
            }
        }
        if (to.get("layer_types")) |lt| {
            cfg.layer_is_full = try alloc.alloc(bool, lt.array.items.len);
            cfg.n_layers = @intCast(lt.array.items.len);
            for (lt.array.items, 0..) |item, i| {
                cfg.layer_is_full[i] = std.mem.eql(u8, item.string, "full_attention");
            }
        }
    }

    // 2. pretrained_model/config.json (GuiVLAConfig)
    const pre_path = try std.fmt.allocPrintSentinel(alloc, "{s}/pretrained_model/config.json", .{trimmed}, 0);
    defer alloc.free(pre_path);
    const pre_bytes = try backend.readEntireFile(alloc, pre_path);
    defer alloc.free(pre_bytes);
    var pre_parsed = try std.json.parseFromSlice(std.json.Value, alloc, pre_bytes, .{});
    defer pre_parsed.deinit();
    const preo = pre_parsed.value.object;
    cfg.action_dim = getJsonU32(preo, "action_dim") orelse cfg.action_dim;
    cfg.chunk_size = getJsonU32(preo, "chunk_size") orelse cfg.chunk_size;
    cfg.status_token_count = getJsonU32(preo, "status_token_count") orelse cfg.status_token_count;
    cfg.shared_action_token_count = getJsonU32(preo, "shared_action_token_count") orelse cfg.shared_action_token_count;
    cfg.pointer_hidden = getJsonU32(preo, "pointer_head_hidden_size") orelse cfg.pointer_hidden;
    cfg.head_tokens_count = cfg.status_token_count + cfg.shared_action_token_count;
    cfg.n_history_states = getJsonU32(preo, "n_history_cursor_states") orelse cfg.n_history_states;
    cfg.pixel_scale_px = getJsonF32(preo, "pixel_scale_px") orelse cfg.pixel_scale_px;
    if (preo.get("pixel_mean_xy")) |pm| {
        if (pm == .array and pm.array.items.len == 2) {
            for (0..2) |i| {
                cfg.pixel_mean_xy[i] = switch (pm.array.items[i]) {
                    .float => @floatCast(pm.array.items[i].float),
                    .integer => @floatFromInt(pm.array.items[i].integer),
                    else => cfg.pixel_mean_xy[i],
                };
            }
        }
    }
    if (getJsonU32(preo, "num_vlm_layers")) |nl| {
        if (nl > 0 and nl < cfg.n_layers) cfg.n_layers = nl;
    }

    if (cfg.layer_is_full.len == 0) {
        cfg.layer_is_full = try alloc.alloc(bool, cfg.n_layers);
        for (0..cfg.n_layers) |i| cfg.layer_is_full[i] = ((i + 1) % 4 == 0);
    }
    return cfg;
}

inline fn f32ToBf16Rne(v: f32) u16 {
    var bits: u32 = @bitCast(v);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return 0x7FC0; // NaN
    bits +%= 0x7FFF +% ((bits >> 16) & 1);
    return @truncate(bits >> 16);
}

const VitBlock = struct {
    norm1_w: *MetalBuf,
    norm1_b: *MetalBuf,
    norm2_w: *MetalBuf,
    norm2_b: *MetalBuf,
    qkv_w: *MetalBuf,
    qkv_b: *MetalBuf,
    proj_w: *MetalBuf,
    proj_b: *MetalBuf,
    fc1_w: *MetalBuf,
    fc1_b: *MetalBuf,
    fc2_w: *MetalBuf,
    fc2_b: *MetalBuf,
};

const LinearAttnWeights = struct {
    in_proj_all: *MetalBuf,
    out_proj: *MetalBuf,
    conv_w: *MetalBuf,
    ssm_a: *MetalBuf,
    dt_bias: *MetalBuf,
    norm_w: *MetalBuf,
};

const FullAttnWeights = struct {
    qkv_proj: *MetalBuf,
    o_proj: *MetalBuf,
    q_norm: *MetalBuf,
    k_norm: *MetalBuf,
};

const LayerAttn = union(enum) {
    linear: LinearAttnWeights,
    full: FullAttnWeights,
};

const TextLayer = struct {
    input_ln: *MetalBuf,
    post_ln: *MetalBuf,
    attn: LayerAttn,
    mlp_gate_up: *MetalBuf,
    mlp_down: *MetalBuf,
};

pub const ImagePatchInput = struct {
    patches: []const f32, // [patch_h * patch_w * patchInputDim]
    patch_h: u32, // pre-merge height in patches
    patch_w: u32, // pre-merge width in patches
};

pub const PrefixInput = struct {
    token_ids: []const u32, // [seq_len] (valid for Segment.text)
    states_proj: []const f32, // [n_states * action_dim]
    frame: ImagePatchInput,
    fovea: ?ImagePatchInput,
    segment: []const u8, // [seq_len] Segment values
    index: []const u32, // [seq_len]
    positions: [3][]const i32, // [3][seq_len]
    image_positions: []const f32, // [seq_len * 2]
    image_sizes: []const f32, // [seq_len * 2]
    prompt_len: usize,
    newest_state_norm: [5]f32, // [-1, 1] normalized newest state for StepExpert left_held check
    frame_key: ?u64 = null,
    fovea_key: ?u64 = null,
};

pub const DexterResult = struct {
    pointer_xy: [2]f32,
    task_status: [3]f32,
    gesture: StepGesture,
    gesture_probs: [7]f32 = @splat(0),
    click_prob: f32 = 0,
    actions: [4][5]f32,
    vit_frame_ms: f64,
    vit_fovea_ms: f64,
    decoder_ms: f64,
    heads_ms: f64,
    total_ms: f64,
    cache_hit: bool,
    vit_frame_hit: bool = false,
    vit_fovea_hit: bool = false,
    prefix_hit: bool = false,
    fovea_slot1_hit: bool = false,
};

pub const DexterEngine = struct {
    alloc: std.mem.Allocator,
    mc: *MetalCompute,
    cfg: DexterConfig,
    bundle: ?safetensors.SafetensorsBundle = null,
    embed_entry: ?safetensors.TensorEntry = null,
    embed_cache: std.AutoHashMapUnmanaged(u32, []f32) = .empty,
    synth_embed_row: []f32 = &.{},

    // Vision weights
    patch_embed_w: *MetalBuf = undefined,
    patch_embed_b: *MetalBuf = undefined,
    pos_embed: *MetalBuf = undefined,
    vit_blocks: []VitBlock = &.{},
    merger_norm_w: *MetalBuf = undefined,
    merger_norm_b: *MetalBuf = undefined,
    merger_fc1_w: *MetalBuf = undefined,
    merger_fc1_b: *MetalBuf = undefined,
    merger_fc2_w: *MetalBuf = undefined,
    merger_fc2_b: *MetalBuf = undefined,

    // Text weights
    text_layers: []TextLayer = &.{},
    final_norm_w: *MetalBuf = undefined,

    // PointerHead GPU weights
    ptr_query_w: *MetalBuf = undefined,
    ptr_query_b: *MetalBuf = undefined,
    ptr_key_w_f16: *MetalBuf = undefined,
    ptr_key_k_pad: u32 = 0,
    ptr_key_b: *MetalBuf = undefined,
    ptr_prompt_w: *MetalBuf = undefined,
    ptr_prompt_b: *MetalBuf = undefined,

    // Host F32 weights (state_proj, head_tokens, and tiny linear heads)
    state_proj_w: []f32 = &.{},
    state_proj_b: []f32 = &.{},
    head_tokens_w: []f32 = &.{},
    status_w: []f32 = &.{},
    status_b: []f32 = &.{},
    step_w: []f32 = &.{},
    step_b: []f32 = &.{},

    // Vision scratch
    vit_patches: *MetalBuf = undefined,
    vit_x: *MetalBuf = undefined,
    vit_norm_h: *MetalBuf = undefined,
    vit_qkv: *MetalBuf = undefined,
    vit_q: *MetalBuf = undefined,
    vit_k: *MetalBuf = undefined,
    vit_v: *MetalBuf = undefined,
    vit_attn_out: *MetalBuf = undefined,
    vit_attn_out_h: *MetalBuf = undefined,
    vit_mlp_h_f16: *MetalBuf = undefined,
    vit_pos_idx: *MetalBuf = undefined,
    vit_pos_w: *MetalBuf = undefined,
    vit_cos: *MetalBuf = undefined,
    vit_sin: *MetalBuf = undefined,
    vit_frame_out: *MetalBuf = undefined,
    vit_fovea_out: *MetalBuf = undefined,

    // Decoder scratch
    x: *MetalBuf = undefined,
    xn: *MetalBuf = undefined,
    xn_h: *MetalBuf = undefined,
    mlp_gate_h: *MetalBuf = undefined,
    mlp_gu: *MetalBuf = undefined,
    gdn_in_all: *MetalBuf = undefined,
    gdn_conv_out: *MetalBuf = undefined,
    gdn_out: *MetalBuf = undefined,
    gdn_out_h: *MetalBuf = undefined,
    gdn_wy_w: *MetalBuf = undefined,
    gdn_wy_u0: *MetalBuf = undefined,
    gdn_wy_qdec: *MetalBuf = undefined,
    gdn_wy_kdec: *MetalBuf = undefined,
    gdn_wy_m: *MetalBuf = undefined,
    gdn_wy_decay: *MetalBuf = undefined,
    last_vit_ph: u32 = 0,
    last_vit_pw: u32 = 0,
    fa_qkv_raw: *MetalBuf = undefined,
    fa_q: *MetalBuf = undefined,
    fa_gate: *MetalBuf = undefined,
    fa_k_cache: *MetalBuf = undefined,
    fa_v_cache: *MetalBuf = undefined,
    fa_out: *MetalBuf = undefined,
    fa_out_h: *MetalBuf = undefined,
    fa_pos: *MetalBuf = undefined,
    fa_cos: *MetalBuf = undefined,
    fa_sin: *MetalBuf = undefined,

    // Prefix checkpoint state (P2) & 4-tier caching
    gdn_conv_states: []?*MetalBuf = &.{},
    gdn_s_states: []?*MetalBuf = &.{},
    gdn_conv_states_fov: []?*MetalBuf = &.{},
    gdn_s_states_fov: []?*MetalBuf = &.{},
    fa_k_caches: []?*MetalBuf = &.{},
    fa_v_caches: []?*MetalBuf = &.{},
    cached_xn_prefix: *MetalBuf = undefined,
    cache_enabled: bool = true,
    vit_frame_valid: bool = false,
    vit_frame_hash: u64 = 0,
    vit_frame_client_key: ?u64 = null,
    vit_frame_ph: u32 = 0,
    vit_frame_pw: u32 = 0,
    vit_fovea_valid: bool = false,
    vit_fovea_hash: u64 = 0,
    vit_fovea_client_key: ?u64 = null,
    vit_fovea_ph: u32 = 0,
    vit_fovea_pw: u32 = 0,
    cache_valid: bool = false,
    cache_hash: u64 = 0,
    cache_prefix_len: usize = 0,
    fovea_cache_valid: bool = false,
    fovea_cache_hash: u64 = 0,
    fovea_cache_pos: usize = 0,
    prune_last_layer: bool = true,

    // PointerHead scratch
    ptr_img_pos: *MetalBuf = undefined,
    ptr_key_in: *MetalBuf = undefined,
    ptr_keys: *MetalBuf = undefined,
    ptr_queries: *MetalBuf = undefined,
    ptr_scores: *MetalBuf = undefined,

    all_bufs: std.ArrayListUnmanaged(*MetalBuf) = .empty,
    host_allocs: std.ArrayListUnmanaged([]f32) = .empty,

    fn trackBuf(self: *DexterEngine, bytes: usize, tag: [*:0]const u8) !*MetalBuf {
        const b = backend.mc_alloc_buf(self.mc, @max(bytes, 4), tag) orelse return error.OutOfMetalMemory;
        errdefer backend.mc_free_buf(self.mc, b);
        try self.all_bufs.append(self.alloc, b);
        return b;
    }

    fn allocHostF32(self: *DexterEngine, count: usize) ![]f32 {
        const s = try self.alloc.alloc(f32, count);
        errdefer self.alloc.free(s);
        try self.host_allocs.append(self.alloc, s);
        return s;
    }

    pub fn wiredMB(self: *const DexterEngine) f64 {
        return @as(f64, @floatFromInt(backend.mc_wired_allocated(self.mc))) / (1024.0 * 1024.0);
    }

    pub fn setGemmMode(self: *DexterEngine, mode: c_int) void {
        backend.mc_set_dexter_gemm_mode(self.mc, mode);
    }

    pub fn deinit(self: *DexterEngine) void {
        var it = self.embed_cache.valueIterator();
        while (it.next()) |v| self.alloc.free(v.*);
        self.embed_cache.deinit(self.alloc);
        if (self.bundle) |*b| b.deinit();
        for (self.host_allocs.items) |s| self.alloc.free(s);
        self.host_allocs.deinit(self.alloc);
        if (self.vit_blocks.len > 0) self.alloc.free(self.vit_blocks);
        if (self.text_layers.len > 0) self.alloc.free(self.text_layers);
        if (self.gdn_conv_states.len > 0) self.alloc.free(self.gdn_conv_states);
        if (self.gdn_s_states.len > 0) self.alloc.free(self.gdn_s_states);
        if (self.gdn_conv_states_fov.len > 0) self.alloc.free(self.gdn_conv_states_fov);
        if (self.gdn_s_states_fov.len > 0) self.alloc.free(self.gdn_s_states_fov);
        if (self.fa_k_caches.len > 0) self.alloc.free(self.fa_k_caches);
        if (self.fa_v_caches.len > 0) self.alloc.free(self.fa_v_caches);
        for (self.all_bufs.items) |b| backend.mc_free_buf(self.mc, b);
        self.all_bufs.deinit(self.alloc);
        backend.mc_destroy(self.mc);
        self.cfg.deinit(self.alloc);
        self.alloc.destroy(self);
    }

    fn allocScratch(self: *DexterEngine) !void {
        const c = self.cfg;
        const max_p = MAX_VIT_PATCHES;
        const max_s = MAX_SEQ;
        const max_m = max_p / (c.vit_merge * c.vit_merge);
        const merged_dim = c.vit_hidden * c.vit_merge * c.vit_merge;
        const vit_mlp_cols = @max(c.vit_inter, merged_dim);

        self.vit_patches = try self.trackBuf(max_p * c.patchInputDim() * 4, "vit_patches");
        self.vit_x = try self.trackBuf(max_p * c.vit_hidden * 4, "vit_x");
        self.vit_norm_h = try self.trackBuf(max_p * c.vit_hidden * 2, "vit_norm_h");
        self.vit_qkv = try self.trackBuf(max_p * 3 * c.vit_hidden * 4, "vit_qkv");
        const vit_qkv_elem_bytes: usize = if (c.vit_head_dim == 64) 2 else 4;
        self.vit_q = try self.trackBuf(max_p * c.vit_hidden * vit_qkv_elem_bytes, "vit_q");
        self.vit_k = try self.trackBuf(max_p * c.vit_hidden * vit_qkv_elem_bytes, "vit_k");
        self.vit_v = try self.trackBuf(max_p * c.vit_hidden * vit_qkv_elem_bytes, "vit_v");
        if (c.vit_head_dim != 64) {
            self.vit_attn_out = try self.trackBuf(max_p * c.vit_hidden * 4, "vit_attn_out");
        }
        self.vit_attn_out_h = try self.trackBuf(max_p * c.vit_hidden * 2, "vit_attn_out_h");
        self.vit_mlp_h_f16 = try self.trackBuf(max_p * vit_mlp_cols * 2, "vit_mlp_h_f16");
        self.vit_pos_idx = try self.trackBuf(4 * max_p * 4, "vit_pos_idx");
        self.vit_pos_w = try self.trackBuf(4 * max_p * 4, "vit_pos_w");
        self.vit_cos = try self.trackBuf(max_p * c.vit_head_dim * 4, "vit_cos");
        self.vit_sin = try self.trackBuf(max_p * c.vit_head_dim * 4, "vit_sin");
        self.vit_frame_out = try self.trackBuf(max_m * c.vit_out_hidden * 4, "vit_frame_out");
        self.vit_fovea_out = try self.trackBuf(max_m * c.vit_out_hidden * 4, "vit_fovea_out");

        self.x = try self.trackBuf(max_s * c.hidden * 4, "x");
        self.xn = try self.trackBuf(max_s * c.hidden * 4, "xn");
        {
            const xn_init: [*]f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.xn)));
            @memset(xn_init[0 .. max_s * c.hidden], 0.0);
        }
        self.xn_h = try self.trackBuf(max_s * c.hidden * 2, "xn_h");
        self.mlp_gate_h = try self.trackBuf(max_s * c.inter * 2, "mlp_gate_h");
        self.mlp_gu = try self.trackBuf(max_s * 2 * c.inter * 4, "mlp_gu");

        const cw = c.linearConvWidth();
        const vw = c.linearValWidth();
        const gdn_total = cw + vw + 2 * c.linear_v_heads;
        self.gdn_in_all = try self.trackBuf(max_s * gdn_total * 4, "gdn_in_all");
        self.gdn_conv_out = try self.trackBuf(max_s * cw * 4, "gdn_conv_out");
        self.gdn_out = try self.trackBuf(max_s * vw * 4, "gdn_out");
        self.gdn_out_h = try self.trackBuf(max_s * vw * 2, "gdn_out_h");

        const max_chunks = (max_s + 15) / 16;
        self.gdn_wy_w = try self.trackBuf(c.linear_v_heads * max_chunks * 16 * 128 * 2, "gdn_wy_w");
        self.gdn_wy_u0 = try self.trackBuf(c.linear_v_heads * max_chunks * 16 * 128 * 2, "gdn_wy_u0");
        self.gdn_wy_qdec = try self.trackBuf(c.linear_v_heads * max_chunks * 16 * 128 * 2, "gdn_wy_qdec");
        self.gdn_wy_kdec = try self.trackBuf(c.linear_v_heads * max_chunks * 16 * 128 * 2, "gdn_wy_kdec");
        self.gdn_wy_m = try self.trackBuf(c.linear_v_heads * max_chunks * 16 * 16 * 2, "gdn_wy_m");
        self.gdn_wy_decay = try self.trackBuf(c.linear_v_heads * max_chunks * 4, "gdn_wy_decay");

        const fa_total = c.n_head * 2 * c.head_dim + 2 * c.n_kv * c.head_dim;
        self.fa_qkv_raw = try self.trackBuf(max_s * fa_total * 4, "fa_qkv_raw");
        const fa_elem_bytes: usize = if (c.head_dim == 256) 2 else 4;
        self.fa_q = try self.trackBuf(max_s * c.n_head * c.head_dim * fa_elem_bytes, "fa_q");
        self.fa_gate = try self.trackBuf(max_s * c.n_head * c.head_dim * fa_elem_bytes, "fa_gate");
        if (c.head_dim != 256) {
            self.fa_out = try self.trackBuf(max_s * c.n_head * c.head_dim * 4, "fa_out");
        }
        self.fa_out_h = try self.trackBuf(max_s * c.n_head * c.head_dim * 2, "fa_out_h");
        self.fa_pos = try self.trackBuf(max_s * 4, "fa_pos");
        self.fa_cos = try self.trackBuf(max_s * c.rotary_dim * 4, "fa_cos");
        self.fa_sin = try self.trackBuf(max_s * c.rotary_dim * 4, "fa_sin");
        self.cached_xn_prefix = try self.trackBuf(max_s * c.hidden * 4, "cached_xn_prefix");
        self.gdn_conv_states = try self.alloc.alloc(?*MetalBuf, c.n_layers);
        @memset(self.gdn_conv_states, null);
        self.gdn_s_states = try self.alloc.alloc(?*MetalBuf, c.n_layers);
        @memset(self.gdn_s_states, null);
        self.gdn_conv_states_fov = try self.alloc.alloc(?*MetalBuf, c.n_layers);
        @memset(self.gdn_conv_states_fov, null);
        self.gdn_s_states_fov = try self.alloc.alloc(?*MetalBuf, c.n_layers);
        @memset(self.gdn_s_states_fov, null);
        self.fa_k_caches = try self.alloc.alloc(?*MetalBuf, c.n_layers);
        @memset(self.fa_k_caches, null);
        self.fa_v_caches = try self.alloc.alloc(?*MetalBuf, c.n_layers);
        @memset(self.fa_v_caches, null);
        var first_full_kv = false;
        for (0..c.n_layers) |li| {
            if (c.layer_is_full[li]) {
                const kc = try self.trackBuf(max_s * c.n_kv * c.head_dim * fa_elem_bytes, "fa_k_cache");
                const vc = try self.trackBuf(max_s * c.n_kv * c.head_dim * fa_elem_bytes, "fa_v_cache");
                self.fa_k_caches[li] = kc;
                self.fa_v_caches[li] = vc;
                if (!first_full_kv) {
                    self.fa_k_cache = kc;
                    self.fa_v_cache = vc;
                    first_full_kv = true;
                }
            } else {
                self.gdn_conv_states[li] = try self.trackBuf(3 * cw * 4, "gdn_conv_state");
                self.gdn_s_states[li] = try self.trackBuf(c.linear_v_heads * c.linear_v_dim * c.linear_k_dim * 2, "gdn_s_state");
                self.gdn_conv_states_fov[li] = try self.trackBuf(3 * cw * 4, "gdn_conv_state_fov");
                self.gdn_s_states_fov[li] = try self.trackBuf(c.linear_v_heads * c.linear_v_dim * c.linear_k_dim * 2, "gdn_s_state_fov");
            }
        }
        if (!first_full_kv) {
            self.fa_k_cache = try self.trackBuf(max_s * c.n_kv * c.head_dim * fa_elem_bytes, "fa_k_cache");
            self.fa_v_cache = try self.trackBuf(max_s * c.n_kv * c.head_dim * fa_elem_bytes, "fa_v_cache");
        }
        self.ptr_img_pos = try self.trackBuf(max_s * 2 * 4, "ptr_img_pos");
        self.ptr_key_in = try self.trackBuf(max_s * self.ptr_key_k_pad * 4, "ptr_key_in");
        self.ptr_keys = try self.trackBuf(max_s * c.pointer_hidden * 4, "ptr_keys");
        self.ptr_queries = try self.trackBuf(max_s * c.pointer_hidden * 4, "ptr_queries");
        self.ptr_scores = try self.trackBuf(max_s * 4, "ptr_scores");

        const pos_u32: [*]u32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.fa_pos)));
        for (0..max_s) |i| pos_u32[i] = @intCast(i);
    }

    fn loadTensorF32Raw(bundle: *const safetensors.SafetensorsBundle, alloc: std.mem.Allocator, name: []const u8) ![]f32 {
        const entry = bundle.get(name) orelse {
            std.debug.print("[dexter] missing tensor: {s}\n", .{name});
            return error.MissingTensor;
        };
        const raw = try bundle.readAlloc(alloc, entry);
        errdefer alloc.free(raw);
        if (entry.dtype == .f32) {
            const n = raw.len / 4;
            const out = try alloc.alloc(f32, n);
            @memcpy(std.mem.sliceAsBytes(out), raw);
            alloc.free(raw);
            return out;
        } else if (entry.dtype == .bf16) {
            const n = raw.len / 2;
            const out = try alloc.alloc(f32, n);
            const u16s: [*]const u16 = @ptrCast(@alignCast(raw.ptr));
            for (0..n) |i| out[i] = @bitCast(@as(u32, u16s[i]) << 16);
            alloc.free(raw);
            return out;
        }
        return error.UnsupportedTensorDtype;
    }

    fn uploadF32(self: *DexterEngine, bundle: *const safetensors.SafetensorsBundle, name: []const u8, tag: [*:0]const u8, add_one: bool, neg_exp: bool) !*MetalBuf {
        const vals = try loadTensorF32Raw(bundle, self.alloc, name);
        defer self.alloc.free(vals);
        const buf = try self.trackBuf(vals.len * 4, tag);
        const dst: [*]f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(buf)));
        if (add_one) {
            for (vals, 0..) |v, i| dst[i] = 1.0 + v;
        } else if (neg_exp) {
            for (vals, 0..) |v, i| dst[i] = -@exp(v);
        } else {
            @memcpy(dst[0..vals.len], vals);
        }
        return buf;
    }

    inline fn f32ToF16(v: f32) f16 {
        return @floatCast(std.math.clamp(v, -65504.0, 65504.0));
    }

    fn uploadBf16(self: *DexterEngine, bundle: *const safetensors.SafetensorsBundle, name: []const u8, tag: [*:0]const u8) !*MetalBuf {
        const entry = bundle.get(name) orelse {
            std.debug.print("[dexter] missing tensor: {s}\n", .{name});
            return error.MissingTensor;
        };
        const raw = try bundle.readAlloc(self.alloc, entry);
        defer self.alloc.free(raw);
        if (entry.dtype == .f16) {
            const buf = try self.trackBuf(raw.len, tag);
            @memcpy(backend.mc_buf_ptr(buf)[0..raw.len], raw);
            return buf;
        } else if (entry.dtype == .bf16) {
            const n = raw.len / 2;
            const buf = try self.trackBuf(n * 2, tag);
            const src: [*]const u16 = @ptrCast(@alignCast(raw.ptr));
            const dst: [*]f16 = @ptrCast(@alignCast(backend.mc_buf_ptr(buf)));
            for (0..n) |i| {
                const vf: f32 = @bitCast(@as(u32, src[i]) << 16);
                dst[i] = f32ToF16(vf);
            }
            return buf;
        } else if (entry.dtype == .f32) {
            const n = raw.len / 4;
            const buf = try self.trackBuf(n * 2, tag);
            const src: [*]const f32 = @ptrCast(@alignCast(raw.ptr));
            const dst: [*]f16 = @ptrCast(@alignCast(backend.mc_buf_ptr(buf)));
            for (0..n) |i| dst[i] = f32ToF16(src[i]);
            return buf;
        }
        return error.UnsupportedTensorDtype;
    }

    fn uploadConcatMultiF16(self: *DexterEngine, bundle: *const safetensors.SafetensorsBundle, names: []const []const u8, tag: [*:0]const u8) !*MetalBuf {
        var total_len: usize = 0;
        const slices = try self.alloc.alloc([]f32, names.len);
        defer {
            for (slices) |s| if (s.len > 0) self.alloc.free(s);
            self.alloc.free(slices);
        }
        @memset(slices, &.{});
        for (names, 0..) |nm, idx| {
            slices[idx] = try loadTensorF32Raw(bundle, self.alloc, nm);
            total_len += slices[idx].len;
        }
        const buf = try self.trackBuf(total_len * 2, tag);
        const dst: [*]f16 = @ptrCast(@alignCast(backend.mc_buf_ptr(buf)));
        var off: usize = 0;
        for (slices) |s| {
            for (s) |v| {
                dst[off] = f32ToF16(v);
                off += 1;
            }
        }
        return buf;
    }

    fn uploadConcatBf16(self: *DexterEngine, bundle: *const safetensors.SafetensorsBundle, name_a: []const u8, name_b: []const u8, tag: [*:0]const u8) !*MetalBuf {
        return self.uploadConcatMultiF16(bundle, &.{ name_a, name_b }, tag);
    }

    fn loadHostF32(self: *DexterEngine, bundle: *const safetensors.SafetensorsBundle, name: []const u8) ![]f32 {
        const vals = try loadTensorF32Raw(bundle, self.alloc, name);
        errdefer self.alloc.free(vals);
        try self.host_allocs.append(self.alloc, vals);
        return vals;
    }

    pub fn initFromDir(alloc: std.mem.Allocator, model_dir: []const u8) !*DexterEngine {
        var cfg = try loadConfigFromDir(alloc, model_dir);
        errdefer cfg.deinit(alloc);

        const max_wired = (backend.mc_device_wired_max() * 93) / 100;
        var info = std.mem.zeroes(MetalComputeInfo);
        const mc = backend.mc_create_from_source(METAL_SRC.ptr, METAL_SRC.len, max_wired, &info) orelse return error.MetalInitFailed;
        errdefer backend.mc_destroy(mc);
        if (getenv("DEXTER_GEMM_MODE") == null) backend.mc_set_dexter_gemm_mode(mc, 1);

        const self = try alloc.create(DexterEngine);
        self.* = .{
            .alloc = alloc,
            .mc = mc,
            .cfg = cfg,
        };
        errdefer self.deinit();

        const trimmed = std.mem.trimEnd(u8, model_dir, "/");
        const st_path = try std.fmt.allocPrintSentinel(alloc, "{s}/pretrained_model/model.safetensors", .{trimmed}, 0);
        defer alloc.free(st_path);

        self.bundle = try safetensors.SafetensorsBundle.openFile(alloc, st_path, false, "model.vlm_with_expert.vlm.lm_head.");
        const b = &self.bundle.?;

        const vlm = "model.vlm_with_expert.vlm.model.";
        self.embed_entry = b.get(vlm ++ "language_model.embed_tokens.weight") orelse return error.MissingEmbedTokens;

        // Vision weights
        self.patch_embed_w = try self.uploadBf16(b, vlm ++ "visual.patch_embed.proj.weight", "vit_pe_w");
        self.patch_embed_b = try self.uploadF32(b, vlm ++ "visual.patch_embed.proj.bias", "vit_pe_b", false, false);
        self.pos_embed = try self.uploadF32(b, vlm ++ "visual.pos_embed.weight", "vit_pos", false, false);

        self.vit_blocks = try alloc.alloc(VitBlock, cfg.vit_depth);
        for (0..cfg.vit_depth) |i| {
            var buf: [160]u8 = undefined;
            self.vit_blocks[i] = .{
                .norm1_w = try self.uploadF32(b, try std.fmt.bufPrint(&buf, "{s}visual.blocks.{d}.norm1.weight", .{ vlm, i }), "vn1w", false, false),
                .norm1_b = try self.uploadF32(b, try std.fmt.bufPrint(&buf, "{s}visual.blocks.{d}.norm1.bias", .{ vlm, i }), "vn1b", false, false),
                .norm2_w = try self.uploadF32(b, try std.fmt.bufPrint(&buf, "{s}visual.blocks.{d}.norm2.weight", .{ vlm, i }), "vn2w", false, false),
                .norm2_b = try self.uploadF32(b, try std.fmt.bufPrint(&buf, "{s}visual.blocks.{d}.norm2.bias", .{ vlm, i }), "vn2b", false, false),
                .qkv_w = try self.uploadBf16(b, try std.fmt.bufPrint(&buf, "{s}visual.blocks.{d}.attn.qkv.weight", .{ vlm, i }), "vqkvw"),
                .qkv_b = try self.uploadF32(b, try std.fmt.bufPrint(&buf, "{s}visual.blocks.{d}.attn.qkv.bias", .{ vlm, i }), "vqkvb", false, false),
                .proj_w = try self.uploadBf16(b, try std.fmt.bufPrint(&buf, "{s}visual.blocks.{d}.attn.proj.weight", .{ vlm, i }), "vpw"),
                .proj_b = try self.uploadF32(b, try std.fmt.bufPrint(&buf, "{s}visual.blocks.{d}.attn.proj.bias", .{ vlm, i }), "vpb", false, false),
                .fc1_w = try self.uploadBf16(b, try std.fmt.bufPrint(&buf, "{s}visual.blocks.{d}.mlp.linear_fc1.weight", .{ vlm, i }), "vf1w"),
                .fc1_b = try self.uploadF32(b, try std.fmt.bufPrint(&buf, "{s}visual.blocks.{d}.mlp.linear_fc1.bias", .{ vlm, i }), "vf1b", false, false),
                .fc2_w = try self.uploadBf16(b, try std.fmt.bufPrint(&buf, "{s}visual.blocks.{d}.mlp.linear_fc2.weight", .{ vlm, i }), "vf2w"),
                .fc2_b = try self.uploadF32(b, try std.fmt.bufPrint(&buf, "{s}visual.blocks.{d}.mlp.linear_fc2.bias", .{ vlm, i }), "vf2b", false, false),
            };
        }

        self.merger_norm_w = try self.uploadF32(b, vlm ++ "visual.merger.norm.weight", "mnw", false, false);
        self.merger_norm_b = try self.uploadF32(b, vlm ++ "visual.merger.norm.bias", "mnb", false, false);
        self.merger_fc1_w = try self.uploadBf16(b, vlm ++ "visual.merger.linear_fc1.weight", "mf1w");
        self.merger_fc1_b = try self.uploadF32(b, vlm ++ "visual.merger.linear_fc1.bias", "mf1b", false, false);
        self.merger_fc2_w = try self.uploadBf16(b, vlm ++ "visual.merger.linear_fc2.weight", "mf2w");
        self.merger_fc2_b = try self.uploadF32(b, vlm ++ "visual.merger.linear_fc2.bias", "mf2b", false, false);

        // Text layers
        self.text_layers = try alloc.alloc(TextLayer, cfg.n_layers);
        for (0..cfg.n_layers) |i| {
            var buf1: [160]u8 = undefined;
            var buf2: [160]u8 = undefined;
            var buf3: [160]u8 = undefined;
            var buf4: [160]u8 = undefined;
            const in_ln = try self.uploadF32(b, try std.fmt.bufPrint(&buf1, "{s}language_model.layers.{d}.input_layernorm.weight", .{ vlm, i }), "iln", true, false);
            const post_ln = try self.uploadF32(b, try std.fmt.bufPrint(&buf1, "{s}language_model.layers.{d}.post_attention_layernorm.weight", .{ vlm, i }), "pln", true, false);
            const attn: LayerAttn = if (cfg.layer_is_full[i]) .{ .full = .{
                .qkv_proj = try self.uploadConcatMultiF16(b, &.{
                    try std.fmt.bufPrint(&buf1, "{s}language_model.layers.{d}.self_attn.q_proj.weight", .{ vlm, i }),
                    try std.fmt.bufPrint(&buf2, "{s}language_model.layers.{d}.self_attn.k_proj.weight", .{ vlm, i }),
                    try std.fmt.bufPrint(&buf3, "{s}language_model.layers.{d}.self_attn.v_proj.weight", .{ vlm, i }),
                }, "fqkv"),
                .o_proj = try self.uploadBf16(b, try std.fmt.bufPrint(&buf1, "{s}language_model.layers.{d}.self_attn.o_proj.weight", .{ vlm, i }), "op"),
                .q_norm = try self.uploadF32(b, try std.fmt.bufPrint(&buf1, "{s}language_model.layers.{d}.self_attn.q_norm.weight", .{ vlm, i }), "qn", true, false),
                .k_norm = try self.uploadF32(b, try std.fmt.bufPrint(&buf1, "{s}language_model.layers.{d}.self_attn.k_norm.weight", .{ vlm, i }), "kn", true, false),
            } } else .{ .linear = .{
                .in_proj_all = try self.uploadConcatMultiF16(b, &.{
                    try std.fmt.bufPrint(&buf1, "{s}language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{ vlm, i }),
                    try std.fmt.bufPrint(&buf2, "{s}language_model.layers.{d}.linear_attn.in_proj_z.weight", .{ vlm, i }),
                    try std.fmt.bufPrint(&buf3, "{s}language_model.layers.{d}.linear_attn.in_proj_b.weight", .{ vlm, i }),
                    try std.fmt.bufPrint(&buf4, "{s}language_model.layers.{d}.linear_attn.in_proj_a.weight", .{ vlm, i }),
                }, "gall"),
                .out_proj = try self.uploadBf16(b, try std.fmt.bufPrint(&buf1, "{s}language_model.layers.{d}.linear_attn.out_proj.weight", .{ vlm, i }), "go"),
                .conv_w = try self.uploadF32(b, try std.fmt.bufPrint(&buf1, "{s}language_model.layers.{d}.linear_attn.conv1d.weight", .{ vlm, i }), "gc", false, false),
                .ssm_a = try self.uploadF32(b, try std.fmt.bufPrint(&buf1, "{s}language_model.layers.{d}.linear_attn.A_log", .{ vlm, i }), "ga", false, true),
                .dt_bias = try self.uploadF32(b, try std.fmt.bufPrint(&buf1, "{s}language_model.layers.{d}.linear_attn.dt_bias", .{ vlm, i }), "gdb", false, false),
                .norm_w = try self.uploadF32(b, try std.fmt.bufPrint(&buf1, "{s}language_model.layers.{d}.linear_attn.norm.weight", .{ vlm, i }), "gn", false, false),
            } };
            self.text_layers[i] = .{
                .input_ln = in_ln,
                .post_ln = post_ln,
                .attn = attn,
                .mlp_gate_up = try self.uploadConcatBf16(
                    b,
                    try std.fmt.bufPrint(&buf1, "{s}language_model.layers.{d}.mlp.gate_proj.weight", .{ vlm, i }),
                    try std.fmt.bufPrint(&buf2, "{s}language_model.layers.{d}.mlp.up_proj.weight", .{ vlm, i }),
                    "mgu",
                ),
                .mlp_down = try self.uploadBf16(b, try std.fmt.bufPrint(&buf1, "{s}language_model.layers.{d}.mlp.down_proj.weight", .{ vlm, i }), "md"),
            };
        }

        self.final_norm_w = try self.uploadF32(b, vlm ++ "language_model.norm.weight", "fnorm", true, false);

        // PointerHead GPU weights (key.weight padded to multiple of 32 in FP16 for MMA GEMM)
        self.ptr_query_w = try self.uploadF32(b, "model.pointer_head.query.weight", "pqw", false, false);
        self.ptr_query_b = try self.uploadF32(b, "model.pointer_head.query.bias", "pqb", false, false);
        {
            const kw_raw = try loadTensorF32Raw(b, self.alloc, "model.pointer_head.key.weight");
            defer self.alloc.free(kw_raw);
            const k_in = cfg.hidden + 2;
            const k_pad = (k_in + 31) & ~@as(u32, 31);
            self.ptr_key_k_pad = k_pad;
            const buf = try self.trackBuf(@as(usize, cfg.pointer_hidden) * @as(usize, k_pad) * 2, "pkw16");
            const dst: [*]f16 = @ptrCast(@alignCast(backend.mc_buf_ptr(buf)));
            @memset(dst[0 .. @as(usize, cfg.pointer_hidden) * @as(usize, k_pad)], @as(f16, 0.0));
            for (0..cfg.pointer_hidden) |row| {
                for (0..k_in) |col| {
                    dst[row * k_pad + col] = f32ToF16(kw_raw[row * k_in + col]);
                }
            }
            self.ptr_key_w_f16 = buf;
        }
        self.ptr_key_b = try self.uploadF32(b, "model.pointer_head.key.bias", "pkb", false, false);
        self.ptr_prompt_w = try self.uploadF32(b, "model.pointer_head.prompt_query.weight", "ppw", false, false);
        self.ptr_prompt_b = try self.uploadF32(b, "model.pointer_head.prompt_query.bias", "ppb", false, false);

        // Host F32 heads & projections
        self.state_proj_w = try self.loadHostF32(b, "model.state_proj.weight");
        self.state_proj_b = try self.loadHostF32(b, "model.state_proj.bias");
        self.head_tokens_w = try self.loadHostF32(b, "model.head_tokens.weight");
        self.status_w = try self.loadHostF32(b, "model.task_status_head.projection.weight");
        self.status_b = try self.loadHostF32(b, "model.task_status_head.projection.bias");
        self.step_w = try self.loadHostF32(b, "model.step_expert.projection.weight");
        self.step_b = try self.loadHostF32(b, "model.step_expert.projection.bias");

        try self.allocScratch();
        return self;
    }

    fn allocSynthF32(self: *DexterEngine, count: usize, fill: f32, tag: [*:0]const u8) !*MetalBuf {
        const buf = try self.trackBuf(count * 4, tag);
        const dst: [*]f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(buf)));
        for (0..count) |i| dst[i] = fill;
        return buf;
    }

    fn allocSynthBf16(self: *DexterEngine, count: usize, val: f32, tag: [*:0]const u8) !*MetalBuf {
        const buf = try self.trackBuf(count * 2, tag);
        const dst: [*]f16 = @ptrCast(@alignCast(backend.mc_buf_ptr(buf)));
        const hval = f32ToF16(val);
        for (0..count) |i| dst[i] = hval;
        return buf;
    }

    pub fn initSynthetic(alloc: std.mem.Allocator, cfg_in: DexterConfig) !*DexterEngine {
        var cfg = cfg_in;
        cfg.layer_is_full = try alloc.dupe(bool, cfg_in.layer_is_full);
        errdefer cfg.deinit(alloc);

        const max_wired = (backend.mc_device_wired_max() * 93) / 100;
        var info = std.mem.zeroes(MetalComputeInfo);
        const mc = backend.mc_create_from_source(METAL_SRC.ptr, METAL_SRC.len, max_wired, &info) orelse return error.MetalInitFailed;
        errdefer backend.mc_destroy(mc);
        if (getenv("DEXTER_GEMM_MODE") == null) backend.mc_set_dexter_gemm_mode(mc, 1);

        const self = try alloc.create(DexterEngine);
        self.* = .{ .alloc = alloc, .mc = mc, .cfg = cfg };
        errdefer self.deinit();

        self.synth_embed_row = try self.allocHostF32(cfg.hidden);
        for (self.synth_embed_row, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) * 0.01;

        self.patch_embed_w = try self.allocSynthBf16(cfg.vit_hidden * cfg.patchInputDim(), 0.01, "s_pew");
        self.patch_embed_b = try self.allocSynthF32(cfg.vit_hidden, 0.0, "s_peb");
        self.pos_embed = try self.allocSynthF32(cfg.vit_pos_side * cfg.vit_pos_side * cfg.vit_hidden, 0.01, "s_pos");

        self.vit_blocks = try alloc.alloc(VitBlock, cfg.vit_depth);
        for (0..cfg.vit_depth) |i| {
            self.vit_blocks[i] = .{
                .norm1_w = try self.allocSynthF32(cfg.vit_hidden, 1.0, "sn1w"),
                .norm1_b = try self.allocSynthF32(cfg.vit_hidden, 0.0, "sn1b"),
                .norm2_w = try self.allocSynthF32(cfg.vit_hidden, 1.0, "sn2w"),
                .norm2_b = try self.allocSynthF32(cfg.vit_hidden, 0.0, "sn2b"),
                .qkv_w = try self.allocSynthBf16(3 * cfg.vit_hidden * cfg.vit_hidden, 0.01, "sqkv"),
                .qkv_b = try self.allocSynthF32(3 * cfg.vit_hidden, 0.0, "sqkvb"),
                .proj_w = try self.allocSynthBf16(cfg.vit_hidden * cfg.vit_hidden, 0.01, "spw"),
                .proj_b = try self.allocSynthF32(cfg.vit_hidden, 0.0, "spb"),
                .fc1_w = try self.allocSynthBf16(cfg.vit_inter * cfg.vit_hidden, 0.01, "sf1w"),
                .fc1_b = try self.allocSynthF32(cfg.vit_inter, 0.0, "sf1b"),
                .fc2_w = try self.allocSynthBf16(cfg.vit_hidden * cfg.vit_inter, 0.01, "sf2w"),
                .fc2_b = try self.allocSynthF32(cfg.vit_hidden, 0.0, "sf2b"),
            };
        }
        const merged_dim = cfg.vit_hidden * cfg.vit_merge * cfg.vit_merge;
        self.merger_norm_w = try self.allocSynthF32(cfg.vit_hidden, 1.0, "smnw");
        self.merger_norm_b = try self.allocSynthF32(cfg.vit_hidden, 0.0, "smnb");
        self.merger_fc1_w = try self.allocSynthBf16(merged_dim * merged_dim, 0.01, "sm1w");
        self.merger_fc1_b = try self.allocSynthF32(merged_dim, 0.0, "sm1b");
        self.merger_fc2_w = try self.allocSynthBf16(cfg.vit_out_hidden * merged_dim, 0.01, "sm2w");
        self.merger_fc2_b = try self.allocSynthF32(cfg.vit_out_hidden, 0.0, "sm2b");

        self.text_layers = try alloc.alloc(TextLayer, cfg.n_layers);
        for (0..cfg.n_layers) |i| {
            const attn: LayerAttn = if (cfg.layer_is_full[i]) .{ .full = .{
                .qkv_proj = try self.allocSynthBf16((cfg.n_head * 2 + 2 * cfg.n_kv) * cfg.head_dim * cfg.hidden, 0.01, "sfqkv"),
                .o_proj = try self.allocSynthBf16(cfg.hidden * cfg.n_head * cfg.head_dim, 0.01, "sop"),
                .q_norm = try self.allocSynthF32(cfg.head_dim, 1.0, "sqn"),
                .k_norm = try self.allocSynthF32(cfg.head_dim, 1.0, "skn"),
            } } else .{ .linear = .{
                .in_proj_all = try self.allocSynthBf16((cfg.linearConvWidth() + cfg.linearValWidth() + 2 * cfg.linear_v_heads) * cfg.hidden, 0.01, "sgall"),
                .out_proj = try self.allocSynthBf16(cfg.hidden * cfg.linearValWidth(), 0.01, "sgo"),
                .conv_w = try self.allocSynthF32(cfg.linearConvWidth() * cfg.conv_kernel, 0.1, "sgc"),
                .ssm_a = try self.allocSynthF32(cfg.linear_v_heads, -0.5, "sga"),
                .dt_bias = try self.allocSynthF32(cfg.linear_v_heads, 0.0, "sgdb"),
                .norm_w = try self.allocSynthF32(cfg.linear_v_dim, 1.0, "sgn"),
            } };
            self.text_layers[i] = .{
                .input_ln = try self.allocSynthF32(cfg.hidden, 1.0, "siln"),
                .post_ln = try self.allocSynthF32(cfg.hidden, 1.0, "spln"),
                .attn = attn,
                .mlp_gate_up = try self.allocSynthBf16(2 * cfg.inter * cfg.hidden, 0.01, "smgu"),
                .mlp_down = try self.allocSynthBf16(cfg.hidden * cfg.inter, 0.01, "smd"),
            };
        }
        self.final_norm_w = try self.allocSynthF32(cfg.hidden, 1.0, "sfn");

        self.ptr_query_w = try self.allocSynthF32(cfg.pointer_hidden * cfg.shared_action_token_count * cfg.hidden, 0.01, "spqw");
        self.ptr_query_b = try self.allocSynthF32(cfg.pointer_hidden, 0.0, "spqb");
        self.ptr_key_k_pad = (cfg.hidden + 2 + 31) & ~@as(u32, 31);
        self.ptr_key_w_f16 = try self.allocSynthBf16(@as(usize, cfg.pointer_hidden) * @as(usize, self.ptr_key_k_pad), 0.01, "spkw16");
        self.ptr_key_b = try self.allocSynthF32(cfg.pointer_hidden, 0.0, "spkb");
        self.ptr_prompt_w = try self.allocSynthF32(cfg.pointer_hidden * cfg.hidden, 0.01, "sppw");
        self.ptr_prompt_b = try self.allocSynthF32(cfg.pointer_hidden, 0.0, "sppb");

        self.state_proj_w = try self.allocHostF32(cfg.hidden * cfg.action_dim);
        self.state_proj_b = try self.allocHostF32(cfg.hidden);
        self.head_tokens_w = try self.allocHostF32(cfg.head_tokens_count * cfg.hidden);
        self.status_w = try self.allocHostF32(3 * cfg.status_token_count * cfg.hidden);
        self.status_b = try self.allocHostF32(3);
        self.step_w = try self.allocHostF32(7 * cfg.shared_action_token_count * cfg.hidden);
        self.step_b = try self.allocHostF32(7);
        @memset(self.state_proj_w, 0.01);
        @memset(self.state_proj_b, 0.0);
        @memset(self.head_tokens_w, 0.02);
        @memset(self.status_w, 0.01);
        @memset(self.status_b, 0.0);
        @memset(self.step_w, 0.01);
        @memset(self.step_b, 0.0);

        try self.allocScratch();
        return self;
    }

    fn getEmbedRow(self: *DexterEngine, token_id: u32) ![]const f32 {
        if (self.synth_embed_row.len > 0) return self.synth_embed_row;
        if (self.embed_cache.get(token_id)) |cached| return cached;
        const b = &self.bundle.?;
        const entry = self.embed_entry.?;
        const d = self.cfg.hidden;
        const row = try self.alloc.alloc(f32, d);
        errdefer self.alloc.free(row);
        if (entry.dtype == .f32) {
            const off = @as(u64, token_id) * @as(u64, d) * 4;
            try b.readSlice(entry, off, std.mem.sliceAsBytes(row));
        } else if (entry.dtype == .bf16) {
            const tmp = try self.alloc.alloc(u16, d);
            defer self.alloc.free(tmp);
            const off = @as(u64, token_id) * @as(u64, d) * 2;
            try b.readSlice(entry, off, std.mem.sliceAsBytes(tmp));
            for (tmp, 0..) |u, i| row[i] = @bitCast(@as(u32, u) << 16);
        } else return error.UnsupportedEmbedDtype;
        try self.embed_cache.put(self.alloc, token_id, row);
        return row;
    }

    fn fillVisionGridTables(self: *DexterEngine, patch_h: u32, patch_w: u32) void {
        if (self.last_vit_ph == patch_h and self.last_vit_pw == patch_w) return;
        self.last_vit_ph = patch_h;
        self.last_vit_pw = patch_w;
        const c = self.cfg;
        const n: usize = @as(usize, patch_h) * @as(usize, patch_w);
        const m = c.vit_merge;
        const side = c.vit_pos_side;

        const idx_ptr: [*]u32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.vit_pos_idx)));
        const w_ptr: [*]f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.vit_pos_w)));
        const cos_ptr: [*]f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.vit_cos)));
        const sin_ptr: [*]f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.vit_sin)));

        const rot_dim = c.vit_head_dim / 2;
        const half_rot = rot_dim / 2;
        var inv_freq: [32]f32 = undefined;
        for (0..half_rot) |i| {
            inv_freq[i] = 1.0 / std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(rot_dim)));
        }

        const side_m1: f32 = @floatFromInt(side - 1);
        const h_m1: f32 = if (patch_h > 1) @floatFromInt(patch_h - 1) else 1.0;
        const w_m1: f32 = if (patch_w > 1) @floatFromInt(patch_w - 1) else 1.0;

        var p_i: usize = 0;
        for (0..patch_h / m) |tr| {
            for (0..patch_w / m) |tc| {
                for (0..m) |mr| {
                    const r = tr * m + mr;
                    const rf = if (patch_h > 1) (@as(f32, @floatFromInt(r)) * side_m1) / h_m1 else 0.0;
                    const r0: u32 = @intFromFloat(@floor(rf));
                    const r1: u32 = @min(r0 + 1, side - 1);
                    const dh = rf - @as(f32, @floatFromInt(r0));
                    for (0..m) |mc_i| {
                        const col = tc * m + mc_i;
                        const cf = if (patch_w > 1) (@as(f32, @floatFromInt(col)) * side_m1) / w_m1 else 0.0;
                        const c0: u32 = @intFromFloat(@floor(cf));
                        const c1: u32 = @min(c0 + 1, side - 1);
                        const dw = cf - @as(f32, @floatFromInt(c0));

                        idx_ptr[0 * n + p_i] = r0 * side + c0;
                        idx_ptr[1 * n + p_i] = r0 * side + c1;
                        idx_ptr[2 * n + p_i] = r1 * side + c0;
                        idx_ptr[3 * n + p_i] = r1 * side + c1;
                        w_ptr[0 * n + p_i] = (1.0 - dh) * (1.0 - dw);
                        w_ptr[1 * n + p_i] = (1.0 - dh) * dw;
                        w_ptr[2 * n + p_i] = dh * (1.0 - dw);
                        w_ptr[3 * n + p_i] = dh * dw;

                        const c_base = p_i * c.vit_head_dim;
                        for (0..half_rot) |i| {
                            const ar = @as(f32, @floatFromInt(r)) * inv_freq[i];
                            const ac = @as(f32, @floatFromInt(col)) * inv_freq[i];
                            cos_ptr[c_base + i] = @cos(ar);
                            sin_ptr[c_base + i] = @sin(ar);
                            cos_ptr[c_base + half_rot + i] = @cos(ac);
                            sin_ptr[c_base + half_rot + i] = @sin(ac);
                            cos_ptr[c_base + rot_dim + i] = @cos(ar);
                            sin_ptr[c_base + rot_dim + i] = @sin(ar);
                            cos_ptr[c_base + rot_dim + half_rot + i] = @cos(ac);
                            sin_ptr[c_base + rot_dim + half_rot + i] = @sin(ac);
                        }
                        p_i += 1;
                    }
                }
            }
        }
    }

    pub fn encodeVision(self: *DexterEngine, img: ImagePatchInput, out_buf: *MetalBuf) !f64 {
        const c = self.cfg;
        const n_patches: u32 = img.patch_h * img.patch_w;
        if (n_patches == 0 or n_patches > MAX_VIT_PATCHES) return error.InvalidVisionGrid;
        if (img.patch_h % c.vit_merge != 0 or img.patch_w % c.vit_merge != 0) return error.InvalidVisionGrid;

        const t0 = backend.mc_now_ms();
        const dst_p: [*]f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.vit_patches)));
        @memcpy(dst_p[0..img.patches.len], img.patches);
        self.fillVisionGridTables(img.patch_h, img.patch_w);

        const cmd = backend.mc_cmd_begin(self.mc) orelse return error.MetalCommandFailed;
        const pin = c.patchInputDim();
        const vd = c.vit_hidden;

        backend.mc_cmd_dexter_gemm_f16_b(cmd, self.patch_embed_w, self.vit_patches, 0, self.vit_x, 0, vd, pin, n_patches);
        backend.mc_cmd_dexter_vit_add_pos(cmd, self.vit_x, self.patch_embed_b, self.pos_embed, self.vit_pos_idx, self.vit_pos_w, n_patches, vd);

        for (self.vit_blocks) |blk| {
            backend.mc_cmd_dexter_vit_layernorm_h(cmd, self.vit_x, blk.norm1_w, blk.norm1_b, self.vit_norm_h, n_patches, vd, c.rms_eps);
            backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, blk.qkv_w, self.vit_norm_h, 0, self.vit_qkv, 0, null, null, 3 * vd, vd, n_patches, 0);
            if (c.vit_head_dim == 64) {
                backend.mc_cmd_dexter_vit_qkv_rope_h(cmd, self.vit_qkv, blk.qkv_b, self.vit_cos, self.vit_sin, self.vit_q, self.vit_k, self.vit_v, n_patches, c.vit_heads, c.vit_head_dim);
                backend.mc_cmd_dexter_vit_attn(cmd, self.vit_q, self.vit_k, self.vit_v, self.vit_attn_out_h, n_patches, c.vit_heads, c.vit_head_dim);
                backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, blk.proj_w, self.vit_attn_out_h, 0, self.vit_x, 0, blk.proj_b, null, vd, vd, n_patches, 3);
            } else {
                backend.mc_cmd_dexter_vit_qkv_rope(cmd, self.vit_qkv, blk.qkv_b, self.vit_cos, self.vit_sin, self.vit_q, self.vit_k, self.vit_v, n_patches, c.vit_heads, c.vit_head_dim);
                backend.mc_cmd_vit_attn(cmd, self.vit_q, self.vit_k, self.vit_v, self.vit_attn_out, n_patches, c.vit_heads, c.vit_head_dim);
                backend.mc_cmd_dexter_gemm_f16_ex(cmd, blk.proj_w, self.vit_attn_out, 0, self.vit_x, 0, blk.proj_b, vd, vd, n_patches, 3);
            }

            backend.mc_cmd_dexter_vit_layernorm_h(cmd, self.vit_x, blk.norm2_w, blk.norm2_b, self.vit_norm_h, n_patches, vd, c.rms_eps);
            // Fused fc1 + bias + gelu_tanh -> FP16 vit_mlp_h_f16
            backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, blk.fc1_w, self.vit_norm_h, 0, null, 0, blk.fc1_b, self.vit_mlp_h_f16, c.vit_inter, vd, n_patches, 5 | 16);
            // Fused fc2 + bias + residual add directly into FP32 self.vit_x
            backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, blk.fc2_w, self.vit_mlp_h_f16, 0, self.vit_x, 0, blk.fc2_b, null, vd, c.vit_inter, n_patches, 3);
        }

        // PatchMerger (fused bias + gelu_erf -> FP16 on fc1, fused bias -> F32 on fc2)
        const merged_n: u32 = n_patches / (c.vit_merge * c.vit_merge);
        const merged_dim: u32 = vd * c.vit_merge * c.vit_merge;
        backend.mc_cmd_dexter_vit_layernorm_h(cmd, self.vit_x, self.merger_norm_w, self.merger_norm_b, self.vit_norm_h, n_patches, vd, c.rms_eps);
        backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, self.merger_fc1_w, self.vit_norm_h, 0, null, 0, self.merger_fc1_b, self.vit_mlp_h_f16, merged_dim, merged_dim, merged_n, 9 | 16);
        backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, self.merger_fc2_w, self.vit_mlp_h_f16, 0, out_buf, 0, self.merger_fc2_b, null, c.vit_out_hidden, merged_dim, merged_n, 1);

        var err: c_int = 0;
        _ = backend.mc_cmd_commit_and_wait(cmd, &err);
        if (err != 0) return error.MetalCommandFailed;
        return backend.mc_now_ms() - t0;
    }

    fn fillTextMropeTablesRange(self: *DexterEngine, positions: [3][]const i32, start_pos: usize, count: usize) void {
        const c = self.cfg;
        const rdim = c.rotary_dim;
        const n_freqs = rdim / 2;
        var inv: [64]f32 = undefined;
        for (0..n_freqs) |i| {
            inv[i] = 1.0 / std.math.pow(f32, c.rope_theta, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(rdim)));
        }

        const cos_ptr: [*]f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.fa_cos)));
        const sin_ptr: [*]f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.fa_sin)));

        for (0..count) |b| {
            const src_b = start_pos + b;
            const p0: f32 = @floatFromInt(positions[0][src_b]);
            const p1: f32 = @floatFromInt(positions[1][src_b]);
            const p2: f32 = @floatFromInt(positions[2][src_b]);
            const off = b * rdim;
            for (0..n_freqs) |i| {
                const slot = i % 3;
                const p_val = if (slot == 1 and i < c.mrope_section[1] * 3) p1 else if (slot == 2 and i < c.mrope_section[2] * 3) p2 else p0;
                const angle = p_val * inv[i];
                const cs = @cos(angle);
                const sn = @sin(angle);
                cos_ptr[off + i] = cs;
                cos_ptr[off + n_freqs + i] = cs;
                sin_ptr[off + i] = sn;
                sin_ptr[off + n_freqs + i] = sn;
            }
        }
    }

    fn gatherEmbeddingsRange(self: *DexterEngine, inp: PrefixInput, start_pos: usize, count: usize) !void {
        const c = self.cfg;
        const d = c.hidden;
        const x_ptr: [*]f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.x)));
        const frame_ptr: [*]const f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.vit_frame_out)));
        const fovea_ptr: [*]const f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.vit_fovea_out)));

        for (0..count) |i| {
            const t = start_pos + i;
            const seg: Segment = @enumFromInt(inp.segment[t]);
            const idx = inp.index[t];
            const dst = x_ptr + i * d;
            switch (seg) {
                .text => {
                    const row = try self.getEmbedRow(inp.token_ids[idx]);
                    @memcpy(dst[0..d], row);
                },
                .state => {
                    const s_in = inp.states_proj[idx * c.action_dim .. (idx + 1) * c.action_dim];
                    for (0..d) |o| {
                        var acc = self.state_proj_b[o];
                        const wrow = self.state_proj_w[o * c.action_dim .. (o + 1) * c.action_dim];
                        for (0..c.action_dim) |k| acc += wrow[k] * s_in[k];
                        dst[o] = acc;
                    }
                },
                .frame => @memcpy(dst[0..d], frame_ptr[idx * d .. (idx + 1) * d]),
                .fovea => @memcpy(dst[0..d], fovea_ptr[idx * d .. (idx + 1) * d]),
                .head => @memcpy(dst[0..d], self.head_tokens_w[idx * d .. (idx + 1) * d]),
            }
        }
    }

    fn hashUpdateBytes(h_in: u64, bytes: []const u8) u64 {
        var h = h_in;
        var i: usize = 0;
        while (i + 8 <= bytes.len) : (i += 8) {
            const w = std.mem.readInt(u64, bytes[i..][0..8], .little);
            h ^= w;
            h *%= 0x9E3779B97F4A7C15;
            h = (h << 29) | (h >> 35);
        }
        while (i < bytes.len) : (i += 1) {
            h ^= bytes[i];
            h *%= 1099511628211;
        }
        return h;
    }

    fn hashUpdateVal(h: u64, val: anytype) u64 {
        return hashUpdateBytes(h, std.mem.asBytes(&val));
    }

    fn computeImageContentHash(img: ImagePatchInput) u64 {
        var h: u64 = 14695981039346656037;
        h = hashUpdateVal(h, img.patch_h);
        h = hashUpdateVal(h, img.patch_w);
        return hashUpdateBytes(h, std.mem.sliceAsBytes(img.patches));
    }

    fn findPrefixLen(inp: PrefixInput) usize {
        var i: usize = 0;
        while (i < inp.segment.len) : (i += 1) {
            const seg: Segment = @enumFromInt(inp.segment[i]);
            if (seg == .fovea or seg == .state or seg == .head) break;
        }
        if (i > 0 and i < inp.segment.len) {
            const seg_cur: Segment = @enumFromInt(inp.segment[i]);
            const seg_prev: Segment = @enumFromInt(inp.segment[i - 1]);
            if (seg_cur == .fovea and seg_prev == .text) {
                const idx_prev = inp.index[i - 1];
                if (idx_prev < inp.token_ids.len and inp.token_ids[idx_prev] == 248053) {
                    i -= 1;
                }
            }
        }
        return i;
    }

    fn findFoveaVisEnd(inp: PrefixInput, prefix_len: usize) usize {
        var vis_end: usize = prefix_len;
        var seen_fovea = false;
        var i: usize = prefix_len;
        while (i < inp.segment.len) : (i += 1) {
            const seg: Segment = @enumFromInt(inp.segment[i]);
            if (seg == .fovea) {
                seen_fovea = true;
                vis_end = i + 1;
            } else if (seg == .state or seg == .head) {
                break;
            }
        }
        return if (seen_fovea) vis_end else prefix_len;
    }

    fn hashPrefixWithFrameKey(inp: PrefixInput, prefix_len: usize, frame_hash: u64) u64 {
        var h: u64 = 14695981039346656037;
        h = hashUpdateVal(h, @as(u64, prefix_len));
        h = hashUpdateVal(h, frame_hash);
        h = hashUpdateVal(h, inp.frame.patch_h);
        h = hashUpdateVal(h, inp.frame.patch_w);
        h = hashUpdateBytes(h, inp.segment[0..prefix_len]);
        h = hashUpdateBytes(h, std.mem.sliceAsBytes(inp.index[0..prefix_len]));
        h = hashUpdateBytes(h, std.mem.sliceAsBytes(inp.positions[0][0..prefix_len]));
        h = hashUpdateBytes(h, std.mem.sliceAsBytes(inp.positions[1][0..prefix_len]));
        h = hashUpdateBytes(h, std.mem.sliceAsBytes(inp.positions[2][0..prefix_len]));
        for (0..prefix_len) |t| {
            if (@as(Segment, @enumFromInt(inp.segment[t])) == .text) {
                h = hashUpdateVal(h, inp.token_ids[inp.index[t]]);
            }
        }
        return h;
    }

    fn hashFoveaSlice(prefix_hash: u64, fovea_hash: u64, inp: PrefixInput, prefix_len: usize, ckpt_pos: usize) u64 {
        var h: u64 = 14695981039346656037;
        h = hashUpdateVal(h, prefix_hash);
        h = hashUpdateVal(h, fovea_hash);
        h = hashUpdateVal(h, @as(u64, ckpt_pos));
        h = hashUpdateBytes(h, inp.segment[prefix_len..ckpt_pos]);
        h = hashUpdateBytes(h, std.mem.sliceAsBytes(inp.index[prefix_len..ckpt_pos]));
        h = hashUpdateBytes(h, std.mem.sliceAsBytes(inp.positions[0][prefix_len..ckpt_pos]));
        h = hashUpdateBytes(h, std.mem.sliceAsBytes(inp.positions[1][prefix_len..ckpt_pos]));
        h = hashUpdateBytes(h, std.mem.sliceAsBytes(inp.positions[2][prefix_len..ckpt_pos]));
        for (prefix_len..ckpt_pos) |t| {
            if (@as(Segment, @enumFromInt(inp.segment[t])) == .text) {
                h = hashUpdateVal(h, inp.token_ids[inp.index[t]]);
            }
        }
        return h;
    }

    fn runDecoderSlice(
        self: *DexterEngine,
        start_pos: usize,
        count: usize,
        state_flags: u32,
        kv_offset: u32,
        q_offset: u32,
        inp_seg_slice: ?[]const u8,
        prompt_end_in_slice: usize,
        use_fov_slot: bool,
        save_mid_len: usize,
    ) !f64 {
        const t_dec0 = backend.mc_now_ms();
        const c = self.cfg;
        const d = c.hidden;
        const B: u32 = @intCast(count);
        const cw = c.linearConvWidth();
        const vw = c.linearValWidth();
        const gdn_total = cw + vw + 2 * c.linear_v_heads;
        const fa_total = c.n_head * 2 * c.head_dim + 2 * c.n_kv * c.head_dim;
        const gdn_qscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.linear_k_dim)));
        const fa_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));

        var vis_end: usize = count;
        var tail_start: usize = count;
        var can_prune_last = false;
        if (self.prune_last_layer and state_flags != 2 and self.text_layers.len > 0) {
            if (inp_seg_slice) |segs| {
                var v_end: usize = @min(prompt_end_in_slice, segs.len);
                for (segs, 0..) |sv, idx| {
                    const seg: Segment = @enumFromInt(sv);
                    if (seg == .frame or seg == .fovea) {
                        v_end = @max(v_end, idx + 1);
                    }
                }
                const tail_cnt: usize = @as(usize, c.status_token_count) + @as(usize, c.shared_action_token_count);
                const t_start: usize = if (count > tail_cnt) count - tail_cnt else count;
                if (c.head_dim == 256 and t_start > v_end + 4 and self.text_layers[self.text_layers.len - 1].attn == .full) {
                    vis_end = v_end;
                    tail_start = t_start;
                    can_prune_last = true;
                }
            }
        }

        const cmd = backend.mc_cmd_begin(self.mc) orelse return error.MetalCommandFailed;
        for (self.text_layers, 0..) |layer, li| {
            backend.mc_cmd_dexter_rmsnorm_h(cmd, self.x, layer.input_ln, self.xn_h, B, d, c.rms_eps);
            if (can_prune_last and li + 1 == self.text_layers.len) {
                const f = layer.attn.full;
                const kc = self.fa_k_caches[li].?;
                const vc = self.fa_v_caches[li].?;
                backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, f.qkv_proj, self.xn_h, 0, self.fa_qkv_raw, 0, null, null, fa_total, d, B, 0);
                backend.mc_cmd_dexter_qk_mrope_h(cmd, self.fa_qkv_raw, self.fa_qkv_raw, self.fa_qkv_raw, f.q_norm, f.k_norm, self.fa_cos, self.fa_sin, self.fa_q, kc, vc, self.fa_gate, c.n_head, c.n_kv, c.head_dim, B, c.rotary_dim, c.rms_eps, 1, kv_offset);
                const spans = [2][2]usize{
                    .{ 0, vis_end },
                    .{ tail_start, count - tail_start },
                };
                for (spans) |sp| {
                    const row_off = sp[0];
                    const len = sp[1];
                    if (len == 0) continue;
                    const len_u32: u32 = @intCast(len);
                    const x_off = row_off * d * 4;
                    const xn_h_off = row_off * d * 2;
                    const fa_off = row_off * c.n_head * c.head_dim * 2;
                    const mlp_gu_off = row_off * 2 * c.inter * 4;
                    const mlp_gate_off = row_off * c.inter * 2;
                    const xn_out_off = (start_pos + row_off) * d * 4;
                    const q_off_span: u32 = q_offset + @as(u32, @intCast(row_off));

                    backend.mc_cmd_dexter_qsa_attn_fast_off(cmd, self.fa_q, fa_off, kc, vc, self.fa_gate, fa_off, self.fa_out_h, fa_off, len_u32, c.n_head, c.n_kv, c.head_dim, fa_scale, 1, q_off_span);
                    backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, f.o_proj, self.fa_out_h, fa_off, self.x, x_off, null, null, d, c.n_head * c.head_dim, len_u32, 2);
                    backend.mc_cmd_dexter_rmsnorm_h_off(cmd, self.x, x_off, layer.post_ln, self.xn_h, xn_h_off, len_u32, d, c.rms_eps);
                    backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, layer.mlp_gate_up, self.xn_h, xn_h_off, self.mlp_gu, mlp_gu_off, null, null, 2 * c.inter, d, len_u32, 0);
                    backend.mc_cmd_dexter_swiglu_split_h_off(cmd, self.mlp_gu, mlp_gu_off, self.mlp_gate_h, mlp_gate_off, len_u32, c.inter);
                    backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, layer.mlp_down, self.mlp_gate_h, mlp_gate_off, self.x, x_off, null, null, d, c.inter, len_u32, 2);
                    backend.mc_cmd_rmsnorm_b(cmd, self.x, x_off, self.final_norm_w, self.xn, xn_out_off, d, c.rms_eps, 1, len_u32);
                }
                continue;
            }
            switch (layer.attn) {
                .linear => |g| {
                    const cs = if (use_fov_slot) self.gdn_conv_states_fov[li].? else self.gdn_conv_states[li].?;
                    const ss = if (use_fov_slot) self.gdn_s_states_fov[li].? else self.gdn_s_states[li].?;
                    const cs_mid: ?*MetalBuf = if (save_mid_len >= 16) self.gdn_conv_states_fov[li] else null;
                    const ss_mid: ?*MetalBuf = if (save_mid_len >= 16) self.gdn_s_states_fov[li] else null;
                    const save_mid_u32: u32 = @intCast(save_mid_len);
                    const save_mid_chunks: u32 = @intCast(save_mid_len / 16);
                    backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, g.in_proj_all, self.xn_h, 0, self.gdn_in_all, 0, null, null, gdn_total, d, B, 0);
                    backend.mc_cmd_dexter_gdn_conv_silu(cmd, self.gdn_in_all, g.conv_w, self.gdn_conv_out, cw, B, gdn_total, cs, state_flags, cs_mid, save_mid_u32);
                    if (c.linear_v_dim == 128) {
                        backend.mc_cmd_dexter_gdn_prefill_fast(
                            cmd,
                            self.gdn_conv_out,
                            self.gdn_in_all,
                            self.gdn_in_all,
                            g.dt_bias,
                            g.ssm_a,
                            g.norm_w,
                            self.gdn_out,
                            self.gdn_out_h,
                            self.gdn_wy_w,
                            self.gdn_wy_u0,
                            self.gdn_wy_qdec,
                            self.gdn_wy_kdec,
                            self.gdn_wy_m,
                            self.gdn_wy_decay,
                            c.linear_k_heads,
                            c.linear_v_heads,
                            c.linear_v_dim,
                            B,
                            c.rms_eps,
                            gdn_qscale,
                            gdn_total,
                            cw,
                            gdn_total,
                            cw + vw,
                            ss,
                            state_flags,
                            ss_mid,
                            save_mid_chunks,
                        );
                    } else {
                        return error.UnsupportedLinearDim;
                    }
                    // Fused residual add directly into FP32 self.x
                    backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, g.out_proj, self.gdn_out_h, 0, self.x, 0, null, null, d, vw, B, 2);
                },
                .full => |f| {
                    const kc = self.fa_k_caches[li].?;
                    const vc = self.fa_v_caches[li].?;
                    backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, f.qkv_proj, self.xn_h, 0, self.fa_qkv_raw, 0, null, null, fa_total, d, B, 0);
                    if (c.head_dim == 256) {
                        backend.mc_cmd_dexter_qk_mrope_h(
                            cmd,
                            self.fa_qkv_raw,
                            self.fa_qkv_raw,
                            self.fa_qkv_raw,
                            f.q_norm,
                            f.k_norm,
                            self.fa_cos,
                            self.fa_sin,
                            self.fa_q,
                            kc,
                            vc,
                            self.fa_gate,
                            c.n_head,
                            c.n_kv,
                            c.head_dim,
                            B,
                            c.rotary_dim,
                            c.rms_eps,
                            1,
                            kv_offset,
                        );
                        backend.mc_cmd_dexter_qsa_attn_fast(cmd, self.fa_q, kc, vc, self.fa_gate, self.fa_out_h, B, c.n_head, c.n_kv, c.head_dim, fa_scale, 1, q_offset);
                        backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, f.o_proj, self.fa_out_h, 0, self.x, 0, null, null, d, c.n_head * c.head_dim, B, 2);
                    } else {
                        backend.mc_cmd_dexter_qk_mrope(
                            cmd,
                            self.fa_qkv_raw,
                            self.fa_qkv_raw,
                            self.fa_qkv_raw,
                            f.q_norm,
                            f.k_norm,
                            self.fa_cos,
                            self.fa_sin,
                            self.fa_q,
                            kc,
                            vc,
                            self.fa_gate,
                            c.n_head,
                            c.n_kv,
                            c.head_dim,
                            B,
                            c.rotary_dim,
                            c.rms_eps,
                            1,
                            kv_offset,
                        );
                        backend.mc_cmd_qsa_attn(
                            cmd,
                            self.fa_q,
                            kc,
                            vc,
                            self.fa_pos,
                            self.fa_out,
                            self.fa_gate,
                            c.n_head,
                            c.n_kv,
                            c.head_dim,
                            B,
                            MAX_SEQ,
                            fa_scale,
                            1,
                        );
                        backend.mc_cmd_dexter_gemm_f16_ex(cmd, f.o_proj, self.fa_out, 0, self.x, 0, null, d, c.n_head * c.head_dim, B, 2);
                    }
                },
            }
            backend.mc_cmd_dexter_rmsnorm_h(cmd, self.x, layer.post_ln, self.xn_h, B, d, c.rms_eps);
            backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, layer.mlp_gate_up, self.xn_h, 0, self.mlp_gu, 0, null, null, 2 * c.inter, d, B, 0);
            backend.mc_cmd_dexter_swiglu_split_h(cmd, self.mlp_gu, self.mlp_gate_h, B, c.inter);
            backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, layer.mlp_down, self.mlp_gate_h, 0, self.x, 0, null, null, d, c.inter, B, 2);
        }
        if (!can_prune_last) {
            backend.mc_cmd_rmsnorm_b(cmd, self.x, 0, self.final_norm_w, self.xn, start_pos * d * 4, d, c.rms_eps, 1, B);
        }
        if (state_flags == 2) {
            backend.mc_cmd_copy_f32(cmd, self.xn, 0, self.cached_xn_prefix, 0, B * d);
        }
        if (save_mid_len >= 16) {
            backend.mc_cmd_copy_f32(cmd, self.xn, start_pos * d * 4, self.cached_xn_prefix, start_pos * d * 4, @intCast(save_mid_len * d));
        }
        var err: c_int = 0;
        _ = backend.mc_cmd_commit_and_wait(cmd, &err);
        if (err != 0) return error.MetalCommandFailed;
        return backend.mc_now_ms() - t_dec0;
    }

    pub fn forwardPrefix(self: *DexterEngine, inp: PrefixInput) !DexterResult {
        const t_total0 = backend.mc_now_ms();
        const c = self.cfg;
        const seq_len = inp.segment.len;
        if (seq_len == 0 or seq_len > MAX_SEQ) return error.InvalidSeqLen;
        const d = c.hidden;

        const pin_dim = c.patchInputDim();
        const frame_needed_len = @as(usize, inp.frame.patch_h) * @as(usize, inp.frame.patch_w) * pin_dim;

        // 1. Cross-prompt ViT frame cache (canonical content hash + optional delta client key)
        var vit_frame_ms: f64 = 0.0;
        var vit_frame_hit = false;
        var frame_hash: u64 = 0;
        if (self.cache_enabled) {
            if (inp.frame.patches.len >= frame_needed_len) {
                frame_hash = computeImageContentHash(inp.frame);
                const frame_hit = self.vit_frame_valid and self.vit_frame_hash == frame_hash and
                    self.vit_frame_ph == inp.frame.patch_h and self.vit_frame_pw == inp.frame.patch_w;
                if (frame_hit) {
                    vit_frame_hit = true;
                    if (inp.frame_key) |fk| self.vit_frame_client_key = fk;
                } else {
                    self.vit_frame_valid = false;
                    vit_frame_ms = try self.encodeVision(inp.frame, self.vit_frame_out);
                    self.vit_frame_valid = true;
                    self.vit_frame_hash = frame_hash;
                    self.vit_frame_client_key = inp.frame_key;
                    self.vit_frame_ph = inp.frame.patch_h;
                    self.vit_frame_pw = inp.frame.patch_w;
                }
            } else if (self.vit_frame_valid and inp.frame_key != null and self.vit_frame_client_key != null and
                self.vit_frame_client_key.? == inp.frame_key.? and
                self.vit_frame_ph == inp.frame.patch_h and self.vit_frame_pw == inp.frame.patch_w)
            {
                vit_frame_hit = true;
                frame_hash = self.vit_frame_hash;
            } else {
                return error.MissingFramePatches;
            }
        } else {
            if (inp.frame.patches.len < frame_needed_len) return error.MissingFramePatches;
            vit_frame_ms = try self.encodeVision(inp.frame, self.vit_frame_out);
        }

        // 2. ViT fovea cache (when cursor & crop pixels stay identical)
        var vit_fovea_ms: f64 = 0.0;
        var vit_fovea_hit = false;
        var fovea_hash: u64 = 0;
        if (inp.fovea) |fv| {
            const fv_needed_len = @as(usize, fv.patch_h) * @as(usize, fv.patch_w) * pin_dim;
            if (self.cache_enabled) {
                if (fv.patches.len >= fv_needed_len) {
                    fovea_hash = computeImageContentHash(fv);
                    const fovea_vit_hit = self.vit_fovea_valid and self.vit_fovea_hash == fovea_hash and
                        self.vit_fovea_ph == fv.patch_h and self.vit_fovea_pw == fv.patch_w;
                    if (fovea_vit_hit) {
                        vit_fovea_hit = true;
                        if (inp.fovea_key) |fvk| self.vit_fovea_client_key = fvk;
                    } else {
                        self.vit_fovea_valid = false;
                        vit_fovea_ms = try self.encodeVision(fv, self.vit_fovea_out);
                        self.vit_fovea_valid = true;
                        self.vit_fovea_hash = fovea_hash;
                        self.vit_fovea_client_key = inp.fovea_key;
                        self.vit_fovea_ph = fv.patch_h;
                        self.vit_fovea_pw = fv.patch_w;
                    }
                } else if (self.vit_fovea_valid and inp.fovea_key != null and self.vit_fovea_client_key != null and
                    self.vit_fovea_client_key.? == inp.fovea_key.? and
                    self.vit_fovea_ph == fv.patch_h and self.vit_fovea_pw == fv.patch_w)
                {
                    vit_fovea_hit = true;
                    fovea_hash = self.vit_fovea_hash;
                } else {
                    return error.MissingFoveaPatches;
                }
            } else {
                if (fv.patches.len < fv_needed_len) return error.MissingFoveaPatches;
                vit_fovea_ms = try self.encodeVision(fv, self.vit_fovea_out);
            }
        }

        // 3. Two-level incremental decoder checkpoint:
        //    slot 0 = end of [prompt + frame] (`prefix_len`)
        //    slot 1 = mid-pass 16-chunk boundary inside [fovea] (`prefix_len + save_mid_len`)
        const prefix_len = findPrefixLen(inp);
        const can_cache = self.cache_enabled and prefix_len >= 16 and prefix_len < seq_len and c.head_dim == 256;
        const prefix_hash: u64 = if (can_cache) hashPrefixWithFrameKey(inp, prefix_len, frame_hash) else 0;
        const prefix_hit = can_cache and self.cache_valid and self.cache_prefix_len == prefix_len and self.cache_hash == prefix_hash;

        const suf_len = seq_len - prefix_len;
        const fovea_vis_end = findFoveaVisEnd(inp, prefix_len);
        const fovea_vis_rel = if (fovea_vis_end > prefix_len) fovea_vis_end - prefix_len else 0;
        const save_mid_len: usize = if (can_cache and fovea_vis_rel >= 16 and fovea_vis_end <= seq_len)
            (fovea_vis_rel / 16) * 16
        else
            0;
        const ckpt_pos = prefix_len + save_mid_len;
        const fov_seq_hash: u64 = if (save_mid_len >= 16)
            hashFoveaSlice(prefix_hash, fovea_hash, inp, prefix_len, ckpt_pos)
        else
            0;
        const fovea_hit = prefix_hit and save_mid_len >= 16 and
            self.fovea_cache_valid and self.fovea_cache_pos == ckpt_pos and self.fovea_cache_hash == fov_seq_hash and ckpt_pos < seq_len;

        var decoder_ms: f64 = 0.0;
        var cache_hit = false;
        if (fovea_hit) {
            cache_hit = true;
            const tail_len = seq_len - ckpt_pos;
            try self.gatherEmbeddingsRange(inp, ckpt_pos, tail_len);
            self.fillTextMropeTablesRange(inp.positions, ckpt_pos, tail_len);
            decoder_ms = try self.runDecoderSlice(
                ckpt_pos,
                tail_len,
                1,
                @intCast(ckpt_pos),
                @intCast(ckpt_pos),
                inp.segment[ckpt_pos..seq_len],
                0,
                true,
                0,
            );
            const xn_ptr: [*]f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.xn)));
            const cached_ptr: [*]const f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.cached_xn_prefix)));
            @memcpy(xn_ptr[0 .. ckpt_pos * d], cached_ptr[0 .. ckpt_pos * d]);
        } else if (prefix_hit) {
            cache_hit = true;
            self.fovea_cache_valid = false;
            try self.gatherEmbeddingsRange(inp, prefix_len, suf_len);
            self.fillTextMropeTablesRange(inp.positions, prefix_len, suf_len);
            decoder_ms = try self.runDecoderSlice(
                prefix_len,
                suf_len,
                1,
                @intCast(prefix_len),
                @intCast(prefix_len),
                inp.segment[prefix_len..seq_len],
                0,
                false,
                save_mid_len,
            );
            if (save_mid_len >= 16) {
                self.fovea_cache_valid = true;
                self.fovea_cache_hash = fov_seq_hash;
                self.fovea_cache_pos = ckpt_pos;
            }
            const xn_ptr: [*]f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.xn)));
            const cached_ptr: [*]const f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.cached_xn_prefix)));
            @memcpy(xn_ptr[0 .. prefix_len * d], cached_ptr[0 .. prefix_len * d]);
        } else if (can_cache) {
            self.cache_valid = false;
            self.fovea_cache_valid = false;
            try self.gatherEmbeddingsRange(inp, 0, prefix_len);
            self.fillTextMropeTablesRange(inp.positions, 0, prefix_len);
            decoder_ms += try self.runDecoderSlice(0, prefix_len, 2, 0, 0, inp.segment[0..prefix_len], inp.prompt_len, false, 0);
            self.cache_valid = true;
            self.cache_hash = prefix_hash;
            self.cache_prefix_len = prefix_len;

            try self.gatherEmbeddingsRange(inp, prefix_len, suf_len);
            self.fillTextMropeTablesRange(inp.positions, prefix_len, suf_len);
            decoder_ms += try self.runDecoderSlice(
                prefix_len,
                suf_len,
                1,
                @intCast(prefix_len),
                @intCast(prefix_len),
                inp.segment[prefix_len..seq_len],
                0,
                false,
                save_mid_len,
            );
            if (save_mid_len >= 16) {
                self.fovea_cache_valid = true;
                self.fovea_cache_hash = fov_seq_hash;
                self.fovea_cache_pos = ckpt_pos;
            }
        } else {
            self.cache_valid = false;
            self.fovea_cache_valid = false;
            try self.gatherEmbeddingsRange(inp, 0, seq_len);
            self.fillTextMropeTablesRange(inp.positions, 0, seq_len);
            decoder_ms = try self.runDecoderSlice(0, seq_len, 0, 0, 0, inp.segment[0..seq_len], inp.prompt_len, false, 0);
        }

        const t_heads0 = backend.mc_now_ms();
        const hidden_ptr: [*]const f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.xn)));
        const res = try self.evalHeads(hidden_ptr[0 .. seq_len * d], inp);
        const heads_ms = backend.mc_now_ms() - t_heads0;

        return .{
            .pointer_xy = res.pointer_xy,
            .task_status = res.task_status,
            .gesture = res.gesture,
            .gesture_probs = res.gesture_probs,
            .click_prob = res.click_prob,
            .actions = res.actions,
            .vit_frame_ms = vit_frame_ms,
            .vit_fovea_ms = vit_fovea_ms,
            .decoder_ms = decoder_ms,
            .heads_ms = heads_ms,
            .total_ms = backend.mc_now_ms() - t_total0,
            .cache_hit = cache_hit,
            .vit_frame_hit = vit_frame_hit,
            .vit_fovea_hit = vit_fovea_hit,
            .prefix_hit = prefix_hit,
            .fovea_slot1_hit = fovea_hit,
        };
    }

    pub fn hiddenSlice(self: *const DexterEngine, seq_len: usize) []const f32 {
        const ptr: [*]const f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.xn)));
        return ptr[0 .. seq_len * self.cfg.hidden];
    }

    fn profileWindow(self: *DexterEngine, label: []const u8, n_patches: u32, B: u32, q_offset: u32, iters: usize) !void {
        const c = self.cfg;
        const vd = c.vit_hidden;
        const pin = c.patchInputDim();
        const merged_n: u32 = n_patches / (c.vit_merge * c.vit_merge);
        const merged_dim: u32 = vd * c.vit_merge * c.vit_merge;
        const d = c.hidden;
        const cw = c.linearConvWidth();
        const vw = c.linearValWidth();
        const gdn_total = cw + vw + 2 * c.linear_v_heads;
        const fa_total = c.n_head * 2 * c.head_dim + 2 * c.n_kv * c.head_dim;
        const gdn_qscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.linear_k_dim)));
        const fa_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));

        var vit_gemm_ms: f64 = 0;
        var vit_attn_ms: f64 = 0;
        var vit_other_ms: f64 = 0;

        for (0..iters) |_| {
            {
                const t0 = backend.mc_now_ms();
                const cmd = backend.mc_cmd_begin(self.mc) orelse return error.MetalCommandFailed;
                for (self.vit_blocks) |blk| {
                    backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, blk.qkv_w, self.vit_norm_h, 0, self.vit_qkv, 0, null, null, 3 * vd, vd, n_patches, 0);
                    backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, blk.proj_w, self.vit_attn_out_h, 0, self.vit_x, 0, blk.proj_b, null, vd, vd, n_patches, 3);
                    backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, blk.fc1_w, self.vit_norm_h, 0, null, 0, blk.fc1_b, self.vit_mlp_h_f16, c.vit_inter, vd, n_patches, 5 | 16);
                    backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, blk.fc2_w, self.vit_mlp_h_f16, 0, self.vit_x, 0, blk.fc2_b, null, vd, c.vit_inter, n_patches, 3);
                }
                backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, self.merger_fc1_w, self.vit_norm_h, 0, null, 0, self.merger_fc1_b, self.vit_mlp_h_f16, merged_dim, merged_dim, merged_n, 9 | 16);
                backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, self.merger_fc2_w, self.vit_mlp_h_f16, 0, self.vit_frame_out, 0, self.merger_fc2_b, null, c.vit_out_hidden, merged_dim, merged_n, 1);
                var err: c_int = 0;
                _ = backend.mc_cmd_commit_and_wait(cmd, &err);
                if (err != 0) return error.MetalCommandFailed;
                vit_gemm_ms += backend.mc_now_ms() - t0;
            }
            {
                const t0 = backend.mc_now_ms();
                const cmd = backend.mc_cmd_begin(self.mc) orelse return error.MetalCommandFailed;
                for (0..self.vit_blocks.len) |_| {
                    backend.mc_cmd_dexter_vit_attn(cmd, self.vit_q, self.vit_k, self.vit_v, self.vit_attn_out_h, n_patches, c.vit_heads, c.vit_head_dim);
                }
                var err: c_int = 0;
                _ = backend.mc_cmd_commit_and_wait(cmd, &err);
                if (err != 0) return error.MetalCommandFailed;
                vit_attn_ms += backend.mc_now_ms() - t0;
            }
            {
                const t0 = backend.mc_now_ms();
                const cmd = backend.mc_cmd_begin(self.mc) orelse return error.MetalCommandFailed;
                backend.mc_cmd_dexter_gemm_f16_b(cmd, self.patch_embed_w, self.vit_patches, 0, self.vit_x, 0, vd, pin, n_patches);
                backend.mc_cmd_dexter_vit_add_pos(cmd, self.vit_x, self.patch_embed_b, self.pos_embed, self.vit_pos_idx, self.vit_pos_w, n_patches, vd);
                for (self.vit_blocks) |blk| {
                    backend.mc_cmd_dexter_vit_layernorm_h(cmd, self.vit_x, blk.norm1_w, blk.norm1_b, self.vit_norm_h, n_patches, vd, c.rms_eps);
                    if (c.vit_head_dim == 64) {
                        backend.mc_cmd_dexter_vit_qkv_rope_h(cmd, self.vit_qkv, blk.qkv_b, self.vit_cos, self.vit_sin, self.vit_q, self.vit_k, self.vit_v, n_patches, c.vit_heads, c.vit_head_dim);
                    } else {
                        backend.mc_cmd_dexter_vit_qkv_rope(cmd, self.vit_qkv, blk.qkv_b, self.vit_cos, self.vit_sin, self.vit_q, self.vit_k, self.vit_v, n_patches, c.vit_heads, c.vit_head_dim);
                    }
                    backend.mc_cmd_dexter_vit_layernorm_h(cmd, self.vit_x, blk.norm2_w, blk.norm2_b, self.vit_norm_h, n_patches, vd, c.rms_eps);
                }
                backend.mc_cmd_dexter_vit_layernorm_h(cmd, self.vit_x, self.merger_norm_w, self.merger_norm_b, self.vit_norm_h, n_patches, vd, c.rms_eps);
                var err: c_int = 0;
                _ = backend.mc_cmd_commit_and_wait(cmd, &err);
                if (err != 0) return error.MetalCommandFailed;
                vit_other_ms += backend.mc_now_ms() - t0;
            }
        }

        var dec_gemm_ms: f64 = 0;
        var dec_gdn_sram_ms: f64 = 0;
        var dec_gdn_conv_ms: f64 = 0;
        var dec_qsa_attn_ms: f64 = 0;
        var dec_other_ms: f64 = 0;
        var dec_e2e_ms: f64 = 0;

        for (0..iters) |_| {
            {
                const t0 = backend.mc_now_ms();
                const cmd = backend.mc_cmd_begin(self.mc) orelse return error.MetalCommandFailed;
                for (self.text_layers) |layer| {
                    switch (layer.attn) {
                        .linear => |g| {
                            backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, g.in_proj_all, self.xn_h, 0, self.gdn_in_all, 0, null, null, gdn_total, d, B, 0);
                            backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, g.out_proj, self.gdn_out_h, 0, self.x, 0, null, null, d, vw, B, 2);
                        },
                        .full => |fl| {
                            backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, fl.qkv_proj, self.xn_h, 0, self.fa_qkv_raw, 0, null, null, fa_total, d, B, 0);
                            backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, fl.o_proj, self.fa_out_h, 0, self.x, 0, null, null, d, c.n_head * c.head_dim, B, 2);
                        },
                    }
                    backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, layer.mlp_gate_up, self.xn_h, 0, self.mlp_gu, 0, null, null, 2 * c.inter, d, B, 0);
                    backend.mc_cmd_dexter_gemm_f16_h_ex(cmd, layer.mlp_down, self.mlp_gate_h, 0, self.x, 0, null, null, d, c.inter, B, 2);
                }
                var err: c_int = 0;
                _ = backend.mc_cmd_commit_and_wait(cmd, &err);
                if (err != 0) return error.MetalCommandFailed;
                dec_gemm_ms += backend.mc_now_ms() - t0;
            }
            {
                const t0 = backend.mc_now_ms();
                const cmd = backend.mc_cmd_begin(self.mc) orelse return error.MetalCommandFailed;
                for (self.text_layers) |layer| {
                    switch (layer.attn) {
                        .linear => |g| backend.mc_cmd_dexter_gdn_prefill_fast(cmd, self.gdn_conv_out, self.gdn_in_all, self.gdn_in_all, g.dt_bias, g.ssm_a, g.norm_w, self.gdn_out, self.gdn_out_h, self.gdn_wy_w, self.gdn_wy_u0, self.gdn_wy_qdec, self.gdn_wy_kdec, self.gdn_wy_m, self.gdn_wy_decay, c.linear_k_heads, c.linear_v_heads, c.linear_v_dim, B, c.rms_eps, gdn_qscale, gdn_total, cw, gdn_total, cw + vw, null, 0, null, 0),
                        .full => {},
                    }
                }
                var err: c_int = 0;
                _ = backend.mc_cmd_commit_and_wait(cmd, &err);
                if (err != 0) return error.MetalCommandFailed;
                dec_gdn_sram_ms += backend.mc_now_ms() - t0;
            }
            {
                const t0 = backend.mc_now_ms();
                const cmd = backend.mc_cmd_begin(self.mc) orelse return error.MetalCommandFailed;
                for (self.text_layers) |layer| {
                    switch (layer.attn) {
                        .linear => |g| backend.mc_cmd_dexter_gdn_conv_silu(cmd, self.gdn_in_all, g.conv_w, self.gdn_conv_out, cw, B, gdn_total, null, 0, null, 0),
                        .full => {},
                    }
                }
                var err: c_int = 0;
                _ = backend.mc_cmd_commit_and_wait(cmd, &err);
                if (err != 0) return error.MetalCommandFailed;
                dec_gdn_conv_ms += backend.mc_now_ms() - t0;
            }
            {
                const t0 = backend.mc_now_ms();
                const cmd = backend.mc_cmd_begin(self.mc) orelse return error.MetalCommandFailed;
                for (self.text_layers) |layer| {
                    switch (layer.attn) {
                        .full => backend.mc_cmd_dexter_qsa_attn_fast(cmd, self.fa_q, self.fa_k_cache, self.fa_v_cache, self.fa_gate, self.fa_out_h, B, c.n_head, c.n_kv, c.head_dim, fa_scale, 1, q_offset),
                        .linear => {},
                    }
                }
                var err: c_int = 0;
                _ = backend.mc_cmd_commit_and_wait(cmd, &err);
                if (err != 0) return error.MetalCommandFailed;
                dec_qsa_attn_ms += backend.mc_now_ms() - t0;
            }
            {
                const t0 = backend.mc_now_ms();
                const cmd = backend.mc_cmd_begin(self.mc) orelse return error.MetalCommandFailed;
                for (self.text_layers) |layer| {
                    backend.mc_cmd_dexter_rmsnorm_h(cmd, self.x, layer.input_ln, self.xn_h, B, d, c.rms_eps);
                    switch (layer.attn) {
                        .full => |fl| backend.mc_cmd_dexter_qk_mrope_h(cmd, self.fa_qkv_raw, self.fa_qkv_raw, self.fa_qkv_raw, fl.q_norm, fl.k_norm, self.fa_cos, self.fa_sin, self.fa_q, self.fa_k_cache, self.fa_v_cache, self.fa_gate, c.n_head, c.n_kv, c.head_dim, B, c.rotary_dim, c.rms_eps, 1, q_offset),
                        .linear => {},
                    }
                    backend.mc_cmd_dexter_rmsnorm_h(cmd, self.x, layer.post_ln, self.xn_h, B, d, c.rms_eps);
                    backend.mc_cmd_dexter_swiglu_split_h(cmd, self.mlp_gu, self.mlp_gate_h, B, c.inter);
                }
                backend.mc_cmd_rmsnorm_b(cmd, self.x, 0, self.final_norm_w, self.xn, 0, d, c.rms_eps, 1, B);
                var err: c_int = 0;
                _ = backend.mc_cmd_commit_and_wait(cmd, &err);
                if (err != 0) return error.MetalCommandFailed;
                dec_other_ms += backend.mc_now_ms() - t0;
            }
            dec_e2e_ms += try self.runDecoderSlice(q_offset, B, 0, q_offset, q_offset, null, 0, false, 0);
        }

        const nf: f64 = @floatFromInt(iters);
        const vg = vit_gemm_ms / nf;
        const va = vit_attn_ms / nf;
        const vo = vit_other_ms / nf;
        const vt = vg + va + vo;

        const dg = dec_gemm_ms / nf;
        const dgs = dec_gdn_sram_ms / nf;
        const dgc = dec_gdn_conv_ms / nf;
        const dqa = dec_qsa_attn_ms / nf;
        const dot = dec_other_ms / nf;
        const dt = dg + dgs + dgc + dqa + dot;
        const de2e = dec_e2e_ms / nf;

        std.debug.print(
            \\
            \\[dexter profile: {s}] (avg of {d} iters, gemm_mode={d}, vit N={d}, decoder B={d}, q_offset={d})
            \\  ViT (N={d}):
            \\    vit_gemm  = {d:7.2} ms ({d:5.1}%)
            \\    vit_attn  = {d:7.2} ms ({d:5.1}%)
            \\    vit_other = {d:7.2} ms ({d:5.1}%)
            \\    vit_sum   = {d:7.2} ms
            \\  Decoder (B={d}):
            \\    dec_gemm     = {d:7.2} ms ({d:5.1}%)
            \\    dec_gdn_sram = {d:7.2} ms ({d:5.1}%)
            \\    dec_gdn_conv = {d:7.2} ms ({d:5.1}%)
            \\    dec_qsa_attn = {d:7.2} ms ({d:5.1}%)
            \\    dec_other    = {d:7.2} ms ({d:5.1}%)
            \\    dec_sum      = {d:7.2} ms (single-pass e2e = {d:7.2} ms)
            \\
        ,
            .{
                label,     iters,     backend.mc_get_dexter_gemm_mode(self.mc), n_patches, B, q_offset,
                n_patches,
                vg,        100.0 * vg / vt,
                va,        100.0 * va / vt,
                vo,        100.0 * vo / vt,
                vt,
                B,
                dg,        100.0 * dg / dt,
                dgs,       100.0 * dgs / dt,
                dgc,       100.0 * dgc / dt,
                dqa,       100.0 * dqa / dt,
                dot,       100.0 * dot / dt,
                dt,        de2e,
            },
        );
    }

    pub fn profileStep(self: *DexterEngine, inp: PrefixInput) !void {
        const seq_len = inp.segment.len;
        const B: u32 = @intCast(seq_len);
        const n_patches: u32 = inp.frame.patch_h * inp.frame.patch_w;

        // Warmup full step + suffix
        _ = try self.forwardPrefix(inp);
        _ = try self.forwardPrefix(inp);
        try self.profileWindow("cold-full", n_patches, B, 0, 5);
        // Match the 192px runner packet: two vision tags, 36 fovea tokens,
        // 8 states, two 7-token timestamps, 4 heads. Chrome prompt + 864x576 frame.
        const suffix = 2 + 36 + 8 + 2 * 7 + 4;
        const prefix = 8 + 2 + 27 * 18;
        self.fillVisionGridTables(12, 12);
        try self.profileWindow("suffix-192-36tok", 144, suffix, prefix, 10);
    }

    fn layerNormNoAffine(x: []const f32, out: []f32) void {
        const n = @as(f32, @floatFromInt(x.len));
        var mean: f32 = 0;
        for (x) |v| mean += v;
        mean /= n;
        var var_acc: f32 = 0;
        for (x) |v| {
            const diff = v - mean;
            var_acc += diff * diff;
        }
        const inv = 1.0 / @sqrt(var_acc / n + 1e-5);
        for (x, 0..) |v, i| out[i] = (v - mean) * inv;
    }

    fn linearF32(w: []const f32, b: []const f32, x: []const f32, out: []f32) void {
        const k = x.len;
        for (out, 0..) |*y, m| {
            var acc = b[m];
            const wrow = w[m * k .. (m + 1) * k];
            for (0..k) |j| acc += wrow[j] * x[j];
            y.* = acc;
        }
    }

    fn evalHeads(self: *DexterEngine, hidden: []const f32, inp: PrefixInput) !struct {
        pointer_xy: [2]f32,
        task_status: [3]f32,
        gesture: StepGesture,
        gesture_probs: [7]f32,
        click_prob: f32,
        actions: [4][5]f32,
    } {
        const c = self.cfg;
        const d: usize = c.hidden;
        const seq_len = inp.segment.len;
        const hp: usize = c.pointer_hidden;

        const status_cnt = c.status_token_count;
        const act_cnt = c.shared_action_token_count;
        const status_from_end = status_cnt + act_cnt;
        const act_from_end = act_cnt;

        const status_hid = hidden[(seq_len - status_from_end) * d .. (seq_len - status_from_end + status_cnt) * d];
        const action_hid = hidden[(seq_len - act_from_end) * d .. (seq_len - act_from_end + act_cnt) * d];

        // 1. TaskStatusHead
        var status_logits: [3]f32 = undefined;
        linearF32(self.status_w, self.status_b, status_hid, &status_logits);
        const s_max = @max(status_logits[0], @max(status_logits[1], status_logits[2]));
        var s_sum: f32 = 0;
        var task_status: [3]f32 = undefined;
        for (0..3) |i| {
            task_status[i] = @exp(status_logits[i] - s_max);
            s_sum += task_status[i];
        }
        for (0..3) |i| task_status[i] /= s_sum;

        // 2. StepExpert
        var gest_logits: [7]f32 = undefined;
        linearF32(self.step_w, self.step_b, action_hid, &gest_logits);
        const left_held = inp.newest_state_norm[2] > 0.0;
        if (left_held) {
            gest_logits[@intFromEnum(StepGesture.right_click)] = -std.math.inf(f32);
            gest_logits[@intFromEnum(StepGesture.scroll_up)] = -std.math.inf(f32);
            gest_logits[@intFromEnum(StepGesture.scroll_down)] = -std.math.inf(f32);
        }
        var best_g: usize = 0;
        for (1..7) |i| {
            if (gest_logits[i] > gest_logits[best_g]) best_g = i;
        }
        const gesture: StepGesture = @enumFromInt(best_g);
        var gesture_probs: [7]f32 = @splat(0);
        const g_max = gest_logits[best_g];
        var g_sum: f32 = 0;
        for (0..7) |i| {
            if (std.math.isFinite(gest_logits[i])) {
                gesture_probs[i] = @exp(gest_logits[i] - g_max);
                g_sum += gesture_probs[i];
            }
        }
        if (g_sum > 0) {
            for (0..7) |i| gesture_probs[i] /= g_sum;
        }
        const click_prob = gesture_probs[@intFromEnum(StepGesture.click)];

        // 3. PointerHead (on Metal GPU)
        const pos_dst: [*]f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.ptr_img_pos)));
        @memcpy(pos_dst[0 .. seq_len * 2], inp.image_positions[0 .. seq_len * 2]);
        const n_queries: u32 = @intCast(1 + inp.prompt_len);
        const inv_sqrt_hp: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hp)));

        const cmd = backend.mc_cmd_begin(self.mc) orelse return error.MetalCommandFailed;
        backend.mc_cmd_dexter_pointer_queries(
            cmd,
            self.xn,
            self.ptr_query_w,
            self.ptr_query_b,
            self.ptr_prompt_w,
            self.ptr_prompt_b,
            self.ptr_queries,
            @intCast(seq_len),
            @intCast(inp.prompt_len),
            c.hidden,
            @intCast(act_cnt),
            c.pointer_hidden,
            1e-5,
        );
        backend.mc_cmd_dexter_pointer_prep_keys(
            cmd,
            self.xn,
            self.ptr_img_pos,
            self.ptr_key_in,
            @intCast(seq_len),
            c.hidden,
            self.ptr_key_k_pad,
            1e-5,
        );
        backend.mc_cmd_dexter_gemm_f16_ex(
            cmd,
            self.ptr_key_w_f16,
            self.ptr_key_in,
            0,
            self.ptr_keys,
            0,
            self.ptr_key_b,
            c.pointer_hidden,
            self.ptr_key_k_pad,
            @intCast(seq_len),
            1,
        );
        backend.mc_cmd_dexter_pointer_lse(
            cmd,
            self.ptr_keys,
            self.ptr_queries,
            self.ptr_scores,
            @intCast(seq_len),
            n_queries,
            c.pointer_hidden,
            inv_sqrt_hp,
        );
        var err: c_int = 0;
        _ = backend.mc_cmd_commit_and_wait(cmd, &err);
        if (err != 0) return error.MetalCommandFailed;
        const scores_ptr: [*]const f32 = @ptrCast(@alignCast(backend.mc_buf_ptr(self.ptr_scores)));
        const scores = scores_ptr[0..seq_len];

        // Global-first pointer decode
        var best_full: ?usize = null;
        for (0..seq_len) |t| {
            if (@as(Segment, @enumFromInt(inp.segment[t])) == .frame) {
                if (best_full == null or scores[t] > scores[best_full.?]) best_full = t;
            }
        }
        const bf = best_full orelse return error.MissingFrameTokens;
        const cx = inp.image_positions[bf * 2 + 0];
        const cy = inp.image_positions[bf * 2 + 1];
        const sx = inp.image_sizes[bf * 2 + 0];
        const sy = inp.image_sizes[bf * 2 + 1];

        var low_x: f32 = std.math.inf(f32);
        var low_y: f32 = std.math.inf(f32);
        var high_x: f32 = -std.math.inf(f32);
        var high_y: f32 = -std.math.inf(f32);
        var has_crop = false;
        for (0..seq_len) |t| {
            if (@as(Segment, @enumFromInt(inp.segment[t])) == .fovea) {
                has_crop = true;
                const px = inp.image_positions[t * 2 + 0];
                const py = inp.image_positions[t * 2 + 1];
                const hx = inp.image_sizes[t * 2 + 0] * 0.5;
                const hy = inp.image_sizes[t * 2 + 1] * 0.5;
                low_x = @min(low_x, px - hx);
                low_y = @min(low_y, py - hy);
                high_x = @max(high_x, px + hx);
                high_y = @max(high_y, py + hy);
            }
        }
        const covered = has_crop and (cx >= low_x and cx < high_x and cy >= low_y and cy < high_y);

        var any_nearby = false;
        if (covered) {
            for (0..seq_len) |t| {
                if (@as(Segment, @enumFromInt(inp.segment[t])) == .fovea) {
                    const dx = @abs(inp.image_positions[t * 2 + 0] - cx);
                    const dy = @abs(inp.image_positions[t * 2 + 1] - cy);
                    if (dx <= 1.5 * sx and dy <= 1.5 * sy) {
                        any_nearby = true;
                        break;
                    }
                }
            }
        }

        const use_nearby = covered and any_nearby;
        var best_local: ?usize = null;
        for (0..seq_len) |t| {
            const seg: Segment = @enumFromInt(inp.segment[t]);
            const in_mask = if (use_nearby)
                (seg == .fovea and @abs(inp.image_positions[t * 2 + 0] - cx) <= 1.5 * sx and @abs(inp.image_positions[t * 2 + 1] - cy) <= 1.5 * sy)
            else
                (seg == .frame);
            if (in_mask and (best_local == null or scores[t] > scores[best_local.?])) {
                best_local = t;
            }
        }
        const bl = best_local.?;
        const c2x = inp.image_positions[bl * 2 + 0];
        const c2y = inp.image_positions[bl * 2 + 1];
        const s2x = inp.image_sizes[bl * 2 + 0];
        const s2y = inp.image_sizes[bl * 2 + 1];

        var max_loc: f32 = -std.math.inf(f32);
        for (0..seq_len) |t| {
            const seg: Segment = @enumFromInt(inp.segment[t]);
            const in_mask = if (use_nearby)
                (seg == .fovea and @abs(inp.image_positions[t * 2 + 0] - cx) <= 1.5 * sx and @abs(inp.image_positions[t * 2 + 1] - cy) <= 1.5 * sy)
            else
                (seg == .frame);
            if (!in_mask) continue;
            if (@abs(inp.image_positions[t * 2 + 0] - c2x) <= 1.5 * s2x and
                @abs(inp.image_positions[t * 2 + 1] - c2y) <= 1.5 * s2y and
                inp.image_sizes[t * 2 + 0] == s2x and inp.image_sizes[t * 2 + 1] == s2y)
            {
                if (scores[t] > max_loc) max_loc = scores[t];
            }
        }
        var sum_w: f32 = 0;
        var out_x: f32 = 0;
        var out_y: f32 = 0;
        for (0..seq_len) |t| {
            const seg: Segment = @enumFromInt(inp.segment[t]);
            const in_mask = if (use_nearby)
                (seg == .fovea and @abs(inp.image_positions[t * 2 + 0] - cx) <= 1.5 * sx and @abs(inp.image_positions[t * 2 + 1] - cy) <= 1.5 * sy)
            else
                (seg == .frame);
            if (!in_mask) continue;
            if (@abs(inp.image_positions[t * 2 + 0] - c2x) <= 1.5 * s2x and
                @abs(inp.image_positions[t * 2 + 1] - c2y) <= 1.5 * s2y and
                inp.image_sizes[t * 2 + 0] == s2x and inp.image_sizes[t * 2 + 1] == s2y)
            {
                const w = @exp(scores[t] - max_loc);
                sum_w += w;
                out_x += w * inp.image_positions[t * 2 + 0];
                out_y += w * inp.image_positions[t * 2 + 1];
            }
        }
        out_x /= sum_w;
        out_y /= sum_w;

        // 4. Decode 4-row action chunk in [0, 1] / [-1, 1] space
        const clamped_x = std.math.clamp(out_x, 0.0, 1.0);
        const clamped_y = std.math.clamp(out_y, 0.0, 1.0);
        var actions: [4][5]f32 = undefined;
        for (0..4) |row| {
            const first = row == 0;
            const left = (gesture == .hold or (first and (gesture != .up or left_held)) or (gesture == .double_click and row == 2)) and
                (gesture != .right_click and gesture != .scroll_up and gesture != .scroll_down);
            const right = (gesture == .right_click) and first;
            const scroll: f32 = if (first and gesture == .scroll_up) 1.0 else if (first and gesture == .scroll_down) -1.0 else 0.0;
            actions[row] = .{
                clamped_x,
                clamped_y,
                if (left) 1.0 else 0.0,
                if (right) 1.0 else 0.0,
                scroll,
            };
        }

        return .{
            .pointer_xy = .{ out_x, out_y },
            .task_status = task_status,
            .gesture = gesture,
            .gesture_probs = gesture_probs,
            .click_prob = click_prob,
            .actions = actions,
        };
    }
};
