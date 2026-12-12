//! CLI benchmark and parity runner for SteelmanLabs/Dexter-1-0.8B.

const std = @import("std");
const dex = @import("dexter_engine.zig");
const backend = @import("backend/backend.zig");

const DexterConfig = dex.DexterConfig;
const DexterEngine = dex.DexterEngine;
const PrefixInput = dex.PrefixInput;
const ImagePatchInput = dex.ImagePatchInput;
const Segment = dex.Segment;

extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
extern "c" fn write(fd: c_int, buf: *const anyopaque, count: usize) isize;

fn writeAllFd(fd: c_int, bytes: []const u8) void {
    var off: usize = 0;
    while (off < bytes.len) {
        const n = write(fd, bytes.ptr + off, bytes.len - off);
        if (n <= 0) break;
        off += @intCast(n);
    }
}

fn readExactFd(fd: c_int, buf: []u8) bool {
    var off: usize = 0;
    while (off < buf.len) {
        const n = read(fd, buf.ptr + off, buf.len - off);
        if (n <= 0) return false;
        off += @intCast(n);
    }
    return true;
}

fn readLineStdin(buf: []u8) ?[]const u8 {
    var len: usize = 0;
    while (len + 1 < buf.len) {
        var ch: u8 = 0;
        const n = read(0, @ptrCast(&ch), 1);
        if (n <= 0) {
            if (len == 0) return null;
            break;
        }
        if (ch == '\n') break;
        if (ch == '\r') continue;
        buf[len] = ch;
        len += 1;
    }
    return buf[0..len];
}

fn formatResultJson(out_buf: []u8, res: dex.DexterResult) ![]const u8 {
    const part1 = try std.fmt.bufPrint(
        out_buf,
        "{{\"pointer_xy\":[{d:.8},{d:.8}],\"task_status\":[{d:.8},{d:.8},{d:.8}],\"gesture\":{d}," ++
            "\"click_prob\":{d:.6},\"gesture_probs\":[{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6}],",
        .{
            res.pointer_xy[0],    res.pointer_xy[1],
            res.task_status[0],   res.task_status[1],   res.task_status[2],
            @intFromEnum(res.gesture),
            res.click_prob,
            res.gesture_probs[0], res.gesture_probs[1], res.gesture_probs[2], res.gesture_probs[3],
            res.gesture_probs[4], res.gesture_probs[5], res.gesture_probs[6],
        },
    );
    const part1b = try std.fmt.bufPrint(
        out_buf[part1.len..],
        "\"actions\":[" ++
            "[{d:.8},{d:.8},{d:.8},{d:.8},{d:.8}]," ++
            "[{d:.8},{d:.8},{d:.8},{d:.8},{d:.8}]," ++
            "[{d:.8},{d:.8},{d:.8},{d:.8},{d:.8}]," ++
            "[{d:.8},{d:.8},{d:.8},{d:.8},{d:.8}]],",
        .{
            res.actions[0][0], res.actions[0][1], res.actions[0][2], res.actions[0][3], res.actions[0][4],
            res.actions[1][0], res.actions[1][1], res.actions[1][2], res.actions[1][3], res.actions[1][4],
            res.actions[2][0], res.actions[2][1], res.actions[2][2], res.actions[2][3], res.actions[2][4],
            res.actions[3][0], res.actions[3][1], res.actions[3][2], res.actions[3][3], res.actions[3][4],
        },
    );
    const part2 = try std.fmt.bufPrint(
        out_buf[part1.len + part1b.len ..],
        "\"cache_hit\":{},\"vit_frame_hit\":{},\"vit_fovea_hit\":{},\"prefix_hit\":{},\"fovea_slot1_hit\":{}," ++
            "\"vit_frame_ms\":{d:.2},\"vit_fovea_ms\":{d:.2},\"decoder_ms\":{d:.2},\"heads_ms\":{d:.2},\"total_ms\":{d:.2}}}\n",
        .{
            res.cache_hit,    res.vit_frame_hit, res.vit_fovea_hit, res.prefix_hit, res.fovea_slot1_hit,
            res.vit_frame_ms, res.vit_fovea_ms,  res.decoder_ms,    res.heads_ms,   res.total_ms,
        },
    );
    return out_buf[0 .. part1.len + part1b.len + part2.len];
}

fn writeAllFile(path_z: [:0]const u8, bytes: []const u8) !void {
    const fd = open(path_z.ptr, 0x0601, @as(c_int, 0o644));
    if (fd < 0) return error.FileOpenFailed;
    defer _ = close(fd);
    var off: usize = 0;
    while (off < bytes.len) {
        const n = write(fd, bytes.ptr + off, bytes.len - off);
        if (n <= 0) return error.WriteFailed;
        off += @intCast(n);
    }
}

const ParsedPacket = struct {
    seq_len: usize,
    prompt_len: usize,
    n_states: usize,
    frame_h: u32,
    frame_w: u32,
    fovea_h: u32,
    fovea_w: u32,
    frame_key: ?u64,
    fovea_key: ?u64,
    newest_state_norm: [5]f32,
    token_ids: []const u32,
    segment: []const u8,
    index: []const u32,
    positions: [3][]const i32,
    image_positions: []const f32,
    image_sizes: []const f32,
    states_proj: []const f32,
    frame_patches: []const f32,
    fovea_patches: []const f32,

    fn parse(raw: []const u8, cfg: DexterConfig) !ParsedPacket {
        if (raw.len < 48) return error.InvalidFireBin;
        const is_delta = std.mem.eql(u8, raw[0..4], "DXFD");
        const is_full = std.mem.eql(u8, raw[0..4], "DXFR");
        if (!is_delta and !is_full) return error.InvalidFireBin;

        var off: usize = 4;
        const readU32 = struct {
            fn f(buf: []const u8, p: *usize) !u32 {
                if (p.* + 4 > buf.len) return error.InvalidFireBin;
                const v = std.mem.readInt(u32, buf[p.*..][0..4], .little);
                p.* += 4;
                return v;
            }
        }.f;
        const readU64 = struct {
            fn f(buf: []const u8, p: *usize) !u64 {
                if (p.* + 8 > buf.len) return error.InvalidFireBin;
                const v = std.mem.readInt(u64, buf[p.*..][0..8], .little);
                p.* += 8;
                return v;
            }
        }.f;

        var flags: u32 = 3;
        var frame_key: ?u64 = null;
        var fovea_key: ?u64 = null;
        if (is_delta) {
            flags = try readU32(raw, &off);
            const fk = try readU64(raw, &off);
            const fvk = try readU64(raw, &off);
            if (fk != 0) frame_key = fk;
            if (fvk != 0) fovea_key = fvk;
        }

        const seq_len: usize = try readU32(raw, &off);
        const prompt_len: usize = try readU32(raw, &off);
        const n_states: usize = try readU32(raw, &off);
        const frame_h = try readU32(raw, &off);
        const frame_w = try readU32(raw, &off);
        const fovea_h = try readU32(raw, &off);
        const fovea_w = try readU32(raw, &off);

        if (off + 20 > raw.len) return error.InvalidFireBin;
        var newest: [5]f32 = undefined;
        @memcpy(std.mem.sliceAsBytes(&newest), raw[off .. off + 20]);
        off += 20;

        const takeSlice = struct {
            fn f(comptime T: type, buf: []const u8, p: *usize, count: usize) ![]const T {
                const bytes = count * @sizeOf(T);
                if (p.* + bytes > buf.len) return error.InvalidFireBin;
                const ptr: [*]const T = @ptrCast(@alignCast(buf.ptr + p.*));
                p.* += bytes;
                return ptr[0..count];
            }
        }.f;

        const token_ids = try takeSlice(u32, raw, &off, seq_len);
        const segment = try takeSlice(u8, raw, &off, seq_len);
        off = std.mem.alignForward(usize, off, 4);
        if (off > raw.len) return error.InvalidFireBin;
        const index = try takeSlice(u32, raw, &off, seq_len);
        const pos0 = try takeSlice(i32, raw, &off, seq_len);
        const pos1 = try takeSlice(i32, raw, &off, seq_len);
        const pos2 = try takeSlice(i32, raw, &off, seq_len);
        const image_positions = try takeSlice(f32, raw, &off, seq_len * 2);
        const image_sizes = try takeSlice(f32, raw, &off, seq_len * 2);
        const states_proj = try takeSlice(f32, raw, &off, n_states * cfg.action_dim);
        const pin = cfg.patchInputDim();
        const frame_patches: []const f32 = if ((flags & 1) != 0)
            try takeSlice(f32, raw, &off, @as(usize, frame_h) * frame_w * pin)
        else
            &.{};
        const fovea_patches: []const f32 = if ((flags & 2) != 0 and fovea_h > 0 and fovea_w > 0)
            try takeSlice(f32, raw, &off, @as(usize, fovea_h) * fovea_w * pin)
        else
            &.{};

        return .{
            .seq_len = seq_len,
            .prompt_len = prompt_len,
            .n_states = n_states,
            .frame_h = frame_h,
            .frame_w = frame_w,
            .fovea_h = fovea_h,
            .fovea_w = fovea_w,
            .frame_key = frame_key,
            .fovea_key = fovea_key,
            .newest_state_norm = newest,
            .token_ids = token_ids,
            .segment = segment,
            .index = index,
            .positions = .{ pos0, pos1, pos2 },
            .image_positions = image_positions,
            .image_sizes = image_sizes,
            .states_proj = states_proj,
            .frame_patches = frame_patches,
            .fovea_patches = fovea_patches,
        };
    }

    fn toPrefixInput(self: *const ParsedPacket) PrefixInput {
        return .{
            .token_ids = self.token_ids,
            .states_proj = self.states_proj,
            .frame = .{ .patches = self.frame_patches, .patch_h = self.frame_h, .patch_w = self.frame_w },
            .fovea = if (self.fovea_h > 0 and self.fovea_w > 0)
                .{ .patches = self.fovea_patches, .patch_h = self.fovea_h, .patch_w = self.fovea_w }
            else
                null,
            .segment = self.segment,
            .index = self.index,
            .positions = self.positions,
            .image_positions = self.image_positions,
            .image_sizes = self.image_sizes,
            .prompt_len = self.prompt_len,
            .newest_state_norm = self.newest_state_norm,
            .frame_key = self.frame_key,
            .fovea_key = self.fovea_key,
        };
    }
};

const BinaryFire = struct {
    alloc: std.mem.Allocator,
    raw: []u8,
    pkt: ParsedPacket,

    fn load(alloc: std.mem.Allocator, path_z: [:0]const u8, cfg: DexterConfig) !BinaryFire {
        const raw = try backend.readEntireFile(alloc, path_z);
        errdefer alloc.free(raw);
        const pkt = try ParsedPacket.parse(raw, cfg);
        return .{
            .alloc = alloc,
            .raw = raw,
            .pkt = pkt,
        };
    }

    fn deinit(self: *BinaryFire) void {
        self.alloc.free(self.raw);
    }

    fn toPrefixInput(self: *const BinaryFire) PrefixInput {
        return self.pkt.toPrefixInput();
    }
};

fn runBench(alloc: std.mem.Allocator, warmup: usize, iters: usize, do_profile: bool, gemm_mode: ?c_int) !void {
    var cfg = try DexterConfig.initDefault(alloc);
    defer cfg.deinit(alloc);

    const t0 = backend.mc_now_ms();
    const eng = try DexterEngine.initSynthetic(alloc, cfg);
    defer eng.deinit();
    if (gemm_mode) |gm| eng.setGemmMode(gm);
    const load_ms = backend.mc_now_ms() - t0;

    // Realistic Dexter-1 prefix: 960x512 frame (32x60 -> 480 tok) + 672x672 fovea (42x42 -> 441 tok)
    // + 25 prompt tokens + 60 states + 4 head tokens = 1010 tokens
    const frame_ph: u32 = 32;
    const frame_pw: u32 = 60;
    const fovea_ph: u32 = 42;
    const fovea_pw: u32 = 42;
    const frame_toks: usize = (frame_ph / 2) * (frame_pw / 2); // 480
    const fovea_toks: usize = (fovea_ph / 2) * (fovea_pw / 2); // 441
    const prompt_len: usize = 25;
    const n_states: usize = 60;
    const n_head: usize = 4;
    const seq_len: usize = prompt_len + 2 + frame_toks + 2 + fovea_toks + n_states + n_head;

    const pin = cfg.patchInputDim();
    const frame_patches = try alloc.alloc(f32, frame_ph * frame_pw * pin);
    defer alloc.free(frame_patches);
    for (frame_patches, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 17)) * 0.05;

    const fovea_patches = try alloc.alloc(f32, fovea_ph * fovea_pw * pin);
    defer alloc.free(fovea_patches);
    for (fovea_patches, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 19)) * 0.05;

    const states_proj = try alloc.alloc(f32, n_states * cfg.action_dim);
    defer alloc.free(states_proj);
    @memset(states_proj, 0.1);

    const token_ids = try alloc.alloc(u32, seq_len);
    defer alloc.free(token_ids);
    const segment = try alloc.alloc(u8, seq_len);
    defer alloc.free(segment);
    const index = try alloc.alloc(u32, seq_len);
    defer alloc.free(index);
    const pos0 = try alloc.alloc(i32, seq_len);
    defer alloc.free(pos0);
    const pos1 = try alloc.alloc(i32, seq_len);
    defer alloc.free(pos1);
    const pos2 = try alloc.alloc(i32, seq_len);
    defer alloc.free(pos2);
    const img_pos = try alloc.alloc(f32, seq_len * 2);
    defer alloc.free(img_pos);
    const img_sz = try alloc.alloc(f32, seq_len * 2);
    defer alloc.free(img_sz);
    @memset(img_pos, 0.0);
    @memset(img_sz, 0.0);

    var cur: usize = 0;
    var text_i: u32 = 0;
    for (0..prompt_len) |i| {
        segment[cur] = @intFromEnum(Segment.text);
        index[cur] = text_i;
        token_ids[text_i] = @intCast(100 + i);
        pos0[cur] = @intCast(cur);
        pos1[cur] = @intCast(cur);
        pos2[cur] = @intCast(cur);
        text_i += 1;
        cur += 1;
    }
    // <vision_start> FRAME <vision_end>
    segment[cur] = @intFromEnum(Segment.text);
    index[cur] = text_i;
    token_ids[text_i] = 248053;
    pos0[cur] = @intCast(cur);
    pos1[cur] = @intCast(cur);
    pos2[cur] = @intCast(cur);
    text_i += 1;
    cur += 1;

    for (0..frame_toks) |i| {
        segment[cur] = @intFromEnum(Segment.frame);
        index[cur] = @intCast(i);
        pos0[cur] = 26;
        pos1[cur] = @intCast(26 + i / 30);
        pos2[cur] = @intCast(26 + i % 30);
        img_pos[cur * 2 + 0] = (@as(f32, @floatFromInt(i % 30)) + 0.5) / 30.0;
        img_pos[cur * 2 + 1] = (@as(f32, @floatFromInt(i / 30)) + 0.5) / 16.0;
        img_sz[cur * 2 + 0] = 1.0 / 30.0;
        img_sz[cur * 2 + 1] = 1.0 / 16.0;
        cur += 1;
    }
    segment[cur] = @intFromEnum(Segment.text);
    index[cur] = text_i;
    token_ids[text_i] = 248054;
    pos0[cur] = 60;
    pos1[cur] = 60;
    pos2[cur] = 60;
    text_i += 1;
    cur += 1;

    // <vision_start> FOVEA <vision_end>
    segment[cur] = @intFromEnum(Segment.text);
    index[cur] = text_i;
    token_ids[text_i] = 248053;
    pos0[cur] = 61;
    pos1[cur] = 61;
    pos2[cur] = 61;
    text_i += 1;
    cur += 1;

    for (0..fovea_toks) |i| {
        segment[cur] = @intFromEnum(Segment.fovea);
        index[cur] = @intCast(i);
        pos0[cur] = 35;
        pos1[cur] = @intCast(35 + i / 21);
        pos2[cur] = @intCast(35 + i % 21);
        img_pos[cur * 2 + 0] = 0.3 + (@as(f32, @floatFromInt(i % 21)) + 0.5) / 84.0;
        img_pos[cur * 2 + 1] = 0.3 + (@as(f32, @floatFromInt(i / 21)) + 0.5) / 84.0;
        img_sz[cur * 2 + 0] = 1.0 / 84.0;
        img_sz[cur * 2 + 1] = 1.0 / 84.0;
        cur += 1;
    }
    segment[cur] = @intFromEnum(Segment.text);
    index[cur] = text_i;
    token_ids[text_i] = 248054;
    pos0[cur] = 83;
    pos1[cur] = 83;
    pos2[cur] = 83;
    text_i += 1;
    cur += 1;

    for (0..n_states) |i| {
        segment[cur] = @intFromEnum(Segment.state);
        index[cur] = @intCast(i);
        pos0[cur] = 35;
        pos1[cur] = 40;
        pos2[cur] = 40;
        cur += 1;
    }
    for (0..n_head) |i| {
        segment[cur] = @intFromEnum(Segment.head);
        index[cur] = @intCast(i);
        pos0[cur] = @intCast(84 + i);
        pos1[cur] = @intCast(84 + i);
        pos2[cur] = @intCast(84 + i);
        cur += 1;
    }

    const inp = PrefixInput{
        .token_ids = token_ids,
        .states_proj = states_proj,
        .frame = .{ .patches = frame_patches, .patch_h = frame_ph, .patch_w = frame_pw },
        .fovea = .{ .patches = fovea_patches, .patch_h = fovea_ph, .patch_w = fovea_pw },
        .segment = segment,
        .index = index,
        .positions = .{ pos0, pos1, pos2 },
        .image_positions = img_pos,
        .image_sizes = img_sz,
        .prompt_len = prompt_len,
        .newest_state_norm = .{ 0.0, 0.0, -1.0, -1.0, -1.0 },
    };

    if (do_profile) {
        try eng.profileStep(inp);
        return;
    }

    eng.cache_enabled = false;
    for (0..warmup) |_| _ = try eng.forwardPrefix(inp);

    var sum_frame: f64 = 0;
    var sum_fovea: f64 = 0;
    var sum_dec: f64 = 0;
    var sum_heads: f64 = 0;
    var sum_tot: f64 = 0;
    for (0..iters) |_| {
        const res = try eng.forwardPrefix(inp);
        sum_frame += res.vit_frame_ms;
        sum_fovea += res.vit_fovea_ms;
        sum_dec += res.decoder_ms;
        sum_heads += res.heads_ms;
        sum_tot += res.total_ms;
    }
    const n: f64 = @floatFromInt(iters);
    const avg_tot = sum_tot / n;
    std.debug.print(
        "[dexter bench] load={d:.0}ms wired={d:.1}MiB seq={d} (frame=960x512 fovea=672x672)\n" ++
            "  vit_frame = {d:.2} ms\n" ++
            "  vit_fovea = {d:.2} ms\n" ++
            "  decoder   = {d:.2} ms\n" ++
            "  heads     = {d:.2} ms\n" ++
            "  TOTAL     = {d:.2} ms/step ({d:.2} Hz)\n",
        .{ load_ms, eng.wiredMB(), seq_len, sum_frame / n, sum_fovea / n, sum_dec / n, sum_heads / n, avg_tot, 1000.0 / avg_tot },
    );

    eng.cache_enabled = true;
    eng.cache_valid = false;
    _ = try eng.forwardPrefix(inp); // populate cache (miss)
    for (0..warmup) |_| _ = try eng.forwardPrefix(inp);

    var c_fovea: f64 = 0;
    var c_dec: f64 = 0;
    var c_heads: f64 = 0;
    var c_tot: f64 = 0;
    for (0..iters) |_| {
        const res = try eng.forwardPrefix(inp);
        c_fovea += res.vit_fovea_ms;
        c_dec += res.decoder_ms;
        c_heads += res.heads_ms;
        c_tot += res.total_ms;
    }
    const avg_c_tot = c_tot / n;
    std.debug.print(
        "[dexter bench] cached-prefix [prompt+frame] hit:\n" ++
            "  vit_frame = 0.00 ms (cached)\n" ++
            "  vit_fovea = {d:.2} ms\n" ++
            "  decoder   = {d:.2} ms\n" ++
            "  heads     = {d:.2} ms\n" ++
            "  TOTAL     = {d:.2} ms/step ({d:.2} Hz)\n",
        .{ c_fovea / n, c_dec / n, c_heads / n, avg_c_tot, 1000.0 / avg_c_tot },
    );
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    var args_it = try init.minimal.args.iterateAllocator(alloc);
    defer args_it.deinit();
    _ = args_it.next();

    var bench = false;
    var do_profile = false;
    var daemon = false;
    var no_cache = false;
    var warmup: usize = 3;
    var iters: usize = 10;
    var model_dir: ?[]const u8 = null;
    var fire_bin: ?[:0]const u8 = null;
    var dump_hidden: ?[:0]const u8 = null;
    var gemm_mode: ?c_int = null;
    var no_prune = false;

    while (args_it.next()) |a| {
        if (std.mem.eql(u8, a, "--bench")) {
            bench = true;
        } else if (std.mem.eql(u8, a, "--profile")) {
            do_profile = true;
        } else if (std.mem.eql(u8, a, "--daemon")) {
            daemon = true;
        } else if (std.mem.eql(u8, a, "--no-cache")) {
            no_cache = true;
        } else if (std.mem.eql(u8, a, "--no-prune")) {
            no_prune = true;
        } else if (std.mem.eql(u8, a, "--gemm-mode")) {
            gemm_mode = try std.fmt.parseInt(c_int, args_it.next() orelse break, 10);
        } else if (std.mem.eql(u8, a, "--warmup")) {
            warmup = try std.fmt.parseInt(usize, args_it.next() orelse break, 10);
        } else if (std.mem.eql(u8, a, "--iters")) {
            iters = try std.fmt.parseInt(usize, args_it.next() orelse break, 10);
        } else if (std.mem.eql(u8, a, "--model")) {
            model_dir = args_it.next();
        } else if (std.mem.eql(u8, a, "--fire-bin")) {
            fire_bin = args_it.next();
        } else if (std.mem.eql(u8, a, "--dump-hidden")) {
            dump_hidden = args_it.next();
        }
    }

    if (bench or do_profile) {
        try runBench(alloc, warmup, iters, do_profile, gemm_mode);
        return;
    }

    const mdir = model_dir orelse {
        std.debug.print(
            "Usage:\n  inkling_dexter --bench [--warmup N] [--iters N] [--gemm-mode 0|1|2|3]\n  inkling_dexter --profile [--gemm-mode 0|1|2|3]\n  inkling_dexter --model <dir> --daemon [--no-cache] [--no-prune] [--gemm-mode 0|1|2|3]\n  inkling_dexter --model <dir> --fire-bin <path> [--dump-hidden <path>] [--no-prune] [--gemm-mode 0|1|2|3]\n",
            .{},
        );
        return;
    };

    if (daemon) {
        const eng = try DexterEngine.initFromDir(alloc, mdir);
        defer eng.deinit();
        eng.cache_enabled = !no_cache;
        eng.prune_last_layer = !no_prune;
        if (gemm_mode) |gm| eng.setGemmMode(gm);
        std.debug.print("[dexter daemon] ready wired={d:.1}MiB cache={}\n", .{ eng.wiredMB(), eng.cache_enabled });
        writeAllFd(1, "READY\n");

        var line_buf: [4096]u8 = undefined;
        var out_buf: [4096]u8 = undefined;
        var inline_u64 = try alloc.alloc(u64, 1);
        defer alloc.free(inline_u64);
        while (readLineStdin(&line_buf)) |raw_line| {
            const trimmed = std.mem.trim(u8, raw_line, " \t\r\n");
            if (trimmed.len == 0) continue;
            if (std.mem.eql(u8, trimmed, "QUIT")) break;
            if (std.mem.startsWith(u8, trimmed, "INLINE ")) {
                const len_str = std.mem.trim(u8, trimmed["INLINE ".len..], " \t");
                const byte_len = std.fmt.parseInt(usize, len_str, 10) catch {
                    writeAllFd(1, "{\"error\":\"bad_inline_len\"}\n");
                    continue;
                };
                if (byte_len == 0 or byte_len > 128 * 1024 * 1024) {
                    writeAllFd(1, "{\"error\":\"inline_len_range\"}\n");
                    continue;
                }
                const need_u64 = (byte_len + 7) / 8;
                if (need_u64 > inline_u64.len) {
                    inline_u64 = try alloc.realloc(inline_u64, need_u64);
                }
                const pkt_bytes = std.mem.sliceAsBytes(inline_u64)[0..byte_len];
                if (!readExactFd(0, pkt_bytes)) break;
                const pkt = ParsedPacket.parse(pkt_bytes, eng.cfg) catch {
                    writeAllFd(1, "{\"error\":\"parse_failed\"}\n");
                    continue;
                };
                const res = eng.forwardPrefix(pkt.toPrefixInput()) catch {
                    writeAllFd(1, "{\"error\":\"forward_failed\"}\n");
                    continue;
                };
                const json_line = try formatResultJson(&out_buf, res);
                writeAllFd(1, json_line);
                continue;
            }
            var path_z_buf: [4096]u8 = undefined;
            if (trimmed.len >= path_z_buf.len) {
                writeAllFd(1, "{\"error\":\"path_too_long\"}\n");
                continue;
            }
            @memcpy(path_z_buf[0..trimmed.len], trimmed);
            path_z_buf[trimmed.len] = 0;
            const path_z: [:0]const u8 = path_z_buf[0..trimmed.len :0];
            var fire = BinaryFire.load(alloc, path_z, eng.cfg) catch {
                writeAllFd(1, "{\"error\":\"load_failed\"}\n");
                continue;
            };
            defer fire.deinit();
            const res = eng.forwardPrefix(fire.toPrefixInput()) catch {
                writeAllFd(1, "{\"error\":\"forward_failed\"}\n");
                continue;
            };
            const json_line = try formatResultJson(&out_buf, res);
            writeAllFd(1, json_line);
        }
        return;
    }

    const fpath = fire_bin orelse return error.MissingFireBin;

    const eng = try DexterEngine.initFromDir(alloc, mdir);
    defer eng.deinit();
    eng.cache_enabled = !no_cache;
    eng.prune_last_layer = !no_prune and (dump_hidden == null);
    if (gemm_mode) |gm| eng.setGemmMode(gm);

    var fire = try BinaryFire.load(alloc, fpath, eng.cfg);
    defer fire.deinit();

    const res = try eng.forwardPrefix(fire.toPrefixInput());

    if (dump_hidden) |hpath| {
        const hid = eng.hiddenSlice(fire.pkt.seq_len);
        try writeAllFile(hpath, std.mem.sliceAsBytes(hid));
    }

    std.debug.print(
        "[dexter] wired={d:.1}MiB seq={d} vit_frame={d:.2}ms vit_fovea={d:.2}ms decoder={d:.2}ms heads={d:.2}ms total={d:.2}ms cache_hit={}\n",
        .{ eng.wiredMB(), fire.pkt.seq_len, res.vit_frame_ms, res.vit_fovea_ms, res.decoder_ms, res.heads_ms, res.total_ms, res.cache_hit },
    );

    var out_buf: [4096]u8 = undefined;
    const json_line = try formatResultJson(&out_buf, res);
    writeAllFd(1, json_line);
}
