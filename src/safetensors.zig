const std = @import("std");

extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn pread(fd: c_int, buf: *anyopaque, nbyte: usize, offset: i64) isize;
extern "c" fn fcntl(fd: c_int, cmd: c_int, ...) c_int;

const F_NOCACHE: c_int = 48; // macOS F_NOCACHE

fn preadExact(fd: c_int, buf: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < buf.len) {
        const n = pread(fd, buf.ptr + done, buf.len - done, @intCast(offset + done));
        if (n <= 0) return error.UnexpectedEof;
        done += @intCast(n);
    }
}

pub const DType = enum {
    u32,
    bf16,
    f16,
    f32,
    f64,
    i32,
    i64,
    u8,
    i8,
    bool_,
    unknown,

    pub fn parse(s: []const u8) DType {
        if (std.mem.eql(u8, s, "U32")) return .u32;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "F64")) return .f64;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "I8")) return .i8;
        if (std.mem.eql(u8, s, "BOOL")) return .bool_;
        return .unknown;
    }
};

pub const TensorEntry = struct {
    shard_idx: u16,
    dtype: DType,
    ndim: u8,
    shape: [4]u64,
    file_offset: u64, // absolute byte offset in shard file
    nbytes: u64,

    pub fn numel(self: TensorEntry) u64 {
        var n: u64 = 1;
        for (0..self.ndim) |i| n *= self.shape[i];
        return n;
    }
};

pub const SafetensorsBundle = struct {
    alloc: std.mem.Allocator,
    fds: std.ArrayListUnmanaged(c_int) = .empty,
    tensors: std.StringHashMapUnmanaged(TensorEntry) = .empty,
    name_arena: std.heap.ArenaAllocator,

    pub fn openFile(
        alloc: std.mem.Allocator,
        path_z: [:0]const u8,
        nocache: bool,
        skip_prefix: ?[]const u8,
    ) !SafetensorsBundle {
        var b = SafetensorsBundle{
            .alloc = alloc,
            .name_arena = std.heap.ArenaAllocator.init(alloc),
        };
        errdefer b.deinit();
        try b.addShard(path_z, nocache, skip_prefix);
        return b;
    }

    pub fn openDir(
        alloc: std.mem.Allocator,
        dir_path: []const u8,
        nocache: bool,
        skip_prefix: ?[]const u8,
    ) !SafetensorsBundle {
        var b = SafetensorsBundle{
            .alloc = alloc,
            .name_arena = std.heap.ArenaAllocator.init(alloc),
        };
        errdefer b.deinit();

        const trimmed = std.mem.trimEnd(u8, dir_path, "/");
        const idx_path = try std.fmt.allocPrintSentinel(alloc, "{s}/model.safetensors.index.json", .{trimmed}, 0);
        defer alloc.free(idx_path);

        const idx_fd = open(idx_path.ptr, 0);
        if (idx_fd >= 0) {
            defer _ = close(idx_fd);
            const idx_bytes = try readAllFd(alloc, idx_fd);
            defer alloc.free(idx_bytes);

            var parsed = try std.json.parseFromSlice(std.json.Value, alloc, idx_bytes, .{});
            defer parsed.deinit();

            const wmap = parsed.value.object.get("weight_map") orelse return error.InvalidIndexJson;
            if (wmap != .object) return error.InvalidIndexJson;

            // Collect unique shard filenames
            var seen: std.StringHashMapUnmanaged(void) = .empty;
            defer seen.deinit(alloc);
            var shards: std.ArrayListUnmanaged([]const u8) = .empty;
            defer shards.deinit(alloc);

            var it = wmap.object.iterator();
            while (it.next()) |e| {
                if (skip_prefix) |pfx| {
                    if (std.mem.startsWith(u8, e.key_ptr.*, pfx)) continue;
                }
                if (e.value_ptr.* != .string) continue;
                const fname = e.value_ptr.string;
                if (!seen.contains(fname)) {
                    try seen.put(alloc, fname, {});
                    try shards.append(alloc, fname);
                }
            }

            // Sort shard names for deterministic order
            std.mem.sort([]const u8, shards.items, {}, struct {
                fn lt(_: void, a: []const u8, c: []const u8) bool {
                    return std.mem.order(u8, a, c) == .lt;
                }
            }.lt);

            for (shards.items) |fname| {
                const full = try std.fmt.allocPrintSentinel(alloc, "{s}/{s}", .{ trimmed, fname }, 0);
                defer alloc.free(full);
                try b.addShard(full, nocache, skip_prefix);
            }
            return b;
        }

        // Fallback: single model.safetensors inside directory
        const single = try std.fmt.allocPrintSentinel(alloc, "{s}/model.safetensors", .{trimmed}, 0);
        defer alloc.free(single);
        try b.addShard(single, nocache, skip_prefix);
        return b;
    }

    pub fn deinit(self: *SafetensorsBundle) void {
        for (self.fds.items) |fd| {
            if (fd >= 0) _ = close(fd);
        }
        self.fds.deinit(self.alloc);
        self.tensors.deinit(self.alloc);
        self.name_arena.deinit();
    }

    pub fn get(self: *const SafetensorsBundle, name: []const u8) ?TensorEntry {
        return self.tensors.get(name);
    }

    pub fn count(self: *const SafetensorsBundle) usize {
        return self.tensors.count();
    }

    pub fn shardFd(self: *const SafetensorsBundle, shard_idx: u16) c_int {
        return self.fds.items[shard_idx];
    }

    pub fn readInto(self: *const SafetensorsBundle, entry: TensorEntry, dst: []u8) !void {
        if (dst.len != entry.nbytes) return error.SizeMismatch;
        try preadExact(self.fds.items[entry.shard_idx], dst, entry.file_offset);
    }

    pub fn readSlice(self: *const SafetensorsBundle, entry: TensorEntry, rel_offset: u64, dst: []u8) !void {
        if (rel_offset + dst.len > entry.nbytes) return error.OutOfBounds;
        try preadExact(self.fds.items[entry.shard_idx], dst, entry.file_offset + rel_offset);
    }

    pub fn readAlloc(self: *const SafetensorsBundle, alloc: std.mem.Allocator, entry: TensorEntry) ![]u8 {
        const buf = try alloc.alloc(u8, @intCast(entry.nbytes));
        errdefer alloc.free(buf);
        try self.readInto(entry, buf);
        return buf;
    }

    fn addShard(
        self: *SafetensorsBundle,
        path_z: [:0]const u8,
        nocache: bool,
        skip_prefix: ?[]const u8,
    ) !void {
        const fd = open(path_z.ptr, 0);
        if (fd < 0) return error.FileOpenFailed;
        errdefer _ = close(fd);
        if (nocache) {
            _ = fcntl(fd, F_NOCACHE, @as(c_int, 1));
        }

        var hdr_len_bytes: [8]u8 = undefined;
        try preadExact(fd, &hdr_len_bytes, 0);
        const hdr_len = std.mem.readInt(u64, &hdr_len_bytes, .little);
        if (hdr_len == 0 or hdr_len > 256 * 1024 * 1024) return error.InvalidSafetensorsHeader;

        const hdr_json = try self.alloc.alloc(u8, @intCast(hdr_len));
        defer self.alloc.free(hdr_json);
        try preadExact(fd, hdr_json, 8);

        var parsed = try std.json.parseFromSlice(std.json.Value, self.alloc, hdr_json, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidSafetensorsHeader;

        const shard_idx: u16 = @intCast(self.fds.items.len);
        const data_base: u64 = 8 + hdr_len;
        const arena_alloc = self.name_arena.allocator();

        var it = parsed.value.object.iterator();
        while (it.next()) |e| {
            const name = e.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            if (skip_prefix) |pfx| {
                if (std.mem.startsWith(u8, name, pfx)) continue;
            }
            if (e.value_ptr.* != .object) continue;
            const obj = e.value_ptr.object;

            const dtype_val = obj.get("dtype") orelse continue;
            const shape_val = obj.get("shape") orelse continue;
            const offs_val = obj.get("data_offsets") orelse continue;
            if (dtype_val != .string or shape_val != .array or offs_val != .array) continue;
            if (offs_val.array.items.len != 2) continue;

            const start: u64 = @intCast(offs_val.array.items[0].integer);
            const end: u64 = @intCast(offs_val.array.items[1].integer);
            if (end < start) return error.InvalidSafetensorsOffsets;

            var shape: [4]u64 = @splat(0);
            const ndim: u8 = @intCast(@min(shape_val.array.items.len, 4));
            for (0..ndim) |i| {
                shape[i] = @intCast(shape_val.array.items[i].integer);
            }

            const key_copy = try arena_alloc.dupe(u8, name);
            try self.tensors.put(self.alloc, key_copy, .{
                .shard_idx = shard_idx,
                .dtype = DType.parse(dtype_val.string),
                .ndim = ndim,
                .shape = shape,
                .file_offset = data_base + start,
                .nbytes = end - start,
            });
        }

        try self.fds.append(self.alloc, fd);
    }
};

fn readAllFd(alloc: std.mem.Allocator, fd: c_int) ![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(alloc);
    var tmp: [65536]u8 = undefined;
    var off: u64 = 0;
    while (true) {
        const n = pread(fd, &tmp, tmp.len, @intCast(off));
        if (n < 0) return error.ReadFailed;
        if (n == 0) break;
        const nu: usize = @intCast(n);
        try out.appendSlice(alloc, tmp[0..nu]);
        off += nu;
    }
    return out.toOwnedSlice(alloc);
}

extern "c" fn unlink(path: [*:0]const u8) c_int;
extern "c" fn write(fd: c_int, buf: *const anyopaque, count: usize) isize;

test "safetensors header parse and read" {
    const alloc = std.testing.allocator;
    const path: [:0]const u8 = "/tmp/inkling_test_st.safetensors";
    defer _ = unlink(path.ptr);

    // Create a minimal valid safetensors file with 2 tensors + __metadata__
    const header =
        \\{"__metadata__":{"format":"mlx"},"a.weight":{"dtype":"U32","shape":[2,3],"data_offsets":[0,24]},"b.scales":{"dtype":"BF16","shape":[2,1],"data_offsets":[24,28]},"vision_tower.skip":{"dtype":"BF16","shape":[1],"data_offsets":[28,30]}}
    ;
    var payload: [30]u8 = undefined;
    for (0..30) |i| payload[i] = @intCast((i * 7 + 3) & 0xFF);

    // O_WRONLY|O_CREAT|O_TRUNC on macOS = 0x0001 | 0x0200 | 0x0400 = 0x0601
    const wfd = open(path.ptr, 0x0601, @as(c_int, 0o644));
    try std.testing.expect(wfd >= 0);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, header.len, .little);
    try std.testing.expectEqual(@as(isize, 8), write(wfd, &len_le, 8));
    try std.testing.expectEqual(@as(isize, @intCast(header.len)), write(wfd, header.ptr, header.len));
    try std.testing.expectEqual(@as(isize, 30), write(wfd, &payload, 30));
    _ = close(wfd);

    var bundle = try SafetensorsBundle.openFile(alloc, path, false, "vision_tower.");
    defer bundle.deinit();

    try std.testing.expectEqual(@as(usize, 2), bundle.count());
    try std.testing.expect(bundle.get("vision_tower.skip") == null);

    const a = bundle.get("a.weight").?;
    try std.testing.expectEqual(DType.u32, a.dtype);
    try std.testing.expectEqual(@as(u8, 2), a.ndim);
    try std.testing.expectEqual(@as(u64, 2), a.shape[0]);
    try std.testing.expectEqual(@as(u64, 3), a.shape[1]);
    try std.testing.expectEqual(@as(u64, 24), a.nbytes);

    var buf: [24]u8 = undefined;
    try bundle.readInto(a, &buf);
    try std.testing.expectEqualSlices(u8, payload[0..24], &buf);

    var slice_buf: [4]u8 = undefined;
    try bundle.readSlice(a, 12, &slice_buf);
    try std.testing.expectEqualSlices(u8, payload[12..16], &slice_buf);

    const b = bundle.get("b.scales").?;
    try std.testing.expectEqual(DType.bf16, b.dtype);
    try std.testing.expectEqual(@as(u64, 4), b.nbytes);
}
