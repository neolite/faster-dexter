UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
SDK = $(shell xcrun --show-sdk-path)
CPU_CFLAGS = -O3 -mmacosx-version-min=15.0 -isysroot $(SDK)
CPU_LDFLAGS = -mmacosx-version-min=15.0 -isysroot $(SDK) -framework Accelerate -lpthread -lm
ZIG_TARGET = -target aarch64-macos.15.0
else
CPU_CFLAGS = -O3 -march=native
ifeq ($(USE_OPENBLAS),1)
CPU_CFLAGS += -DUSE_OPENBLAS
CPU_LDFLAGS = -lopenblas -lpthread -lm
else
CPU_LDFLAGS = -lpthread -lm
endif
ZIG_TARGET =
endif

.PHONY: all test bench clean

all: faster_dexter faster_dexter_cpu

METAL_KERNEL_MODULES = \
	src/kernels/metal/dexter_common.metal \
	src/kernels/metal/dexter_ops.metal \
	src/kernels/metal/dexter_gdn_fast.metal \
	src/kernels/metal/dexter_attn_gemm_fast.metal

BACKEND_DEPS = src/backend/backend.zig src/backend/metal.zig src/backend/cpu.zig src/backend/cuda.zig src/backend/vulkan.zig

src/metal_kernels.gen.metal: $(METAL_KERNEL_MODULES)
	cat $(METAL_KERNEL_MODULES) > $@

metal_compute.o: src/metal_compute.m src/metal_compute.h
	clang -O3 -fobjc-arc -mmacosx-version-min=15.0 -isysroot $(SDK) -c src/metal_compute.m -o metal_compute.o

dexter_run.o: src/dexter_run.zig src/dexter_engine.zig src/safetensors.zig $(BACKEND_DEPS) src/metal_kernels.gen.metal
	zig build-obj -lc -O ReleaseFast $(ZIG_TARGET) src/dexter_run.zig -femit-bin=dexter_run.o

dexter_cpu_compute.o: src/dexter_cpu_compute.c src/metal_compute.h
	clang $(CPU_CFLAGS) -c src/dexter_cpu_compute.c -o dexter_cpu_compute.o

faster_dexter: dexter_run.o metal_compute.o src/metal_kernels.gen.metal
	clang -O3 -mmacosx-version-min=15.0 -isysroot $(SDK) dexter_run.o metal_compute.o -framework Metal -framework MetalPerformanceShaders -framework Foundation -framework ImageIO -framework CoreGraphics -o faster_dexter

faster_dexter_cpu: dexter_run.o dexter_cpu_compute.o
	clang -O3 dexter_run.o dexter_cpu_compute.o $(CPU_LDFLAGS) -o faster_dexter_cpu

test:
	zig test -lc src/backend/backend.zig
	zig test -lc src/safetensors.zig
	node --test tests/dexter_capture.test.cjs

bench: faster_dexter
	./faster_dexter --bench --warmup 3 --iters 10

clean:
	rm -f metal_compute.o dexter_cpu_compute.o dexter_run.o src/metal_kernels.gen.metal faster_dexter faster_dexter_cpu
