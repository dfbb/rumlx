#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#import <dispatch/dispatch.h>

#include "metal_bridge.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

// ============================================================================
// Dynamic Metal 4 `mpp::tensor_ops` FragmentLayout probe (M1-M6 on macOS 26+)
// Ported from `3rd/mmh3/crates/mmh3-metal/native/runtime.swift:75-117,216-317`.
// ============================================================================

enum {
    RUMLX_FRAG_UNKNOWN = 0,
    RUMLX_FRAG_CONSECUTIVE = 1,
    RUMLX_FRAG_PAIRS = 2,
};

static const int kFragmentProbeValues = 4 * 3 * 32 * 33;

static NSString *const kFragmentProbeSource = @
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "using namespace mpp::tensor_ops;\n"
    "template <typename T> void put(device int *out, ushort lane, thread T &tensor) {\n"
    "    device int *o = out + lane * 33;\n"
    "    o[0] = int(tensor.get_capacity());\n"
    "    for (ushort i = 0; i < 16 && i < tensor.get_capacity(); ++i) {\n"
    "        auto index = tensor.get_multidimensional_index(i);\n"
    "        o[1 + i * 2] = int(index[0]);\n"
    "        o[2 + i * 2] = int(index[1]);\n"
    "    }\n"
    "}\n"
    "template <bool TRANSPOSE, typename A, typename B, typename C>\n"
    "void probe(device int *out, ushort lane) {\n"
    "    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, TRANSPOSE, true,\n"
    "                                              matmul2d_descriptor::mode::multiply_accumulate);\n"
    "    matmul2d<desc, execution_simdgroup> op;\n"
    "    auto left = op.template get_left_input_cooperative_tensor<A, B, C>();\n"
    "    auto right = op.template get_right_input_cooperative_tensor<A, B, C>();\n"
    "    auto destination = op.template get_destination_cooperative_tensor<\n"
    "        remove_addrspace_t<decltype(left)>, remove_addrspace_t<decltype(right)>, C>();\n"
    "    put(out, lane, left);\n"
    "    put(out + 32 * 33, lane, right);\n"
    "    put(out + 64 * 33, lane, destination);\n"
    "}\n"
    "kernel void fragment_probe(device int *out [[buffer(0)]],\n"
    "                           ushort lane [[thread_index_in_simdgroup]]) {\n"
    "    probe<true, half, half, float>(out, lane);\n"
    "    probe<false, half, half, float>(out + 96 * 33, lane);\n"
    "    probe<true, int8_t, int8_t, int>(out + 192 * 33, lane);\n"
    "    probe<false, int8_t, int8_t, int>(out + 288 * 33, lane);\n"
    "}\n";

static void fragment_expected_index(int layout,
                                    int role,
                                    int transposed,
                                    int lane,
                                    int i,
                                    int *out_x,
                                    int *out_y) {
    const int pairs = (layout == RUMLX_FRAG_PAIRS) ? 1 : 0;
    const int row = ((lane & 16) >> 2) | ((lane >> 1) & 3);
    const int column = pairs ? ((lane & 1) * 2 + ((lane >> 3) & 1) * 4)
                             : ((lane & 1) * 4 + ((lane >> 3) & 1) * 8);
    if (role == 0) {
        const int j = i & 3;
        *out_x = column + (pairs ? ((j & 1) + (j >> 1) * 8) : j);
        *out_y = row + (i >> 2) * 8;
        return;
    }
    const int f = pairs ? ((i >> 2) & 1) : (i >> 3);
    const int e = pairs ? (((i >> 3) << 2) | (i & 3)) : (i & 7);
    const int j = e & 3;
    const int ax = column + (pairs ? ((j & 1) + (j >> 1) * 8) : j);
    const int ay = row + (e >> 2) * 8;
    if (role == 1 && transposed) {
        if (pairs) {
            *out_x = ay;
            *out_y = ax + 16 * f;
        } else {
            *out_x = ax;
            *out_y = ay + 16 * f;
        }
        return;
    }
    *out_x = ax + 16 * f;
    *out_y = ay;
}

static int fragment_layout_matches(int layout, const int32_t *values) {
    for (int product = 0; product < 4; ++product) {
        const int transposed = (product % 2 == 0) ? 1 : 0;
        for (int role = 0; role < 3; ++role) {
            const int capacity = (role == 0) ? 8 : 16;
            for (int lane = 0; lane < 32; ++lane) {
                const int at = ((product * 3 + role) * 32 + lane) * 33;
                if (values[at] != capacity) {
                    return 0;
                }
                for (int i = 0; i < capacity; ++i) {
                    int ex = 0, ey = 0;
                    fragment_expected_index(layout, role, transposed, lane, i, &ex, &ey);
                    if (values[at + 1 + i * 2] != ex || values[at + 2 + i * 2] != ey) {
                        return 0;
                    }
                }
            }
        }
    }
    return 1;
}

static uint32_t probe_fragment_layout_uncached(id<MTLDevice> device, uint32_t arch_gen) {
    if (@available(macOS 26.0, *)) {
        if (![device supportsFamily:MTLGPUFamilyApple7]) {
            return RUMLX_FRAG_UNKNOWN;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion4_0;
        NSError *err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:kFragmentProbeSource
                                                  options:opts
                                                    error:&err];
        if (!lib) {
            // Safe fallback if runtime shader compilation is restricted.
            BOOL has_m4 = [device supportsFamily:MTLGPUFamilyMetal4];
            return (has_m4 && arch_gen >= 10) ? RUMLX_FRAG_CONSECUTIVE : RUMLX_FRAG_UNKNOWN;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"fragment_probe"];
        if (!fn) return RUMLX_FRAG_UNKNOWN;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) return RUMLX_FRAG_UNKNOWN;
        id<MTLBuffer> out = [device newBufferWithLength:(NSUInteger)(kFragmentProbeValues * sizeof(int32_t))
                                                options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> q = [device newCommandQueue];
        id<MTLCommandBuffer> cb = q ? [q commandBuffer] : nil;
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (!out || !enc) return RUMLX_FRAG_UNKNOWN;

        memset(out.contents, 0, (size_t)kFragmentProbeValues * sizeof(int32_t));
        [enc setComputePipelineState:pso];
        [enc setBuffer:out offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return RUMLX_FRAG_UNKNOWN;
        }
        const int32_t *vals = (const int32_t *)out.contents;
        if (fragment_layout_matches(RUMLX_FRAG_CONSECUTIVE, vals)) {
            return RUMLX_FRAG_CONSECUTIVE;
        }
        if (fragment_layout_matches(RUMLX_FRAG_PAIRS, vals)) {
            return RUMLX_FRAG_PAIRS;
        }
    }
    return RUMLX_FRAG_UNKNOWN;
}

static uint32_t probe_fragment_layout_cached(id<MTLDevice> device, uint32_t arch_gen) {
    static dispatch_once_t onceToken;
    static uint32_t cachedLayout = RUMLX_FRAG_UNKNOWN;
    static uint64_t cachedRegistryID = 0;
    dispatch_once(&onceToken, ^{
        cachedRegistryID = device.registryID;
        cachedLayout = probe_fragment_layout_uncached(device, arch_gen);
    });
    if (device.registryID == cachedRegistryID) {
        return cachedLayout;
    }
    return probe_fragment_layout_uncached(device, arch_gen);
}

static void fill_device_info(id<MTLDevice> device, rumlx_metal_device_info *info) {
    memset(info, 0, sizeof(*info));
    const char *name = device.name ? device.name.UTF8String : "unknown";
    snprintf(info->name, sizeof(info->name), "%s", name ? name : "unknown");
    info->recommended_max_working_set_size = (uint64_t)device.recommendedMaxWorkingSetSize;
    info->max_buffer_length = (uint64_t)device.maxBufferLength;

    uint32_t arch_gen = 0;
    for (int family = 15; family >= 1; --family) {
        MTLGPUFamily candidate = (MTLGPUFamily)(1000 + family);
        if ([device supportsFamily:candidate]) {
            arch_gen = (uint32_t)family;
            break;
        }
    }
    info->architecture_gen = arch_gen;

    // Dynamically probe `mpp::tensor_ops` cooperative-tensor layout on macOS 26+ Apple7+ GPUs
    // (unlocks M1-M4 with Pairs layout and M5/M6+ with Consecutive NAX layout).
    uint32_t layout = probe_fragment_layout_cached(device, arch_gen);
    info->fragment_layout = layout;
    info->has_metal4_nax = (layout != RUMLX_FRAG_UNKNOWN) ? 1u : 0u;
}

int rumlx_metal_probe(rumlx_metal_device_info *info, char *err_buf, size_t err_cap) {
    if (!info) {
        set_err(err_buf, err_cap, "null device info pointer");
        return 0;
    }
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            set_err(err_buf, err_cap, "no Metal GPU device available");
            return 0;
        }
        fill_device_info(device, info);
    }
    return 1;
}

@interface RumlxMetalContextObj : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLLibrary> baseLibrary;
@property(nonatomic, strong) id<MTLLibrary> naxLibrary;
@property(nonatomic, strong) id<MTLLibrary> naxRegLibrary;
@property(nonatomic, strong) NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
@property(nonatomic, strong) NSMutableDictionary<NSString *, MPSMatrixMultiplication *> *mpsProducts;
@property(nonatomic) rumlx_metal_device_info info;
@end

@implementation RumlxMetalContextObj
@end

@interface RumlxMetalStreamObj : NSObject
@property(nonatomic, strong) RumlxMetalContextObj *ctx;
@property(nonatomic, strong) id<MTLCommandBuffer> commandBuffer;
@property(nonatomic, strong) id<MTLComputeCommandEncoder> computeEncoder;
@property(nonatomic, strong) NSMutableArray<id<MTLCommandBuffer>> *pending;
@end

@implementation RumlxMetalStreamObj
@end

static id<MTLLibrary> load_metallib_from_bytes(id<MTLDevice> device,
                                               const uint8_t *bytes,
                                               size_t len,
                                               const char *label,
                                               char *err_buf,
                                               size_t err_cap) {
    if (!bytes || len == 0) {
        set_err(err_buf, err_cap, "empty %s metallib bytes", label);
        return nil;
    }
    dispatch_data_t data = dispatch_data_create(bytes, len, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    if (!data) {
        set_err(err_buf, err_cap, "failed to allocate dispatch_data for %s", label);
        return nil;
    }
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithData:data error:&err];
    if (!lib) {
        const char *msg = err ? err.localizedDescription.UTF8String : "unknown error";
        set_err(err_buf, err_cap, "failed to load %s metallib: %s", label, msg ? msg : "unknown");
        return nil;
    }
    return lib;
}

static id<MTLLibrary> compile_nax_reg_library_cached(id<MTLDevice> device,
                                                     uint32_t fragment_layout,
                                                     const char *src_utf8,
                                                     size_t src_len,
                                                     char *err_buf,
                                                     size_t err_cap) {
    if (!src_utf8 || src_len == 0) return nil;
    if (@available(macOS 26.0, *)) {
        static NSMutableDictionary<NSString *, id<MTLLibrary>> *sCache = nil;
        static dispatch_once_t once;
        dispatch_once(&once, ^{
            sCache = [NSMutableDictionary dictionary];
        });
        NSString *cacheKey =
            [NSString stringWithFormat:@"%llu:%u:%zu",
                                       (unsigned long long)device.registryID,
                                       fragment_layout, src_len];
        @synchronized(sCache) {
            id<MTLLibrary> hit = sCache[cacheKey];
            if (hit) return hit;

            NSString *src = [[NSString alloc] initWithBytes:src_utf8
                                                     length:src_len
                                                   encoding:NSUTF8StringEncoding];
            if (!src) {
                set_err(err_buf, err_cap, "invalid UTF-8 in rumlx_nax_reg Metal source");
                return nil;
            }
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = MTLLanguageVersion4_0;
            opts.mathMode = MTLMathModeSafe;
            opts.preprocessorMacros = @{
                @"RUMLX_FRAG_PAIRS" : (fragment_layout == RUMLX_FRAG_PAIRS) ? @"1" : @"0",
            };
            NSError *err = nil;
            id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
            if (!lib) {
                const char *msg = err ? err.localizedDescription.UTF8String : "unknown error";
                set_err(err_buf, err_cap, "failed to compile rumlx_nax_reg source: %s",
                        msg ? msg : "unknown");
                return nil;
            }
            sCache[cacheKey] = lib;
            return lib;
        }
    }
    return nil;
}

rumlx_metal_ctx *rumlx_metal_ctx_create_ex(const uint8_t *base_lib,
                                           size_t base_len,
                                           const uint8_t *nax_lib,
                                           size_t nax_len,
                                           const char *nax_reg_src,
                                           size_t nax_reg_src_len,
                                           char *err_buf,
                                           size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            set_err(err_buf, err_cap, "no Metal GPU device available");
            return NULL;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            set_err(err_buf, err_cap, "failed to create MTLCommandQueue");
            return NULL;
        }

        RumlxMetalContextObj *obj = [[RumlxMetalContextObj alloc] init];
        obj.device = device;
        obj.queue = queue;
        obj.pipelines = [NSMutableDictionary dictionary];
        obj.mpsProducts = [NSMutableDictionary dictionary];
        rumlx_metal_device_info info;
        fill_device_info(device, &info);

        // Always load universal Metal 3.1 base library (`rumlx_base.metallib`).
        obj.baseLibrary = load_metallib_from_bytes(device, base_lib, base_len,
                                                   "rumlx_base", err_buf, err_cap);
        if (!obj.baseLibrary) {
            return NULL;
        }

        // Load Metal 4 tensor_ops/NAX libraries when probe passed.
        // If loading fails unexpectedly on a non-NAX GPU, safely fall back to Metal 3.1 + MPS.
        if (info.has_metal4_nax && nax_lib != NULL && nax_len > 0) {
            char nax_err[512] = {0};
            obj.naxLibrary = load_metallib_from_bytes(device, nax_lib, nax_len,
                                                      "rumlx_nax", nax_err, sizeof(nax_err));
            if (obj.naxLibrary && nax_reg_src != NULL && nax_reg_src_len > 0) {
                obj.naxRegLibrary = compile_nax_reg_library_cached(
                    device, info.fragment_layout, nax_reg_src, nax_reg_src_len,
                    nax_err, sizeof(nax_err));
                if (!obj.naxRegLibrary) {
                    obj.naxLibrary = nil;
                }
            }
            if (!obj.naxLibrary) {
                if (info.architecture_gen >= 10) {
                    set_err(err_buf, err_cap, "%s", nax_err);
                    return NULL;
                }
                info.has_metal4_nax = 0u;
                info.fragment_layout = RUMLX_FRAG_UNKNOWN;
            }
        }
        obj.info = info;

        return (rumlx_metal_ctx *)CFBridgingRetain(obj);
    }
}

rumlx_metal_ctx *rumlx_metal_ctx_create(const uint8_t *base_lib,
                                        size_t base_len,
                                        const uint8_t *nax_lib,
                                        size_t nax_len,
                                        char *err_buf,
                                        size_t err_cap) {
    return rumlx_metal_ctx_create_ex(base_lib, base_len, nax_lib, nax_len, NULL, 0,
                                     err_buf, err_cap);
}

void rumlx_metal_ctx_destroy(rumlx_metal_ctx *ctx) {
    if (ctx) {
        CFRelease(ctx);
    }
}

void rumlx_metal_ctx_info(const rumlx_metal_ctx *ctx, rumlx_metal_device_info *out) {
    if (!ctx || !out) return;
    RumlxMetalContextObj *obj = (__bridge RumlxMetalContextObj *)(void *)ctx;
    *out = obj.info;
}

uint64_t rumlx_metal_ctx_current_allocated_bytes(const rumlx_metal_ctx *ctx) {
    if (!ctx) return 0;
    RumlxMetalContextObj *obj = (__bridge RumlxMetalContextObj *)(void *)ctx;
    return (uint64_t)obj.device.currentAllocatedSize;
}

int rumlx_metal_ctx_has_nax_library(const rumlx_metal_ctx *ctx) {
    if (!ctx) return 0;
    RumlxMetalContextObj *obj = (__bridge RumlxMetalContextObj *)(void *)ctx;
    return obj.naxLibrary != nil ? 1 : 0;
}

void *rumlx_metal_ctx_device_handle(const rumlx_metal_ctx *ctx) {
    if (!ctx) return NULL;
    RumlxMetalContextObj *obj = (__bridge RumlxMetalContextObj *)(void *)ctx;
    return (__bridge void *)obj.device;
}

void *rumlx_metal_buffer_alloc(rumlx_metal_ctx *ctx,
                               size_t bytes,
                               int private_storage,
                               char *err_buf,
                               size_t err_cap) {
    if (!ctx) {
        set_err(err_buf, err_cap, "null metal context");
        return NULL;
    }
    @autoreleasepool {
        RumlxMetalContextObj *obj = (__bridge RumlxMetalContextObj *)(void *)ctx;
        size_t alloc_bytes = bytes > 0 ? bytes : 16;
        // Align to 16 bytes for vectorized Metal loads/stores.
        alloc_bytes = (alloc_bytes + 15u) & ~(size_t)15u;
        MTLResourceOptions opts = private_storage ? MTLResourceStorageModePrivate
                                                  : MTLResourceStorageModeShared;
        id<MTLBuffer> buf = [obj.device newBufferWithLength:alloc_bytes options:opts];
        if (!buf) {
            set_err(err_buf, err_cap, "Metal buffer allocation failed (%zu bytes)", alloc_bytes);
            return NULL;
        }
        return (void *)CFBridgingRetain(buf);
    }
}

void *rumlx_metal_buffer_wrap_nocopy(rumlx_metal_ctx *ctx,
                                     void *addr,
                                     size_t bytes,
                                     rumlx_metal_deallocator_fn deallocator,
                                     void *user_data,
                                     char *err_buf,
                                     size_t err_cap) {
    if (!ctx || !addr || bytes == 0) {
        set_err(err_buf, err_cap, "invalid arguments to newBufferWithBytesNoCopy");
        return NULL;
    }
    @autoreleasepool {
        RumlxMetalContextObj *obj = (__bridge RumlxMetalContextObj *)(void *)ctx;
        id<MTLBuffer> buf = [obj.device
            newBufferWithBytesNoCopy:addr
                              length:(NSUInteger)bytes
                             options:MTLResourceStorageModeShared
                         deallocator:^(void *pointer, NSUInteger length) {
                             (void)pointer;
                             (void)length;
                             if (deallocator) {
                                 deallocator(user_data);
                             }
                         }];
        if (!buf) {
            set_err(err_buf, err_cap,
                    "Metal newBufferWithBytesNoCopy failed (addr=%p, bytes=%zu; must be page-aligned)",
                    addr, bytes);
            return NULL;
        }
        return (void *)CFBridgingRetain(buf);
    }
}

int rumlx_metal_buffer_set_purgeable(void *buf, int state) {
    if (!buf) return 0;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)buf;
    MTLPurgeableState target;
    switch (state) {
        case 1: target = MTLPurgeableStateNonVolatile; break;
        case 2: target = MTLPurgeableStateVolatile; break;
        case 3: target = MTLPurgeableStateEmpty; break;
        default: target = MTLPurgeableStateKeepCurrent; break;
    }
    MTLPurgeableState prev = [mb setPurgeableState:target];
    switch (prev) {
        case MTLPurgeableStateNonVolatile: return 1;
        case MTLPurgeableStateVolatile: return 2;
        case MTLPurgeableStateEmpty: return 3;
        default: return 0;
    }
}

void *rumlx_metal_buffer_contents(void *buf) {
    if (!buf) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)buf;
    if (mb.storageMode == MTLStorageModePrivate) return NULL;
    return mb.contents;
}

size_t rumlx_metal_buffer_length(void *buf) {
    if (!buf) return 0;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)buf;
    return (size_t)mb.length;
}

void rumlx_metal_buffer_release(void *buf) {
    if (buf) {
        CFRelease(buf);
    }
}

static id<MTLComputePipelineState> get_pipeline(RumlxMetalContextObj *ctx,
                                                const char *kernel_name,
                                                int use_nax_lib,
                                                char *err_buf,
                                                size_t err_cap) {
    NSString *name = [NSString stringWithUTF8String:kernel_name];
    NSString *key = [NSString stringWithFormat:@"%d:%@", use_nax_lib ? 1 : 0, name];
    @synchronized(ctx.pipelines) {
        id<MTLComputePipelineState> cached = ctx.pipelines[key];
        if (cached) return cached;

        id<MTLFunction> fn = nil;
        if (use_nax_lib) {
            if (!ctx.naxLibrary && !ctx.naxRegLibrary) {
                set_err(err_buf, err_cap, "Metal 4 NAX library is not loaded on this GPU");
                return nil;
            }
            if (ctx.naxRegLibrary) {
                fn = [ctx.naxRegLibrary newFunctionWithName:name];
            }
            if (!fn && ctx.naxLibrary) {
                fn = [ctx.naxLibrary newFunctionWithName:name];
            }
        } else {
            if (!ctx.baseLibrary) {
                set_err(err_buf, err_cap, "Metal base library is not loaded");
                return nil;
            }
            fn = [ctx.baseLibrary newFunctionWithName:name];
        }
        if (!fn) {
            set_err(err_buf, err_cap, "Metal kernel '%s' not found in %s library",
                    kernel_name, use_nax_lib ? "rumlx_nax" : "rumlx_base");
            return nil;
        }
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [ctx.device newComputePipelineStateWithFunction:fn
                                                                                    error:&err];
        if (!pso) {
            const char *msg = err ? err.localizedDescription.UTF8String : "unknown error";
            set_err(err_buf, err_cap, "pipeline creation for '%s' failed: %s",
                    kernel_name, msg ? msg : "unknown");
            return nil;
        }
        ctx.pipelines[key] = pso;
        return pso;
    }
}

void *rumlx_metal_pipeline_resolve(rumlx_metal_ctx *ctx,
                                   const char *kernel_name,
                                   int use_nax_lib,
                                   char *err_buf,
                                   size_t err_cap) {
    if (!ctx || !kernel_name) {
        set_err(err_buf, err_cap, "null context or kernel name");
        return NULL;
    }
    @autoreleasepool {
        RumlxMetalContextObj *obj = (__bridge RumlxMetalContextObj *)(void *)ctx;
        id<MTLComputePipelineState> pso = get_pipeline(obj, kernel_name, use_nax_lib,
                                                       err_buf, err_cap);
        if (!pso) return NULL;
        return (void *)CFBridgingRetain(pso);
    }
}

void rumlx_metal_pipeline_release(void *pso) {
    if (pso) {
        CFRelease(pso);
    }
}

rumlx_metal_stream *rumlx_metal_stream_create(rumlx_metal_ctx *ctx,
                                              char *err_buf,
                                              size_t err_cap) {
    if (!ctx) {
        set_err(err_buf, err_cap, "null metal context");
        return NULL;
    }
    @autoreleasepool {
        RumlxMetalStreamObj *st = [[RumlxMetalStreamObj alloc] init];
        st.ctx = (__bridge RumlxMetalContextObj *)(void *)ctx;
        st.pending = [NSMutableArray array];
        return (rumlx_metal_stream *)CFBridgingRetain(st);
    }
}

static int ensure_command_buffer(RumlxMetalStreamObj *st, char *err_buf, size_t err_cap) {
    if (!st.commandBuffer) {
        st.commandBuffer = [st.ctx.queue commandBuffer];
        if (!st.commandBuffer) {
            set_err(err_buf, err_cap, "failed to allocate MTLCommandBuffer");
            return 0;
        }
    }
    return 1;
}

static void end_compute_encoder_if_open(RumlxMetalStreamObj *st) {
    if (st.computeEncoder) {
        [st.computeEncoder endEncoding];
        st.computeEncoder = nil;
    }
}

static int ensure_compute_encoder(RumlxMetalStreamObj *st, char *err_buf, size_t err_cap) {
    if (!ensure_command_buffer(st, err_buf, err_cap)) return 0;
    if (!st.computeEncoder) {
        st.computeEncoder = [st.commandBuffer computeCommandEncoder];
        if (!st.computeEncoder) {
            set_err(err_buf, err_cap, "failed to allocate MTLComputeCommandEncoder");
            return 0;
        }
    }
    return 1;
}

static void prune_completed_pending(RumlxMetalStreamObj *st) {
    // Keep any errored command buffer so sync() still surfaces GPU errors; drop completed OK ones.
    NSUInteger keep = 0;
    while (keep < st.pending.count) {
        id<MTLCommandBuffer> cb = st.pending[keep];
        if (cb.status == MTLCommandBufferStatusCompleted) {
            [st.pending removeObjectAtIndex:keep];
        } else {
            keep++;
        }
    }
}

int rumlx_metal_stream_commit(rumlx_metal_stream *stream, char *err_buf, size_t err_cap) {
    if (!stream) {
        set_err(err_buf, err_cap, "null metal stream");
        return 0;
    }
    @autoreleasepool {
        RumlxMetalStreamObj *st = (__bridge RumlxMetalStreamObj *)(void *)stream;
        prune_completed_pending(st);
        if (!st.commandBuffer) return 1;
        end_compute_encoder_if_open(st);
        [st.commandBuffer commit];
        [st.pending addObject:st.commandBuffer];
        st.commandBuffer = nil;
    }
    return 1;
}

int rumlx_metal_stream_add_completed_handler(rumlx_metal_stream *stream,
                                             rumlx_metal_completed_fn callback,
                                             void *user_data,
                                             int commit_now,
                                             char *err_buf,
                                             size_t err_cap) {
    if (!stream || !callback) {
        set_err(err_buf, err_cap, "null stream or callback");
        return 0;
    }
    @autoreleasepool {
        RumlxMetalStreamObj *st = (__bridge RumlxMetalStreamObj *)(void *)stream;
        prune_completed_pending(st);
        if (st.commandBuffer != nil) {
            [st.commandBuffer addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull cb) {
                (void)cb;
                callback(user_data);
            }];
            if (commit_now) {
                end_compute_encoder_if_open(st);
                [st.commandBuffer commit];
                [st.pending addObject:st.commandBuffer];
                st.commandBuffer = nil;
            }
            return 1;
        }
        if (st.pending.count == 0) {
            // Nothing queued or in-flight: invoke immediately.
            callback(user_data);
            return 1;
        }
        // Pending command buffers are in-flight on the serial queue: enqueue a lightweight fence CB.
        id<MTLCommandBuffer> fence = [st.ctx.queue commandBuffer];
        if (!fence) {
            set_err(err_buf, err_cap, "failed to allocate fence MTLCommandBuffer");
            return 0;
        }
        [fence addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull cb) {
            (void)cb;
            callback(user_data);
        }];
        [fence commit];
        [st.pending addObject:fence];
        return 1;
    }
}

int rumlx_metal_stream_sync(rumlx_metal_stream *stream, char *err_buf, size_t err_cap) {
    if (!stream) {
        set_err(err_buf, err_cap, "null metal stream");
        return 0;
    }
    @autoreleasepool {
        RumlxMetalStreamObj *st = (__bridge RumlxMetalStreamObj *)(void *)stream;
        if (st.commandBuffer) {
            end_compute_encoder_if_open(st);
            [st.commandBuffer commit];
            [st.pending addObject:st.commandBuffer];
            st.commandBuffer = nil;
        }
        int ok = 1;
        for (id<MTLCommandBuffer> cb in st.pending) {
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError && ok) {
                const char *msg = cb.error ? cb.error.localizedDescription.UTF8String
                                           : "Metal command buffer execution failed";
                set_err(err_buf, err_cap, "Metal GPU error: %s", msg ? msg : "unknown");
                ok = 0;
            }
        }
        [st.pending removeAllObjects];
        return ok;
    }
}

void rumlx_metal_stream_destroy(rumlx_metal_stream *stream) {
    if (!stream) return;
    char ignored[64];
    rumlx_metal_stream_sync(stream, ignored, sizeof(ignored));
    CFRelease(stream);
}

static int dispatch_with_pso_impl(RumlxMetalStreamObj *st,
                                  id<MTLComputePipelineState> pso,
                                  const rumlx_metal_binding *bindings,
                                  size_t num_bindings,
                                  size_t tg_mem_bytes,
                                  uint32_t tg_mem_index,
                                  uint32_t grid_x,
                                  uint32_t grid_y,
                                  uint32_t grid_z,
                                  uint32_t tpg_x,
                                  uint32_t tpg_y,
                                  uint32_t tpg_z,
                                  int dispatch_threads,
                                  char *err_buf,
                                  size_t err_cap) {
    if (!ensure_compute_encoder(st, err_buf, err_cap)) return 0;

    id<MTLComputeCommandEncoder> enc = st.computeEncoder;
    [enc setComputePipelineState:pso];
    for (size_t i = 0; i < num_bindings; ++i) {
        const rumlx_metal_binding *b = &bindings[i];
        if (b->buffer != NULL) {
            id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b->buffer;
            [enc setBuffer:mb offset:(NSUInteger)b->offset_or_len atIndex:(NSUInteger)b->index];
        } else if (b->bytes != NULL && b->offset_or_len > 0) {
            [enc setBytes:b->bytes length:(NSUInteger)b->offset_or_len atIndex:(NSUInteger)b->index];
        }
    }
    if (tg_mem_bytes > 0) {
        size_t aligned = (tg_mem_bytes + 15u) & ~(size_t)15u;
        [enc setThreadgroupMemoryLength:(NSUInteger)aligned atIndex:(NSUInteger)tg_mem_index];
    }
    MTLSize tpg = MTLSizeMake(tpg_x, tpg_y, tpg_z);
    MTLSize grid = MTLSizeMake(grid_x, grid_y, grid_z);
    if (dispatch_threads) {
        [enc dispatchThreads:grid threadsPerThreadgroup:tpg];
    } else {
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
    }
    return 1;
}

int rumlx_metal_stream_dispatch_pso(rumlx_metal_stream *stream,
                                    void *pso_ptr,
                                    const rumlx_metal_binding *bindings,
                                    size_t num_bindings,
                                    size_t tg_mem_bytes,
                                    uint32_t tg_mem_index,
                                    uint32_t grid_x,
                                    uint32_t grid_y,
                                    uint32_t grid_z,
                                    uint32_t tpg_x,
                                    uint32_t tpg_y,
                                    uint32_t tpg_z,
                                    int dispatch_threads,
                                    char *err_buf,
                                    size_t err_cap) {
    if (!stream || !pso_ptr) {
        set_err(err_buf, err_cap, "null stream or pipeline state");
        return 0;
    }
    if (grid_x == 0 || grid_y == 0 || grid_z == 0 || tpg_x == 0 || tpg_y == 0 || tpg_z == 0) {
        return 1;
    }
    @autoreleasepool {
        RumlxMetalStreamObj *st = (__bridge RumlxMetalStreamObj *)(void *)stream;
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_ptr;
        return dispatch_with_pso_impl(st, pso, bindings, num_bindings, tg_mem_bytes, tg_mem_index,
                                      grid_x, grid_y, grid_z, tpg_x, tpg_y, tpg_z,
                                      dispatch_threads, err_buf, err_cap);
    }
}

int rumlx_metal_stream_dispatch(rumlx_metal_stream *stream,
                                const char *kernel_name,
                                int use_nax_lib,
                                const rumlx_metal_binding *bindings,
                                size_t num_bindings,
                                size_t tg_mem_bytes,
                                uint32_t tg_mem_index,
                                uint32_t grid_x,
                                uint32_t grid_y,
                                uint32_t grid_z,
                                uint32_t tpg_x,
                                uint32_t tpg_y,
                                uint32_t tpg_z,
                                int dispatch_threads,
                                char *err_buf,
                                size_t err_cap) {
    if (!stream || !kernel_name) {
        set_err(err_buf, err_cap, "null stream or kernel name");
        return 0;
    }
    if (grid_x == 0 || grid_y == 0 || grid_z == 0 || tpg_x == 0 || tpg_y == 0 || tpg_z == 0) {
        return 1;
    }
    @autoreleasepool {
        RumlxMetalStreamObj *st = (__bridge RumlxMetalStreamObj *)(void *)stream;
        id<MTLComputePipelineState> pso = get_pipeline(st.ctx, kernel_name, use_nax_lib,
                                                       err_buf, err_cap);
        if (!pso) return 0;
        return dispatch_with_pso_impl(st, pso, bindings, num_bindings, tg_mem_bytes, tg_mem_index,
                                      grid_x, grid_y, grid_z, tpg_x, tpg_y, tpg_z,
                                      dispatch_threads, err_buf, err_cap);
    }
}

static MPSMatrixMultiplication *get_cached_mps_gemm(RumlxMetalContextObj *ctx,
                                                    uint32_t M,
                                                    uint32_t N,
                                                    uint32_t K,
                                                    int transpose_a,
                                                    int transpose_b,
                                                    double alpha,
                                                    double beta,
                                                    int dtype_in,
                                                    int dtype_out) {
    uint64_t a_bits = 0, b_bits = 0;
    memcpy(&a_bits, &alpha, sizeof(double));
    memcpy(&b_bits, &beta, sizeof(double));
    NSString *key = [NSString stringWithFormat:@"%u/%u/%u/%d/%d/%d/%d/%llx/%llx",
                                               M, N, K,
                                               transpose_a != 0 ? 1 : 0,
                                               transpose_b != 0 ? 1 : 0,
                                               dtype_in, dtype_out,
                                               (unsigned long long)a_bits,
                                               (unsigned long long)b_bits];
    @synchronized(ctx.mpsProducts) {
        MPSMatrixMultiplication *cached = ctx.mpsProducts[key];
        if (cached) return cached;
        MPSMatrixMultiplication *mm =
            [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
                                              transposeLeft:(transpose_a != 0)
                                             transposeRight:(transpose_b != 0)
                                                 resultRows:M
                                              resultColumns:N
                                            interiorColumns:K
                                                      alpha:alpha
                                                       beta:beta];
        if (mm) {
            // Bound cache size to avoid unbounded growth across arbitrary dynamic shapes.
            if (ctx.mpsProducts.count >= 512) {
                [ctx.mpsProducts removeAllObjects];
            }
            ctx.mpsProducts[key] = mm;
        }
        return mm;
    }
}

int rumlx_metal_stream_mps_gemm_ex(rumlx_metal_stream *stream,
                                   void *buf_a,
                                   size_t off_a,
                                   void *buf_b,
                                   size_t off_b,
                                   void *buf_c,
                                   size_t off_c,
                                   uint32_t M,
                                   uint32_t N,
                                   uint32_t K,
                                   uint32_t lda,
                                   uint32_t ldb,
                                   uint32_t ldc,
                                   int transpose_a,
                                   int transpose_b,
                                   double alpha,
                                   double beta,
                                   int dtype_in,
                                   int dtype_out,
                                   char *err_buf,
                                   size_t err_cap) {
    if (!stream || !buf_a || !buf_b || !buf_c) {
        set_err(err_buf, err_cap, "null stream or matrix buffer in MPS GEMM");
        return 0;
    }
    if (M == 0 || N == 0 || K == 0) return 1;

    @autoreleasepool {
        RumlxMetalStreamObj *st = (__bridge RumlxMetalStreamObj *)(void *)stream;
        if (!ensure_command_buffer(st, err_buf, err_cap)) return 0;
        // MPS creates its own encoder on the active command buffer.
        end_compute_encoder_if_open(st);

        MPSDataType mps_in = (dtype_in == 0) ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        MPSDataType mps_out = (dtype_out == 0) ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        size_t elem_in = (dtype_in == 0) ? 2u : 4u;
        size_t elem_out = (dtype_out == 0) ? 2u : 4u;

        uint32_t a_rows = transpose_a ? K : M;
        uint32_t a_cols = transpose_a ? M : K;
        uint32_t b_rows = transpose_b ? N : K;
        uint32_t b_cols = transpose_b ? K : N;

        NSUInteger row_bytes_a = (NSUInteger)lda * elem_in;
        NSUInteger row_bytes_b = (NSUInteger)ldb * elem_in;
        NSUInteger row_bytes_c = (NSUInteger)ldc * elem_out;

        MPSMatrixDescriptor *descA = [MPSMatrixDescriptor matrixDescriptorWithRows:a_rows
                                                                           columns:a_cols
                                                                          rowBytes:row_bytes_a
                                                                          dataType:mps_in];
        MPSMatrixDescriptor *descB = [MPSMatrixDescriptor matrixDescriptorWithRows:b_rows
                                                                           columns:b_cols
                                                                          rowBytes:row_bytes_b
                                                                          dataType:mps_in];
        MPSMatrixDescriptor *descC = [MPSMatrixDescriptor matrixDescriptorWithRows:M
                                                                           columns:N
                                                                          rowBytes:row_bytes_c
                                                                          dataType:mps_out];

        id<MTLBuffer> mbA = (__bridge id<MTLBuffer>)buf_a;
        id<MTLBuffer> mbB = (__bridge id<MTLBuffer>)buf_b;
        id<MTLBuffer> mbC = (__bridge id<MTLBuffer>)buf_c;

        MPSMatrix *matA = [[MPSMatrix alloc] initWithBuffer:mbA offset:off_a descriptor:descA];
        MPSMatrix *matB = [[MPSMatrix alloc] initWithBuffer:mbB offset:off_b descriptor:descB];
        MPSMatrix *matC = [[MPSMatrix alloc] initWithBuffer:mbC offset:off_c descriptor:descC];

        MPSMatrixMultiplication *mm = get_cached_mps_gemm(
            st.ctx, M, N, K, transpose_a, transpose_b, alpha, beta, dtype_in, dtype_out);
        if (!mm) {
            set_err(err_buf, err_cap, "failed to create MPSMatrixMultiplication");
            return 0;
        }
        @synchronized(mm) {
            [mm encodeToCommandBuffer:st.commandBuffer
                           leftMatrix:matA
                          rightMatrix:matB
                         resultMatrix:matC];
        }
    }
    return 1;
}

int rumlx_metal_stream_mps_gemm(rumlx_metal_stream *stream,
                                void *buf_a,
                                size_t off_a,
                                void *buf_b,
                                size_t off_b,
                                void *buf_c,
                                size_t off_c,
                                uint32_t M,
                                uint32_t N,
                                uint32_t K,
                                uint32_t lda,
                                uint32_t ldb,
                                uint32_t ldc,
                                int transpose_a,
                                int transpose_b,
                                double alpha,
                                double beta,
                                int dtype,
                                char *err_buf,
                                size_t err_cap) {
    return rumlx_metal_stream_mps_gemm_ex(
        stream, buf_a, off_a, buf_b, off_b, buf_c, off_c,
        M, N, K, lda, ldb, ldc, transpose_a, transpose_b, alpha, beta,
        dtype, dtype, err_buf, err_cap);
}
