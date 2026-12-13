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

    BOOL has_metal4 = NO;
    if (@available(macOS 26.0, *)) {
        has_metal4 = [device supportsFamily:MTLGPUFamilyMetal4];
    }
    // Metal 4 Neural Accelerators (NAX) are present on Apple GPU Family >= 10 (M5 / M6+).
    info->has_metal4_nax = (has_metal4 && arch_gen >= 10) ? 1u : 0u;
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
@property(nonatomic, strong) NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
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
    // Copy bytes into dispatch_data so Metal owns an immutable copy independently of caller memory.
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

rumlx_metal_ctx *rumlx_metal_ctx_create(const uint8_t *base_lib,
                                        size_t base_len,
                                        const uint8_t *nax_lib,
                                        size_t nax_len,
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
        rumlx_metal_device_info info;
        fill_device_info(device, &info);
        obj.info = info;

        // Always load universal Metal 3.1 base library (`rumlx_base.metallib`).
        obj.baseLibrary = load_metallib_from_bytes(device, base_lib, base_len,
                                                   "rumlx_base", err_buf, err_cap);
        if (!obj.baseLibrary) {
            return NULL;
        }

        // Load Metal 4 NAX library (`rumlx_nax.metallib`) ONLY when `has_metal4_nax == true`.
        if (info.has_metal4_nax && nax_lib != NULL && nax_len > 0) {
            obj.naxLibrary = load_metallib_from_bytes(device, nax_lib, nax_len,
                                                      "rumlx_nax", err_buf, err_cap);
            if (!obj.naxLibrary) {
                return NULL;
            }
        }

        return (rumlx_metal_ctx *)CFBridgingRetain(obj);
    }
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

        id<MTLLibrary> lib = use_nax_lib ? ctx.naxLibrary : ctx.baseLibrary;
        if (!lib) {
            set_err(err_buf, err_cap,
                    use_nax_lib ? "Metal 4 NAX library is not loaded on this GPU"
                                : "Metal base library is not loaded");
            return nil;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:name];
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

int rumlx_metal_stream_commit(rumlx_metal_stream *stream, char *err_buf, size_t err_cap) {
    if (!stream) {
        set_err(err_buf, err_cap, "null metal stream");
        return 0;
    }
    @autoreleasepool {
        RumlxMetalStreamObj *st = (__bridge RumlxMetalStreamObj *)(void *)stream;
        if (!st.commandBuffer) return 1;
        end_compute_encoder_if_open(st);
        [st.commandBuffer commit];
        [st.pending addObject:st.commandBuffer];
        st.commandBuffer = nil;
    }
    return 1;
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

        MPSDataType mps_dt = (dtype == 0) ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        size_t elem_size = (dtype == 0) ? 2u : 4u;

        uint32_t a_rows = transpose_a ? K : M;
        uint32_t a_cols = transpose_a ? M : K;
        uint32_t b_rows = transpose_b ? N : K;
        uint32_t b_cols = transpose_b ? K : N;

        NSUInteger row_bytes_a = (NSUInteger)lda * elem_size;
        NSUInteger row_bytes_b = (NSUInteger)ldb * elem_size;
        NSUInteger row_bytes_c = (NSUInteger)ldc * elem_size;

        MPSMatrixDescriptor *descA = [MPSMatrixDescriptor matrixDescriptorWithRows:a_rows
                                                                           columns:a_cols
                                                                          rowBytes:row_bytes_a
                                                                          dataType:mps_dt];
        MPSMatrixDescriptor *descB = [MPSMatrixDescriptor matrixDescriptorWithRows:b_rows
                                                                           columns:b_cols
                                                                          rowBytes:row_bytes_b
                                                                          dataType:mps_dt];
        MPSMatrixDescriptor *descC = [MPSMatrixDescriptor matrixDescriptorWithRows:M
                                                                           columns:N
                                                                          rowBytes:row_bytes_c
                                                                          dataType:mps_dt];

        id<MTLBuffer> mbA = (__bridge id<MTLBuffer>)buf_a;
        id<MTLBuffer> mbB = (__bridge id<MTLBuffer>)buf_b;
        id<MTLBuffer> mbC = (__bridge id<MTLBuffer>)buf_c;

        MPSMatrix *matA = [[MPSMatrix alloc] initWithBuffer:mbA offset:off_a descriptor:descA];
        MPSMatrix *matB = [[MPSMatrix alloc] initWithBuffer:mbB offset:off_b descriptor:descB];
        MPSMatrix *matC = [[MPSMatrix alloc] initWithBuffer:mbC offset:off_c descriptor:descC];

        MPSMatrixMultiplication *mm =
            [[MPSMatrixMultiplication alloc] initWithDevice:st.ctx.device
                                              transposeLeft:(transpose_a != 0)
                                             transposeRight:(transpose_b != 0)
                                                 resultRows:M
                                              resultColumns:N
                                            interiorColumns:K
                                                      alpha:alpha
                                                       beta:beta];
        if (!mm) {
            set_err(err_buf, err_cap, "failed to create MPSMatrixMultiplication");
            return 0;
        }
        [mm encodeToCommandBuffer:st.commandBuffer
                       leftMatrix:matA
                      rightMatrix:matB
                     resultMatrix:matC];
    }
    return 1;
}
