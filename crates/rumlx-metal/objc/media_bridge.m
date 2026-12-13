#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <VideoToolbox/VideoToolbox.h>

#include "media_bridge.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void media_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

// ============================================================================
// GPU BT.709 Limited-Range RGB -> NV12 Metal Shader (direct to IOSurface textures)
// Matches `3rd/mmh3/crates/mmh3-output-videotoolbox/kernels/nv12.metal`.
// ============================================================================

static NSString *const kNv12MetalSource = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct Nv12TexParams {\n"
    "    uint width;\n"
    "    uint height;\n"
    "    uint frames;\n"
    "    uint frame_idx;\n"
    "    uint planar_rgb;\n"
    "};\n"
    "static inline float bt709_luma(float3 c) {\n"
    "    return 0.2126f * c.r + (1.0f - 0.2126f - 0.0722f) * c.g + 0.0722f * c.b;\n"
    "}\n"
    "static inline float quant_unorm8(float v) {\n"
    "    return clamp(floor(v + 0.5f), 0.0f, 255.0f) / 255.0f;\n"
    "}\n"
    "kernel void rgb_f32_to_nv12_tex(device const float *rgb [[buffer(0)]],\n"
    "                                constant Nv12TexParams &p [[buffer(1)]],\n"
    "                                texture2d<float, access::write> y_tex [[texture(0)]],\n"
    "                                texture2d<float, access::write> uv_tex [[texture(1)]],\n"
    "                                uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= p.width / 2u || gid.y >= p.height / 2u) return;\n"
    "    const size_t plane = size_t(p.width) * size_t(p.height);\n"
    "    const size_t stride = size_t(p.frames) * plane;\n"
    "    const size_t foff = size_t(p.frame_idx) * plane;\n"
    "    float3 sum = float3(0.0f);\n"
    "    for (uint dy = 0; dy < 2u; ++dy) {\n"
    "        for (uint dx = 0; dx < 2u; ++dx) {\n"
    "            uint2 coord = gid * 2u + uint2(dx, dy);\n"
    "            size_t pix = size_t(coord.y) * size_t(p.width) + size_t(coord.x);\n"
    "            float3 c;\n"
    "            if (p.planar_rgb) {\n"
    "                size_t idx = foff + pix;\n"
    "                c = float3(rgb[idx], rgb[idx + stride], rgb[idx + 2u * stride]);\n"
    "            } else {\n"
    "                size_t idx = (foff + pix) * 3u;\n"
    "                c = float3(rgb[idx], rgb[idx + 1u], rgb[idx + 2u]);\n"
    "            }\n"
    "            c = clamp(c, 0.0f, 1.0f);\n"
    "            y_tex.write(float4(quant_unorm8(16.0f + 219.0f * bt709_luma(c)), 0.0f, 0.0f, 1.0f), coord);\n"
    "            sum += c;\n"
    "        }\n"
    "    }\n"
    "    float3 avg = sum * 0.25f;\n"
    "    float yy = bt709_luma(avg);\n"
    "    float cb = (avg.b - yy) / (2.0f * (1.0f - 0.0722f));\n"
    "    float cr = (avg.r - yy) / (2.0f * (1.0f - 0.2126f));\n"
    "    uv_tex.write(float4(quant_unorm8(128.0f + 224.0f * cb), quant_unorm8(128.0f + 224.0f * cr), 0.0f, 1.0f), gid);\n"
    "}\n"
    "kernel void rgb_u8_to_nv12_tex(device const uchar *rgb [[buffer(0)]],\n"
    "                               constant Nv12TexParams &p [[buffer(1)]],\n"
    "                               texture2d<float, access::write> y_tex [[texture(0)]],\n"
    "                               texture2d<float, access::write> uv_tex [[texture(1)]],\n"
    "                               uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= p.width / 2u || gid.y >= p.height / 2u) return;\n"
    "    const size_t plane = size_t(p.width) * size_t(p.height);\n"
    "    const size_t foff = size_t(p.frame_idx) * plane;\n"
    "    const float inv255 = 1.0f / 255.0f;\n"
    "    float3 sum = float3(0.0f);\n"
    "    for (uint dy = 0; dy < 2u; ++dy) {\n"
    "        for (uint dx = 0; dx < 2u; ++dx) {\n"
    "            uint2 coord = gid * 2u + uint2(dx, dy);\n"
    "            size_t idx = (foff + size_t(coord.y) * size_t(p.width) + size_t(coord.x)) * 3u;\n"
    "            float3 c = float3(float(rgb[idx]), float(rgb[idx + 1u]), float(rgb[idx + 2u])) * inv255;\n"
    "            y_tex.write(float4(quant_unorm8(16.0f + 219.0f * bt709_luma(c)), 0.0f, 0.0f, 1.0f), coord);\n"
    "            sum += c;\n"
    "        }\n"
    "    }\n"
    "    float3 avg = sum * 0.25f;\n"
    "    float yy = bt709_luma(avg);\n"
    "    float cb = (avg.b - yy) / (2.0f * (1.0f - 0.0722f));\n"
    "    float cr = (avg.r - yy) / (2.0f * (1.0f - 0.2126f));\n"
    "    uv_tex.write(float4(quant_unorm8(128.0f + 224.0f * cb), quant_unorm8(128.0f + 224.0f * cr), 0.0f, 1.0f), gid);\n"
    "}\n";

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t frames;
    uint32_t frame_idx;
    uint32_t planar_rgb;
} Nv12TexParamsHost;

@interface RumlxPendingVideo : NSObject
@property(nonatomic) uint64_t ptsIdx;
@property(nonatomic) CVPixelBufferRef pixelBuffer;
@end

@implementation RumlxPendingVideo
- (void)setPixelBuffer:(CVPixelBufferRef)pb {
    if (_pixelBuffer == pb) return;
    if (_pixelBuffer) CVPixelBufferRelease(_pixelBuffer);
    _pixelBuffer = pb ? CVPixelBufferRetain(pb) : NULL;
}
- (void)dealloc {
    if (_pixelBuffer) {
        CVPixelBufferRelease(_pixelBuffer);
        _pixelBuffer = NULL;
    }
}
@end

@interface RumlxPendingAudio : NSObject
@property(nonatomic, strong) NSData *pcmData;
@property(nonatomic) size_t numFrames;
@end

@implementation RumlxPendingAudio
@end

@interface RumlxMp4WriterObj : NSObject
@property(nonatomic, strong) AVAssetWriter *writer;
@property(nonatomic, strong) AVAssetWriterInput *videoInput;
@property(nonatomic, strong) AVAssetWriterInputPixelBufferAdaptor *pixelAdaptor;
@property(nonatomic, strong) AVAssetWriterInput *audioInput;
@property(nonatomic) CMAudioFormatDescriptionRef audioFormatDesc;
@property(nonatomic) uint32_t width;
@property(nonatomic) uint32_t height;
@property(nonatomic) double fps;
@property(nonatomic) uint32_t sampleRate;
@property(nonatomic) uint32_t channels;
@property(nonatomic) int64_t audioFramesWritten;
@property(nonatomic, strong) NSMutableArray<RumlxPendingVideo *> *pendingVideo;
@property(nonatomic, strong) NSMutableArray<RumlxPendingAudio *> *pendingAudio;
@property(nonatomic) BOOL finished;
// Lazy GPU NV12 conversion state (zero-copy IOSurface via CVMetalTextureCache).
@property(nonatomic, strong) id<MTLDevice> metalDevice;
@property(nonatomic, strong) id<MTLCommandQueue> metalQueue;
@property(nonatomic, strong) id<MTLComputePipelineState> nv12F32Pso;
@property(nonatomic, strong) id<MTLComputePipelineState> nv12U8Pso;
@property(nonatomic) CVMetalTextureCacheRef metalTexCache;
@end

@implementation RumlxMp4WriterObj
- (void)dealloc {
    if (_audioFormatDesc) {
        CFRelease(_audioFormatDesc);
        _audioFormatDesc = NULL;
    }
    if (_metalTexCache) {
        CFRelease(_metalTexCache);
        _metalTexCache = NULL;
    }
}
@end

static int check_writer_healthy(AVAssetWriter *writer,
                                const char *kind,
                                char *err_buf,
                                size_t err_cap) {
    if (writer.status == AVAssetWriterStatusFailed ||
        writer.status == AVAssetWriterStatusCancelled) {
        const char *msg = writer.error ? writer.error.localizedDescription.UTF8String
                                       : "AVAssetWriter failed";
        media_set_err(err_buf, err_cap, "AVAssetWriter %s failed: %s",
                      kind, msg ? msg : "unknown");
        return 0;
    }
    return 1;
}

static int wait_for_single_track_ready(AVAssetWriter *writer,
                                       AVAssetWriterInput *input,
                                       const char *kind,
                                       char *err_buf,
                                       size_t err_cap) {
    for (int iter = 0; iter < 15000; ++iter) {
        if (!check_writer_healthy(writer, kind, err_buf, err_cap)) {
            return 0;
        }
        if (input.isReadyForMoreMediaData) {
            return 1;
        }
        usleep(1000);
    }
    media_set_err(err_buf, err_cap, "timed out waiting for AVAssetWriter %s input readiness", kind);
    return 0;
}

static void attach_bt709_metadata(CVPixelBufferRef pb) {
    CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey,
                          kCVImageBufferColorPrimaries_ITU_R_709_2,
                          kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey,
                          kCVImageBufferTransferFunction_ITU_R_709_2,
                          kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey,
                          kCVImageBufferYCbCrMatrix_ITU_R_709_2,
                          kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferChromaLocationTopFieldKey,
                          kCVImageBufferChromaLocation_Center,
                          kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferChromaLocationBottomFieldKey,
                          kCVImageBufferChromaLocation_Center,
                          kCVAttachmentMode_ShouldPropagate);
}

static CVPixelBufferRef acquire_nv12_pixel_buffer(RumlxMp4WriterObj *w,
                                                  char *err_buf,
                                                  size_t err_cap) {
    CVPixelBufferRef pb = NULL;
    CVReturn cvr = kCVReturnError;
    if (w.pixelAdaptor.pixelBufferPool) {
        cvr = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault,
                                                 w.pixelAdaptor.pixelBufferPool, &pb);
    }
    if (cvr != kCVReturnSuccess || !pb) {
        NSDictionary *attrs = @{
            (NSString *)kCVPixelBufferMetalCompatibilityKey : @YES,
            (NSString *)kCVPixelBufferIOSurfacePropertiesKey : @{},
        };
        cvr = CVPixelBufferCreate(kCFAllocatorDefault, w.width, w.height,
                                  kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                                  (__bridge CFDictionaryRef)attrs, &pb);
        if (cvr != kCVReturnSuccess || !pb) {
            media_set_err(err_buf, err_cap, "CVPixelBufferCreate(NV12) failed (%d)", (int)cvr);
            return NULL;
        }
    }
    attach_bt709_metadata(pb);
    return pb;
}

static CMTime make_video_pts(double fps, uint64_t pts_idx) {
    double rounded = round(fps);
    if (fabs(fps - rounded) < 1e-4) {
        return CMTimeMake((int64_t)pts_idx, (int32_t)llround(rounded));
    }
    return CMTimeMake((int64_t)llround((double)pts_idx * 60000.0 / fps), 60000);
}

static int append_pixel_buffer_now(RumlxMp4WriterObj *w,
                                   uint64_t pts_idx,
                                   CVPixelBufferRef pb,
                                   char *err_buf,
                                   size_t err_cap) {
    CMTime pts = make_video_pts(w.fps, pts_idx);
    BOOL appended = [w.pixelAdaptor appendPixelBuffer:pb withPresentationTime:pts];
    if (!appended) {
        const char *msg = w.writer.error ? w.writer.error.localizedDescription.UTF8String
                                         : "appendPixelBuffer returned NO";
        media_set_err(err_buf, err_cap, "failed to append video frame %llu: %s",
                      (unsigned long long)pts_idx, msg ? msg : "unknown");
        return 0;
    }
    return 1;
}

static inline uint8_t clamp_u8_f(float v) {
    float q = floorf(v + 0.5f);
    if (q < 0.0f) return 0u;
    if (q > 255.0f) return 255u;
    return (uint8_t)q;
}

static CVPixelBufferRef make_nv12_from_rgb24(RumlxMp4WriterObj *w,
                                             const uint8_t *rgb24,
                                             char *err_buf,
                                             size_t err_cap) {
    CVPixelBufferRef pb = acquire_nv12_pixel_buffer(w, err_buf, err_cap);
    if (!pb) return NULL;

    CVPixelBufferLockBaseAddress(pb, 0);
    uint8_t *y_base = (uint8_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 0);
    size_t y_stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0);
    uint8_t *uv_base = (uint8_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 1);
    size_t uv_stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 1);

    const float inv255 = 1.0f / 255.0f;
    const uint32_t W = w.width;
    const uint32_t H = w.height;
    for (uint32_t cy = 0; cy < H / 2u; ++cy) {
        uint8_t *y_row0 = y_base + (size_t)(cy * 2u) * y_stride;
        uint8_t *y_row1 = y_base + (size_t)(cy * 2u + 1u) * y_stride;
        uint8_t *uv_row = uv_base + (size_t)cy * uv_stride;
        const uint8_t *src0 = rgb24 + (size_t)(cy * 2u) * (size_t)W * 3u;
        const uint8_t *src1 = rgb24 + (size_t)(cy * 2u + 1u) * (size_t)W * 3u;

        for (uint32_t cx = 0; cx < W / 2u; ++cx) {
            const uint32_t x0 = cx * 2u;
            const uint8_t *p00 = src0 + (size_t)x0 * 3u;
            const uint8_t *p01 = p00 + 3u;
            const uint8_t *p10 = src1 + (size_t)x0 * 3u;
            const uint8_t *p11 = p10 + 3u;

            float r00 = p00[0] * inv255, g00 = p00[1] * inv255, b00 = p00[2] * inv255;
            float r01 = p01[0] * inv255, g01 = p01[1] * inv255, b01 = p01[2] * inv255;
            float r10 = p10[0] * inv255, g10 = p10[1] * inv255, b10 = p10[2] * inv255;
            float r11 = p11[0] * inv255, g11 = p11[1] * inv255, b11 = p11[2] * inv255;

            y_row0[x0]      = clamp_u8_f(16.0f + 219.0f * (0.2126f * r00 + 0.7152f * g00 + 0.0722f * b00));
            y_row0[x0 + 1u] = clamp_u8_f(16.0f + 219.0f * (0.2126f * r01 + 0.7152f * g01 + 0.0722f * b01));
            y_row1[x0]      = clamp_u8_f(16.0f + 219.0f * (0.2126f * r10 + 0.7152f * g10 + 0.0722f * b10));
            y_row1[x0 + 1u] = clamp_u8_f(16.0f + 219.0f * (0.2126f * r11 + 0.7152f * g11 + 0.0722f * b11));

            float ar = 0.25f * (r00 + r01 + r10 + r11);
            float ag = 0.25f * (g00 + g01 + g10 + g11);
            float ab = 0.25f * (b00 + b01 + b10 + b11);
            float yy = 0.2126f * ar + 0.7152f * ag + 0.0722f * ab;
            float cb = (ab - yy) / (2.0f * (1.0f - 0.0722f));
            float cr = (ar - yy) / (2.0f * (1.0f - 0.2126f));
            uv_row[cx * 2u + 0u] = clamp_u8_f(128.0f + 224.0f * cb);
            uv_row[cx * 2u + 1u] = clamp_u8_f(128.0f + 224.0f * cr);
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    return pb;
}

static CVPixelBufferRef make_nv12_from_planes(RumlxMp4WriterObj *w,
                                              const uint8_t *y_src,
                                              size_t y_src_stride,
                                              const uint8_t *uv_src,
                                              size_t uv_src_stride,
                                              char *err_buf,
                                              size_t err_cap) {
    CVPixelBufferRef pb = acquire_nv12_pixel_buffer(w, err_buf, err_cap);
    if (!pb) return NULL;

    CVPixelBufferLockBaseAddress(pb, 0);
    uint8_t *y_dst = (uint8_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 0);
    size_t y_dst_stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0);
    uint8_t *uv_dst = (uint8_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 1);
    size_t uv_dst_stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 1);

    for (uint32_t row = 0; row < w.height; ++row) {
        memcpy(y_dst + (size_t)row * y_dst_stride,
               y_src + (size_t)row * y_src_stride,
               (size_t)w.width);
    }
    for (uint32_t row = 0; row < w.height / 2u; ++row) {
        memcpy(uv_dst + (size_t)row * uv_dst_stride,
               uv_src + (size_t)row * uv_src_stride,
               (size_t)w.width);
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    return pb;
}

static int ensure_metal_nv12_converter(RumlxMp4WriterObj *w,
                                       id<MTLDevice> device,
                                       char *err_buf,
                                       size_t err_cap) {
    if (w.metalTexCache && w.nv12F32Pso && w.nv12U8Pso &&
        w.metalDevice.registryID == device.registryID) {
        return 1;
    }
    if (!device) {
        device = MTLCreateSystemDefaultDevice();
    }
    if (!device) {
        media_set_err(err_buf, err_cap, "no Metal device available for NV12 conversion");
        return 0;
    }

    static NSMutableDictionary<NSNumber *, NSArray<id<MTLComputePipelineState>> *> *sPsoCache = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        sPsoCache = [NSMutableDictionary dictionary];
    });

    NSArray<id<MTLComputePipelineState>> *psos = nil;
    @synchronized(sPsoCache) {
        NSNumber *devKey = @(device.registryID);
        psos = sPsoCache[devKey];
        if (!psos) {
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            opts.mathMode = MTLMathModeSafe;
            NSError *err = nil;
            id<MTLLibrary> lib = [device newLibraryWithSource:kNv12MetalSource
                                                      options:opts
                                                        error:&err];
            if (!lib) {
                const char *msg = err ? err.localizedDescription.UTF8String : "unknown";
                media_set_err(err_buf, err_cap, "failed to compile NV12 Metal shader: %s",
                              msg ? msg : "unknown");
                return 0;
            }
            id<MTLFunction> f32Fn = [lib newFunctionWithName:@"rgb_f32_to_nv12_tex"];
            id<MTLFunction> u8Fn = [lib newFunctionWithName:@"rgb_u8_to_nv12_tex"];
            id<MTLComputePipelineState> f32Pso =
                f32Fn ? [device newComputePipelineStateWithFunction:f32Fn error:&err] : nil;
            id<MTLComputePipelineState> u8Pso =
                u8Fn ? [device newComputePipelineStateWithFunction:u8Fn error:&err] : nil;
            if (!f32Pso || !u8Pso) {
                const char *msg = err ? err.localizedDescription.UTF8String : "unknown";
                media_set_err(err_buf, err_cap, "failed to create NV12 compute pipelines: %s",
                              msg ? msg : "unknown");
                return 0;
            }
            psos = @[f32Pso, u8Pso];
            sPsoCache[devKey] = psos;
        }
    }

    if (w.metalTexCache) {
        CFRelease(w.metalTexCache);
        w.metalTexCache = NULL;
    }
    CVMetalTextureCacheRef cache = NULL;
    CVReturn cvr = CVMetalTextureCacheCreate(kCFAllocatorDefault, NULL, device, NULL, &cache);
    if (cvr != kCVReturnSuccess || !cache) {
        media_set_err(err_buf, err_cap, "CVMetalTextureCacheCreate failed (%d)", (int)cvr);
        return 0;
    }

    w.metalDevice = device;
    w.metalQueue = [device newCommandQueue];
    w.nv12F32Pso = psos[0];
    w.nv12U8Pso = psos[1];
    w.metalTexCache = cache;
    return w.metalQueue != nil;
}

static CVPixelBufferRef make_nv12_from_metal_rgb(RumlxMp4WriterObj *w,
                                                 id<MTLDevice> device,
                                                 id<MTLBuffer> rgbBuf,
                                                 uint32_t frames,
                                                 uint32_t frame_idx,
                                                 int planar_rgb,
                                                 int is_u8,
                                                 char *err_buf,
                                                 size_t err_cap) {
    if (!ensure_metal_nv12_converter(w, device, err_buf, err_cap)) {
        return NULL;
    }
    CVPixelBufferRef pb = acquire_nv12_pixel_buffer(w, err_buf, err_cap);
    if (!pb) return NULL;

    NSDictionary *texAttrs = @{
        (NSString *)kCVMetalTextureUsage : @(MTLTextureUsageShaderWrite),
    };
    CVMetalTextureRef yRef = NULL;
    CVMetalTextureRef uvRef = NULL;
    CVReturn cvr1 = CVMetalTextureCacheCreateTextureFromImage(
        kCFAllocatorDefault, w.metalTexCache, pb, (__bridge CFDictionaryRef)texAttrs,
        MTLPixelFormatR8Unorm, w.width, w.height, 0, &yRef);
    CVReturn cvr2 = CVMetalTextureCacheCreateTextureFromImage(
        kCFAllocatorDefault, w.metalTexCache, pb, (__bridge CFDictionaryRef)texAttrs,
        MTLPixelFormatRG8Unorm, w.width / 2u, w.height / 2u, 1, &uvRef);
    if (cvr1 != kCVReturnSuccess || cvr2 != kCVReturnSuccess || !yRef || !uvRef) {
        if (yRef) CFRelease(yRef);
        if (uvRef) CFRelease(uvRef);
        CVPixelBufferRelease(pb);
        media_set_err(err_buf, err_cap,
                      "CVMetalTextureCacheCreateTextureFromImage failed (y=%d, uv=%d)",
                      (int)cvr1, (int)cvr2);
        return NULL;
    }

    id<MTLTexture> yTex = CVMetalTextureGetTexture(yRef);
    id<MTLTexture> uvTex = CVMetalTextureGetTexture(uvRef);
    id<MTLCommandBuffer> cb = [w.metalQueue commandBuffer];
    id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
    if (!yTex || !uvTex || !enc) {
        CFRelease(yRef);
        CFRelease(uvRef);
        CVPixelBufferRelease(pb);
        media_set_err(err_buf, err_cap, "failed to create Metal NV12 compute encoder");
        return NULL;
    }

    Nv12TexParamsHost params = {
        .width = w.width,
        .height = w.height,
        .frames = frames,
        .frame_idx = frame_idx,
        .planar_rgb = (uint32_t)(planar_rgb ? 1 : 0),
    };
    [enc setComputePipelineState:(is_u8 ? w.nv12U8Pso : w.nv12F32Pso)];
    [enc setBuffer:rgbBuf offset:0 atIndex:0];
    [enc setBytes:&params length:sizeof(params) atIndex:1];
    [enc setTexture:yTex atIndex:0];
    [enc setTexture:uvTex atIndex:1];
    [enc dispatchThreads:MTLSizeMake(w.width / 2u, w.height / 2u, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    MTLCommandBufferStatus status = cb.status;
    NSError *cbErr = cb.error;
    CFRelease(yRef);
    CFRelease(uvRef);
    if (status != MTLCommandBufferStatusCompleted) {
        CVPixelBufferRelease(pb);
        const char *msg = cbErr ? cbErr.localizedDescription.UTF8String : "GPU NV12 failed";
        media_set_err(err_buf, err_cap, "Metal GPU RGB->NV12 failed: %s", msg ? msg : "unknown");
        return NULL;
    }
    return pb;
}

static int append_audio_chunk_now(RumlxMp4WriterObj *w,
                                  const float *samples,
                                  size_t chunk_frames,
                                  char *err_buf,
                                  size_t err_cap) {
    size_t byte_len = chunk_frames * (size_t)w.channels * sizeof(float);
    CMBlockBufferRef block_buf = NULL;
    OSStatus st = CMBlockBufferCreateWithMemoryBlock(
        kCFAllocatorDefault, NULL, byte_len, kCFAllocatorDefault, NULL,
        0, byte_len, 0, &block_buf);
    if (st != noErr || !block_buf) {
        media_set_err(err_buf, err_cap,
                      "CMBlockBufferCreateWithMemoryBlock failed (%d)", (int)st);
        return 0;
    }
    st = CMBlockBufferReplaceDataBytes(samples, block_buf, 0, byte_len);
    if (st != noErr) {
        CFRelease(block_buf);
        media_set_err(err_buf, err_cap,
                      "CMBlockBufferReplaceDataBytes failed (%d)", (int)st);
        return 0;
    }

    CMTime pts = CMTimeMake(w.audioFramesWritten, (int32_t)w.sampleRate);
    CMSampleBufferRef sample_buf = NULL;
    st = CMAudioSampleBufferCreateReadyWithPacketDescriptions(
        kCFAllocatorDefault,
        block_buf,
        w.audioFormatDesc,
        (CMItemCount)chunk_frames,
        pts,
        NULL,
        &sample_buf);
    CFRelease(block_buf);
    if (st != noErr || !sample_buf) {
        media_set_err(err_buf, err_cap,
                      "CMAudioSampleBufferCreateReadyWithPacketDescriptions failed (%d)",
                      (int)st);
        return 0;
    }

    BOOL appended = [w.audioInput appendSampleBuffer:sample_buf];
    CFRelease(sample_buf);
    if (!appended) {
        const char *msg = w.writer.error ? w.writer.error.localizedDescription.UTF8String
                                         : "appendSampleBuffer returned NO";
        media_set_err(err_buf, err_cap, "failed to append audio chunk: %s",
                      msg ? msg : "unknown");
        return 0;
    }
    w.audioFramesWritten += (int64_t)chunk_frames;
    return 1;
}

static int drain_ready_queues(RumlxMp4WriterObj *w, char *err_buf, size_t err_cap) {
    for (;;) {
        BOOL progressed = NO;
        if (w.pendingVideo.count > 0 && w.videoInput.isReadyForMoreMediaData) {
            if (!check_writer_healthy(w.writer, "video", err_buf, err_cap)) {
                return 0;
            }
            RumlxPendingVideo *item = w.pendingVideo.firstObject;
            [w.pendingVideo removeObjectAtIndex:0];
            if (!append_pixel_buffer_now(w, item.ptsIdx, item.pixelBuffer, err_buf, err_cap)) {
                return 0;
            }
            progressed = YES;
        }
        if (w.audioInput && w.pendingAudio.count > 0 && w.audioInput.isReadyForMoreMediaData) {
            if (!check_writer_healthy(w.writer, "audio", err_buf, err_cap)) {
                return 0;
            }
            RumlxPendingAudio *item = w.pendingAudio.firstObject;
            [w.pendingAudio removeObjectAtIndex:0];
            if (!append_audio_chunk_now(w, (const float *)item.pcmData.bytes, item.numFrames,
                                        err_buf, err_cap)) {
                return 0;
            }
            progressed = YES;
        }
        if (!progressed) {
            break;
        }
    }
    return 1;
}

// Consumes one caller-owned `CVPixelBufferRef` (always releases `pb` before returning).
static int enqueue_or_append_pixel_buffer(RumlxMp4WriterObj *w,
                                          uint64_t pts_idx,
                                          CVPixelBufferRef pb,
                                          char *err_buf,
                                          size_t err_cap) {
    if (!check_writer_healthy(w.writer, "video", err_buf, err_cap) ||
        !drain_ready_queues(w, err_buf, err_cap)) {
        CVPixelBufferRelease(pb);
        return 0;
    }

    if (w.pendingVideo.count == 0 && w.videoInput.isReadyForMoreMediaData) {
        int ok = append_pixel_buffer_now(w, pts_idx, pb, err_buf, err_cap);
        CVPixelBufferRelease(pb);
        return ok;
    }

    if (w.audioInput != nil) {
        RumlxPendingVideo *item = [[RumlxPendingVideo alloc] init];
        item.ptsIdx = pts_idx;
        item.pixelBuffer = pb; // retained by setter
        [w.pendingVideo addObject:item];
        CVPixelBufferRelease(pb);
        return 1;
    }

    if (!wait_for_single_track_ready(w.writer, w.videoInput, "video", err_buf, err_cap)) {
        CVPixelBufferRelease(pb);
        return 0;
    }
    int ok = append_pixel_buffer_now(w, pts_idx, pb, err_buf, err_cap);
    CVPixelBufferRelease(pb);
    return ok;
}

rumlx_mp4_writer *rumlx_mp4_writer_create(const char *path,
                                          uint32_t width,
                                          uint32_t height,
                                          double fps,
                                          uint32_t sample_rate,
                                          uint32_t channels,
                                          char *err_buf,
                                          size_t err_cap) {
    if (!path || !*path) {
        media_set_err(err_buf, err_cap, "empty output MP4 path");
        return NULL;
    }
    if (width == 0 || height == 0 || (width & 1u) != 0 || (height & 1u) != 0) {
        media_set_err(err_buf, err_cap,
                      "H.264 video dimensions must be positive and even (got %ux%u)", width, height);
        return NULL;
    }
    if (!(fps > 0.0 && fps <= 240.0)) {
        media_set_err(err_buf, err_cap, "invalid fps %.3f", fps);
        return NULL;
    }
    if (sample_rate > 0 && (channels == 0 || channels > 2)) {
        media_set_err(err_buf, err_cap, "unsupported audio channels %u (expected 1 or 2)", channels);
        return NULL;
    }

    @autoreleasepool {
        NSString *nsPath = [NSString stringWithUTF8String:path];
        NSURL *url = [NSURL fileURLWithPath:nsPath];
        [[NSFileManager defaultManager] removeItemAtURL:url error:nil];

        NSError *err = nil;
        AVAssetWriter *writer = [[AVAssetWriter alloc] initWithURL:url
                                                          fileType:AVFileTypeMPEG4
                                                             error:&err];
        if (!writer) {
            const char *msg = err ? err.localizedDescription.UTF8String : "unknown error";
            media_set_err(err_buf, err_cap, "AVAssetWriter init failed: %s", msg ? msg : "unknown");
            return NULL;
        }
        writer.shouldOptimizeForNetworkUse = YES;

        // High-quality adaptive VBR H.264 + full BT.709 color properties (P0-10):
        // scales target ceiling with resolution & frame rate (8 Mbps floor -> 24 Mbps ceiling).
        double estBitrate = (double)width * (double)height * fps * 0.85;
        NSInteger bitrate = (NSInteger)fmax(8000000.0, fmin(estBitrate, 24000000.0));
        NSInteger keyInterval = (NSInteger)fmax(1.0, llround(fps));

        NSDictionary *videoSettings = @{
            AVVideoCodecKey : AVVideoCodecTypeH264,
            AVVideoWidthKey : @(width),
            AVVideoHeightKey : @(height),
            AVVideoColorPropertiesKey : @{
                AVVideoColorPrimariesKey : AVVideoColorPrimaries_ITU_R_709_2,
                AVVideoTransferFunctionKey : AVVideoTransferFunction_ITU_R_709_2,
                AVVideoYCbCrMatrixKey : AVVideoYCbCrMatrix_ITU_R_709_2,
            },
            AVVideoCompressionPropertiesKey : @{
                AVVideoAverageBitRateKey : @(bitrate),
                AVVideoProfileLevelKey : AVVideoProfileLevelH264HighAutoLevel,
                AVVideoH264EntropyModeKey : AVVideoH264EntropyModeCABAC,
                AVVideoAllowFrameReorderingKey : @NO,
                AVVideoExpectedSourceFrameRateKey : @(fps),
                AVVideoMaxKeyFrameIntervalKey : @(keyInterval),
            },
        };
        AVAssetWriterInput *videoInput =
            [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                               outputSettings:videoSettings];
        if (!videoInput || ![writer canAddInput:videoInput]) {
            media_set_err(err_buf, err_cap, "cannot add BT.709 H.264 video input to AVAssetWriter");
            return NULL;
        }
        videoInput.expectsMediaDataInRealTime = NO;

        // Native NV12 IOSurface pool with Metal compatibility for zero-copy GPU NV12 output.
        NSDictionary *pixelAttrs = @{
            (NSString *)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange),
            (NSString *)kCVPixelBufferWidthKey : @(width),
            (NSString *)kCVPixelBufferHeightKey : @(height),
            (NSString *)kCVPixelBufferMetalCompatibilityKey : @YES,
            (NSString *)kCVPixelBufferIOSurfacePropertiesKey : @{},
        };
        AVAssetWriterInputPixelBufferAdaptor *adaptor =
            [AVAssetWriterInputPixelBufferAdaptor
                assetWriterInputPixelBufferAdaptorWithAssetWriterInput:videoInput
                                           sourcePixelBufferAttributes:pixelAttrs];
        [writer addInput:videoInput];

        // Optional AudioToolbox AAC audio track (192 kbps stereo / 128 kbps mono).
        AVAssetWriterInput *audioInput = nil;
        CMAudioFormatDescriptionRef audioFmt = NULL;
        if (sample_rate > 0 && channels > 0) {
            AudioChannelLayout acl;
            memset(&acl, 0, sizeof(acl));
            acl.mChannelLayoutTag = (channels == 1) ? kAudioChannelLayoutTag_Mono
                                                    : kAudioChannelLayoutTag_Stereo;

            NSDictionary *audioSettings = @{
                AVFormatIDKey : @(kAudioFormatMPEG4AAC),
                AVSampleRateKey : @(sample_rate),
                AVNumberOfChannelsKey : @(channels),
                AVEncoderBitRateKey : @(channels == 1 ? 128000 : 192000),
                AVChannelLayoutKey : [NSData dataWithBytes:&acl length:sizeof(acl)],
            };
            audioInput = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeAudio
                                                            outputSettings:audioSettings];
            if (!audioInput || ![writer canAddInput:audioInput]) {
                media_set_err(err_buf, err_cap, "cannot add AAC audio input to AVAssetWriter");
                return NULL;
            }
            audioInput.expectsMediaDataInRealTime = NO;
            [writer addInput:audioInput];

            AudioStreamBasicDescription asbd;
            memset(&asbd, 0, sizeof(asbd));
            asbd.mSampleRate = (Float64)sample_rate;
            asbd.mFormatID = kAudioFormatLinearPCM;
            asbd.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
            asbd.mFramesPerPacket = 1;
            asbd.mChannelsPerFrame = channels;
            asbd.mBitsPerChannel = 32;
            asbd.mBytesPerFrame = channels * (UInt32)sizeof(float);
            asbd.mBytesPerPacket = channels * (UInt32)sizeof(float);

            OSStatus st = CMAudioFormatDescriptionCreate(
                kCFAllocatorDefault, &asbd, sizeof(acl), &acl, 0, NULL, NULL, &audioFmt);
            if (st != noErr || !audioFmt) {
                media_set_err(err_buf, err_cap,
                              "CMAudioFormatDescriptionCreate failed (OSStatus=%d)", (int)st);
                return NULL;
            }
        }

        if (![writer startWriting]) {
            if (audioFmt) CFRelease(audioFmt);
            const char *msg = writer.error ? writer.error.localizedDescription.UTF8String
                                           : "startWriting returned NO";
            media_set_err(err_buf, err_cap, "AVAssetWriter startWriting failed: %s",
                          msg ? msg : "unknown");
            return NULL;
        }
        [writer startSessionAtSourceTime:kCMTimeZero];

        RumlxMp4WriterObj *obj = [[RumlxMp4WriterObj alloc] init];
        obj.writer = writer;
        obj.videoInput = videoInput;
        obj.pixelAdaptor = adaptor;
        obj.audioInput = audioInput;
        obj.audioFormatDesc = audioFmt;
        obj.width = width;
        obj.height = height;
        obj.fps = fps;
        obj.sampleRate = sample_rate;
        obj.channels = channels;
        obj.audioFramesWritten = 0;
        obj.pendingVideo = [NSMutableArray array];
        obj.pendingAudio = [NSMutableArray array];
        obj.finished = NO;
        obj.metalTexCache = NULL;

        return (rumlx_mp4_writer *)CFBridgingRetain(obj);
    }
}

int rumlx_mp4_writer_push_video_rgb24(rumlx_mp4_writer *writer_ptr,
                                      uint64_t pts_idx,
                                      const uint8_t *rgb24,
                                      size_t rgb24_len,
                                      char *err_buf,
                                      size_t err_cap) {
    if (!writer_ptr || !rgb24) {
        media_set_err(err_buf, err_cap, "null writer or rgb24 pointer");
        return 0;
    }
    @autoreleasepool {
        RumlxMp4WriterObj *w = (__bridge RumlxMp4WriterObj *)(void *)writer_ptr;
        if (w.finished) {
            media_set_err(err_buf, err_cap, "cannot push video frame after finish");
            return 0;
        }
        size_t expected = (size_t)w.width * (size_t)w.height * 3u;
        if (rgb24_len != expected) {
            media_set_err(err_buf, err_cap, "rgb24 length mismatch: got %zu, expected %zu",
                          rgb24_len, expected);
            return 0;
        }
        CVPixelBufferRef pb = make_nv12_from_rgb24(w, rgb24, err_buf, err_cap);
        if (!pb) return 0;
        return enqueue_or_append_pixel_buffer(w, pts_idx, pb, err_buf, err_cap);
    }
}

int rumlx_mp4_writer_push_video_nv12(rumlx_mp4_writer *writer_ptr,
                                     uint64_t pts_idx,
                                     const uint8_t *y_plane,
                                     size_t y_stride,
                                     const uint8_t *uv_plane,
                                     size_t uv_stride,
                                     char *err_buf,
                                     size_t err_cap) {
    if (!writer_ptr || !y_plane || !uv_plane) {
        media_set_err(err_buf, err_cap, "null writer or NV12 plane pointer");
        return 0;
    }
    @autoreleasepool {
        RumlxMp4WriterObj *w = (__bridge RumlxMp4WriterObj *)(void *)writer_ptr;
        if (w.finished) {
            media_set_err(err_buf, err_cap, "cannot push NV12 frame after finish");
            return 0;
        }
        if (y_stride < (size_t)w.width || uv_stride < (size_t)w.width) {
            media_set_err(err_buf, err_cap,
                          "NV12 stride too small (y_stride=%zu, uv_stride=%zu, width=%u)",
                          y_stride, uv_stride, w.width);
            return 0;
        }
        CVPixelBufferRef pb =
            make_nv12_from_planes(w, y_plane, y_stride, uv_plane, uv_stride, err_buf, err_cap);
        if (!pb) return 0;
        return enqueue_or_append_pixel_buffer(w, pts_idx, pb, err_buf, err_cap);
    }
}

int rumlx_mp4_writer_push_video_metal_rgb(rumlx_mp4_writer *writer_ptr,
                                          void *metal_device_ptr,
                                          void *mtl_buffer_ptr,
                                          uint32_t frames,
                                          uint32_t frame_idx,
                                          int planar_rgb,
                                          int is_u8,
                                          uint64_t pts_idx,
                                          char *err_buf,
                                          size_t err_cap) {
    if (!writer_ptr || !mtl_buffer_ptr) {
        media_set_err(err_buf, err_cap, "null writer or Metal buffer pointer");
        return 0;
    }
    @autoreleasepool {
        RumlxMp4WriterObj *w = (__bridge RumlxMp4WriterObj *)(void *)writer_ptr;
        if (w.finished) {
            media_set_err(err_buf, err_cap, "cannot push Metal RGB frame after finish");
            return 0;
        }
        if (frames == 0 || frame_idx >= frames) {
            media_set_err(err_buf, err_cap, "invalid Metal frame_idx %u for frames %u",
                          frame_idx, frames);
            return 0;
        }
        id<MTLDevice> dev = metal_device_ptr ? (__bridge id<MTLDevice>)metal_device_ptr : nil;
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)mtl_buffer_ptr;
        size_t elem_bytes = is_u8 ? 1u : sizeof(float);
        size_t need = (size_t)frames * (size_t)w.width * (size_t)w.height * 3u * elem_bytes;
        if (buf.length < need) {
            media_set_err(err_buf, err_cap, "Metal RGB buffer too small (%lu < %zu bytes)",
                          (unsigned long)buf.length, need);
            return 0;
        }
        CVPixelBufferRef pb = make_nv12_from_metal_rgb(w, dev, buf, frames, frame_idx, planar_rgb,
                                                       is_u8, err_buf, err_cap);
        if (!pb) return 0;
        return enqueue_or_append_pixel_buffer(w, pts_idx, pb, err_buf, err_cap);
    }
}

int rumlx_mp4_writer_push_audio_pcm_f32(rumlx_mp4_writer *writer_ptr,
                                        const float *samples,
                                        size_t num_frames,
                                        char *err_buf,
                                        size_t err_cap) {
    if (!writer_ptr) {
        media_set_err(err_buf, err_cap, "null writer pointer");
        return 0;
    }
    if (num_frames == 0) return 1;
    if (!samples) {
        media_set_err(err_buf, err_cap, "null audio samples pointer");
        return 0;
    }
    @autoreleasepool {
        RumlxMp4WriterObj *w = (__bridge RumlxMp4WriterObj *)(void *)writer_ptr;
        if (w.finished) {
            media_set_err(err_buf, err_cap, "cannot push audio after finish");
            return 0;
        }
        if (!w.audioInput || !w.audioFormatDesc) {
            media_set_err(err_buf, err_cap, "writer was created without an audio track");
            return 0;
        }
        if (!check_writer_healthy(w.writer, "audio", err_buf, err_cap)) {
            return 0;
        }

        const size_t chunk_max_frames = 4096;
        size_t offset_frames = 0;
        while (offset_frames < num_frames) {
            if (!drain_ready_queues(w, err_buf, err_cap)) {
                return 0;
            }
            size_t chunk_frames = num_frames - offset_frames;
            if (chunk_frames > chunk_max_frames) chunk_frames = chunk_max_frames;
            const float *src_ptr = samples + offset_frames * (size_t)w.channels;

            if (w.pendingAudio.count == 0 && w.audioInput.isReadyForMoreMediaData) {
                if (!append_audio_chunk_now(w, src_ptr, chunk_frames, err_buf, err_cap)) {
                    return 0;
                }
            } else {
                size_t byte_len = chunk_frames * (size_t)w.channels * sizeof(float);
                RumlxPendingAudio *item = [[RumlxPendingAudio alloc] init];
                item.pcmData = [NSData dataWithBytes:src_ptr length:byte_len];
                item.numFrames = chunk_frames;
                [w.pendingAudio addObject:item];
            }
            offset_frames += chunk_frames;
        }

        if (!drain_ready_queues(w, err_buf, err_cap)) {
            return 0;
        }
    }
    return 1;
}

int rumlx_mp4_writer_finish(rumlx_mp4_writer *writer_ptr, char *err_buf, size_t err_cap) {
    if (!writer_ptr) {
        media_set_err(err_buf, err_cap, "null writer pointer");
        return 0;
    }
    @autoreleasepool {
        RumlxMp4WriterObj *w = (__bridge RumlxMp4WriterObj *)(void *)writer_ptr;
        if (w.finished) return 1;
        w.finished = YES;

        if (!drain_ready_queues(w, err_buf, err_cap)) {
            return 0;
        }

        BOOL hasPendingVideo = (w.pendingVideo.count > 0);
        BOOL hasPendingAudio = (w.audioInput != nil && w.pendingAudio.count > 0);

        if (hasPendingVideo || hasPendingAudio) {
            if (!hasPendingVideo) {
                [w.videoInput markAsFinished];
            }
            if (w.audioInput && !hasPendingAudio) {
                [w.audioInput markAsFinished];
            }

            dispatch_group_t grp = dispatch_group_create();
            __block int pullOk = 1;
            __block NSString *pullErr = nil;
            NSLock *errLock = [[NSLock alloc] init];

            if (hasPendingVideo) {
                dispatch_queue_t vq = dispatch_queue_create("rumlx.avw.video", DISPATCH_QUEUE_SERIAL);
                __block NSUInteger vIdx = 0;
                __block BOOL vDone = NO;
                NSArray<RumlxPendingVideo *> *vItems = [w.pendingVideo copy];
                [w.pendingVideo removeAllObjects];

                dispatch_group_enter(grp);
                [w.videoInput requestMediaDataWhenReadyOnQueue:vq usingBlock:^{
                    if (vDone) return;
                    if (w.writer.status == AVAssetWriterStatusFailed ||
                        w.writer.status == AVAssetWriterStatusCancelled) {
                        [errLock lock];
                        if (pullOk) {
                            pullOk = 0;
                            pullErr = w.writer.error.localizedDescription ?: @"AVAssetWriter video failed";
                        }
                        [errLock unlock];
                        vDone = YES;
                        [w.videoInput markAsFinished];
                        dispatch_group_leave(grp);
                        return;
                    }
                    if (vIdx >= vItems.count) {
                        vDone = YES;
                        [w.videoInput markAsFinished];
                        dispatch_group_leave(grp);
                        return;
                    }
                    while (w.videoInput.isReadyForMoreMediaData) {
                        if (w.writer.status == AVAssetWriterStatusFailed ||
                            w.writer.status == AVAssetWriterStatusCancelled) {
                            [errLock lock];
                            if (pullOk) {
                                pullOk = 0;
                                pullErr = w.writer.error.localizedDescription ?: @"AVAssetWriter video failed";
                            }
                            [errLock unlock];
                            vDone = YES;
                            [w.videoInput markAsFinished];
                            dispatch_group_leave(grp);
                            return;
                        }
                        RumlxPendingVideo *item = vItems[vIdx++];
                        char localErr[256] = {0};
                        if (!append_pixel_buffer_now(w, item.ptsIdx, item.pixelBuffer,
                                                     localErr, sizeof(localErr))) {
                            [errLock lock];
                            if (pullOk) {
                                pullOk = 0;
                                pullErr = [NSString stringWithUTF8String:localErr];
                            }
                            [errLock unlock];
                            vDone = YES;
                            [w.videoInput markAsFinished];
                            dispatch_group_leave(grp);
                            return;
                        }
                        if (vIdx >= vItems.count) {
                            vDone = YES;
                            [w.videoInput markAsFinished];
                            dispatch_group_leave(grp);
                            return;
                        }
                    }
                }];
            }

            if (hasPendingAudio) {
                dispatch_queue_t aq = dispatch_queue_create("rumlx.avw.audio", DISPATCH_QUEUE_SERIAL);
                __block NSUInteger aIdx = 0;
                __block BOOL aDone = NO;
                NSArray<RumlxPendingAudio *> *aItems = [w.pendingAudio copy];
                [w.pendingAudio removeAllObjects];

                dispatch_group_enter(grp);
                [w.audioInput requestMediaDataWhenReadyOnQueue:aq usingBlock:^{
                    if (aDone) return;
                    if (w.writer.status == AVAssetWriterStatusFailed ||
                        w.writer.status == AVAssetWriterStatusCancelled) {
                        [errLock lock];
                        if (pullOk) {
                            pullOk = 0;
                            pullErr = w.writer.error.localizedDescription ?: @"AVAssetWriter audio failed";
                        }
                        [errLock unlock];
                        aDone = YES;
                        [w.audioInput markAsFinished];
                        dispatch_group_leave(grp);
                        return;
                    }
                    if (aIdx >= aItems.count) {
                        aDone = YES;
                        [w.audioInput markAsFinished];
                        dispatch_group_leave(grp);
                        return;
                    }
                    while (w.audioInput.isReadyForMoreMediaData) {
                        if (w.writer.status == AVAssetWriterStatusFailed ||
                            w.writer.status == AVAssetWriterStatusCancelled) {
                            [errLock lock];
                            if (pullOk) {
                                pullOk = 0;
                                pullErr = w.writer.error.localizedDescription ?: @"AVAssetWriter audio failed";
                            }
                            [errLock unlock];
                            aDone = YES;
                            [w.audioInput markAsFinished];
                            dispatch_group_leave(grp);
                            return;
                        }
                        RumlxPendingAudio *item = aItems[aIdx++];
                        char localErr[256] = {0};
                        if (!append_audio_chunk_now(w, (const float *)item.pcmData.bytes,
                                                    item.numFrames, localErr, sizeof(localErr))) {
                            [errLock lock];
                            if (pullOk) {
                                pullOk = 0;
                                pullErr = [NSString stringWithUTF8String:localErr];
                            }
                            [errLock unlock];
                            aDone = YES;
                            [w.audioInput markAsFinished];
                            dispatch_group_leave(grp);
                            return;
                        }
                        if (aIdx >= aItems.count) {
                            aDone = YES;
                            [w.audioInput markAsFinished];
                            dispatch_group_leave(grp);
                            return;
                        }
                    }
                }];
            }

            long waitRes = dispatch_group_wait(
                grp, dispatch_time(DISPATCH_TIME_NOW, 60LL * NSEC_PER_SEC));
            if (waitRes != 0) {
                [w.writer cancelWriting];
                media_set_err(err_buf, err_cap, "timed out draining AVAssetWriter pull queues");
                return 0;
            }
            if (!pullOk) {
                [w.writer cancelWriting];
                media_set_err(err_buf, err_cap, "%s",
                              pullErr ? pullErr.UTF8String : "AVAssetWriter pull drain failed");
                return 0;
            }
        } else {
            [w.videoInput markAsFinished];
            if (w.audioInput) {
                [w.audioInput markAsFinished];
            }
        }

        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [w.writer finishWritingWithCompletionHandler:^{
            dispatch_semaphore_signal(sem);
        }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);

        if (w.writer.status != AVAssetWriterStatusCompleted) {
            const char *msg = w.writer.error ? w.writer.error.localizedDescription.UTF8String
                                             : "AVAssetWriter did not complete";
            media_set_err(err_buf, err_cap, "AVAssetWriter finish failed (status=%ld): %s",
                          (long)w.writer.status, msg ? msg : "unknown");
            return 0;
        }
    }
    return 1;
}

void rumlx_mp4_writer_destroy(rumlx_mp4_writer *writer_ptr) {
    if (!writer_ptr) return;
    @autoreleasepool {
        RumlxMp4WriterObj *w = (__bridge RumlxMp4WriterObj *)(void *)writer_ptr;
        if (!w.finished && w.writer.status == AVAssetWriterStatusWriting) {
            [w.writer cancelWriting];
        }
    }
    CFRelease(writer_ptr);
}

static void fourcc_to_str(FourCharCode code, char out[16]) {
    out[0] = (char)((code >> 24) & 0xFF);
    out[1] = (char)((code >> 16) & 0xFF);
    out[2] = (char)((code >> 8) & 0xFF);
    out[3] = (char)(code & 0xFF);
    out[4] = '\0';
}

static void copy_cfstring_ext(CMFormatDescriptionRef desc,
                              CFStringRef key,
                              char *dst,
                              size_t cap) {
    if (!desc || !key || !dst || cap == 0) return;
    CFPropertyListRef val = CMFormatDescriptionGetExtension(desc, key);
    if (val && CFGetTypeID(val) == CFStringGetTypeID()) {
        NSString *s = (__bridge NSString *)val;
        const char *utf8 = s.UTF8String;
        if (utf8) {
            snprintf(dst, cap, "%s", utf8);
        }
    }
}

int rumlx_mp4_probe(const char *path,
                    rumlx_mp4_probe_info *out,
                    char *err_buf,
                    size_t err_cap) {
    if (!path || !out) {
        media_set_err(err_buf, err_cap, "null path or probe output");
        return 0;
    }
    memset(out, 0, sizeof(*out));
    @autoreleasepool {
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        AVURLAsset *asset = [AVURLAsset URLAssetWithURL:url options:@{
            AVURLAssetPreferPreciseDurationAndTimingKey : @YES,
        }];
        if (!asset) {
            media_set_err(err_buf, err_cap, "failed to open AVURLAsset for %s", path);
            return 0;
        }

        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block NSError *loadErr = nil;
        __block NSArray<AVAssetTrack *> *videoTracks = nil;
        __block NSArray<AVAssetTrack *> *audioTracks = nil;
        __block CMTime duration = kCMTimeZero;

        if (@available(macOS 12.0, *)) {
            [asset loadTracksWithMediaType:AVMediaTypeVideo
                         completionHandler:^(NSArray<AVAssetTrack *> *tracks, NSError *err) {
                videoTracks = tracks;
                if (err && !loadErr) loadErr = err;
                dispatch_semaphore_signal(sem);
            }];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);

            [asset loadTracksWithMediaType:AVMediaTypeAudio
                         completionHandler:^(NSArray<AVAssetTrack *> *tracks, NSError *err) {
                audioTracks = tracks;
                if (err && !loadErr) loadErr = err;
                dispatch_semaphore_signal(sem);
            }];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            videoTracks = [asset tracksWithMediaType:AVMediaTypeVideo];
            audioTracks = [asset tracksWithMediaType:AVMediaTypeAudio];
#pragma clang diagnostic pop
        }

        [asset loadValuesAsynchronouslyForKeys:@[@"duration"]
                             completionHandler:^{
            NSError *durErr = nil;
            if ([asset statusOfValueForKey:@"duration" error:&durErr] == AVKeyValueStatusLoaded) {
                duration = asset.duration;
            }
            dispatch_semaphore_signal(sem);
        }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);

        if (loadErr && videoTracks.count == 0 && audioTracks.count == 0) {
            media_set_err(err_buf, err_cap, "AVURLAsset probe failed: %s",
                          loadErr.localizedDescription.UTF8String);
            return 0;
        }

        if (CMTIME_IS_NUMERIC(duration)) {
            out->duration_seconds = CMTimeGetSeconds(duration);
        }

        if (videoTracks.count > 0) {
            AVAssetTrack *vt = videoTracks.firstObject;
            out->has_video = 1;
            __block CGSize natSize = {0.0, 0.0};
            __block NSArray *fmtDescs = nil;
            [vt loadValuesAsynchronouslyForKeys:@[@"naturalSize", @"formatDescriptions"]
                              completionHandler:^{
                if ([vt statusOfValueForKey:@"naturalSize" error:nil] == AVKeyValueStatusLoaded) {
                    natSize = vt.naturalSize;
                }
                if ([vt statusOfValueForKey:@"formatDescriptions" error:nil] == AVKeyValueStatusLoaded) {
                    fmtDescs = vt.formatDescriptions;
                }
                dispatch_semaphore_signal(sem);
            }];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            out->width = (uint32_t)llround(fabs(natSize.width));
            out->height = (uint32_t)llround(fabs(natSize.height));
            if (fmtDescs.count > 0) {
                CMFormatDescriptionRef desc = (__bridge CMFormatDescriptionRef)fmtDescs.firstObject;
                fourcc_to_str(CMFormatDescriptionGetMediaSubType(desc), out->video_codec);
                copy_cfstring_ext(desc, kCMFormatDescriptionExtension_ColorPrimaries,
                                  out->color_primaries, sizeof(out->color_primaries));
                copy_cfstring_ext(desc, kCMFormatDescriptionExtension_TransferFunction,
                                  out->transfer_function, sizeof(out->transfer_function));
                copy_cfstring_ext(desc, kCMFormatDescriptionExtension_YCbCrMatrix,
                                  out->ycbcr_matrix, sizeof(out->ycbcr_matrix));
            }
        }

        if (audioTracks.count > 0) {
            AVAssetTrack *at = audioTracks.firstObject;
            out->has_audio = 1;
            __block NSArray *fmtDescs = nil;
            [at loadValuesAsynchronouslyForKeys:@[@"formatDescriptions"]
                              completionHandler:^{
                if ([at statusOfValueForKey:@"formatDescriptions" error:nil] == AVKeyValueStatusLoaded) {
                    fmtDescs = at.formatDescriptions;
                }
                dispatch_semaphore_signal(sem);
            }];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            if (fmtDescs.count > 0) {
                CMFormatDescriptionRef desc = (__bridge CMFormatDescriptionRef)fmtDescs.firstObject;
                fourcc_to_str(CMFormatDescriptionGetMediaSubType(desc), out->audio_codec);
            }
        }
    }
    return 1;
}
