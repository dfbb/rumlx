#ifndef RUMLX_MEDIA_BRIDGE_H
#define RUMLX_MEDIA_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rumlx_mp4_writer rumlx_mp4_writer;

typedef struct {
    int has_video;
    int has_audio;
    char video_codec[16];
    char audio_codec[16];
    uint32_t width;
    uint32_t height;
    double duration_seconds;
    char color_primaries[64];
    char transfer_function[64];
    char ycbcr_matrix[64];
} rumlx_mp4_probe_info;

// Creates an AVFoundation AVAssetWriter configured for BT.709 high-quality VBR
// VideoToolbox H.264 (NV12 IOSurface pool) and optional 192 kbps AudioToolbox AAC.
rumlx_mp4_writer *rumlx_mp4_writer_create(const char *path,
                                          uint32_t width,
                                          uint32_t height,
                                          double fps,
                                          uint32_t sample_rate,
                                          uint32_t channels,
                                          char *err_buf,
                                          size_t err_cap);

int rumlx_mp4_writer_push_video_rgb24(rumlx_mp4_writer *writer,
                                      uint64_t pts_idx,
                                      const uint8_t *rgb24,
                                      size_t rgb24_len,
                                      char *err_buf,
                                      size_t err_cap);

// Direct BT.709 NV12 frame push (Y plane [H, y_stride] + interleaved UV plane [H/2, uv_stride]).
int rumlx_mp4_writer_push_video_nv12(rumlx_mp4_writer *writer,
                                     uint64_t pts_idx,
                                     const uint8_t *y_plane,
                                     size_t y_stride,
                                     const uint8_t *uv_plane,
                                     size_t uv_stride,
                                     char *err_buf,
                                     size_t err_cap);

// Zero-copy GPU Metal RGB -> IOSurface NV12 CVPixelBuffer via CVMetalTextureCache.
// - `metal_device_ptr`: unretained id<MTLDevice> (from `rumlx_metal_ctx_device_handle`)
// - `mtl_buffer_ptr`: retained/unretained id<MTLBuffer> holding RGB pixels
// - `planar_rgb`: 1 => [3, frames, H, W] f32 in [0,1]; 0 => [frames, H, W, 3] packed
// - `is_u8`: 1 => packed RGB24 u8 [frames, H, W, 3]; 0 => f32
int rumlx_mp4_writer_push_video_metal_rgb(rumlx_mp4_writer *writer,
                                          void *metal_device_ptr,
                                          void *mtl_buffer_ptr,
                                          uint32_t frames,
                                          uint32_t frame_idx,
                                          int planar_rgb,
                                          int is_u8,
                                          uint64_t pts_idx,
                                          char *err_buf,
                                          size_t err_cap);

int rumlx_mp4_writer_push_audio_pcm_f32(rumlx_mp4_writer *writer,
                                        const float *samples,
                                        size_t num_frames,
                                        char *err_buf,
                                        size_t err_cap);

int rumlx_mp4_writer_finish(rumlx_mp4_writer *writer, char *err_buf, size_t err_cap);

void rumlx_mp4_writer_destroy(rumlx_mp4_writer *writer);

// Native AVFoundation probe inspecting an MP4 file's video & audio tracks and BT.709 metadata.
int rumlx_mp4_probe(const char *path,
                    rumlx_mp4_probe_info *out,
                    char *err_buf,
                    size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif // RUMLX_MEDIA_BRIDGE_H
