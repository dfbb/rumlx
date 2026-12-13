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
} rumlx_mp4_probe_info;

// Creates an AVFoundation AVAssetWriter configured for VideoToolbox H.264 video
// and (when sample_rate > 0 && channels > 0) AudioToolbox AAC audio muxed into MP4.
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

int rumlx_mp4_writer_push_audio_pcm_f32(rumlx_mp4_writer *writer,
                                        const float *samples,
                                        size_t num_frames,
                                        char *err_buf,
                                        size_t err_cap);

int rumlx_mp4_writer_finish(rumlx_mp4_writer *writer, char *err_buf, size_t err_cap);

void rumlx_mp4_writer_destroy(rumlx_mp4_writer *writer);

// Native AVFoundation probe inspecting an MP4 file's video & audio tracks (zero ffmpeg).
int rumlx_mp4_probe(const char *path,
                    rumlx_mp4_probe_info *out,
                    char *err_buf,
                    size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif // RUMLX_MEDIA_BRIDGE_H
