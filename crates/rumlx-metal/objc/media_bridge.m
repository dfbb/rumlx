#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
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

@interface RumlxPendingVideo : NSObject
@property(nonatomic) uint64_t ptsIdx;
@property(nonatomic, strong) NSData *rgbData;
@end

@implementation RumlxPendingVideo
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
@end

@implementation RumlxMp4WriterObj
- (void)dealloc {
    if (_audioFormatDesc) {
        CFRelease(_audioFormatDesc);
        _audioFormatDesc = NULL;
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
    // Bounded wait (~15 seconds max) used only for single-track (video-only) writers
    // where no cross-track interleaving backpressure exists.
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

static int append_video_rgb24_now(RumlxMp4WriterObj *w,
                                  uint64_t pts_idx,
                                  const uint8_t *rgb24,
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
            (NSString *)kCVPixelBufferIOSurfacePropertiesKey : @{},
        };
        cvr = CVPixelBufferCreate(kCFAllocatorDefault, w.width, w.height,
                                  kCVPixelFormatType_32BGRA,
                                  (__bridge CFDictionaryRef)attrs, &pb);
        if (cvr != kCVReturnSuccess || !pb) {
            media_set_err(err_buf, err_cap, "CVPixelBufferCreate failed (%d)", (int)cvr);
            return 0;
        }
    }

    CVPixelBufferLockBaseAddress(pb, 0);
    uint8_t *dst_base = (uint8_t *)CVPixelBufferGetBaseAddress(pb);
    size_t dst_stride = CVPixelBufferGetBytesPerRow(pb);
    for (uint32_t y = 0; y < w.height; ++y) {
        const uint8_t *src = rgb24 + (size_t)y * (size_t)w.width * 3u;
        uint8_t *dst = dst_base + (size_t)y * dst_stride;
        for (uint32_t x = 0; x < w.width; ++x) {
            dst[x * 4u + 0u] = src[x * 3u + 2u]; // B
            dst[x * 4u + 1u] = src[x * 3u + 1u]; // G
            dst[x * 4u + 2u] = src[x * 3u + 0u]; // R
            dst[x * 4u + 3u] = 255u;             // A
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);

    CMTime pts;
    double rounded = round(w.fps);
    if (fabs(w.fps - rounded) < 1e-4) {
        pts = CMTimeMake((int64_t)pts_idx, (int32_t)llround(rounded));
    } else {
        pts = CMTimeMake((int64_t)llround((double)pts_idx * 60000.0 / w.fps), 60000);
    }

    BOOL appended = [w.pixelAdaptor appendPixelBuffer:pb withPresentationTime:pts];
    CVPixelBufferRelease(pb);
    if (!appended) {
        const char *msg = w.writer.error ? w.writer.error.localizedDescription.UTF8String
                                         : "appendPixelBuffer returned NO";
        media_set_err(err_buf, err_cap, "failed to append video frame %llu: %s",
                      (unsigned long long)pts_idx, msg ? msg : "unknown");
        return 0;
    }
    return 1;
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

// Opportunistically drains queued video and audio items whenever either AVAssetWriterInput
// reports ready, preventing cross-track interleaving deadlocks without blocking.
static int drain_ready_queues(RumlxMp4WriterObj *w, char *err_buf, size_t err_cap) {
    for (;;) {
        BOOL progressed = NO;
        if (w.pendingVideo.count > 0 && w.videoInput.isReadyForMoreMediaData) {
            if (!check_writer_healthy(w.writer, "video", err_buf, err_cap)) {
                return 0;
            }
            RumlxPendingVideo *item = w.pendingVideo.firstObject;
            [w.pendingVideo removeObjectAtIndex:0];
            if (!append_video_rgb24_now(w, item.ptsIdx, (const uint8_t *)item.rgbData.bytes,
                                        err_buf, err_cap)) {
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

        // Hardware-accelerated H.264 via VideoToolbox.
        double estBitrate = (double)width * (double)height * fps * 0.15;
        NSInteger bitrate = (NSInteger)fmax(1500000.0, fmin(estBitrate, 40000000.0));
        NSInteger keyInterval = (NSInteger)fmax(1.0, llround(fps));

        NSDictionary *videoSettings = @{
            AVVideoCodecKey : AVVideoCodecTypeH264,
            AVVideoWidthKey : @(width),
            AVVideoHeightKey : @(height),
            AVVideoCompressionPropertiesKey : @{
                AVVideoAverageBitRateKey : @(bitrate),
                AVVideoProfileLevelKey : AVVideoProfileLevelH264HighAutoLevel,
                AVVideoExpectedSourceFrameRateKey : @(fps),
                AVVideoMaxKeyFrameIntervalKey : @(keyInterval),
            },
        };
        AVAssetWriterInput *videoInput =
            [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                               outputSettings:videoSettings];
        if (!videoInput || ![writer canAddInput:videoInput]) {
            media_set_err(err_buf, err_cap, "cannot add H.264 video input to AVAssetWriter");
            return NULL;
        }
        videoInput.expectsMediaDataInRealTime = NO;

        NSDictionary *pixelAttrs = @{
            (NSString *)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
            (NSString *)kCVPixelBufferWidthKey : @(width),
            (NSString *)kCVPixelBufferHeightKey : @(height),
            (NSString *)kCVPixelBufferIOSurfacePropertiesKey : @{},
        };
        AVAssetWriterInputPixelBufferAdaptor *adaptor =
            [AVAssetWriterInputPixelBufferAdaptor
                assetWriterInputPixelBufferAdaptorWithAssetWriterInput:videoInput
                                           sourcePixelBufferAttributes:pixelAttrs];
        [writer addInput:videoInput];

        // Optional AudioToolbox AAC audio track.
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
                AVEncoderBitRateKey : @(channels == 1 ? 96000 : 128000),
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
        if (!check_writer_healthy(w.writer, "video", err_buf, err_cap)) {
            return 0;
        }
        if (!drain_ready_queues(w, err_buf, err_cap)) {
            return 0;
        }

        if (w.pendingVideo.count == 0 && w.videoInput.isReadyForMoreMediaData) {
            return append_video_rgb24_now(w, pts_idx, rgb24, err_buf, err_cap);
        }

        if (w.audioInput != nil) {
            // Dual-track interleaving backpressure: queue this frame rather than blocking,
            // allowing the caller to supply audio chunks (or drain cleanly via pull mode in finish).
            RumlxPendingVideo *item = [[RumlxPendingVideo alloc] init];
            item.ptsIdx = pts_idx;
            item.rgbData = [NSData dataWithBytes:rgb24 length:rgb24_len];
            [w.pendingVideo addObject:item];
            return 1;
        }

        if (!wait_for_single_track_ready(w.writer, w.videoInput, "video", err_buf, err_cap)) {
            return 0;
        }
        return append_video_rgb24_now(w, pts_idx, rgb24, err_buf, err_cap);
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

        // First drain anything immediately ready on the calling thread.
        if (!drain_ready_queues(w, err_buf, err_cap)) {
            return 0;
        }

        BOOL hasPendingVideo = (w.pendingVideo.count > 0);
        BOOL hasPendingAudio = (w.audioInput != nil && w.pendingAudio.count > 0);

        if (hasPendingVideo || hasPendingAudio) {
            // Official AVAssetWriter pull-mode drain (`requestMediaDataWhenReadyOnQueue:`)
            // lets AVAssetWriter schedule video & audio interleaving concurrently with zero deadlocks.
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
                        if (vIdx >= vItems.count) {
                            vDone = YES;
                            [w.videoInput markAsFinished];
                            dispatch_group_leave(grp);
                            return;
                        }
                        RumlxPendingVideo *item = vItems[vIdx++];
                        char localErr[256] = {0};
                        if (!append_video_rgb24_now(w, item.ptsIdx,
                                                    (const uint8_t *)item.rgbData.bytes,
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
                        if (aIdx >= aItems.count) {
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

        // Load duration & track descriptions via modern async API (macOS 15+).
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
