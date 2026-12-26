use bytemuck::{Pod, Zeroable};

use crate::MetalError;
use crate::buffer::MetalBuffer;
use crate::device::{KernelBinding, MetalCommandStream};

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawVideoUnpatchParams {
    total_elems: u32,
    tiles: u32,
    frames: u32,
    height: u32,
    width: u32,
    patch_frames: u32,
    patch_h: u32,
    patch_w: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawVideoBlendTileParams {
    total_elems: u32,
    canvas_w: u32,
    canvas_h: u32,
    tile_h: u32,
    tile_w: u32,
    dst_y: u32,
    dst_x: u32,
    keep_h: u32,
    keep_w: u32,
    ov_top: u32,
    ov_left: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawVideoCrossfadeParams {
    total_elems: u32,
    plane_hw: u32,
    src_frames: u32,
    dst_frames: u32,
    src_offset: u32,
    copy_frames: u32,
    has_tail: u32,
    tail_frames: u32,
    dst_offset: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawNv12Params {
    width: u32,
    height: u32,
    frames: u32,
    frame_idx: u32,
    planar_rgb: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

// ============================================================================
// Full-GPU VideoVAE Post-Processing & NV12 Buffer Converters (P0-7 / P0-10)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn video_unpatchify_dispatch(
    stream: &mut MetalCommandStream,
    kernel_name: &str,
    x: &MetalBuffer,
    y_f32: &MetalBuffer,
    tiles: usize,
    frames: usize,
    height: usize,
    width: usize,
    patch_frames: usize,
    patch_h: usize,
    patch_w: usize,
) -> Result<(), MetalError> {
    let total_elems = tiles * 3 * frames * height * width;
    if total_elems == 0 {
        return Ok(());
    }
    let params = RawVideoUnpatchParams {
        total_elems: total_elems as u32,
        tiles: tiles as u32,
        frames: frames as u32,
        height: height as u32,
        width: width as u32,
        patch_frames: patch_frames as u32,
        patch_h: patch_h as u32,
        patch_w: patch_w as u32,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: x,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: y_f32,
            offset: 0,
            index: 1,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 2,
        },
    ];
    stream.dispatch_threads(
        kernel_name,
        false,
        &bindings,
        None,
        (total_elems as u32, 1, 1),
        (256, 1, 1),
    )
}

/// GPU VideoVAE unpatchify from F32 ViT tokens -> `[tiles, 3, frames, H, W]` F32 (P0-7).
#[allow(clippy::too_many_arguments)]
pub fn video_unpatchify_f32(
    stream: &mut MetalCommandStream,
    x: &MetalBuffer,
    y_f32: &MetalBuffer,
    tiles: usize,
    frames: usize,
    height: usize,
    width: usize,
    patch_frames: usize,
    patch_h: usize,
    patch_w: usize,
) -> Result<(), MetalError> {
    video_unpatchify_dispatch(
        stream,
        "video_unpatchify_f32",
        x,
        y_f32,
        tiles,
        frames,
        height,
        width,
        patch_frames,
        patch_h,
        patch_w,
    )
}

/// GPU VideoVAE unpatchify from BF16 ViT tokens -> `[tiles, 3, frames, H, W]` F32 (P0-7).
#[allow(clippy::too_many_arguments)]
pub fn video_unpatchify_bf16(
    stream: &mut MetalCommandStream,
    x: &MetalBuffer,
    y_f32: &MetalBuffer,
    tiles: usize,
    frames: usize,
    height: usize,
    width: usize,
    patch_frames: usize,
    patch_h: usize,
    patch_w: usize,
) -> Result<(), MetalError> {
    video_unpatchify_dispatch(
        stream,
        "video_unpatchify_bf16",
        x,
        y_f32,
        tiles,
        frames,
        height,
        width,
        patch_frames,
        patch_h,
        patch_w,
    )
}

/// GPU VideoVAE unpatchify from FP16 ViT tokens -> `[tiles, 3, frames, H, W]` F32 (P0-7).
#[allow(clippy::too_many_arguments)]
pub fn video_unpatchify_f16(
    stream: &mut MetalCommandStream,
    x: &MetalBuffer,
    y_f32: &MetalBuffer,
    tiles: usize,
    frames: usize,
    height: usize,
    width: usize,
    patch_frames: usize,
    patch_h: usize,
    patch_w: usize,
) -> Result<(), MetalError> {
    video_unpatchify_dispatch(
        stream,
        "video_unpatchify_f16",
        x,
        y_f32,
        tiles,
        frames,
        height,
        width,
        patch_frames,
        patch_h,
        patch_w,
    )
}

/// GPU spatial tile feather blending onto `[3 * frames, canvas_h, canvas_w]` F32 canvas (P0-7).
#[allow(clippy::too_many_arguments)]
pub fn video_blend_tile_f32(
    stream: &mut MetalCommandStream,
    tile: &MetalBuffer,
    above: Option<&MetalBuffer>,
    left: Option<&MetalBuffer>,
    canvas: &MetalBuffer,
    channels_times_frames: usize,
    canvas_h: usize,
    canvas_w: usize,
    tile_h: usize,
    tile_w: usize,
    dst_y: usize,
    dst_x: usize,
    keep_h: usize,
    keep_w: usize,
    ov_top: usize,
    ov_left: usize,
) -> Result<(), MetalError> {
    let total_elems = channels_times_frames * keep_h * keep_w;
    if total_elems == 0 {
        return Ok(());
    }
    let params = RawVideoBlendTileParams {
        total_elems: total_elems as u32,
        canvas_w: canvas_w as u32,
        canvas_h: canvas_h as u32,
        tile_h: tile_h as u32,
        tile_w: tile_w as u32,
        dst_y: dst_y as u32,
        dst_x: dst_x as u32,
        keep_h: keep_h as u32,
        keep_w: keep_w as u32,
        ov_top: if above.is_some() { ov_top as u32 } else { 0 },
        ov_left: if left.is_some() { ov_left as u32 } else { 0 },
        pad0: 0,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: tile,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: above.unwrap_or(tile),
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: left.unwrap_or(tile),
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: canvas,
            offset: 0,
            index: 3,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 4,
        },
    ];
    stream.dispatch_threads(
        "video_blend_tile_f32",
        false,
        &bindings,
        None,
        (total_elems as u32, 1, 1),
        (256, 1, 1),
    )
}

/// GPU temporal crossfade + ImageNet denormalization + `[0, 1]` clamp to planar RGB F32 (P0-7).
#[allow(clippy::too_many_arguments)]
pub fn video_temporal_crossfade_f32(
    stream: &mut MetalCommandStream,
    canvas: &MetalBuffer,
    tail: Option<&MetalBuffer>,
    out: &MetalBuffer,
    plane_hw: usize,
    src_frames: usize,
    dst_frames: usize,
    src_offset: usize,
    copy_frames: usize,
    tail_frames: usize,
    dst_offset: usize,
) -> Result<(), MetalError> {
    let total_elems = 3 * copy_frames * plane_hw;
    if total_elems == 0 {
        return Ok(());
    }
    let params = RawVideoCrossfadeParams {
        total_elems: total_elems as u32,
        plane_hw: plane_hw as u32,
        src_frames: src_frames as u32,
        dst_frames: dst_frames as u32,
        src_offset: src_offset as u32,
        copy_frames: copy_frames as u32,
        has_tail: u32::from(tail.is_some() && tail_frames > 0),
        tail_frames: tail_frames as u32,
        dst_offset: dst_offset as u32,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: canvas,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: tail.unwrap_or(canvas),
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: out,
            offset: 0,
            index: 2,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 3,
        },
    ];
    stream.dispatch_threads(
        "video_temporal_crossfade_f32",
        false,
        &bindings,
        None,
        (total_elems as u32, 1, 1),
        (256, 1, 1),
    )
}

/// GPU BT.709 limited-range RGB F32 -> NV12 Y (`[H, W]`) + UV (`[H/2, W]`) buffer converter (P0-10).
/// Set `planar_rgb = true` for `[3, frames, H, W]` planar F32 or `false` for packed `[frames, H, W, 3]`.
#[allow(clippy::too_many_arguments)]
pub fn rgb_f32_to_nv12_buf(
    stream: &mut MetalCommandStream,
    rgb_f32: &MetalBuffer,
    y_plane: &MetalBuffer,
    uv_plane: &MetalBuffer,
    width: usize,
    height: usize,
    frames: usize,
    frame_idx: usize,
    planar_rgb: bool,
) -> Result<(), MetalError> {
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) || width == 0 || height == 0 {
        return Err(MetalError::InvalidShape(format!(
            "rgb_f32_to_nv12_buf requires positive even dimensions, got {width}x{height}"
        )));
    }
    let params = RawNv12Params {
        width: width as u32,
        height: height as u32,
        frames: frames as u32,
        frame_idx: frame_idx as u32,
        planar_rgb: u32::from(planar_rgb),
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: rgb_f32,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: y_plane,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: uv_plane,
            offset: 0,
            index: 2,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 3,
        },
    ];
    stream.dispatch_threads(
        "rgb_f32_to_nv12_buf",
        false,
        &bindings,
        None,
        ((width / 2) as u32, (height / 2) as u32, 1),
        (16, 16, 1),
    )
}

/// GPU BT.709 limited-range packed RGB24 (`u8 [H, W, 3]`) -> NV12 Y + UV buffer converter (P0-10).
pub fn rgb_u8_to_nv12_buf(
    stream: &mut MetalCommandStream,
    rgb24: &MetalBuffer,
    y_plane: &MetalBuffer,
    uv_plane: &MetalBuffer,
    width: usize,
    height: usize,
) -> Result<(), MetalError> {
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) || width == 0 || height == 0 {
        return Err(MetalError::InvalidShape(format!(
            "rgb_u8_to_nv12_buf requires positive even dimensions, got {width}x{height}"
        )));
    }
    let params = RawNv12Params {
        width: width as u32,
        height: height as u32,
        frames: 1,
        frame_idx: 0,
        planar_rgb: 0,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: rgb24,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: y_plane,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: uv_plane,
            offset: 0,
            index: 2,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 3,
        },
    ];
    stream.dispatch_threads(
        "rgb_u8_to_nv12_buf",
        false,
        &bindings,
        None,
        ((width / 2) as u32, (height / 2) as u32, 1),
        (16, 16, 1),
    )
}

