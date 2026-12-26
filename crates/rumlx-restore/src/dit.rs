//! 3B NaDiT diffusion backbone for Topaz StarLightPrecise (SLP26):
//! `IoComponents`, 32 `NaMMSRTransformerBlock`s (Blocks `0..=9` dual `vid`/`txt`,
//! Blocks `10..=31` shared `all`), 3D `mm_rope` + `text_rope` with strict BF16 angle rounding,
//! and alternating 720p equal-area windowed joint SDPA.
//!
//! Strictly mirrors `dfbb/videomod@a8d541a` (`videomod_mac_slp26.py`) and authentic
//! `nadit_blocks_3b/{io_components,blocks}` safetensors layouts without reading
//! `block_manifest.json`.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use half::bf16;
use rumlx_mlx::array::eval;
use rumlx_mlx::runtime::safe_clear_cache;
use rumlx_mlx::{Dtype, MlxArray, MlxError, SafetensorsLoader, fast, ops};
use thiserror::Error;

use crate::config::{BlockResidency, DEFAULT_Q8_START_BLOCK, PrecisionMode};
use crate::step_cache::{CacheDecision, ComputedStepOutputs, StepCacheController};

/// Hidden width of the 3B NaDiT transformer (`dim = 2560`).
pub const NADIT_DIM: usize = 2560;
/// Number of attention heads (`heads = 20`).
pub const NADIT_HEADS: usize = 20;
/// Per-head feature dimension (`head_dim = 128`, `20 * 128 = 2560`).
pub const NADIT_HEAD_DIM: usize = 128;
/// SwiGLU MLP intermediate width (`ceil((8 * 2560 / 3) / 256) * 256 = 6912`).
pub const NADIT_MLP_HIDDEN: usize = 6912;
/// Total number of `NaMMSRTransformerBlock` layers.
pub const NADIT_NUM_BLOCKS: usize = 32;
/// First block index that uses shared `all` branch weights (`0..=9` dual, `10..=31` shared).
pub const NADIT_SHARED_BLOCK_START: usize = 10;
/// Unpatched video input channels (`z:16 + cond_noisy:16 + mask:1 = 33`).
pub const NADIT_VID_IN_CHANNELS: usize = 33;
/// Unpatched video output velocity channels (`16`).
pub const NADIT_VID_OUT_CHANNELS: usize = 16;
/// Spatial 2x2 patch factor (`33 * 4 = 132 -> 2560`, `2560 -> 64 = 16 * 4`).
pub const NADIT_PATCH_SIZE: usize = 2;
/// Raw text embedding width (`pos_emb.pt: [58, 5120]`, `neg_emb.pt: [64, 5120]`).
pub const NADIT_TXT_IN_DIM: usize = 5120;
/// Sinusoidal timestep embedding width (`256`).
pub const NADIT_TIME_SINUSOID_DIM: usize = 256;
/// RMSNorm epsilon used across all NaDiT norms (`1e-5`).
pub const NADIT_RMS_NORM_EPS: f32 = 1e-5;

const IGNORED_ROPE_FREQ_KEY: &str = "attn.rope.rope.freqs";

/// Errors returned by `NaDiT3B` weight verification, RoPE, windowing, and forward execution.
#[derive(Debug, Error)]
pub enum DitError {
    #[error("required weight file not found: {}", path.display())]
    FileNotFound { path: PathBuf },

    #[error("missing tensor key `{key}` in `{component}`")]
    MissingKey { component: String, key: String },

    #[error("unexpected tensor key `{key}` in `{component}`")]
    UnexpectedKey { component: String, key: String },

    #[error("shape mismatch for `{name}`: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        name: String,
        expected: Vec<i32>,
        actual: Vec<i32>,
    },

    #[error("invalid NaDiT argument: {0}")]
    InvalidArg(String),

    #[error("MLX error: {0}")]
    Mlx(#[from] MlxError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Alternating 720p equal-area window partitioning mode (`slp26.py:1110-1126`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WindowMethod {
    /// Even blocks (`i % 2 == 0`): unshifted `720pwin_by_size_bysize`.
    Win720p,
    /// Odd blocks (`i % 2 == 1`): half-step shifted `720pswin_by_size_bysize`.
    Swin720p,
}

/// Flat token indices belonging to one spatial-temporal attention window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowSlice {
    pub indices: Vec<i32>,
}

/// Computes the 720p equal-area window partition for patched video shape `(t, h, w)`
/// (`slp26.py:1110-1126`).
///
/// Uses `window = (1, 3, 3)`, `scale = sqrt(45 * 80 / (h * w))`, `W -> H -> T` outer window
/// traversal order, and row-major `tt * h * w + yy * w + xx` token indices within each window.
pub fn window_slices(shape: (usize, usize, usize), method: WindowMethod) -> Vec<WindowSlice> {
    let (t, h, w) = shape;
    if t == 0 || h == 0 || w == 0 {
        return Vec::new();
    }

    let scale = (45.0_f64 * 80.0_f64 / ((h as f64) * (w as f64))).sqrt();
    let resized_h = ((h as f64) * scale).round_ties_even() as usize;
    let resized_w = ((w as f64) * scale).round_ties_even() as usize;

    let wt = t.max(1);
    let wh = resized_h.div_ceil(3).max(1);
    let ww = resized_w.div_ceil(3).max(1);
    let shifted = matches!(method, WindowMethod::Swin720p);

    let tb = window_bounds(t, wt, shifted);
    let hb = window_bounds(h, wh, shifted);
    let wb = window_bounds(w, ww, shifted);

    let mut out = Vec::new();
    for iw in 0..(wb.len().saturating_sub(1)) {
        for ih in 0..(hb.len().saturating_sub(1)) {
            for it in 0..(tb.len().saturating_sub(1)) {
                let mut ids = Vec::with_capacity(
                    (tb[it + 1] - tb[it]) * (hb[ih + 1] - hb[ih]) * (wb[iw + 1] - wb[iw]),
                );
                for tt in tb[it]..tb[it + 1] {
                    for yy in hb[ih]..hb[ih + 1] {
                        let row_base = tt * h * w + yy * w;
                        for xx in wb[iw]..wb[iw + 1] {
                            ids.push((row_base + xx) as i32);
                        }
                    }
                }
                if !ids.is_empty() {
                    out.push(WindowSlice { indices: ids });
                }
            }
        }
    }
    out
}

fn window_bounds(size: usize, step: usize, shifted: bool) -> Vec<usize> {
    if size == 0 {
        return Vec::new();
    }
    let step = step.max(1);
    let mut points: Vec<usize> = if !shifted || size <= step {
        (0..size).step_by(step).collect()
    } else {
        let mut pts = vec![0];
        pts.extend(((step / 2)..size).step_by(step));
        pts
    };
    if points.last().copied() != Some(size) {
        points.push(size);
    }
    points
}

/// Toggleable optimization flags for Phase B A/B benchmarking.
///
/// All flags default to `false` (strict faithful baseline matching `videomod_mac_slp26.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DitOptFlags {
    /// T1-3: Share Block 0 video QKV projection across positive & negative CFG branches.
    pub block0_shared_qkv: bool,
    /// T1-3: Batch `[vid_pos, vid_neg]` linear projections in Blocks `1..=31`.
    pub batched_cfg_vid_gemm: bool,
    /// T1-3: Fuse `proj_in_gate` + `proj_in` into a single `2560 -> 13824` GEMM.
    pub fused_mlp_gu: bool,
    /// T1-4: Group equal-length attention windows into batched SDPA buckets.
    pub bucketed_window_sdpa: bool,
    /// T1-4: Dispatch custom MLX `fast::metal_kernel` fused NaDiT operators.
    pub use_metal_kernels: bool,
    /// T1-4: Cache `txt_in` projection across diffusion steps for identical prompt buffers.
    pub cache_txt_in: bool,
}

/// Cache of precomputed half-width BF16 `(cos, sin)` tables for 3D video `mm_rope` and 1D
/// `text_rope`, plus FP32 `[N_vid, 64]` padded tables for the fused Metal QKV+RoPE+pack kernel.
///
/// Strictly mirrors `slp26.py:1026-1055`:
/// - Inverse frequencies and position-scaled angles are generated in **FP32**.
/// - Angles are **cast/rounded to BF16 BEFORE evaluating `cos` and `sin`**.
/// - The first `6 * (head_dim / 6)` channels (126 for `head_dim = 128`) are rotated in pairs,
///   while the trailing `head_dim % 6` channels (dims `126..128`) pass through bit-identically.
/// - Video cache keys include `(vid_shape, txt_len, head_dim)` so positive (`txt_len = 58`)
///   and negative (`txt_len = 64`) CFG branches never collide.
#[derive(Debug, Default)]
pub struct RopeCache {
    mm_cache: HashMap<((usize, usize, usize), usize, usize), (MlxArray, MlxArray)>,
    mm_f32_padded_cache: HashMap<((usize, usize, usize), usize), (MlxArray, MlxArray)>,
    text_cache: HashMap<(usize, usize), (MlxArray, MlxArray)>,
}

impl RopeCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of cached 3D video RoPE entries.
    pub fn mm_cache_len(&self) -> usize {
        self.mm_cache.len()
    }

    /// Returns `true` if a 3D video RoPE entry is cached for `(vid_shape, txt_len, head_dim)`.
    pub fn contains_mm_key(
        &self,
        vid_shape: (usize, usize, usize),
        txt_len: usize,
        head_dim: usize,
    ) -> bool {
        self.mm_cache.contains_key(&(vid_shape, txt_len, head_dim))
    }

    /// Number of cached 1D text RoPE entries.
    pub fn text_cache_len(&self) -> usize {
        self.text_cache.len()
    }

    /// Returns (or builds and caches) half-width BF16 `(cos_half, sin_half)` of shape
    /// `[1, t * h * w, 3 * (head_dim / 6)]` for 3D video `mm_rope`.
    pub fn get_or_build_mm_rope(
        &mut self,
        vid_shape: (usize, usize, usize),
        txt_len: usize,
        head_dim: usize,
    ) -> Result<(MlxArray, MlxArray), DitError> {
        let key = (vid_shape, txt_len, head_dim);
        if let Some((c, s)) = self.mm_cache.get(&key) {
            return Ok((c.clone(), s.clone()));
        }
        let pair = build_mm_rope_cos_sin_half(vid_shape, txt_len, head_dim)?;
        self.mm_cache.insert(key, (pair.0.clone(), pair.1.clone()));
        Ok(pair)
    }

    /// Returns (or builds and caches) `[N_vid, 64]` FP32 `(cos_h, sin_h)` tables for
    /// `head_dim = 128`, with pairs `0..63` rounded identically to BF16 `mm_rope` and pair `63`
    /// padded to `(1.0, 0.0)` so trailing channels `126..128` pass through unchanged in
    /// `crate::kernels::fused_qkv_qknorm_rope_pack_joint_sdpa_bf16`.
    pub fn get_or_build_mm_rope_f32_padded(
        &mut self,
        vid_shape: (usize, usize, usize),
        txt_len: usize,
    ) -> Result<(MlxArray, MlxArray), DitError> {
        let key = (vid_shape, txt_len);
        if let Some((c, s)) = self.mm_f32_padded_cache.get(&key) {
            return Ok((c.clone(), s.clone()));
        }
        let pair = build_mm_rope_cos_sin_half_f32_padded(vid_shape, txt_len)?;
        self.mm_f32_padded_cache
            .insert(key, (pair.0.clone(), pair.1.clone()));
        Ok(pair)
    }

    /// Returns (or builds and caches) half-width BF16 `(cos_half, sin_half)` of shape
    /// `[1, txt_len, 3 * (head_dim / 6)]` for 1D `text_rope`.
    pub fn get_or_build_text_rope(
        &mut self,
        txt_len: usize,
        head_dim: usize,
    ) -> Result<(MlxArray, MlxArray), DitError> {
        let key = (txt_len, head_dim);
        if let Some((c, s)) = self.text_cache.get(&key) {
            return Ok((c.clone(), s.clone()));
        }
        let pair = build_text_rope_cos_sin_half(txt_len, head_dim)?;
        self.text_cache
            .insert(key, (pair.0.clone(), pair.1.clone()));
        Ok(pair)
    }

    /// Applies 3D `mm_rope` to `[H, N_vid, D]` query and key tensors, caching by
    /// `(vid_shape, txt_len, D)` and preserving trailing channels `6*(D/6)..D` bit-identically.
    pub fn apply_mm_rope(
        &mut self,
        q: &MlxArray,
        k: &MlxArray,
        vid_shape: (usize, usize, usize),
        txt_len: usize,
    ) -> Result<(MlxArray, MlxArray), DitError> {
        let q_shape = q.shape();
        if q_shape.len() != 3 || k.shape() != q_shape {
            return Err(DitError::InvalidArg(format!(
                "apply_mm_rope expects matching 3D [H, N, D] q and k, got {:?} and {:?}",
                q_shape,
                k.shape()
            )));
        }
        let n_expected = vid_shape.0 * vid_shape.1 * vid_shape.2;
        if q_shape[1] as usize != n_expected {
            return Err(DitError::ShapeMismatch {
                name: "apply_mm_rope tokens".into(),
                expected: vec![q_shape[0], n_expected as i32, q_shape[2]],
                actual: q_shape,
            });
        }
        let head_dim = q_shape[2] as usize;
        let used = 6 * (head_dim / 6);
        let (cos_h, sin_h) = self.get_or_build_mm_rope(vid_shape, txt_len, head_dim)?;
        let q_out = apply_rope_half(q, &cos_h, &sin_h, used)?;
        let k_out = apply_rope_half(k, &cos_h, &sin_h, used)?;
        Ok((q_out, k_out))
    }

    /// Applies 1D `text_rope` to `[H, N_txt, D]` query and key tensors, caching by `(N_txt, D)`
    /// and preserving trailing channels `6*(D/6)..D` bit-identically.
    pub fn apply_text_rope(
        &mut self,
        q: &MlxArray,
        k: &MlxArray,
    ) -> Result<(MlxArray, MlxArray), DitError> {
        let q_shape = q.shape();
        if q_shape.len() != 3 || k.shape() != q_shape {
            return Err(DitError::InvalidArg(format!(
                "apply_text_rope expects matching 3D [H, N, D] q and k, got {:?} and {:?}",
                q_shape,
                k.shape()
            )));
        }
        let txt_len = q_shape[1] as usize;
        let head_dim = q_shape[2] as usize;
        let used = 6 * (head_dim / 6);
        let (cos_h, sin_h) = self.get_or_build_text_rope(txt_len, head_dim)?;
        let q_out = apply_rope_half(q, &cos_h, &sin_h, used)?;
        let k_out = apply_rope_half(k, &cos_h, &sin_h, used)?;
        Ok((q_out, k_out))
    }
}

/// Builds half-width BF16 `(cos_half, sin_half)` tables (`[1, t*h*w, 3*(head_dim/6)]`) for 3D
/// `mm_rope`: computes `pos * inv_freq` in FP32, rounds to BF16 BEFORE `cos`/`sin`, and stores
/// BF16 `cos`/`sin` values matching `slp26.py:1026-1055`.
pub fn build_mm_rope_cos_sin_half(
    vid_shape: (usize, usize, usize),
    txt_len: usize,
    head_dim: usize,
) -> Result<(MlxArray, MlxArray), DitError> {
    let (t, h, w) = vid_shape;
    let n = head_dim / 6;
    let half_used = 3 * n;
    let n_tok = t * h * w;
    if n == 0 || n_tok == 0 {
        return Err(DitError::InvalidArg(format!(
            "build_mm_rope_cos_sin_half requires non-empty vid_shape {vid_shape:?} and head_dim >= 6 (got {head_dim})"
        )));
    }

    let inv: Vec<f32> = (0..n)
        .map(|j| 10000.0_f32.powf(-(j as f32) / (n as f32)))
        .collect();

    let total = n_tok * half_used;
    let mut cos_buf = Vec::with_capacity(total);
    let mut sin_buf = Vec::with_capacity(total);

    for tt in 0..t {
        let pos_t = (txt_len + tt) as f32;
        for yy in 0..h {
            let pos_h = yy as f32;
            for xx in 0..w {
                let pos_w = xx as f32;
                for pos in [pos_t, pos_h, pos_w] {
                    for &freq in &inv {
                        let angle_f32 = pos * freq;
                        let angle_bf16 = bf16::from_f32(angle_f32).to_f32();
                        cos_buf.push(bf16::from_f32(angle_bf16.cos()));
                        sin_buf.push(bf16::from_f32(angle_bf16.sin()));
                    }
                }
            }
        }
    }

    let shape = [1, n_tok as i32, half_used as i32];
    let cos_arr = MlxArray::from_slice_bf16(&cos_buf, &shape)?;
    let sin_arr = MlxArray::from_slice_bf16(&sin_buf, &shape)?;
    Ok((cos_arr, sin_arr))
}

/// Builds `[N_vid, 64]` FP32 `(cos_half, sin_half)` tables for `head_dim = 128` with pair 63
/// padded to `(1.0, 0.0)` for `crate::kernels::fused_qkv_qknorm_rope_pack_joint_sdpa_bf16`.
pub fn build_mm_rope_cos_sin_half_f32_padded(
    vid_shape: (usize, usize, usize),
    txt_len: usize,
) -> Result<(MlxArray, MlxArray), DitError> {
    let (t, h, w) = vid_shape;
    let n = NADIT_HEAD_DIM / 6; // 21
    let half_dim = NADIT_HEAD_DIM / 2; // 64
    let n_tok = t * h * w;
    if n_tok == 0 {
        return Err(DitError::InvalidArg(format!(
            "build_mm_rope_cos_sin_half_f32_padded requires non-empty vid_shape {vid_shape:?}"
        )));
    }

    let inv: Vec<f32> = (0..n)
        .map(|j| 10000.0_f32.powf(-(j as f32) / (n as f32)))
        .collect();

    let total = n_tok * half_dim;
    let mut cos_buf = Vec::with_capacity(total);
    let mut sin_buf = Vec::with_capacity(total);

    for tt in 0..t {
        let pos_t = (txt_len + tt) as f32;
        for yy in 0..h {
            let pos_h = yy as f32;
            for xx in 0..w {
                let pos_w = xx as f32;
                for pos in [pos_t, pos_h, pos_w] {
                    for &freq in &inv {
                        let angle_f32 = pos * freq;
                        let angle_bf16 = bf16::from_f32(angle_f32).to_f32();
                        cos_buf.push(bf16::from_f32(angle_bf16.cos()).to_f32());
                        sin_buf.push(bf16::from_f32(angle_bf16.sin()).to_f32());
                    }
                }
                // Trailing pair 63 (channels 126..128) passes through unchanged.
                cos_buf.push(1.0_f32);
                sin_buf.push(0.0_f32);
            }
        }
    }

    let shape = [n_tok as i32, half_dim as i32];
    let cos_arr = MlxArray::from_slice_f32(&cos_buf, &shape)?;
    let sin_arr = MlxArray::from_slice_f32(&sin_buf, &shape)?;
    Ok((cos_arr, sin_arr))
}

/// Builds half-width BF16 `(cos_half, sin_half)` tables (`[1, txt_len, 3*(head_dim/6)]`) for
/// 1D `text_rope` (`slp26.py:1032-1034`).
pub fn build_text_rope_cos_sin_half(
    txt_len: usize,
    head_dim: usize,
) -> Result<(MlxArray, MlxArray), DitError> {
    let n = head_dim / 6;
    let half_used = 3 * n;
    if n == 0 || txt_len == 0 {
        return Err(DitError::InvalidArg(format!(
            "build_text_rope_cos_sin_half requires txt_len > 0 (got {txt_len}) and head_dim >= 6 (got {head_dim})"
        )));
    }

    let inv: Vec<f32> = (0..n)
        .map(|j| 10000.0_f32.powf(-(j as f32) / (n as f32)))
        .collect();

    let total = txt_len * half_used;
    let mut cos_buf = Vec::with_capacity(total);
    let mut sin_buf = Vec::with_capacity(total);
    let mut row_cos = Vec::with_capacity(n);
    let mut row_sin = Vec::with_capacity(n);

    for pos_idx in 0..txt_len {
        let pos = pos_idx as f32;
        row_cos.clear();
        row_sin.clear();
        for &freq in &inv {
            let angle_f32 = pos * freq;
            let angle_bf16 = bf16::from_f32(angle_f32).to_f32();
            row_cos.push(bf16::from_f32(angle_bf16.cos()));
            row_sin.push(bf16::from_f32(angle_bf16.sin()));
        }
        for _ in 0..3 {
            cos_buf.extend_from_slice(&row_cos);
            sin_buf.extend_from_slice(&row_sin);
        }
    }

    let shape = [1, txt_len as i32, half_used as i32];
    let cos_arr = MlxArray::from_slice_bf16(&cos_buf, &shape)?;
    let sin_arr = MlxArray::from_slice_bf16(&sin_buf, &shape)?;
    Ok((cos_arr, sin_arr))
}

fn apply_rope_half(
    x: &MlxArray,
    cos_half: &MlxArray,
    sin_half: &MlxArray,
    used: usize,
) -> Result<MlxArray, DitError> {
    let shape = x.shape();
    let h = shape[0];
    let n = shape[1];
    let d = shape[2] as usize;
    if used == 0 {
        return Ok(x.clone());
    }
    if used > d || used % 2 != 0 {
        return Err(DitError::InvalidArg(format!(
            "invalid RoPE used={used} for head_dim={d}"
        )));
    }

    let x_rot = if used == d {
        x.clone()
    } else {
        ops::slice_axis(x, -1, 0, used as i32)?
    };
    let pairs = x_rot.reshape(&[h, n, (used / 2) as i32, 2])?;
    let mut split_ab = ops::split(&pairs, 2, -1)?;
    let b = split_ab.pop().unwrap().squeeze_axis(-1)?;
    let a = split_ab.pop().unwrap().squeeze_axis(-1)?;

    let (c, s) = if x.dtype() == Dtype::BFloat16 || x.dtype() == Dtype::Float32 {
        if cos_half.dtype() == x.dtype() {
            (cos_half.clone(), sin_half.clone())
        } else {
            (cos_half.astype(x.dtype())?, sin_half.astype(x.dtype())?)
        }
    } else {
        (cos_half.astype(x.dtype())?, sin_half.astype(x.dtype())?)
    };

    let y_even = a.mul(&c)?.sub(&b.mul(&s)?)?;
    let y_odd = b.mul(&c)?.add(&a.mul(&s)?)?;
    let y_rot = ops::stack(&[&y_even, &y_odd], -1)?.reshape(&[h, n, used as i32])?;

    if used == d {
        Ok(y_rot)
    } else {
        let x_pass = ops::slice_axis(x, -1, used as i32, d as i32)?;
        Ok(ops::concatenate(&[&y_rot, &x_pass], -1)?)
    }
}

/// Sinusoidal timestep embedding (`slp26.py:1015-1016`): `cat([sin(t * f), cos(t * f)], -1)`
/// where `f_i = exp(-ln(10000) * i / (dim / 2))` for `i in 0..(dim / 2)`.
///
/// Returns `[1, dim]` in `Dtype::Float32`.
pub fn sinusoidal_embedding(t: f32, dim: usize) -> Result<MlxArray, DitError> {
    if dim == 0 || dim % 2 != 0 {
        return Err(DitError::InvalidArg(format!(
            "sinusoidal_embedding requires positive even dim, got {dim}"
        )));
    }
    let half = dim / 2;
    let log_10000 = 10000.0_f64.ln();
    let mut out = vec![0.0f32; dim];
    for i in 0..half {
        let freq = (-log_10000 * (i as f64) / (half as f64)).exp() as f32;
        let angle = t * freq;
        out[i] = angle.sin();
        out[half + i] = angle.cos();
    }
    Ok(MlxArray::from_slice_f32(&out, &[1, dim as i32])?)
}

/// Spatial 2x2 patchify from `[T, H, W, 33]` into `[T * (H/2) * (W/2), 132]` (`slp26.py:1309`).
pub fn patchify_video(vid: &MlxArray, shape: (usize, usize, usize)) -> Result<MlxArray, DitError> {
    let (t, h, w) = shape;
    if t == 0 || h < 2 || w < 2 || h % NADIT_PATCH_SIZE != 0 || w % NADIT_PATCH_SIZE != 0 {
        return Err(DitError::InvalidArg(format!(
            "patchify_video requires t >= 1 and even h, w >= 2, got {shape:?}"
        )));
    }
    let expected = [t as i32, h as i32, w as i32, NADIT_VID_IN_CHANNELS as i32];
    if vid.shape().as_slice() != expected.as_slice() {
        return Err(DitError::ShapeMismatch {
            name: "patchify_video input".into(),
            expected: expected.to_vec(),
            actual: vid.shape(),
        });
    }
    let h2 = (h / NADIT_PATCH_SIZE) as i32;
    let w2 = (w / NADIT_PATCH_SIZE) as i32;
    let n_vid = (t * (h / NADIT_PATCH_SIZE) * (w / NADIT_PATCH_SIZE)) as i32;
    let patch_dim = (NADIT_PATCH_SIZE * NADIT_PATCH_SIZE * NADIT_VID_IN_CHANNELS) as i32;
    let reshaped = vid.reshape(&[
        t as i32,
        h2,
        NADIT_PATCH_SIZE as i32,
        w2,
        NADIT_PATCH_SIZE as i32,
        NADIT_VID_IN_CHANNELS as i32,
    ])?;
    let permuted = reshaped.transpose_axes(&[0, 1, 3, 2, 4, 5])?;
    Ok(permuted.reshape(&[n_vid, patch_dim])?)
}

/// Spatial 2x2 unpatchify from `[T * (H/2) * (W/2), 64]` into `[T, H, W, 16]` (`slp26.py:1480-1481`).
pub fn unpatchify_video(
    tokens: &MlxArray,
    shape: (usize, usize, usize),
) -> Result<MlxArray, DitError> {
    let (t, h, w) = shape;
    if t == 0 || h < 2 || w < 2 || h % NADIT_PATCH_SIZE != 0 || w % NADIT_PATCH_SIZE != 0 {
        return Err(DitError::InvalidArg(format!(
            "unpatchify_video requires t >= 1 and even h, w >= 2, got {shape:?}"
        )));
    }
    let h2 = h / NADIT_PATCH_SIZE;
    let w2 = w / NADIT_PATCH_SIZE;
    let n_vid = t * h2 * w2;
    let token_dim = NADIT_PATCH_SIZE * NADIT_PATCH_SIZE * NADIT_VID_OUT_CHANNELS;
    let expected = [n_vid as i32, token_dim as i32];
    if tokens.shape().as_slice() != expected.as_slice() {
        return Err(DitError::ShapeMismatch {
            name: "unpatchify_video tokens".into(),
            expected: expected.to_vec(),
            actual: tokens.shape(),
        });
    }
    let reshaped = tokens.reshape(&[
        t as i32,
        h2 as i32,
        w2 as i32,
        NADIT_PATCH_SIZE as i32,
        NADIT_PATCH_SIZE as i32,
        NADIT_VID_OUT_CHANNELS as i32,
    ])?;
    let permuted = reshaped.transpose_axes(&[0, 1, 3, 2, 4, 5])?;
    Ok(permuted.reshape(&[t as i32, h as i32, w as i32, NADIT_VID_OUT_CHANNELS as i32])?)
}

/// Quantization group size for MLX affine Q8 weights (`T2-5`).
pub const Q8_GROUP_SIZE: i32 = 64;
/// Quantization bit width for MLX affine Q8 weights (`T2-5`).
pub const Q8_BITS: i32 = 8;

/// Weight storage for a NaDiT linear projection: either native BF16 or MLX affine Q8
/// (`group_size = 64, bits = 8, mode = "affine"`).
pub enum LinearWeight {
    Bf16(MlxArray),
    AffineQ8 {
        w: MlxArray,
        scales: MlxArray,
        biases: MlxArray,
    },
}

impl LinearWeight {
    /// Wraps a BF16 `[out, in]` weight matrix.
    pub fn from_bf16(weight: MlxArray) -> Self {
        Self::Bf16(weight)
    }

    /// Quantizes a `[out, in]` weight matrix along its last dimension using MLX affine Q8
    /// (`group_size = 64, bits = 8`).
    pub fn quantize_q8_affine(weight: &MlxArray) -> Result<Self, DitError> {
        let (w, scales, biases_opt) =
            ops::quantize(weight, Some(Q8_GROUP_SIZE), Some(Q8_BITS), "affine")?;
        let biases = biases_opt.ok_or_else(|| {
            DitError::InvalidArg("ops::quantize(..., \"affine\") returned no biases".into())
        })?;
        Ok(Self::AffineQ8 { w, scales, biases })
    }

    /// Returns `true` when this weight is stored in MLX affine Q8 format.
    pub fn is_q8(&self) -> bool {
        matches!(self, Self::AffineQ8 { .. })
    }

    /// Returns the output row count (`dim 0`) of this weight matrix.
    pub fn out_features(&self) -> i32 {
        match self {
            Self::Bf16(w) => w.dim(0),
            Self::AffineQ8 { w, .. } => w.dim(0),
        }
    }

    /// Slices rows `start..end` along output axis `0`, supporting both BF16 weights and
    /// row-quantized MLX affine Q8 `(w, scales, biases)` bit-identically.
    pub fn slice_rows(&self, start: i32, end: i32) -> Result<Self, DitError> {
        let total = self.out_features();
        if start < 0 || end < start || end > total {
            return Err(DitError::InvalidArg(format!(
                "LinearWeight::slice_rows({start}..{end}) out of bounds for out_features={total}"
            )));
        }
        match self {
            Self::Bf16(weight) => Ok(Self::Bf16(ops::slice_axis(weight, 0, start, end)?)),
            Self::AffineQ8 { w, scales, biases } => Ok(Self::AffineQ8 {
                w: ops::slice_axis(w, 0, start, end)?,
                scales: ops::slice_axis(scales, 0, start, end)?,
                biases: ops::slice_axis(biases, 0, start, end)?,
            }),
        }
    }

    /// Evaluates `x @ W^T + bias` for BF16 or quantized affine Q8 weights.
    pub fn matmul(&self, x: &MlxArray, bias: Option<&MlxArray>) -> Result<MlxArray, DitError> {
        let dt = x.dtype();
        match self {
            Self::Bf16(weight) => {
                let wt = if weight.dtype() == dt {
                    weight.transpose()?
                } else {
                    weight.astype(dt)?.transpose()?
                };
                match bias {
                    Some(b) => {
                        if b.dtype() == dt {
                            Ok(ops::addmm(b, x, &wt, 1.0, 1.0)?)
                        } else {
                            let b_cast = b.astype(dt)?;
                            Ok(ops::addmm(&b_cast, x, &wt, 1.0, 1.0)?)
                        }
                    }
                    None => Ok(x.matmul(&wt)?),
                }
            }
            Self::AffineQ8 { w, scales, biases } => {
                let out = ops::quantized_matmul(
                    x,
                    w,
                    scales,
                    Some(biases),
                    true,
                    Some(Q8_GROUP_SIZE),
                    Some(Q8_BITS),
                    "affine",
                )?;
                match bias {
                    Some(b) => {
                        if b.dtype() == out.dtype() {
                            Ok(out.add(b)?)
                        } else {
                            let b_cast = b.astype(out.dtype())?;
                            Ok(out.add(&b_cast)?)
                        }
                    }
                    None => Ok(out),
                }
            }
        }
    }

    fn eval_arrays(&self) -> Result<(), DitError> {
        match self {
            Self::Bf16(w) => eval(&[w])?,
            Self::AffineQ8 { w, scales, biases } => eval(&[w, scales, biases])?,
        }
        Ok(())
    }
}

/// Returns `true` when block `block_idx` should have its linear projections quantized to MLX
/// affine Q8 (`T2-5`) given an explicit `start_block` (clamped `>= DEFAULT_Q8_START_BLOCK`).
///
/// - Never quantizes unless `precision == PrecisionMode::Q8Mixed` AND
///   `residency == BlockResidency::Resident`.
/// - Always protects sensitive Blocks `0..start_block`.
pub fn should_quantize_block_from(
    block_idx: usize,
    precision: PrecisionMode,
    residency: BlockResidency,
    start_block: usize,
) -> bool {
    if precision != PrecisionMode::Q8Mixed || residency != BlockResidency::Resident {
        return false;
    }
    block_idx >= start_block.max(DEFAULT_Q8_START_BLOCK)
}

/// Returns `true` when block `block_idx` should have its linear projections quantized to MLX
/// affine Q8 (`T2-5`) using [`DEFAULT_Q8_START_BLOCK`].
pub fn should_quantize_block(
    block_idx: usize,
    precision: PrecisionMode,
    residency: BlockResidency,
) -> bool {
    should_quantize_block_from(block_idx, precision, residency, DEFAULT_Q8_START_BLOCK)
}

/// Dense linear projection backed by [`LinearWeight`] (`Bf16` or `AffineQ8`) and optional bias.
pub struct DenseLinear {
    pub weight: LinearWeight,
    pub bias: Option<MlxArray>,
}

impl DenseLinear {
    pub fn new(weight: LinearWeight, bias: Option<MlxArray>) -> Self {
        Self { weight, bias }
    }

    pub fn from_bf16(weight: MlxArray, bias: Option<MlxArray>) -> Self {
        Self {
            weight: LinearWeight::from_bf16(weight),
            bias,
        }
    }

    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, DitError> {
        self.weight.matmul(x, self.bias.as_ref())
    }
}

struct TimeEmbeddingWeights {
    proj_in: DenseLinear,
    proj_hid: DenseLinear,
    proj_out: DenseLinear,
}

impl TimeEmbeddingWeights {
    /// Evaluates `emb_in(t)` and splits the resulting `[2560, 6]` tensor into the 6 per-channel
    /// modulation vectors `[attn_shift, attn_scale, attn_gate, mlp_shift, mlp_scale, mlp_gate]`.
    fn forward_six(&self, t_transformed: f32) -> Result<[MlxArray; 6], DitError> {
        let sin_f32 = sinusoidal_embedding(t_transformed, NADIT_TIME_SINUSOID_DIM)?;
        let sin_bf16 = sin_f32.astype(Dtype::BFloat16)?;
        let h1 = ops::silu(&self.proj_in.forward(&sin_bf16)?)?;
        let h2 = ops::silu(&self.proj_hid.forward(&h1)?)?;
        let raw = self.proj_out.forward(&h2)?; // [1, 15360]
        let reshaped = raw.reshape(&[NADIT_DIM as i32, 6])?;
        let mut cols = ops::split(&reshaped, 6, 1)?;
        let mlp_gate = cols.pop().unwrap().squeeze_axis(1)?;
        let mlp_scale = cols.pop().unwrap().squeeze_axis(1)?;
        let mlp_shift = cols.pop().unwrap().squeeze_axis(1)?;
        let attn_gate = cols.pop().unwrap().squeeze_axis(1)?;
        let attn_scale = cols.pop().unwrap().squeeze_axis(1)?;
        let attn_shift = cols.pop().unwrap().squeeze_axis(1)?;
        Ok([
            attn_shift, attn_scale, attn_gate, mlp_shift, mlp_scale, mlp_gate,
        ])
    }
}

struct IoComponents {
    vid_in: DenseLinear,
    txt_in: DenseLinear,
    emb_in: TimeEmbeddingWeights,
    vid_out_norm_weight: MlxArray,
    vid_out_ada_scale: MlxArray,
    vid_out_ada_shift: MlxArray,
    vid_out: DenseLinear,
}

struct AdaParams {
    attn_shift: MlxArray,
    attn_scale: MlxArray,
    attn_gate: MlxArray,
    mlp_shift: MlxArray,
    mlp_scale: MlxArray,
    mlp_gate: MlxArray,
}

/// Weight storage for a NaDiT SwiGLU MLP block.
///
/// - [`Self::Fused`] is used in [`BlockResidency::Resident`] mode: stores only the concatenated
///   `[gate; up]` projection `proj_gu` (`[2 * hidden, dim]`), dropping separate `proj_in` and
///   `proj_in_gate` matrices immediately after construction (`~2.77 GiB` resident savings).
/// - [`Self::Unfused`] is used in [`BlockResidency::Streaming`] mode.
pub enum SwiGluWeights {
    Fused {
        proj_gu: DenseLinear,
        proj_out: DenseLinear,
    },
    Unfused {
        proj_in: DenseLinear,
        proj_in_gate: DenseLinear,
        proj_out: DenseLinear,
    },
}

impl SwiGluWeights {
    pub fn forward(&self, x: &MlxArray, opt_flags: &DitOptFlags) -> Result<MlxArray, DitError> {
        let (activated, proj_out) = match self {
            Self::Fused { proj_gu, proj_out } => {
                let act = if opt_flags.fused_mlp_gu {
                    let gu = proj_gu.forward(x)?;
                    if opt_flags.use_metal_kernels {
                        crate::kernels::fused_swiglu_gu_bf16(&gu)?
                    } else {
                        unfused_swiglu_gu(&gu)?
                    }
                } else {
                    let out_rows = proj_gu.weight.out_features();
                    if out_rows <= 0 || out_rows % 2 != 0 {
                        return Err(DitError::InvalidArg(format!(
                            "SwiGluWeights::Fused expects positive even out_features, got {out_rows}"
                        )));
                    }
                    let hidden = out_rows / 2;
                    let gate_w = proj_gu.weight.slice_rows(0, hidden)?;
                    let up_w = proj_gu.weight.slice_rows(hidden, out_rows)?;
                    let (gate_b, up_b) = match &proj_gu.bias {
                        Some(b) => (
                            Some(ops::slice_axis(b, 0, 0, hidden)?),
                            Some(ops::slice_axis(b, 0, hidden, out_rows)?),
                        ),
                        None => (None, None),
                    };
                    let gate = gate_w.matmul(x, gate_b.as_ref())?;
                    let up = up_w.matmul(x, up_b.as_ref())?;
                    swiglu_activation(&gate, &up)?
                };
                (act, proj_out)
            }
            Self::Unfused {
                proj_in,
                proj_in_gate,
                proj_out,
            } => {
                let gate = proj_in_gate.forward(x)?;
                let up = proj_in.forward(x)?;
                let act = swiglu_activation(&gate, &up)?;
                (act, proj_out)
            }
        };
        proj_out.forward(&activated)
    }

    fn eval_weights(&self) -> Result<(), DitError> {
        match self {
            Self::Fused { proj_gu, proj_out } => {
                proj_gu.weight.eval_arrays()?;
                proj_out.weight.eval_arrays()?;
            }
            Self::Unfused {
                proj_in,
                proj_in_gate,
                proj_out,
            } => {
                proj_in.weight.eval_arrays()?;
                proj_in_gate.weight.eval_arrays()?;
                proj_out.weight.eval_arrays()?;
            }
        }
        Ok(())
    }
}

struct BranchWeights {
    ada: AdaParams,
    norm_q: MlxArray,
    norm_k: MlxArray,
    proj_qkv: DenseLinear,
    proj_out: DenseLinear,
    mlp: SwiGluWeights,
}

struct ResolvedAda {
    attn_shift: MlxArray,
    attn_scale: MlxArray,
    attn_gate: MlxArray,
    mlp_shift: MlxArray,
    mlp_scale: MlxArray,
    mlp_gate: MlxArray,
}

impl BranchWeights {
    fn resolve_ada(&self, emb_six: &[MlxArray; 6]) -> Result<ResolvedAda, DitError> {
        Ok(ResolvedAda {
            attn_shift: emb_six[0].add(&self.ada.attn_shift)?,
            attn_scale: emb_six[1].add(&self.ada.attn_scale)?,
            attn_gate: emb_six[2].add(&self.ada.attn_gate)?,
            mlp_shift: emb_six[3].add(&self.ada.mlp_shift)?,
            mlp_scale: emb_six[4].add(&self.ada.mlp_scale)?,
            mlp_gate: emb_six[5].add(&self.ada.mlp_gate)?,
        })
    }
}

enum BlockBranches {
    Dual {
        vid: BranchWeights,
        txt: BranchWeights,
    },
    Shared {
        all: BranchWeights,
    },
}

struct NaMMSRTransformerBlock {
    branches: BlockBranches,
}

impl NaMMSRTransformerBlock {
    fn vid_branch(&self) -> &BranchWeights {
        match &self.branches {
            BlockBranches::Dual { vid, .. } => vid,
            BlockBranches::Shared { all } => all,
        }
    }

    fn txt_branch(&self) -> &BranchWeights {
        match &self.branches {
            BlockBranches::Dual { txt, .. } => txt,
            BlockBranches::Shared { all } => all,
        }
    }

    fn resolve_branches_and_ada(
        &self,
        emb_six: &[MlxArray; 6],
    ) -> Result<(&BranchWeights, &BranchWeights, ResolvedAda, Option<ResolvedAda>), DitError> {
        let vb = self.vid_branch();
        let tb = self.txt_branch();
        let v_ada = vb.resolve_ada(emb_six)?;
        let t_ada = match &self.branches {
            BlockBranches::Shared { .. } => None,
            BlockBranches::Dual { .. } => Some(tb.resolve_ada(emb_six)?),
        };
        Ok((vb, tb, v_ada, t_ada))
    }

    fn compute_branch_qkv(
        branch: &BranchWeights,
        x: &MlxArray,
        ada: &ResolvedAda,
        use_metal_kernels: bool,
    ) -> Result<MlxArray, DitError> {
        let h = rms_norm_mod_opt(x, &ada.attn_scale, &ada.attn_shift, use_metal_kernels)?;
        branch.proj_qkv.forward(&h)
    }

    fn finish_branch_residual(
        branch: &BranchWeights,
        residual_in: &MlxArray,
        attn_out: &MlxArray,
        ada: &ResolvedAda,
        opt_flags: &DitOptFlags,
    ) -> Result<MlxArray, DitError> {
        let projected = branch.proj_out.forward(attn_out)?;
        let (after_attn, mlp_in) = res_gate_rmsnorm_ada_opt(
            residual_in,
            &projected,
            &ada.attn_gate,
            &ada.mlp_scale,
            &ada.mlp_shift,
            opt_flags.use_metal_kernels,
        )?;
        let mlp_out = branch.mlp.forward(&mlp_in, opt_flags)?;
        res_gate_opt(
            &after_attn,
            &mlp_out,
            &ada.mlp_gate,
            opt_flags.use_metal_kernels,
        )
    }

    fn compute_vid_qkv(
        &self,
        vid: &MlxArray,
        emb_six: &[MlxArray; 6],
        use_metal_kernels: bool,
    ) -> Result<MlxArray, DitError> {
        let vb = self.vid_branch();
        let v_ada = vb.resolve_ada(emb_six)?;
        Self::compute_branch_qkv(vb, vid, &v_ada, use_metal_kernels)
    }

    fn eval_weights(&self) -> Result<(), DitError> {
        match &self.branches {
            BlockBranches::Dual { vid, txt } => {
                vid.proj_qkv.weight.eval_arrays()?;
                vid.proj_out.weight.eval_arrays()?;
                vid.mlp.eval_weights()?;
                txt.proj_qkv.weight.eval_arrays()?;
                txt.proj_out.weight.eval_arrays()?;
                txt.mlp.eval_weights()?;
            }
            BlockBranches::Shared { all } => {
                all.proj_qkv.weight.eval_arrays()?;
                all.proj_out.weight.eval_arrays()?;
                all.mlp.eval_weights()?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_joint(
        &self,
        vid: &MlxArray,
        txt: &MlxArray,
        emb_six: &[MlxArray; 6],
        vid_shape: (usize, usize, usize),
        window_plan: &CachedWindowPlan,
        rope_cache: &mut RopeCache,
        precomputed_qkv_v: Option<&MlxArray>,
        opt_flags: &DitOptFlags,
    ) -> Result<(MlxArray, MlxArray), DitError> {
        let (vb, tb, v_ada, t_ada) = self.resolve_branches_and_ada(emb_six)?;
        let t_ada_ref = t_ada.as_ref().unwrap_or(&v_ada);

        let qkv_v = match precomputed_qkv_v {
            Some(cached) => cached.clone(),
            None => Self::compute_branch_qkv(vb, vid, &v_ada, opt_flags.use_metal_kernels)?,
        };
        let qkv_t = Self::compute_branch_qkv(tb, txt, t_ada_ref, opt_flags.use_metal_kernels)?;

        let (yv_attn, yt_attn) = run_joint_window_attention(
            &qkv_v,
            &qkv_t,
            vb,
            tb,
            vid_shape,
            window_plan,
            rope_cache,
            opt_flags,
        )?;

        let yv_out = Self::finish_branch_residual(vb, vid, &yv_attn, &v_ada, opt_flags)?;
        let yt_out = Self::finish_branch_residual(tb, txt, &yt_attn, t_ada_ref, opt_flags)?;

        Ok((yv_out, yt_out))
    }

    /// `T1-3`: Batches `[vid_pos; vid_neg]` (and `[txt_pos; txt_neg]`) across `rms_norm_mod`,
    /// `proj_qkv`, `proj_out`, and `mlp`, splitting only for windowed joint SDPA (where
    /// `pos_txt` has 58 tokens and `neg_txt` has 64 tokens).
    ///
    /// When `share_vid_qkv == true` (Block 0 with `block0_shared_qkv`), computes `qkv_v` once
    /// from `vid_pos` and reuses it for both branches while still batching `proj_out` and `mlp`.
    #[allow(clippy::too_many_arguments)]
    fn forward_joint_cfg_batched(
        &self,
        vid_pos: &MlxArray,
        txt_pos: &MlxArray,
        vid_neg: &MlxArray,
        txt_neg: &MlxArray,
        emb_six: &[MlxArray; 6],
        vid_shape: (usize, usize, usize),
        window_plan: &CachedWindowPlan,
        rope_cache: &mut RopeCache,
        share_vid_qkv: bool,
        opt_flags: &DitOptFlags,
    ) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), DitError> {
        let n_vid = vid_pos.dim(0);
        let n_txt_pos = txt_pos.dim(0);
        let n_txt_neg = txt_neg.dim(0);

        let (vb, tb, v_ada, t_ada) = self.resolve_branches_and_ada(emb_six)?;
        let t_ada_ref = t_ada.as_ref().unwrap_or(&v_ada);

        let vid_cat = ops::concatenate(&[vid_pos, vid_neg], 0)?;
        let (qkv_vp, qkv_vn) = if share_vid_qkv {
            let shared = Self::compute_branch_qkv(vb, vid_pos, &v_ada, opt_flags.use_metal_kernels)?;
            (shared.clone(), shared)
        } else {
            let qkv_v_cat =
                Self::compute_branch_qkv(vb, &vid_cat, &v_ada, opt_flags.use_metal_kernels)?;
            let vp = ops::slice_axis(&qkv_v_cat, 0, 0, n_vid)?;
            let vn = ops::slice_axis(&qkv_v_cat, 0, n_vid, 2 * n_vid)?;
            (vp, vn)
        };

        let txt_cat = ops::concatenate(&[txt_pos, txt_neg], 0)?;
        let qkv_t_cat =
            Self::compute_branch_qkv(tb, &txt_cat, t_ada_ref, opt_flags.use_metal_kernels)?;
        let qkv_tp = ops::slice_axis(&qkv_t_cat, 0, 0, n_txt_pos)?;
        let qkv_tn = ops::slice_axis(&qkv_t_cat, 0, n_txt_pos, n_txt_pos + n_txt_neg)?;

        let (yv_attn_pos, yt_attn_pos) = run_joint_window_attention(
            &qkv_vp,
            &qkv_tp,
            vb,
            tb,
            vid_shape,
            window_plan,
            rope_cache,
            opt_flags,
        )?;
        let (yv_attn_neg, yt_attn_neg) = run_joint_window_attention(
            &qkv_vn,
            &qkv_tn,
            vb,
            tb,
            vid_shape,
            window_plan,
            rope_cache,
            opt_flags,
        )?;

        let yv_attn_cat = ops::concatenate(&[&yv_attn_pos, &yv_attn_neg], 0)?;
        let yv_out_cat = Self::finish_branch_residual(vb, &vid_cat, &yv_attn_cat, &v_ada, opt_flags)?;
        let yv_out_pos = ops::slice_axis(&yv_out_cat, 0, 0, n_vid)?;
        let yv_out_neg = ops::slice_axis(&yv_out_cat, 0, n_vid, 2 * n_vid)?;

        let yt_attn_cat = ops::concatenate(&[&yt_attn_pos, &yt_attn_neg], 0)?;
        let yt_out_cat =
            Self::finish_branch_residual(tb, &txt_cat, &yt_attn_cat, t_ada_ref, opt_flags)?;
        let yt_out_pos = ops::slice_axis(&yt_out_cat, 0, 0, n_txt_pos)?;
        let yt_out_neg = ops::slice_axis(&yt_out_cat, 0, n_txt_pos, n_txt_pos + n_txt_neg)?;

        Ok((yv_out_pos, yt_out_pos, yv_out_neg, yt_out_neg))
    }
}

struct WindowBucket {
    b_win: usize,
    n_tok: usize,
    indices: MlxArray,
}

struct CachedWindowPlan {
    window_indices: Vec<MlxArray>,
    window_lens: Vec<i32>,
    inv_perm: MlxArray,
    buckets: Vec<WindowBucket>,
    bucket_inv_perm: MlxArray,
    bucket_inv_win_perm: MlxArray,
    num_windows: usize,
}

impl CachedWindowPlan {
    fn build(shape: (usize, usize, usize), method: WindowMethod) -> Result<Self, DitError> {
        let n_vid = shape.0 * shape.1 * shape.2;
        let slices = window_slices(shape, method);
        let num_windows = slices.len();
        let mut window_indices = Vec::with_capacity(num_windows);
        let mut window_lens = Vec::with_capacity(num_windows);
        let mut inv_perm_vec = vec![-1i32; n_vid];
        let mut packed_pos = 0i32;

        // Group windows by token length `n_tok` for batched bucketed SDPA (`T1-4`), preserving
        // each window's original index so text-attention reduction can reproduce exact window
        // summation order (`0..num_windows`) bit-identically.
        let mut grouped: BTreeMap<usize, Vec<(usize, Vec<i32>)>> = BTreeMap::new();

        for (orig_w, slice) in slices.into_iter().enumerate() {
            let len = slice.indices.len();
            for &tok_id in &slice.indices {
                inv_perm_vec[tok_id as usize] = packed_pos;
                packed_pos += 1;
            }
            let idx_arr = MlxArray::from_slice_i32(&slice.indices, &[len as i32])?;
            window_indices.push(idx_arr);
            window_lens.push(len as i32);
            grouped.entry(len).or_default().push((orig_w, slice.indices));
        }

        if packed_pos as usize != n_vid || inv_perm_vec.iter().any(|&p| p < 0) {
            return Err(DitError::InvalidArg(format!(
                "window_slices({shape:?}, {method:?}) did not form an exact partition of {n_vid} tokens"
            )));
        }
        let inv_perm = MlxArray::from_slice_i32(&inv_perm_vec, &[n_vid as i32])?;

        let mut buckets = Vec::with_capacity(grouped.len());
        let mut bucket_inv_perm_vec = vec![-1i32; n_vid];
        let mut bucket_inv_win_perm_vec = vec![-1i32; num_windows];
        let mut bucket_pos = 0i32;
        let mut bucket_win_pos = 0i32;
        for (n_tok, win_list) in grouped {
            let b_win = win_list.len();
            let mut flat = Vec::with_capacity(b_win * n_tok);
            for (orig_w, ids) in win_list {
                bucket_inv_win_perm_vec[orig_w] = bucket_win_pos;
                bucket_win_pos += 1;
                for &tok_id in &ids {
                    bucket_inv_perm_vec[tok_id as usize] = bucket_pos;
                    bucket_pos += 1;
                }
                flat.extend_from_slice(&ids);
            }
            let indices = MlxArray::from_slice_i32(&flat, &[(b_win * n_tok) as i32])?;
            buckets.push(WindowBucket {
                b_win,
                n_tok,
                indices,
            });
        }
        if bucket_pos as usize != n_vid
            || bucket_inv_perm_vec.iter().any(|&p| p < 0)
            || bucket_win_pos as usize != num_windows
            || bucket_inv_win_perm_vec.iter().any(|&p| p < 0)
        {
            return Err(DitError::InvalidArg(format!(
                "bucketed window plan({shape:?}, {method:?}) did not form an exact partition of {n_vid} tokens"
            )));
        }
        let bucket_inv_perm = MlxArray::from_slice_i32(&bucket_inv_perm_vec, &[n_vid as i32])?;
        let bucket_inv_win_perm =
            MlxArray::from_slice_i32(&bucket_inv_win_perm_vec, &[num_windows as i32])?;

        Ok(Self {
            window_indices,
            window_lens,
            inv_perm,
            buckets,
            bucket_inv_perm,
            bucket_inv_win_perm,
            num_windows,
        })
    }
}

struct CachedTxtProjection {
    pos_id: u64,
    neg_id: u64,
    pos_proj: MlxArray,
    neg_proj: Option<MlxArray>,
}

/// Pure-Rust 3B NaDiT diffusion backbone supporting both `Resident` (32 preloaded blocks)
/// and `Streaming` (block-by-block load & drop) residency policies.
pub struct NaDiT3B {
    nadit_root: PathBuf,
    residency: BlockResidency,
    precision: PrecisionMode,
    io: IoComponents,
    resident_blocks: Option<Vec<NaMMSRTransformerBlock>>,
    rope_cache: RopeCache,
    window_cache: HashMap<((usize, usize, usize), WindowMethod), CachedWindowPlan>,
    txt_cache: Option<CachedTxtProjection>,
}

impl NaDiT3B {
    /// Loads and strictly validates all `io_components` and 32 `blocks/block_XXXX.safetensors`
    /// relative to `model_dir` (accepting either the root `Topaz-StarLightPrecise` directory or
    /// the `nadit_blocks_3b` subdirectory directly).
    ///
    /// Never reads `block_manifest.json`. Validates 100% of required keys and tensor shapes
    /// across all 6 IO files and all 32 block files (ignoring only `attn.rope.rope.freqs`).
    pub fn load(
        model_dir: &Path,
        residency: BlockResidency,
        precision: PrecisionMode,
    ) -> Result<Self, DitError> {
        Self::load_with_q8_start(model_dir, residency, precision, DEFAULT_Q8_START_BLOCK)
    }

    /// Like [`Self::load`], protecting Blocks `0..q8_start_block` (clamped `>= DEFAULT_Q8_START_BLOCK`)
    /// from affine Q8 quantization.
    pub fn load_with_q8_start(
        model_dir: &Path,
        residency: BlockResidency,
        precision: PrecisionMode,
        q8_start_block: usize,
    ) -> Result<Self, DitError> {
        let nadit_root = resolve_nadit_root(model_dir);
        let io = load_io_components(&nadit_root)?;

        let resident_blocks = match residency {
            BlockResidency::Resident => {
                let mut blocks = Vec::with_capacity(NADIT_NUM_BLOCKS);
                for idx in 0..NADIT_NUM_BLOCKS {
                    let quantize_q8 =
                        should_quantize_block_from(idx, precision, residency, q8_start_block);
                    let blk = load_dit_block(&nadit_root, idx, quantize_q8, true)?;
                    blk.eval_weights()?;
                    blocks.push(blk);
                }
                let _ = safe_clear_cache();
                Some(blocks)
            }
            BlockResidency::Streaming => {
                // Validate every block file header & key schema up front so corrupted/missing
                // checkpoints fail fast without materializing 6.2 GiB of weights.
                for idx in 0..NADIT_NUM_BLOCKS {
                    verify_dit_block_header(&nadit_root, idx)?;
                }
                None
            }
        };

        Ok(Self {
            nadit_root,
            residency,
            precision,
            io,
            resident_blocks,
            rope_cache: RopeCache::new(),
            window_cache: HashMap::new(),
            txt_cache: None,
        })
    }

    pub const fn residency(&self) -> BlockResidency {
        self.residency
    }

    pub const fn precision(&self) -> PrecisionMode {
        self.precision
    }

    /// Executes one diffusion step through the 3B NaDiT backbone for the positive CFG branch
    /// and (when `compute_negative == true`) the negative CFG branch.
    ///
    /// - `model_input`: `[T, H, W, 33]` (`cat([z, cond_noisy, mask], -1)`)
    /// - `t_transformed`: scalar transformed timestep from [`crate::schedule::timestep_transform`]
    /// - `shape`: `(T, H, W)` latent chunk shape (`H % 2 == 0`, `W % 2 == 0`)
    /// - `pos_txt`: `[L_pos, 5120]` (or `[1, L_pos, 5120]`)
    /// - `neg_txt`: `[L_neg, 5120]` (or `[1, L_neg, 5120]`)
    /// - Returns `(pred_pos, pred_neg)` unpatchified to `[T, H, W, 16]` in `Dtype::BFloat16`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_cfg_step(
        &mut self,
        model_input: &MlxArray,
        t_transformed: f32,
        shape: (usize, usize, usize),
        pos_txt: &MlxArray,
        neg_txt: &MlxArray,
        compute_negative: bool,
        opt_flags: &DitOptFlags,
    ) -> Result<(MlxArray, Option<MlxArray>), DitError> {
        let (pred_pos, pred_neg, _hit) = self.forward_cfg_step_cached(
            model_input,
            t_transformed,
            shape,
            pos_txt,
            neg_txt,
            compute_negative,
            opt_flags,
            0,
            1,
            None,
        )?;
        Ok((pred_pos, pred_neg))
    }

    /// Executes one diffusion step through the 3B NaDiT backbone with optional Tier 2 step caching
    /// (`T2-1..T2-4`). Returns `(pred_pos, pred_neg, was_cache_hit)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_cfg_step_cached(
        &mut self,
        model_input: &MlxArray,
        t_transformed: f32,
        shape: (usize, usize, usize),
        pos_txt: &MlxArray,
        neg_txt: &MlxArray,
        compute_negative: bool,
        opt_flags: &DitOptFlags,
        step_idx: usize,
        total_steps: usize,
        mut step_cache: Option<&mut (dyn StepCacheController + '_)>,
    ) -> Result<(MlxArray, Option<MlxArray>, bool), DitError> {
        let model_bf16 = ensure_bf16(model_input)?;
        let patches = patchify_video(&model_bf16, shape)?;
        let vid_init = self.io.vid_in.forward(&patches)?; // [N_vid, 2560]
        let patched_shape = (
            shape.0,
            shape.1 / NADIT_PATCH_SIZE,
            shape.2 / NADIT_PATCH_SIZE,
        );
        let emb_six = self.io.emb_in.forward_six(t_transformed)?;

        let (mut txt_pos, mut txt_neg) =
            self.project_cfg_texts(pos_txt, neg_txt, compute_negative, opt_flags)?;

        let mut vid_pos = vid_init.clone();
        let mut vid_neg = if compute_negative {
            Some(vid_init.clone())
        } else {
            None
        };

        // Pre-populate both even/odd window plans before the block loop so borrows stay clean.
        self.ensure_window_plan(patched_shape, WindowMethod::Win720p)?;
        self.ensure_window_plan(patched_shape, WindowMethod::Swin720p)?;

        let mut block0_probe: Option<(MlxArray, Option<MlxArray>, MlxArray, Option<MlxArray>)> =
            None;

        for block_idx in 0..NADIT_NUM_BLOCKS {
            let method = if block_idx % 2 == 0 {
                WindowMethod::Win720p
            } else {
                WindowMethod::Swin720p
            };
            let window_plan = self
                .window_cache
                .get(&(patched_shape, method))
                .expect("window plan pre-populated");

            let streamed_block = if self.resident_blocks.is_none() {
                Some(load_dit_block(&self.nadit_root, block_idx, false, false)?)
            } else {
                None
            };
            let block: &NaMMSRTransformerBlock = match (&self.resident_blocks, &streamed_block) {
                (Some(blocks), _) => &blocks[block_idx],
                (None, Some(blk)) => blk,
                (None, None) => unreachable!(),
            };

            if compute_negative && opt_flags.batched_cfg_vid_gemm {
                let vn_in = vid_neg.as_ref().expect("vid_neg initialized");
                let tn_in = txt_neg.as_ref().expect("txt_neg initialized");
                let share_vid_qkv = opt_flags.block0_shared_qkv && block_idx == 0;
                let (next_vp, next_tp, next_vn, next_tn) = block.forward_joint_cfg_batched(
                    &vid_pos,
                    &txt_pos,
                    vn_in,
                    tn_in,
                    &emb_six,
                    patched_shape,
                    window_plan,
                    &mut self.rope_cache,
                    share_vid_qkv,
                    opt_flags,
                )?;
                vid_pos = next_vp;
                txt_pos = next_tp;
                vid_neg = Some(next_vn);
                txt_neg = Some(next_tn);
            } else {
                let shared_qkv_v = if opt_flags.block0_shared_qkv
                    && compute_negative
                    && block_idx == 0
                {
                    Some(block.compute_vid_qkv(&vid_pos, &emb_six, opt_flags.use_metal_kernels)?)
                } else {
                    None
                };

                let (next_vp, next_tp) = block.forward_joint(
                    &vid_pos,
                    &txt_pos,
                    &emb_six,
                    patched_shape,
                    window_plan,
                    &mut self.rope_cache,
                    shared_qkv_v.as_ref(),
                    opt_flags,
                )?;
                vid_pos = next_vp;
                txt_pos = next_tp;

                if compute_negative {
                    let vn_in = vid_neg.as_ref().expect("vid_neg initialized");
                    let tn_in = txt_neg.as_ref().expect("txt_neg initialized");
                    let (next_vn, next_tn) = block.forward_joint(
                        vn_in,
                        tn_in,
                        &emb_six,
                        patched_shape,
                        window_plan,
                        &mut self.rope_cache,
                        shared_qkv_v.as_ref(),
                        opt_flags,
                    )?;
                    vid_neg = Some(next_vn);
                    txt_neg = Some(next_tn);
                }
            }

            if self.residency == BlockResidency::Streaming {
                // Materialize outputs BEFORE dropping the streamed block so MLX frees the
                // previous layer's weight buffers instead of retaining all 32 blocks in the graph.
                if let (Some(vn), Some(tn)) = (&vid_neg, &txt_neg) {
                    eval(&[&vid_pos, &txt_pos, vn, tn])?;
                } else {
                    eval(&[&vid_pos, &txt_pos])?;
                }
                drop(streamed_block);
            } else if (block_idx + 1) % 2 == 0 {
                // Keep lazy graph depth and peak Metal memory bounded (~18-24 GiB at 720p).
                if let (Some(vn), Some(tn)) = (&vid_neg, &txt_neg) {
                    eval(&[&vid_pos, &txt_pos, vn, tn])?;
                } else {
                    eval(&[&vid_pos, &txt_pos])?;
                }
            }

            // Tier 2 step-cache probe after Block 0 completes.
            if block_idx == 0
                && let Some(cache) = step_cache.as_deref_mut()
            {
                let delta0_pos = vid_pos.sub(&vid_init)?;
                let delta0_neg = match &vid_neg {
                    Some(vn) => Some(vn.sub(&vid_init)?),
                    None => None,
                };
                match cache.decide_step(step_idx, total_steps, &delta0_pos, delta0_neg.as_ref())? {
                    CacheDecision::ReuseResidual {
                        pos_residual,
                        neg_residual,
                    } => {
                        let vp_final = vid_pos.add(&pos_residual)?;
                        let vn_final = match (&vid_neg, &neg_residual) {
                            (Some(vn), Some(nr)) => Some(vn.add(nr)?),
                            _ => None,
                        };
                        let pred_pos = self.finish_output(&vp_final, &emb_six, shape)?;
                        let pred_neg = match &vn_final {
                            Some(vn) => Some(self.finish_output(vn, &emb_six, shape)?),
                            None => None,
                        };
                        if self.residency == BlockResidency::Streaming {
                            if let Some(ref pn) = pred_neg {
                                eval(&[&pred_pos, pn])?;
                            } else {
                                eval(&[&pred_pos])?;
                            }
                            let _ = safe_clear_cache();
                        }
                        return Ok((pred_pos, pred_neg, true));
                    }
                    CacheDecision::ReuseVelocity { pos_vel, neg_vel } => {
                        return Ok((pos_vel, neg_vel, true));
                    }
                    CacheDecision::Compute => {
                        block0_probe =
                            Some((delta0_pos, delta0_neg, vid_pos.clone(), vid_neg.clone()));
                    }
                }
            }
        }

        let pred_pos = self.finish_output(&vid_pos, &emb_six, shape)?;
        let pred_neg = match &vid_neg {
            Some(vn) => Some(self.finish_output(vn, &emb_six, shape)?),
            None => None,
        };

        if let (Some(cache), Some((delta0_pos, delta0_neg, vid_pos_after_b0, vid_neg_after_b0))) =
            (step_cache.as_deref_mut(), block0_probe)
        {
            let residual_pos = vid_pos.sub(&vid_pos_after_b0)?;
            let residual_neg = match (&vid_neg, &vid_neg_after_b0) {
                (Some(vn), Some(vn0)) => Some(vn.sub(vn0)?),
                _ => None,
            };
            cache.record_computed(
                step_idx,
                &ComputedStepOutputs {
                    delta0_pos: &delta0_pos,
                    delta0_neg: delta0_neg.as_ref(),
                    residual_pos: &residual_pos,
                    residual_neg: residual_neg.as_ref(),
                    vel_pos: &pred_pos,
                    vel_neg: pred_neg.as_ref(),
                },
            )?;
        }

        if self.residency == BlockResidency::Streaming {
            if let Some(ref pn) = pred_neg {
                eval(&[&pred_pos, pn])?;
            } else {
                eval(&[&pred_pos])?;
            }
            let _ = safe_clear_cache();
        }

        Ok((pred_pos, pred_neg, false))
    }

    fn ensure_window_plan(
        &mut self,
        patched_shape: (usize, usize, usize),
        method: WindowMethod,
    ) -> Result<(), DitError> {
        let key = (patched_shape, method);
        if !self.window_cache.contains_key(&key) {
            let plan = CachedWindowPlan::build(patched_shape, method)?;
            self.window_cache.insert(key, plan);
        }
        Ok(())
    }

    fn project_cfg_texts(
        &mut self,
        pos_txt: &MlxArray,
        neg_txt: &MlxArray,
        compute_negative: bool,
        opt_flags: &DitOptFlags,
    ) -> Result<(MlxArray, Option<MlxArray>), DitError> {
        let pos_id = pos_txt.array_id();
        let neg_id = neg_txt.array_id();

        if opt_flags.cache_txt_in
            && let Some(ref cached) = self.txt_cache
            && cached.pos_id == pos_id
            && (!compute_negative || (cached.neg_id == neg_id && cached.neg_proj.is_some()))
        {
            return Ok((
                cached.pos_proj.clone(),
                if compute_negative {
                    cached.neg_proj.clone()
                } else {
                    None
                },
            ));
        }

        let pos_2d = normalize_text_input(pos_txt, "pos_txt")?;
        let pos_proj = self.io.txt_in.forward(&pos_2d)?;
        let neg_proj = if compute_negative {
            let neg_2d = normalize_text_input(neg_txt, "neg_txt")?;
            Some(self.io.txt_in.forward(&neg_2d)?)
        } else {
            None
        };

        if opt_flags.cache_txt_in {
            self.txt_cache = Some(CachedTxtProjection {
                pos_id,
                neg_id,
                pos_proj: pos_proj.clone(),
                neg_proj: neg_proj.clone(),
            });
        }

        Ok((pos_proj, neg_proj))
    }

    fn finish_output(
        &self,
        vid_hidden: &MlxArray,
        emb_six: &[MlxArray; 6],
        shape: (usize, usize, usize),
    ) -> Result<MlxArray, DitError> {
        // Matches `slp26.py:1312-1314`:
        // `vid_out_norm(x) * (out_scale + e[:, 1]) + (out_shift + e[:, 0])` -> `vid_out`
        let out_shift = self.io.vid_out_ada_shift.add(&emb_six[0])?;
        let out_scale = self.io.vid_out_ada_scale.add(&emb_six[1])?;
        let normed = rms_norm_affine(vid_hidden, &self.io.vid_out_norm_weight)?;
        let modulated = normed.mul(&out_scale)?.add(&out_shift)?;
        let tokens = self.io.vid_out.forward(&modulated)?;
        unpatchify_video(&tokens, shape)
    }
}

fn normalize_text_input(txt: &MlxArray, name: &str) -> Result<MlxArray, DitError> {
    let sh = txt.shape();
    let txt_2d = match sh.as_slice() {
        [len, dim] if *len > 0 && *dim == NADIT_TXT_IN_DIM as i32 => txt.clone(),
        [1, len, dim] if *len > 0 && *dim == NADIT_TXT_IN_DIM as i32 => txt.squeeze_axis(0)?,
        _ => {
            return Err(DitError::ShapeMismatch {
                name: name.to_string(),
                expected: vec![-1, NADIT_TXT_IN_DIM as i32],
                actual: sh,
            });
        }
    };
    ensure_bf16(&txt_2d)
}

#[inline]
fn ensure_bf16(arr: &MlxArray) -> Result<MlxArray, DitError> {
    if arr.dtype() == Dtype::BFloat16 {
        Ok(arr.clone())
    } else {
        Ok(arr.astype(Dtype::BFloat16)?)
    }
}

#[inline]
fn swiglu_activation(gate: &MlxArray, up: &MlxArray) -> Result<MlxArray, DitError> {
    Ok(ops::silu(gate)?.mul(up)?)
}

/// Unfused MLX counterpart of [`crate::kernels::fused_swiglu_gu_bf16`]: splits `[N, 2*H]`
/// into `[gate, up]` and computes native BF16 `silu(gate) * up` matching `slp26.py`.
pub fn unfused_swiglu_gu(gu: &MlxArray) -> Result<MlxArray, DitError> {
    let mut parts = ops::split(gu, 2, -1)?;
    let up = parts.pop().unwrap();
    let gate = parts.pop().unwrap();
    swiglu_activation(&gate, &up)
}

/// Unfused MLX counterpart of [`crate::kernels::fused_rmsnorm_ada_2560_bf16`]: computes
/// `rms_norm(x, eps = 1e-5) * scale + shift` with FP32 RMS variance and native BF16 I/O.
#[inline]
pub fn unfused_rms_norm_mod(
    x: &MlxArray,
    scale: &MlxArray,
    shift: &MlxArray,
) -> Result<MlxArray, DitError> {
    let normed = fast::rms_norm(x, None, NADIT_RMS_NORM_EPS)?;
    Ok(normed.mul(scale)?.add(shift)?)
}

/// Unfused MLX counterpart of [`crate::kernels::fused_res_gate_bf16`]: computes native BF16
/// `x + gate * proj` matching `slp26.py`.
#[inline]
pub fn unfused_res_gate(
    x: &MlxArray,
    proj: &MlxArray,
    gate: &MlxArray,
) -> Result<MlxArray, DitError> {
    Ok(x.add(&gate.mul(proj)?)?)
}

/// Unfused MLX counterpart of [`crate::kernels::fused_res_gate_rmsnorm_ada_2560_bf16`]:
/// computes `y = x + attn_gate * proj` and `h2 = rms_norm(y) * mlp_scale + mlp_shift`.
#[inline]
pub fn unfused_res_gate_rmsnorm_ada(
    x: &MlxArray,
    proj: &MlxArray,
    attn_gate: &MlxArray,
    mlp_scale: &MlxArray,
    mlp_shift: &MlxArray,
) -> Result<(MlxArray, MlxArray), DitError> {
    let y = unfused_res_gate(x, proj, attn_gate)?;
    let h2 = unfused_rms_norm_mod(&y, mlp_scale, mlp_shift)?;
    Ok((y, h2))
}

#[inline]
fn rms_norm_mod_opt(
    x: &MlxArray,
    scale: &MlxArray,
    shift: &MlxArray,
    use_metal_kernels: bool,
) -> Result<MlxArray, DitError> {
    if use_metal_kernels {
        Ok(crate::kernels::fused_rmsnorm_ada_2560_bf16(
            x, scale, shift,
        )?)
    } else {
        unfused_rms_norm_mod(x, scale, shift)
    }
}

#[inline]
fn res_gate_rmsnorm_ada_opt(
    x: &MlxArray,
    proj: &MlxArray,
    attn_gate: &MlxArray,
    mlp_scale: &MlxArray,
    mlp_shift: &MlxArray,
    use_metal_kernels: bool,
) -> Result<(MlxArray, MlxArray), DitError> {
    if use_metal_kernels {
        Ok(crate::kernels::fused_res_gate_rmsnorm_ada_2560_bf16(
            x, proj, attn_gate, mlp_scale, mlp_shift,
        )?)
    } else {
        unfused_res_gate_rmsnorm_ada(x, proj, attn_gate, mlp_scale, mlp_shift)
    }
}

#[inline]
fn res_gate_opt(
    y: &MlxArray,
    mlp_out: &MlxArray,
    mlp_gate: &MlxArray,
    use_metal_kernels: bool,
) -> Result<MlxArray, DitError> {
    if use_metal_kernels {
        Ok(crate::kernels::fused_res_gate_bf16(y, mlp_out, mlp_gate)?)
    } else {
        unfused_res_gate(y, mlp_out, mlp_gate)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_joint_window_attention(
    qkv_v: &MlxArray,
    qkv_t: &MlxArray,
    vb: &BranchWeights,
    tb: &BranchWeights,
    vid_shape: (usize, usize, usize),
    window_plan: &CachedWindowPlan,
    rope_cache: &mut RopeCache,
    opt_flags: &DitOptFlags,
) -> Result<(MlxArray, MlxArray), DitError> {
    let n_vid = qkv_v.dim(0);
    let n_txt = qkv_t.dim(0);
    let heads_i32 = NADIT_HEADS as i32;
    let head_dim_i32 = NADIT_HEAD_DIM as i32;
    let dim_i32 = NADIT_DIM as i32;

    let (qt, kt, vt) = split_qkv_to_heads(qkv_t, n_txt, heads_i32, head_dim_i32)?;
    let qt = rms_norm_affine(&qt, &tb.norm_q)?;
    let kt = rms_norm_affine(&kt, &tb.norm_k)?;
    let (qt, kt) = rope_cache.apply_text_rope(&qt, &kt)?;

    if opt_flags.bucketed_window_sdpa && opt_flags.use_metal_kernels {
        let (cos_h, sin_h) =
            rope_cache.get_or_build_mm_rope_f32_padded(vid_shape, n_txt as usize)?;
        return windowed_joint_attention_bucketed_metal(
            qkv_v,
            &vb.norm_q,
            &vb.norm_k,
            &cos_h,
            &sin_h,
            &qt,
            &kt,
            &vt,
            window_plan,
        );
    }

    let (qv, kv, vv) = split_qkv_to_heads(qkv_v, n_vid, heads_i32, head_dim_i32)?;
    let qv = rms_norm_affine(&qv, &vb.norm_q)?;
    let kv = rms_norm_affine(&kv, &vb.norm_k)?;
    let (qv, kv) = rope_cache.apply_mm_rope(&qv, &kv, vid_shape, n_txt as usize)?;

    if opt_flags.bucketed_window_sdpa {
        return windowed_joint_attention_bucketed_mlx(&qv, &kv, &vv, &qt, &kt, &vt, window_plan);
    }

    let (outs_v, outs_t) = windowed_joint_attention(&qv, &kv, &vv, &qt, &kt, &vt, window_plan)?;
    let yv_attn = outs_v.swapaxes(0, 1)?.reshape(&[n_vid, dim_i32])?;
    let yt_attn = outs_t.swapaxes(0, 1)?.reshape(&[n_txt, dim_i32])?;
    Ok((yv_attn, yt_attn))
}

/// Unfused MLX counterpart of [`crate::kernels::fused_qkv_qknorm_rope_pack_joint_sdpa_bf16`]:
/// splits `qkv_v`, applies FP32 QK-RMSNorm + FP32 3D `mm_rope` with a single BF16 cast, gathers
/// bucket window tokens, and concatenates `[qt, kt, vt]`.
#[allow(clippy::too_many_arguments)]
pub fn unfused_qkv_qknorm_rope_pack_joint_sdpa(
    qkv_v: &MlxArray,
    norm_q: &MlxArray,
    norm_k: &MlxArray,
    vid_shape: (usize, usize, usize),
    qt: &MlxArray,
    kt: &MlxArray,
    vt: &MlxArray,
    bucket_indices: &MlxArray,
    b_win: usize,
    n_tok: usize,
    rope_cache: &mut RopeCache,
) -> Result<(MlxArray, MlxArray, MlxArray), DitError> {
    let n_vid = qkv_v.dim(0);
    let n_txt = qt.dim(1);
    let heads_i32 = NADIT_HEADS as i32;
    let head_dim_i32 = NADIT_HEAD_DIM as i32;
    let b_i32 = b_win as i32;
    let t_i32 = n_tok as i32;

    let (qv, kv, vv) = split_qkv_to_heads(qkv_v, n_vid, heads_i32, head_dim_i32)?;
    let qv = rms_norm_affine(&qv, norm_q)?;
    let kv = rms_norm_affine(&kv, norm_k)?;
    let (qv, kv) = rope_cache.apply_mm_rope(&qv, &kv, vid_shape, n_txt as usize)?;

    let qv_b = ops::take_axis(&qv, bucket_indices, 1)?
        .reshape(&[heads_i32, b_i32, t_i32, head_dim_i32])?
        .swapaxes(0, 1)?;
    let kv_b = ops::take_axis(&kv, bucket_indices, 1)?
        .reshape(&[heads_i32, b_i32, t_i32, head_dim_i32])?
        .swapaxes(0, 1)?;
    let vv_b = ops::take_axis(&vv, bucket_indices, 1)?
        .reshape(&[heads_i32, b_i32, t_i32, head_dim_i32])?
        .swapaxes(0, 1)?;

    let txt_b_shape = [b_i32, heads_i32, n_txt, head_dim_i32];
    let qt_b = ops::broadcast_to(&qt.expand_dims(0)?, &txt_b_shape)?;
    let kt_b = ops::broadcast_to(&kt.expand_dims(0)?, &txt_b_shape)?;
    let vt_b = ops::broadcast_to(&vt.expand_dims(0)?, &txt_b_shape)?;

    let q_pack = ops::concatenate(&[&qv_b, &qt_b], 2)?;
    let k_pack = ops::concatenate(&[&kv_b, &kt_b], 2)?;
    let v_pack = ops::concatenate(&[&vv_b, &vt_b], 2)?;
    Ok((q_pack, k_pack, v_pack))
}

/// Unfused MLX counterpart of [`crate::kernels::unpack_sdpa_all_vid_bf16`].
pub fn unfused_unpack_sdpa_all_vid(
    packed_vid: &MlxArray,
    inv_tok_perm: &MlxArray,
    n_vid: usize,
) -> Result<MlxArray, DitError> {
    let outs_v = ops::take_axis(packed_vid, inv_tok_perm, 1)?;
    Ok(outs_v
        .swapaxes(0, 1)?
        .reshape(&[n_vid as i32, NADIT_DIM as i32])?)
}

#[allow(clippy::too_many_arguments)]
fn windowed_joint_attention_bucketed_metal(
    qkv_v: &MlxArray,
    norm_q: &MlxArray,
    norm_k: &MlxArray,
    cos_h: &MlxArray,
    sin_h: &MlxArray,
    qt: &MlxArray,
    kt: &MlxArray,
    vt: &MlxArray,
    plan: &CachedWindowPlan,
) -> Result<(MlxArray, MlxArray), DitError> {
    let n_vid = qkv_v.dim(0) as usize;
    let n_txt = qt.dim(1) as usize;
    let heads_i32 = NADIT_HEADS as i32;
    let head_dim_i32 = NADIT_HEAD_DIM as i32;
    let dim_i32 = NADIT_DIM as i32;
    let scale = 1.0 / (NADIT_HEAD_DIM as f32).sqrt();

    let mut vid_parts = Vec::with_capacity(plan.buckets.len());
    let mut txt_parts = Vec::with_capacity(plan.buckets.len());

    for bucket in &plan.buckets {
        let (q_pack, k_pack, v_pack) = crate::kernels::fused_qkv_qknorm_rope_pack_joint_sdpa_bf16(
            qkv_v,
            norm_q,
            norm_k,
            cos_h,
            sin_h,
            qt,
            kt,
            vt,
            &bucket.indices,
            bucket.b_win,
            bucket.n_tok,
            n_txt,
        )?;
        let attn =
            fast::scaled_dot_product_attention(&q_pack, &k_pack, &v_pack, scale, "", None, None)?;

        let a_v = ops::slice_axis(&attn, 2, 0, bucket.n_tok as i32)?
            .swapaxes(0, 1)?
            .reshape(&[
                heads_i32,
                (bucket.b_win * bucket.n_tok) as i32,
                head_dim_i32,
            ])?;
        vid_parts.push(a_v);

        let a_t = ops::slice_axis(&attn, 2, bucket.n_tok as i32, (bucket.n_tok + n_txt) as i32)?
            .astype(Dtype::Float32)?;
        txt_parts.push(a_t);
    }

    let vid_refs: Vec<&MlxArray> = vid_parts.iter().collect();
    let packed_vid = ops::concatenate(&vid_refs, 1)?; // [20, n_vid, 128]
    let yv_attn =
        crate::kernels::unpack_sdpa_all_vid_bf16(&packed_vid, &plan.bucket_inv_perm, n_vid)?;

    let outs_t = finalize_bucketed_text_attn(&txt_parts, &plan.bucket_inv_win_perm, plan.num_windows, qt)?;
    let yt_attn = outs_t.swapaxes(0, 1)?.reshape(&[n_txt as i32, dim_i32])?;
    Ok((yv_attn, yt_attn))
}

fn windowed_joint_attention_bucketed_mlx(
    qv: &MlxArray,
    kv: &MlxArray,
    vv: &MlxArray,
    qt: &MlxArray,
    kt: &MlxArray,
    vt: &MlxArray,
    plan: &CachedWindowPlan,
) -> Result<(MlxArray, MlxArray), DitError> {
    let n_vid = qv.dim(1);
    let n_txt = qt.dim(1);
    let heads_i32 = NADIT_HEADS as i32;
    let head_dim_i32 = NADIT_HEAD_DIM as i32;
    let dim_i32 = NADIT_DIM as i32;
    let scale = 1.0 / (NADIT_HEAD_DIM as f32).sqrt();

    let qt_exp = qt.expand_dims(0)?;
    let kt_exp = kt.expand_dims(0)?;
    let vt_exp = vt.expand_dims(0)?;

    let mut vid_parts = Vec::with_capacity(plan.buckets.len());
    let mut txt_parts = Vec::with_capacity(plan.buckets.len());

    for bucket in &plan.buckets {
        let b_i32 = bucket.b_win as i32;
        let t_i32 = bucket.n_tok as i32;
        let qv_b = ops::take_axis(qv, &bucket.indices, 1)?
            .reshape(&[heads_i32, b_i32, t_i32, head_dim_i32])?
            .swapaxes(0, 1)?;
        let kv_b = ops::take_axis(kv, &bucket.indices, 1)?
            .reshape(&[heads_i32, b_i32, t_i32, head_dim_i32])?
            .swapaxes(0, 1)?;
        let vv_b = ops::take_axis(vv, &bucket.indices, 1)?
            .reshape(&[heads_i32, b_i32, t_i32, head_dim_i32])?
            .swapaxes(0, 1)?;

        let txt_b_shape = [b_i32, heads_i32, n_txt, head_dim_i32];
        let qt_b = ops::broadcast_to(&qt_exp, &txt_b_shape)?;
        let kt_b = ops::broadcast_to(&kt_exp, &txt_b_shape)?;
        let vt_b = ops::broadcast_to(&vt_exp, &txt_b_shape)?;

        let q_pack = ops::concatenate(&[&qv_b, &qt_b], 2)?;
        let k_pack = ops::concatenate(&[&kv_b, &kt_b], 2)?;
        let v_pack = ops::concatenate(&[&vv_b, &vt_b], 2)?;

        let attn =
            fast::scaled_dot_product_attention(&q_pack, &k_pack, &v_pack, scale, "", None, None)?;

        let a_v = ops::slice_axis(&attn, 2, 0, t_i32)?
            .swapaxes(0, 1)?
            .reshape(&[heads_i32, b_i32 * t_i32, head_dim_i32])?;
        vid_parts.push(a_v);

        let a_t = ops::slice_axis(&attn, 2, t_i32, t_i32 + n_txt)?.astype(Dtype::Float32)?;
        txt_parts.push(a_t);
    }

    let vid_refs: Vec<&MlxArray> = vid_parts.iter().collect();
    let packed_vid = ops::concatenate(&vid_refs, 1)?;
    let yv_attn = unfused_unpack_sdpa_all_vid(&packed_vid, &plan.bucket_inv_perm, n_vid as usize)?;

    let outs_t = finalize_bucketed_text_attn(&txt_parts, &plan.bucket_inv_win_perm, plan.num_windows, qt)?;
    let yt_attn = outs_t.swapaxes(0, 1)?.reshape(&[n_txt, dim_i32])?;
    Ok((yv_attn, yt_attn))
}

fn finalize_bucketed_text_attn(
    txt_parts: &[MlxArray],
    bucket_inv_win_perm: &MlxArray,
    num_windows: usize,
    qt: &MlxArray,
) -> Result<MlxArray, DitError> {
    if txt_parts.is_empty() || num_windows == 0 {
        return Ok(MlxArray::zeros(&qt.shape(), qt.dtype())?);
    }
    let refs: Vec<&MlxArray> = txt_parts.iter().collect();
    let all_bucketed = ops::concatenate(&refs, 0)?; // [num_windows, H, N_txt, D] FP32
    let ordered = ops::take_axis(&all_bucketed, bucket_inv_win_perm, 0)?;
    let mut acc = ops::slice_axis(&ordered, 0, 0, 1)?.squeeze_axis(0)?;
    for w in 1..num_windows {
        let wi = ops::slice_axis(&ordered, 0, w as i32, (w + 1) as i32)?.squeeze_axis(0)?;
        acc = acc.add(&wi)?;
    }
    let avg_f32 = if num_windows > 1 {
        acc.div(&MlxArray::from_f32(num_windows as f32))?
    } else {
        acc
    };
    if qt.dtype() == Dtype::Float32 {
        Ok(avg_f32)
    } else {
        Ok(avg_f32.astype(qt.dtype())?)
    }
}

#[inline]
fn rms_norm_affine(x: &MlxArray, weight: &MlxArray) -> Result<MlxArray, DitError> {
    if weight.dtype() == x.dtype() {
        Ok(fast::rms_norm(x, Some(weight), NADIT_RMS_NORM_EPS)?)
    } else {
        let w_cast = weight.astype(x.dtype())?;
        Ok(fast::rms_norm(x, Some(&w_cast), NADIT_RMS_NORM_EPS)?)
    }
}

fn split_qkv_to_heads(
    qkv: &MlxArray,
    n_tok: i32,
    heads: i32,
    head_dim: i32,
) -> Result<(MlxArray, MlxArray, MlxArray), DitError> {
    let mut parts = ops::split(qkv, 3, -1)?;
    let v = parts
        .pop()
        .unwrap()
        .reshape(&[n_tok, heads, head_dim])?
        .swapaxes(0, 1)?;
    let k = parts
        .pop()
        .unwrap()
        .reshape(&[n_tok, heads, head_dim])?
        .swapaxes(0, 1)?;
    let q = parts
        .pop()
        .unwrap()
        .reshape(&[n_tok, heads, head_dim])?
        .swapaxes(0, 1)?;
    Ok((q, k, v))
}

fn windowed_joint_attention(
    qv: &MlxArray,
    kv: &MlxArray,
    vv: &MlxArray,
    qt: &MlxArray,
    kt: &MlxArray,
    vt: &MlxArray,
    plan: &CachedWindowPlan,
) -> Result<(MlxArray, MlxArray), DitError> {
    let n_txt = qt.dim(1);
    let scale = 1.0 / (NADIT_HEAD_DIM as f32).sqrt();
    let num_windows = plan.window_indices.len();

    let mut vid_parts = Vec::with_capacity(num_windows);
    let mut txt_acc_f32: Option<MlxArray> = None;

    for (idx_arr, &n_tok) in plan.window_indices.iter().zip(plan.window_lens.iter()) {
        let qv_w = ops::take_axis(qv, idx_arr, 1)?;
        let kv_w = ops::take_axis(kv, idx_arr, 1)?;
        let vv_w = ops::take_axis(vv, idx_arr, 1)?;

        let q = ops::concatenate(&[&qv_w, qt], 1)?.expand_dims(0)?;
        let k = ops::concatenate(&[&kv_w, kt], 1)?.expand_dims(0)?;
        let v = ops::concatenate(&[&vv_w, vt], 1)?.expand_dims(0)?;

        let a = fast::scaled_dot_product_attention(&q, &k, &v, scale, "", None, None)?
            .squeeze_axis(0)?;

        let a_v = ops::slice_axis(&a, 1, 0, n_tok)?;
        let a_t = ops::slice_axis(&a, 1, n_tok, n_tok + n_txt)?.astype(Dtype::Float32)?;

        vid_parts.push(a_v);
        txt_acc_f32 = Some(match txt_acc_f32 {
            None => a_t,
            Some(prev) => prev.add(&a_t)?,
        });
    }

    let vid_refs: Vec<&MlxArray> = vid_parts.iter().collect();
    let packed_v = ops::concatenate(&vid_refs, 1)?;
    let outs_v = ops::take_axis(&packed_v, &plan.inv_perm, 1)?;

    let outs_t = match txt_acc_f32 {
        Some(acc) => {
            let avg_f32 = if num_windows > 1 {
                acc.div(&MlxArray::from_f32(num_windows as f32))?
            } else {
                acc
            };
            if qt.dtype() == Dtype::Float32 {
                avg_f32
            } else {
                avg_f32.astype(qt.dtype())?
            }
        }
        None => MlxArray::zeros(&qt.shape(), qt.dtype())?,
    };

    Ok((outs_v, outs_t))
}

// ============================================================================
// Safetensors relative-path resolution & 100% strict key/shape validation
// ============================================================================

fn resolve_nadit_root(model_dir: &Path) -> PathBuf {
    let nested = model_dir.join("nadit_blocks_3b");
    if nested.is_dir() {
        nested
    } else {
        model_dir.to_path_buf()
    }
}

fn open_and_verify_safetensors(
    path: &Path,
    component: &str,
    expected: &[(&str, &[i32])],
    ignored: &[&str],
) -> Result<SafetensorsLoader, DitError> {
    if !path.is_file() {
        return Err(DitError::FileNotFound {
            path: path.to_path_buf(),
        });
    }
    let loader = SafetensorsLoader::open(path)?;

    for &(key, expected_shape) in expected {
        let Some(meta) = loader.tensor_meta(key) else {
            return Err(DitError::MissingKey {
                component: component.to_string(),
                key: key.to_string(),
            });
        };
        if meta.shape.as_slice() != expected_shape {
            return Err(DitError::ShapeMismatch {
                name: format!("{component}:{key}"),
                expected: expected_shape.to_vec(),
                actual: meta.shape.clone(),
            });
        }
    }

    for actual_key in loader.keys() {
        let is_expected = expected.iter().any(|&(k, _)| k == actual_key);
        let is_ignored = ignored.contains(&actual_key);
        if !is_expected && !is_ignored {
            return Err(DitError::UnexpectedKey {
                component: component.to_string(),
                key: actual_key.to_string(),
            });
        }
    }

    Ok(loader)
}

fn load_bf16_tensor(loader: &SafetensorsLoader, key: &str) -> Result<MlxArray, DitError> {
    let arr = loader.load_tensor(key)?;
    ensure_bf16(&arr)
}

fn load_io_components(nadit_root: &Path) -> Result<IoComponents, DitError> {
    let io_dir = nadit_root.join("io_components");

    let vid_in_loader = open_and_verify_safetensors(
        &io_dir.join("vid_in.safetensors"),
        "io_components/vid_in.safetensors",
        &[
            ("proj.weight", &[NADIT_DIM as i32, 132]),
            ("proj.bias", &[NADIT_DIM as i32]),
        ],
        &[],
    )?;
    let vid_in = DenseLinear::from_bf16(
        load_bf16_tensor(&vid_in_loader, "proj.weight")?,
        Some(load_bf16_tensor(&vid_in_loader, "proj.bias")?),
    );
    vid_in_loader.advise_dontneed();

    let txt_in_loader = open_and_verify_safetensors(
        &io_dir.join("txt_in.safetensors"),
        "io_components/txt_in.safetensors",
        &[
            ("weight", &[NADIT_DIM as i32, NADIT_TXT_IN_DIM as i32]),
            ("bias", &[NADIT_DIM as i32]),
        ],
        &[],
    )?;
    let txt_in = DenseLinear::from_bf16(
        load_bf16_tensor(&txt_in_loader, "weight")?,
        Some(load_bf16_tensor(&txt_in_loader, "bias")?),
    );
    txt_in_loader.advise_dontneed();

    let emb_in_loader = open_and_verify_safetensors(
        &io_dir.join("emb_in.safetensors"),
        "io_components/emb_in.safetensors",
        &[
            (
                "proj_in.weight",
                &[NADIT_DIM as i32, NADIT_TIME_SINUSOID_DIM as i32],
            ),
            ("proj_in.bias", &[NADIT_DIM as i32]),
            ("proj_hid.weight", &[NADIT_DIM as i32, NADIT_DIM as i32]),
            ("proj_hid.bias", &[NADIT_DIM as i32]),
            (
                "proj_out.weight",
                &[(6 * NADIT_DIM) as i32, NADIT_DIM as i32],
            ),
            ("proj_out.bias", &[(6 * NADIT_DIM) as i32]),
        ],
        &[],
    )?;
    let emb_in = TimeEmbeddingWeights {
        proj_in: DenseLinear::from_bf16(
            load_bf16_tensor(&emb_in_loader, "proj_in.weight")?,
            Some(load_bf16_tensor(&emb_in_loader, "proj_in.bias")?),
        ),
        proj_hid: DenseLinear::from_bf16(
            load_bf16_tensor(&emb_in_loader, "proj_hid.weight")?,
            Some(load_bf16_tensor(&emb_in_loader, "proj_hid.bias")?),
        ),
        proj_out: DenseLinear::from_bf16(
            load_bf16_tensor(&emb_in_loader, "proj_out.weight")?,
            Some(load_bf16_tensor(&emb_in_loader, "proj_out.bias")?),
        ),
    };
    emb_in_loader.advise_dontneed();

    let vid_out_norm_loader = open_and_verify_safetensors(
        &io_dir.join("vid_out_norm.safetensors"),
        "io_components/vid_out_norm.safetensors",
        &[("weight", &[NADIT_DIM as i32])],
        &[],
    )?;
    let vid_out_norm_weight = load_bf16_tensor(&vid_out_norm_loader, "weight")?;
    vid_out_norm_loader.advise_dontneed();

    let vid_out_ada_loader = open_and_verify_safetensors(
        &io_dir.join("vid_out_ada.safetensors"),
        "io_components/vid_out_ada.safetensors",
        &[
            ("out_scale", &[NADIT_DIM as i32]),
            ("out_shift", &[NADIT_DIM as i32]),
        ],
        &[],
    )?;
    let vid_out_ada_scale = load_bf16_tensor(&vid_out_ada_loader, "out_scale")?;
    let vid_out_ada_shift = load_bf16_tensor(&vid_out_ada_loader, "out_shift")?;
    vid_out_ada_loader.advise_dontneed();

    let vid_out_loader = open_and_verify_safetensors(
        &io_dir.join("vid_out.safetensors"),
        "io_components/vid_out.safetensors",
        &[
            ("proj.weight", &[64, NADIT_DIM as i32]),
            ("proj.bias", &[64]),
        ],
        &[],
    )?;
    let vid_out = DenseLinear::from_bf16(
        load_bf16_tensor(&vid_out_loader, "proj.weight")?,
        Some(load_bf16_tensor(&vid_out_loader, "proj.bias")?),
    );
    vid_out_loader.advise_dontneed();

    Ok(IoComponents {
        vid_in,
        txt_in,
        emb_in,
        vid_out_norm_weight,
        vid_out_ada_scale,
        vid_out_ada_shift,
        vid_out,
    })
}

fn expected_block_keys(shared: bool) -> Vec<(String, Vec<i32>)> {
    let dim = NADIT_DIM as i32;
    let qkv_dim = (3 * NADIT_DIM) as i32;
    let head_dim = NADIT_HEAD_DIM as i32;
    let mlp_hidden = NADIT_MLP_HIDDEN as i32;

    let branch_names: &[&str] = if shared { &["all"] } else { &["vid", "txt"] };
    let mut specs = Vec::with_capacity(branch_names.len() * 14);
    for &b in branch_names {
        specs.push((format!("ada.{b}.attn_shift"), vec![dim]));
        specs.push((format!("ada.{b}.attn_scale"), vec![dim]));
        specs.push((format!("ada.{b}.attn_gate"), vec![dim]));
        specs.push((format!("ada.{b}.mlp_shift"), vec![dim]));
        specs.push((format!("ada.{b}.mlp_scale"), vec![dim]));
        specs.push((format!("ada.{b}.mlp_gate"), vec![dim]));
        specs.push((format!("attn.norm_q.{b}.weight"), vec![head_dim]));
        specs.push((format!("attn.norm_k.{b}.weight"), vec![head_dim]));
        specs.push((format!("attn.proj_qkv.{b}.weight"), vec![qkv_dim, dim]));
        specs.push((format!("attn.proj_out.{b}.weight"), vec![dim, dim]));
        specs.push((format!("attn.proj_out.{b}.bias"), vec![dim]));
        specs.push((format!("mlp.{b}.proj_in.weight"), vec![mlp_hidden, dim]));
        specs.push((
            format!("mlp.{b}.proj_in_gate.weight"),
            vec![mlp_hidden, dim],
        ));
        specs.push((format!("mlp.{b}.proj_out.weight"), vec![dim, mlp_hidden]));
    }
    specs
}

fn open_verified_block_loader(
    nadit_root: &Path,
    block_idx: usize,
) -> Result<SafetensorsLoader, DitError> {
    let rel = format!("blocks/block_{block_idx:04}.safetensors");
    let path = nadit_root.join(&rel);
    let shared = block_idx >= NADIT_SHARED_BLOCK_START;
    let owned_specs = expected_block_keys(shared);
    let expected_refs: Vec<(&str, &[i32])> = owned_specs
        .iter()
        .map(|(k, s)| (k.as_str(), s.as_slice()))
        .collect();
    open_and_verify_safetensors(&path, &rel, &expected_refs, &[IGNORED_ROPE_FREQ_KEY])
}

fn verify_dit_block_header(nadit_root: &Path, block_idx: usize) -> Result<(), DitError> {
    let _loader = open_verified_block_loader(nadit_root, block_idx)?;
    Ok(())
}

fn build_linear_weight(w_bf16: MlxArray, quantize_q8: bool) -> Result<LinearWeight, DitError> {
    if quantize_q8 {
        LinearWeight::quantize_q8_affine(&w_bf16)
    } else {
        Ok(LinearWeight::from_bf16(w_bf16))
    }
}

fn load_branch_weights(
    loader: &SafetensorsLoader,
    branch: &str,
    quantize_q8: bool,
    build_fused_gu: bool,
) -> Result<BranchWeights, DitError> {
    let proj_qkv_w = load_bf16_tensor(loader, &format!("attn.proj_qkv.{branch}.weight"))?;
    let proj_out_w = load_bf16_tensor(loader, &format!("attn.proj_out.{branch}.weight"))?;
    let proj_out_b = load_bf16_tensor(loader, &format!("attn.proj_out.{branch}.bias"))?;
    let mlp_in_w = load_bf16_tensor(loader, &format!("mlp.{branch}.proj_in.weight"))?;
    let mlp_gate_w = load_bf16_tensor(loader, &format!("mlp.{branch}.proj_in_gate.weight"))?;
    let mlp_out_w = load_bf16_tensor(loader, &format!("mlp.{branch}.proj_out.weight"))?;

    let mlp = if build_fused_gu {
        let gu_bf16 = ops::concatenate(&[&mlp_gate_w, &mlp_in_w], 0)?;
        drop(mlp_in_w);
        drop(mlp_gate_w);
        SwiGluWeights::Fused {
            proj_gu: DenseLinear {
                weight: build_linear_weight(gu_bf16, quantize_q8)?,
                bias: None,
            },
            proj_out: DenseLinear {
                weight: build_linear_weight(mlp_out_w, quantize_q8)?,
                bias: None,
            },
        }
    } else {
        SwiGluWeights::Unfused {
            proj_in: DenseLinear {
                weight: build_linear_weight(mlp_in_w, quantize_q8)?,
                bias: None,
            },
            proj_in_gate: DenseLinear {
                weight: build_linear_weight(mlp_gate_w, quantize_q8)?,
                bias: None,
            },
            proj_out: DenseLinear {
                weight: build_linear_weight(mlp_out_w, quantize_q8)?,
                bias: None,
            },
        }
    };

    Ok(BranchWeights {
        ada: AdaParams {
            attn_shift: load_bf16_tensor(loader, &format!("ada.{branch}.attn_shift"))?,
            attn_scale: load_bf16_tensor(loader, &format!("ada.{branch}.attn_scale"))?,
            attn_gate: load_bf16_tensor(loader, &format!("ada.{branch}.attn_gate"))?,
            mlp_shift: load_bf16_tensor(loader, &format!("ada.{branch}.mlp_shift"))?,
            mlp_scale: load_bf16_tensor(loader, &format!("ada.{branch}.mlp_scale"))?,
            mlp_gate: load_bf16_tensor(loader, &format!("ada.{branch}.mlp_gate"))?,
        },
        norm_q: load_bf16_tensor(loader, &format!("attn.norm_q.{branch}.weight"))?,
        norm_k: load_bf16_tensor(loader, &format!("attn.norm_k.{branch}.weight"))?,
        proj_qkv: DenseLinear {
            weight: build_linear_weight(proj_qkv_w, quantize_q8)?,
            bias: None,
        },
        proj_out: DenseLinear {
            weight: build_linear_weight(proj_out_w, quantize_q8)?,
            bias: Some(proj_out_b),
        },
        mlp,
    })
}

fn load_dit_block(
    nadit_root: &Path,
    block_idx: usize,
    quantize_q8: bool,
    build_fused_gu: bool,
) -> Result<NaMMSRTransformerBlock, DitError> {
    let loader = open_verified_block_loader(nadit_root, block_idx)?;
    let branches = if block_idx >= NADIT_SHARED_BLOCK_START {
        BlockBranches::Shared {
            all: load_branch_weights(&loader, "all", quantize_q8, build_fused_gu)?,
        }
    } else {
        BlockBranches::Dual {
            vid: load_branch_weights(&loader, "vid", quantize_q8, build_fused_gu)?,
            txt: load_branch_weights(&loader, "txt", quantize_q8, build_fused_gu)?,
        }
    };
    loader.advise_dontneed();
    Ok(NaMMSRTransformerBlock { branches })
}

/// Deterministic in-memory single-block A/B test helper comparing baseline (`DitOptFlags::default()`)
/// against `opt_flags` (`T1-3` batched CFG video GEMMs + fused `mlp_gu` + `T1-4` bucketed window
/// SDPA + optional Metal kernels) on a real-width (`dim = 2560`, `20x128`, `mlp_hidden = 6912`)
/// `NaMMSRTransformerBlock`.
///
/// Returns `((base_vp, base_tp, base_vn, base_tn), (opt_vp, opt_tp, opt_vn, opt_tn))`.
#[allow(clippy::type_complexity)]
pub fn run_synthetic_block_cfg_ab(
    vid_shape: (usize, usize, usize),
    n_txt_pos: usize,
    n_txt_neg: usize,
    share_vid_qkv: bool,
    opt_flags: &DitOptFlags,
) -> Result<
    (
        (MlxArray, MlxArray, MlxArray, MlxArray),
        (MlxArray, MlxArray, MlxArray, MlxArray),
    ),
    DitError,
> {
    let make_bf16 = |shape: &[i32], seed: u64, scale: f32| -> Result<MlxArray, DitError> {
        let len: usize = shape.iter().map(|&d| d as usize).product();
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut buf = Vec::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0;
            buf.push(bf16::from_f32(u * scale));
        }
        Ok(MlxArray::from_slice_bf16(&buf, shape)?)
    };

    let dim = NADIT_DIM as i32;
    let qkv_dim = (3 * NADIT_DIM) as i32;
    let head_dim = NADIT_HEAD_DIM as i32;
    let mlp_hidden = NADIT_MLP_HIDDEN as i32;

    let mlp_in_w = make_bf16(&[mlp_hidden, dim], 11, 0.02)?;
    let mlp_gate_w = make_bf16(&[mlp_hidden, dim], 12, 0.02)?;
    let mlp_gu_w = ops::concatenate(&[&mlp_gate_w, &mlp_in_w], 0)?;
    drop(mlp_in_w);
    drop(mlp_gate_w);

    let branch = BranchWeights {
        ada: AdaParams {
            attn_shift: make_bf16(&[dim], 1, 0.05)?,
            attn_scale: make_bf16(&[dim], 2, 0.1)?,
            attn_gate: make_bf16(&[dim], 3, 0.2)?,
            mlp_shift: make_bf16(&[dim], 4, 0.05)?,
            mlp_scale: make_bf16(&[dim], 5, 0.1)?,
            mlp_gate: make_bf16(&[dim], 6, 0.2)?,
        },
        norm_q: make_bf16(&[head_dim], 7, 0.5)?,
        norm_k: make_bf16(&[head_dim], 8, 0.5)?,
        proj_qkv: DenseLinear::from_bf16(make_bf16(&[qkv_dim, dim], 9, 0.02)?, None),
        proj_out: DenseLinear::from_bf16(
            make_bf16(&[dim, dim], 10, 0.02)?,
            Some(make_bf16(&[dim], 14, 0.01)?),
        ),
        mlp: SwiGluWeights::Fused {
            proj_gu: DenseLinear::from_bf16(mlp_gu_w, None),
            proj_out: DenseLinear::from_bf16(make_bf16(&[dim, mlp_hidden], 13, 0.02)?, None),
        },
    };
    let block = NaMMSRTransformerBlock {
        branches: BlockBranches::Shared { all: branch },
    };

    let n_vid = (vid_shape.0 * vid_shape.1 * vid_shape.2) as i32;
    let vid_pos = make_bf16(&[n_vid, dim], 101, 0.5)?;
    let vid_neg = if share_vid_qkv {
        vid_pos.clone()
    } else {
        make_bf16(&[n_vid, dim], 102, 0.5)?
    };
    let txt_pos = make_bf16(&[n_txt_pos as i32, dim], 103, 0.5)?;
    let txt_neg = make_bf16(&[n_txt_neg as i32, dim], 104, 0.5)?;
    let emb_six = [
        make_bf16(&[dim], 201, 0.05)?,
        make_bf16(&[dim], 202, 0.1)?,
        make_bf16(&[dim], 203, 0.2)?,
        make_bf16(&[dim], 204, 0.05)?,
        make_bf16(&[dim], 205, 0.1)?,
        make_bf16(&[dim], 206, 0.2)?,
    ];

    let plan = CachedWindowPlan::build(vid_shape, WindowMethod::Swin720p)?;
    let mut rope_base = RopeCache::new();
    let base_flags = DitOptFlags::default();
    let (base_vp, base_tp) = block.forward_joint(
        &vid_pos,
        &txt_pos,
        &emb_six,
        vid_shape,
        &plan,
        &mut rope_base,
        None,
        &base_flags,
    )?;
    let (base_vn, base_tn) = block.forward_joint(
        &vid_neg,
        &txt_neg,
        &emb_six,
        vid_shape,
        &plan,
        &mut rope_base,
        None,
        &base_flags,
    )?;
    eval(&[&base_vp, &base_tp, &base_vn, &base_tn])?;

    let mut rope_opt = RopeCache::new();
    let (opt_vp, opt_tp, opt_vn, opt_tn) = if opt_flags.batched_cfg_vid_gemm {
        block.forward_joint_cfg_batched(
            &vid_pos,
            &txt_pos,
            &vid_neg,
            &txt_neg,
            &emb_six,
            vid_shape,
            &plan,
            &mut rope_opt,
            share_vid_qkv && opt_flags.block0_shared_qkv,
            opt_flags,
        )?
    } else {
        let shared_qkv_v = if share_vid_qkv && opt_flags.block0_shared_qkv {
            Some(block.compute_vid_qkv(&vid_pos, &emb_six, opt_flags.use_metal_kernels)?)
        } else {
            None
        };
        let (vp, tp) = block.forward_joint(
            &vid_pos,
            &txt_pos,
            &emb_six,
            vid_shape,
            &plan,
            &mut rope_opt,
            shared_qkv_v.as_ref(),
            opt_flags,
        )?;
        let (vn, tn) = block.forward_joint(
            &vid_neg,
            &txt_neg,
            &emb_six,
            vid_shape,
            &plan,
            &mut rope_opt,
            shared_qkv_v.as_ref(),
            opt_flags,
        )?;
        (vp, tp, vn, tn)
    };
    eval(&[&opt_vp, &opt_tp, &opt_vn, &opt_tn])?;

    Ok((
        (base_vp, base_tp, base_vn, base_tn),
        (opt_vp, opt_tp, opt_vn, opt_tn),
    ))
}
