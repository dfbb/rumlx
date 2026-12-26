//! Full native `NDHWC` 3D Causal VAE (`Encoder3D`, `Decoder3D`, `VideoAutoencoder3D`)
//! for `Topaz-StarLightPrecise` (SLP26).
//!
//! All activations and 5D convolution weights remain natively in MLX `NDHWC` layout
//! (`[N, T, H, W, C]` activations, `[C_out, kT, kH, kW, C_in]` weights) in `BFloat16`,
//! eliminating per-layer `NCDHW <-> NDHWC` transposes while preserving bit-faithful
//! alignment with `videomod_mac_slp26.py` and the real safetensors checkpoints
//! (`vae_encoder_bf16.safetensors` with 106 keys; `vae_decoder*_bf16.safetensors`
//! with 144 keys; no `quant_conv` / `post_quant_conv`).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use rumlx_mlx::{
    Dtype, Linear, MlxArray, MlxError, SafetensorsLoader, array, fast, ops,
    runtime::safe_clear_cache,
};
use thiserror::Error;
use tracing::info;

use crate::config::{
    DEFAULT_DECODER_FILENAME, RestoreConfigError, effective_decode_latent_step,
    normalize_decoder_filename,
};

/// Latent multiplicative scaling factor for SLP26 3D Causal VAE.
pub const VAE_SCALING_FACTOR: f32 = 0.9152;
/// Latent additive shifting factor for SLP26 3D Causal VAE.
pub const VAE_SHIFTING_FACTOR: f32 = 0.0;
/// Latent channel dimensionality (`conv_out` emits `2 * 16 = 32` moments, first 16 are mean).
pub const VAE_LATENT_CHANNELS: usize = 16;
/// Default BF16 3D Causal VAE encoder checkpoint filename.
pub const DEFAULT_ENCODER_FILENAME: &str = "vae_encoder_bf16.safetensors";
/// Exact expected safetensors key count in `vae_encoder_bf16.safetensors`.
pub const ENCODER_EXPECTED_KEY_COUNT: usize = 106;
/// Exact expected safetensors key count in `vae_decoder*_bf16.safetensors`.
pub const DECODER_EXPECTED_KEY_COUNT: usize = 144;

const GROUP_NORM_EPS: f32 = 1e-6;
const GROUP_NORM_MAX_GROUPS: usize = 32;
const ENCODER_CHANNELS: [usize; 4] = [128, 256, 512, 512];
const DECODER_CHANNELS: [usize; 4] = [512, 512, 256, 128];

/// Errors returned by 3D Causal VAE loading and execution.
#[derive(Debug, Error)]
pub enum VaeError {
    #[error("missing required safetensors key `{key}` in `{}`", file.display())]
    MissingKey { file: PathBuf, key: String },

    #[error("unexpected extra safetensors key `{key}` in `{}`", file.display())]
    UnexpectedKey { file: PathBuf, key: String },

    #[error("tensor `{key}` shape mismatch: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        key: String,
        expected: Vec<i32>,
        actual: Vec<i32>,
    },

    #[error("tensor `{key}` dtype mismatch: expected {expected}, got {actual}")]
    DtypeMismatch {
        key: String,
        expected: Dtype,
        actual: Dtype,
    },

    #[error("invalid VAE input: {0}")]
    InvalidInput(String),

    #[error("VAE encoder is not loaded")]
    EncoderNotLoaded,

    #[error("VAE decoder is not loaded")]
    DecoderNotLoaded,

    #[error("non-finite values encountered in {0}")]
    NonFiniteOutput(String),

    #[error("config error: {0}")]
    Config(#[from] RestoreConfigError),

    #[error("MLX error: {0}")]
    Mlx(#[from] MlxError),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("safetensors error: {0}")]
    Safetensors(String),
}

/// Optional runtime hooks for Phase B Task 12 (`T1-5`) native `NDHWC` Metal fused VAE kernels.
///
/// All flags default to `false` (faithful eager MLX baseline).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VaeOptFlags {
    /// Fuse `NDHWC` GroupNorm + SiLU + causal temporal padding before 3x3x3 conv (`T1-5`).
    pub fused_groupnorm_silu_pad: bool,
    /// Fuse `NDHWC` Upsample3D pixel-shuffle + frame-1 drop + causal temporal padding (`T1-5`).
    pub fused_upsample_shuffle_pad: bool,
    /// Strictly lossless temporal-tap decomposition of `InflatedCausalConv3d` (`ops::conv3d` ->
    /// `kT` calls to implicit-GEMM `ops::conv2d`), eliminating MLX's explicit 3D im2col buffer.
    pub conv3d_via_conv2d: bool,
}

/// Returns the exact sorted list of 106 safetensors keys required by [`Encoder3D`].
pub fn expected_encoder_keys() -> Vec<String> {
    let mut keys = Vec::with_capacity(ENCODER_EXPECTED_KEY_COUNT);
    push_conv_keys(&mut keys, "encoder.conv_in");
    for (i, &c_out) in ENCODER_CHANNELS.iter().enumerate() {
        let c_in = if i == 0 {
            c_out
        } else {
            ENCODER_CHANNELS[i - 1]
        };
        let block = format!("encoder.down_blocks.{i}");
        push_resnet_keys(&mut keys, &format!("{block}.resnets.0"), c_in != c_out);
        push_resnet_keys(&mut keys, &format!("{block}.resnets.1"), false);
        if i < 3 {
            push_conv_keys(&mut keys, &format!("{block}.downsamplers.0.conv"));
        }
    }
    push_mid_block_keys(&mut keys, "encoder.mid_block");
    push_norm_keys(&mut keys, "encoder.conv_norm_out");
    push_conv_keys(&mut keys, "encoder.conv_out");
    keys.sort();
    debug_assert_eq!(keys.len(), ENCODER_EXPECTED_KEY_COUNT);
    keys
}

/// Returns the exact sorted list of 144 safetensors keys required by [`Decoder3D`].
pub fn expected_decoder_keys() -> Vec<String> {
    let mut keys = Vec::with_capacity(DECODER_EXPECTED_KEY_COUNT);
    push_conv_keys(&mut keys, "decoder.conv_in");
    push_mid_block_keys(&mut keys, "decoder.mid_block");
    for (i, &c_out) in DECODER_CHANNELS.iter().enumerate() {
        let c_in = if i == 0 { 512 } else { DECODER_CHANNELS[i - 1] };
        let block = format!("decoder.up_blocks.{i}");
        push_resnet_keys(&mut keys, &format!("{block}.resnets.0"), c_in != c_out);
        push_resnet_keys(&mut keys, &format!("{block}.resnets.1"), false);
        push_resnet_keys(&mut keys, &format!("{block}.resnets.2"), false);
        if i < 3 {
            push_conv_keys(&mut keys, &format!("{block}.upsamplers.0.conv"));
            push_conv_keys(&mut keys, &format!("{block}.upsamplers.0.upscale_conv"));
        }
    }
    push_norm_keys(&mut keys, "decoder.conv_norm_out");
    push_conv_keys(&mut keys, "decoder.conv_out");
    keys.sort();
    debug_assert_eq!(keys.len(), DECODER_EXPECTED_KEY_COUNT);
    keys
}

fn push_norm_keys(out: &mut Vec<String>, prefix: &str) {
    out.push(format!("{prefix}.weight"));
    out.push(format!("{prefix}.bias"));
}

fn push_conv_keys(out: &mut Vec<String>, prefix: &str) {
    out.push(format!("{prefix}.weight"));
    out.push(format!("{prefix}.bias"));
}

fn push_resnet_keys(out: &mut Vec<String>, prefix: &str, has_shortcut: bool) {
    push_norm_keys(out, &format!("{prefix}.norm1"));
    push_conv_keys(out, &format!("{prefix}.conv1"));
    push_norm_keys(out, &format!("{prefix}.norm2"));
    push_conv_keys(out, &format!("{prefix}.conv2"));
    if has_shortcut {
        push_conv_keys(out, &format!("{prefix}.conv_shortcut"));
    }
}

fn push_mid_block_keys(out: &mut Vec<String>, prefix: &str) {
    push_resnet_keys(out, &format!("{prefix}.resnets.0"), false);
    push_norm_keys(out, &format!("{prefix}.attentions.0.group_norm"));
    push_conv_keys(out, &format!("{prefix}.attentions.0.to_q"));
    push_conv_keys(out, &format!("{prefix}.attentions.0.to_k"));
    push_conv_keys(out, &format!("{prefix}.attentions.0.to_v"));
    push_conv_keys(out, &format!("{prefix}.attentions.0.to_out.0"));
    push_resnet_keys(out, &format!("{prefix}.resnets.1"), false);
}

/// Strict single-file safetensors reader enforcing exact key parity (zero missing, zero extra),
/// exact tensor shapes, float dtype checks, and immediate `NDHWC` BF16 materialization.
struct StrictTensorBank {
    file: PathBuf,
    loader: SafetensorsLoader,
    expected: HashSet<String>,
    consumed: HashSet<String>,
}

impl StrictTensorBank {
    fn open(path: &Path, expected_keys: Vec<String>) -> Result<Self, VaeError> {
        if !path.is_file() {
            return Err(VaeError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("safetensors checkpoint file not found: {}", path.display()),
            )));
        }
        let loader = SafetensorsLoader::open(path).map_err(|err| match err {
            MlxError::Safetensors(msg) => VaeError::Safetensors(msg),
            other => VaeError::Mlx(other),
        })?;

        // Validate missing keys first (deterministic sorted order) before allocating any GPU memory.
        for key in &expected_keys {
            if !loader.contains(key) {
                return Err(VaeError::MissingKey {
                    file: path.to_path_buf(),
                    key: key.clone(),
                });
            }
        }

        let expected: HashSet<String> = expected_keys.into_iter().collect();

        // Validate zero unexpected extra keys (e.g., rejects stray `quant_conv` / `post_quant_conv`).
        let mut extras: Vec<String> = loader
            .keys()
            .filter(|k| !expected.contains(*k))
            .map(ToOwned::to_owned)
            .collect();
        if !extras.is_empty() {
            extras.sort();
            return Err(VaeError::UnexpectedKey {
                file: path.to_path_buf(),
                key: extras.remove(0),
            });
        }

        Ok(Self {
            file: path.to_path_buf(),
            loader,
            expected,
            consumed: HashSet::new(),
        })
    }

    fn take_bf16(&mut self, key: &str, expected_shape: &[i32]) -> Result<MlxArray, VaeError> {
        let meta = self
            .loader
            .tensor_meta(key)
            .ok_or_else(|| VaeError::MissingKey {
                file: self.file.clone(),
                key: key.to_string(),
            })?;
        if meta.shape != expected_shape {
            return Err(VaeError::ShapeMismatch {
                key: key.to_string(),
                expected: expected_shape.to_vec(),
                actual: meta.shape.clone(),
            });
        }
        if !meta.dtype.is_float() {
            return Err(VaeError::DtypeMismatch {
                key: key.to_string(),
                expected: Dtype::BFloat16,
                actual: meta.dtype,
            });
        }

        let raw = self.loader.load_tensor(key)?;
        self.consumed.insert(key.to_string());
        if raw.dtype() == Dtype::BFloat16 {
            Ok(raw)
        } else {
            Ok(raw.astype(Dtype::BFloat16)?)
        }
    }

    fn take_vector_bf16(&mut self, key: &str, len: usize) -> Result<MlxArray, VaeError> {
        let arr = self.take_bf16(key, &[len as i32])?.contiguous()?;
        arr.eval()?;
        Ok(arr)
    }

    fn take_matrix_bf16(
        &mut self,
        key: &str,
        rows: usize,
        cols: usize,
    ) -> Result<MlxArray, VaeError> {
        let arr = self
            .take_bf16(key, &[rows as i32, cols as i32])?
            .contiguous()?;
        arr.eval()?;
        Ok(arr)
    }

    /// Loads a 5D PyTorch `Conv3d` weight `[O, I, kT, kH, kW]` and transposes it once at load
    /// time into contiguous BF16 MLX native `NDHWC` layout `[O, kT, kH, kW, I]`.
    fn take_conv3d_weight_ndhwc(
        &mut self,
        key: &str,
        out_c: usize,
        in_c: usize,
        kt: usize,
        kh: usize,
        kw: usize,
    ) -> Result<MlxArray, VaeError> {
        let raw = self.take_bf16(
            key,
            &[out_c as i32, in_c as i32, kt as i32, kh as i32, kw as i32],
        )?;
        let ndhwc = raw.transpose_axes(&[0, 2, 3, 4, 1])?.contiguous()?;
        ndhwc.eval()?;
        Ok(ndhwc)
    }

    /// Loads a 5D PyTorch `1x1x1` `Conv3d` weight `[O, I, 1, 1, 1]` directly into contiguous BF16
    /// `[O, I]` for exact GEMM/addmm pointwise execution in `NDHWC`.
    fn take_pointwise_conv3d_weight(
        &mut self,
        key: &str,
        out_c: usize,
        in_c: usize,
    ) -> Result<MlxArray, VaeError> {
        let raw = self.take_bf16(key, &[out_c as i32, in_c as i32, 1, 1, 1])?;
        let w2d = raw.reshape(&[out_c as i32, in_c as i32])?.contiguous()?;
        w2d.eval()?;
        Ok(w2d)
    }

    fn finish(self) -> Result<usize, VaeError> {
        if self.consumed.len() != self.expected.len() {
            let mut unconsumed: Vec<String> =
                self.expected.difference(&self.consumed).cloned().collect();
            unconsumed.sort();
            return Err(VaeError::UnexpectedKey {
                file: self.file,
                key: unconsumed
                    .into_iter()
                    .next()
                    .unwrap_or_else(|| "unknown".to_string()),
            });
        }
        let count = self.consumed.len();
        self.loader.advise_dontneed();
        Ok(count)
    }
}

/// Framewise `GroupNorm(min(32, C), C, eps=1e-6)` operating natively on `NDHWC` `[B, T, H, W, C]`.
///
/// Computes per-frame, per-group mean and variance in `Float32`, applies affine `weight`/`bias`
/// in `Float32`, and casts back to the input activation dtype (`BFloat16` during inference).
#[derive(Debug, Clone)]
pub struct GroupNorm3D {
    /// Affine scale in checkpoint dtype (`BFloat16`), retained for Phase B Metal kernel hooks.
    pub weight: MlxArray,
    /// Affine shift in checkpoint dtype (`BFloat16`), retained for Phase B Metal kernel hooks.
    pub bias: MlxArray,
    weight_f32: MlxArray,
    bias_f32: MlxArray,
    pub num_groups: usize,
    pub num_channels: usize,
    pub eps: f32,
}

impl GroupNorm3D {
    /// Constructs a `GroupNorm3D` from 1D `weight` and `bias` tensors of length `num_channels`.
    pub fn new(
        weight: MlxArray,
        bias: MlxArray,
        num_groups: usize,
        eps: f32,
    ) -> Result<Self, VaeError> {
        if weight.ndim() != 1 || bias.ndim() != 1 {
            return Err(VaeError::InvalidInput(format!(
                "GroupNorm3D weight/bias must be 1D, got {:?} and {:?}",
                weight.shape(),
                bias.shape()
            )));
        }
        let num_channels = weight.dim(0) as usize;
        if bias.dim(0) as usize != num_channels || num_channels == 0 {
            return Err(VaeError::InvalidInput(format!(
                "GroupNorm3D bias len {} does not match weight len {num_channels}",
                bias.dim(0)
            )));
        }
        if num_groups == 0 || !num_channels.is_multiple_of(num_groups) {
            return Err(VaeError::InvalidInput(format!(
                "GroupNorm3D channels ({num_channels}) must be divisible by positive num_groups ({num_groups})"
            )));
        }
        let weight_f32 = if weight.dtype() == Dtype::Float32 {
            weight.contiguous()?
        } else {
            weight.astype(Dtype::Float32)?.contiguous()?
        };
        let bias_f32 = if bias.dtype() == Dtype::Float32 {
            bias.contiguous()?
        } else {
            bias.astype(Dtype::Float32)?.contiguous()?
        };
        weight_f32.eval()?;
        bias_f32.eval()?;
        Ok(Self {
            weight,
            bias,
            weight_f32,
            bias_f32,
            num_groups,
            num_channels,
            eps,
        })
    }

    fn load(bank: &mut StrictTensorBank, prefix: &str, channels: usize) -> Result<Self, VaeError> {
        let weight = bank.take_vector_bf16(&format!("{prefix}.weight"), channels)?;
        let bias = bank.take_vector_bf16(&format!("{prefix}.bias"), channels)?;
        let groups = GROUP_NORM_MAX_GROUPS.min(channels);
        Self::new(weight, bias, groups, GROUP_NORM_EPS)
    }

    /// Applies framewise `GroupNorm` to `NDHWC` input `[B, T, H, W, C]`.
    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, VaeError> {
        framewise_norm(self, x)
    }
}

/// Applies framewise `GroupNorm` on `NDHWC` `[B, T, H, W, C]` with FP32 statistics.
pub fn framewise_norm(norm: &GroupNorm3D, x: &MlxArray) -> Result<MlxArray, VaeError> {
    if x.ndim() != 5 {
        return Err(VaeError::InvalidInput(format!(
            "framewise_norm expects 5D NDHWC [B, T, H, W, C], got shape {:?}",
            x.shape()
        )));
    }
    let shape = x.shape();
    let (b, t, h, w, c) = (shape[0], shape[1], shape[2], shape[3], shape[4]);
    if c as usize != norm.num_channels {
        return Err(VaeError::InvalidInput(format!(
            "framewise_norm channel mismatch: expected {}, got {c}",
            norm.num_channels
        )));
    }
    if b <= 0 || t <= 0 || h <= 0 || w <= 0 {
        return Err(VaeError::InvalidInput(format!(
            "framewise_norm dimensions must be positive, got shape {shape:?}"
        )));
    }

    let dt = x.dtype();
    let x_f32 = if dt == Dtype::Float32 {
        x.clone()
    } else {
        x.astype(Dtype::Float32)?
    };

    let bt = checked_prod_i32(&[b, t], "framewise_norm B*T")?;
    let hw = checked_prod_i32(&[h, w], "framewise_norm H*W")?;
    let g = norm.num_groups as i32;
    let cg = c / g;

    // Reshape [B, T, H, W, C] -> [B*T, H*W, G, C/G] and reduce over spatial (1) and group-channel (3).
    let x_grp = x_f32.reshape(&[bt, hw, g, cg])?;
    let mean = ops::mean_axes(&x_grp, &[1, 3], true)?;
    let diff = x_grp.sub(&mean)?;
    let var = ops::mean_axes(&diff.square()?, &[1, 3], true)?;
    let eps = MlxArray::from_f32(norm.eps);
    let inv_std = var.add(&eps)?.rsqrt()?;
    let normed = diff.mul(&inv_std)?.reshape(&[b, t, h, w, c])?;
    let affine = normed.mul(&norm.weight_f32)?.add(&norm.bias_f32)?;

    if dt == Dtype::Float32 {
        Ok(affine)
    } else {
        Ok(affine.astype(dt)?)
    }
}

/// Applies framewise `GroupNorm` followed by `SiLU` on `NDHWC` `[B, T, H, W, C]`.
pub fn framewise_norm_silu(norm: &GroupNorm3D, x: &MlxArray) -> Result<MlxArray, VaeError> {
    let normed = framewise_norm(norm, x)?;
    Ok(ops::silu(&normed)?)
}

/// Hookable helper for `GroupNorm -> SiLU -> InflatedCausalConv3d`.
///
/// Dispatches `crate::kernels::ndhwc_groupnorm_silu_causal_pad_bf16` when
/// `opt.fused_groupnorm_silu_pad` is enabled on `BFloat16` activations.
pub fn framewise_norm_silu_causal_conv(
    norm: &GroupNorm3D,
    conv: &mut InflatedCausalConv3d,
    x: &MlxArray,
    opt: VaeOptFlags,
) -> Result<MlxArray, VaeError> {
    let act = if opt.fused_groupnorm_silu_pad && x.dtype() == Dtype::BFloat16 {
        crate::kernels::ndhwc_groupnorm_silu_causal_pad_bf16(
            x,
            &norm.weight,
            &norm.bias,
            norm.num_groups,
            norm.eps,
        )?
    } else {
        framewise_norm_silu(norm, x)?
    };
    conv.forward_with_opt(&act, opt)
}

/// Pointwise `1x1x1` 3D convolution in `NDHWC`, lowered directly to 2D `addmm` / `matmul`
/// for zero-overhead Metal GEMM execution (used by `ResnetBlock3D::conv_shortcut` and
/// `Upsample3D::upscale_conv`).
#[derive(Debug, Clone)]
pub struct PointwiseConv3d {
    linear: Linear,
}

impl PointwiseConv3d {
    /// Constructs a `PointwiseConv3d` from either a 5D `NDHWC` weight `[C_out, 1, 1, 1, C_in]`
    /// or a 2D weight `[C_out, C_in]` with optional 1D bias `[C_out]`.
    pub fn from_weight(weight: MlxArray, bias: Option<MlxArray>) -> Result<Self, VaeError> {
        let shape = weight.shape();
        let weight_2d = match shape.as_slice() {
            [out_c, in_c] => weight.reshape(&[*out_c, *in_c])?.contiguous()?,
            [out_c, 1, 1, 1, in_c] => weight.reshape(&[*out_c, *in_c])?.contiguous()?,
            _ => {
                return Err(VaeError::InvalidInput(format!(
                    "PointwiseConv3d expects weight [C_out, C_in] or [C_out, 1, 1, 1, C_in], got {shape:?}"
                )));
            }
        };
        let out_c = weight_2d.dim(0);
        let bias = match bias {
            Some(b) => {
                if b.ndim() != 1 || b.dim(0) != out_c {
                    return Err(VaeError::InvalidInput(format!(
                        "PointwiseConv3d bias shape {:?} does not match out_channels {out_c}",
                        b.shape()
                    )));
                }
                let b = b.contiguous()?;
                b.eval()?;
                Some(b)
            }
            None => None,
        };
        weight_2d.eval()?;
        Ok(Self {
            linear: Linear::from_weights(weight_2d, bias),
        })
    }

    fn load(
        bank: &mut StrictTensorBank,
        prefix: &str,
        out_c: usize,
        in_c: usize,
    ) -> Result<Self, VaeError> {
        let w2d = bank.take_pointwise_conv3d_weight(&format!("{prefix}.weight"), out_c, in_c)?;
        let bias = bank.take_vector_bf16(&format!("{prefix}.bias"), out_c)?;
        Ok(Self {
            linear: Linear::from_weights(w2d, Some(bias)),
        })
    }

    pub fn in_channels(&self) -> i32 {
        self.linear.in_features()
    }

    pub fn out_channels(&self) -> i32 {
        self.linear.out_features()
    }

    pub fn weight_2d(&self) -> &MlxArray {
        &self.linear.weight
    }

    pub fn bias(&self) -> Option<&MlxArray> {
        self.linear.bias.as_ref()
    }

    /// Applies the `1x1x1` pointwise projection to `NDHWC` input `[B, T, H, W, C_in]`.
    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, VaeError> {
        if x.ndim() != 5 {
            return Err(VaeError::InvalidInput(format!(
                "PointwiseConv3d expects 5D NDHWC [B, T, H, W, C], got shape {:?}",
                x.shape()
            )));
        }
        let shape = x.shape();
        let (b, t, h, w, c_in) = (shape[0], shape[1], shape[2], shape[3], shape[4]);
        if c_in != self.linear.in_features() {
            return Err(VaeError::InvalidInput(format!(
                "PointwiseConv3d channel mismatch: expected {}, got {c_in}",
                self.linear.in_features()
            )));
        }
        let m = checked_prod_i32(&[b, t, h, w], "PointwiseConv3d B*T*H*W")?;
        let x_2d = x.reshape(&[m, c_in])?;
        let y_2d = self.linear.forward(&x_2d)?;
        Ok(y_2d.reshape(&[b, t, h, w, self.linear.out_features()])?)
    }
}

/// Full receptive-field 3D Causal Convolution in native MLX `NDHWC` layout.
///
/// Mirrors `videomod_mac_slp26.py::InflatedCausalConv3d`:
/// - `temporal_context = dilation_t * (kt - 1)`.
/// - Non-streaming or first streaming chunk replicates frame 0 `temporal_context` times on the
///   left along axis 1 (time); subsequent streaming chunks prepend the cached tail frames.
/// - In streaming mode, saves a detached compact copy (`.deep_copy()` + `.eval()`) of the last
///   `cache_size = max(0, temporal_context - stride_t + 1)` source frames to sever MLX graph history
///   and release large activation buffers.
/// - When `spatial_same == true`, applies symmetric spatial zero padding
///   `(0, dilation_h * (kh / 2), dilation_w * (kw / 2))`; when `false`, adds zero spatial padding.
#[derive(Debug, Clone)]
pub struct InflatedCausalConv3d {
    /// Native `NDHWC` weight `[C_out, kT, kH, kW, C_in]`.
    weight: MlxArray,
    /// Pre-sliced contiguous 2D temporal tap weights `[C_out, kH, kW, C_in]` for implicit-GEMM
    /// `ops::conv2d` decomposition (`kT` entries).
    weight_taps: Vec<MlxArray>,
    /// Optional 1D bias `[C_out]`.
    bias: Option<MlxArray>,
    stride: (i32, i32, i32),
    dilation: (i32, i32, i32),
    groups: i32,
    pub spatial_same: bool,
    streaming: bool,
    stream_cache: Option<MlxArray>,
}

impl InflatedCausalConv3d {
    /// Constructs an [`InflatedCausalConv3d`] from native `NDHWC` weight `[C_out, kT, kH, kW, C_in]`.
    pub fn from_ndhwc_weights(
        weight: MlxArray,
        bias: Option<MlxArray>,
        stride: (i32, i32, i32),
        dilation: (i32, i32, i32),
        groups: i32,
        spatial_same: bool,
    ) -> Result<Self, VaeError> {
        if weight.ndim() != 5 {
            return Err(VaeError::InvalidInput(format!(
                "InflatedCausalConv3d weight must be 5D [C_out, kT, kH, kW, C_in], got {:?}",
                weight.shape()
            )));
        }
        if stride.0 <= 0 || stride.1 <= 0 || stride.2 <= 0 {
            return Err(VaeError::InvalidInput(format!(
                "InflatedCausalConv3d stride must be positive, got {stride:?}"
            )));
        }
        if dilation.0 <= 0 || dilation.1 <= 0 || dilation.2 <= 0 {
            return Err(VaeError::InvalidInput(format!(
                "InflatedCausalConv3d dilation must be positive, got {dilation:?}"
            )));
        }
        if groups <= 0 {
            return Err(VaeError::InvalidInput(format!(
                "InflatedCausalConv3d groups must be positive, got {groups}"
            )));
        }
        let out_c = weight.dim(0);
        let kt = weight.dim(1);
        let kh = weight.dim(2);
        let kw = weight.dim(3);
        let in_c = weight.dim(4);
        let weight = weight.contiguous()?;
        weight.eval()?;
        let mut weight_taps = Vec::with_capacity(kt as usize);
        for k in 0..kt {
            let tap = weight
                .slice_axis(1, k, k + 1)?
                .reshape(&[out_c, kh, kw, in_c])?
                .contiguous()?;
            tap.eval()?;
            weight_taps.push(tap);
        }
        let bias = match bias {
            Some(b) => {
                if b.ndim() != 1 || b.dim(0) != out_c {
                    return Err(VaeError::InvalidInput(format!(
                        "InflatedCausalConv3d bias shape {:?} does not match C_out {out_c}",
                        b.shape()
                    )));
                }
                let b = b.contiguous()?;
                b.eval()?;
                Some(b)
            }
            None => None,
        };
        Ok(Self {
            weight,
            weight_taps,
            bias,
            stride,
            dilation,
            groups,
            spatial_same,
            streaming: false,
            stream_cache: None,
        })
    }

    /// Constructs an [`InflatedCausalConv3d`] from PyTorch `OIDHW` weight `[C_out, C_in, kT, kH, kW]`,
    /// transposing once into MLX native `NDHWC` `[C_out, kT, kH, kW, C_in]`.
    pub fn from_oidhw_weights(
        weight_oidhw: MlxArray,
        bias: Option<MlxArray>,
        stride: (i32, i32, i32),
        dilation: (i32, i32, i32),
        groups: i32,
        spatial_same: bool,
    ) -> Result<Self, VaeError> {
        if weight_oidhw.ndim() != 5 {
            return Err(VaeError::InvalidInput(format!(
                "InflatedCausalConv3d OIDHW weight must be 5D, got {:?}",
                weight_oidhw.shape()
            )));
        }
        let weight = weight_oidhw.transpose_axes(&[0, 2, 3, 4, 1])?;
        Self::from_ndhwc_weights(weight, bias, stride, dilation, groups, spatial_same)
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        bank: &mut StrictTensorBank,
        prefix: &str,
        out_c: usize,
        in_c: usize,
        kernel: (usize, usize, usize),
        stride: (i32, i32, i32),
        spatial_same: bool,
    ) -> Result<Self, VaeError> {
        let weight = bank.take_conv3d_weight_ndhwc(
            &format!("{prefix}.weight"),
            out_c,
            in_c,
            kernel.0,
            kernel.1,
            kernel.2,
        )?;
        let bias = bank.take_vector_bf16(&format!("{prefix}.bias"), out_c)?;
        Self::from_ndhwc_weights(weight, Some(bias), stride, (1, 1, 1), 1, spatial_same)
    }

    /// Enables or disables causal temporal streaming and clears any previously cached frames.
    pub fn set_streaming(&mut self, enabled: bool) {
        self.streaming = enabled;
        self.stream_cache = None;
    }

    pub fn is_streaming(&self) -> bool {
        self.streaming
    }

    pub fn stream_cache(&self) -> Option<&MlxArray> {
        self.stream_cache.as_ref()
    }

    pub fn weight(&self) -> &MlxArray {
        &self.weight
    }

    pub fn bias(&self) -> Option<&MlxArray> {
        self.bias.as_ref()
    }

    pub fn kernel_size(&self) -> (i32, i32, i32) {
        let shape = self.weight.shape();
        (shape[1], shape[2], shape[3])
    }

    pub fn stride(&self) -> (i32, i32, i32) {
        self.stride
    }

    pub fn dilation(&self) -> (i32, i32, i32) {
        self.dilation
    }

    pub fn temporal_context(&self) -> i32 {
        let (kt, _, _) = self.kernel_size();
        self.dilation.0 * (kt - 1)
    }

    pub fn cache_size(&self) -> i32 {
        (self.temporal_context() - self.stride.0 + 1).max(0)
    }

    /// Runs causal 3D convolution on `NDHWC` input `[B, T, H, W, C_in]`.
    pub fn forward(&mut self, x: &MlxArray) -> Result<MlxArray, VaeError> {
        self.forward_with_opt(x, VaeOptFlags::default())
    }

    /// Runs causal 3D convolution on `NDHWC` input `[B, T, H, W, C_in]` honoring `opt`.
    pub fn forward_with_opt(
        &mut self,
        x: &MlxArray,
        opt: VaeOptFlags,
    ) -> Result<MlxArray, VaeError> {
        if x.ndim() != 5 {
            return Err(VaeError::InvalidInput(format!(
                "InflatedCausalConv3d expects 5D NDHWC [B, T, H, W, C], got shape {:?}",
                x.shape()
            )));
        }
        if x.dim(1) <= 0 {
            return Err(VaeError::InvalidInput(format!(
                "InflatedCausalConv3d temporal dimension must be > 0, got shape {:?}",
                x.shape()
            )));
        }

        let w_dtype = self.weight.dtype();
        let x_cast = if x.dtype() == w_dtype {
            x.clone()
        } else {
            x.astype(w_dtype)?
        };

        let (kt, kh, kw) = self.kernel_size();
        let temporal_context = self.dilation.0 * (kt - 1);

        let x_padded = if temporal_context > 0 {
            let (source, padded_t) = if let Some(cache) =
                self.stream_cache.as_ref().filter(|_| self.streaming)
            {
                let cat = ops::concatenate(&[cache, &x_cast], 1)?;
                (cat.clone(), cat)
            } else {
                let f0 = x_cast.slice_axis(1, 0, 1)?;
                let mut parts: Vec<&MlxArray> = Vec::with_capacity(temporal_context as usize + 1);
                for _ in 0..temporal_context {
                    parts.push(&f0);
                }
                parts.push(&x_cast);
                let cat = ops::concatenate(&parts, 1)?;
                (x_cast, cat)
            };

            if self.streaming {
                let cache_size = (temporal_context - self.stride.0 + 1).max(0);
                if cache_size > 0 {
                    let src_t = source.dim(1);
                    let start = (src_t - cache_size).max(0);
                    let tail = source.slice_axis(1, start, src_t)?;
                    // Compact detached copy + eval severs MLX lazy graph & parent buffer retention.
                    let compact = tail.deep_copy()?;
                    compact.eval()?;
                    self.stream_cache = Some(compact);
                } else {
                    self.stream_cache = None;
                }
            }
            padded_t
        } else {
            x_cast
        };

        if opt.conv3d_via_conv2d {
            self.run_conv3d_via_conv2d(&x_padded, kh, kw)
        } else {
            self.run_conv3d(&x_padded, kh, kw)
        }
    }

    /// Runs convolution on an already causally time-padded `NDHWC` tensor (extension hook for
    /// Phase B Task 12 `T1-5` fused `GroupNorm+SiLU+Pad` and `Upsample3D+Shuffle+Pad` kernels).
    pub fn forward_prepadded(
        &mut self,
        x_padded: &MlxArray,
        was_first: bool,
    ) -> Result<MlxArray, VaeError> {
        if x_padded.ndim() != 5 {
            return Err(VaeError::InvalidInput(format!(
                "InflatedCausalConv3d::forward_prepadded expects 5D NDHWC, got shape {:?}",
                x_padded.shape()
            )));
        }
        let w_dtype = self.weight.dtype();
        let x_cast = if x_padded.dtype() == w_dtype {
            x_padded.clone()
        } else {
            x_padded.astype(w_dtype)?
        };

        let (kt, kh, kw) = self.kernel_size();
        let temporal_context = self.dilation.0 * (kt - 1);
        if temporal_context > 0 && self.streaming {
            let cache_size = (temporal_context - self.stride.0 + 1).max(0);
            if cache_size > 0 {
                let padded_t = x_cast.dim(1);
                let min_start = if was_first { temporal_context } else { 0 };
                let start = min_start.max(padded_t - cache_size).min(padded_t);
                let tail = x_cast.slice_axis(1, start, padded_t)?;
                let compact = tail.deep_copy()?;
                compact.eval()?;
                self.stream_cache = Some(compact);
            } else {
                self.stream_cache = None;
            }
        }

        self.run_conv3d(&x_cast, kh, kw)
    }

    fn run_conv3d(&self, x_in: &MlxArray, kh: i32, kw: i32) -> Result<MlxArray, VaeError> {
        let padding = if self.spatial_same {
            (0, self.dilation.1 * (kh / 2), self.dilation.2 * (kw / 2))
        } else {
            (0, 0, 0)
        };
        let out = ops::conv3d(
            x_in,
            &self.weight,
            self.stride,
            padding,
            self.dilation,
            self.groups,
        )?;
        self.add_bias(out)
    }

    /// Temporal-tap decomposition of 3D convolution into `kT` calls to MLX's implicit-GEMM
    /// `ops::conv2d` (`steel_conv`), avoiding MLX's explicit 3D im2col workspace.
    ///
    /// - When `self.stride.0 > 1` (temporal stride-2 downsampling in `Encoder3D`
    ///   `down_blocks[1..=2]`, which only runs at small spatial sizes `<= 360x480`), delegates
    ///   directly to [`Self::run_conv3d`] so cross-tap accumulation is 100% bit-identical to
    ///   native Metal `conv3d`.
    /// - When `self.stride.0 == 1` and `kt > 1`, accumulates temporal taps and bias in `Float32`
    ///   before casting once back to `self.weight.dtype()` to prevent BF16 tap cancellation.
    fn run_conv3d_via_conv2d(
        &self,
        x_in: &MlxArray,
        kh: i32,
        kw: i32,
    ) -> Result<MlxArray, VaeError> {
        let shape = x_in.shape();
        let (b, t_in, h, w, c_in) = (shape[0], shape[1], shape[2], shape[3], shape[4]);
        let (kt, _, _) = self.kernel_size();
        let (st, sh, sw) = self.stride;
        let (dt_dil, dh, dw) = self.dilation;
        let eff_kt = dt_dil * (kt - 1) + 1;
        if st > 1 || t_in < eff_kt {
            return self.run_conv3d(x_in, kh, kw);
        }
        let t_out = t_in - eff_kt + 1;
        let (pad_h, pad_w) = if self.spatial_same {
            (dh * (kh / 2), dw * (kw / 2))
        } else {
            (0, 0)
        };
        let bt_out = checked_prod_i32(&[b, t_out], "conv3d_via_conv2d B*T_out")?;
        let out_dtype = self.weight.dtype();
        let accumulate_f32 = kt > 1 && out_dtype != Dtype::Float32;

        let large_spatial = (h as i64) * (w as i64) >= 65_536;
        let mut acc: Option<MlxArray> = None;
        for k in 0..kt {
            let t_start = k * dt_dil;
            let s = x_in.slice_axis(1, t_start, t_start + t_out)?;
            let x_t = if b == 1 { s } else { s.contiguous()? };
            let x_2d = x_t.reshape(&[bt_out, h, w, c_in])?;
            let y_k = ops::conv2d(
                &x_2d,
                &self.weight_taps[k as usize],
                (sh, sw),
                (pad_h, pad_w),
                (dh, dw),
                self.groups,
            )?;
            let y_k_acc = if accumulate_f32 {
                y_k.astype(Dtype::Float32)?
            } else {
                y_k
            };
            let next = match acc {
                None => y_k_acc,
                Some(prev) => prev.add(&y_k_acc)?,
            };
            if large_spatial {
                array::eval(&[&next])?;
            }
            acc = Some(next);
        }

        let y_2d = acc.expect("InflatedCausalConv3d kernel kT must be >= 1");
        let y_shape = y_2d.shape();
        let out = y_2d.reshape(&[b, t_out, y_shape[1], y_shape[2], y_shape[3]])?;
        let out = self.add_bias(out)?;
        if out.dtype() == out_dtype {
            Ok(out)
        } else {
            Ok(out.astype(out_dtype)?)
        }
    }

    fn add_bias(&self, out: MlxArray) -> Result<MlxArray, VaeError> {
        match &self.bias {
            Some(bias) => {
                if bias.dtype() == out.dtype() {
                    Ok(out.add(bias)?)
                } else {
                    Ok(out.add(&bias.astype(out.dtype())?)?)
                }
            }
            None => Ok(out),
        }
    }
}

/// Framewise spatial self-attention inside `UNetMidBlock3D` (`512` channels, `groups=32`,
/// `eps=1e-6`), executing `fast::scaled_dot_product_attention` over `[B*T, 1, H*W, C]`.
#[derive(Debug, Clone)]
pub struct SelfAttention3D {
    pub group_norm: GroupNorm3D,
    pub to_q: Linear,
    pub to_k: Linear,
    pub to_v: Linear,
    pub to_out: Linear,
    channels: usize,
}

impl SelfAttention3D {
    pub fn new(
        group_norm: GroupNorm3D,
        to_q: Linear,
        to_k: Linear,
        to_v: Linear,
        to_out: Linear,
    ) -> Result<Self, VaeError> {
        let channels = group_norm.num_channels;
        for (name, proj) in [
            ("to_q", &to_q),
            ("to_k", &to_k),
            ("to_v", &to_v),
            ("to_out", &to_out),
        ] {
            if proj.in_features() as usize != channels || proj.out_features() as usize != channels {
                return Err(VaeError::InvalidInput(format!(
                    "SelfAttention3D `{name}` expects ({channels}, {channels}), got ({}, {})",
                    proj.out_features(),
                    proj.in_features()
                )));
            }
        }
        Ok(Self {
            group_norm,
            to_q,
            to_k,
            to_v,
            to_out,
            channels,
        })
    }

    fn load(bank: &mut StrictTensorBank, prefix: &str, channels: usize) -> Result<Self, VaeError> {
        let group_norm = GroupNorm3D::load(bank, &format!("{prefix}.group_norm"), channels)?;
        let load_linear = |bank: &mut StrictTensorBank, sub: &str| -> Result<Linear, VaeError> {
            let w = bank.take_matrix_bf16(&format!("{prefix}.{sub}.weight"), channels, channels)?;
            let b = bank.take_vector_bf16(&format!("{prefix}.{sub}.bias"), channels)?;
            Ok(Linear::from_weights(w, Some(b)))
        };
        let to_q = load_linear(bank, "to_q")?;
        let to_k = load_linear(bank, "to_k")?;
        let to_v = load_linear(bank, "to_v")?;
        let to_out = load_linear(bank, "to_out.0")?;
        Self::new(group_norm, to_q, to_k, to_v, to_out)
    }

    /// Runs framewise spatial self-attention with residual connection on `NDHWC` `[B, T, H, W, C]`.
    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, VaeError> {
        if x.ndim() != 5 {
            return Err(VaeError::InvalidInput(format!(
                "SelfAttention3D expects 5D NDHWC [B, T, H, W, C], got shape {:?}",
                x.shape()
            )));
        }
        let shape = x.shape();
        let (b, t, h, w, c) = (shape[0], shape[1], shape[2], shape[3], shape[4]);
        if c as usize != self.channels {
            return Err(VaeError::InvalidInput(format!(
                "SelfAttention3D channel mismatch: expected {}, got {c}",
                self.channels
            )));
        }

        let normed = self.group_norm.forward(x)?;
        let bt = checked_prod_i32(&[b, t], "SelfAttention3D B*T")?;
        let hw = checked_prod_i32(&[h, w], "SelfAttention3D H*W")?;
        let rows = checked_prod_i32(&[bt, hw], "SelfAttention3D B*T*H*W")?;
        let flat = normed.reshape(&[rows, c])?;

        let q = self.to_q.forward(&flat)?.reshape(&[bt, 1, hw, c])?;
        let k = self.to_k.forward(&flat)?.reshape(&[bt, 1, hw, c])?;
        let v = self.to_v.forward(&flat)?.reshape(&[bt, 1, hw, c])?;

        let scale = (self.channels as f32).powf(-0.5);
        let attn = fast::scaled_dot_product_attention(&q, &k, &v, scale, "", None, None)?;
        let attn_flat = attn.reshape(&[rows, c])?;
        let out = self.to_out.forward(&attn_flat)?.reshape(&[b, t, h, w, c])?;
        Ok(out.add(x)?)
    }
}

/// 3D causal residual block: `norm1 -> silu -> conv1 -> norm2 -> silu -> conv2 + shortcut`.
#[derive(Debug, Clone)]
pub struct ResnetBlock3D {
    pub norm1: GroupNorm3D,
    pub conv1: InflatedCausalConv3d,
    pub norm2: GroupNorm3D,
    pub conv2: InflatedCausalConv3d,
    pub conv_shortcut: Option<PointwiseConv3d>,
}

impl ResnetBlock3D {
    pub fn new(
        norm1: GroupNorm3D,
        conv1: InflatedCausalConv3d,
        norm2: GroupNorm3D,
        conv2: InflatedCausalConv3d,
        conv_shortcut: Option<PointwiseConv3d>,
    ) -> Self {
        Self {
            norm1,
            conv1,
            norm2,
            conv2,
            conv_shortcut,
        }
    }

    fn load(
        bank: &mut StrictTensorBank,
        prefix: &str,
        c_in: usize,
        c_out: usize,
    ) -> Result<Self, VaeError> {
        let norm1 = GroupNorm3D::load(bank, &format!("{prefix}.norm1"), c_in)?;
        let conv1 = InflatedCausalConv3d::load(
            bank,
            &format!("{prefix}.conv1"),
            c_out,
            c_in,
            (3, 3, 3),
            (1, 1, 1),
            true,
        )?;
        let norm2 = GroupNorm3D::load(bank, &format!("{prefix}.norm2"), c_out)?;
        let conv2 = InflatedCausalConv3d::load(
            bank,
            &format!("{prefix}.conv2"),
            c_out,
            c_out,
            (3, 3, 3),
            (1, 1, 1),
            true,
        )?;
        let conv_shortcut = if c_in != c_out {
            Some(PointwiseConv3d::load(
                bank,
                &format!("{prefix}.conv_shortcut"),
                c_out,
                c_in,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            conv1,
            norm2,
            conv2,
            conv_shortcut,
        })
    }

    pub fn set_streaming(&mut self, enabled: bool) {
        self.conv1.set_streaming(enabled);
        self.conv2.set_streaming(enabled);
    }

    pub fn forward(&mut self, x: &MlxArray) -> Result<MlxArray, VaeError> {
        self.forward_with_opt(x, VaeOptFlags::default())
    }

    pub fn forward_with_opt(
        &mut self,
        x: &MlxArray,
        opt: VaeOptFlags,
    ) -> Result<MlxArray, VaeError> {
        let h = framewise_norm_silu_causal_conv(&self.norm1, &mut self.conv1, x, opt)?;
        let h = framewise_norm_silu_causal_conv(&self.norm2, &mut self.conv2, &h, opt)?;
        let residual = match &self.conv_shortcut {
            Some(sc) => sc.forward(x)?,
            None => x.clone(),
        };
        let out = h.add(&residual)?;
        if opt.conv3d_via_conv2d && (out.dim(2) as i64) * (out.dim(3) as i64) >= 65_536 {
            array::eval(&[&out])?;
        }
        Ok(out)
    }
}

/// 3D UNet mid-block: `resnets[0] -> attentions[0] -> resnets[1]`.
#[derive(Debug, Clone)]
pub struct UNetMidBlock3D {
    pub resnet0: ResnetBlock3D,
    pub attention: SelfAttention3D,
    pub resnet1: ResnetBlock3D,
}

impl UNetMidBlock3D {
    pub fn new(resnet0: ResnetBlock3D, attention: SelfAttention3D, resnet1: ResnetBlock3D) -> Self {
        Self {
            resnet0,
            attention,
            resnet1,
        }
    }

    fn load(bank: &mut StrictTensorBank, prefix: &str, channels: usize) -> Result<Self, VaeError> {
        let resnet0 =
            ResnetBlock3D::load(bank, &format!("{prefix}.resnets.0"), channels, channels)?;
        let attention = SelfAttention3D::load(bank, &format!("{prefix}.attentions.0"), channels)?;
        let resnet1 =
            ResnetBlock3D::load(bank, &format!("{prefix}.resnets.1"), channels, channels)?;
        Ok(Self {
            resnet0,
            attention,
            resnet1,
        })
    }

    pub fn set_streaming(&mut self, enabled: bool) {
        self.resnet0.set_streaming(enabled);
        self.resnet1.set_streaming(enabled);
    }

    pub fn forward(&mut self, x: &MlxArray) -> Result<MlxArray, VaeError> {
        self.forward_with_opt(x, VaeOptFlags::default())
    }

    pub fn forward_with_opt(
        &mut self,
        x: &MlxArray,
        opt: VaeOptFlags,
    ) -> Result<MlxArray, VaeError> {
        let h = self.resnet0.forward_with_opt(x, opt)?;
        let h = self.attention.forward(&h)?;
        self.resnet1.forward_with_opt(&h, opt)
    }
}

/// 3D strided downsampler with strict asymmetric bottom-right spatial zero padding.
///
/// Pads ONLY `(H_high = 1, W_high = 1)` (`NDHWC` `[(0,0), (0,0), (0,1), (0,1), (0,0)]`),
/// matching PyTorch `F.pad(x, (0, 1, 0, 1))` in `videomod_mac_slp26.py:850-853`, before
/// calling `InflatedCausalConv3d(..., spatial_same = false)`:
/// - `temporal == false` (`down_blocks[0]`): `k = (1, 3, 3), stride = (1, 2, 2)`.
/// - `temporal == true` (`down_blocks[1..=2]`): `k = (3, 3, 3), stride = (2, 2, 2)`.
#[derive(Debug, Clone)]
pub struct Downsample3D {
    pub conv: InflatedCausalConv3d,
    pub temporal: bool,
}

impl Downsample3D {
    pub fn new(conv: InflatedCausalConv3d, temporal: bool) -> Result<Self, VaeError> {
        if conv.spatial_same {
            return Err(VaeError::InvalidInput(
                "Downsample3D requires inner InflatedCausalConv3d with spatial_same = false".into(),
            ));
        }
        let expected_kernel = if temporal { (3, 3, 3) } else { (1, 3, 3) };
        let expected_stride = if temporal { (2, 2, 2) } else { (1, 2, 2) };
        if conv.kernel_size() != expected_kernel || conv.stride() != expected_stride {
            return Err(VaeError::InvalidInput(format!(
                "Downsample3D(temporal={temporal}) expects kernel={expected_kernel:?} stride={expected_stride:?}, got kernel={:?} stride={:?}",
                conv.kernel_size(),
                conv.stride()
            )));
        }
        Ok(Self { conv, temporal })
    }

    fn load(
        bank: &mut StrictTensorBank,
        prefix: &str,
        channels: usize,
        temporal: bool,
    ) -> Result<Self, VaeError> {
        let kernel = if temporal { (3, 3, 3) } else { (1, 3, 3) };
        let stride = if temporal { (2, 2, 2) } else { (1, 2, 2) };
        let conv = InflatedCausalConv3d::load(
            bank,
            &format!("{prefix}.conv"),
            channels,
            channels,
            kernel,
            stride,
            false,
        )?;
        Ok(Self { conv, temporal })
    }

    pub fn set_streaming(&mut self, enabled: bool) {
        self.conv.set_streaming(enabled);
    }

    /// Applies asymmetric bottom/right spatial pad and causal strided 3D convolution.
    pub fn forward(&mut self, x: &MlxArray) -> Result<MlxArray, VaeError> {
        self.forward_with_opt(x, VaeOptFlags::default())
    }

    /// Applies asymmetric bottom/right spatial pad and causal strided 3D convolution honoring `opt`.
    pub fn forward_with_opt(
        &mut self,
        x: &MlxArray,
        opt: VaeOptFlags,
    ) -> Result<MlxArray, VaeError> {
        if x.ndim() != 5 {
            return Err(VaeError::InvalidInput(format!(
                "Downsample3D expects 5D NDHWC [B, T, H, W, C], got shape {:?}",
                x.shape()
            )));
        }
        let zero = MlxArray::from_f32(0.0).astype(x.dtype())?;
        // Pad ONLY high side of H (axis 2) and W (axis 3) by 1: [(0,0),(0,0),(0,1),(0,1),(0,0)].
        let padded = ops::pad(x, &[2, 3], &[0, 0], &[1, 1], &zero, "constant")?;
        self.conv.forward_with_opt(&padded, opt)
    }
}

/// 3D pixel-shuffle upsampler matching `videomod_mac_slp26.py:855-881`.
///
/// - `up_blocks[0..=1]`: `temporal = true` (`z = 2`, `factor = 8`).
/// - `up_blocks[2]`: `temporal = false` (`z = 1`, `factor = 4`).
/// - After `upscale_conv` (`1x1x1`), applies exact `NDHWC` shuffle:
///   `reshape([b, t, h, w, 2, 2, z, c]) -> transpose([0, 1, 6, 2, 4, 3, 5, 7]) -> reshape([b, t*z, h*2, w*2, c])`.
/// - When `temporal && (!streaming || !stream_started)`, drops frame index 1 (keeping `[0, 2..]`),
///   then passes through causal `conv(3x3x3, spatial_same = true)`.
#[derive(Debug, Clone)]
pub struct Upsample3D {
    pub upscale_conv: PointwiseConv3d,
    pub conv: InflatedCausalConv3d,
    pub temporal: bool,
    streaming: bool,
    stream_started: bool,
}

impl Upsample3D {
    pub fn new(
        upscale_conv: PointwiseConv3d,
        conv: InflatedCausalConv3d,
        temporal: bool,
    ) -> Result<Self, VaeError> {
        let factor = if temporal { 8 } else { 4 };
        let c = upscale_conv.in_channels();
        if upscale_conv.out_channels() != c * factor {
            return Err(VaeError::InvalidInput(format!(
                "Upsample3D(temporal={temporal}) upscale_conv out_channels ({}) must equal in_channels ({c}) * {factor}",
                upscale_conv.out_channels()
            )));
        }
        Ok(Self {
            upscale_conv,
            conv,
            temporal,
            streaming: false,
            stream_started: false,
        })
    }

    fn load(
        bank: &mut StrictTensorBank,
        prefix: &str,
        channels: usize,
        temporal: bool,
    ) -> Result<Self, VaeError> {
        let factor = if temporal { 8 } else { 4 };
        let upscale_conv = PointwiseConv3d::load(
            bank,
            &format!("{prefix}.upscale_conv"),
            channels * factor,
            channels,
        )?;
        let conv = InflatedCausalConv3d::load(
            bank,
            &format!("{prefix}.conv"),
            channels,
            channels,
            (3, 3, 3),
            (1, 1, 1),
            true,
        )?;
        Ok(Self {
            upscale_conv,
            conv,
            temporal,
            streaming: false,
            stream_started: false,
        })
    }

    pub fn set_streaming(&mut self, enabled: bool) {
        self.streaming = enabled;
        self.stream_started = false;
        self.conv.set_streaming(enabled);
    }

    pub fn is_streaming(&self) -> bool {
        self.streaming
    }

    pub fn stream_started(&self) -> bool {
        self.stream_started
    }

    pub fn forward(&mut self, x: &MlxArray) -> Result<MlxArray, VaeError> {
        self.forward_with_opt(x, VaeOptFlags::default())
    }

    pub fn forward_with_opt(
        &mut self,
        x: &MlxArray,
        opt: VaeOptFlags,
    ) -> Result<MlxArray, VaeError> {
        if x.ndim() != 5 {
            return Err(VaeError::InvalidInput(format!(
                "Upsample3D expects 5D NDHWC [B, T, H, W, C], got shape {:?}",
                x.shape()
            )));
        }
        let up = self.upscale_conv.forward(x)?;
        let shape = up.shape();
        let (b, t, h, w, cf) = (shape[0], shape[1], shape[2], shape[3], shape[4]);
        let z: i32 = if self.temporal { 2 } else { 1 };
        let factor = 4 * z;
        if cf % factor != 0 {
            return Err(VaeError::InvalidInput(format!(
                "Upsample3D upscale_conv channels ({cf}) not divisible by {factor}"
            )));
        }
        let c = cf / factor;

        let is_first_chunk = !self.streaming || !self.stream_started;
        let drop_f1 = self.temporal && is_first_chunk;
        if self.streaming {
            self.stream_started = true;
        }

        let shuffled = if opt.fused_upsample_shuffle_pad && up.dtype() == Dtype::BFloat16 {
            crate::kernels::ndhwc_upsample3d_shuffle_bf16(&up, !self.temporal, is_first_chunk)?
        } else {
            // Exact NDHWC pixel shuffle matching `videomod_mac_slp26.py:879`:
            // channel index `(((ih2 * 2 + iw2) * z) + iz) * c + ic` -> `(t*z + iz, h*2 + ih2, w*2 + iw2, ic)`.
            let tz = checked_prod_i32(&[t, z], "Upsample3D T*z")?;
            let h2 = checked_prod_i32(&[h, 2], "Upsample3D H*2")?;
            let w2 = checked_prod_i32(&[w, 2], "Upsample3D W*2")?;
            let shuffled = up
                .reshape(&[b, t, h, w, 2, 2, z, c])?
                .transpose_axes(&[0, 1, 6, 2, 4, 3, 5, 7])?
                .reshape(&[b, tz, h2, w2, c])?;

            if drop_f1 {
                if tz <= 2 {
                    shuffled.slice_axis(1, 0, 1)?
                } else {
                    let f0 = shuffled.slice_axis(1, 0, 1)?;
                    let rest = shuffled.slice_axis(1, 2, tz)?;
                    ops::concatenate(&[&f0, &rest], 1)?
                }
            } else {
                shuffled
            }
        };

        self.conv.forward_with_opt(&shuffled, opt)
    }
}

#[derive(Debug, Clone)]
struct DownBlock3D {
    resnets: [ResnetBlock3D; 2],
    downsampler: Option<Downsample3D>,
}

impl DownBlock3D {
    fn set_streaming(&mut self, enabled: bool) {
        for r in &mut self.resnets {
            r.set_streaming(enabled);
        }
        if let Some(d) = &mut self.downsampler {
            d.set_streaming(enabled);
        }
    }

    fn forward_with_opt(&mut self, x: &MlxArray, opt: VaeOptFlags) -> Result<MlxArray, VaeError> {
        let h = self.resnets[0].forward_with_opt(x, opt)?;
        let h = self.resnets[1].forward_with_opt(&h, opt)?;
        match &mut self.downsampler {
            Some(d) => d.forward_with_opt(&h, opt),
            None => Ok(h),
        }
    }
}

#[derive(Debug, Clone)]
struct UpBlock3D {
    resnets: [ResnetBlock3D; 3],
    upsampler: Option<Upsample3D>,
}

impl UpBlock3D {
    fn set_streaming(&mut self, enabled: bool) {
        for r in &mut self.resnets {
            r.set_streaming(enabled);
        }
        if let Some(u) = &mut self.upsampler {
            u.set_streaming(enabled);
        }
    }

    fn forward_with_opt(&mut self, x: &MlxArray, opt: VaeOptFlags) -> Result<MlxArray, VaeError> {
        let h = self.resnets[0].forward_with_opt(x, opt)?;
        let h = self.resnets[1].forward_with_opt(&h, opt)?;
        let h = self.resnets[2].forward_with_opt(&h, opt)?;
        match &mut self.upsampler {
            Some(u) => u.forward_with_opt(&h, opt),
            None => Ok(h),
        }
    }
}

/// Full native `NDHWC` 3D Causal VAE Encoder (`ch = (128, 256, 512, 512)`, 2 resnets per stage,
/// 106 safetensors keys, no `quant_conv`).
#[derive(Debug, Clone)]
pub struct Encoder3D {
    conv_in: InflatedCausalConv3d,
    down_blocks: Vec<DownBlock3D>,
    mid_block: UNetMidBlock3D,
    conv_norm_out: GroupNorm3D,
    conv_out: InflatedCausalConv3d,
    latent_channels: usize,
    opt_flags: VaeOptFlags,
    loaded_path: PathBuf,
}

impl Encoder3D {
    /// Loads `Encoder3D` from a `.safetensors` checkpoint, strictly validating all 106 keys
    /// (zero missing, zero extra) and transposing all 5D conv weights to native `NDHWC` BF16 once.
    pub fn load(path: &Path) -> Result<Self, VaeError> {
        let mut bank = StrictTensorBank::open(path, expected_encoder_keys())?;

        let conv_in = InflatedCausalConv3d::load(
            &mut bank,
            "encoder.conv_in",
            ENCODER_CHANNELS[0],
            3,
            (3, 3, 3),
            (1, 1, 1),
            true,
        )?;

        let mut down_blocks = Vec::with_capacity(ENCODER_CHANNELS.len());
        for (i, &c_out) in ENCODER_CHANNELS.iter().enumerate() {
            let c_in = if i == 0 {
                c_out
            } else {
                ENCODER_CHANNELS[i - 1]
            };
            let prefix = format!("encoder.down_blocks.{i}");
            let r0 = ResnetBlock3D::load(&mut bank, &format!("{prefix}.resnets.0"), c_in, c_out)?;
            let r1 = ResnetBlock3D::load(&mut bank, &format!("{prefix}.resnets.1"), c_out, c_out)?;
            let downsampler = if i < 3 {
                Some(Downsample3D::load(
                    &mut bank,
                    &format!("{prefix}.downsamplers.0"),
                    c_out,
                    i > 0,
                )?)
            } else {
                None
            };
            down_blocks.push(DownBlock3D {
                resnets: [r0, r1],
                downsampler,
            });
        }

        let mid_block = UNetMidBlock3D::load(&mut bank, "encoder.mid_block", 512)?;
        let conv_norm_out = GroupNorm3D::load(&mut bank, "encoder.conv_norm_out", 512)?;
        let conv_out = InflatedCausalConv3d::load(
            &mut bank,
            "encoder.conv_out",
            VAE_LATENT_CHANNELS * 2,
            512,
            (3, 3, 3),
            (1, 1, 1),
            true,
        )?;

        let loaded_keys = bank.finish()?;
        safe_clear_cache()?;
        info!(
            path = %path.display(),
            keys = loaded_keys,
            "loaded native NDHWC 3D Causal VAE encoder"
        );

        Ok(Self {
            conv_in,
            down_blocks,
            mid_block,
            conv_norm_out,
            conv_out,
            latent_channels: VAE_LATENT_CHANNELS,
            opt_flags: VaeOptFlags::default(),
            loaded_path: path.to_path_buf(),
        })
    }

    pub fn loaded_path(&self) -> &Path {
        &self.loaded_path
    }

    pub fn opt_flags(&self) -> VaeOptFlags {
        self.opt_flags
    }

    pub fn set_opt_flags(&mut self, flags: VaeOptFlags) {
        self.opt_flags = flags;
    }

    pub fn is_streaming(&self) -> bool {
        self.conv_in.is_streaming()
    }

    pub fn set_streaming(&mut self, enabled: bool) {
        self.conv_in.set_streaming(enabled);
        for b in &mut self.down_blocks {
            b.set_streaming(enabled);
        }
        self.mid_block.set_streaming(enabled);
        self.conv_out.set_streaming(enabled);
    }

    /// Runs the encoder trunk up through `conv_out`, returning the raw 32-channel
    /// `[mean (16), logvar (16)]` tensor `[B, T_lat, H/8, W/8, 32]`.
    pub fn forward_raw(&mut self, x: &MlxArray) -> Result<MlxArray, VaeError> {
        validate_encoder_input(x)?;
        let opt = self.opt_flags;
        let mut h = self.conv_in.forward_with_opt(x, opt)?;
        for block in &mut self.down_blocks {
            h = block.forward_with_opt(&h, opt)?;
            if opt.conv3d_via_conv2d {
                array::eval(&[&h])?;
            }
        }
        h = self.mid_block.forward_with_opt(&h, opt)?;
        framewise_norm_silu_causal_conv(&self.conv_norm_out, &mut self.conv_out, &h, opt)
    }

    /// Encodes `NDHWC` RGB input `[B, T, H, W, 3]` in `[-1, 1]`, slices the first 16 mean
    /// channels from `conv_out`, and applies `(mean - shifting_factor) * scaling_factor`
    /// (in FP32 precision, preserving the activation dtype).
    pub fn encode_latent(
        &mut self,
        x: &MlxArray,
        scaling_factor: f32,
        shifting_factor: f32,
    ) -> Result<MlxArray, VaeError> {
        let moments = self.forward_raw(x)?;
        let mean = moments.slice_axis(-1, 0, self.latent_channels as i32)?;
        apply_encode_scale(&mean, scaling_factor, shifting_factor)
    }

    /// Encodes `NDHWC` RGB input `[B, T, H, W, 3]` into scaled 16-channel latents using
    /// [`VAE_SCALING_FACTOR`] (`0.9152`) and [`VAE_SHIFTING_FACTOR`] (`0.0`).
    pub fn forward(&mut self, x: &MlxArray) -> Result<MlxArray, VaeError> {
        self.encode_latent(x, VAE_SCALING_FACTOR, VAE_SHIFTING_FACTOR)
    }
}

/// Full native `NDHWC` 3D Causal VAE Decoder (`ch = (512, 512, 256, 128)`, 3 resnets per stage,
/// 144 safetensors keys, no `post_quant_conv`).
#[derive(Debug, Clone)]
pub struct Decoder3D {
    conv_in: InflatedCausalConv3d,
    mid_block: UNetMidBlock3D,
    up_blocks: Vec<UpBlock3D>,
    conv_norm_out: GroupNorm3D,
    conv_out: InflatedCausalConv3d,
    latent_channels: usize,
    opt_flags: VaeOptFlags,
    loaded_filename: String,
    loaded_path: PathBuf,
}

impl Decoder3D {
    /// Loads `Decoder3D` from a `.safetensors` checkpoint, strictly validating all 144 keys
    /// (zero missing, zero extra) and transposing all 5D conv weights to native `NDHWC` BF16 once.
    pub fn load(path: &Path) -> Result<Self, VaeError> {
        let mut bank = StrictTensorBank::open(path, expected_decoder_keys())?;

        let conv_in = InflatedCausalConv3d::load(
            &mut bank,
            "decoder.conv_in",
            512,
            VAE_LATENT_CHANNELS,
            (3, 3, 3),
            (1, 1, 1),
            true,
        )?;
        let mid_block = UNetMidBlock3D::load(&mut bank, "decoder.mid_block", 512)?;

        let mut up_blocks = Vec::with_capacity(DECODER_CHANNELS.len());
        for (i, &c_out) in DECODER_CHANNELS.iter().enumerate() {
            let c_in = if i == 0 { 512 } else { DECODER_CHANNELS[i - 1] };
            let prefix = format!("decoder.up_blocks.{i}");
            let r0 = ResnetBlock3D::load(&mut bank, &format!("{prefix}.resnets.0"), c_in, c_out)?;
            let r1 = ResnetBlock3D::load(&mut bank, &format!("{prefix}.resnets.1"), c_out, c_out)?;
            let r2 = ResnetBlock3D::load(&mut bank, &format!("{prefix}.resnets.2"), c_out, c_out)?;
            let upsampler = if i < 3 {
                Some(Upsample3D::load(
                    &mut bank,
                    &format!("{prefix}.upsamplers.0"),
                    c_out,
                    i < 2,
                )?)
            } else {
                None
            };
            up_blocks.push(UpBlock3D {
                resnets: [r0, r1, r2],
                upsampler,
            });
        }

        let conv_norm_out = GroupNorm3D::load(&mut bank, "decoder.conv_norm_out", 128)?;
        let conv_out = InflatedCausalConv3d::load(
            &mut bank,
            "decoder.conv_out",
            3,
            128,
            (3, 3, 3),
            (1, 1, 1),
            true,
        )?;

        let loaded_keys = bank.finish()?;
        safe_clear_cache()?;
        let loaded_filename = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(DEFAULT_DECODER_FILENAME)
            .to_string();

        info!(
            path = %path.display(),
            filename = %loaded_filename,
            keys = loaded_keys,
            "loaded native NDHWC 3D Causal VAE decoder"
        );

        Ok(Self {
            conv_in,
            mid_block,
            up_blocks,
            conv_norm_out,
            conv_out,
            latent_channels: VAE_LATENT_CHANNELS,
            opt_flags: VaeOptFlags::default(),
            loaded_filename,
            loaded_path: path.to_path_buf(),
        })
    }

    pub fn loaded_filename(&self) -> &str {
        &self.loaded_filename
    }

    pub fn loaded_path(&self) -> &Path {
        &self.loaded_path
    }

    pub fn opt_flags(&self) -> VaeOptFlags {
        self.opt_flags
    }

    pub fn set_opt_flags(&mut self, flags: VaeOptFlags) {
        self.opt_flags = flags;
    }

    pub fn is_streaming(&self) -> bool {
        self.conv_in.is_streaming()
    }

    pub fn set_streaming(&mut self, enabled: bool) {
        self.conv_in.set_streaming(enabled);
        self.mid_block.set_streaming(enabled);
        for b in &mut self.up_blocks {
            b.set_streaming(enabled);
        }
        self.conv_out.set_streaming(enabled);
    }

    /// Runs the decoder trunk on ALREADY unscaled latents `[B, T_lat, Z_H, Z_W, 16]`,
    /// returning `NDHWC` RGB `[B, T_out, Z_H*8, Z_W*8, 3]` in `[-1, 1]`.
    pub fn forward_raw(&mut self, z_unscaled: &MlxArray) -> Result<MlxArray, VaeError> {
        validate_decoder_input(z_unscaled, self.latent_channels)?;
        let opt = self.opt_flags;
        let mut h = self.conv_in.forward_with_opt(z_unscaled, opt)?;
        h = self.mid_block.forward_with_opt(&h, opt)?;
        for block in &mut self.up_blocks {
            h = block.forward_with_opt(&h, opt)?;
            if opt.conv3d_via_conv2d {
                array::eval(&[&h])?;
            }
        }
        framewise_norm_silu_causal_conv(&self.conv_norm_out, &mut self.conv_out, &h, opt)
    }

    /// Unscales latents by `z / scaling_factor + shifting_factor` (in FP32 precision,
    /// preserving the activation dtype) and decodes to `NDHWC` RGB `[-1, 1]`.
    pub fn decode_latent(
        &mut self,
        z: &MlxArray,
        scaling_factor: f32,
        shifting_factor: f32,
    ) -> Result<MlxArray, VaeError> {
        validate_decoder_input(z, self.latent_channels)?;
        let unscaled = apply_decode_unscale(z, scaling_factor, shifting_factor)?;
        self.forward_raw(&unscaled)
    }

    /// Decodes scaled 16-channel latents using [`VAE_SCALING_FACTOR`] (`0.9152`) and
    /// [`VAE_SHIFTING_FACTOR`] (`0.0`).
    pub fn forward(&mut self, z: &MlxArray) -> Result<MlxArray, VaeError> {
        self.decode_latent(z, VAE_SCALING_FACTOR, VAE_SHIFTING_FACTOR)
    }
}

/// RAII guard that enables streaming on [`Encoder3D`] and guarantees reset on drop
/// (including early error returns, cancellation, or unwinding).
struct EncoderStreamingGuard<'a> {
    encoder: &'a mut Encoder3D,
}

impl<'a> EncoderStreamingGuard<'a> {
    fn new(encoder: &'a mut Encoder3D) -> Self {
        encoder.set_streaming(true);
        Self { encoder }
    }
}

impl Drop for EncoderStreamingGuard<'_> {
    fn drop(&mut self) {
        self.encoder.set_streaming(false);
    }
}

/// RAII guard that enables streaming on [`Decoder3D`] and guarantees reset on drop
/// (including early error returns, cancellation, or unwinding).
struct DecoderStreamingGuard<'a> {
    decoder: &'a mut Decoder3D,
}

impl<'a> DecoderStreamingGuard<'a> {
    fn new(decoder: &'a mut Decoder3D) -> Self {
        decoder.set_streaming(true);
        Self { decoder }
    }
}

impl Drop for DecoderStreamingGuard<'_> {
    fn drop(&mut self) {
        self.decoder.set_streaming(false);
    }
}

/// Disjoint mutable encoding session returned by [`VideoAutoencoder3D::start_streaming_sessions`].
///
/// Enables rolling encode -> diffusion -> blend -> decode pipelines in `O(chunk_size)` memory.
/// Resets all encoder streaming caches and sets `streaming = false` when dropped.
#[derive(Debug)]
pub struct VaeEncodeSession<'a> {
    encoder: &'a mut Encoder3D,
    scaling_factor: f32,
    shifting_factor: f32,
}

impl<'a> VaeEncodeSession<'a> {
    /// Validates and encodes one `NDHWC` RGB slice `[B, T_rgb_slice, H, W, 3]` into scaled
    /// latents `[B, T_lat_slice, Z_H, Z_W, 16]`, evaluating and clearing Metal cache.
    pub fn encode_slice(&mut self, chunk_ndhwc: &MlxArray) -> Result<MlxArray, VaeError> {
        validate_encoder_input(chunk_ndhwc)?;
        let out =
            self.encoder
                .encode_latent(chunk_ndhwc, self.scaling_factor, self.shifting_factor)?;
        array::eval(&[&out])?;
        safe_clear_cache()?;
        Ok(out)
    }
}

impl Drop for VaeEncodeSession<'_> {
    fn drop(&mut self) {
        self.encoder.set_streaming(false);
        let _ = safe_clear_cache();
    }
}

/// Disjoint mutable decoding session returned by [`VideoAutoencoder3D::start_streaming_sessions`].
///
/// Enables rolling encode -> diffusion -> blend -> decode pipelines in `O(chunk_size)` memory.
/// Resets all decoder streaming caches and sets `streaming = false` when dropped.
#[derive(Debug)]
pub struct VaeDecodeSession<'a> {
    decoder: &'a mut Decoder3D,
    scaling_factor: f32,
    shifting_factor: f32,
}

impl<'a> VaeDecodeSession<'a> {
    /// Validates and decodes one scaled latent slice `[B, T_lat_slice, Z_H, Z_W, 16]` into
    /// `NDHWC` RGB `[B, T_rgb_slice, H, W, 3]` in `[-1, 1]`, evaluating and clearing Metal cache.
    pub fn decode_slice(&mut self, z_chunk_ndhwc: &MlxArray) -> Result<MlxArray, VaeError> {
        validate_decoder_input(z_chunk_ndhwc, self.decoder.latent_channels)?;
        let out =
            self.decoder
                .decode_latent(z_chunk_ndhwc, self.scaling_factor, self.shifting_factor)?;
        array::eval(&[&out])?;
        safe_clear_cache()?;
        Ok(out)
    }
}

impl Drop for VaeDecodeSession<'_> {
    fn drop(&mut self) {
        self.decoder.set_streaming(false);
        let _ = safe_clear_cache();
    }
}

/// Complete 3D Causal Video Autoencoder pairing optional [`Encoder3D`] and [`Decoder3D`]
/// with `5+4n` streaming encode, 2 GiB-guarded streaming decode, RAII cache cleanup, and
/// lazy decoder variant hot-swapping (`default` / `m05` / `m10`).
#[derive(Debug)]
pub struct VideoAutoencoder3D {
    encoder: Option<Encoder3D>,
    decoder: Option<Decoder3D>,
    pub scaling_factor: f32,
    pub shifting_factor: f32,
    opt_flags: VaeOptFlags,
    use_metal_kernels: bool,
}

impl VideoAutoencoder3D {
    /// Creates a `VideoAutoencoder3D` with default SLP26 scaling (`0.9152`) and shifting (`0.0`).
    pub fn new(encoder: Option<Encoder3D>, decoder: Option<Decoder3D>) -> Self {
        Self::with_factors(encoder, decoder, VAE_SCALING_FACTOR, VAE_SHIFTING_FACTOR)
    }

    pub fn with_factors(
        encoder: Option<Encoder3D>,
        decoder: Option<Decoder3D>,
        scaling_factor: f32,
        shifting_factor: f32,
    ) -> Self {
        Self {
            encoder,
            decoder,
            scaling_factor,
            shifting_factor,
            opt_flags: VaeOptFlags::default(),
            use_metal_kernels: false,
        }
    }

    /// Loads both `vae_encoder_bf16.safetensors` and the requested decoder variant from `model_dir`.
    pub fn load(model_dir: &Path, decoder_name: Option<&str>) -> Result<Self, VaeError> {
        let enc_path = model_dir.join(DEFAULT_ENCODER_FILENAME);
        let dec_filename =
            normalize_decoder_filename(decoder_name.unwrap_or(DEFAULT_DECODER_FILENAME))?;
        let dec_path = model_dir.join(&dec_filename);
        Self::load_paths(&enc_path, &dec_path)
    }

    /// Loads encoder and decoder from explicit `.safetensors` file paths.
    pub fn load_paths(encoder_path: &Path, decoder_path: &Path) -> Result<Self, VaeError> {
        let encoder = Encoder3D::load(encoder_path)?;
        let decoder = Decoder3D::load(decoder_path)?;
        Ok(Self::new(Some(encoder), Some(decoder)))
    }

    pub fn encoder(&self) -> Option<&Encoder3D> {
        self.encoder.as_ref()
    }

    pub fn encoder_mut(&mut self) -> Option<&mut Encoder3D> {
        self.encoder.as_mut()
    }

    pub fn decoder(&self) -> Option<&Decoder3D> {
        self.decoder.as_ref()
    }

    pub fn decoder_mut(&mut self) -> Option<&mut Decoder3D> {
        self.decoder.as_mut()
    }

    pub fn loaded_decoder_filename(&self) -> Option<&str> {
        self.decoder.as_ref().map(Decoder3D::loaded_filename)
    }

    pub fn opt_flags(&self) -> VaeOptFlags {
        self.opt_flags
    }

    pub fn set_opt_flags(&mut self, flags: VaeOptFlags) {
        self.opt_flags = flags;
        self.use_metal_kernels = flags.fused_groupnorm_silu_pad || flags.fused_upsample_shuffle_pad;
        if let Some(enc) = &mut self.encoder {
            enc.set_opt_flags(flags);
        }
        if let Some(dec) = &mut self.decoder {
            dec.set_opt_flags(flags);
        }
    }

    /// Configures separate optimization flags for the 3D VAE encoder and decoder.
    ///
    /// Splitting encoder vs. decoder flags allows keeping `Encoder3D` on bit-exact native
    /// `conv3d` (so 0 ULP enters NaDiT's `CFG = 7.5` diffusion loop) while enabling
    /// `conv3d_via_conv2d` in `Decoder3D` as a near-lossless Tier 2 memory/speed optimization
    /// (`~41.4-42.3 dB / 0.9876`, `-21 GiB` peak Metal memory at 720p; Tier 1 lossless baseline
    /// keeps it off by default behind `RUMLX_RESTORE_T1_DEC_CONV2D=1`).
    pub fn set_encoder_decoder_opt_flags(
        &mut self,
        enc_flags: VaeOptFlags,
        dec_flags: VaeOptFlags,
    ) {
        self.opt_flags = dec_flags;
        self.use_metal_kernels =
            dec_flags.fused_groupnorm_silu_pad || dec_flags.fused_upsample_shuffle_pad;
        if let Some(enc) = &mut self.encoder {
            enc.set_opt_flags(enc_flags);
        }
        if let Some(dec) = &mut self.decoder {
            dec.set_opt_flags(dec_flags);
        }
    }

    /// Returns whether Tier 1 (`T1-5`) fused `NDHWC` Metal VAE kernels are enabled.
    pub fn use_metal_kernels(&self) -> bool {
        self.use_metal_kernels
    }

    /// Enables or disables Tier 1 (`T1-5`) fused `NDHWC` Metal VAE kernels
    /// (`GroupNorm+SiLU`, `Upsample3D` shuffle, and `RGB24` + finite flag conversion).
    pub fn set_use_metal_kernels(&mut self, enabled: bool) {
        self.use_metal_kernels = enabled;
        let flags = VaeOptFlags {
            fused_groupnorm_silu_pad: enabled,
            fused_upsample_shuffle_pad: enabled,
            conv3d_via_conv2d: self.opt_flags.conv3d_via_conv2d,
        };
        self.opt_flags = flags;
        if let Some(enc) = &mut self.encoder {
            enc.set_opt_flags(flags);
        }
        if let Some(dec) = &mut self.decoder {
            dec.set_opt_flags(flags);
        }
    }

    /// Converts a decoded `NDHWC` RGB chunk to packed `rgb24` bytes and an `all_finite` flag,
    /// dispatching through [`crate::kernels::ndhwc_to_rgb24_finite_bf16`] when
    /// `self.use_metal_kernels` is enabled.
    pub fn ndhwc_to_rgb24_bytes(&self, x: &MlxArray) -> Result<(Vec<u8>, bool), VaeError> {
        ndhwc_to_rgb24_opt(x, self.use_metal_kernels)
    }

    /// Non-streaming single-pass encode of `[B, T, H, W, 3]` into scaled `[B, T_lat, H/8, W/8, 16]`.
    pub fn encode(&mut self, x: &MlxArray) -> Result<MlxArray, VaeError> {
        let scaling = self.scaling_factor;
        let shifting = self.shifting_factor;
        let encoder = self.encoder.as_mut().ok_or(VaeError::EncoderNotLoaded)?;
        encoder.set_streaming(false);
        encoder.encode_latent(x, scaling, shifting)
    }

    /// Non-streaming single-pass decode of scaled `[B, T_lat, Z_H, Z_W, 16]` into `[B, T, H, W, 3]`.
    pub fn decode(&mut self, z: &MlxArray) -> Result<MlxArray, VaeError> {
        let scaling = self.scaling_factor;
        let shifting = self.shifting_factor;
        let decoder = self.decoder.as_mut().ok_or(VaeError::DecoderNotLoaded)?;
        decoder.set_streaming(false);
        decoder.decode_latent(z, scaling, shifting)
    }

    /// Hot-swaps the loaded [`Decoder3D`] to `decoder_name` (`"default"`, `"m05"`, `"m10"`, or
    /// safe `.safetensors` filename) under `model_dir`.
    ///
    /// If the requested variant is already resident from the same path, this is a no-op.
    /// Otherwise validates the target file exists, drops the previous 288 MB decoder and invokes
    /// [`safe_clear_cache`] BEFORE loading the replacement so resident memory never doubles.
    pub fn ensure_decoder_variant(
        &mut self,
        model_dir: &Path,
        decoder_name: &str,
    ) -> Result<(), VaeError> {
        let normalized = normalize_decoder_filename(decoder_name)?;
        let target_path = model_dir.join(&normalized);

        if let Some(dec) = &self.decoder
            && dec.loaded_filename() == normalized
            && dec.loaded_path() == target_path
        {
            return Ok(());
        }

        if !target_path.is_file() {
            return Err(VaeError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "requested VAE decoder variant not found: {}",
                    target_path.display()
                ),
            )));
        }

        if self.decoder.take().is_some() {
            safe_clear_cache()?;
        }

        let mut new_decoder = Decoder3D::load(&target_path)?;
        new_decoder.set_opt_flags(self.opt_flags);
        self.decoder = Some(new_decoder);
        Ok(())
    }

    /// Starts disjoint rolling streaming sessions for encoder and decoder simultaneously so
    /// callers can stream encode -> diffusion -> blend -> decode in `O(chunk_size)` memory.
    ///
    /// Both sessions reset all internal streaming caches and set `streaming = false` on drop.
    pub fn start_streaming_sessions(
        &mut self,
        encode_streaming: bool,
        decode_streaming: bool,
    ) -> Result<(VaeEncodeSession<'_>, VaeDecodeSession<'_>), VaeError> {
        let scaling = self.scaling_factor;
        let shifting = self.shifting_factor;
        let encoder = self.encoder.as_mut().ok_or(VaeError::EncoderNotLoaded)?;
        let decoder = self.decoder.as_mut().ok_or(VaeError::DecoderNotLoaded)?;
        encoder.set_streaming(encode_streaming);
        decoder.set_streaming(decode_streaming);
        Ok((
            VaeEncodeSession {
                encoder,
                scaling_factor: scaling,
                shifting_factor: shifting,
            },
            VaeDecodeSession {
                decoder,
                scaling_factor: scaling,
                shifting_factor: shifting,
            },
        ))
    }

    /// Builds a tiny deterministic in-memory BF16 [`VideoAutoencoder3D`] with the exact SLP26
    /// 3-spatial / 2-temporal causal topology (`enc = [4, 4, 8, 8]`, `dec = [8, 8, 4, 4]`,
    /// 16-channel latents, 3-channel RGB) for fast unit tests without checkpoint files.
    #[doc(hidden)]
    pub fn new_synthetic_tiny() -> Result<Self, VaeError> {
        struct TinyBuilder(u64);

        impl TinyBuilder {
            fn bf16(&mut self, shape: &[i32], scale: f32) -> Result<MlxArray, VaeError> {
                let len: usize = shape.iter().map(|&d| d as usize).product();
                let mut vals = Vec::with_capacity(len);
                for _ in 0..len {
                    self.0 = self
                        .0
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((self.0 >> 33) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0;
                    vals.push(u * scale);
                }
                Ok(MlxArray::from_slice_f32(&vals, shape)?.astype(Dtype::BFloat16)?)
            }

            fn gn(&mut self, ch: usize) -> Result<GroupNorm3D, VaeError> {
                let w = MlxArray::ones(&[ch as i32], Dtype::BFloat16)?;
                let b = self.bf16(&[ch as i32], 0.05)?;
                GroupNorm3D::new(w, b, 2, GROUP_NORM_EPS)
            }

            fn conv(
                &mut self,
                c_out: usize,
                c_in: usize,
                k: (i32, i32, i32),
                stride: (i32, i32, i32),
                spatial_same: bool,
            ) -> Result<InflatedCausalConv3d, VaeError> {
                let w = self.bf16(&[c_out as i32, k.0, k.1, k.2, c_in as i32], 0.08)?;
                let b = self.bf16(&[c_out as i32], 0.02)?;
                InflatedCausalConv3d::from_ndhwc_weights(
                    w,
                    Some(b),
                    stride,
                    (1, 1, 1),
                    1,
                    spatial_same,
                )
            }

            fn resnet(&mut self, c_in: usize, c_out: usize) -> Result<ResnetBlock3D, VaeError> {
                let norm1 = self.gn(c_in)?;
                let conv1 = self.conv(c_out, c_in, (3, 3, 3), (1, 1, 1), true)?;
                let norm2 = self.gn(c_out)?;
                let conv2 = self.conv(c_out, c_out, (3, 3, 3), (1, 1, 1), true)?;
                let conv_shortcut = if c_in != c_out {
                    let sw = self.bf16(&[c_out as i32, c_in as i32], 0.08)?;
                    let sb = self.bf16(&[c_out as i32], 0.02)?;
                    Some(PointwiseConv3d::from_weight(sw, Some(sb))?)
                } else {
                    None
                };
                Ok(ResnetBlock3D::new(
                    norm1,
                    conv1,
                    norm2,
                    conv2,
                    conv_shortcut,
                ))
            }

            fn mid(&mut self, ch: usize) -> Result<UNetMidBlock3D, VaeError> {
                let r0 = self.resnet(ch, ch)?;
                let gn = self.gn(ch)?;
                let to_q = Linear::from_weights(
                    self.bf16(&[ch as i32, ch as i32], 0.08)?,
                    Some(self.bf16(&[ch as i32], 0.02)?),
                );
                let to_k = Linear::from_weights(
                    self.bf16(&[ch as i32, ch as i32], 0.08)?,
                    Some(self.bf16(&[ch as i32], 0.02)?),
                );
                let to_v = Linear::from_weights(
                    self.bf16(&[ch as i32, ch as i32], 0.08)?,
                    Some(self.bf16(&[ch as i32], 0.02)?),
                );
                let to_out = Linear::from_weights(
                    self.bf16(&[ch as i32, ch as i32], 0.08)?,
                    Some(self.bf16(&[ch as i32], 0.02)?),
                );
                let attn = SelfAttention3D::new(gn, to_q, to_k, to_v, to_out)?;
                let r1 = self.resnet(ch, ch)?;
                Ok(UNetMidBlock3D::new(r0, attn, r1))
            }
        }

        let mut b = TinyBuilder(0x51A7_BEEF_CAFE_1234_u64);

        // Tiny Encoder: [4, 4, 8, 8], 3 spatial downsamples (2 temporal), 3 -> 32 (16 mean).
        let enc_ch = [4usize, 4, 8, 8];
        let enc_conv_in = b.conv(enc_ch[0], 3, (3, 3, 3), (1, 1, 1), true)?;
        let mut down_blocks = Vec::with_capacity(enc_ch.len());
        for (i, &c_out) in enc_ch.iter().enumerate() {
            let c_in = if i == 0 { c_out } else { enc_ch[i - 1] };
            let r0 = b.resnet(c_in, c_out)?;
            let r1 = b.resnet(c_out, c_out)?;
            let downsampler = if i < 3 {
                let temporal = i > 0;
                let (k, stride) = if temporal {
                    ((3, 3, 3), (2, 2, 2))
                } else {
                    ((1, 3, 3), (1, 2, 2))
                };
                let conv = b.conv(c_out, c_out, k, stride, false)?;
                Some(Downsample3D::new(conv, temporal)?)
            } else {
                None
            };
            down_blocks.push(DownBlock3D {
                resnets: [r0, r1],
                downsampler,
            });
        }
        let enc_mid = b.mid(8)?;
        let enc_norm_out = b.gn(8)?;
        let enc_conv_out = b.conv(VAE_LATENT_CHANNELS * 2, 8, (3, 3, 3), (1, 1, 1), true)?;
        let encoder = Encoder3D {
            conv_in: enc_conv_in,
            down_blocks,
            mid_block: enc_mid,
            conv_norm_out: enc_norm_out,
            conv_out: enc_conv_out,
            latent_channels: VAE_LATENT_CHANNELS,
            opt_flags: VaeOptFlags::default(),
            loaded_path: PathBuf::from("<synthetic-encoder>"),
        };

        // Tiny Decoder: [8, 8, 4, 4], 3 spatial upsamples (2 temporal), 16 -> 3.
        let dec_ch = [8usize, 8, 4, 4];
        let dec_conv_in = b.conv(8, VAE_LATENT_CHANNELS, (3, 3, 3), (1, 1, 1), true)?;
        let dec_mid = b.mid(8)?;
        let mut up_blocks = Vec::with_capacity(dec_ch.len());
        for (i, &c_out) in dec_ch.iter().enumerate() {
            let c_in = if i == 0 { 8 } else { dec_ch[i - 1] };
            let r0 = b.resnet(c_in, c_out)?;
            let r1 = b.resnet(c_out, c_out)?;
            let r2 = b.resnet(c_out, c_out)?;
            let upsampler = if i < 3 {
                let temporal = i < 2;
                let factor = if temporal { 8 } else { 4 };
                let up_w = b.bf16(&[(c_out * factor) as i32, c_out as i32], 0.08)?;
                let up_b = b.bf16(&[(c_out * factor) as i32], 0.02)?;
                let upscale_conv = PointwiseConv3d::from_weight(up_w, Some(up_b))?;
                let conv = b.conv(c_out, c_out, (3, 3, 3), (1, 1, 1), true)?;
                Some(Upsample3D::new(upscale_conv, conv, temporal)?)
            } else {
                None
            };
            up_blocks.push(UpBlock3D {
                resnets: [r0, r1, r2],
                upsampler,
            });
        }
        let dec_norm_out = b.gn(4)?;
        let dec_conv_out = b.conv(3, 4, (3, 3, 3), (1, 1, 1), true)?;
        let decoder = Decoder3D {
            conv_in: dec_conv_in,
            mid_block: dec_mid,
            up_blocks,
            conv_norm_out: dec_norm_out,
            conv_out: dec_conv_out,
            latent_channels: VAE_LATENT_CHANNELS,
            opt_flags: VaeOptFlags::default(),
            loaded_filename: DEFAULT_DECODER_FILENAME.to_string(),
            loaded_path: PathBuf::from("<synthetic-decoder>"),
        };

        Ok(Self::new(Some(encoder), Some(decoder)))
    }

    /// Encodes `total_frames` in `5 + 4n` causal streaming slices (`first_chunk = split_size + 1`,
    /// followed by chunks of `split_size`), evaluating and clearing Metal cache after every slice.
    ///
    /// `slice_loader(start, end)` must return an `NDHWC` `[1, end - start, H, W, 3]` tensor
    /// (typically `BFloat16` normalized to `[-1, 1]`). Returns `[1, T_lat, H/8, W/8, 16]` scaled
    /// by `self.scaling_factor`.
    pub fn encode_sliced<F>(
        &mut self,
        total_frames: usize,
        split_size: usize,
        slice_loader: F,
    ) -> Result<MlxArray, VaeError>
    where
        F: FnMut(usize, usize) -> Result<MlxArray, VaeError>,
    {
        self.encode_sliced_with_progress(total_frames, split_size, slice_loader, |_, _| {})
    }

    /// Like [`Self::encode_sliced`], reporting `(completed_slices, total_slices)` after each slice.
    pub fn encode_sliced_with_progress<F, P>(
        &mut self,
        total_frames: usize,
        split_size: usize,
        mut slice_loader: F,
        mut on_progress: P,
    ) -> Result<MlxArray, VaeError>
    where
        F: FnMut(usize, usize) -> Result<MlxArray, VaeError>,
        P: FnMut(usize, usize),
    {
        if total_frames == 0 {
            return Err(VaeError::InvalidInput(
                "encode_sliced requires total_frames > 0".into(),
            ));
        }
        if split_size < 4 || !split_size.is_multiple_of(4) {
            return Err(VaeError::InvalidInput(format!(
                "encode_sliced requires split_size >= 4 and a multiple of 4, got {split_size}"
            )));
        }

        let expected_lat_frames = 1 + (total_frames - 1) / 4;
        let scaling = self.scaling_factor;
        let shifting = self.shifting_factor;
        let encoder = self.encoder.as_mut().ok_or(VaeError::EncoderNotLoaded)?;

        let first_chunk = split_size + 1;
        if total_frames <= first_chunk {
            encoder.set_streaming(false);
            let chunk = slice_loader(0, total_frames)?;
            validate_encoder_chunk(&chunk, total_frames)?;
            let out = encoder.encode_latent(&chunk, scaling, shifting)?;
            drop(chunk);
            array::eval(&[&out])?;
            safe_clear_cache()?;
            let actual_lat_frames = out.dim(1) as usize;
            if actual_lat_frames != expected_lat_frames {
                return Err(VaeError::InvalidInput(format!(
                    "encode_sliced latent frame count mismatch: got {actual_lat_frames}, expected {expected_lat_frames} for total_frames={total_frames}"
                )));
            }
            on_progress(1, 1);
            return Ok(out);
        }

        let total_slices = 1 + (total_frames - first_chunk).div_ceil(split_size);
        let mut outputs: Vec<MlxArray> = Vec::with_capacity(total_slices);
        let mut done = 0usize;

        {
            let guard = EncoderStreamingGuard::new(encoder);
            let mut start = 0usize;
            let mut end = total_frames.min(first_chunk);
            while start < total_frames {
                let expected_t = end - start;
                let chunk = slice_loader(start, end)?;
                validate_encoder_chunk(&chunk, expected_t)?;
                let out = guard.encoder.encode_latent(&chunk, scaling, shifting)?;
                drop(chunk);
                array::eval(&[&out])?;
                safe_clear_cache()?;
                outputs.push(out);
                done += 1;
                on_progress(done, total_slices);
                start = end;
                end = total_frames.min(start + split_size);
            }
            // `guard` drops here, resetting all streaming caches before final concat.
        }
        safe_clear_cache()?;

        let refs: Vec<&MlxArray> = outputs.iter().collect();
        let concatenated = ops::concatenate(&refs, 1)?;
        array::eval(&[&concatenated])?;
        let actual_lat_frames = concatenated.dim(1) as usize;
        if actual_lat_frames != expected_lat_frames {
            return Err(VaeError::InvalidInput(format!(
                "encode_sliced latent frame count mismatch: got {actual_lat_frames}, expected {expected_lat_frames} for total_frames={total_frames}"
            )));
        }
        Ok(concatenated)
    }

    /// Decodes scaled latents `z` (`[B, T_lat, Z_H, Z_W, 16]`) in causal streaming chunks using
    /// [`effective_decode_latent_step`] (`first_step = latent_step + 1` then `latent_step`),
    /// emitting each evaluated `NDHWC` RGB chunk (`[-1, 1]`) to `on_chunk_rgb` and clearing Metal
    /// cache per slice.
    pub fn decode_sliced<F>(
        &mut self,
        z: &MlxArray,
        split_size: usize,
        allow_step2: bool,
        on_chunk_rgb: F,
    ) -> Result<(), VaeError>
    where
        F: FnMut(MlxArray) -> Result<(), VaeError>,
    {
        self.decode_sliced_with_progress(z, split_size, allow_step2, on_chunk_rgb, |_, _| {})
    }

    /// Like [`Self::decode_sliced`], reporting `(completed_slices, total_slices)` after each slice.
    pub fn decode_sliced_with_progress<F, P>(
        &mut self,
        z: &MlxArray,
        split_size: usize,
        allow_step2: bool,
        on_chunk_rgb: F,
        on_progress: P,
    ) -> Result<(), VaeError>
    where
        F: FnMut(MlxArray) -> Result<(), VaeError>,
        P: FnMut(usize, usize),
    {
        let decode_latent_step = if allow_step2 { Some(2) } else { None };
        self.decode_sliced_with_step_and_progress(
            z,
            split_size,
            decode_latent_step,
            on_chunk_rgb,
            on_progress,
        )
    }

    /// Decodes scaled latents `z` (`[B, T_lat, Z_H, Z_W, 16]`) with an explicit optional
    /// `decode_latent_step` (`T1-2`: `Some(2)` enables step=2 when within the 2 GiB activation
    /// guard; `Some(1)` forces step=1; `None` uses the conservative baseline step).
    pub fn decode_sliced_with_step<F>(
        &mut self,
        z: &MlxArray,
        split_size: usize,
        decode_latent_step: Option<usize>,
        on_chunk_rgb: F,
    ) -> Result<(), VaeError>
    where
        F: FnMut(MlxArray) -> Result<(), VaeError>,
    {
        self.decode_sliced_with_step_and_progress(
            z,
            split_size,
            decode_latent_step,
            on_chunk_rgb,
            |_, _| {},
        )
    }

    /// Like [`Self::decode_sliced_with_step`], reporting `(completed_slices, total_slices)` after
    /// each slice, with per-slice `eval` and [`safe_clear_cache`].
    pub fn decode_sliced_with_step_and_progress<F, P>(
        &mut self,
        z: &MlxArray,
        split_size: usize,
        decode_latent_step: Option<usize>,
        mut on_chunk_rgb: F,
        mut on_progress: P,
    ) -> Result<(), VaeError>
    where
        F: FnMut(MlxArray) -> Result<(), VaeError>,
        P: FnMut(usize, usize),
    {
        if split_size < 4 || !split_size.is_multiple_of(4) {
            return Err(VaeError::InvalidInput(format!(
                "decode_sliced requires split_size >= 4 and a multiple of 4, got {split_size}"
            )));
        }
        validate_decoder_input(z, VAE_LATENT_CHANNELS)?;

        let shape = z.shape();
        let z_t = shape[1] as usize;
        let z_h = shape[2] as usize;
        let z_w = shape[3] as usize;
        let (latent_step, first_step) = match decode_latent_step {
            None => effective_decode_latent_step(split_size, z_h, z_w, false),
            Some(0) => {
                return Err(VaeError::InvalidInput(
                    "decode_latent_step must be >= 1".into(),
                ));
            }
            Some(1) => (1, 2),
            Some(_) => effective_decode_latent_step(split_size, z_h, z_w, true),
        };

        let scaling = self.scaling_factor;
        let shifting = self.shifting_factor;
        let decoder = self.decoder.as_mut().ok_or(VaeError::DecoderNotLoaded)?;

        if z_t <= first_step {
            decoder.set_streaming(false);
            let out = decoder.decode_latent(z, scaling, shifting)?;
            array::eval(&[&out])?;
            on_chunk_rgb(out)?;
            safe_clear_cache()?;
            on_progress(1, 1);
            return Ok(());
        }

        let total_slices = 1 + (z_t - first_step).div_ceil(latent_step);
        let mut done = 0usize;

        {
            let guard = DecoderStreamingGuard::new(decoder);
            let mut start = 0usize;
            let mut end = z_t.min(first_step);
            while start < z_t {
                let z_chunk = z.slice_axis(1, start as i32, end as i32)?;
                let out = guard.decoder.decode_latent(&z_chunk, scaling, shifting)?;
                drop(z_chunk);
                array::eval(&[&out])?;
                on_chunk_rgb(out)?;
                safe_clear_cache()?;
                done += 1;
                on_progress(done, total_slices);
                start = end;
                end = z_t.min(start + latent_step);
            }
            // `guard` drops here, clearing all conv caches and Upsample3D `stream_started` flags.
        }
        safe_clear_cache()?;
        Ok(())
    }
}

/// Converts packed `rgb24` bytes (`[frames, height, width, 3]`) into an `NDHWC` `BFloat16`
/// [`MlxArray`] of shape `[1, frames, height, width, 3]` normalized to `[-1.0, 1.0]`
/// (`rgb_u8 / 127.5 - 1.0`, matching `videomod_mac_slp26.py:2652-2656`).
pub fn rgb24_to_ndhwc_bf16(
    rgb: &[u8],
    frames: usize,
    height: usize,
    width: usize,
) -> Result<MlxArray, VaeError> {
    let expected = frames
        .checked_mul(height)
        .and_then(|v| v.checked_mul(width))
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| VaeError::InvalidInput("rgb24 byte length overflow".into()))?;
    if rgb.len() != expected {
        return Err(VaeError::InvalidInput(format!(
            "rgb24 byte length {} does not match {frames}x{height}x{width}x3 ({expected})",
            rgb.len()
        )));
    }
    let u8_arr = MlxArray::from_slice_u8(rgb, &[1, frames as i32, height as i32, width as i32, 3])?;
    let f32_arr = u8_arr.astype(Dtype::Float32)?;
    let denom = MlxArray::from_f32(127.5);
    let one = MlxArray::from_f32(1.0);
    let norm = f32_arr.div(&denom)?.sub(&one)?;
    Ok(norm.astype(Dtype::BFloat16)?)
}

/// Converts a decoded `NDHWC` RGB tensor `[1, T, H, W, 3]` in `[-1, 1]` to packed `rgb24`
/// `Vec<u8>` (`clamp(-1, 1) -> (x + 1) * 127.5 -> round -> u8`) along with an `all_finite` flag
/// checked BEFORE clamping (matching `videomod_mac_slp26.py:3028-3044`).
pub fn ndhwc_to_rgb24(x: &MlxArray) -> Result<(Vec<u8>, bool), VaeError> {
    if x.ndim() != 5 || x.dim(4) != 3 {
        return Err(VaeError::InvalidInput(format!(
            "ndhwc_to_rgb24 expects 5D NDHWC [B, T, H, W, 3], got shape {:?}",
            x.shape()
        )));
    }
    let finite_flag = ops::all(&ops::isfinite(x)?, false)?;
    let x_f32 = if x.dtype() == Dtype::Float32 {
        x.clone()
    } else {
        x.astype(Dtype::Float32)?
    };
    let neg_one = MlxArray::from_f32(-1.0);
    let pos_one = MlxArray::from_f32(1.0);
    let scale = MlxArray::from_f32(127.5);
    let zero = MlxArray::from_f32(0.0);
    let max_u8 = MlxArray::from_f32(255.0);

    let clamped = ops::clip(&x_f32, Some(&neg_one), Some(&pos_one))?;
    let scaled = clamped.add(&pos_one)?.mul(&scale)?;
    let rounded = ops::round(&scaled, 0)?;
    let byte_f32 = ops::clip(&rounded, Some(&zero), Some(&max_u8))?;
    let bytes_arr = byte_f32.astype(Dtype::UInt8)?;

    array::eval(&[&finite_flag, &bytes_arr])?;
    let all_finite = finite_flag.item_bool()?;
    let bytes = bytes_arr.to_vec_u8()?;
    Ok((bytes, all_finite))
}

/// Like [`ndhwc_to_rgb24`], optionally dispatching through the fused `T1-5` Metal kernel
/// [`crate::kernels::ndhwc_to_rgb24_finite_bf16`] when `use_metal_kernels` is `true` and
/// `x.dtype() == Dtype::BFloat16`.
pub fn ndhwc_to_rgb24_opt(
    x: &MlxArray,
    use_metal_kernels: bool,
) -> Result<(Vec<u8>, bool), VaeError> {
    if use_metal_kernels && x.dtype() == Dtype::BFloat16 {
        if x.ndim() != 5 || x.dim(4) != 3 {
            return Err(VaeError::InvalidInput(format!(
                "ndhwc_to_rgb24_opt expects 5D NDHWC [B, T, H, W, 3], got shape {:?}",
                x.shape()
            )));
        }
        let (bytes_arr, non_finite_flag) = crate::kernels::ndhwc_to_rgb24_finite_bf16(x)?;
        array::eval(&[&bytes_arr, &non_finite_flag])?;
        let all_finite = !non_finite_flag.item_bool()?;
        let bytes = bytes_arr.to_vec_u8()?;
        return Ok((bytes, all_finite));
    }
    ndhwc_to_rgb24(x)
}

fn apply_encode_scale(
    mean: &MlxArray,
    scaling_factor: f32,
    shifting_factor: f32,
) -> Result<MlxArray, VaeError> {
    let dt = mean.dtype();
    let needs_shift = shifting_factor != 0.0;
    let needs_scale = (scaling_factor - 1.0).abs() > f32::EPSILON;
    if !needs_shift && !needs_scale {
        return Ok(mean.clone());
    }
    let mut val = if dt == Dtype::Float32 {
        mean.clone()
    } else {
        mean.astype(Dtype::Float32)?
    };
    if needs_shift {
        val = val.sub(&MlxArray::from_f32(shifting_factor))?;
    }
    if needs_scale {
        val = val.mul(&MlxArray::from_f32(scaling_factor))?;
    }
    if dt == Dtype::Float32 {
        Ok(val)
    } else {
        Ok(val.astype(dt)?)
    }
}

fn apply_decode_unscale(
    z: &MlxArray,
    scaling_factor: f32,
    shifting_factor: f32,
) -> Result<MlxArray, VaeError> {
    if scaling_factor == 0.0 || !scaling_factor.is_finite() {
        return Err(VaeError::InvalidInput(format!(
            "invalid VAE scaling_factor: {scaling_factor}"
        )));
    }
    let dt = z.dtype();
    let needs_scale = (scaling_factor - 1.0).abs() > f32::EPSILON;
    let needs_shift = shifting_factor != 0.0;
    if !needs_scale && !needs_shift {
        return Ok(z.clone());
    }
    let mut val = if dt == Dtype::Float32 {
        z.clone()
    } else {
        z.astype(Dtype::Float32)?
    };
    if needs_scale {
        val = val.div(&MlxArray::from_f32(scaling_factor))?;
    }
    if needs_shift {
        val = val.add(&MlxArray::from_f32(shifting_factor))?;
    }
    if dt == Dtype::Float32 {
        Ok(val)
    } else {
        Ok(val.astype(dt)?)
    }
}

fn validate_encoder_input(x: &MlxArray) -> Result<(), VaeError> {
    if x.ndim() != 5 {
        return Err(VaeError::InvalidInput(format!(
            "Encoder3D expects 5D NDHWC [B, T, H, W, 3], got shape {:?}",
            x.shape()
        )));
    }
    let shape = x.shape();
    if shape[0] <= 0 || shape[1] <= 0 || shape[2] < 8 || shape[3] < 8 || shape[4] != 3 {
        return Err(VaeError::InvalidInput(format!(
            "Encoder3D expects [B>0, T>0, H>=8, W>=8, C=3], got shape {shape:?}"
        )));
    }
    Ok(())
}

fn validate_encoder_chunk(chunk: &MlxArray, expected_t: usize) -> Result<(), VaeError> {
    validate_encoder_input(chunk)?;
    let actual_t = chunk.dim(1) as usize;
    if actual_t != expected_t {
        return Err(VaeError::InvalidInput(format!(
            "encode_sliced loader returned {actual_t} frames, expected {expected_t}"
        )));
    }
    Ok(())
}

fn validate_decoder_input(z: &MlxArray, latent_channels: usize) -> Result<(), VaeError> {
    if z.ndim() != 5 {
        return Err(VaeError::InvalidInput(format!(
            "Decoder3D expects 5D NDHWC [B, T_lat, Z_H, Z_W, {latent_channels}], got shape {:?}",
            z.shape()
        )));
    }
    let shape = z.shape();
    if shape[0] <= 0
        || shape[1] <= 0
        || shape[2] <= 0
        || shape[3] <= 0
        || shape[4] != latent_channels as i32
    {
        return Err(VaeError::InvalidInput(format!(
            "Decoder3D expects [B>0, T>0, H>0, W>0, C={latent_channels}], got shape {shape:?}"
        )));
    }
    Ok(())
}

fn checked_prod_i32(dims: &[i32], ctx: &str) -> Result<i32, VaeError> {
    let mut acc: i64 = 1;
    for &d in dims {
        if d < 0 {
            return Err(VaeError::InvalidInput(format!(
                "{ctx}: negative dimension {d}"
            )));
        }
        acc = acc
            .checked_mul(d as i64)
            .ok_or_else(|| VaeError::InvalidInput(format!("{ctx}: dimension product overflow")))?;
    }
    i32::try_from(acc)
        .map_err(|_| VaeError::InvalidInput(format!("{ctx}: product {acc} exceeds i32::MAX")))
}
