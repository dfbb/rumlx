//! Fish S1 Causal Descript Audio Codec (DAC) in pure Rust + MLX (native NLC layout).
//!
//! Aligned with `3rd/mlx-audio/mlx_audio/codec/models/fish_s1_dac/fish_s1_dac.py`:
//! - Sample rate: `44100 Hz`, `hop_length = 512`, `downsample_factor = (2, 2)` -> `frame_length = 2048` (~21.53 fps).
//! - Weight-normalized convolutions are folded once at load time (`g * v / ||v||`) and pre-transposed to MLX NLC layout.
//! - Runs natively in MLX NLC `[B, L, C]` end-to-end (eliminating ~60+ `swapaxes(1, 2)` transposes per chunk).
//! - `PointwiseConv1d` and `k=1` `ResidualUnit` convolutions execute via direct GEMM (`matmul`/`addmm`).
//! - All `Snake1d` activations run in a single Metal dispatch via [`rumlx_mlx::kernels::fused_snake1d`].
//! - All streaming state slices (`CausalConv1d::buffer`, `CausalConvTranspose1d::overlap`,
//!   `WindowLimitedTransformer::cache`) are materialized contiguously (`.contiguous()?`) and evaluated
//!   jointly with each decoded audio chunk so previous 64-frame activations are released immediately.

use std::path::Path;

use rumlx_mlx::kernels::{fused_snake1d, fused_swiglu};
use rumlx_mlx::nn::{LayerNorm, Linear, RmsNorm, RmsNormConfig};
use rumlx_mlx::{
    Dtype, MlxArray, MlxError, SafetensorsLoader, async_eval, eval, fast, ops, safe_clear_cache,
};

use crate::config::{DECODE_FRAMES, MAX_REF_AUDIO_SAMPLES, MAX_REF_AUDIO_SECS};
use crate::fused::{
    compiled_apply_rotary_emb, compiled_layer_scale_add, fused_residual_rmsnorm_preshifted,
};

/// Canonical Fish S1 DAC sample rate in Hz.
pub const FISH_S1_DAC_SAMPLE_RATE: u32 = 44_100;
/// Canonical Fish S1 DAC hop length (`2 * 4 * 8 * 8`).
pub const FISH_S1_DAC_HOP_LENGTH: usize = 512;
/// Canonical Fish S1 DAC samples per acoustic code frame (`512 * 4 = 2048`).
pub const FISH_S1_DAC_FRAME_LENGTH: usize = 2048;

/// Folds PyTorch weight norm `g * v / ||v||` along all axes except dim 0.
fn fold_weight_norm(weight_g: &MlxArray, weight_v: &MlxArray) -> Result<MlxArray, MlxError> {
    let norm = ops::sum_axes(&weight_v.square()?, &[1, 2], true)?.sqrt()?;
    let eps = MlxArray::from_f32(1e-12).astype(norm.dtype())?;
    let safe_norm = ops::maximum(&norm, &eps)?;
    weight_g.mul(weight_v)?.div(&safe_norm)
}

/// Loads a weight-normalized or plain Conv1d weight (in PyTorch `[out, in/g, k]` layout)
/// and optional bias from `loader`, folding weight norm and transposing to MLX `[out, k, in/g]`.
fn load_conv1d_folded(
    loader: &SafetensorsLoader,
    prefix: &str,
) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
    let (w_pt, bias) = load_pytorch_conv_weight_and_bias(loader, prefix)?;
    let w_mlx = w_pt.transpose_axes(&[0, 2, 1])?.contiguous()?;
    Ok((w_mlx, bias))
}

/// Loads a weight-normalized or plain ConvTranspose1d weight (in PyTorch `[in, out/g, k]` layout)
/// and optional bias from `loader`, folding weight norm and transposing to MLX `[out/g, k, in]`.
fn load_conv_transpose1d_folded(
    loader: &SafetensorsLoader,
    prefix: &str,
) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
    let (w_pt, bias) = load_pytorch_conv_weight_and_bias(loader, prefix)?;
    let w_mlx = w_pt.transpose_axes(&[1, 2, 0])?.contiguous()?;
    Ok((w_mlx, bias))
}

fn load_pytorch_conv_weight_and_bias(
    loader: &SafetensorsLoader,
    prefix: &str,
) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
    let candidates = [
        (
            format!("{prefix}.conv.parametrizations.weight.original0"),
            format!("{prefix}.conv.parametrizations.weight.original1"),
            format!("{prefix}.conv.bias"),
        ),
        (
            format!("{prefix}.parametrizations.weight.original0"),
            format!("{prefix}.parametrizations.weight.original1"),
            format!("{prefix}.bias"),
        ),
        (
            format!("{prefix}.weight_g"),
            format!("{prefix}.weight_v"),
            format!("{prefix}.bias"),
        ),
    ];

    for (g_key, v_key, b_key) in candidates {
        if loader.contains(&g_key) && loader.contains(&v_key) {
            let g = loader.load_tensor(&g_key)?;
            let v = loader.load_tensor(&v_key)?;
            let folded = fold_weight_norm(&g, &v)?;
            let bias = loader
                .load_tensor_opt(&b_key)?
                .or(loader.load_tensor_opt(&format!("{prefix}.bias"))?)
                .or(loader.load_tensor_opt(&format!("{prefix}.conv.bias"))?);
            return Ok((folded, bias));
        }
    }

    let plain_candidates = [
        (format!("{prefix}.conv.weight"), format!("{prefix}.conv.bias")),
        (format!("{prefix}.weight"), format!("{prefix}.bias")),
    ];
    for (w_key, b_key) in plain_candidates {
        if loader.contains(&w_key) {
            let w = loader.load_tensor(&w_key)?;
            let bias = loader.load_tensor_opt(&b_key)?;
            return Ok((w, bias));
        }
    }

    Err(MlxError::Safetensors(format!(
        "missing Fish S1 DAC convolution weights for prefix '{prefix}'"
    )))
}

fn get_extra_padding_for_conv1d(
    length: i32,
    kernel_size: i32,
    stride: i32,
    padding_total: i32,
) -> i32 {
    let n_frames = (length - kernel_size + padding_total) as f64 / (stride as f64) + 1.0;
    let ideal_length = (n_frames.ceil() as i32 - 1) * stride + (kernel_size - padding_total);
    (ideal_length - length).max(0)
}

/// Pointwise 1x1 weight-normalized convolution executed directly via GEMM (`matmul`/`addmm`)
/// in native NLC `[B, L, C]` layout (used in `VectorQuantize` `in_proj` / `out_proj`).
#[derive(Debug, Clone)]
struct PointwiseConv1d {
    /// Pre-folded and pre-transposed `[C_in, C_out]` contiguous weight for direct GEMM.
    weight_t: MlxArray,
    bias: Option<MlxArray>,
}

impl PointwiseConv1d {
    fn from_folded_conv_weight(
        weight_mlx: MlxArray, // [C_out, 1, C_in]
        bias: Option<MlxArray>,
    ) -> Result<Self, MlxError> {
        let out_c = weight_mlx.dim(0);
        let in_c = weight_mlx.dim(2);
        let weight_t = weight_mlx
            .reshape(&[out_c, in_c])?
            .transpose()?
            .contiguous()?;
        Ok(Self { weight_t, bias })
    }

    fn load(loader: &SafetensorsLoader, prefix: &str) -> Result<Self, MlxError> {
        let (weight_mlx, bias) = load_conv1d_folded(loader, prefix)?;
        Self::from_folded_conv_weight(weight_mlx, bias)
    }

    /// Native NLC `[B, L, C_in]` -> `[B, L, C_out]` via direct GEMM (zero transposes).
    fn forward(&self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let x_dtype = x_nlc.dtype();
        let wt = if self.weight_t.dtype() == x_dtype {
            self.weight_t.clone()
        } else {
            self.weight_t.astype(x_dtype)?
        };
        match &self.bias {
            Some(b) => {
                if b.dtype() == x_dtype {
                    ops::addmm(b, x_nlc, &wt, 1.0, 1.0)
                } else {
                    let b_cast = b.astype(x_dtype)?;
                    ops::addmm(&b_cast, x_nlc, &wt, 1.0, 1.0)
                }
            }
            None => x_nlc.matmul(&wt),
        }
    }

    fn collect_weights<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.weight_t);
        if let Some(b) = &self.bias {
            out.push(b);
        }
    }
}

/// Causal 1D convolution in native NLC `[B, L, C]` layout with pre-folded MLX weight,
/// `k=1` GEMM fast path, and contiguous streaming left-context buffer.
#[derive(Debug, Clone)]
struct CausalConv1d {
    weight_mlx: MlxArray, // [out, k, in/groups]
    /// Pre-transposed `[C_in, C_out]` GEMM weight when `k == 1 && stride == 1 && dilation == 1 && groups == 1`.
    weight_k1_t: Option<MlxArray>,
    bias: Option<MlxArray>,
    stride: i32,
    dilation: i32,
    groups: i32,
    eff_kernel: i32,
    padding: i32,
    /// Contiguous NLC `[B, padding, C]` streaming left-context state.
    buffer: Option<MlxArray>,
}

impl CausalConv1d {
    fn from_folded(
        weight_mlx: MlxArray,
        bias: Option<MlxArray>,
        kernel_size: i32,
        stride: i32,
        dilation: i32,
        groups: i32,
    ) -> Result<Self, MlxError> {
        let eff_kernel = (kernel_size - 1) * dilation + 1;
        let padding = eff_kernel - stride;
        let weight_k1_t = if kernel_size == 1 && stride == 1 && dilation == 1 && groups == 1 {
            let out_c = weight_mlx.dim(0);
            let in_c = weight_mlx.dim(2);
            Some(
                weight_mlx
                    .reshape(&[out_c, in_c])?
                    .transpose()?
                    .contiguous()?,
            )
        } else {
            None
        };
        Ok(Self {
            weight_mlx,
            weight_k1_t,
            bias,
            stride,
            dilation,
            groups,
            eff_kernel,
            padding,
            buffer: None,
        })
    }

    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        kernel_size: i32,
        stride: i32,
        dilation: i32,
        groups: i32,
    ) -> Result<Self, MlxError> {
        let (weight_mlx, bias) = load_conv1d_folded(loader, prefix)?;
        Self::from_folded(weight_mlx, bias, kernel_size, stride, dilation, groups)
    }

    fn run_conv(&self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let x_dtype = x_nlc.dtype();
        if let Some(wt) = &self.weight_k1_t {
            let wt_cast = if wt.dtype() == x_dtype {
                wt.clone()
            } else {
                wt.astype(x_dtype)?
            };
            return match &self.bias {
                Some(b) => {
                    if b.dtype() == x_dtype {
                        ops::addmm(b, x_nlc, &wt_cast, 1.0, 1.0)
                    } else {
                        let b_cast = b.astype(x_dtype)?;
                        ops::addmm(&b_cast, x_nlc, &wt_cast, 1.0, 1.0)
                    }
                }
                None => x_nlc.matmul(&wt_cast),
            };
        }

        let w = if self.weight_mlx.dtype() == x_dtype {
            self.weight_mlx.clone()
        } else {
            self.weight_mlx.astype(x_dtype)?
        };
        let mut y = ops::conv1d(x_nlc, &w, self.stride, 0, self.dilation, self.groups)?;
        if let Some(b) = &self.bias {
            if b.dtype() == y.dtype() {
                y = y.add(b)?;
            } else {
                y = y.add(&b.astype(y.dtype())?)?;
            }
        }
        Ok(y)
    }

    /// Offline causal forward over a complete NLC sequence `[B, L, C]`.
    fn forward(&self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let length = x_nlc.dim(1);
        let extra = get_extra_padding_for_conv1d(length, self.eff_kernel, self.stride, self.padding);
        let x_padded = if self.padding > 0 || extra > 0 {
            let zero = MlxArray::from_f32(0.0).astype(x_nlc.dtype())?;
            ops::pad(x_nlc, &[1], &[self.padding], &[extra], &zero, "constant")?
        } else {
            x_nlc.clone()
        };
        self.run_conv(&x_padded)
    }

    /// Streaming causal forward (stride == 1) on NLC `[B, L, C]`, carrying a contiguous
    /// `[B, padding, C]` left-context buffer across calls so parent activations can be freed.
    fn step(&mut self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        if self.stride != 1 {
            return Err(MlxError::InvalidArg(format!(
                "CausalConv1d::step requires stride == 1, got {}",
                self.stride
            )));
        }
        let x_in = if self.padding > 0 {
            let combined = match &self.buffer {
                None => {
                    let zero = MlxArray::from_f32(0.0).astype(x_nlc.dtype())?;
                    ops::pad(x_nlc, &[1], &[self.padding], &[0], &zero, "constant")?
                }
                Some(buf) => ops::concatenate(&[buf, x_nlc], 1)?,
            };
            let total = combined.dim(1);
            // P0 #2 fix: materialize a compact contiguous slice so the full chunk activation
            // buffer (~4 GiB across decoder stages) is released immediately after eval().
            self.buffer = Some(
                combined
                    .slice_axis(1, total - self.padding, total)?
                    .contiguous()?,
            );
            combined
        } else {
            x_nlc.clone()
        };
        self.run_conv(&x_in)
    }

    fn reset_state(&mut self) {
        self.buffer = None;
    }

    fn collect_streaming_states<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(buf) = &self.buffer {
            out.push(buf);
        }
    }

    fn collect_weights<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.weight_mlx);
        if let Some(wt) = &self.weight_k1_t {
            out.push(wt);
        }
        if let Some(b) = &self.bias {
            out.push(b);
        }
    }
}

/// Causal 1D transposed convolution in native NLC `[B, L, C]` layout with pre-folded MLX weight
/// and contiguous streaming overlap-add tail.
#[derive(Debug, Clone)]
struct CausalConvTranspose1d {
    weight_mlx: MlxArray, // [out/groups, k, in]
    bias: Option<MlxArray>,
    kernel_size: i32,
    stride: i32,
    dilation: i32,
    groups: i32,
    /// Contiguous NLC `[B, kernel_size - stride, C_out]` streaming overlap-add carry.
    overlap: Option<MlxArray>,
}

impl CausalConvTranspose1d {
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        kernel_size: i32,
        stride: i32,
    ) -> Result<Self, MlxError> {
        let (weight_mlx, bias) = load_conv_transpose1d_folded(loader, prefix)?;
        Ok(Self {
            weight_mlx,
            bias,
            kernel_size,
            stride,
            dilation: 1,
            groups: 1,
            overlap: None,
        })
    }

    fn run_conv_t(&self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let x_dtype = x_nlc.dtype();
        let w = if self.weight_mlx.dtype() == x_dtype {
            self.weight_mlx.clone()
        } else {
            self.weight_mlx.astype(x_dtype)?
        };
        let mut y = ops::conv_transpose1d(
            x_nlc,
            &w,
            self.stride,
            0,
            self.dilation,
            0,
            self.groups,
        )?;
        if let Some(b) = &self.bias {
            if b.dtype() == y.dtype() {
                y = y.add(b)?;
            } else {
                y = y.add(&b.astype(y.dtype())?)?;
            }
        }
        Ok(y)
    }

    /// Offline causal transposed convolution on NLC `[B, L, C]` (trims trailing `kernel_size - stride`).
    fn forward(&self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let y = self.run_conv_t(x_nlc)?;
        let pad_right = self.kernel_size - self.stride;
        if pad_right > 0 {
            y.slice_axis(1, 0, y.dim(1) - pad_right)
        } else {
            Ok(y)
        }
    }

    /// Streaming causal transposed convolution on NLC `[B, L, C]` with contiguous overlap-add carry.
    fn step(&mut self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let mut y = self.run_conv_t(x_nlc)?;
        let valid = x_nlc.dim(1) * self.stride;
        if let Some(mut carry) = self.overlap.take() {
            if let Some(b) = &self.bias {
                let b_cast = if b.dtype() == carry.dtype() {
                    b.clone()
                } else {
                    b.astype(carry.dtype())?
                };
                carry = carry.sub(&b_cast)?;
            }
            let n = carry.dim(1);
            let head = y.slice_axis(1, 0, n)?.add(&carry)?;
            let tail = y.slice_axis(1, n, y.dim(1))?;
            y = ops::concatenate(&[&head, &tail], 1)?;
        }
        let total = y.dim(1);
        // P0 #2 fix: contiguous overlap tail releases the full upsampled chunk buffer after eval().
        self.overlap = if total > valid {
            Some(y.slice_axis(1, valid, total)?.contiguous()?)
        } else {
            None
        };
        y.slice_axis(1, 0, valid)
    }

    fn reset_state(&mut self) {
        self.overlap = None;
    }

    fn collect_streaming_states<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(ov) = &self.overlap {
            out.push(ov);
        }
    }

    fn collect_weights<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.weight_mlx);
        if let Some(b) = &self.bias {
            out.push(b);
        }
    }
}

/// Periodic Snake1d activation in native NLC `[B, L, C]` layout:
/// `x + (1 / (alpha + 1e-9)) * sin(alpha * x)^2` fused in a single Metal kernel via [`fused_snake1d`].
#[derive(Debug, Clone)]
struct Snake1d {
    alpha: MlxArray, // flattened [C], contiguous
}

impl Snake1d {
    fn from_alpha(alpha: MlxArray) -> Result<Self, MlxError> {
        let alpha_flat = alpha.flatten(0, -1)?.contiguous()?;
        Ok(Self { alpha: alpha_flat })
    }

    fn load(loader: &SafetensorsLoader, prefix: &str) -> Result<Self, MlxError> {
        let alpha = loader.load_tensor(&format!("{prefix}.alpha"))?;
        Self::from_alpha(alpha)
    }

    fn forward(&self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        fused_snake1d(x_nlc, &self.alpha, None)
    }

    fn collect_weights<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.alpha);
    }
}

/// Causal ConvNeXt block in native NLC `[B, L, C]` layout (zero `swapaxes` transposes).
#[derive(Debug, Clone)]
struct ConvNeXtBlock {
    dwconv: CausalConv1d,
    norm: LayerNorm,
    pwconv1: Linear,
    pwconv2: Linear,
    gamma: Option<MlxArray>,
}

impl ConvNeXtBlock {
    fn load(loader: &SafetensorsLoader, prefix: &str, dim: i32) -> Result<Self, MlxError> {
        let dwconv = CausalConv1d::load(loader, &format!("{prefix}.dwconv"), 7, 1, 1, dim)?;
        let norm = LayerNorm::new(
            loader.load_tensor_opt(&format!("{prefix}.norm.weight"))?,
            loader.load_tensor_opt(&format!("{prefix}.norm.bias"))?,
            1e-6,
        );
        let pwconv1 = Linear::from_weights(
            loader.load_tensor(&format!("{prefix}.pwconv1.weight"))?,
            loader.load_tensor_opt(&format!("{prefix}.pwconv1.bias"))?,
        );
        let pwconv2 = Linear::from_weights(
            loader.load_tensor(&format!("{prefix}.pwconv2.weight"))?,
            loader.load_tensor_opt(&format!("{prefix}.pwconv2.bias"))?,
        );
        let gamma = loader.load_tensor_opt(&format!("{prefix}.gamma"))?;
        Ok(Self {
            dwconv,
            norm,
            pwconv1,
            pwconv2,
            gamma,
        })
    }

    fn pointwise(&self, inp_nlc: &MlxArray, dw_out_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let mut x = self.norm.forward(dw_out_nlc)?;
        x = self.pwconv1.forward(&x)?;
        x = ops::gelu(&x)?;
        x = self.pwconv2.forward(&x)?;
        if let Some(g) = &self.gamma {
            compiled_layer_scale_add(inp_nlc, &x, g)
        } else {
            inp_nlc.add(&x)
        }
    }

    fn forward(&self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let dw = self.dwconv.forward(x_nlc)?;
        self.pointwise(x_nlc, &dw)
    }

    fn step(&mut self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let dw = self.dwconv.step(x_nlc)?;
        self.pointwise(x_nlc, &dw)
    }

    fn reset_state(&mut self) {
        self.dwconv.reset_state();
    }

    fn collect_streaming_states<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.dwconv.collect_streaming_states(out);
    }

    fn collect_weights<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.dwconv.collect_weights(out);
    }
}

/// Precomputes paired RoPE `(cos, sin)` tables `[seq_len, head_dim / 2]` in Float32.
fn precompute_freqs_cos_sin(
    seq_len: i32,
    head_dim: i32,
    base: f32,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let half = head_dim / 2;
    let idx = MlxArray::arange(0.0, head_dim as f64, 2.0, Dtype::Float32)?
        .div(&MlxArray::from_f32(head_dim as f32))?;
    let base_arr = MlxArray::from_f32(base);
    let inv_freq = ops::reciprocal(&ops::power(&base_arr, &idx)?)?; // [half]
    let t = MlxArray::arange(0.0, seq_len as f64, 1.0, Dtype::Float32)?; // [seq_len]
    let freqs = t
        .reshape(&[seq_len, 1])?
        .mul(&inv_freq.reshape(&[1, half])?)?; // [seq_len, half]
    let cos = ops::cos(&freqs)?.contiguous()?;
    let sin = ops::sin(&freqs)?.contiguous()?;
    Ok((cos, sin))
}

/// Pre-splits a checkpoint `freqs_cis: [L, head_dim / 2, 2]` into contiguous F32 `(cos, sin)`
/// tables `[L, head_dim / 2]` once at load time (preserving exact checkpoint values even when
/// converted from BF16).
fn split_freqs_cis(freqs_cis: &MlxArray) -> Result<(MlxArray, MlxArray), MlxError> {
    let f_f32 = if freqs_cis.dtype() == Dtype::Float32 {
        freqs_cis.clone()
    } else {
        freqs_cis.astype(Dtype::Float32)?
    };
    let f_cos = f_f32
        .slice_axis(-1, 0, 1)?
        .squeeze_axis(-1)?
        .contiguous()?;
    let f_sin = f_f32
        .slice_axis(-1, 1, 2)?
        .squeeze_axis(-1)?
        .contiguous()?;
    Ok((f_cos, f_sin))
}

#[derive(Debug, Clone)]
struct DacAttention {
    wqkv: Linear,
    wo: Linear,
    n_head: i32,
    head_dim: i32,
    scale: f32,
}

impl DacAttention {
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        n_head: i32,
        head_dim: i32,
    ) -> Result<Self, MlxError> {
        let wqkv = Linear::from_weights(loader.load_tensor(&format!("{prefix}.wqkv.weight"))?, None);
        let wo = Linear::from_weights(loader.load_tensor(&format!("{prefix}.wo.weight"))?, None);
        Ok(Self {
            wqkv,
            wo,
            n_head,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
        })
    }

    #[allow(non_snake_case)]
    fn project(&self, x: &MlxArray) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
        let shape = x.shape();
        let (B, T) = (shape[0], shape[1]);
        let kv_size = self.n_head * self.head_dim;
        let qkv = self.wqkv.forward(x)?;
        let q = qkv
            .slice_axis(-1, 0, kv_size)?
            .reshape(&[B, T, self.n_head, self.head_dim])?;
        let k = qkv
            .slice_axis(-1, kv_size, 2 * kv_size)?
            .reshape(&[B, T, self.n_head, self.head_dim])?;
        let v = qkv
            .slice_axis(-1, 2 * kv_size, 3 * kv_size)?
            .reshape(&[B, T, self.n_head, self.head_dim])?;
        Ok((q, k, v))
    }

    #[allow(non_snake_case)]
    fn attend(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        v: &MlxArray,
        mask: &MlxArray,
    ) -> Result<MlxArray, MlxError> {
        let shape = q.shape();
        let (B, T) = (shape[0], shape[1]);
        let q_t = q.transpose_axes(&[0, 2, 1, 3])?;
        let k_t = k.transpose_axes(&[0, 2, 1, 3])?;
        let v_t = v.transpose_axes(&[0, 2, 1, 3])?;
        let y = fast::scaled_dot_product_attention(
            &q_t,
            &k_t,
            &v_t,
            self.scale,
            "array",
            Some(mask),
            None,
        )?;
        let flat = y
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[B, T, self.n_head * self.head_dim])?;
        self.wo.forward(&flat)
    }

    fn forward(
        &self,
        x: &MlxArray,
        f_cos: &MlxArray,
        f_sin: &MlxArray,
        mask: &MlxArray,
    ) -> Result<MlxArray, MlxError> {
        let (q, k, v) = self.project(x)?;
        let q_rot = compiled_apply_rotary_emb(&q, f_cos, f_sin)?;
        let k_rot = compiled_apply_rotary_emb(&k, f_cos, f_sin)?;
        self.attend(&q_rot, &k_rot, &v, mask)
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &self,
        x: &MlxArray,
        q_cos: &MlxArray,
        q_sin: &MlxArray,
        k_cos: &MlxArray,
        k_sin: &MlxArray,
        mask: &MlxArray,
        cache: Option<(MlxArray, MlxArray)>,
    ) -> Result<(MlxArray, (MlxArray, MlxArray)), MlxError> {
        let (q, mut k, mut v) = self.project(x)?;
        if let Some((prev_k, prev_v)) = cache {
            k = ops::concatenate(&[&prev_k, &k], 1)?;
            v = ops::concatenate(&[&prev_v, &v], 1)?;
        }
        let next_cache = (k.clone(), v.clone());
        let q_rot = compiled_apply_rotary_emb(&q, q_cos, q_sin)?;
        let k_rot = compiled_apply_rotary_emb(&k, k_cos, k_sin)?;
        let out = self.attend(&q_rot, &k_rot, &v, mask)?;
        Ok((out, next_cache))
    }
}

/// DAC SwiGLU FFN with load-time fused `w13 = concat(w1, w3)` and `fused_swiglu`.
#[derive(Debug, Clone)]
struct DacFeedForward {
    w13: Linear,
    w2: Linear,
}

impl DacFeedForward {
    fn from_split(w1: Linear, w2: Linear, w3: Linear) -> Result<Self, MlxError> {
        let w13 = Linear::concat_out_features(&[&w1, &w3])?;
        Ok(Self { w13, w2 })
    }

    fn load(loader: &SafetensorsLoader, prefix: &str) -> Result<Self, MlxError> {
        let w1 = Linear::from_weights(loader.load_tensor(&format!("{prefix}.w1.weight"))?, None);
        let w2 = Linear::from_weights(loader.load_tensor(&format!("{prefix}.w2.weight"))?, None);
        let w3 = Linear::from_weights(loader.load_tensor(&format!("{prefix}.w3.weight"))?, None);
        Self::from_split(w1, w2, w3)
    }

    fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let gu = self.w13.forward(x)?;
        let mut parts = ops::split(&gu, 2, -1)?;
        let up = parts.pop().unwrap();
        let gate = parts.pop().unwrap();
        let h = fused_swiglu(&gate, &up)?;
        self.w2.forward(&h)
    }

    fn collect_weights<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.w13.weight);
    }
}

#[derive(Debug, Clone)]
struct DacTransformerBlock {
    attention: DacAttention,
    feed_forward: DacFeedForward,
    attention_norm: RmsNorm,
    ffn_norm: RmsNorm,
    attention_layer_scale: MlxArray,
    ffn_layer_scale: MlxArray,
}

impl DacTransformerBlock {
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        n_head: i32,
        head_dim: i32,
    ) -> Result<Self, MlxError> {
        let norm_cfg = RmsNormConfig::fish_drama3_f32(1e-5);
        Ok(Self {
            attention: DacAttention::load(loader, &format!("{prefix}.attention"), n_head, head_dim)?,
            feed_forward: DacFeedForward::load(loader, &format!("{prefix}.feed_forward"))?,
            attention_norm: RmsNorm::from_weight(
                loader.load_tensor(&format!("{prefix}.attention_norm.weight"))?,
                norm_cfg,
            )?,
            ffn_norm: RmsNorm::from_weight(
                loader.load_tensor(&format!("{prefix}.ffn_norm.weight"))?,
                norm_cfg,
            )?,
            attention_layer_scale: loader
                .load_tensor(&format!("{prefix}.attention_layer_scale.gamma"))?,
            ffn_layer_scale: loader.load_tensor(&format!("{prefix}.ffn_layer_scale.gamma"))?,
        })
    }

    fn forward(
        &self,
        x: &MlxArray,
        f_cos: &MlxArray,
        f_sin: &MlxArray,
        mask: &MlxArray,
    ) -> Result<MlxArray, MlxError> {
        let attn = self
            .attention
            .forward(&self.attention_norm.forward(x)?, f_cos, f_sin, mask)?;
        let attn_scale = if self.attention_layer_scale.dtype() == attn.dtype() {
            self.attention_layer_scale.clone()
        } else {
            self.attention_layer_scale.astype(attn.dtype())?
        };
        let scaled_attn = attn.mul(&attn_scale)?;
        let (ffn_in, h) = fused_residual_rmsnorm_preshifted(x, &scaled_attn, &self.ffn_norm)?;
        let ffn = self.feed_forward.forward(&ffn_in)?;
        compiled_layer_scale_add(&h, &ffn, &self.ffn_layer_scale)
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &self,
        x: &MlxArray,
        q_cos: &MlxArray,
        q_sin: &MlxArray,
        k_cos: &MlxArray,
        k_sin: &MlxArray,
        mask: &MlxArray,
        cache: Option<(MlxArray, MlxArray)>,
    ) -> Result<(MlxArray, (MlxArray, MlxArray)), MlxError> {
        let (attn, next_cache) = self.attention.step(
            &self.attention_norm.forward(x)?,
            q_cos,
            q_sin,
            k_cos,
            k_sin,
            mask,
            cache,
        )?;
        let attn_scale = if self.attention_layer_scale.dtype() == attn.dtype() {
            self.attention_layer_scale.clone()
        } else {
            self.attention_layer_scale.astype(attn.dtype())?
        };
        let scaled_attn = attn.mul(&attn_scale)?;
        let (ffn_in, h) = fused_residual_rmsnorm_preshifted(x, &scaled_attn, &self.ffn_norm)?;
        let ffn = self.feed_forward.forward(&ffn_in)?;
        let out = compiled_layer_scale_add(&h, &ffn, &self.ffn_layer_scale)?;
        Ok((out, next_cache))
    }

    fn collect_weights<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.feed_forward.collect_weights(out);
    }
}

/// Sliding-window causal RoPE transformer (`encoder.block.4.block.5`, `pre_module`, `post_module`).
#[derive(Debug, Clone)]
pub struct WindowLimitedTransformer {
    layers: Vec<DacTransformerBlock>,
    norm: RmsNorm,
    /// Pre-split contiguous Float32 cosine table `[block_size, head_dim / 2]`.
    freqs_cos: MlxArray,
    /// Pre-split contiguous Float32 sine table `[block_size, head_dim / 2]`.
    freqs_sin: MlxArray,
    window_size: i32,
    block_size: i32,
    head_dim: i32,
    /// Per-layer contiguous pre-RoPE `(K, V)` cache keeping at most `window_size - 1` frames.
    cache: Option<Vec<(MlxArray, MlxArray)>>,
    position: usize,
}

impl WindowLimitedTransformer {
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        n_layer: usize,
        n_head: i32,
        head_dim: i32,
        window_size: i32,
        block_size: i32,
    ) -> Result<Self, MlxError> {
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            layers.push(DacTransformerBlock::load(
                loader,
                &format!("{prefix}.layers.{i}"),
                n_head,
                head_dim,
            )?);
        }
        let norm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.norm.weight"))?,
            RmsNormConfig::fish_drama3_f32(1e-5),
        )?;
        let (freqs_cos, freqs_sin) = match loader.load_tensor_opt(&format!("{prefix}.freqs_cis"))? {
            Some(f) => split_freqs_cis(&f)?,
            None => precompute_freqs_cos_sin(block_size, head_dim, 10_000.0)?,
        };
        Ok(Self {
            layers,
            norm,
            freqs_cos,
            freqs_sin,
            window_size,
            block_size,
            head_dim,
            cache: None,
            position: 0,
        })
    }

    fn build_window_mask(
        &self,
        cached: i32,
        total: i32,
        dtype: Dtype,
    ) -> Result<MlxArray, MlxError> {
        let new_len = total - cached;
        let rows = MlxArray::arange(cached as f64, total as f64, 1.0, Dtype::Int32)?
            .reshape(&[new_len, 1])?;
        let cols =
            MlxArray::arange(0.0, total as f64, 1.0, Dtype::Int32)?.reshape(&[1, total])?;
        let causal = ops::less_equal(&cols, &rows)?;
        let lower = rows.sub(&MlxArray::from_i32(self.window_size))?;
        let in_win = ops::greater(&cols, &lower)?;
        let allowed = ops::logical_and(&causal, &in_win)?;
        let zero = MlxArray::from_f32(0.0).astype(dtype)?;
        let neg_large = MlxArray::from_f32(-1e9).astype(dtype)?;
        ops::where_cond(&allowed, &zero, &neg_large)?.reshape(&[1, 1, new_len, total])
    }

    /// Native NLC offline causal window-limited forward on `[B, L, C]` (zero transposes).
    pub fn forward_nlc(&self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let mut h = x_nlc.clone();
        let seq_len = h.dim(1);
        let (f_cos, f_sin) = if seq_len <= self.freqs_cos.dim(0) {
            (
                self.freqs_cos.slice_axis(0, 0, seq_len)?,
                self.freqs_sin.slice_axis(0, 0, seq_len)?,
            )
        } else {
            precompute_freqs_cos_sin(seq_len, self.head_dim, 10_000.0)?
        };
        let mask = self.build_window_mask(0, seq_len, h.dtype())?;
        for layer in &self.layers {
            h = layer.forward(&h, &f_cos, &f_sin, &mask)?;
        }
        self.norm.forward(&h)
    }

    /// Native NLC streaming window-limited forward on `[B, L, C]` (zero transposes),
    /// storing contiguous trimmed `(K, V)` caches so previous chunk activations are freed.
    pub fn step_nlc(&mut self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let mut h = x_nlc.clone();
        let new_len = h.dim(1);
        let cached = self
            .cache
            .as_ref()
            .map(|c| c[0].0.dim(1))
            .unwrap_or(0);
        let total = cached + new_len;
        let max_len = self.freqs_cos.dim(0).min(self.block_size);
        let start = ((self.position as i32) - cached).min(max_len - total);
        if start < 0 {
            return Err(MlxError::InvalidArg(format!(
                "DAC streaming chunk of {new_len} frames exceeds transformer block_size {max_len}"
            )));
        }
        self.position += new_len as usize;

        let mask = self.build_window_mask(cached, total, h.dtype())?;
        let k_cos = self.freqs_cos.slice_axis(0, start, start + total)?;
        let k_sin = self.freqs_sin.slice_axis(0, start, start + total)?;
        let q_cos = k_cos.slice_axis(0, total - new_len, total)?;
        let q_sin = k_sin.slice_axis(0, total - new_len, total)?;

        let prev_caches = self.cache.take();
        let mut next_caches = Vec::with_capacity(self.layers.len());
        let keep = self.window_size - 1;

        for (idx, layer) in self.layers.iter().enumerate() {
            let layer_cache = prev_caches.as_ref().map(|v| v[idx].clone());
            let (next_h, (k_all, v_all)) =
                layer.step(&h, &q_cos, &q_sin, &k_cos, &k_sin, &mask, layer_cache)?;
            h = next_h;
            let k_len = k_all.dim(1);
            let trim_start = (k_len - keep).max(0);
            // P0 #2 fix: materialize compact contiguous KV slices to detach prior chunk graph.
            let k_kept = k_all.slice_axis(1, trim_start, k_len)?.contiguous()?;
            let v_kept = v_all.slice_axis(1, trim_start, k_len)?.contiguous()?;
            next_caches.push((k_kept, v_kept));
        }
        self.cache = Some(next_caches);

        self.norm.forward(&h)
    }

    /// Backward-compatible offline causal window-limited forward on NCL `[B, C, L]`.
    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let x_nlc = x.swapaxes(1, 2)?;
        self.forward_nlc(&x_nlc)?.swapaxes(1, 2)
    }

    /// Backward-compatible streaming window-limited forward on NCL `[B, C, L]`.
    pub fn step(&mut self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let x_nlc = x.swapaxes(1, 2)?;
        self.step_nlc(&x_nlc)?.swapaxes(1, 2)
    }

    pub fn reset_state(&mut self) {
        self.cache = None;
        self.position = 0;
    }

    fn collect_streaming_states<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(caches) = &self.cache {
            for (k, v) in caches {
                out.push(k);
                out.push(v);
            }
        }
    }

    fn collect_weights<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.freqs_cos);
        out.push(&self.freqs_sin);
        for layer in &self.layers {
            layer.collect_weights(out);
        }
    }
}

/// Single codebook vector quantizer (`in_proj`, `out_proj`, `codebook`, pre-normalized encode tables)
/// operating natively in NLC `[B, T, C]` layout.
#[derive(Debug, Clone)]
struct VectorQuantize {
    codebook_size: i32,
    in_proj: PointwiseConv1d,
    out_proj: PointwiseConv1d,
    codebook: MlxArray, // [codebook_size, codebook_dim]
    /// Precomputed transposed L2-normalized codebook `[codebook_dim, codebook_size]` (Float32).
    cb_norm_t: MlxArray,
    /// Precomputed squared norms of `cb_norm` `[1, codebook_size]` (Float32).
    cb_sq_t: MlxArray,
}

impl VectorQuantize {
    fn from_parts(
        codebook_size: i32,
        in_proj: PointwiseConv1d,
        out_proj: PointwiseConv1d,
        codebook: MlxArray,
    ) -> Result<Self, MlxError> {
        let cb_f32 = if codebook.dtype() == Dtype::Float32 {
            codebook.clone()
        } else {
            codebook.astype(Dtype::Float32)?
        };
        let eps = MlxArray::from_f32(1e-12);
        let cb_norm_den = ops::maximum(&cb_f32.square()?.sum_axis(1, true)?.sqrt()?, &eps)?;
        let cb_norm = cb_f32.div(&cb_norm_den)?;
        let cb_norm_t = cb_norm.transpose()?.contiguous()?;
        let cb_sq_t = cb_norm.square()?.sum_axis(1, true)?.transpose()?.contiguous()?;
        Ok(Self {
            codebook_size,
            in_proj,
            out_proj,
            codebook,
            cb_norm_t,
            cb_sq_t,
        })
    }

    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        codebook_size: i32,
    ) -> Result<Self, MlxError> {
        let in_proj = PointwiseConv1d::load(loader, &format!("{prefix}.in_proj"))?;
        let out_proj = PointwiseConv1d::load(loader, &format!("{prefix}.out_proj"))?;
        let codebook = loader.load_tensor(&format!("{prefix}.codebook.weight"))?;
        Self::from_parts(codebook_size, in_proj, out_proj, codebook)
    }

    /// Looks up codes `[B, T]` -> native NLC `[B, T, codebook_dim]` (zero transposes).
    fn decode_code(&self, embed_id: &MlxArray) -> Result<MlxArray, MlxError> {
        ops::take_axis(&self.codebook, embed_id, 0)
    }

    /// Decodes codes `[B, T]` through codebook + GEMM `out_proj` -> native NLC `[B, T, input_dim]`.
    fn decode_and_project(&self, embed_id: &MlxArray) -> Result<MlxArray, MlxError> {
        let z_p = self.decode_code(embed_id)?;
        self.out_proj.forward(&z_p)
    }

    /// Quantizes NLC `z: [B, T, input_dim]` -> `(z_q: [B, T, input_dim], indices: [B, T])`.
    fn encode(&self, z_nlc: &MlxArray) -> Result<(MlxArray, MlxArray), MlxError> {
        let z_e = self.in_proj.forward(z_nlc)?; // [B, T, D]
        let shape = z_e.shape();
        let (b, t, d) = (shape[0], shape[1], shape[2]);

        let encodings = if z_e.dtype() == Dtype::Float32 {
            z_e.reshape(&[b * t, d])?
        } else {
            z_e.reshape(&[b * t, d])?.astype(Dtype::Float32)?
        };
        let eps = MlxArray::from_f32(1e-12);

        let enc_norm_den = ops::maximum(&encodings.square()?.sum_axis(1, true)?.sqrt()?, &eps)?;
        let enc_norm = encodings.div(&enc_norm_den)?;

        let enc_sq = enc_norm.square()?.sum_axis(1, true)?;
        let cross = enc_norm
            .matmul(&self.cb_norm_t)?
            .mul(&MlxArray::from_f32(2.0))?;
        let dist = enc_sq.sub(&cross)?.add(&self.cb_sq_t)?;
        let indices = ops::argmax_axis(&dist.neg()?, 1, false)?
            .reshape(&[b, t])?
            .astype(Dtype::Int32)?;

        let z_q_lat = self.decode_code(&indices)?;
        let z_q = self.out_proj.forward(&z_q_lat)?;
        Ok((z_q, indices))
    }

    fn collect_weights<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.in_proj.collect_weights(out);
        self.out_proj.collect_weights(out);
        out.push(&self.cb_norm_t);
        out.push(&self.cb_sq_t);
    }
}

/// Downsample + 1 semantic VQ + 9 residual VQs + Upsample + pre/post windowed transformers
/// operating natively in NLC `[B, L, C]` layout.
#[derive(Debug, Clone)]
struct DownsampleRvq {
    semantic_quantizer: VectorQuantize,
    residual_quantizers: Vec<VectorQuantize>,
    downsample: Vec<(CausalConv1d, ConvNeXtBlock)>,
    upsample: Vec<(CausalConvTranspose1d, ConvNeXtBlock)>,
    pre_module: WindowLimitedTransformer,
    post_module: WindowLimitedTransformer,
}

impl DownsampleRvq {
    fn load(loader: &SafetensorsLoader) -> Result<Self, MlxError> {
        let semantic_quantizer = VectorQuantize::load(
            loader,
            "quantizer.semantic_quantizer.quantizers.0",
            4096,
        )?;
        let mut residual_quantizers = Vec::with_capacity(9);
        for i in 0..9 {
            residual_quantizers.push(VectorQuantize::load(
                loader,
                &format!("quantizer.quantizer.quantizers.{i}"),
                1024,
            )?);
        }

        let mut downsample = Vec::with_capacity(2);
        for i in 0..2 {
            let conv = CausalConv1d::load(
                loader,
                &format!("quantizer.downsample.{i}.0"),
                2,
                2,
                1,
                1,
            )?;
            let cnext =
                ConvNeXtBlock::load(loader, &format!("quantizer.downsample.{i}.1"), 1024)?;
            downsample.push((conv, cnext));
        }

        let mut upsample = Vec::with_capacity(2);
        for i in 0..2 {
            let tconv = CausalConvTranspose1d::load(
                loader,
                &format!("quantizer.upsample.{i}.0"),
                2,
                2,
            )?;
            let cnext = ConvNeXtBlock::load(loader, &format!("quantizer.upsample.{i}.1"), 1024)?;
            upsample.push((tconv, cnext));
        }

        let pre_module = WindowLimitedTransformer::load(
            loader,
            "quantizer.pre_module",
            8,
            16,
            64,
            128,
            4096,
        )?;
        let post_module = WindowLimitedTransformer::load(
            loader,
            "quantizer.post_module",
            8,
            16,
            64,
            128,
            4096,
        )?;

        Ok(Self {
            semantic_quantizer,
            residual_quantizers,
            downsample,
            upsample,
            pre_module,
            post_module,
        })
    }

    /// Encodes NLC encoder latents `[B, L, 1024]` -> discrete codes `[B, 10, L/4]`.
    fn encode(&self, z_in_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let mut z = z_in_nlc.clone();
        for (conv, cnext) in &self.downsample {
            z = conv.forward(&z)?;
            z = cnext.forward(&z)?;
        }
        z = self.pre_module.forward_nlc(&z)?;

        let (sem_z, sem_codes) = self.semantic_quantizer.encode(&z)?;
        let mut residual = z.sub(&sem_z)?;
        let mut all_codes = Vec::with_capacity(10);
        all_codes.push(sem_codes);

        for q in &self.residual_quantizers {
            let (q_z, q_codes) = q.encode(&residual)?;
            residual = residual.sub(&q_z)?;
            all_codes.push(q_codes);
        }

        let refs: Vec<&MlxArray> = all_codes.iter().collect();
        ops::stack(&refs, 1) // [B, 10, T_frames]
    }

    /// Converts discrete codes `[B, num_codebooks, L]` -> summed NLC latents `[B, L, 1024]`.
    fn codes_to_latents(&self, indices: &MlxArray) -> Result<MlxArray, MlxError> {
        let zero = MlxArray::from_i32(0);
        let sem_max = MlxArray::from_i32(self.semantic_quantizer.codebook_size - 1);
        let sem_ids = ops::clip(
            &indices.slice_axis(1, 0, 1)?.squeeze_axis(1)?,
            Some(&zero),
            Some(&sem_max),
        )?;
        let mut z_q = self.semantic_quantizer.decode_and_project(&sem_ids)?;

        let n_cb = indices.dim(1) as usize;
        for (i, q) in self.residual_quantizers.iter().enumerate() {
            if i + 1 >= n_cb {
                break;
            }
            let res_max = MlxArray::from_i32(q.codebook_size - 1);
            let res_ids = ops::clip(
                &indices
                    .slice_axis(1, (i + 1) as i32, (i + 2) as i32)?
                    .squeeze_axis(1)?,
                Some(&zero),
                Some(&res_max),
            )?;
            let contrib = q.decode_and_project(&res_ids)?;
            z_q = z_q.add(&contrib)?;
        }
        Ok(z_q)
    }

    /// Offline decode: `[B, 10, T]` -> native NLC `[B, T * 4, 1024]`.
    fn decode(&self, indices: &MlxArray) -> Result<MlxArray, MlxError> {
        let latents = self.codes_to_latents(indices)?;
        let mut z = self.post_module.forward_nlc(&latents)?;
        for (tconv, cnext) in &self.upsample {
            z = tconv.forward(&z)?;
            z = cnext.forward(&z)?;
        }
        Ok(z)
    }

    /// Streaming decode step: `[B, 10, new_frames]` -> native NLC `[B, new_frames * 4, 1024]`.
    fn decode_step(&mut self, indices: &MlxArray) -> Result<MlxArray, MlxError> {
        let latents = self.codes_to_latents(indices)?;
        let mut z = self.post_module.step_nlc(&latents)?;
        for (tconv, cnext) in &mut self.upsample {
            z = tconv.step(&z)?;
            z = cnext.step(&z)?;
        }
        Ok(z)
    }

    fn reset_state(&mut self) {
        self.post_module.reset_state();
        for (tconv, cnext) in &mut self.upsample {
            tconv.reset_state();
            cnext.reset_state();
        }
    }

    fn collect_streaming_states<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.post_module.collect_streaming_states(out);
        for (tconv, cnext) in &self.upsample {
            tconv.collect_streaming_states(out);
            cnext.collect_streaming_states(out);
        }
    }

    fn collect_weights<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.semantic_quantizer.collect_weights(out);
        for q in &self.residual_quantizers {
            q.collect_weights(out);
        }
        for (c, cn) in &self.downsample {
            c.collect_weights(out);
            cn.collect_weights(out);
        }
        for (tc, cn) in &self.upsample {
            tc.collect_weights(out);
            cn.collect_weights(out);
        }
        self.pre_module.collect_weights(out);
        self.post_module.collect_weights(out);
    }
}

/// Causal dilated residual unit in native NLC `[B, L, C]` layout:
/// `fused_snake1d -> k=7 dilated conv -> fused_snake1d -> k=1 GEMM + skip`.
#[derive(Debug, Clone)]
struct ResidualUnit {
    snake1: Snake1d,
    conv1: CausalConv1d,
    snake2: Snake1d,
    conv2: CausalConv1d,
}

impl ResidualUnit {
    fn load(loader: &SafetensorsLoader, prefix: &str, dilation: i32) -> Result<Self, MlxError> {
        Ok(Self {
            snake1: Snake1d::load(loader, &format!("{prefix}.block.0"))?,
            conv1: CausalConv1d::load(loader, &format!("{prefix}.block.1"), 7, 1, dilation, 1)?,
            snake2: Snake1d::load(loader, &format!("{prefix}.block.2"))?,
            conv2: CausalConv1d::load(loader, &format!("{prefix}.block.3"), 1, 1, 1, 1)?,
        })
    }

    fn forward(&self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let mut y = self.snake1.forward(x_nlc)?;
        y = self.conv1.forward(&y)?;
        y = self.snake2.forward(&y)?;
        y = self.conv2.forward(&y)?;
        let pad = x_nlc.dim(1) - y.dim(1);
        let skip = if pad > 0 {
            x_nlc.slice_axis(1, 0, x_nlc.dim(1) - pad)?
        } else {
            x_nlc.clone()
        };
        skip.add(&y)
    }

    fn step(&mut self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let mut y = self.snake1.forward(x_nlc)?;
        y = self.conv1.step(&y)?;
        y = self.snake2.forward(&y)?;
        y = self.conv2.step(&y)?;
        x_nlc.add(&y)
    }

    fn reset_state(&mut self) {
        self.conv1.reset_state();
        self.conv2.reset_state();
    }

    fn collect_streaming_states<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.conv1.collect_streaming_states(out);
        self.conv2.collect_streaming_states(out);
    }

    fn collect_weights<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.snake1.collect_weights(out);
        self.conv1.collect_weights(out);
        self.snake2.collect_weights(out);
        self.conv2.collect_weights(out);
    }
}

#[derive(Debug, Clone)]
struct EncoderBlock {
    res1: ResidualUnit,
    res2: ResidualUnit,
    res3: ResidualUnit,
    snake: Snake1d,
    downsample: CausalConv1d,
    transformer: Option<WindowLimitedTransformer>,
}

impl EncoderBlock {
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        stride: i32,
        n_transformer_layers: usize,
        dim: i32,
    ) -> Result<Self, MlxError> {
        let transformer = if n_transformer_layers > 0 {
            Some(WindowLimitedTransformer::load(
                loader,
                &format!("{prefix}.block.5"),
                n_transformer_layers,
                dim / 64,
                64,
                512,
                16_384,
            )?)
        } else {
            None
        };
        Ok(Self {
            res1: ResidualUnit::load(loader, &format!("{prefix}.block.0"), 1)?,
            res2: ResidualUnit::load(loader, &format!("{prefix}.block.1"), 3)?,
            res3: ResidualUnit::load(loader, &format!("{prefix}.block.2"), 9)?,
            snake: Snake1d::load(loader, &format!("{prefix}.block.3"))?,
            downsample: CausalConv1d::load(
                loader,
                &format!("{prefix}.block.4"),
                2 * stride,
                stride,
                1,
                1,
            )?,
            transformer,
        })
    }

    fn forward(&self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let mut h = self.res1.forward(x_nlc)?;
        h = self.res2.forward(&h)?;
        h = self.res3.forward(&h)?;
        h = self.snake.forward(&h)?;
        h = self.downsample.forward(&h)?;
        if let Some(tf) = &self.transformer {
            h = tf.forward_nlc(&h)?;
        }
        Ok(h)
    }

    fn collect_weights<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.res1.collect_weights(out);
        self.res2.collect_weights(out);
        self.res3.collect_weights(out);
        self.snake.collect_weights(out);
        self.downsample.collect_weights(out);
        if let Some(tf) = &self.transformer {
            tf.collect_weights(out);
        }
    }
}

#[derive(Debug, Clone)]
struct DacEncoder {
    in_conv: CausalConv1d,
    blocks: Vec<EncoderBlock>,
    out_snake: Snake1d,
    out_conv: CausalConv1d,
}

impl DacEncoder {
    fn load(loader: &SafetensorsLoader) -> Result<Self, MlxError> {
        let in_conv = CausalConv1d::load(loader, "encoder.block.0", 7, 1, 1, 1)?;
        let specs = [(2, 0, 128), (4, 0, 256), (8, 0, 512), (8, 4, 1024)];
        let mut blocks = Vec::with_capacity(specs.len());
        for (i, &(stride, n_t, dim)) in specs.iter().enumerate() {
            blocks.push(EncoderBlock::load(
                loader,
                &format!("encoder.block.{}", i + 1),
                stride,
                n_t,
                dim,
            )?);
        }
        let out_snake = Snake1d::load(loader, "encoder.block.5")?;
        let out_conv = CausalConv1d::load(loader, "encoder.block.6", 3, 1, 1, 1)?;
        Ok(Self {
            in_conv,
            blocks,
            out_snake,
            out_conv,
        })
    }

    fn forward(&self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let mut h = self.in_conv.forward(x_nlc)?;
        for b in &self.blocks {
            h = b.forward(&h)?;
        }
        h = self.out_snake.forward(&h)?;
        self.out_conv.forward(&h)
    }

    fn collect_weights<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.in_conv.collect_weights(out);
        for b in &self.blocks {
            b.collect_weights(out);
        }
        self.out_snake.collect_weights(out);
        self.out_conv.collect_weights(out);
    }
}

#[derive(Debug, Clone)]
struct DecoderBlock {
    snake: Snake1d,
    upsample: CausalConvTranspose1d,
    res1: ResidualUnit,
    res2: ResidualUnit,
    res3: ResidualUnit,
}

impl DecoderBlock {
    fn load(loader: &SafetensorsLoader, prefix: &str, stride: i32) -> Result<Self, MlxError> {
        Ok(Self {
            snake: Snake1d::load(loader, &format!("{prefix}.block.0"))?,
            upsample: CausalConvTranspose1d::load(
                loader,
                &format!("{prefix}.block.1"),
                2 * stride,
                stride,
            )?,
            res1: ResidualUnit::load(loader, &format!("{prefix}.block.2"), 1)?,
            res2: ResidualUnit::load(loader, &format!("{prefix}.block.3"), 3)?,
            res3: ResidualUnit::load(loader, &format!("{prefix}.block.4"), 9)?,
        })
    }

    fn forward(&self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let mut h = self.snake.forward(x_nlc)?;
        h = self.upsample.forward(&h)?;
        h = self.res1.forward(&h)?;
        h = self.res2.forward(&h)?;
        self.res3.forward(&h)
    }

    fn step(&mut self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let mut h = self.snake.forward(x_nlc)?;
        h = self.upsample.step(&h)?;
        h = self.res1.step(&h)?;
        h = self.res2.step(&h)?;
        self.res3.step(&h)
    }

    fn reset_state(&mut self) {
        self.upsample.reset_state();
        self.res1.reset_state();
        self.res2.reset_state();
        self.res3.reset_state();
    }

    fn collect_streaming_states<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.upsample.collect_streaming_states(out);
        self.res1.collect_streaming_states(out);
        self.res2.collect_streaming_states(out);
        self.res3.collect_streaming_states(out);
    }

    fn collect_weights<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.snake.collect_weights(out);
        self.upsample.collect_weights(out);
        self.res1.collect_weights(out);
        self.res2.collect_weights(out);
        self.res3.collect_weights(out);
    }
}

#[derive(Debug, Clone)]
struct DacDecoder {
    in_conv: CausalConv1d,
    blocks: Vec<DecoderBlock>,
    out_snake: Snake1d,
    out_conv: CausalConv1d,
}

impl DacDecoder {
    fn load(loader: &SafetensorsLoader) -> Result<Self, MlxError> {
        let in_conv = CausalConv1d::load(loader, "decoder.model.0", 7, 1, 1, 1)?;
        let strides = [8, 8, 4, 2];
        let mut blocks = Vec::with_capacity(strides.len());
        for (i, &stride) in strides.iter().enumerate() {
            blocks.push(DecoderBlock::load(
                loader,
                &format!("decoder.model.{}", i + 1),
                stride,
            )?);
        }
        let out_snake = Snake1d::load(loader, "decoder.model.5")?;
        let out_conv = CausalConv1d::load(loader, "decoder.model.6", 7, 1, 1, 1)?;
        Ok(Self {
            in_conv,
            blocks,
            out_snake,
            out_conv,
        })
    }

    fn forward(&self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let mut h = self.in_conv.forward(x_nlc)?;
        for b in &self.blocks {
            h = b.forward(&h)?;
        }
        h = self.out_snake.forward(&h)?;
        h = self.out_conv.forward(&h)?;
        ops::tanh(&h)
    }

    fn step(&mut self, x_nlc: &MlxArray) -> Result<MlxArray, MlxError> {
        let mut h = self.in_conv.step(x_nlc)?;
        for b in &mut self.blocks {
            h = b.step(&h)?;
        }
        h = self.out_snake.forward(&h)?;
        h = self.out_conv.step(&h)?;
        ops::tanh(&h)
    }

    fn reset_state(&mut self) {
        self.in_conv.reset_state();
        for b in &mut self.blocks {
            b.reset_state();
        }
        self.out_conv.reset_state();
    }

    fn collect_streaming_states<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.in_conv.collect_streaming_states(out);
        for b in &self.blocks {
            b.collect_streaming_states(out);
        }
        self.out_conv.collect_streaming_states(out);
    }

    fn collect_weights<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.in_conv.collect_weights(out);
        for b in &self.blocks {
            b.collect_weights(out);
        }
        self.out_snake.collect_weights(out);
        self.out_conv.collect_weights(out);
    }
}

/// Complete Fish S1 Causal DAC codec (`44.1 kHz`, 10 codebooks, `frame_length = 2048`).
#[derive(Debug, Clone)]
pub struct FishS1Dac {
    encoder: DacEncoder,
    quantizer: DownsampleRvq,
    decoder: DacDecoder,
    pub sample_rate: u32,
    pub hop_length: usize,
    pub frame_length: usize,
}

/// Validates Fish S1 DAC encoder input length against [`MAX_REF_AUDIO_SAMPLES`].
pub(crate) fn validate_dac_encode_input(num_samples: usize, sample_rate: u32) -> Result<(), MlxError> {
    if num_samples == 0 {
        return Err(MlxError::InvalidArg("reference audio is empty".into()));
    }
    if num_samples > MAX_REF_AUDIO_SAMPLES {
        return Err(MlxError::InvalidArg(format!(
            "reference audio length ({num_samples} samples, {:.1}s @ {sample_rate} Hz) exceeds hard limit ({MAX_REF_AUDIO_SAMPLES} samples, {MAX_REF_AUDIO_SECS}s)",
            num_samples as f64 / f64::from(sample_rate.max(1)),
        )));
    }
    Ok(())
}

impl FishS1Dac {
    /// Loads `codec.safetensors` from `model_dir` and folds all weight-normalized kernels once.
    pub fn load_from_dir(model_dir: &Path) -> Result<Self, MlxError> {
        let codec_path = model_dir.join("codec.safetensors");
        let loader = if codec_path.is_file() {
            SafetensorsLoader::open(&codec_path)?
        } else {
            SafetensorsLoader::open(model_dir)?
        };
        let dac = Self::load(&loader)?;
        loader.advise_dontneed();
        Ok(dac)
    }

    /// Loads Fish S1 DAC weights from an opened [`SafetensorsLoader`].
    pub fn load(loader: &SafetensorsLoader) -> Result<Self, MlxError> {
        let encoder = DacEncoder::load(loader)?;
        let quantizer = DownsampleRvq::load(loader)?;
        let decoder = DacDecoder::load(loader)?;
        let dac = Self {
            encoder,
            quantizer,
            decoder,
            sample_rate: FISH_S1_DAC_SAMPLE_RATE,
            hop_length: FISH_S1_DAC_HOP_LENGTH,
            frame_length: FISH_S1_DAC_FRAME_LENGTH,
        };
        dac.eval_folded_weights()?;
        Ok(dac)
    }

    fn eval_folded_weights(&self) -> Result<(), MlxError> {
        let mut weights = Vec::new();
        self.encoder.collect_weights(&mut weights);
        self.quantizer.collect_weights(&mut weights);
        self.decoder.collect_weights(&mut weights);
        if !weights.is_empty() {
            eval(&weights)?;
        }
        Ok(())
    }

    fn collect_streaming_states<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.quantizer.collect_streaming_states(out);
        self.decoder.collect_streaming_states(out);
    }

    /// Encodes mono `f32` audio samples at `44100 Hz` into discrete codes `[10, frames]` (Int32).
    ///
    /// Enforces [`MAX_REF_AUDIO_SAMPLES`] (`<= 30 s @ 44.1 kHz`) so the first 64-channel F32
    /// encoder convolution output remains strictly <= 340 MiB (~323 MiB).
    pub fn encode(&self, mono_samples: &[f32]) -> Result<MlxArray, MlxError> {
        validate_dac_encode_input(mono_samples.len(), self.sample_rate)?;
        let len = mono_samples.len();
        let num_frames = len.div_ceil(self.frame_length);
        let padded_len = num_frames * self.frame_length;

        let mut padded = Vec::with_capacity(padded_len);
        padded.extend_from_slice(mono_samples);
        padded.resize(padded_len, 0.0);

        // Native NLC `[1, padded_len, 1]` input directly into encoder (zero transpose).
        let audio_nlc = MlxArray::from_slice_f32(&padded, &[1, padded_len as i32, 1])?;
        let z = self.encoder.forward(&audio_nlc)?;
        let codes_3d = self.quantizer.encode(&z)?; // [1, 10, T_frames]
        let codes = codes_3d
            .squeeze_axis(0)?
            .slice_axis(1, 0, num_frames as i32)?
            .astype(Dtype::Int32)?;
        codes.eval()?;
        let _ = safe_clear_cache();
        Ok(codes)
    }

    /// Resets all causal streaming conv buffers, overlap-add tails, and post_module KV caches.
    pub fn reset_streaming_state(&mut self) {
        self.quantizer.reset_state();
        self.decoder.reset_state();
    }

    /// Incrementally decodes a chunk of acoustic frames `[1, 10, new_frames]` (or `[10, new_frames]`)
    /// into mono PCM waveform `[1, 1, new_frames * 2048]`.
    pub fn streaming_step(&mut self, indices: &MlxArray) -> Result<MlxArray, MlxError> {
        let indices_3d = match indices.ndim() {
            2 => indices.expand_dims(0)?,
            3 => indices.clone(),
            n => {
                return Err(MlxError::ShapeMismatch(format!(
                    "FishS1Dac::streaming_step expects 2D or 3D indices, got {n}D"
                )));
            }
        };
        let z = self.quantizer.decode_step(&indices_3d)?;
        let wave_nlc = self.decoder.step(&z)?; // [B, L, 1]
        let b = wave_nlc.dim(0);
        let l = wave_nlc.dim(1);
        wave_nlc.reshape(&[b, 1, l])
    }

    /// Submits a single bounded chunk of acoustic frames (`frames.len() <= DECODE_FRAMES`)
    /// asynchronously via `async_eval`, jointly scheduling BOTH the flat waveform output AND all
    /// contiguous streaming state slices so the GPU overlaps DAC decode with frame generation.
    pub(crate) fn streaming_step_frames_async(
        &mut self,
        frames: &[MlxArray],
    ) -> Result<MlxArray, MlxError> {
        let refs: Vec<&MlxArray> = frames.iter().collect();
        let stacked = ops::stack(&refs, 1)?.expand_dims(0)?; // [1, 10, L]
        let wave = self.streaming_step(&stacked)?; // [1, 1, L * 2048]
        let flat = wave.reshape(&[-1])?;
        let mut to_eval: Vec<&MlxArray> = vec![&flat];
        self.collect_streaming_states(&mut to_eval);
        async_eval(&to_eval)?;
        Ok(flat)
    }

    /// Decodes a sequence of per-frame code vectors (`[10]` Int32 each) in bounded `chunk_frames`
    /// pieces (default `DECODE_FRAMES = 64`), jointly evaluating each chunk's audio output and
    /// compact contiguous streaming states so peak working set stays ~4 GiB.
    pub fn decode_frames_chunked(
        &mut self,
        frames: &[MlxArray],
        chunk_frames: usize,
    ) -> Result<Vec<f32>, MlxError> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let step = chunk_frames.max(1);
        let mut pcm = Vec::with_capacity(frames.len() * self.frame_length);
        for chunk in frames.chunks(step) {
            let refs: Vec<&MlxArray> = chunk.iter().collect();
            let stacked = ops::stack(&refs, 1)?.expand_dims(0)?; // [1, 10, L]
            let wave = self.streaming_step(&stacked)?; // [1, 1, L * 2048]
            let flat = wave.reshape(&[-1])?;
            // P0 #2 fix: evaluate `flat` + all contiguous streaming state buffers in ONE eval(),
            // releasing the full 64-frame activation graph before the next chunk runs.
            let mut to_eval: Vec<&MlxArray> = vec![&flat];
            self.collect_streaming_states(&mut to_eval);
            eval(&to_eval)?;
            let samples = flat.to_vec_f32()?;
            pcm.extend_from_slice(&samples);
        }
        Ok(pcm)
    }

    /// Full offline decode `[B, 10, T]` -> `[B, 1, T * 2048]` (for reference/verification).
    pub fn decode(&self, indices: &MlxArray) -> Result<MlxArray, MlxError> {
        let indices_3d = match indices.ndim() {
            2 => indices.expand_dims(0)?,
            3 => indices.clone(),
            n => {
                return Err(MlxError::ShapeMismatch(format!(
                    "FishS1Dac::decode expects 2D or 3D indices, got {n}D"
                )));
            }
        };
        let z = self.quantizer.decode(&indices_3d)?;
        let wave_nlc = self.decoder.forward(&z)?; // [B, L, 1]
        let b = wave_nlc.dim(0);
        let l = wave_nlc.dim(1);
        wave_nlc.reshape(&[b, 1, l])
    }

    /// Convenience helper decoding with the canonical `DECODE_FRAMES = 64` chunk size.
    pub fn decode_frames_64(&mut self, frames: &[MlxArray]) -> Result<Vec<f32>, MlxError> {
        self.decode_frames_chunked(frames, DECODE_FRAMES)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn init_mlx() {
        static INIT: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        INIT.get_or_init(|| {
            rumlx_mlx::init_embedded_mlx_runtime(None, None).expect("init embedded mlx");
        });
    }

    fn max_diff(a: &MlxArray, b: &MlxArray) -> f32 {
        let va = a.to_vec_f32().unwrap();
        let vb = b.to_vec_f32().unwrap();
        assert_eq!(va.len(), vb.len());
        va.iter()
            .zip(vb.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn test_causal_conv_and_transpose_streaming_matches_offline() {
        init_mlx();

        // 1. CausalConv1d (NLC) with dilation=3, k=7: chunked step() must match full forward()
        //    and keep contiguous compact buffer state (P0 #2).
        let w_conv = ops::random_normal(&[8, 7, 8], Dtype::Float32, 0.0, 0.2, None).unwrap();
        let b_conv = ops::random_normal(&[8], Dtype::Float32, 0.0, 0.1, None).unwrap();
        let mut conv = CausalConv1d::from_folded(w_conv, Some(b_conv), 7, 1, 3, 1).unwrap();
        let x = ops::random_normal(&[1, 25, 8], Dtype::Float32, 0.0, 1.0, None).unwrap();
        let full = conv.forward(&x).unwrap();
        let mut streamed_chunks = Vec::new();
        for &(start, end) in &[(0, 5), (5, 13), (13, 25)] {
            let chunk = x.slice_axis(1, start, end).unwrap();
            let out = conv.step(&chunk).unwrap();
            let mut states = vec![&out];
            conv.collect_streaming_states(&mut states);
            eval(&states).unwrap();
            let buf = conv.buffer.as_ref().unwrap();
            assert!(buf.is_row_contiguous().unwrap());
            assert_eq!(buf.shape(), vec![1, conv.padding, 8]);
            assert_eq!(buf.nbytes(), (conv.padding as usize) * 8 * 4);
            streamed_chunks.push(out);
        }
        let refs: Vec<&MlxArray> = streamed_chunks.iter().collect();
        let streamed = ops::concatenate(&refs, 1).unwrap();
        assert!(
            max_diff(&full, &streamed) < 1e-4,
            "CausalConv1d streaming diverged from offline"
        );

        // 2. CausalConvTranspose1d (NLC) with stride=8, k=16, bias: overlap-add step() must match forward()
        //    and keep contiguous compact overlap state (P0 #2).
        let w_t = ops::random_normal(&[4, 16, 8], Dtype::Float32, 0.0, 0.2, None).unwrap();
        let b_t = ops::random_normal(&[4], Dtype::Float32, 0.0, 0.5, None).unwrap();
        let mut tconv = CausalConvTranspose1d {
            weight_mlx: w_t,
            bias: Some(b_t),
            kernel_size: 16,
            stride: 8,
            dilation: 1,
            groups: 1,
            overlap: None,
        };
        let x_t = ops::random_normal(&[1, 10, 8], Dtype::Float32, 0.0, 1.0, None).unwrap();
        let full_t = tconv.forward(&x_t).unwrap();
        let mut t_chunks = Vec::new();
        for &(start, end) in &[(0, 3), (3, 7), (7, 10)] {
            let chunk = x_t.slice_axis(1, start, end).unwrap();
            let out = tconv.step(&chunk).unwrap();
            let mut states = vec![&out];
            tconv.collect_streaming_states(&mut states);
            eval(&states).unwrap();
            let ov = tconv.overlap.as_ref().unwrap();
            assert!(ov.is_row_contiguous().unwrap());
            assert_eq!(ov.shape(), vec![1, 8, 4]);
            assert_eq!(ov.nbytes(), 8 * 4 * 4);
            t_chunks.push(out);
        }
        let t_refs: Vec<&MlxArray> = t_chunks.iter().collect();
        let streamed_t = ops::concatenate(&t_refs, 1).unwrap();
        assert!(
            max_diff(&full_t, &streamed_t) < 1e-4,
            "CausalConvTranspose1d streaming overlap-add diverged from offline"
        );
    }

    #[test]
    fn test_window_limited_transformer_streaming_matches_offline_and_contiguous_cache() {
        init_mlx();

        let dim = 32;
        let n_head = 2;
        let head_dim = 16;
        let window_size = 6;
        let block_size = 64;

        let block = DacTransformerBlock {
            attention: DacAttention {
                wqkv: Linear::new(dim, 3 * dim, false).unwrap(),
                wo: Linear::new(dim, dim, false).unwrap(),
                n_head,
                head_dim,
                scale: (head_dim as f32).powf(-0.5),
            },
            feed_forward: DacFeedForward::from_split(
                Linear::new(dim, 64, false).unwrap(),
                Linear::new(64, dim, false).unwrap(),
                Linear::new(dim, 64, false).unwrap(),
            )
            .unwrap(),
            attention_norm: RmsNorm::new(dim as usize, RmsNormConfig::fish_drama3_f32(1e-5))
                .unwrap(),
            ffn_norm: RmsNorm::new(dim as usize, RmsNormConfig::fish_drama3_f32(1e-5)).unwrap(),
            attention_layer_scale: MlxArray::full(&[dim], 0.1, Dtype::Float32).unwrap(),
            ffn_layer_scale: MlxArray::full(&[dim], 0.1, Dtype::Float32).unwrap(),
        };

        let (freqs_cos, freqs_sin) = precompute_freqs_cos_sin(block_size, head_dim, 10_000.0).unwrap();
        let mut tf = WindowLimitedTransformer {
            layers: vec![block],
            norm: RmsNorm::new(dim as usize, RmsNormConfig::fish_drama3_f32(1e-5)).unwrap(),
            freqs_cos,
            freqs_sin,
            window_size,
            block_size,
            head_dim,
            cache: None,
            position: 0,
        };

        // Sequence length 15 > window_size (6) exercises cache eviction & window masking
        let x_ncl = ops::random_normal(&[1, dim, 15], Dtype::Float32, 0.0, 0.5, None).unwrap();
        let full = tf.forward(&x_ncl).unwrap();

        let mut chunks = Vec::new();
        for &(start, end) in &[(0, 4), (4, 9), (9, 15)] {
            let c = x_ncl.slice_axis(2, start, end).unwrap();
            let out = tf.step(&c).unwrap();
            let mut states = vec![&out];
            tf.collect_streaming_states(&mut states);
            eval(&states).unwrap();
            for (k, v) in tf.cache.as_ref().unwrap() {
                assert!(k.is_row_contiguous().unwrap());
                assert!(v.is_row_contiguous().unwrap());
                assert!(k.dim(1) < window_size);
                assert!(v.dim(1) < window_size);
            }
            chunks.push(out);
        }
        let refs: Vec<&MlxArray> = chunks.iter().collect();
        let streamed = ops::concatenate(&refs, 2).unwrap();
        assert!(
            max_diff(&full, &streamed) < 1e-4,
            "WindowLimitedTransformer streaming diverged from offline"
        );
    }

    #[test]
    fn test_nlc_fused_snake1d_and_pointwise_gemm_parity() {
        init_mlx();

        // 1. Snake1d NLC `fused_snake1d` vs reference NCL 5-op formula (< 1e-4)
        let x_ncl = ops::random_normal(&[1, 32, 128], Dtype::Float32, 0.0, 2.0, None).unwrap();
        let alpha_ncl = ops::random_normal(&[1, 32, 1], Dtype::Float32, 1.5, 0.4, None)
            .unwrap()
            .abs()
            .unwrap()
            .add(&MlxArray::from_f32(0.1))
            .unwrap();
        let ref_inv = ops::reciprocal(&alpha_ncl.add(&MlxArray::from_f32(1e-9)).unwrap()).unwrap();
        let ref_sin2 = ops::sin(&alpha_ncl.mul(&x_ncl).unwrap())
            .unwrap()
            .square()
            .unwrap();
        let ref_ncl = x_ncl.add(&ref_inv.mul(&ref_sin2).unwrap()).unwrap();

        let snake = Snake1d::from_alpha(alpha_ncl).unwrap();
        let x_nlc = x_ncl.swapaxes(1, 2).unwrap().contiguous().unwrap();
        let got_nlc = snake.forward(&x_nlc).unwrap();
        let got_ncl = got_nlc.swapaxes(1, 2).unwrap();
        let diff_snake = max_diff(&ref_ncl, &got_ncl);
        assert!(
            diff_snake < 1e-4,
            "fused_snake1d NLC diverged from reference: max_diff={diff_snake}"
        );

        // 2. PointwiseConv1d GEMM vs conv1d(k=1) reference (< 1e-4)
        let w_k1 = ops::random_normal(&[24, 1, 16], Dtype::Float32, 0.0, 0.3, None).unwrap();
        let b_k1 = ops::random_normal(&[24], Dtype::Float32, 0.0, 0.2, None).unwrap();
        let x_pw = ops::random_normal(&[2, 37, 16], Dtype::Float32, 0.0, 1.0, None).unwrap();
        let ref_pw = ops::conv1d(&x_pw, &w_k1, 1, 0, 1, 1)
            .unwrap()
            .add(&b_k1)
            .unwrap();
        let pw = PointwiseConv1d::from_folded_conv_weight(w_k1.clone(), Some(b_k1.clone())).unwrap();
        let got_pw = pw.forward(&x_pw).unwrap();
        let diff_pw = max_diff(&ref_pw, &got_pw);
        assert!(
            diff_pw < 1e-4,
            "PointwiseConv1d GEMM diverged from conv1d(k=1): max_diff={diff_pw}"
        );

        // 3. CausalConv1d k=1 GEMM fast path vs conv1d(k=1) reference (< 1e-4)
        let c1 = CausalConv1d::from_folded(w_k1, Some(b_k1), 1, 1, 1, 1).unwrap();
        assert!(c1.weight_k1_t.is_some());
        let got_c1 = c1.forward(&x_pw).unwrap();
        let diff_c1 = max_diff(&ref_pw, &got_c1);
        assert!(
            diff_c1 < 1e-4,
            "CausalConv1d k=1 GEMM diverged from conv1d(k=1): max_diff={diff_c1}"
        );

        // 4. Streaming state slice isolation: dropping huge parent chunk leaves buffer small & detached
        let w_big = ops::random_normal(&[16, 7, 16], Dtype::Float32, 0.0, 0.1, None).unwrap();
        let mut big_conv = CausalConv1d::from_folded(w_big, None, 7, 1, 9, 1).unwrap();
        let big_in = ops::random_normal(&[1, 16_384, 16], Dtype::Float32, 0.0, 1.0, None).unwrap();
        big_in.eval().unwrap();
        let big_ptr = big_in.data_ptr().unwrap();
        let big_out = big_conv.step(&big_in).unwrap();
        let mut states = vec![&big_out];
        big_conv.collect_streaming_states(&mut states);
        eval(&states).unwrap();
        let buf = big_conv.buffer.as_ref().unwrap();
        assert!(buf.is_row_contiguous().unwrap());
        assert_eq!(buf.shape(), vec![1, 54, 16]);
        assert_ne!(
            buf.data_ptr().unwrap(),
            big_ptr,
            "contiguous streaming buffer must not alias parent chunk buffer"
        );

        // 5. DAC RoPE Metal kernel matches reference complex rotation on BF16-rounded freqs_cis
        let x_rope = ops::random_normal(&[2, 11, 4, 16], Dtype::Float32, 0.0, 1.0, None).unwrap();
        let (cos_raw, sin_raw) = precompute_freqs_cos_sin(16, 16, 10_000.0).unwrap();
        // Simulate BF16-quantized checkpoint freqs_cis stored in F32
        let freqs_cis_bf16_in_f32 = ops::stack(&[&cos_raw, &sin_raw], -1)
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap()
            .astype(Dtype::Float32)
            .unwrap();
        let (f_cos, f_sin) = split_freqs_cis(&freqs_cis_bf16_in_f32).unwrap();
        let f_cos_sl = f_cos.slice_axis(0, 3, 14).unwrap();
        let f_sin_sl = f_sin.slice_axis(0, 3, 14).unwrap();
        let got_rope = compiled_apply_rotary_emb(&x_rope, &f_cos_sl, &f_sin_sl).unwrap();

        let x_p = x_rope.reshape(&[2, 11, 4, 8, 2]).unwrap();
        let x0 = x_p.slice_axis(-1, 0, 1).unwrap().squeeze_axis(-1).unwrap();
        let x1 = x_p.slice_axis(-1, 1, 2).unwrap().squeeze_axis(-1).unwrap();
        let fc4 = f_cos_sl.reshape(&[1, 11, 1, 8]).unwrap();
        let fs4 = f_sin_sl.reshape(&[1, 11, 1, 8]).unwrap();
        let o0 = x0
            .mul(&fc4)
            .unwrap()
            .sub(&x1.mul(&fs4).unwrap())
            .unwrap();
        let o1 = x1
            .mul(&fc4)
            .unwrap()
            .add(&x0.mul(&fs4).unwrap())
            .unwrap();
        let ref_rope = ops::stack(&[&o0, &o1], -1)
            .unwrap()
            .reshape(&[2, 11, 4, 16])
            .unwrap();
        assert!(
            max_diff(&ref_rope, &got_rope) < 1e-5,
            "DAC RoPE kernel diverged from reference"
        );

        // 6. VectorQuantize precomputed cb_norm_t/cb_sq_t + NLC encode/decode parity
        let in_w = ops::random_normal(&[8, 1, 16], Dtype::Float32, 0.0, 0.25, None).unwrap();
        let out_w = ops::random_normal(&[16, 1, 8], Dtype::Float32, 0.0, 0.25, None).unwrap();
        let cb = ops::random_normal(&[32, 8], Dtype::Float32, 0.0, 1.0, None).unwrap();
        let vq = VectorQuantize::from_parts(
            32,
            PointwiseConv1d::from_folded_conv_weight(in_w, None).unwrap(),
            PointwiseConv1d::from_folded_conv_weight(out_w, None).unwrap(),
            cb,
        )
        .unwrap();
        let mut w_list = Vec::new();
        vq.collect_weights(&mut w_list);
        assert!(w_list.len() >= 4, "VectorQuantize must collect precomputed cb_norm_t & cb_sq_t");
        eval(&w_list).unwrap();
        let z_nlc = ops::random_normal(&[1, 9, 16], Dtype::Float32, 0.0, 1.0, None).unwrap();
        let (zq, idx) = vq.encode(&z_nlc).unwrap();
        assert_eq!(zq.shape(), vec![1, 9, 16]);
        assert_eq!(idx.shape(), vec![1, 9]);
        let dec = vq.decode_and_project(&idx).unwrap();
        assert!(max_diff(&zq, &dec) < 1e-5);
    }

    #[test]
    fn test_dac_encode_input_enforces_30s_hard_cap() {
        assert!(validate_dac_encode_input(0, FISH_S1_DAC_SAMPLE_RATE).is_err());
        assert!(validate_dac_encode_input(MAX_REF_AUDIO_SAMPLES, FISH_S1_DAC_SAMPLE_RATE).is_ok());
        assert!(
            validate_dac_encode_input(MAX_REF_AUDIO_SAMPLES + 1, FISH_S1_DAC_SAMPLE_RATE).is_err()
        );
        // 10-minute reference audio (which previously exploded DAC conv1 to 6.31 GiB) must fail
        assert!(
            validate_dac_encode_input(
                10 * 60 * FISH_S1_DAC_SAMPLE_RATE as usize,
                FISH_S1_DAC_SAMPLE_RATE
            )
            .is_err()
        );
    }
}
