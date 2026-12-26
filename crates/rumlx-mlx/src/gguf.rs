//! Pure-Rust native GGUF v2/v3 streaming loader, in-memory `tokenizers::Tokenizer`
//! builder (`qwen35`/`qwen4`/`inkling2`/`flint`), exact 5-class tensor router,
//! `F_NOCACHE` <= 32 MiB chunked staging pipeline, and GPU `MDGG0001` three-plane
//! weight repacker.
//!
//! Reuses the zero-GPU [`rumlx_core::gguf_meta::GgufMetadataIndex`] scanner so
//! `rumlx-core` and `rumlx-mlx` share a single metadata representation without
//! circular crate dependencies.

use std::collections::HashSet;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use half::{bf16, f16};
use rumlx_core::gguf_meta::GgufTensorInfo;
pub use rumlx_core::gguf_meta::{
    GgmlType, GgufMetadataIndex, GgufTensorClass, classify_tensor,
};
use tokenizers::decoders::byte_level::ByteLevel as DecoderByteLevel;
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::normalizers::unicode::NFC;
use tokenizers::pre_tokenizers::byte_level::ByteLevel as PreByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::processors::byte_level::ByteLevel as PostByteLevel;
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

use crate::array::{Dtype, MlxArray, eval};
use crate::error::MlxError;
use crate::gguf_tables::{
    KFP4VALUES, KIQ1SGRID, KIQ2SGRID, KIQ2XSGRID, KIQ2XXSGRID, KIQ3SGRID, KIQ3XXSGRID,
    KIQ4NLVALUES,
};
use crate::kernels::gguf::{
    GgufExpertsView, GgufLinearView, GgufOneExpertView, GgufRawEmbedView, gguf_repack,
};
use crate::kernels::make_one_expert_view;
use crate::ops;
use rumlx_core::set_fd_nocache;

impl<'a> From<&'a GgufLinear> for GgufLinearView<'a> {
    #[inline]
    fn from(g: &'a GgufLinear) -> Self {
        Self {
            plane0: &g.plane0,
            plane1: g.plane1.as_ref(),
            meta: &g.meta,
            bias: g.bias.as_ref(),
            fmt_id: g.fmt.id(),
            int8_prefill_whitelisted: g.fmt.is_int8_prefill_whitelisted(),
            in_features: g.in_features,
            out_features: g.out_features,
        }
    }
}

impl<'a> From<&'a GgufExperts> for GgufExpertsView<'a> {
    #[inline]
    fn from(g: &'a GgufExperts) -> Self {
        Self {
            one_expert_views: GgufOneExpertView {
                plane0_view: &g.one_expert_views.plane0_view,
                plane1_view: g.one_expert_views.plane1_view.as_ref(),
                meta_view: &g.one_expert_views.meta_view,
                expert_stride_p0: g.one_expert_views.expert_stride_p0,
                expert_stride_p1: g.one_expert_views.expert_stride_p1,
                expert_stride_meta: g.one_expert_views.expert_stride_meta,
            },
            expert_scales: g.expert_scales.as_ref(),
            fmt_id: g.fmt.id(),
            num_experts: g.num_experts,
            in_features: g.in_features,
            out_features: g.out_features,
        }
    }
}

impl<'a> From<&'a GgufRawEmbedTable> for GgufRawEmbedView<'a> {
    #[inline]
    fn from(t: &'a GgufRawEmbedTable) -> Self {
        Self {
            raw_rows: &t.raw_rows,
            ggml_type: t.ggml_type as u32,
            vocab_size: t.vocab_size,
            embed_dim: t.embed_dim,
            row_bytes: t.row_bytes,
        }
    }
}

/// Hard upper bound on total live staging bytes (host staging + GPU staging `MlxArray`)
/// during `F_NOCACHE` chunked weight streaming: **32 MiB**.
pub const MAX_GGUF_STAGING_BYTES: usize = 32 * 1024 * 1024;

/// Row tile size of the `MDGG0001` planar layout (`QuantFormat.h::QUANT_TILE_ROWS`).
pub const QUANT_TILE_ROWS: usize = 64;

/// Maximum E8M0 exponent allowed by Splash's `quant_mxfp8_scale` (`2^(e - 119)` finite in FP32).
const MAX_MXFP8_EXPONENT: u8 = 246;

// ============================================================================
// MDGG0001 Format Table (matches `QuantFormat.h` verbatim)
// ============================================================================

/// `MDGG0001` planar format identifier matching `3rd/splash/runtime/metal/abi/QuantFormat.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum GgufQuantFormat {
    Q4K = 0,
    Iq4Xs = 1,
    Iq4Nl = 2,
    Q5K = 3,
    Q6K = 4,
    Q3K = 5,
    Q8_0 = 6,
    Iq3S = 7,
    Q2K = 8,
    Iq3Xxs = 9,
    Iq2Xxs = 10,
    Iq2Xs = 11,
    Iq2S = 12,
    Iq1S = 13,
    Iq1M = 14,
    Q4_0 = 15,
    Q4_1 = 16,
    Mxfp4 = 17,
    Pq2_0 = 18,
    Af4G64 = 26,
    Af5G64 = 29,
    Af8G64 = 35,
    Nvfp4 = 37,
    Q5_0 = 39,
    Q5_1 = 40,
    Bf16 = 41,
    F16 = 42,
    Q2_0 = 43,
    Nvfp464 = 44,
    Mxfp8 = 45,
    Bf1664 = 46,
    F1664 = 47,
}

impl GgufQuantFormat {
    /// Numeric `GGUF_FMT_*` ID passed to Metal kernels.
    pub const fn id(self) -> u32 {
        self as u32
    }

    /// Elements per native block expected by `rumlx_gguf_repack`.
    pub const fn block_elements(self) -> usize {
        match self {
            Self::Iq4Nl
            | Self::Q8_0
            | Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Mxfp4
            | Self::Mxfp8 => 32,
            Self::Q2_0 | Self::Af4G64 | Self::Af5G64 | Self::Af8G64 | Self::Nvfp464 | Self::Bf1664 | Self::F1664 => 64,
            Self::Pq2_0 => 128,
            Self::Q4K
            | Self::Iq4Xs
            | Self::Q5K
            | Self::Q6K
            | Self::Q3K
            | Self::Iq3S
            | Self::Q2K
            | Self::Iq3Xxs
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq2S
            | Self::Iq1S
            | Self::Iq1M
            | Self::Nvfp4
            | Self::Bf16
            | Self::F16 => 256,
        }
    }

    /// Bytes per native block expected by `rumlx_gguf_repack`.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Mxfp4 => 17,
            Self::Iq4Nl | Self::Q4_0 | Self::Q2_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Mxfp8 => 33,
            Self::Q8_0 | Self::Pq2_0 => 34,
            Self::Af4G64 => 36,
            Self::Nvfp464 => 40,
            Self::Af5G64 => 44,
            Self::Iq1S => 50,
            Self::Iq1M => 56,
            Self::Iq2Xxs => 66,
            Self::Af8G64 => 68,
            Self::Iq2Xs => 74,
            Self::Iq2S => 82,
            Self::Q2K => 84,
            Self::Iq3Xxs => 98,
            Self::Q3K | Self::Iq3S => 110,
            Self::Bf1664 | Self::F1664 => 128,
            Self::Iq4Xs => 136,
            Self::Q4K => 144,
            Self::Nvfp4 => 148,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Bf16 | Self::F16 => 512,
        }
    }

    /// `plane0` bytes per `(row, 32-element group)`.
    pub const fn plane0_bytes(self) -> usize {
        match self {
            Self::Iq1S | Self::Iq1M => 4,
            Self::Q3K
            | Self::Q2K
            | Self::Iq3Xxs
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq2S
            | Self::Pq2_0
            | Self::Q2_0 => 8,
            Self::Q4K
            | Self::Iq4Xs
            | Self::Iq4Nl
            | Self::Q5K
            | Self::Q6K
            | Self::Iq3S
            | Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Mxfp4
            | Self::Af4G64
            | Self::Af5G64
            | Self::Nvfp4
            | Self::Nvfp464 => 16,
            Self::Q8_0 | Self::Af8G64 | Self::Mxfp8 => 32,
            Self::Bf16 | Self::F16 | Self::Bf1664 | Self::F1664 => 64,
        }
    }

    /// `plane1` bytes per `(row, 32-element group)` (`0` means no `plane1` buffer).
    pub const fn plane1_bytes(self) -> usize {
        match self {
            Self::Iq2Xs => 1,
            Self::Iq2S | Self::Iq1S | Self::Iq1M => 2,
            Self::Q5K | Self::Q3K | Self::Iq3Xxs | Self::Q5_0 | Self::Q5_1 | Self::Af5G64 => 4,
            Self::Q6K => 8,
            _ => 0,
        }
    }

    /// `meta` bytes per `(row, meta_unit)`.
    pub const fn meta_bytes(self) -> usize {
        match self {
            Self::Mxfp4 | Self::Mxfp8 => 1,
            Self::Iq4Nl
            | Self::Q8_0
            | Self::Iq3S
            | Self::Iq3Xxs
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq2S
            | Self::Iq1S
            | Self::Q4_0
            | Self::Q5_0
            | Self::Pq2_0
            | Self::Q2_0 => 2,
            Self::Q4_1
            | Self::Q5_1
            | Self::Af4G64
            | Self::Af5G64
            | Self::Af8G64
            | Self::Bf16
            | Self::F16
            | Self::Bf1664
            | Self::F1664 => 4,
            Self::Iq4Xs | Self::Iq1M | Self::Nvfp464 => 8,
            Self::Q4K | Self::Q5K | Self::Q3K => 16,
            Self::Q6K | Self::Q2K | Self::Nvfp4 => 20,
        }
    }

    /// Number of 32-element groups sharing one `meta` unit.
    pub const fn meta_groups(self) -> usize {
        match self {
            Self::Iq4Nl
            | Self::Q8_0
            | Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Mxfp4
            | Self::Mxfp8 => 1,
            Self::Q2_0 | Self::Af4G64 | Self::Af5G64 | Self::Af8G64 | Self::Nvfp464 | Self::Bf1664 | Self::F1664 => 2,
            Self::Pq2_0 => 4,
            Self::Q4K
            | Self::Iq4Xs
            | Self::Q5K
            | Self::Q6K
            | Self::Q3K
            | Self::Iq3S
            | Self::Q2K
            | Self::Iq3Xxs
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq2S
            | Self::Iq1S
            | Self::Iq1M
            | Self::Nvfp4
            | Self::Bf16
            | Self::F16 => 8,
        }
    }

    /// Canonical Splash/Metal kernel name suffix.
    pub const fn kernel_name(self) -> &'static str {
        match self {
            Self::Q4K => "q4k",
            Self::Iq4Xs => "iq4xs",
            Self::Iq4Nl => "iq4nl",
            Self::Q5K => "q5k",
            Self::Q6K => "q6k",
            Self::Q3K => "q3k",
            Self::Q8_0 => "q80",
            Self::Iq3S => "iq3s",
            Self::Q2K => "q2k",
            Self::Iq3Xxs => "iq3xxs",
            Self::Iq2Xxs => "iq2xxs",
            Self::Iq2Xs => "iq2xs",
            Self::Iq2S => "iq2s",
            Self::Iq1S => "iq1s",
            Self::Iq1M => "iq1m",
            Self::Q4_0 => "q40",
            Self::Q4_1 => "q41",
            Self::Mxfp4 => "mxfp4",
            Self::Pq2_0 => "pq20",
            Self::Af4G64 => "af4g64",
            Self::Af5G64 => "af5g64",
            Self::Af8G64 => "af8g64",
            Self::Nvfp4 => "nvfp4",
            Self::Q5_0 => "q50",
            Self::Q5_1 => "q51",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::Q2_0 => "q20",
            Self::Nvfp464 => "nvfp464",
            Self::Mxfp8 => "mxfp8",
            Self::Bf1664 => "bf1664",
            Self::F1664 => "f1664",
        }
    }

    /// Returns `true` iff this format is in the strict INT8 Prefill whitelist
    /// (`Q8_0`, `AF4G64`, `AF5G64`, `AF8G64`). All other formats (including
    /// `IQ3_XXS`, `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_S`, `IQ3_S`, `BF16`,
    /// `MXFP4`, `NVFP4`) MUST stay on the exact BF16/FP16 dequantized path and
    /// NEVER undergo secondary INT8 quantization.
    pub const fn is_int8_prefill_whitelisted(self) -> bool {
        matches!(self, Self::Q8_0 | Self::Af4G64 | Self::Af5G64 | Self::Af8G64)
    }

    /// Resolves the `MDGG0001` format for a GGML tensor type and row width `in_features`.
    pub fn from_ggml_type(ggml_type: GgmlType, in_features: usize) -> Result<Self, MlxError> {
        let fmt = match ggml_type {
            GgmlType::Q4K => Self::Q4K,
            GgmlType::IQ4XS => Self::Iq4Xs,
            GgmlType::IQ4NL => Self::Iq4Nl,
            GgmlType::Q5K => Self::Q5K,
            GgmlType::Q6K => Self::Q6K,
            GgmlType::Q3K => Self::Q3K,
            GgmlType::Q8_0 => Self::Q8_0,
            GgmlType::IQ3S => Self::Iq3S,
            GgmlType::Q2K => Self::Q2K,
            GgmlType::IQ3XXS => Self::Iq3Xxs,
            GgmlType::IQ2XXS => Self::Iq2Xxs,
            GgmlType::IQ2XS => Self::Iq2Xs,
            GgmlType::IQ2S => Self::Iq2S,
            GgmlType::IQ1S => Self::Iq1S,
            GgmlType::IQ1M => Self::Iq1M,
            GgmlType::Q4_0 => Self::Q4_0,
            GgmlType::Q4_1 => Self::Q4_1,
            GgmlType::Q5_0 => Self::Q5_0,
            GgmlType::Q5_1 => Self::Q5_1,
            GgmlType::MXFP4 => Self::Mxfp4,
            GgmlType::PQ2_0 => Self::Pq2_0,
            GgmlType::Q2_0 => Self::Q2_0,
            GgmlType::NVFP4 => {
                if in_features.is_multiple_of(256) {
                    Self::Nvfp4
                } else if in_features.is_multiple_of(64) {
                    Self::Nvfp464
                } else {
                    return Err(MlxError::InvalidArg(format!(
                        "NVFP4 in_features={in_features} must be divisible by 64"
                    )));
                }
            }
            GgmlType::BF16 => {
                if in_features.is_multiple_of(256) {
                    Self::Bf16
                } else if in_features.is_multiple_of(64) {
                    Self::Bf1664
                } else {
                    return Err(MlxError::InvalidArg(format!(
                        "BF16 MDGG0001 in_features={in_features} must be divisible by 64"
                    )));
                }
            }
            GgmlType::F16 => {
                if in_features.is_multiple_of(256) {
                    Self::F16
                } else if in_features.is_multiple_of(64) {
                    Self::F1664
                } else {
                    return Err(MlxError::InvalidArg(format!(
                        "F16 MDGG0001 in_features={in_features} must be divisible by 64"
                    )));
                }
            }
            other => {
                return Err(MlxError::InvalidArg(format!(
                    "GGML type {} does not support MDGG0001 planar repack",
                    other.name()
                )));
            }
        };
        if in_features == 0 || !in_features.is_multiple_of(fmt.block_elements()) {
            return Err(MlxError::InvalidArg(format!(
                "in_features={in_features} must be a positive multiple of {} for {:?}",
                fmt.block_elements(),
                fmt
            )));
        }
        Ok(fmt)
    }
}

// ============================================================================
// GPU Planar Weight Carriers, Raw Embeddings, SSD Handles & Staging Stats
// ============================================================================

/// Telemetry recorded by chunked `F_NOCACHE` streaming repack operations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GgufStagingStats {
    pub peak_host_bytes: usize,
    pub peak_gpu_bytes: usize,
    pub peak_total_bytes: usize,
    pub chunks_processed: usize,
}

/// 2D quantized (or 16-bit) projection matrix stored in GPU `MDGG0001` three-plane layout.
#[derive(Debug, Clone)]
pub struct GgufLinear {
    /// `[out_features / 64, in_features / 32, 64, plane0_bytes]`, `UInt8`.
    pub plane0: MlxArray,
    /// `[out_features / 64, in_features / 32, 64, plane1_bytes]`, `UInt8`, or `None`.
    pub plane1: Option<MlxArray>,
    /// `[out_features / 64, (in_features / 32) / meta_groups, 64, meta_bytes]`, `UInt8`.
    pub meta: MlxArray,
    pub fmt: GgufQuantFormat,
    pub in_features: usize,
    pub out_features: usize,
    pub bias: Option<MlxArray>,
}

impl GgufLinear {
    /// Real-time Metal 3.2 / Metal 4.0 NAX forward projection `y = x @ W^T [+ bias]`.
    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        crate::kernels::gguf::gguf_linear_forward(self, x)
    }

    pub fn in_features(&self) -> i32 {
        self.in_features as i32
    }

    pub fn out_features(&self) -> i32 {
        self.out_features as i32
    }

    /// Collects all underlying MLX weight/bias arrays for batched load-time `eval()`.
    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.plane0);
        if let Some(p1) = &self.plane1 {
            out.push(p1);
        }
        out.push(&self.meta);
        if let Some(b) = &self.bias {
            out.push(b);
        }
    }

    /// Evaluates all underlying MLX weight/bias arrays.
    pub fn eval_weights(&self) -> Result<(), MlxError> {
        let mut arrs = Vec::with_capacity(4);
        self.collect_eval_arrays(&mut arrs);
        eval(&arrs)
    }

    /// Returns the preferred activation dtype (matches bias dtype if present, else `BFloat16`).
    pub fn activation_dtype(&self) -> Dtype {
        self.bias
            .as_ref()
            .map(MlxArray::dtype)
            .unwrap_or(Dtype::BFloat16)
    }

    /// Concatenates homogeneous `GgufLinear` layers (same `fmt`, `in_features`, and bias presence)
    /// along `axis=0` (output tile dimension).
    pub fn concat_out_features(layers: &[&GgufLinear]) -> Result<Self, MlxError> {
        if layers.is_empty() {
            return Err(MlxError::InvalidArg(
                "GgufLinear::concat_out_features requires at least one layer".into(),
            ));
        }
        let first = layers[0];
        let has_bias = first.bias.is_some();
        let has_p1 = first.plane1.is_some();
        let mut total_out = 0usize;
        for l in layers {
            if l.fmt != first.fmt
                || l.in_features != first.in_features
                || l.bias.is_some() != has_bias
                || l.plane1.is_some() != has_p1
            {
                return Err(MlxError::InvalidArg(
                    "GgufLinear::concat_out_features requires homogeneous fmt, in_features, plane1, and bias"
                        .into(),
                ));
            }
            total_out += l.out_features;
        }
        let p0_refs: Vec<&MlxArray> = layers.iter().map(|l| &l.plane0).collect();
        let plane0 = ops::concatenate(&p0_refs, 0)?.contiguous()?;
        let plane1 = if has_p1 {
            let p1_refs: Vec<&MlxArray> = layers
                .iter()
                .map(|l| l.plane1.as_ref().unwrap())
                .collect();
            Some(ops::concatenate(&p1_refs, 0)?.contiguous()?)
        } else {
            None
        };
        let meta_refs: Vec<&MlxArray> = layers.iter().map(|l| &l.meta).collect();
        let meta = ops::concatenate(&meta_refs, 0)?.contiguous()?;
        let bias = if has_bias {
            let b_refs: Vec<&MlxArray> = layers.iter().map(|l| l.bias.as_ref().unwrap()).collect();
            Some(ops::concatenate(&b_refs, 0)?.contiguous()?)
        } else {
            None
        };
        Ok(Self {
            plane0,
            plane1,
            meta,
            fmt: first.fmt,
            in_features: first.in_features,
            out_features: total_out,
            bias,
        })
    }
}

/// Zero-copy 1-expert view over a stacked 3D [`GgufExperts`] bank, shrinking
/// MLX `data_size()` to a single expert to prevent 50 MiB command-buffer auto-flushes.
#[derive(Debug, Clone)]
pub struct GgufOneExpertViews {
    pub plane0_view: MlxArray,
    pub plane1_view: Option<MlxArray>,
    pub meta_view: MlxArray,
    pub expert_stride_p0: u64,
    pub expert_stride_p1: u64,
    pub expert_stride_meta: u64,
}

/// 3D MoE expert stack (`[E, N, K]` logical) stored in GPU `MDGG0001` three-plane layout.
#[derive(Debug, Clone)]
pub struct GgufExperts {
    /// `[num_experts, out_features / 64, in_features / 32, 64, plane0_bytes]`, `UInt8`.
    pub plane0: MlxArray,
    /// `[num_experts, out_features / 64, in_features / 32, 64, plane1_bytes]`, `UInt8`, or `None`.
    pub plane1: Option<MlxArray>,
    /// `[num_experts, out_features / 64, (in_features / 32) / meta_groups, 64, meta_bytes]`, `UInt8`.
    pub meta: MlxArray,
    pub fmt: GgufQuantFormat,
    pub num_experts: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub one_expert_views: GgufOneExpertViews,
    /// Optional per-expert `F32` `[num_experts]` scale from companion `<stem>.scale`
    /// for non-`NVFP4` 3D MoE tensors (`NVFP4` folds `<stem>.scale` directly into `meta`).
    pub expert_scales: Option<MlxArray>,
}

impl GgufExperts {
    /// Returns a zero-copy [`GgufLinear`] view of expert `expert_idx`.
    pub fn expert_linear(&self, expert_idx: usize) -> Result<GgufLinear, MlxError> {
        if expert_idx >= self.num_experts {
            return Err(MlxError::InvalidArg(format!(
                "expert_idx {expert_idx} out of bounds for num_experts {}",
                self.num_experts
            )));
        }
        let tiles = (self.out_features / QUANT_TILE_ROWS) as i32;
        let groups = (self.in_features / 32) as i32;
        let meta_units = (groups as usize / self.fmt.meta_groups()) as i32;
        let e = expert_idx as i32;

        let p0 = self.plane0.slice_axis(0, e, e + 1)?.reshape(&[
            tiles,
            groups,
            QUANT_TILE_ROWS as i32,
            self.fmt.plane0_bytes() as i32,
        ])?;
        let p1 = match &self.plane1 {
            Some(arr) => Some(arr.slice_axis(0, e, e + 1)?.reshape(&[
                tiles,
                groups,
                QUANT_TILE_ROWS as i32,
                self.fmt.plane1_bytes() as i32,
            ])?),
            None => None,
        };
        let meta = self.meta.slice_axis(0, e, e + 1)?.reshape(&[
            tiles,
            meta_units,
            QUANT_TILE_ROWS as i32,
            self.fmt.meta_bytes() as i32,
        ])?;

        Ok(GgufLinear {
            plane0: p0,
            plane1: p1,
            meta,
            fmt: self.fmt,
            in_features: self.in_features,
            out_features: self.out_features,
            bias: None,
        })
    }
}

/// `RawEmbedRows`: quantized token embedding table (e.g. `token_embd.weight` in `IQ3_S`)
/// kept in native GGML row bytes `[vocab_size, row_bytes]` (`UInt8`) for on-the-fly gather.
#[derive(Debug, Clone)]
pub struct GgufRawEmbedTable {
    pub raw_rows: MlxArray,
    pub ggml_type: GgmlType,
    pub vocab_size: usize,
    pub embed_dim: usize,
    pub row_bytes: usize,
}

/// Real-time GGUF token embedding carrier backed by [`GgufRawEmbedTable`] (`RawEmbedRows`),
/// performing on-the-fly Metal 3.2 row dequantization (`gguf_embed_gather`) without
/// ever materializing a dense `[vocab_size, embed_dim]` table in GPU memory.
#[derive(Debug, Clone)]
pub struct GgufEmbedding {
    pub table: GgufRawEmbedTable,
    /// Output activation dtype produced by [`Self::forward`] (defaults to `Dtype::BFloat16`).
    pub out_dtype: Dtype,
    /// Optional tied `MDGG0001` linear carrier for [`Self::as_linear`].
    pub tied_linear: Option<GgufLinear>,
}

impl GgufEmbedding {
    /// Wraps a [`GgufRawEmbedTable`] with default `BFloat16` output activations.
    pub fn from_raw_table(table: GgufRawEmbedTable) -> Self {
        Self {
            table,
            out_dtype: Dtype::BFloat16,
            tied_linear: None,
        }
    }

    /// Configures the output activation dtype (`BFloat16`, `Float16`, or `Float32`).
    pub fn with_dtype(mut self, out_dtype: Dtype) -> Self {
        self.out_dtype = out_dtype;
        self
    }

    /// Attaches a tied `MDGG0001` linear projection carrier for [`Self::as_linear`].
    pub fn with_tied_linear(mut self, linear: GgufLinear) -> Self {
        self.tied_linear = Some(linear);
        self
    }

    pub fn forward(&self, indices: &MlxArray) -> Result<MlxArray, MlxError> {
        crate::kernels::gguf::gguf_embed_gather(&self.table, indices, self.out_dtype)
    }

    pub fn as_linear(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        if let Some(lin) = &self.tied_linear {
            lin.forward(x)
        } else {
            Err(MlxError::InvalidArg(
                "GgufEmbedding::as_linear requires a tied GgufLinear carrier (attach via with_tied_linear)"
                    .into(),
            ))
        }
    }

    pub fn activation_dtype(&self) -> Dtype {
        self.out_dtype
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.table.raw_rows);
        if let Some(lin) = &self.tied_linear {
            lin.collect_eval_arrays(out);
        }
    }

    pub fn eval_weights(&self) -> Result<(), MlxError> {
        let mut arrs = Vec::with_capacity(5);
        self.collect_eval_arrays(&mut arrs);
        eval(&arrs)
    }
}

/// `SsdStreamingRows`: disk-resident GGML table (e.g., 26.822 GiB `per_layer_token_embd.weight`)
/// backed by an `F_NOCACHE` file handle, absolute byte offset, and exact row stride.
#[derive(Debug, Clone)]
pub struct GgufSsdTableHandle {
    pub name: String,
    pub shard_path: PathBuf,
    file: Arc<File>,
    pub ggml_type: GgmlType,
    pub file_offset: u64,
    pub byte_len: u64,
    pub num_rows: u64,
    pub row_dim: u64,
    pub row_bytes: u64,
}

impl GgufSsdTableHandle {
    /// Reads the raw GGML bytes for `row_idx` via thread-safe `pread` (`F_NOCACHE`).
    pub fn read_row_bytes(&self, row_idx: u64, dst: &mut [u8]) -> Result<(), MlxError> {
        if row_idx >= self.num_rows {
            return Err(MlxError::InvalidArg(format!(
                "SSD row_idx {row_idx} out of bounds for `{}` (num_rows={})",
                self.name, self.num_rows
            )));
        }
        if dst.len() as u64 != self.row_bytes {
            return Err(MlxError::ShapeMismatch(format!(
                "SSD row buffer length {} != row_bytes {} for `{}`",
                dst.len(),
                self.row_bytes,
                self.name
            )));
        }
        let off = self
            .file_offset
            .checked_add(row_idx.checked_mul(self.row_bytes).ok_or_else(|| {
                MlxError::InvalidArg("SSD row offset overflow".into())
            })?)
            .ok_or_else(|| MlxError::InvalidArg("SSD file offset overflow".into()))?;
        self.file.read_exact_at(dst, off)?;
        Ok(())
    }

    /// Reads raw bytes at `rel_byte_offset` within this SSD table via thread-safe `pread` (`F_NOCACHE`).
    pub fn read_range_bytes(&self, rel_byte_offset: u64, dst: &mut [u8]) -> Result<(), MlxError> {
        let end = rel_byte_offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| MlxError::InvalidArg("SSD range offset overflow".into()))?;
        if end > self.byte_len {
            return Err(MlxError::InvalidArg(format!(
                "SSD read range [{rel_byte_offset}..{end}] exceeds byte_len {} for `{}`",
                self.byte_len, self.name
            )));
        }
        let off = self
            .file_offset
            .checked_add(rel_byte_offset)
            .ok_or_else(|| MlxError::InvalidArg("SSD file offset overflow".into()))?;
        self.file.read_exact_at(dst, off)?;
        Ok(())
    }

    /// Reads and dequantizes a single row from SSD directly into FP32 values.
    pub fn dequantize_row_f32(&self, row_idx: u64) -> Result<Vec<f32>, MlxError> {
        let mut raw = vec![0u8; self.row_bytes as usize];
        self.read_row_bytes(row_idx, &mut raw)?;
        let mut out = vec![0.0f32; self.row_dim as usize];
        dequantize_ggml_row_f32(self.ggml_type, &raw, self.row_dim as usize, &mut out)?;
        Ok(out)
    }
}

/// Row-wise reverse permutation (`tiled -> grouped`) applied while streaming a
/// quantized GGUF projection matrix into `MDGG0001` planar tiles without
/// dequantizing or exceeding the 32 MiB staging cap.
///
/// For destination row `row >= from_row`, grouped V-head
/// `h = (row - from_row) / head_rows` pulls from GGUF tiled V-head
/// `src_h = (h % ratio) * num_k_heads + (h / ratio)`, where
/// `ratio = num_v_heads / num_k_heads`. Rows `< from_row` stay identity-mapped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufTiledVHeadRowOrder {
    pub from_row: usize,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub head_rows: usize,
}

impl GgufTiledVHeadRowOrder {
    pub fn validate(&self, total_rows: usize) -> Result<(), MlxError> {
        if self.num_k_heads == 0
            || self.num_v_heads == 0
            || self.head_rows == 0
            || !self.num_v_heads.is_multiple_of(self.num_k_heads)
        {
            return Err(MlxError::InvalidArg(format!(
                "invalid GgufTiledVHeadRowOrder: {self:?}"
            )));
        }
        let needed = self
            .from_row
            .checked_add(self.num_v_heads * self.head_rows)
            .ok_or_else(|| MlxError::InvalidArg("GgufTiledVHeadRowOrder overflow".into()))?;
        if needed > total_rows {
            return Err(MlxError::ShapeMismatch(format!(
                "GgufTiledVHeadRowOrder requires {needed} rows, tensor has {total_rows}"
            )));
        }
        Ok(())
    }

    #[inline]
    pub fn source_row(&self, dst_row: usize) -> usize {
        if dst_row < self.from_row {
            return dst_row;
        }
        let rel = dst_row - self.from_row;
        let h = rel / self.head_rows;
        if h >= self.num_v_heads {
            return dst_row;
        }
        let in_head = rel % self.head_rows;
        let ratio = self.num_v_heads / self.num_k_heads;
        let src_h = (h % ratio) * self.num_k_heads + (h / ratio);
        self.from_row + src_h * self.head_rows + in_head
    }
}

/// Unified loaded tensor representation matching the 5-class routing contract.
#[derive(Debug, Clone)]
pub enum GgufLoadedTensor {
    MdggLinear(GgufLinear),
    MdggExperts(GgufExperts),
    SmallQuantDequant(MlxArray),
    NativeFloat(MlxArray),
    RawEmbedRows(GgufRawEmbedTable),
    SsdStreamingRows(GgufSsdTableHandle),
}

// ============================================================================
// GgufArchive: Reusable Metadata + F_NOCACHE Shard Pool + Tokenizer + Loader
// ============================================================================

/// High-level GGUF archive built on [`GgufMetadataIndex`] with `F_NOCACHE` shard
/// file descriptors, in-memory `tokenizers::Tokenizer` construction, and 5-class
/// streaming tensor loading under a strict 32 MiB staging ceiling.
pub struct GgufArchive {
    index: GgufMetadataIndex,
    shard_files: Vec<Arc<File>>,
    mmproj_file: Option<Arc<File>>,
    max_staging_bytes: usize,
}

impl GgufArchive {
    /// Opens a single GGUF file, split shard, or directory (reusing [`GgufMetadataIndex`]).
    /// Shard handles are immediately configured with macOS `F_NOCACHE`.
    pub fn open(path: &Path) -> Result<Self, MlxError> {
        let index = GgufMetadataIndex::open_dir_or_file(path)?;
        Self::from_index(index)
    }

    /// Constructs a [`GgufArchive`] from an already-scanned [`GgufMetadataIndex`].
    pub fn from_index(index: GgufMetadataIndex) -> Result<Self, MlxError> {
        let mut shard_files = Vec::with_capacity(index.shards.len());
        for shard in &index.shards {
            let file = File::open(&shard.path)?;
            set_fd_nocache(&file);
            shard_files.push(Arc::new(file));
        }
        let mmproj_file = if let Some(mm) = &index.mmproj {
            let file = File::open(&mm.path)?;
            set_fd_nocache(&file);
            Some(Arc::new(file))
        } else {
            None
        };
        Ok(Self {
            index,
            shard_files,
            mmproj_file,
            max_staging_bytes: MAX_GGUF_STAGING_BYTES,
        })
    }

    /// Overrides the staging ceiling (clamped to [`MAX_GGUF_STAGING_BYTES`]).
    pub fn with_max_staging_bytes(mut self, bytes: usize) -> Self {
        self.max_staging_bytes = bytes.clamp(1024 * 1024, MAX_GGUF_STAGING_BYTES);
        self
    }

    pub fn index(&self) -> &GgufMetadataIndex {
        &self.index
    }

    pub fn classify(&self, name: &str) -> Result<GgufTensorClass, MlxError> {
        let info = self.require_tensor(name)?;
        Ok(classify_tensor(info))
    }

    fn require_tensor(&self, name: &str) -> Result<&GgufTensorInfo, MlxError> {
        self.index.tensor(name).ok_or_else(|| {
            MlxError::InvalidArg(format!("GGUF tensor not found: `{name}`"))
        })
    }

    /// Reads an optional companion `<stem>.scale` (`F32`) tensor for `<stem>.weight`.
    /// Validates `expected_count` (`1` for 2D projections, `E` for 3D `[K, N, E]` MoE stacks).
    /// Returns `Ok(None)` if `<stem>.scale` is absent.
    pub fn read_companion_scales(
        &self,
        weight_name: &str,
        expected_count: usize,
    ) -> Result<Option<Vec<f32>>, MlxError> {
        let Some(stem) = weight_name.strip_suffix(".weight") else {
            return Ok(None);
        };
        let scale_name = format!("{stem}.scale");
        let Some(scale_info) = self.index.tensor(&scale_name) else {
            return Ok(None);
        };
        if scale_info.ggml_type != GgmlType::F32 {
            return Err(MlxError::InvalidArg(format!(
                "GGUF companion scale `{scale_name}` must be F32, got {}",
                scale_info.ggml_type.name()
            )));
        }
        let elems: u64 = scale_info
            .dims
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                MlxError::InvalidArg(format!("companion scale `{scale_name}` dims overflow"))
            })?;
        if elems != expected_count as u64 {
            return Err(MlxError::ShapeMismatch(format!(
                "GGUF companion scale `{scale_name}` has {elems} elements, expected {expected_count} for `{weight_name}`"
            )));
        }
        let byte_len = expected_count
            .checked_mul(4)
            .ok_or_else(|| MlxError::InvalidArg("companion scale byte_len overflow".into()))?;
        if scale_info.byte_len != byte_len as u64 {
            return Err(MlxError::ShapeMismatch(format!(
                "GGUF companion scale `{scale_name}` byte_len {} != expected {byte_len}",
                scale_info.byte_len
            )));
        }
        let mut buf = vec![0u8; byte_len];
        let file = &self.shard_files[scale_info.shard_index];
        file.read_exact_at(&mut buf, scale_info.file_offset)?;
        let scales = buf
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Ok(Some(scales))
    }

    /// Constructs a `tokenizers::Tokenizer` entirely in memory from the GGUF
    /// `tokenizer.ggml.*` KV arrays, supporting `qwen35`, `qwen4`, `inkling2`,
    /// and `flint` BPE profiles (matching `3rd/omlx/omlx/gguf.py`).
    pub fn build_tokenizer(&self) -> Result<Tokenizer, MlxError> {
        build_tokenizer_from_index(&self.index)
    }

    /// Loads any main-model tensor according to its exact 5-class routing.
    ///
    /// Small quantized projections default to `Dtype::BFloat16` (or `Float32`
    /// for 4-row `hc_*_inject` tensors, matching §5.1).
    pub fn load_tensor(&self, name: &str) -> Result<GgufLoadedTensor, MlxError> {
        let info = self.require_tensor(name)?;
        match classify_tensor(info) {
            GgufTensorClass::MdggPlanar => {
                if info.dims.len() == 3 {
                    Ok(GgufLoadedTensor::MdggExperts(self.load_mdgg_experts(name)?))
                } else {
                    Ok(GgufLoadedTensor::MdggLinear(self.load_mdgg_linear(name)?))
                }
            }
            GgufTensorClass::SmallQuantDequant => {
                let dtype = if info.name.contains("hc_") && info.name.contains("_inject") {
                    Dtype::Float32
                } else {
                    Dtype::BFloat16
                };
                Ok(GgufLoadedTensor::SmallQuantDequant(
                    self.load_small_quant_dequant(name, dtype)?,
                ))
            }
            GgufTensorClass::NativeFloat => {
                Ok(GgufLoadedTensor::NativeFloat(self.load_native_float(name)?))
            }
            GgufTensorClass::RawEmbedRows => {
                Ok(GgufLoadedTensor::RawEmbedRows(self.load_raw_embed_rows(name)?))
            }
            GgufTensorClass::SsdStreamingRows => Ok(GgufLoadedTensor::SsdStreamingRows(
                self.open_ssd_streaming_rows(name)?,
            )),
        }
    }

    /// Streams a 2D tensor (`[K, N]` in GGUF) through `F_NOCACHE` <= 32 MiB staging
    /// and GPU `gguf_repack.metal` into an `MDGG0001` [`GgufLinear`].
    pub fn load_mdgg_linear(&self, name: &str) -> Result<GgufLinear, MlxError> {
        Ok(self.load_mdgg_linear_with_stats(name)?.0)
    }

    /// Same as [`Self::load_mdgg_linear`], also returning measured [`GgufStagingStats`].
    pub fn load_mdgg_linear_with_stats(
        &self,
        name: &str,
    ) -> Result<(GgufLinear, GgufStagingStats), MlxError> {
        let info = self.require_tensor(name)?;
        if info.dims.len() != 2 {
            return Err(MlxError::ShapeMismatch(format!(
                "load_mdgg_linear expects 2-D tensor `[K, N]`, got `{name}` dims={:?}",
                info.dims
            )));
        }
        let k = info.dims[0] as usize;
        let n = info.dims[1] as usize;
        if n == 0 || !n.is_multiple_of(QUANT_TILE_ROWS) {
            return Err(MlxError::ShapeMismatch(format!(
                "load_mdgg_linear requires N multiple of 64, got `{name}` N={n}"
            )));
        }
        let fmt = GgufQuantFormat::from_ggml_type(info.ggml_type, k)?;
        let companion_scales = self.read_companion_scales(name, 1)?;
        let nvfp4_scales = if info.ggml_type == GgmlType::NVFP4 {
            companion_scales.as_deref().map(|s| (s, n))
        } else {
            None
        };
        let file = &self.shard_files[info.shard_index];
        let (p0, p1, meta, stats) = repack_file_rows_to_mdgg(
            file,
            info.file_offset,
            info.ggml_type,
            fmt,
            k,
            n,
            self.max_staging_bytes,
            nvfp4_scales,
        )?;
        Ok((
            GgufLinear {
                plane0: p0,
                plane1: p1,
                meta,
                fmt,
                in_features: k,
                out_features: n,
                bias: None,
            },
            stats,
        ))
    }

    /// Streams a 2D tensor (`[K, N]` in GGUF) through `F_NOCACHE` <= 32 MiB staging
    /// while applying a `tiled -> grouped` V-head row reverse permutation (`order`)
    /// directly in native GGML row bytes before GPU `MDGG0001` repacking.
    pub fn load_mdgg_linear_permuted(
        &self,
        name: &str,
        order: GgufTiledVHeadRowOrder,
    ) -> Result<GgufLinear, MlxError> {
        let info = self.require_tensor(name)?;
        if info.dims.len() != 2 {
            return Err(MlxError::ShapeMismatch(format!(
                "load_mdgg_linear_permuted expects 2-D tensor `[K, N]`, got `{name}` dims={:?}",
                info.dims
            )));
        }
        let k = info.dims[0] as usize;
        let n = info.dims[1] as usize;
        if n == 0 || !n.is_multiple_of(QUANT_TILE_ROWS) {
            return Err(MlxError::ShapeMismatch(format!(
                "load_mdgg_linear_permuted requires N multiple of 64, got `{name}` N={n}"
            )));
        }
        order.validate(n)?;
        let fmt = GgufQuantFormat::from_ggml_type(info.ggml_type, k)?;
        let companion_scales = self.read_companion_scales(name, 1)?;
        let nvfp4_scales = if info.ggml_type == GgmlType::NVFP4 {
            companion_scales.as_deref().map(|s| (s, n))
        } else {
            None
        };
        let file = &self.shard_files[info.shard_index];
        let (p0, p1, meta, _stats) = repack_file_rows_to_mdgg_permuted(
            file,
            info.file_offset,
            info.ggml_type,
            fmt,
            k,
            n,
            self.max_staging_bytes,
            order,
            nvfp4_scales,
        )?;
        Ok(GgufLinear {
            plane0: p0,
            plane1: p1,
            meta,
            fmt,
            in_features: k,
            out_features: n,
            bias: None,
        })
    }

    /// Streams a contiguous row slice `[row_start .. row_start + row_count)` of a 2D tensor
    /// (`[K, N_total]` in GGUF, e.g. `llama.cpp` fused `attn_qkv_gate.weight`) through
    /// `F_NOCACHE` <= 32 MiB staging with optional `tiled -> grouped` V-head permutation
    /// directly into an `MDGG0001` [`GgufLinear`].
    pub fn load_mdgg_linear_row_range_permuted(
        &self,
        name: &str,
        row_start: usize,
        row_count: usize,
        order: Option<GgufTiledVHeadRowOrder>,
    ) -> Result<GgufLinear, MlxError> {
        let info = self.require_tensor(name)?;
        if info.dims.len() != 2 {
            return Err(MlxError::ShapeMismatch(format!(
                "load_mdgg_linear_row_range_permuted expects 2-D tensor `[K, N]`, got `{name}` dims={:?}",
                info.dims
            )));
        }
        let k = info.dims[0] as usize;
        let n_total = info.dims[1] as usize;
        if row_count == 0
            || !row_count.is_multiple_of(QUANT_TILE_ROWS)
            || row_start.checked_add(row_count).is_none_or(|end| end > n_total)
        {
            return Err(MlxError::ShapeMismatch(format!(
                "load_mdgg_linear_row_range_permuted invalid slice [{row_start}..+{row_count}) for `{name}` N={n_total}"
            )));
        }
        if let Some(ord) = order {
            ord.validate(row_count)?;
        }
        let fmt = GgufQuantFormat::from_ggml_type(info.ggml_type, k)?;
        let src_row_bytes = info.ggml_type.row_bytes(k as u64)?;
        let slice_offset = info
            .file_offset
            .checked_add((row_start as u64).checked_mul(src_row_bytes).ok_or_else(|| {
                MlxError::InvalidArg("GGUF row-range byte offset overflow".into())
            })?)
            .ok_or_else(|| MlxError::InvalidArg("GGUF row-range file offset overflow".into()))?;
        let companion_scales = self.read_companion_scales(name, 1)?;
        let nvfp4_scales = if info.ggml_type == GgmlType::NVFP4 {
            companion_scales.as_deref().map(|s| (s, row_count))
        } else {
            None
        };
        let file = &self.shard_files[info.shard_index];
        let (p0, p1, meta, _stats) = match order {
            Some(ord) => repack_file_rows_to_mdgg_permuted(
                file,
                slice_offset,
                info.ggml_type,
                fmt,
                k,
                row_count,
                self.max_staging_bytes,
                ord,
                nvfp4_scales,
            )?,
            None => repack_file_rows_to_mdgg(
                file,
                slice_offset,
                info.ggml_type,
                fmt,
                k,
                row_count,
                self.max_staging_bytes,
                nvfp4_scales,
            )?,
        };
        Ok(GgufLinear {
            plane0: p0,
            plane1: p1,
            meta,
            fmt,
            in_features: k,
            out_features: row_count,
            bias: None,
        })
    }

    /// Streams a 3D MoE expert stack (`[K, N, E]` in GGUF -> logical `[E, N, K]`)
    /// through `F_NOCACHE` <= 32 MiB staging and GPU `gguf_repack.metal`.
    ///
    /// Automatically detects 16-bit (`BF16`/`F16`) expert stacks that are losslessly
    /// representable in `MXFP8` and converts them to [`GgufQuantFormat::Mxfp8`].
    pub fn load_mdgg_experts(&self, name: &str) -> Result<GgufExperts, MlxError> {
        Ok(self.load_mdgg_experts_with_stats(name)?.0)
    }

    /// Same as [`Self::load_mdgg_experts`], also returning measured [`GgufStagingStats`].
    pub fn load_mdgg_experts_with_stats(
        &self,
        name: &str,
    ) -> Result<(GgufExperts, GgufStagingStats), MlxError> {
        let info = self.require_tensor(name)?;
        if info.dims.len() != 3 {
            return Err(MlxError::ShapeMismatch(format!(
                "load_mdgg_experts expects 3-D tensor `[K, N, E]`, got `{name}` dims={:?}",
                info.dims
            )));
        }
        let k = info.dims[0] as usize;
        let n = info.dims[1] as usize;
        let e = info.dims[2] as usize;
        if e == 0 || n == 0 || !n.is_multiple_of(QUANT_TILE_ROWS) {
            return Err(MlxError::ShapeMismatch(format!(
                "load_mdgg_experts requires E>0 and N multiple of 64, got `{name}` dims={:?}",
                info.dims
            )));
        }
        let file = &self.shard_files[info.shard_index];
        let total_rows = e
            .checked_mul(n)
            .ok_or_else(|| MlxError::InvalidArg("MoE total_rows overflow".into()))?;

        let fmt = if matches!(info.ggml_type, GgmlType::BF16 | GgmlType::F16)
            && k.is_multiple_of(32)
            && is_file_lossless_mxfp8(file, info.file_offset, info.ggml_type, total_rows, k)?
        {
            GgufQuantFormat::Mxfp8
        } else {
            GgufQuantFormat::from_ggml_type(info.ggml_type, k)?
        };

        let companion_scales = self.read_companion_scales(name, e)?;
        let nvfp4_scales = if info.ggml_type == GgmlType::NVFP4 {
            companion_scales.as_deref().map(|s| (s, n))
        } else {
            None
        };

        let (p0_flat, p1_flat, meta_flat, stats) = repack_file_rows_to_mdgg(
            file,
            info.file_offset,
            info.ggml_type,
            fmt,
            k,
            total_rows,
            self.max_staging_bytes,
            nvfp4_scales,
        )?;

        let tiles = (n / QUANT_TILE_ROWS) as i32;
        let groups = (k / 32) as i32;
        let meta_units = (groups as usize / fmt.meta_groups()) as i32;

        let plane0 = p0_flat.reshape(&[
            e as i32,
            tiles,
            groups,
            QUANT_TILE_ROWS as i32,
            fmt.plane0_bytes() as i32,
        ])?;
        let plane1 = match p1_flat {
            Some(arr) => Some(arr.reshape(&[
                e as i32,
                tiles,
                groups,
                QUANT_TILE_ROWS as i32,
                fmt.plane1_bytes() as i32,
            ])?),
            None => None,
        };
        let meta = meta_flat.reshape(&[
            e as i32,
            tiles,
            meta_units,
            QUANT_TILE_ROWS as i32,
            fmt.meta_bytes() as i32,
        ])?;
        eval(&[&plane0, &meta])?;
        if let Some(p1) = &plane1 {
            eval(&[p1])?;
        }

        let plane0_view = make_one_expert_view(&plane0)?;
        let plane1_view = match &plane1 {
            Some(arr) => Some(make_one_expert_view(arr)?),
            None => None,
        };
        let meta_view = make_one_expert_view(&meta)?;

        let expert_stride_p0 = (n as u64) * (groups as u64) * (fmt.plane0_bytes() as u64);
        let expert_stride_p1 = (n as u64) * (groups as u64) * (fmt.plane1_bytes() as u64);
        let expert_stride_meta = (n as u64) * (meta_units as u64) * (fmt.meta_bytes() as u64);

        let expert_scales = if info.ggml_type != GgmlType::NVFP4 {
            if let Some(ref sc) = companion_scales {
                let arr = MlxArray::from_slice_f32(sc, &[e as i32])?;
                eval(&[&arr])?;
                Some(arr)
            } else {
                None
            }
        } else {
            None
        };

        Ok((
            GgufExperts {
                plane0,
                plane1,
                meta,
                fmt,
                num_experts: e,
                in_features: k,
                out_features: n,
                one_expert_views: GgufOneExpertViews {
                    plane0_view,
                    plane1_view,
                    meta_view,
                    expert_stride_p0,
                    expert_stride_p1,
                    expert_stride_meta,
                },
                expert_scales,
            },
            stats,
        ))
    }

    /// Loads a `SmallQuantDequant` tensor (e.g., `hc_*_inject` `N=4`, `ssm_{alpha,beta}` `N=48`)
    /// by streaming its GGML blocks via `F_NOCACHE` and dequantizing directly to `out_dtype`
    /// (`Float32`, `BFloat16`, or `Float16`), preserving logical shape `[..., N, K]`.
    pub fn load_small_quant_dequant(
        &self,
        name: &str,
        out_dtype: Dtype,
    ) -> Result<MlxArray, MlxError> {
        let info = self.require_tensor(name)?;
        let (expected_scales, rows_per_scale) = if info.dims.len() == 3 {
            (info.dims[2] as usize, (info.dims[1] as usize).max(1))
        } else {
            (1usize, (info.num_rows as usize).max(1))
        };
        let companion_scales = self.read_companion_scales(name, expected_scales)?;
        let file = &self.shard_files[info.shard_index];
        load_dequantized_tensor(
            file,
            info,
            out_dtype,
            self.max_staging_bytes,
            companion_scales.as_deref(),
            rows_per_scale,
        )
    }

    /// Loads a `NativeFloat` (`F32`/`BF16`/`F16`/int) tensor directly into an [`MlxArray`]
    /// with logical row-major shape (`dims.iter().rev()`, i.e. GGUF `[K, N]` -> MLX `[N, K]`).
    pub fn load_native_float(&self, name: &str) -> Result<MlxArray, MlxError> {
        let info = self.require_tensor(name)?;
        let file = &self.shard_files[info.shard_index];
        load_native_tensor_from_file(file, info, self.max_staging_bytes)
    }

    /// Loads a tensor from the paired `mmproj` GGUF sub-index (`F32`/`BF16`/`F16`).
    pub fn load_mmproj_tensor(&self, name: &str) -> Result<MlxArray, MlxError> {
        let mm = self.index.mmproj.as_ref().ok_or_else(|| {
            MlxError::InvalidArg("GGUF archive has no paired mmproj projector".into())
        })?;
        let info = mm.tensor(name).ok_or_else(|| {
            MlxError::InvalidArg(format!("mmproj tensor not found: `{name}`"))
        })?;
        let file = self.mmproj_file.as_ref().ok_or_else(|| {
            MlxError::InvalidArg("mmproj file handle not open".into())
        })?;
        load_native_tensor_from_file(file, info, self.max_staging_bytes)
    }

    /// Loads `RawEmbedRows` (`token_embd.weight`) as raw GGML row bytes `[vocab_size, row_bytes]`
    /// (`UInt8`) in MLX memory via chunked `F_NOCACHE` reads (staging <= 32 MiB).
    pub fn load_raw_embed_rows(&self, name: &str) -> Result<GgufRawEmbedTable, MlxError> {
        let info = self.require_tensor(name)?;
        if info.dims.len() != 2 {
            return Err(MlxError::ShapeMismatch(format!(
                "load_raw_embed_rows expects 2-D `[D, V]`, got `{name}` dims={:?}",
                info.dims
            )));
        }
        let embed_dim = info.dims[0] as usize;
        let vocab_size = info.dims[1] as usize;
        let row_bytes = info.row_bytes as usize;
        let file = &self.shard_files[info.shard_index];

        let raw_rows = stream_raw_u8_matrix(
            file,
            info.file_offset,
            vocab_size,
            row_bytes,
            self.max_staging_bytes,
        )?;

        Ok(GgufRawEmbedTable {
            raw_rows,
            ggml_type: info.ggml_type,
            vocab_size,
            embed_dim,
            row_bytes,
        })
    }

    /// Opens an `SsdStreamingRows` handle (e.g., 26.822 GiB `per_layer_token_embd.weight`)
    /// without reading any weight bytes into memory.
    pub fn open_ssd_streaming_rows(&self, name: &str) -> Result<GgufSsdTableHandle, MlxError> {
        let info = self.require_tensor(name)?;
        if info.dims.len() < 2 {
            return Err(MlxError::ShapeMismatch(format!(
                "open_ssd_streaming_rows expects >= 2-D tensor, got `{name}` dims={:?}",
                info.dims
            )));
        }
        Ok(GgufSsdTableHandle {
            name: info.name.clone(),
            shard_path: info.shard_path.clone(),
            file: Arc::clone(&self.shard_files[info.shard_index]),
            ggml_type: info.ggml_type,
            file_offset: info.file_offset,
            byte_len: info.byte_len,
            num_rows: info.num_rows,
            row_dim: info.dims[0],
            row_bytes: info.row_bytes,
        })
    }
}

// ============================================================================
// In-Memory BPE Tokenizer Builder (`qwen35` / `qwen4` / `inkling2` / `flint`)
// ============================================================================

const QWEN35_PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);

const INKLING2_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);

const FLINT_PATTERNS: &[&str] = &[
    r"\p{N}{1,3}",
    "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+",
    concat!(
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ),
];

const CONTROL_TOKEN_TYPE: i32 = 3;
const USER_DEFINED_TOKEN_TYPE: i32 = 4;

struct TokenizerProfile {
    patterns: &'static [&'static str],
    nfc: bool,
    ignore_merges: bool,
}

fn resolve_tokenizer_profile(index: &GgufMetadataIndex) -> Result<TokenizerProfile, MlxError> {
    let model = index.get_str("tokenizer.ggml.model").unwrap_or("");
    if model != "gpt2" {
        return Err(MlxError::InvalidArg(format!(
            "unsupported GGUF tokenizer.ggml.model `{model}` (expected `gpt2`)"
        )));
    }
    let pre = index.get_str("tokenizer.ggml.pre").or_else(|| {
        match index.architecture() {
            Some("qwen4exp" | "qwen35" | "qwen35moe") => Some("qwen35"),
            Some("inkling2" | "inkling2_loop") => Some("inkling2"),
            Some("flint") => Some("flint"),
            _ => None,
        }
    });
    match pre {
        Some("qwen35" | "qwen2" | "qwen3") => Ok(TokenizerProfile {
            patterns: &[QWEN35_PATTERN],
            nfc: true,
            ignore_merges: false,
        }),
        Some("qwen4") => Ok(TokenizerProfile {
            patterns: &[QWEN35_PATTERN],
            nfc: false,
            ignore_merges: true,
        }),
        Some("inkling2" | "inkling2_loop") => Ok(TokenizerProfile {
            patterns: &[INKLING2_PATTERN],
            nfc: false,
            ignore_merges: true,
        }),
        Some("flint") => Ok(TokenizerProfile {
            patterns: FLINT_PATTERNS,
            nfc: false,
            ignore_merges: false,
        }),
        other => Err(MlxError::InvalidArg(format!(
            "unsupported GGUF tokenizer.ggml.pre profile: {other:?}"
        ))),
    }
}

fn build_tokenizer_from_index(index: &GgufMetadataIndex) -> Result<Tokenizer, MlxError> {
    let profile = resolve_tokenizer_profile(index)?;
    let tokens = index.read_string_array("tokenizer.ggml.tokens")?;
    let types = index.read_i32_array("tokenizer.ggml.token_type")?;
    let merge_lines = index.read_string_array("tokenizer.ggml.merges")?;

    if tokens.is_empty() || tokens.len() != types.len() {
        return Err(MlxError::InvalidArg(format!(
            "invalid GGUF tokenizer vocabulary: {} tokens vs {} token_types",
            tokens.len(),
            types.len()
        )));
    }

    let mut seen = HashSet::with_capacity(tokens.len());
    let mut vocab: Vocab = Vocab::with_capacity(tokens.len());
    for (i, tok) in tokens.iter().enumerate() {
        if !seen.insert(tok.as_str()) {
            return Err(MlxError::InvalidArg(format!(
                "duplicate GGUF tokenizer vocabulary entry `{tok}` at id {i}"
            )));
        }
        vocab.insert(tok.clone(), i as u32);
    }

    let mut merges = Vec::with_capacity(merge_lines.len());
    for (idx, line) in merge_lines.iter().enumerate() {
        let Some((a, b)) = line.split_once(' ') else {
            return Err(MlxError::InvalidArg(format!(
                "malformed GGUF BPE merge #{idx}: `{line}`"
            )));
        };
        merges.push((a.to_owned(), b.to_owned()));
    }

    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .ignore_merges(profile.ignore_merges)
        .build()
        .map_err(|e| MlxError::InvalidArg(format!("failed to build GGUF BPE model: {e}")))?;

    let mut tokenizer = Tokenizer::new(bpe);
    if profile.nfc {
        tokenizer.with_normalizer(Some(NFC));
    }

    let mut pre_steps = Vec::with_capacity(profile.patterns.len() + 1);
    for &pat in profile.patterns {
        let split = Split::new(
            SplitPattern::Regex(pat.to_string()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|e| MlxError::InvalidArg(format!("invalid GGUF tokenizer regex: {e}")))?;
        pre_steps.push(split.into());
    }
    pre_steps.push(PreByteLevel::new(false, false, false).into());
    tokenizer.with_pre_tokenizer(Some(Sequence::new(pre_steps)));
    tokenizer.with_post_processor(Some(PostByteLevel::new(false, false, false)));
    tokenizer.with_decoder(Some(DecoderByteLevel::new(false, false, false)));

    let mut special_tokens = Vec::new();
    let mut user_tokens = Vec::new();
    for (idx, &kind) in types.iter().enumerate() {
        if kind == CONTROL_TOKEN_TYPE {
            special_tokens.push(
                AddedToken::from(tokens[idx].clone(), true)
                    .normalized(false)
                    .single_word(false)
                    .lstrip(false)
                    .rstrip(false),
            );
        } else if kind == USER_DEFINED_TOKEN_TYPE {
            user_tokens.push(
                AddedToken::from(tokens[idx].clone(), false)
                    .normalized(false)
                    .single_word(false)
                    .lstrip(false)
                    .rstrip(false),
            );
        }
    }
    if !special_tokens.is_empty() {
        tokenizer.add_special_tokens(&special_tokens);
    }
    if !user_tokens.is_empty() {
        tokenizer.add_tokens(&user_tokens);
    }

    Ok(tokenizer)
}

// ============================================================================
// Chunked <= 32 MiB F_NOCACHE Streaming + GPU `gguf_repack` Pipeline
// ============================================================================

/// Repacks an in-memory native GGML row buffer (`[out_features, ggml_row_bytes]`)
/// into an `MDGG0001` [`GgufLinear`] on GPU while enforcing `max_staging_bytes`.
pub fn repack_raw_rows_to_mdgg(
    raw_rows: &[u8],
    ggml_type: GgmlType,
    in_features: usize,
    out_features: usize,
    max_staging_bytes: usize,
) -> Result<(GgufLinear, GgufStagingStats), MlxError> {
    repack_raw_rows_to_mdgg_with_scale(
        raw_rows,
        ggml_type,
        in_features,
        out_features,
        max_staging_bytes,
        None,
    )
}

/// Same as [`repack_raw_rows_to_mdgg`], with an optional scalar `NVFP4` global scale `g`.
pub fn repack_raw_rows_to_mdgg_with_scale(
    raw_rows: &[u8],
    ggml_type: GgmlType,
    in_features: usize,
    out_features: usize,
    max_staging_bytes: usize,
    nvfp4_scale: Option<f32>,
) -> Result<(GgufLinear, GgufStagingStats), MlxError> {
    if out_features == 0 || !out_features.is_multiple_of(QUANT_TILE_ROWS) {
        return Err(MlxError::InvalidArg(format!(
            "repack_raw_rows_to_mdgg requires out_features multiple of 64, got {out_features}"
        )));
    }
    let fmt = GgufQuantFormat::from_ggml_type(ggml_type, in_features)?;
    let src_row_bytes = ggml_type.row_bytes(in_features as u64)? as usize;
    let expected = out_features
        .checked_mul(src_row_bytes)
        .ok_or_else(|| MlxError::InvalidArg("raw_rows size overflow".into()))?;
    if raw_rows.len() != expected {
        return Err(MlxError::ShapeMismatch(format!(
            "raw_rows length {} != out_features({out_features}) * src_row_bytes({src_row_bytes}) = {expected}",
            raw_rows.len()
        )));
    }
    let scale_arr = nvfp4_scale.map(|g| [g]);
    let nvfp4_scales = scale_arr.as_ref().map(|s| (&s[..], out_features));
    let (p0, p1, meta, stats) = repack_chunks_to_mdgg(
        ggml_type,
        fmt,
        in_features,
        out_features,
        max_staging_bytes,
        nvfp4_scales,
        |row_start, chunk_rows, dst| {
            let off = row_start * src_row_bytes;
            let len = chunk_rows * src_row_bytes;
            dst.copy_from_slice(&raw_rows[off..off + len]);
            Ok(())
        },
    )?;
    Ok((
        GgufLinear {
            plane0: p0,
            plane1: p1,
            meta,
            fmt,
            in_features,
            out_features,
            bias: None,
        },
        stats,
    ))
}

#[allow(clippy::too_many_arguments)]
fn repack_file_rows_to_mdgg(
    file: &File,
    file_offset: u64,
    ggml_type: GgmlType,
    fmt: GgufQuantFormat,
    in_features: usize,
    total_rows: usize,
    max_staging_bytes: usize,
    nvfp4_scales: Option<(&[f32], usize)>,
) -> Result<(MlxArray, Option<MlxArray>, MlxArray, GgufStagingStats), MlxError> {
    let src_row_bytes = ggml_type.row_bytes(in_features as u64)? as usize;
    repack_chunks_to_mdgg(
        ggml_type,
        fmt,
        in_features,
        total_rows,
        max_staging_bytes,
        nvfp4_scales,
        |row_start, chunk_rows, dst| {
            let off = file_offset
                .checked_add((row_start as u64) * (src_row_bytes as u64))
                .ok_or_else(|| MlxError::InvalidArg("GGUF chunk file offset overflow".into()))?;
            file.read_exact_at(dst, off)?;
            let _ = chunk_rows;
            Ok(())
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn repack_file_rows_to_mdgg_permuted(
    file: &File,
    file_offset: u64,
    ggml_type: GgmlType,
    fmt: GgufQuantFormat,
    in_features: usize,
    total_rows: usize,
    max_staging_bytes: usize,
    order: GgufTiledVHeadRowOrder,
    nvfp4_scales: Option<(&[f32], usize)>,
) -> Result<(MlxArray, Option<MlxArray>, MlxArray, GgufStagingStats), MlxError> {
    let src_row_bytes = ggml_type.row_bytes(in_features as u64)? as usize;
    repack_chunks_to_mdgg(
        ggml_type,
        fmt,
        in_features,
        total_rows,
        max_staging_bytes,
        nvfp4_scales,
        |row_start, chunk_rows, dst| {
            let mut i = 0usize;
            while i < chunk_rows {
                let src0 = order.source_row(row_start + i);
                let mut run_len = 1usize;
                while i + run_len < chunk_rows
                    && order.source_row(row_start + i + run_len) == src0 + run_len
                {
                    run_len += 1;
                }
                let off = file_offset
                    .checked_add((src0 as u64) * (src_row_bytes as u64))
                    .ok_or_else(|| {
                        MlxError::InvalidArg("GGUF permuted chunk file offset overflow".into())
                    })?;
                let dst_slice = &mut dst[i * src_row_bytes..(i + run_len) * src_row_bytes];
                file.read_exact_at(dst_slice, off)?;
                i += run_len;
            }
            Ok(())
        },
    )
}

fn repack_chunks_to_mdgg<F>(
    ggml_type: GgmlType,
    fmt: GgufQuantFormat,
    in_features: usize,
    total_rows: usize,
    max_staging_bytes: usize,
    nvfp4_scales: Option<(&[f32], usize)>,
    mut read_src_rows: F,
) -> Result<(MlxArray, Option<MlxArray>, MlxArray, GgufStagingStats), MlxError>
where
    F: FnMut(usize, usize, &mut [u8]) -> Result<(), MlxError>,
{
    let cap = max_staging_bytes.min(MAX_GGUF_STAGING_BYTES);
    let src_row_bytes = ggml_type.row_bytes(in_features as u64)? as usize;
    let native_row_bytes = (in_features / fmt.block_elements()) * fmt.block_bytes();
    let needs_transcode = ggml_type == GgmlType::NVFP4 || fmt == GgufQuantFormat::Mxfp8;

    // Account for BOTH host staging buffer(s) AND GPU staging MlxArray simultaneously.
    let bytes_per_tile_peak = if needs_transcode {
        // Peak live during transcode = src_buf + native_buf; peak during GPU upload = native_buf + gpu_arr.
        QUANT_TILE_ROWS * (native_row_bytes + src_row_bytes.max(native_row_bytes))
    } else {
        // Peak live during GPU upload = host_buf + gpu_arr.
        QUANT_TILE_ROWS * (2 * native_row_bytes)
    };
    if bytes_per_tile_peak > cap {
        return Err(MlxError::InvalidArg(format!(
            "single 64-row tile staging ({bytes_per_tile_peak} B) exceeds staging cap ({cap} B)"
        )));
    }
    let tiles_per_chunk = (cap / bytes_per_tile_peak).max(1);
    let max_chunk_rows = (tiles_per_chunk * QUANT_TILE_ROWS).min(total_rows);

    let mut stats = GgufStagingStats::default();
    let has_plane1 = fmt.plane1_bytes() > 0;
    let num_chunks = total_rows.div_ceil(max_chunk_rows);
    let mut p0_chunks = Vec::with_capacity(num_chunks);
    let mut p1_chunks = Vec::with_capacity(if has_plane1 { num_chunks } else { 0 });
    let mut meta_chunks = Vec::with_capacity(num_chunks);

    let mut host_native = vec![0u8; max_chunk_rows * native_row_bytes];
    let mut row_start = 0usize;

    while row_start < total_rows {
        let chunk_rows = (total_rows - row_start).min(max_chunk_rows);
        let native_len = chunk_rows * native_row_bytes;

        if needs_transcode {
            let src_len = chunk_rows * src_row_bytes;
            let mut src_tmp = vec![0u8; src_len];
            let live_host = host_native.capacity() + src_tmp.capacity();
            stats.peak_host_bytes = stats.peak_host_bytes.max(live_host);
            stats.peak_total_bytes = stats.peak_total_bytes.max(live_host);

            read_src_rows(row_start, chunk_rows, &mut src_tmp)?;
            if ggml_type == GgmlType::NVFP4 {
                transcode_gguf_nvfp4_rows(
                    &src_tmp,
                    chunk_rows,
                    in_features,
                    fmt,
                    row_start,
                    nvfp4_scales,
                    &mut host_native[..native_len],
                )?;
            } else if fmt == GgufQuantFormat::Mxfp8 {
                transcode_float16_to_mxfp8_rows(
                    &src_tmp,
                    ggml_type,
                    chunk_rows,
                    in_features,
                    &mut host_native[..native_len],
                )?;
            }
            drop(src_tmp);
        } else {
            let live_host = host_native.capacity();
            stats.peak_host_bytes = stats.peak_host_bytes.max(live_host);
            stats.peak_total_bytes = stats.peak_total_bytes.max(live_host);
            read_src_rows(row_start, chunk_rows, &mut host_native[..native_len])?;
        }

        // Upload staged chunk to GPU, repack to MDGG0001, evaluate synchronously, then release staging.
        let gpu_staging = MlxArray::from_raw_bytes(
            &host_native[..native_len],
            &[chunk_rows as i32, native_row_bytes as i32],
            Dtype::UInt8,
        )?;
        let live_host = host_native.capacity();
        let live_gpu = native_len;
        stats.peak_gpu_bytes = stats.peak_gpu_bytes.max(live_gpu);
        stats.peak_total_bytes = stats.peak_total_bytes.max(live_host + live_gpu);

        let (p0, p1, meta) = gguf_repack(
            &gpu_staging,
            chunk_rows as u32,
            in_features as u32,
            fmt.id(),
            has_plane1,
        )?;
        match &p1 {
            Some(p1_arr) => eval(&[&p0, p1_arr, &meta])?,
            None => eval(&[&p0, &meta])?,
        }
        drop(gpu_staging);

        p0_chunks.push(p0);
        if let Some(p1_arr) = p1 {
            p1_chunks.push(p1_arr);
        }
        meta_chunks.push(meta);
        stats.chunks_processed += 1;
        row_start += chunk_rows;
    }

    drop(host_native);

    let (p0, p1, meta) = if p0_chunks.len() == 1 {
        let p0 = p0_chunks.pop().unwrap();
        let p1 = p1_chunks.pop();
        let meta = meta_chunks.pop().unwrap();
        (p0, p1, meta)
    } else {
        let p0_refs: Vec<&MlxArray> = p0_chunks.iter().collect();
        let p0 = ops::concatenate(&p0_refs, 0)?;
        eval(&[&p0])?;
        drop(p0_chunks);

        let p1 = if has_plane1 {
            let p1_refs: Vec<&MlxArray> = p1_chunks.iter().collect();
            let arr = ops::concatenate(&p1_refs, 0)?;
            eval(&[&arr])?;
            drop(p1_chunks);
            Some(arr)
        } else {
            None
        };

        let meta_refs: Vec<&MlxArray> = meta_chunks.iter().collect();
        let meta = ops::concatenate(&meta_refs, 0)?;
        eval(&[&meta])?;
        drop(meta_chunks);
        (p0, p1, meta)
    };

    Ok((p0, p1, meta, stats))
}

/// Streams native float/int tensor bytes from disk under `max_staging_bytes` into an [`MlxArray`].
fn load_native_tensor_from_file(
    file: &File,
    info: &GgufTensorInfo,
    max_staging_bytes: usize,
) -> Result<MlxArray, MlxError> {
    let dtype = match info.ggml_type {
        GgmlType::F32 => Dtype::Float32,
        GgmlType::F16 => Dtype::Float16,
        GgmlType::BF16 => Dtype::BFloat16,
        GgmlType::F64 => Dtype::Float64,
        GgmlType::I8 => Dtype::Int8,
        GgmlType::I16 => Dtype::Int16,
        GgmlType::I32 => Dtype::Int32,
        GgmlType::I64 => Dtype::Int64,
        other => {
            return Err(MlxError::InvalidArg(format!(
                "load_native_float called on quantized tensor `{}` ({})",
                info.name,
                other.name()
            )));
        }
    };
    // GGUF dims `[d0, d1, ...]` map to row-major MLX shape `[..., d1, d0]`.
    let shape: Vec<i32> = info
        .dims
        .iter()
        .rev()
        .map(|&d| {
            i32::try_from(d)
                .map_err(|_| MlxError::InvalidArg(format!("dimension overflow in `{}`", info.name)))
        })
        .collect::<Result<_, _>>()?;

    let total_bytes = usize::try_from(info.byte_len)
        .map_err(|_| MlxError::InvalidArg("tensor byte_len overflow".into()))?;
    let half_cap = (max_staging_bytes.min(MAX_GGUF_STAGING_BYTES) / 2).max(1024 * 1024);

    if total_bytes <= half_cap || info.num_rows <= 1 {
        let mut buf = vec![0u8; total_bytes];
        file.read_exact_at(&mut buf, info.file_offset)?;
        let arr = MlxArray::from_raw_bytes(&buf, &shape, dtype)?;
        eval(&[&arr])?;
        return Ok(arr);
    }

    let row_bytes = info.row_bytes as usize;
    let num_rows = info.num_rows as usize;
    let cols = info.dims[0] as usize;
    let rows_per_chunk = (half_cap / row_bytes).max(1).min(num_rows);
    let mut buf = vec![0u8; rows_per_chunk * row_bytes];
    let mut chunks = Vec::new();
    let mut row_start = 0usize;
    while row_start < num_rows {
        let count = (num_rows - row_start).min(rows_per_chunk);
        let len = count * row_bytes;
        let off = info.file_offset + (row_start as u64) * (row_bytes as u64);
        file.read_exact_at(&mut buf[..len], off)?;
        let chunk = MlxArray::from_raw_bytes(&buf[..len], &[count as i32, cols as i32], dtype)?;
        eval(&[&chunk])?;
        chunks.push(chunk);
        row_start += count;
    }
    drop(buf);
    let refs: Vec<&MlxArray> = chunks.iter().collect();
    let cat = ops::concatenate(&refs, 0)?.reshape(&shape)?;
    eval(&[&cat])?;
    Ok(cat)
}

/// Streams raw GGML row bytes (`[num_rows, row_bytes]`, `UInt8`) under `max_staging_bytes`.
fn stream_raw_u8_matrix(
    file: &File,
    file_offset: u64,
    num_rows: usize,
    row_bytes: usize,
    max_staging_bytes: usize,
) -> Result<MlxArray, MlxError> {
    let half_cap = (max_staging_bytes.min(MAX_GGUF_STAGING_BYTES) / 2).max(1024 * 1024);
    let rows_per_chunk = (half_cap / row_bytes).max(1).min(num_rows);
    let mut buf = vec![0u8; rows_per_chunk * row_bytes];
    let mut chunks = Vec::with_capacity(num_rows.div_ceil(rows_per_chunk));
    let mut row_start = 0usize;
    while row_start < num_rows {
        let count = (num_rows - row_start).min(rows_per_chunk);
        let len = count * row_bytes;
        let off = file_offset + (row_start as u64) * (row_bytes as u64);
        file.read_exact_at(&mut buf[..len], off)?;
        let chunk = MlxArray::from_raw_bytes(&buf[..len], &[count as i32, row_bytes as i32], Dtype::UInt8)?;
        eval(&[&chunk])?;
        chunks.push(chunk);
        row_start += count;
    }
    drop(buf);
    if chunks.len() == 1 {
        return Ok(chunks.pop().unwrap());
    }
    let refs: Vec<&MlxArray> = chunks.iter().collect();
    let cat = ops::concatenate(&refs, 0)?;
    eval(&[&cat])?;
    Ok(cat)
}

/// Streams and block-dequantizes a `SmallQuantDequant` tensor to `Float32`, `BFloat16`, or `Float16`.
fn load_dequantized_tensor(
    file: &File,
    info: &GgufTensorInfo,
    out_dtype: Dtype,
    max_staging_bytes: usize,
    companion_scales: Option<&[f32]>,
    rows_per_scale: usize,
) -> Result<MlxArray, MlxError> {
    if !matches!(out_dtype, Dtype::Float32 | Dtype::BFloat16 | Dtype::Float16) {
        return Err(MlxError::InvalidArg(format!(
            "load_small_quant_dequant unsupported out_dtype {out_dtype}"
        )));
    }
    let shape: Vec<i32> = info
        .dims
        .iter()
        .rev()
        .map(|&d| {
            i32::try_from(d)
                .map_err(|_| MlxError::InvalidArg(format!("dimension overflow in `{}`", info.name)))
        })
        .collect::<Result<_, _>>()?;
    let cols = info.dims[0] as usize;
    let num_rows = info.num_rows as usize;
    let row_bytes = info.row_bytes as usize;
    let out_row_bytes = cols * out_dtype.item_size();
    let half_cap = (max_staging_bytes.min(MAX_GGUF_STAGING_BYTES) / 2).max(1024 * 1024);
    let rows_per_chunk = (half_cap / (row_bytes + out_row_bytes).max(1))
        .max(1)
        .min(num_rows);

    let mut raw_buf = vec![0u8; rows_per_chunk * row_bytes];
    let mut f32_row = vec![0.0f32; cols];
    let mut chunks = Vec::new();
    let mut row_start = 0usize;

    while row_start < num_rows {
        let count = (num_rows - row_start).min(rows_per_chunk);
        let raw_len = count * row_bytes;
        let off = info.file_offset + (row_start as u64) * (row_bytes as u64);
        file.read_exact_at(&mut raw_buf[..raw_len], off)?;

        let row_scale = |r: usize| -> Result<f32, MlxError> {
            match companion_scales {
                Some(scales) => {
                    let idx = (row_start + r) / rows_per_scale.max(1);
                    scales.get(idx).copied().ok_or_else(|| {
                        MlxError::ShapeMismatch(format!(
                            "companion scale index {idx} out of bounds for `{}` ({} scales)",
                            info.name,
                            scales.len()
                        ))
                    })
                }
                None => Ok(1.0f32),
            }
        };

        let chunk = match out_dtype {
            Dtype::Float32 => {
                let mut vals = vec![0.0f32; count * cols];
                for r in 0..count {
                    let sc = row_scale(r)?;
                    dequantize_ggml_row_f32_scaled(
                        info.ggml_type,
                        &raw_buf[r * row_bytes..(r + 1) * row_bytes],
                        cols,
                        sc,
                        &mut vals[r * cols..(r + 1) * cols],
                    )?;
                }
                MlxArray::from_slice_f32(&vals, &[count as i32, cols as i32])?
            }
            Dtype::BFloat16 => {
                let mut vals = Vec::with_capacity(count * cols);
                for r in 0..count {
                    let sc = row_scale(r)?;
                    dequantize_ggml_row_f32_scaled(
                        info.ggml_type,
                        &raw_buf[r * row_bytes..(r + 1) * row_bytes],
                        cols,
                        sc,
                        &mut f32_row,
                    )?;
                    vals.extend(f32_row.iter().map(|&v| bf16::from_f32(v)));
                }
                MlxArray::from_slice_bf16(&vals, &[count as i32, cols as i32])?
            }
            Dtype::Float16 => {
                let mut vals = Vec::with_capacity(count * cols);
                for r in 0..count {
                    let sc = row_scale(r)?;
                    dequantize_ggml_row_f32_scaled(
                        info.ggml_type,
                        &raw_buf[r * row_bytes..(r + 1) * row_bytes],
                        cols,
                        sc,
                        &mut f32_row,
                    )?;
                    vals.extend(f32_row.iter().map(|&v| f16::from_f32(v)));
                }
                MlxArray::from_slice_f16(&vals, &[count as i32, cols as i32])?
            }
            _ => unreachable!(),
        };
        eval(&[&chunk])?;
        chunks.push(chunk);
        row_start += count;
    }
    drop(raw_buf);

    let flat = if chunks.len() == 1 {
        chunks.pop().unwrap()
    } else {
        let refs: Vec<&MlxArray> = chunks.iter().collect();
        ops::concatenate(&refs, 0)?
    };
    let shaped = flat.reshape(&shape)?;
    eval(&[&shaped])?;
    Ok(shaped)
}

// ============================================================================
// NVFP4 Transcode & Lossless 16-bit -> MXFP8 Detection (`GgufImage.cpp`)
// ============================================================================

/// Transcodes llama.cpp GGUF `block_nvfp4` (64 elems, 36 B: `d[4]` UE4M3 scales + `qs[32]`
/// split-half nibbles) into Splash's loader native block (`NVFP4`: 256 elems / 148 B, or
/// `NVFP4_64`: 64 elems / 40 B) expected by `rumlx_gguf_repack`.
///
/// When `nvfp4_scales` is `Some((scales, rows_per_scale))`, writes `scales[(row_start + r) / rows_per_scale]`
/// into each block's trailing 4-byte `float g` field; otherwise defaults to `1.0f32`.
fn transcode_gguf_nvfp4_rows(
    src: &[u8],
    rows: usize,
    in_features: usize,
    fmt: GgufQuantFormat,
    row_start: usize,
    nvfp4_scales: Option<(&[f32], usize)>,
    dst: &mut [u8],
) -> Result<(), MlxError> {
    let per_native = match fmt {
        GgufQuantFormat::Nvfp4 => 4usize,
        GgufQuantFormat::Nvfp464 => 1usize,
        other => {
            return Err(MlxError::InvalidArg(format!(
                "transcode_gguf_nvfp4_rows invalid format {other:?}"
            )));
        }
    };
    let native_blocks_per_row = in_features / fmt.block_elements();
    let codes_at = fmt.meta_bytes();
    let g_at = codes_at - 4;
    const LLAMA_NVFP4_BYTES: usize = 36;

    for r in 0..rows {
        let g = match nvfp4_scales {
            Some((scales, rows_per_scale)) => {
                if rows_per_scale == 0 {
                    return Err(MlxError::InvalidArg(
                        "transcode_gguf_nvfp4_rows rows_per_scale must be > 0".into(),
                    ));
                }
                let scale_idx = (row_start + r) / rows_per_scale;
                *scales.get(scale_idx).ok_or_else(|| {
                    MlxError::ShapeMismatch(format!(
                        "NVFP4 scale index {scale_idx} out of bounds for {} scales (row={})",
                        scales.len(),
                        row_start + r
                    ))
                })?
            }
            None => 1.0f32,
        };
        let g_bytes = g.to_le_bytes();
        for nb in 0..native_blocks_per_row {
            let b = r * native_blocks_per_row + nb;
            let out = &mut dst[b * fmt.block_bytes()..(b + 1) * fmt.block_bytes()];
            for q in 0..per_native {
                let in_off = (b * per_native + q) * LLAMA_NVFP4_BYTES;
                let inp = &src[in_off..in_off + LLAMA_NVFP4_BYTES];
                for s in 0..4 {
                    let sc = inp[s];
                    out[4 * q + s] = if sc == 0x7F { 0 } else { sc & 0x7F };
                    let codes = &inp[4 + 8 * s..4 + 8 * s + 8];
                    let pairs =
                        &mut out[codes_at + 32 * q + 8 * s..codes_at + 32 * q + 8 * s + 8];
                    for i in 0..4 {
                        pairs[i] = (codes[2 * i] & 0x0F) | ((codes[2 * i + 1] & 0x0F) << 4);
                        pairs[4 + i] = (codes[2 * i] >> 4) | (codes[2 * i + 1] & 0xF0);
                    }
                }
            }
            out[g_at..g_at + 4].copy_from_slice(&g_bytes);
        }
    }
    Ok(())
}

/// Losslessly encodes 32 finite `f32` values into a 33-byte `MXFP8` native block
/// (`[e8m0_exp, e4m3[32]]`), returning `false` if any value cannot be represented
/// with 0 bits of error or exceeds Splash's finite kernel exponent cap (`<= 246`).
///
/// Direct Rust port of `3rd/splash/runtime/model/GgufImage.cpp::mxfp8Block`.
pub fn try_encode_mxfp8_block(values: &[f32; 32], out_block: &mut [u8; 33]) -> bool {
    #[inline]
    fn split_mag(magnitude: u32) -> (u32, i32) {
        if magnitude >= 0x0080_0000 {
            (
                (magnitude & 0x007F_FFFF) | 0x0080_0000,
                ((magnitude >> 23) as i32) - 150,
            )
        } else {
            let shift = (magnitude.leading_zeros() as i32) - 8;
            (magnitude << (shift as u32), -149 - shift)
        }
    }

    let mut largest = 0u32;
    for &v in values {
        largest = largest.max(v.to_bits() & 0x7FFF_FFFF);
    }
    if largest >= 0x7F80_0000 {
        return false;
    }

    let mut scale: i32 = -127;
    if largest != 0 {
        let (sig, exp) = split_mag(largest);
        let extra = i32::from(sig > 0x00E0_0000);
        scale = scale.max(exp + 23 - 8 + extra);
    }
    if !(0..=i32::from(MAX_MXFP8_EXPONENT)).contains(&(scale + 127)) {
        return false;
    }
    out_block[0] = (scale + 127) as u8;

    for (i, &v) in values.iter().enumerate() {
        let bits = v.to_bits();
        let mut code = 0u8;
        let magnitude = bits & 0x7FFF_FFFF;
        if magnitude != 0 {
            let (sig, exp) = split_mag(magnitude);
            let e = exp + 23 - scale;
            if e >= -6 {
                if (sig & 0x000F_FFFF) != 0 {
                    return false;
                }
                let e_field = (e + 7) as u32;
                let mant = (sig >> 20) & 7;
                if e_field > 15 || (e_field == 15 && mant == 7) {
                    return false;
                }
                code = ((e_field << 3) | mant) as u8;
            } else {
                let shift = scale - 9 - exp;
                if !(0..24).contains(&shift) {
                    return false;
                }
                let mask = (1u32 << (shift as u32)) - 1;
                if (sig & mask) != 0 {
                    return false;
                }
                code = (sig >> (shift as u32)) as u8;
            }
        }
        out_block[1 + i] = (((bits >> 24) & 0x80) as u8) | code;
    }
    true
}

#[inline]
fn widen_16bit(bits: u16, ggml_type: GgmlType) -> f32 {
    if ggml_type == GgmlType::F16 {
        f16::from_bits(bits).to_f32()
    } else {
        bf16::from_bits(bits).to_f32()
    }
}

/// Fast-reject streaming probe checking whether an entire 16-bit (`BF16`/`F16`)
/// tensor on disk is losslessly representable as `MXFP8` (uses <= 4 MiB buffer).
fn is_file_lossless_mxfp8(
    file: &File,
    file_offset: u64,
    ggml_type: GgmlType,
    total_rows: usize,
    cols: usize,
) -> Result<bool, MlxError> {
    if !cols.is_multiple_of(32) {
        return Ok(false);
    }
    let row_bytes = cols * 2;
    let probe_cap = 4 * 1024 * 1024;
    let rows_per_chunk = (probe_cap / row_bytes).max(1).min(total_rows);
    let mut buf = vec![0u8; rows_per_chunk * row_bytes];
    let mut block_vals = [0.0f32; 32];
    let mut enc = [0u8; 33];
    let mut row_start = 0usize;

    while row_start < total_rows {
        let count = (total_rows - row_start).min(rows_per_chunk);
        let len = count * row_bytes;
        let off = file_offset + (row_start as u64) * (row_bytes as u64);
        file.read_exact_at(&mut buf[..len], off)?;
        let blocks = (count * cols) / 32;
        for b in 0..blocks {
            let base = b * 64;
            for j in 0..32 {
                let bits = u16::from_le_bytes([buf[base + 2 * j], buf[base + 2 * j + 1]]);
                block_vals[j] = widen_16bit(bits, ggml_type);
            }
            if !try_encode_mxfp8_block(&block_vals, &mut enc) {
                return Ok(false);
            }
        }
        row_start += count;
    }
    Ok(true)
}

fn transcode_float16_to_mxfp8_rows(
    src: &[u8],
    ggml_type: GgmlType,
    rows: usize,
    cols: usize,
    dst: &mut [u8],
) -> Result<(), MlxError> {
    let blocks = (rows * cols) / 32;
    let mut block_vals = [0.0f32; 32];
    let mut enc = [0u8; 33];
    for b in 0..blocks {
        let base = b * 64;
        for j in 0..32 {
            let bits = u16::from_le_bytes([src[base + 2 * j], src[base + 2 * j + 1]]);
            block_vals[j] = widen_16bit(bits, ggml_type);
        }
        if !try_encode_mxfp8_block(&block_vals, &mut enc) {
            return Err(MlxError::InvalidArg(
                "16-bit block failed lossless MXFP8 conversion".into(),
            ));
        }
        dst[b * 33..(b + 1) * 33].copy_from_slice(&enc);
    }
    Ok(())
}

// ============================================================================
// Pure-Rust Reference GGML Row Dequantizer (llama.cpp / Splash exact formulas)
// ============================================================================

#[inline]
fn read_le_u16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

#[inline]
fn read_le_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

#[inline]
fn read_le_f16(b: &[u8], at: usize) -> f32 {
    f16::from_bits(read_le_u16(b, at)).to_f32()
}

#[inline]
fn quant_signs7(index: u32) -> u32 {
    index | ((index.count_ones() & 1) << 7)
}

/// Decodes OCP E4M3 byte (no infinities, NaN at `0x7F`/`0xFF`) to FP32.
#[inline]
fn decode_e4m3_f32(bits: u8) -> f32 {
    let exp = ((bits >> 3) & 0x0F) as i32;
    let mant = (bits & 0x07) as i32;
    let mag = if exp == 15 && mant == 7 {
        f32::NAN
    } else if exp != 0 {
        ((8 + mant) as f32) * 2.0f32.powi(exp - 10)
    } else {
        (mant as f32) * 2.0f32.powi(-9)
    };
    if (bits & 0x80) != 0 { -mag } else { mag }
}

/// Decodes `e4m3` via `quant_e4m3_pair` (2^-8 * E4M3 as exact f16), matching `quant_formats.h`.
#[inline]
fn quant_e4m3_half_scaled(byte: u8) -> f32 {
    let pair = u32::from(byte);
    let h_bits = (((pair & 0x7F) << 7) | ((pair & 0x80) << 8)) as u16;
    f16::from_bits(h_bits).to_f32()
}

/// Decodes llama.cpp `GGML_E8M0_TO_FP32_HALF`: `2^(e - 128)` (handling `e < 2` subnormals).
#[inline]
fn e8m0_to_fp32_half(e: u8) -> f32 {
    let bits = if e < 2 {
        0x0020_0000u32 << u32::from(e)
    } else {
        (u32::from(e) - 1) << 23
    };
    f32::from_bits(bits)
}

/// Pure-Rust reference GGML dequantizer for one contiguous row of `cols` elements,
/// matching `llama.cpp` `dequantize_*` and `3rd/splash/.../gguf_embedding_formats.h`.
#[allow(clippy::needless_range_loop)]
pub fn dequantize_ggml_row_f32(
    ggml_type: GgmlType,
    raw_row: &[u8],
    cols: usize,
    out: &mut [f32],
) -> Result<(), MlxError> {
    dequantize_ggml_row_f32_scaled(ggml_type, raw_row, cols, 1.0f32, out)
}

/// Same as [`dequantize_ggml_row_f32`], multiplying each decoded element by `global_scale`
/// (from companion `<stem>.scale` for `NVFP4` or scaled MoE tensors).
#[allow(clippy::needless_range_loop)]
pub fn dequantize_ggml_row_f32_scaled(
    ggml_type: GgmlType,
    raw_row: &[u8],
    cols: usize,
    global_scale: f32,
    out: &mut [f32],
) -> Result<(), MlxError> {
    if out.len() != cols {
        return Err(MlxError::ShapeMismatch(format!(
            "dequantize_ggml_row_f32 output len {} != cols {cols}",
            out.len()
        )));
    }
    let be = ggml_type.block_elements() as usize;
    let bb = ggml_type.block_bytes() as usize;
    if !cols.is_multiple_of(be) {
        return Err(MlxError::InvalidArg(format!(
            "cols {cols} not divisible by block_elements {be} for {}",
            ggml_type.name()
        )));
    }
    let n_blocks = cols / be;
    if raw_row.len() != n_blocks * bb {
        return Err(MlxError::ShapeMismatch(format!(
            "raw_row len {} != expected {} for {}",
            raw_row.len(),
            n_blocks * bb,
            ggml_type.name()
        )));
    }

    match ggml_type {
        GgmlType::F32 => {
            for i in 0..cols {
                out[i] = f32::from_bits(read_le_u32(raw_row, 4 * i));
            }
        }
        GgmlType::F16 => {
            for i in 0..cols {
                out[i] = f16::from_bits(read_le_u16(raw_row, 2 * i)).to_f32();
            }
        }
        GgmlType::BF16 => {
            for i in 0..cols {
                out[i] = bf16::from_bits(read_le_u16(raw_row, 2 * i)).to_f32();
            }
        }
        GgmlType::Q4_0 => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 0);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for l in 0..16 {
                    let q = blk[2 + l];
                    dst[l] = ((q & 0x0F) as i32 - 8) as f32 * d;
                    dst[16 + l] = ((q >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 0);
                let m = read_le_f16(blk, 2);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for l in 0..16 {
                    let q = blk[4 + l];
                    dst[l] = ((q & 0x0F) as f32).mul_add(d, m);
                    dst[16 + l] = ((q >> 4) as f32).mul_add(d, m);
                }
            }
        }
        GgmlType::Q5_0 => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 0);
                let qh = read_le_u32(blk, 2);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for l in 0..16 {
                    let q0 = ((blk[6 + l] & 0x0F) as u32) | (((qh >> l) & 1) << 4);
                    let q1 = ((blk[6 + l] >> 4) as u32) | (((qh >> (l + 16)) & 1) << 4);
                    dst[l] = (q0 as i32 - 16) as f32 * d;
                    dst[16 + l] = (q1 as i32 - 16) as f32 * d;
                }
            }
        }
        GgmlType::Q5_1 => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 0);
                let m = read_le_f16(blk, 2);
                let qh = read_le_u32(blk, 4);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for l in 0..16 {
                    let q0 = ((blk[8 + l] & 0x0F) as u32) | (((qh >> l) & 1) << 4);
                    let q1 = ((blk[8 + l] >> 4) as u32) | (((qh >> (l + 16)) & 1) << 4);
                    dst[l] = (q0 as f32).mul_add(d, m);
                    dst[16 + l] = (q1 as f32).mul_add(d, m);
                }
            }
        }
        GgmlType::Q8_0 => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 0);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for l in 0..32 {
                    dst[l] = d * (blk[2 + l] as i8 as f32);
                }
            }
        }
        GgmlType::Q2K => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 80);
                let dmin = read_le_f16(blk, 82);
                let dst = &mut out[b * 256..(b + 1) * 256];
                for l in 0..256 {
                    let q = (blk[16 + 32 * (l / 128) + (l % 32)] >> (2 * ((l % 128) / 32))) & 3;
                    let sc = blk[l / 16];
                    dst[l] = (d * f32::from(sc & 0x0F))
                        .mul_add(f32::from(q), -(dmin * f32::from(sc >> 4)));
                }
            }
        }
        GgmlType::Q3K => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 108);
                let dst = &mut out[b * 256..(b + 1) * 256];
                for l in 0..256 {
                    let n = l / 128;
                    let j = (l % 128) / 32;
                    let pos = l % 32;
                    let is = l / 16;
                    let q = (blk[32 + 32 * n + pos] >> (2 * j)) & 3;
                    let h = (blk[pos] >> (4 * n + j)) & 1;
                    let sc_lo = if is < 8 {
                        blk[96 + is] & 0x0F
                    } else {
                        blk[96 + is - 8] >> 4
                    };
                    let sc_hi = ((blk[96 + 8 + (is % 4)] >> (2 * (is / 4))) & 3) << 4;
                    let sc = (sc_lo | sc_hi) as i32 - 32;
                    let q_signed = i32::from(q) - if h != 0 { 0 } else { 4 };
                    dst[l] = d * (sc as f32) * (q_signed as f32);
                }
            }
        }
        GgmlType::Q4K => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 0);
                let dmin = read_le_f16(blk, 2);
                let sc = &blk[4..16];
                let dst = &mut out[b * 256..(b + 1) * 256];
                for j in 0..8 {
                    let (s, m) = if j < 4 {
                        (sc[j] & 63, sc[j + 4] & 63)
                    } else {
                        (
                            (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4),
                            (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
                        )
                    };
                    let ds = d * f32::from(s);
                    let dm = -(dmin * f32::from(m));
                    for l in 0..32 {
                        let q = (blk[16 + (j / 2) * 32 + l] >> ((j % 2) * 4)) & 15;
                        dst[j * 32 + l] = ds.mul_add(f32::from(q), dm);
                    }
                }
            }
        }
        GgmlType::Q5K => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 0);
                let dmin = read_le_f16(blk, 2);
                let sc = &blk[4..16];
                let dst = &mut out[b * 256..(b + 1) * 256];
                for j in 0..8 {
                    let (s, m) = if j < 4 {
                        (sc[j] & 63, sc[j + 4] & 63)
                    } else {
                        (
                            (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4),
                            (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
                        )
                    };
                    let ds = d * f32::from(s);
                    let dm = -(dmin * f32::from(m));
                    for l in 0..32 {
                        let lo = (blk[48 + (j / 2) * 32 + l] >> ((j % 2) * 4)) & 15;
                        let hi = ((blk[16 + l] >> j) & 1) << 4;
                        dst[j * 32 + l] = ds.mul_add(f32::from(lo | hi), dm);
                    }
                }
            }
        }
        GgmlType::Q6K => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 208);
                let dst = &mut out[b * 256..(b + 1) * 256];
                for l in 0..256 {
                    let n = l / 128;
                    let r = l % 128;
                    let quarter = r / 32;
                    let pos = r % 32;
                    let lo = (blk[n * 64 + (quarter & 1) * 32 + pos] >> ((quarter >> 1) * 4)) & 15;
                    let hi = (blk[128 + n * 32 + pos] >> (2 * quarter)) & 3;
                    let sc = blk[192 + n * 8 + 2 * quarter + pos / 16] as i8;
                    let q = i32::from(lo | (hi << 4)) - 32;
                    dst[l] = d * f32::from(sc) * (q as f32);
                }
            }
        }
        GgmlType::IQ4NL => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 0);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for l in 0..16 {
                    let q = blk[2 + l];
                    dst[l] = d * f32::from(KIQ4NLVALUES[(q & 0x0F) as usize]);
                    dst[16 + l] = d * f32::from(KIQ4NLVALUES[(q >> 4) as usize]);
                }
            }
        }
        GgmlType::IQ4XS => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 0);
                let high = read_le_u16(blk, 2) as u32;
                let dst = &mut out[b * 256..(b + 1) * 256];
                for j in 0..8 {
                    let ls = i32::from((blk[4 + j / 2] >> (4 * (j % 2))) & 15)
                        | ((((high >> (2 * j)) & 3) as i32) << 4);
                    let s = d * ((ls - 32) as f32);
                    for l in 0..16 {
                        let q = blk[8 + 16 * j + l];
                        dst[j * 32 + l] = s * f32::from(KIQ4NLVALUES[(q & 0x0F) as usize]);
                        dst[j * 32 + 16 + l] = s * f32::from(KIQ4NLVALUES[(q >> 4) as usize]);
                    }
                }
            }
        }
        GgmlType::IQ3S => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 0);
                let dst = &mut out[b * 256..(b + 1) * 256];
                for j in 0..8 {
                    let sc = (blk[106 + j / 2] >> (4 * (j % 2))) & 15;
                    let s = d * ((1 + 2 * u32::from(sc)) as f32);
                    for l in 0..32 {
                        let idx = usize::from(blk[2 + 8 * j + l / 4])
                            | (usize::from((blk[66 + j] >> (l / 4)) & 1) << 8);
                        let mag = ((KIQ3SGRID[idx] >> (8 * (l % 4))) & 0xFF) as f32;
                        let neg = ((blk[74 + 4 * j + l / 8] >> (l % 8)) & 1) != 0;
                        dst[j * 32 + l] = s * mag * if neg { -1.0 } else { 1.0 };
                    }
                }
            }
        }
        GgmlType::IQ3XXS => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 0);
                let dst = &mut out[b * 256..(b + 1) * 256];
                for j in 0..8 {
                    let aux = read_le_u32(blk, 66 + 4 * j);
                    let sc = aux >> 28;
                    let s = d * (0.5f32 + sc as f32) * 0.5f32;
                    for l in 0..32 {
                        let idx = usize::from(blk[2 + 8 * j + l / 4]);
                        let mag = ((KIQ3XXSGRID[idx] >> (8 * (l % 4))) & 0xFF) as f32;
                        let signs = quant_signs7((aux >> (7 * (l / 8))) & 127);
                        let neg = ((signs >> (l % 8)) & 1) != 0;
                        dst[j * 32 + l] = s * mag * if neg { -1.0 } else { 1.0 };
                    }
                }
            }
        }
        GgmlType::IQ2XXS => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 0);
                let dst = &mut out[b * 256..(b + 1) * 256];
                for j in 0..8 {
                    let aux = read_le_u32(blk, 2 + 8 * j + 4);
                    let sc = aux >> 28;
                    let s = d * (0.5f32 + sc as f32) * 0.25f32;
                    for e in 0..4 {
                        let entry = KIQ2XXSGRID[usize::from(blk[2 + 8 * j + e])];
                        let signs = quant_signs7((aux >> (7 * e)) & 127);
                        for k in 0..8 {
                            let mag = ((entry >> (8 * k)) & 0xFF) as f32;
                            let neg = ((signs >> k) & 1) != 0;
                            dst[j * 32 + e * 8 + k] = s * mag * if neg { -1.0 } else { 1.0 };
                        }
                    }
                }
            }
        }
        GgmlType::IQ2XS => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 0);
                let dst = &mut out[b * 256..(b + 1) * 256];
                for j in 0..8 {
                    let sc_byte = blk[66 + j];
                    for e in 0..4 {
                        let sc = (sc_byte >> (4 * (e / 2))) & 15;
                        let s = d * (0.5f32 + f32::from(sc)) * 0.25f32;
                        let entry_u16 = u32::from(read_le_u16(blk, 2 + 8 * j + 2 * e));
                        let grid = KIQ2XSGRID[(entry_u16 & 511) as usize];
                        let signs = quant_signs7(entry_u16 >> 9);
                        for k in 0..8 {
                            let mag = ((grid >> (8 * k)) & 0xFF) as f32;
                            let neg = ((signs >> k) & 1) != 0;
                            dst[j * 32 + e * 8 + k] = s * mag * if neg { -1.0 } else { 1.0 };
                        }
                    }
                }
            }
        }
        GgmlType::IQ2S => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 0);
                let dst = &mut out[b * 256..(b + 1) * 256];
                for j in 0..8 {
                    let qh = u32::from(blk[66 + j]);
                    let sc_byte = blk[74 + j];
                    for e in 0..4 {
                        let sc = (sc_byte >> (4 * (e / 2))) & 15;
                        let s = d * (0.5f32 + f32::from(sc)) * 0.25f32;
                        let idx = (u32::from(blk[2 + 4 * j + e]) | (((qh >> (2 * e)) & 3) << 8))
                            as usize;
                        let grid = KIQ2SGRID[idx];
                        let signs = blk[34 + 4 * j + e];
                        for k in 0..8 {
                            let mag = ((grid >> (8 * k)) & 0xFF) as f32;
                            let neg = ((signs >> k) & 1) != 0;
                            dst[j * 32 + e * 8 + k] = s * mag * if neg { -1.0 } else { 1.0 };
                        }
                    }
                }
            }
        }
        GgmlType::IQ1S => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 0);
                let dst = &mut out[b * 256..(b + 1) * 256];
                for j in 0..8 {
                    let qh = u32::from(read_le_u16(blk, 34 + 2 * j));
                    let s = d * ((1 + 2 * ((qh >> 12) & 7)) as f32);
                    let delta = if ((qh >> 15) & 1) != 0 { -0.125f32 } else { 0.125f32 };
                    for e in 0..4 {
                        let idx =
                            (u32::from(blk[2 + 4 * j + e]) | (((qh >> (3 * e)) & 7) << 8)) as usize;
                        let gword = KIQ1SGRID[idx];
                        for k in 0..8 {
                            let g = (((gword >> (8 * (k % 4) + 4 * (k / 4))) & 15) as i32) - 1;
                            dst[j * 32 + e * 8 + k] = s * (g as f32 + delta);
                        }
                    }
                }
            }
        }
        GgmlType::IQ1M => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d_bits = (read_le_u16(blk, 48) >> 12)
                    | ((read_le_u16(blk, 50) >> 8) & 0x00F0)
                    | ((read_le_u16(blk, 52) >> 4) & 0x0F00)
                    | (read_le_u16(blk, 54) & 0xF000);
                let d = f16::from_bits(d_bits).to_f32();
                let dst = &mut out[b * 256..(b + 1) * 256];
                for j in 0..8 {
                    for e in 0..4 {
                        let sc = (read_le_u16(blk, 48 + 2 * (j / 2))
                            >> (6 * (j % 2) + 3 * (e / 2)))
                            & 7;
                        let h = blk[32 + 2 * j + e / 2] >> (4 * (e % 2));
                        let idx =
                            (u32::from(blk[4 * j + e]) | (u32::from(h & 7) << 8)) as usize;
                        let delta = if (h & 8) != 0 { -0.125f32 } else { 0.125f32 };
                        let s = d * ((1 + 2 * u32::from(sc)) as f32);
                        let gword = KIQ1SGRID[idx];
                        for k in 0..8 {
                            let g = (((gword >> (8 * (k % 4) + 4 * (k / 4))) & 15) as i32) - 1;
                            dst[j * 32 + e * 8 + k] = s * (g as f32 + delta);
                        }
                    }
                }
            }
        }
        GgmlType::MXFP4 => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let scale = e8m0_to_fp32_half(blk[0]);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for l in 0..16 {
                    let q = blk[1 + l];
                    dst[l] = f32::from(KFP4VALUES[(q & 0x0F) as usize]) * scale;
                    dst[16 + l] = f32::from(KFP4VALUES[(q >> 4) as usize]) * scale;
                }
            }
        }
        GgmlType::NVFP4 => {
            // llama.cpp `block_nvfp4`: 64 elems in 36 bytes (4 UE4M3 scales + 32B split-half nibbles).
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let dst = &mut out[b * 64..(b + 1) * 64];
                for s in 0..4 {
                    let raw_sc = blk[s];
                    let sc_byte = if raw_sc == 0x7F { 0 } else { raw_sc & 0x7F };
                    let e4m3 = decode_e4m3_f32(sc_byte);
                    let codes = &blk[4 + 8 * s..4 + 8 * s + 8];
                    for j in 0..8 {
                        let lo = (codes[j] & 0x0F) as usize;
                        let hi = (codes[j] >> 4) as usize;
                        // KFP4VALUES holds 2 * E2M1, so multiply by 0.5 * e4m3.
                        dst[16 * s + j] = (0.5f32 * e4m3) * f32::from(KFP4VALUES[lo]);
                        dst[16 * s + j + 8] = (0.5f32 * e4m3) * f32::from(KFP4VALUES[hi]);
                    }
                }
            }
        }
        GgmlType::Q2_0 | GgmlType::PQ2_0 => {
            for b in 0..n_blocks {
                let blk = &raw_row[b * bb..(b + 1) * bb];
                let d = read_le_f16(blk, 0);
                let dst = &mut out[b * be..(b + 1) * be];
                for l in 0..be {
                    let q = (blk[2 + l / 4] >> (2 * (l % 4))) & 3;
                    dst[l] = (i32::from(q) - 1) as f32 * d;
                }
            }
        }
        other => {
            return Err(MlxError::InvalidArg(format!(
                "dequantize_ggml_row_f32 does not support {}",
                other.name()
            )));
        }
    }

    if global_scale != 1.0f32 {
        for v in out.iter_mut() {
            *v *= global_scale;
        }
    }

    Ok(())
}

// ============================================================================
// Pure-Rust MDGG0001 Planar Unpacker (exact mirror of `quant_formats.h`)
// ============================================================================

#[inline]
fn quant_slot(e: usize) -> usize {
    8 * ((e >> 2) & 3) + 4 * (e >> 4) + (e & 3)
}

#[inline]
fn quant_tile_index(row: usize, block: usize, blocks: usize) -> usize {
    ((row / QUANT_TILE_ROWS) * blocks + block) * QUANT_TILE_ROWS + (row % QUANT_TILE_ROWS)
}

#[inline]
fn read_pair_4bit_slot(p0: &[u8], slot: usize) -> u32 {
    let c = slot / 8;
    let i = slot % 8;
    let word = read_le_u32(p0, 4 * c);
    let shift = (i & 1) * 16 + 4 * (i >> 1);
    (word >> shift) & 0x0F
}

#[inline]
fn read_packed_bits_slot(plane: &[u8], bits: usize, slot: usize) -> u32 {
    let per = 32 / bits;
    let w = slot / per;
    let i = slot % per;
    let word = read_le_u32(plane, 4 * w);
    (word >> (bits * i)) & ((1u32 << bits) - 1)
}

/// Unpacks an entire GPU `MDGG0001` [`GgufLinear`] back to row-major FP32
/// `[out_features * in_features]`, following `3rd/splash/.../quant_formats.h`
/// bit-for-bit. Used to verify GPU `gguf_repack.metal` losslessness.
#[allow(clippy::needless_range_loop)]
pub fn dequantize_mdgg_linear_f32(linear: &GgufLinear) -> Result<Vec<f32>, MlxError> {
    let p0_bytes = linear.plane0.to_vec_u8()?;
    let p1_bytes = match &linear.plane1 {
        Some(arr) => arr.to_vec_u8()?,
        None => Vec::new(),
    };
    let meta_bytes = linear.meta.to_vec_u8()?;

    let fmt = linear.fmt;
    let rows = linear.out_features;
    let cols = linear.in_features;
    let groups = cols / 32;
    let meta_units = groups / fmt.meta_groups();
    let p0_sz = fmt.plane0_bytes();
    let p1_sz = fmt.plane1_bytes();
    let mt_sz = fmt.meta_bytes();

    let mut out = vec![0.0f32; rows * cols];

    for n in 0..rows {
        for g in 0..groups {
            let b = g / fmt.meta_groups();
            let j = g % fmt.meta_groups();
            let p0_off = quant_tile_index(n, g, groups) * p0_sz;
            let p0 = &p0_bytes[p0_off..p0_off + p0_sz];
            let p1 = if p1_sz > 0 {
                let p1_off = quant_tile_index(n, g, groups) * p1_sz;
                &p1_bytes[p1_off..p1_off + p1_sz]
            } else {
                &[][..]
            };
            let mt_off = quant_tile_index(n, b, meta_units) * mt_sz;
            let mt = &meta_bytes[mt_off..mt_off + mt_sz];
            let dst = &mut out[n * cols + g * 32..n * cols + (g + 1) * 32];

            match fmt {
                GgufQuantFormat::Q4K | GgufQuantFormat::Q5K => {
                    let hdr0 = read_le_u32(mt, 0);
                    let hdr1 = read_le_u32(mt, 4);
                    let hdr2 = read_le_u32(mt, 8);
                    let hdr3 = read_le_u32(mt, 12);
                    let (sc, m) = if j < 4 {
                        let sh = 8 * j;
                        ((hdr1 >> sh) & 63, (hdr2 >> sh) & 63)
                    } else {
                        let sh = 8 * (j - 4);
                        let w = hdr3 >> sh;
                        (
                            (w & 0x0F) | (((hdr1 >> sh) >> 6) & 3) << 4,
                            ((w >> 4) & 0x0F) | (((hdr2 >> sh) >> 6) & 3) << 4,
                        )
                    };
                    let d = f16::from_bits((hdr0 & 0xFFFF) as u16).to_f32();
                    let dmin = f16::from_bits((hdr0 >> 16) as u16).to_f32();
                    let s = d * (sc as f32);
                    let dm = -(dmin * (m as f32));
                    let fifth = fmt == GgufQuantFormat::Q5K;
                    for e in 0..32 {
                        let slot = quant_slot(e);
                        let mut q = read_pair_4bit_slot(p0, slot);
                        if fifth {
                            q |= read_packed_bits_slot(p1, 1, slot) << 4;
                        }
                        dst[e] = s.mul_add(q as f32, dm);
                    }
                }
                GgufQuantFormat::Q6K => {
                    let d = read_le_f16(mt, 16);
                    let s0 = d * f32::from(mt[2 * j] as i8);
                    let s1 = d * f32::from(mt[2 * j + 1] as i8);
                    for e in 0..32 {
                        let slot = quant_slot(e);
                        let lo = read_pair_4bit_slot(p0, slot);
                        let hi = read_packed_bits_slot(p1, 2, slot);
                        let q = ((lo | (hi << 4)) as i32) - 32;
                        let s = if e < 16 { s0 } else { s1 };
                        dst[e] = s * (q as f32);
                    }
                }
                GgufQuantFormat::Q3K => {
                    let d = read_le_f16(mt, 0);
                    let t0 = read_le_u32(mt, 4);
                    let t1 = read_le_u32(mt, 8);
                    let t2 = read_le_u32(mt, 12);
                    let aux = match j >> 1 {
                        0 => (t0 & 0x0F0F_0F0F) | ((t2 & 0x0303_0303) << 4),
                        1 => (t1 & 0x0F0F_0F0F) | (((t2 >> 2) & 0x0303_0303) << 4),
                        2 => ((t0 >> 4) & 0x0F0F_0F0F) | (((t2 >> 4) & 0x0303_0303) << 4),
                        _ => ((t1 >> 4) & 0x0F0F_0F0F) | (((t2 >> 6) & 0x0303_0303) << 4),
                    };
                    let pair = aux >> (16 * (j & 1));
                    let s0 = d * (((pair & 0xFF) as i32) - 32) as f32;
                    let s1 = d * ((((pair >> 8) & 0xFF) as i32) - 32) as f32;
                    for e in 0..32 {
                        let slot = quant_slot(e);
                        let lo = read_packed_bits_slot(p0, 2, slot);
                        let hi = read_packed_bits_slot(p1, 1, slot);
                        let q = ((lo | (hi << 2)) as i32) - 4;
                        let s = if e < 16 { s0 } else { s1 };
                        dst[e] = s * (q as f32);
                    }
                }
                GgufQuantFormat::Q2K => {
                    let d = read_le_f16(mt, 0);
                    let dmin = read_le_f16(mt, 2);
                    let sc0 = mt[4 + 2 * j];
                    let sc1 = mt[4 + 2 * j + 1];
                    for e in 0..32 {
                        let slot = quant_slot(e);
                        let q = read_packed_bits_slot(p0, 2, slot);
                        let sc = if e < 16 { sc0 } else { sc1 };
                        dst[e] = (d * f32::from(sc & 0x0F))
                            .mul_add(q as f32, -(dmin * f32::from(sc >> 4)));
                    }
                }
                GgufQuantFormat::Q8_0 => {
                    let d = read_le_f16(mt, 0);
                    for e in 0..32 {
                        let slot = quant_slot(e);
                        let q = read_packed_bits_slot(p0, 8, slot) as u8 as i8;
                        dst[e] = d * f32::from(q);
                    }
                }
                GgufQuantFormat::Q4_0 | GgufQuantFormat::Q4_1 => {
                    let d = read_le_f16(mt, 0);
                    let is_q41 = fmt == GgufQuantFormat::Q4_1;
                    let m = if is_q41 { read_le_f16(mt, 2) } else { 0.0 };
                    for e in 0..32 {
                        let q = read_pair_4bit_slot(p0, quant_slot(e));
                        dst[e] = if is_q41 {
                            (q as f32).mul_add(d, m)
                        } else {
                            (q as i32 - 8) as f32 * d
                        };
                    }
                }
                GgufQuantFormat::Q5_0 | GgufQuantFormat::Q5_1 => {
                    let d = read_le_f16(mt, 0);
                    let is_q51 = fmt == GgufQuantFormat::Q5_1;
                    let m = if is_q51 { read_le_f16(mt, 2) } else { 0.0 };
                    for e in 0..32 {
                        let slot = quant_slot(e);
                        let q = read_pair_4bit_slot(p0, slot)
                            | (read_packed_bits_slot(p1, 1, slot) << 4);
                        dst[e] = if is_q51 {
                            (q as f32).mul_add(d, m)
                        } else {
                            (q as i32 - 16) as f32 * d
                        };
                    }
                }
                GgufQuantFormat::Iq4Nl => {
                    let d = read_le_f16(mt, 0);
                    for e in 0..32 {
                        let idx = read_packed_bits_slot(p0, 4, quant_slot(e)) as usize;
                        dst[e] = d * f32::from(KIQ4NLVALUES[idx]);
                    }
                }
                GgufQuantFormat::Iq4Xs => {
                    let d = read_le_f16(mt, 0);
                    let sh = u32::from(read_le_u16(mt, 2));
                    let sl = read_le_u32(mt, 4);
                    let ls = (((sl >> (4 * j)) & 0x0F) | (((sh >> (2 * j)) & 3) << 4)) as i32;
                    let s = d * ((ls - 32) as f32);
                    for e in 0..32 {
                        let idx = read_packed_bits_slot(p0, 4, quant_slot(e)) as usize;
                        dst[e] = s * f32::from(KIQ4NLVALUES[idx]);
                    }
                }
                GgufQuantFormat::Iq3S => {
                    let d = read_le_f16(mt, 0);
                    for c in 0..4 {
                        let q = read_le_u32(p0, 4 * c);
                        let g0 = KIQ3SGRID[((q & 0xFF) | ((q >> 16) & 0x100)) as usize];
                        let g1 = KIQ3SGRID[(((q >> 8) & 0xFF) | ((q >> 17) & 0x100)) as usize];
                        let signs = (q >> 16) & 0xFF;
                        let s = d * ((1 + 2 * ((q >> 26) & 0x0F)) as f32);
                        for k in 0..4 {
                            let m0 = ((g0 >> (8 * k)) & 0xFF) as f32;
                            let neg0 = ((signs >> k) & 1) != 0;
                            dst[4 * c + k] = s * m0 * if neg0 { -1.0 } else { 1.0 };

                            let m1 = ((g1 >> (8 * k)) & 0xFF) as f32;
                            let neg1 = ((signs >> (4 + k)) & 1) != 0;
                            dst[16 + 4 * c + k] = s * m1 * if neg1 { -1.0 } else { 1.0 };
                        }
                    }
                }
                GgufQuantFormat::Iq3Xxs => {
                    let d = read_le_f16(mt, 0);
                    let a0 = read_le_u32(p0, 0);
                    let a1 = read_le_u32(p0, 4);
                    let wb = read_le_u32(p1, 0);
                    let s = d * ((1 + 2 * (wb >> 28)) as f32) * 0.25f32;
                    for c in 0..4 {
                        let g0 = KIQ3XXSGRID[((a0 >> (8 * c)) & 0xFF) as usize];
                        let g1 = KIQ3XXSGRID[((a1 >> (8 * c)) & 0xFF) as usize];
                        let l = 7 * (c >> 1);
                        let h = 4 * (c & 1);
                        let signs = ((quant_signs7((wb >> l) & 127) >> h) & 0x0F)
                            | (((quant_signs7((wb >> (l + 14)) & 127) >> h) & 0x0F) << 4);
                        for k in 0..4 {
                            let m0 = ((g0 >> (8 * k)) & 0xFF) as f32;
                            let neg0 = ((signs >> k) & 1) != 0;
                            dst[4 * c + k] = s * m0 * if neg0 { -1.0 } else { 1.0 };

                            let m1 = ((g1 >> (8 * k)) & 0xFF) as f32;
                            let neg1 = ((signs >> (4 + k)) & 1) != 0;
                            dst[16 + 4 * c + k] = s * m1 * if neg1 { -1.0 } else { 1.0 };
                        }
                    }
                }
                GgufQuantFormat::Iq2S => {
                    let d = read_le_f16(mt, 0);
                    let ax = read_le_u32(p0, 0);
                    let ay = read_le_u32(p0, 4);
                    let wb = u32::from(read_le_u16(p1, 0));
                    let scales = wb >> 8;
                    let s0 = d * ((1 + 2 * (scales & 0x0F)) as f32) * 0.125f32;
                    let s1 = d * ((1 + 2 * ((scales >> 4) & 0x0F)) as f32) * 0.125f32;
                    for c in 0..4 {
                        let l = c >> 1;
                        let h = 4 * (c & 1);
                        let i0 = ((ax >> (8 * l)) & 0xFF) | (((wb >> (2 * l)) & 3) << 8);
                        let i1 = ((ax >> (8 * l + 16)) & 0xFF) | (((wb >> (2 * l + 4)) & 3) << 8);
                        let signs = ((ay >> (8 * l + h)) & 0x0F)
                            | (((ay >> (8 * l + 16 + h)) & 0x0F) << 4);
                        let half_shift = if (c & 1) != 0 { 32 } else { 0 };
                        let g0 = (KIQ2SGRID[i0 as usize] >> half_shift) as u32;
                        let g1 = (KIQ2SGRID[i1 as usize] >> half_shift) as u32;
                        for k in 0..4 {
                            let m0 = ((g0 >> (8 * k)) & 0xFF) as f32;
                            let neg0 = ((signs >> k) & 1) != 0;
                            dst[4 * c + k] = s0 * m0 * if neg0 { -1.0 } else { 1.0 };

                            let m1 = ((g1 >> (8 * k)) & 0xFF) as f32;
                            let neg1 = ((signs >> (4 + k)) & 1) != 0;
                            dst[16 + 4 * c + k] = s1 * m1 * if neg1 { -1.0 } else { 1.0 };
                        }
                    }
                }
                GgufQuantFormat::Mxfp4 => {
                    let scale = e8m0_to_fp32_half(mt[0]);
                    for e in 0..32 {
                        let idx = read_packed_bits_slot(p0, 4, quant_slot(e)) as usize;
                        dst[e] = f32::from(KFP4VALUES[idx]) * scale;
                    }
                }
                GgufQuantFormat::Nvfp4 | GgufQuantFormat::Nvfp464 => {
                    let g_val = f32::from_bits(read_le_u32(mt, mt_sz - 4));
                    let s0 = quant_e4m3_half_scaled(mt[2 * j]) * (128.0f32 * g_val);
                    let s1 = quant_e4m3_half_scaled(mt[2 * j + 1]) * (128.0f32 * g_val);
                    for e in 0..32 {
                        let idx = read_packed_bits_slot(p0, 4, quant_slot(e)) as usize;
                        let s = if e < 16 { s0 } else { s1 };
                        dst[e] = s * f32::from(KFP4VALUES[idx]);
                    }
                }
                GgufQuantFormat::Mxfp8 => {
                    let exp = u32::from(mt[0]);
                    let scale = f32::from_bits((exp + 8).min(255) << 23);
                    for e in 0..32 {
                        let code = read_packed_bits_slot(p0, 8, quant_slot(e)) as u8;
                        dst[e] = quant_e4m3_half_scaled(code) * scale;
                    }
                }
                GgufQuantFormat::Bf16 | GgufQuantFormat::Bf1664 => {
                    let g_val = f32::from_bits(read_le_u32(mt, 0));
                    for e in 0..32 {
                        let slot = quant_slot(e);
                        let bits = read_le_u16(p0, 2 * slot);
                        dst[e] = g_val * bf16::from_bits(bits).to_f32();
                    }
                }
                GgufQuantFormat::F16 | GgufQuantFormat::F1664 => {
                    let g_val = f32::from_bits(read_le_u32(mt, 0));
                    for e in 0..32 {
                        let slot = quant_slot(e);
                        let bits = read_le_u16(p0, 2 * slot);
                        dst[e] = g_val * f16::from_bits(bits).to_f32();
                    }
                }
                GgufQuantFormat::Iq2Xxs => {
                    let d = read_le_f16(mt, 0);
                    let ax = read_le_u32(p0, 0);
                    let ay = read_le_u32(p0, 4);
                    let s = d * ((1 + 2 * (ay >> 28)) as f32) * 0.125f32;
                    for c in 0..4 {
                        let l = 8 * (c >> 1);
                        let i0 = ((ax >> l) & 0xFF) as usize;
                        let i1 = ((ax >> (l + 16)) & 0xFF) as usize;
                        let sl = 7 * (c >> 1);
                        let h = 4 * (c & 1);
                        let signs = ((quant_signs7((ay >> sl) & 127) >> h) & 0x0F)
                            | (((quant_signs7((ay >> (sl + 14)) & 127) >> h) & 0x0F) << 4);
                        let half_shift = if (c & 1) != 0 { 32 } else { 0 };
                        let g0 = (KIQ2XXSGRID[i0] >> half_shift) as u32;
                        let g1 = (KIQ2XXSGRID[i1] >> half_shift) as u32;
                        for k in 0..4 {
                            let m0 = ((g0 >> (8 * k)) & 0xFF) as f32;
                            let neg0 = ((signs >> k) & 1) != 0;
                            dst[4 * c + k] = s * m0 * if neg0 { -1.0 } else { 1.0 };

                            let m1 = ((g1 >> (8 * k)) & 0xFF) as f32;
                            let neg1 = ((signs >> (4 + k)) & 1) != 0;
                            dst[16 + 4 * c + k] = s * m1 * if neg1 { -1.0 } else { 1.0 };
                        }
                    }
                }
                GgufQuantFormat::Iq2Xs => {
                    let d = read_le_f16(mt, 0);
                    let ax = read_le_u32(p0, 0);
                    let ay = read_le_u32(p0, 4);
                    let scales = u32::from(p1[0]);
                    let s0 = d * ((1 + 2 * (scales & 0x0F)) as f32) * 0.125f32;
                    let s1 = d * ((1 + 2 * ((scales >> 4) & 0x0F)) as f32) * 0.125f32;
                    for c in 0..4 {
                        let l = 16 * (c >> 1);
                        let h = 4 * (c & 1);
                        let e0 = (ax >> l) & 0xFFFF;
                        let e1 = (ay >> l) & 0xFFFF;
                        let signs = ((quant_signs7(e0 >> 9) >> h) & 0x0F)
                            | (((quant_signs7(e1 >> 9) >> h) & 0x0F) << 4);
                        let half_shift = if (c & 1) != 0 { 32 } else { 0 };
                        let g0 = (KIQ2XSGRID[(e0 & 511) as usize] >> half_shift) as u32;
                        let g1 = (KIQ2XSGRID[(e1 & 511) as usize] >> half_shift) as u32;
                        for k in 0..4 {
                            let m0 = ((g0 >> (8 * k)) & 0xFF) as f32;
                            let neg0 = ((signs >> k) & 1) != 0;
                            dst[4 * c + k] = s0 * m0 * if neg0 { -1.0 } else { 1.0 };

                            let m1 = ((g1 >> (8 * k)) & 0xFF) as f32;
                            let neg1 = ((signs >> (4 + k)) & 1) != 0;
                            dst[16 + 4 * c + k] = s1 * m1 * if neg1 { -1.0 } else { 1.0 };
                        }
                    }
                }
                GgufQuantFormat::Iq1S => {
                    let d = read_le_f16(mt, 0);
                    let wa = read_le_u32(p0, 0);
                    let qh = u32::from(read_le_u16(p1, 0));
                    let s = d * ((1 + 2 * ((qh >> 12) & 7)) as f32) * 0.125f32;
                    let neg_delta = ((qh >> 15) & 1) != 0;
                    let delta_code = if neg_delta { 0i32 } else { 2i32 };
                    for c in 0..4 {
                        let l = c >> 1;
                        let h = 4 * (c & 1);
                        let i0 = ((wa >> (8 * l)) & 0xFF) | (((qh >> (3 * l)) & 7) << 8);
                        let i1 = ((wa >> (8 * l + 16)) & 0xFF) | (((qh >> (3 * l + 6)) & 7) << 8);
                        let g0 = (KIQ1SGRID[i0 as usize] >> h) & 0x0F0F_0F0F;
                        let g1 = (KIQ1SGRID[i1 as usize] >> h) & 0x0F0F_0F0F;
                        for k in 0..4 {
                            let c0 = (((g0 >> (8 * k)) & 0x0F) as i32) * 8 + delta_code - 9;
                            let c1 = (((g1 >> (8 * k)) & 0x0F) as i32) * 8 + delta_code - 9;
                            dst[4 * c + k] = s * (c0 as f32);
                            dst[16 + 4 * c + k] = s * (c1 as f32);
                        }
                    }
                }
                GgufQuantFormat::Iq1M => {
                    let mx = read_le_u32(mt, 0);
                    let my = read_le_u32(mt, 4);
                    let d_bits = (((mx >> 12) & 0x0F)
                        | ((mx >> 24) & 0xF0)
                        | ((my >> 4) & 0x0F00)
                        | ((my >> 16) & 0xF000)) as u16;
                    let d = f16::from_bits(d_bits).to_f32();
                    let scales = (if j < 4 { mx } else { my }) >> (16 * ((j >> 1) & 1) + 6 * (j & 1));
                    let s0 = d * ((1 + 2 * (scales & 7)) as f32) * 0.125f32;
                    let s1 = d * ((1 + 2 * ((scales >> 3) & 7)) as f32) * 0.125f32;
                    let wa = read_le_u32(p0, 0);
                    let qh = u32::from(read_le_u16(p1, 0));
                    for c in 0..4 {
                        let l = c >> 1;
                        let h = 4 * (c & 1);
                        let i0 = ((wa >> (8 * l)) & 0xFF) | (((qh >> (4 * l)) & 7) << 8);
                        let i1 = ((wa >> (8 * l + 16)) & 0xFF) | (((qh >> (4 * l + 8)) & 7) << 8);
                        let d0 = if ((qh >> (4 * l + 3)) & 1) != 0 { 0i32 } else { 2i32 };
                        let d1 = if ((qh >> (4 * l + 11)) & 1) != 0 { 0i32 } else { 2i32 };
                        let g0 = (KIQ1SGRID[i0 as usize] >> h) & 0x0F0F_0F0F;
                        let g1 = (KIQ1SGRID[i1 as usize] >> h) & 0x0F0F_0F0F;
                        for k in 0..4 {
                            let c0 = (((g0 >> (8 * k)) & 0x0F) as i32) * 8 + d0 - 9;
                            let c1 = (((g1 >> (8 * k)) & 0x0F) as i32) * 8 + d1 - 9;
                            dst[4 * c + k] = s0 * (c0 as f32);
                            dst[16 + 4 * c + k] = s1 * (c1 as f32);
                        }
                    }
                }
                GgufQuantFormat::Q2_0 | GgufQuantFormat::Pq2_0 => {
                    let d = read_le_f16(mt, 0);
                    for e in 0..32 {
                        let q = read_packed_bits_slot(p0, 2, quant_slot(e)) as i32;
                        dst[e] = ((q - 1) as f32) * d;
                    }
                }
                GgufQuantFormat::Af4G64 | GgufQuantFormat::Af5G64 | GgufQuantFormat::Af8G64 => {
                    let s = bf16::from_bits(read_le_u16(mt, 0)).to_f32();
                    let z = bf16::from_bits(read_le_u16(mt, 2)).to_f32();
                    for e in 0..32 {
                        let slot = quant_slot(e);
                        let q = match fmt {
                            GgufQuantFormat::Af4G64 => read_pair_4bit_slot(p0, slot),
                            GgufQuantFormat::Af5G64 => {
                                let lo = read_pair_4bit_slot(p0, slot);
                                let hi = read_packed_bits_slot(p1, 1, slot);
                                lo | (hi << 4)
                            }
                            GgufQuantFormat::Af8G64 => u32::from(p0[slot]),
                            _ => unreachable!(),
                        };
                        dst[e] = (q as f32).mul_add(s, z);
                    }
                }
            }
        }
    }

    Ok(out)
}
