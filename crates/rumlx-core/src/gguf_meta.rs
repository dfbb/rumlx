//! Zero-GPU pure-Rust GGUF v2/v3 header, KV metadata, split-shard, `VARIANT/`
//! subdirectory, and `mmproj` vision projector scanner.
//!
//! Lives in `rumlx-core` so both `rumlx-core::discovery` and `rumlx-mlx::gguf`
//! share one canonical GGUF index without creating any circular crate
//! dependencies (`rumlx-core -> rumlx-mlx -> rumlx-llm`).
//!
//! Huge KV arrays (such as 250K-entry vocabularies and BPE merges) are
//! fast-skipped in milliseconds during initial header discovery via a 1 MiB
//! buffered sequential reader, recording their exact shard byte offset for
//! O(1) seek-and-read on demand.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::model_kind::CoreError;

/// GGUF magic bytes (`"GGUF"`).
pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";

/// Default GGUF tensor data alignment in bytes when `general.alignment` is absent.
pub const DEFAULT_GGUF_ALIGNMENT: u64 = 32;

/// Maximum KV count accepted from an untrusted header.
const MAX_KV_COUNT: u64 = 1 << 20;
/// Maximum tensor count accepted from an untrusted header.
const MAX_TENSOR_COUNT: u64 = 1 << 24;
/// Maximum single string byte length (64 MiB).
const MAX_STRING_BYTES: u64 = 64 << 20;
/// Maximum array element count accepted from an untrusted header.
const MAX_ARRAY_LEN: u64 = 1 << 26;
/// Maximum array nesting depth.
const MAX_NESTING_DEPTH: u32 = 16;
/// Maximum number of elements kept inline in [`GgufValue::Array`] during fast
/// header scan; larger arrays (e.g., 250K vocab strings) are fast-skipped and
/// recorded as [`GgufValue::SkippedArray`] for on-demand reads.
const INLINE_ARRAY_LIMIT: u64 = 1024;
/// Buffered reader chunk size (1 MiB) for millisecond-level header scanning.
const HEADER_BUF_BYTES: usize = 1024 * 1024;

// GGUF metadata value type discriminants (`gguf_type`).
pub const GGUF_TYPE_UINT8: u32 = 0;
pub const GGUF_TYPE_INT8: u32 = 1;
pub const GGUF_TYPE_UINT16: u32 = 2;
pub const GGUF_TYPE_INT16: u32 = 3;
pub const GGUF_TYPE_UINT32: u32 = 4;
pub const GGUF_TYPE_INT32: u32 = 5;
pub const GGUF_TYPE_FLOAT32: u32 = 6;
pub const GGUF_TYPE_BOOL: u32 = 7;
pub const GGUF_TYPE_STRING: u32 = 8;
pub const GGUF_TYPE_ARRAY: u32 = 9;
pub const GGUF_TYPE_UINT64: u32 = 10;
pub const GGUF_TYPE_INT64: u32 = 11;
pub const GGUF_TYPE_FLOAT64: u32 = 12;

/// GGML tensor storage types (`ggml_type`), matching `llama.cpp` `ggml-common.h`
/// and `3rd/splash/runtime/model/GgufFile.hpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1M = 29,
    BF16 = 30,
    MXFP4 = 39,
    NVFP4 = 40,
    Q2_0 = 42,
    PQ2_0 = 142,
}

impl GgmlType {
    /// Converts a raw GGUF `u32` type ID into [`GgmlType`].
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q8_1),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            15 => Some(Self::Q8K),
            16 => Some(Self::IQ2XXS),
            17 => Some(Self::IQ2XS),
            18 => Some(Self::IQ3XXS),
            19 => Some(Self::IQ1S),
            20 => Some(Self::IQ4NL),
            21 => Some(Self::IQ3S),
            22 => Some(Self::IQ2S),
            23 => Some(Self::IQ4XS),
            24 => Some(Self::I8),
            25 => Some(Self::I16),
            26 => Some(Self::I32),
            27 => Some(Self::I64),
            28 => Some(Self::F64),
            29 => Some(Self::IQ1M),
            30 => Some(Self::BF16),
            39 => Some(Self::MXFP4),
            40 => Some(Self::NVFP4),
            42 => Some(Self::Q2_0),
            142 => Some(Self::PQ2_0),
            _ => None,
        }
    }

    /// Canonical GGML type name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::IQ2XXS => "IQ2_XXS",
            Self::IQ2XS => "IQ2_XS",
            Self::IQ3XXS => "IQ3_XXS",
            Self::IQ1S => "IQ1_S",
            Self::IQ4NL => "IQ4_NL",
            Self::IQ3S => "IQ3_S",
            Self::IQ2S => "IQ2_S",
            Self::IQ4XS => "IQ4_XS",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F64 => "F64",
            Self::IQ1M => "IQ1_M",
            Self::BF16 => "BF16",
            Self::MXFP4 => "MXFP4",
            Self::NVFP4 => "NVFP4",
            Self::Q2_0 => "Q2_0",
            Self::PQ2_0 => "PQ2_0",
        }
    }

    /// Elements per GGML storage block (`1` for scalar float/int types).
    pub const fn block_elements(self) -> u64 {
        match self {
            Self::F32
            | Self::F16
            | Self::BF16
            | Self::F64
            | Self::I8
            | Self::I16
            | Self::I32
            | Self::I64 => 1,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::IQ4NL
            | Self::MXFP4 => 32,
            Self::NVFP4 | Self::Q2_0 => 64,
            Self::PQ2_0 => 128,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q8K
            | Self::IQ2XXS
            | Self::IQ2XS
            | Self::IQ3XXS
            | Self::IQ1S
            | Self::IQ3S
            | Self::IQ2S
            | Self::IQ4XS
            | Self::IQ1M => 256,
        }
    }

    /// Bytes per GGML storage block.
    pub const fn block_bytes(self) -> u64 {
        match self {
            Self::I8 => 1,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
            Self::MXFP4 => 17,
            Self::Q4_0 | Self::IQ4NL | Self::Q2_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 | Self::PQ2_0 => 34,
            Self::Q8_1 | Self::NVFP4 => 36,
            Self::IQ1S => 50,
            Self::IQ1M => 56,
            Self::IQ2XXS => 66,
            Self::IQ2XS => 74,
            Self::IQ2S => 82,
            Self::Q2K => 84,
            Self::IQ3XXS => 98,
            Self::Q3K | Self::IQ3S => 110,
            Self::IQ4XS => 136,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
        }
    }

    /// Returns `true` for block-quantized GGML types (excludes F32/F16/BF16/F64 and integers).
    pub const fn is_quantized(self) -> bool {
        self.block_elements() > 1
    }

    /// Returns `true` for native floating-point storage types (`F32`, `F16`, `BF16`, `F64`).
    pub const fn is_native_float(self) -> bool {
        matches!(self, Self::F32 | Self::F16 | Self::BF16 | Self::F64)
    }

    /// Returns `true` if this type has an `MDGG0001` planar GPU repack format.
    pub const fn supports_mdgg(self) -> bool {
        !matches!(
            self,
            Self::F32
                | Self::F64
                | Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
                | Self::Q8_1
                | Self::Q8K
        )
    }

    /// Minimum `K` column multiple required by `MDGG0001` GEMM tiles (`max(block_elements, 64)`).
    pub const fn mdgg_column_unit(self) -> u64 {
        let be = self.block_elements();
        if be > 64 { be } else { 64 }
    }

    /// Computes exact unpadded bytes for one contiguous row of `cols` elements.
    pub fn row_bytes(self, cols: u64) -> Result<u64, CoreError> {
        let be = self.block_elements();
        if !cols.is_multiple_of(be) {
            return Err(CoreError::InvalidConfig(format!(
                "GGML type {} requires row width multiple of {be}, got {cols}",
                self.name()
            )));
        }
        (cols / be)
            .checked_mul(self.block_bytes())
            .ok_or_else(|| CoreError::InvalidConfig("GGUF row_bytes overflow".into()))
    }

    /// Computes `(row_bytes, num_rows, total_bytes)` for GGUF dimensions `dims`
    /// where `dims[0]` is the fastest (innermost row width) axis.
    pub fn tensor_byte_layout(self, dims: &[u64]) -> Result<(u64, u64, u64), CoreError> {
        if dims.is_empty() {
            return Ok((0, 0, 0));
        }
        let row_bytes = self.row_bytes(dims[0])?;
        let mut num_rows = 1u64;
        for &d in &dims[1..] {
            num_rows = num_rows
                .checked_mul(d)
                .ok_or_else(|| CoreError::InvalidConfig("GGUF num_rows overflow".into()))?;
        }
        let total_bytes = row_bytes
            .checked_mul(num_rows)
            .ok_or_else(|| CoreError::InvalidConfig("GGUF tensor byte_len overflow".into()))?;
        Ok((row_bytes, num_rows, total_bytes))
    }
}

/// Exact 5-class tensor routing contract for native GGUF loading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GgufTensorClass {
    /// Non-`F32` quantized 2D/3D projection or MoE expert matrix with `N >= 64`,
    /// `N % 64 == 0`, and `K % mdgg_column_unit == 0` (plus 3D 16-bit MoE experts
    /// eligible for lossless `MXFP8` conversion), repacked on GPU into `MDGG0001`.
    MdggPlanar,
    /// Small or unaligned quantized tensor (`N < 64`, `N % 64 != 0`, or unaligned `K`,
    /// such as `hc_*_inject` `N=4` or `ssm_{alpha,beta}` `N=48`): dequantized
    /// block-by-block to BF16/F32 at load time, never forced into `MDGG0001`.
    SmallQuantDequant,
    /// Native floating-point or integer tensor (`F32`/`BF16`/`F16`, e.g.,
    /// `ffn_gate_inp*` F32 router gates, norms, `indexer.{q,k}_proj`, `mmproj`).
    NativeFloat,
    /// Quantized `token_embd.weight` (e.g., `IQ3_S`): kept as native GGML row
    /// bytes in GPU/RAM for on-the-fly row gather & dequantization.
    RawEmbedRows,
    /// Disk-resident huge table (`per_layer_token_embd.weight`, e.g., 26.822 GiB
    /// `IQ4_NL`): never loaded into RAM; kept as `F_NOCACHE` file offset + row stride
    /// for SSD `PleRowCache` streaming.
    SsdStreamingRows,
}

/// Classifies a GGUF tensor into one of the 5 loading classes without reading
/// any tensor payload bytes.
pub fn classify_tensor(info: &GgufTensorInfo) -> GgufTensorClass {
    let name = info.name.as_str();
    if name == "per_layer_token_embd.weight"
        || name.ends_with(".per_layer_token_embd.weight")
        || name.starts_with("per_layer_token_embd.")
    {
        return GgufTensorClass::SsdStreamingRows;
    }

    if name == "token_embd.weight" || name.ends_with(".token_embd.weight") {
        return if info.ggml_type.is_quantized() {
            GgufTensorClass::RawEmbedRows
        } else {
            GgufTensorClass::NativeFloat
        };
    }

    if !info.ggml_type.is_quantized() {
        // 3D BF16/F16 MoE expert stacks (`[K, N, E]`) route to `MdggPlanar` so
        // the loader can apply lossless `MXFP8` auto-detection and GPU repack.
        if matches!(info.ggml_type, GgmlType::BF16 | GgmlType::F16)
            && info.dims.len() == 3
            && info.dims[0] >= 64
            && info.dims[0].is_multiple_of(64)
            && info.dims[1] >= 64
            && info.dims[1].is_multiple_of(64)
            && info.dims[2] > 0
        {
            return GgufTensorClass::MdggPlanar;
        }
        return GgufTensorClass::NativeFloat;
    }

    let col_unit = info.ggml_type.mdgg_column_unit();
    if (info.dims.len() == 2 || info.dims.len() == 3)
        && info.ggml_type.supports_mdgg()
        && info.dims[0] > 0
        && info.dims[0].is_multiple_of(col_unit)
        && info.dims[1] >= 64
        && info.dims[1].is_multiple_of(64)
        && (info.dims.len() == 2 || info.dims[2] > 0)
    {
        GgufTensorClass::MdggPlanar
    } else {
        GgufTensorClass::SmallQuantDequant
    }
}

/// Typed GGUF KV metadata value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    U64(u64),
    I64(i64),
    F64(f64),
    String(String),
    Array(Vec<GgufValue>),
    /// Large array (> 1024 entries) fast-skipped during header scan; holds exact
    /// byte offset of the first element in `shards[shard_index]` for O(1) on-demand reads.
    SkippedArray {
        element_type: u32,
        len: u64,
        file_offset: u64,
        shard_index: usize,
    },
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
            Self::U32(v) => Some(u64::from(v)),
            Self::U64(v) => Some(v),
            Self::I8(v) if v >= 0 => Some(v as u64),
            Self::I16(v) if v >= 0 => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::I8(v) => Some(i64::from(v)),
            Self::I16(v) => Some(i64::from(v)),
            Self::I32(v) => Some(i64::from(v)),
            Self::I64(v) => Some(v),
            Self::U8(v) => Some(i64::from(v)),
            Self::U16(v) => Some(i64::from(v)),
            Self::U32(v) => Some(i64::from(v)),
            Self::U64(v) => i64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F32(v) => Some(f64::from(v)),
            Self::F64(v) => Some(v),
            Self::U8(v) => Some(f64::from(v)),
            Self::I8(v) => Some(f64::from(v)),
            Self::U16(v) => Some(f64::from(v)),
            Self::I16(v) => Some(f64::from(v)),
            Self::U32(v) => Some(f64::from(v)),
            Self::I32(v) => Some(f64::from(v)),
            Self::U64(v) => Some(v as f64),
            Self::I64(v) => Some(v as f64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    pub fn array_len(&self) -> Option<u64> {
        match self {
            Self::Array(v) => Some(v.len() as u64),
            Self::SkippedArray { len, .. } => Some(*len),
            _ => None,
        }
    }
}

/// Complete location and geometric metadata for a single GGUF tensor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufTensorInfo {
    pub name: String,
    /// GGUF dimension order: `dims[0]` is fastest (`K`), `dims[1]` is rows (`N`),
    /// `dims[2]` (if 3D MoE) is experts (`E`).
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub shard_index: usize,
    pub shard_path: PathBuf,
    /// Byte offset relative to the shard's aligned tensor data section start.
    pub relative_offset: u64,
    /// Absolute byte offset in `shard_path` (`data_offset + relative_offset`).
    pub file_offset: u64,
    /// Exact unpadded byte length of the tensor payload.
    pub byte_len: u64,
    /// Bytes per contiguous row (`dims[0]` elements).
    pub row_bytes: u64,
    /// Number of contiguous rows (`product(dims[1..])`, or `1` for 1D tensors).
    pub num_rows: u64,
}

/// Metadata summary for a single GGUF shard file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufShardInfo {
    pub path: PathBuf,
    pub file_size: u64,
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub tensor_count: u64,
}

/// Parsed single-file GGUF sub-index (used for paired `mmproj-*.gguf` vision projectors).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufSubIndex {
    pub path: PathBuf,
    pub file_size: u64,
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub kv: BTreeMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
    tensor_index: HashMap<String, usize>,
}

impl GgufSubIndex {
    pub fn tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensor_index.get(name).map(|&idx| &self.tensors[idx])
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.kv.get(key).and_then(GgufValue::as_str)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.kv.get(key).and_then(GgufValue::as_u64)
    }

    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.kv.get(key).and_then(GgufValue::as_f64)
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.kv.get(key).and_then(GgufValue::as_bool)
    }
}

/// Discovered GGUF model file bundle inside a directory (main shards + ranked projectors).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufModelFiles {
    pub model_id: String,
    pub source_dir: PathBuf,
    pub shards: Vec<PathBuf>,
    pub projectors: Vec<PathBuf>,
}

/// Complete zero-GPU metadata index of a single-file or split GGUF model plus
/// its optional paired `mmproj-*.gguf` vision projector.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufMetadataIndex {
    pub model_id: String,
    pub root_path: PathBuf,
    pub version: u32,
    pub alignment: u64,
    pub shards: Vec<GgufShardInfo>,
    pub kv: BTreeMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
    tensor_index: HashMap<String, usize>,
    pub mmproj: Option<GgufSubIndex>,
    pub all_projectors: Vec<PathBuf>,
}

impl GgufMetadataIndex {
    /// Opens a single `.gguf` file, any shard of a split `*-0000K-of-0000N.gguf`
    /// bundle, or a directory containing GGUF files (including `VARIANT/`
    /// subdirectories and paired `mmproj-*.gguf`).
    ///
    /// Automatically skips `imatrix*.gguf` and `mtp-*.gguf`, and fast-skips large
    /// vocabulary arrays (> 1024 entries) for millisecond-level header discovery.
    pub fn open_dir_or_file(path: &Path) -> Result<Self, CoreError> {
        if !path.exists() {
            return Err(CoreError::NotFound(format!(
                "GGUF path does not exist: {}",
                path.display()
            )));
        }
        let bundle = if path.is_file() {
            resolve_file_bundle(path)?
        } else if path.is_dir() {
            let models = discover_gguf_models(path)?;
            models.into_iter().next().ok_or_else(|| {
                CoreError::NotFound(format!(
                    "no valid GGUF model files found in {}",
                    path.display()
                ))
            })?
        } else {
            return Err(CoreError::InvalidConfig(format!(
                "unsupported GGUF path type: {}",
                path.display()
            )));
        };

        Self::open_bundle(bundle)
    }

    /// Parses an already-discovered [`GgufModelFiles`] bundle.
    pub fn open_bundle(bundle: GgufModelFiles) -> Result<Self, CoreError> {
        if bundle.shards.is_empty() {
            return Err(CoreError::InvalidConfig(
                "GGUF model bundle contains no shard files".into(),
            ));
        }

        let mut shards = Vec::with_capacity(bundle.shards.len());
        let mut kv = BTreeMap::new();
        let mut tensors = Vec::new();
        let mut tensor_index = HashMap::new();
        let mut root_version = 0u32;
        let mut root_alignment = DEFAULT_GGUF_ALIGNMENT;

        for (shard_idx, shard_path) in bundle.shards.iter().enumerate() {
            let is_first = shard_idx == 0;
            let default_alignment = if is_first {
                DEFAULT_GGUF_ALIGNMENT
            } else {
                root_alignment
            };
            let parsed = parse_single_shard(shard_path, shard_idx, is_first, default_alignment)?;
            if is_first {
                root_version = parsed.shard.version;
                root_alignment = parsed.shard.alignment;
                kv = parsed.kv;
            } else if let Some(split_no) = parsed.split_no
                && split_no != shard_idx as u64
            {
                return Err(CoreError::InvalidConfig(format!(
                    "GGUF shard {} reports split.no={split_no}, expected {shard_idx}",
                    shard_path.display()
                )));
            }

            shards.push(parsed.shard);
            for t in parsed.tensors {
                let idx = tensors.len();
                if tensor_index.insert(t.name.clone(), idx).is_some() {
                    return Err(CoreError::InvalidConfig(format!(
                        "duplicate GGUF tensor name across shards: {}",
                        t.name
                    )));
                }
                tensors.push(t);
            }
        }

        if let Some(expected_shards) = kv.get("split.count").and_then(GgufValue::as_u64)
            && expected_shards != shards.len() as u64
        {
            return Err(CoreError::InvalidConfig(format!(
                "GGUF split.count={expected_shards} does not match discovered shard count {}",
                shards.len()
            )));
        }

        if let Some(expected_tensors) = kv.get("split.tensors.count").and_then(GgufValue::as_u64)
            && expected_tensors != tensors.len() as u64
        {
            return Err(CoreError::InvalidConfig(format!(
                "GGUF split.tensors.count={expected_tensors} does not match parsed tensor count {}",
                tensors.len()
            )));
        }

        let mmproj = if let Some(proj_path) = bundle.projectors.first() {
            let parsed = parse_single_shard(proj_path, 0, true, DEFAULT_GGUF_ALIGNMENT)?;
            let mut sub_index = HashMap::with_capacity(parsed.tensors.len());
            for (i, t) in parsed.tensors.iter().enumerate() {
                sub_index.insert(t.name.clone(), i);
            }
            Some(GgufSubIndex {
                path: proj_path.clone(),
                file_size: parsed.shard.file_size,
                version: parsed.shard.version,
                alignment: parsed.shard.alignment,
                data_offset: parsed.shard.data_offset,
                kv: parsed.kv,
                tensors: parsed.tensors,
                tensor_index: sub_index,
            })
        } else {
            None
        };

        Ok(Self {
            model_id: bundle.model_id,
            root_path: bundle.source_dir,
            version: root_version,
            alignment: root_alignment,
            shards,
            kv,
            tensors,
            tensor_index,
            mmproj,
            all_projectors: bundle.projectors,
        })
    }

    /// Looks up a main-model tensor by exact GGUF name.
    pub fn tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensor_index.get(name).map(|&idx| &self.tensors[idx])
    }

    /// Looks up a tensor in the paired `mmproj` sub-index (if present).
    pub fn mmproj_tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.mmproj.as_ref().and_then(|m| m.tensor(name))
    }

    /// Returns the `general.architecture` string if present.
    pub fn architecture(&self) -> Option<&str> {
        self.get_str("general.architecture")
    }

    /// Returns vocabulary size from `tokenizer.ggml.tokens` (works even when the
    /// 250K string array was fast-skipped during header scan).
    pub fn vocab_size(&self) -> Option<usize> {
        self.kv
            .get("tokenizer.ggml.tokens")
            .and_then(GgufValue::array_len)
            .and_then(|n| usize::try_from(n).ok())
    }

    /// Total on-disk byte size of all main shards plus the primary `mmproj` (if any).
    pub fn total_disk_bytes(&self) -> u64 {
        let main: u64 = self.shards.iter().map(|s| s.file_size).sum();
        let proj = self.mmproj.as_ref().map_or(0, |m| m.file_size);
        main.saturating_add(proj)
    }

    pub fn kv(&self, key: &str) -> Option<&GgufValue> {
        self.kv.get(key)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.kv.get(key).and_then(GgufValue::as_str)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.kv.get(key).and_then(GgufValue::as_u64)
    }

    pub fn get_i64(&self, key: &str) -> Option<i64> {
        self.kv.get(key).and_then(GgufValue::as_i64)
    }

    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.kv.get(key).and_then(GgufValue::as_f64)
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.kv.get(key).and_then(GgufValue::as_bool)
    }

    pub fn get_u64_array(&self, key: &str) -> Option<Vec<u64>> {
        match self.kv.get(key)? {
            GgufValue::Array(items) => items.iter().map(GgufValue::as_u64).collect(),
            _ => None,
        }
    }

    pub fn get_i64_array(&self, key: &str) -> Option<Vec<i64>> {
        match self.kv.get(key)? {
            GgufValue::Array(items) => items.iter().map(GgufValue::as_i64).collect(),
            _ => None,
        }
    }

    pub fn get_f64_array(&self, key: &str) -> Option<Vec<f64>> {
        match self.kv.get(key)? {
            GgufValue::Array(items) => items.iter().map(GgufValue::as_f64).collect(),
            _ => None,
        }
    }

    /// Reads a string array KV on demand (works seamlessly for both inline arrays
    /// and fast-skipped 250K vocabulary / merge arrays via direct O(1) file seek).
    pub fn read_string_array(&self, key: &str) -> Result<Vec<String>, CoreError> {
        match self.kv.get(key) {
            Some(GgufValue::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let s = item.as_str().ok_or_else(|| {
                        CoreError::InvalidConfig(format!(
                            "GGUF KV `{key}` contains non-string element"
                        ))
                    })?;
                    out.push(s.to_owned());
                }
                Ok(out)
            }
            Some(&GgufValue::SkippedArray {
                element_type,
                len,
                file_offset,
                shard_index,
            }) => {
                if element_type != GGUF_TYPE_STRING {
                    return Err(CoreError::InvalidConfig(format!(
                        "GGUF KV `{key}` expected string array (type 8), got type {element_type}"
                    )));
                }
                let shard = self.shards.get(shard_index).ok_or_else(|| {
                    CoreError::InvalidConfig(format!("invalid shard index {shard_index}"))
                })?;
                let mut reader = BufHeaderReader::open_at(&shard.path, file_offset)?;
                let count = usize::try_from(len).map_err(|_| {
                    CoreError::InvalidConfig(format!("GGUF array `{key}` too large"))
                })?;
                let mut out = Vec::with_capacity(count);
                for _ in 0..count {
                    out.push(reader.read_string()?);
                }
                Ok(out)
            }
            Some(_) => Err(CoreError::InvalidConfig(format!(
                "GGUF KV `{key}` is not an array"
            ))),
            None => Err(CoreError::NotFound(format!(
                "missing GGUF metadata key `{key}`"
            ))),
        }
    }

    /// Reads an integer (`i32`) array KV on demand (e.g., `tokenizer.ggml.token_type`).
    pub fn read_i32_array(&self, key: &str) -> Result<Vec<i32>, CoreError> {
        match self.kv.get(key) {
            Some(GgufValue::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let v = item.as_i64().and_then(|n| i32::try_from(n).ok()).ok_or_else(|| {
                        CoreError::InvalidConfig(format!(
                            "GGUF KV `{key}` contains non-i32 element"
                        ))
                    })?;
                    out.push(v);
                }
                Ok(out)
            }
            Some(&GgufValue::SkippedArray {
                element_type,
                len,
                file_offset,
                shard_index,
            }) => {
                let shard = self.shards.get(shard_index).ok_or_else(|| {
                    CoreError::InvalidConfig(format!("invalid shard index {shard_index}"))
                })?;
                let mut reader = BufHeaderReader::open_at(&shard.path, file_offset)?;
                let count = usize::try_from(len).map_err(|_| {
                    CoreError::InvalidConfig(format!("GGUF array `{key}` too large"))
                })?;
                let mut out = Vec::with_capacity(count);
                for _ in 0..count {
                    let v = match element_type {
                        GGUF_TYPE_INT32 => reader.read_i32()?,
                        GGUF_TYPE_UINT32 => i32::try_from(reader.read_u32()?).map_err(|_| {
                            CoreError::InvalidConfig(format!("u32 overflow in `{key}`"))
                        })?,
                        GGUF_TYPE_INT8 => i32::from(reader.read_i8()?),
                        GGUF_TYPE_UINT8 => i32::from(reader.read_u8()?),
                        GGUF_TYPE_INT16 => i32::from(reader.read_i16()?),
                        GGUF_TYPE_UINT16 => i32::from(reader.read_u16()?),
                        other => {
                            return Err(CoreError::InvalidConfig(format!(
                                "GGUF KV `{key}` expected integer array, got type {other}"
                            )));
                        }
                    };
                    out.push(v);
                }
                Ok(out)
            }
            Some(_) => Err(CoreError::InvalidConfig(format!(
                "GGUF KV `{key}` is not an array"
            ))),
            None => Err(CoreError::NotFound(format!(
                "missing GGUF metadata key `{key}`"
            ))),
        }
    }
}

// ============================================================================
// File & Directory Discovery (Single, Split, VARIANT/, mmproj, Skip imatrix/mtp)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GgufFileKind {
    Model,
    Mmproj,
    Imatrix,
    Mtp,
    Ignored,
}

fn classify_gguf_filename(name: &str) -> GgufFileKind {
    if name.starts_with('.') {
        return GgufFileKind::Ignored;
    }
    let lower = name.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        return GgufFileKind::Ignored;
    }
    if lower.contains("mmproj") {
        return GgufFileKind::Mmproj;
    }
    if lower.contains("imatrix") {
        return GgufFileKind::Imatrix;
    }
    if lower.starts_with("mtp-") || lower.starts_with("mtp_") || lower == "mtp.gguf" {
        return GgufFileKind::Mtp;
    }
    GgufFileKind::Model
}

/// Parses `^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<count>\d{5})\.gguf$` (case-insensitive).
pub fn parse_split_filename(name: &str) -> Option<(String, u32, u32)> {
    let lower = name.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        return None;
    }
    let stem = &name[..name.len() - 5];
    let lower_stem = &lower[..lower.len() - 5];
    // Expected suffix: `-IIIII-of-NNNNN` (15 ASCII bytes)
    if stem.len() <= 15 {
        return None;
    }
    let suffix_start = stem.len() - 15;
    let suffix = &lower_stem[suffix_start..];
    let bytes = suffix.as_bytes();
    if bytes[0] != b'-'
        || &bytes[6..10] != b"-of-"
        || !bytes[1..6].iter().all(u8::is_ascii_digit)
        || !bytes[10..15].iter().all(u8::is_ascii_digit)
    {
        return None;
    }
    let index: u32 = suffix[1..6].parse().ok()?;
    let count: u32 = suffix[10..15].parse().ok()?;
    if count == 0 || index == 0 || index > count {
        return None;
    }
    Some((stem[..suffix_start].to_string(), index, count))
}

/// Ranks `mmproj` filenames with preference `bf16 > f16 > f32 > other`.
fn projector_rank(name: &str) -> (usize, String) {
    let base = name.rsplit('/').next().unwrap_or(name).to_ascii_lowercase();
    const PREF: [&str; 3] = ["bf16", "f16", "f32"];
    for (rank, tag) in PREF.iter().enumerate() {
        if contains_bounded_token(&base, tag) {
            return (rank, name.to_string());
        }
    }
    (PREF.len(), name.to_string())
}

fn contains_bounded_token(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let end = abs + needle.len();
        let left_ok = abs == 0 || matches!(bytes[abs - 1], b'-' | b'_' | b'.');
        let right_ok = end == bytes.len() || matches!(bytes[end], b'-' | b'_' | b'.');
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

/// Matches `(?:UD-)?[A-Za-z0-9_]+-PLE\d+` (case-insensitive), matching `omlx/gguf.py`.
fn is_ple_variant_folder(folder: &str) -> bool {
    let upper = folder.to_ascii_uppercase();
    let rest = upper.strip_prefix("UD-").unwrap_or(&upper);
    let Some((head, digits)) = rest.rsplit_once("-PLE") else {
        return false;
    };
    !head.is_empty()
        && head.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        && !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
}

fn is_split_variant_pair(folder: &str, filename: &str) -> bool {
    if folder.is_empty() || folder.starts_with('.') || folder.contains('/') {
        return false;
    }
    if classify_gguf_filename(filename) != GgufFileKind::Model {
        return false;
    }
    let Some((prefix, _, _)) = parse_split_filename(filename) else {
        return false;
    };
    prefix
        .to_ascii_lowercase()
        .ends_with(&format!("-{}", folder.to_ascii_lowercase()))
        || is_ple_variant_folder(folder)
}

fn list_dir_ggufs(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| !n.starts_with('.') && n.to_ascii_lowercase().ends_with(".gguf"))
        })
        .collect();
    out.sort();
    out
}

fn find_projectors(dir: &Path) -> Vec<PathBuf> {
    let mut projs: Vec<PathBuf> = list_dir_ggufs(dir)
        .into_iter()
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| classify_gguf_filename(n) == GgufFileKind::Mmproj)
        })
        .collect();
    projs.sort_by(|a, b| {
        let ka = projector_rank(a.file_name().and_then(|n| n.to_str()).unwrap_or(""));
        let kb = projector_rank(b.file_name().and_then(|n| n.to_str()).unwrap_or(""));
        ka.cmp(&kb)
    });
    projs
}

fn validate_complete_split(mut parts: Vec<(u32, u32, PathBuf)>) -> Option<Vec<PathBuf>> {
    if parts.is_empty() {
        return None;
    }
    parts.sort_by_key(|(idx, _, _)| *idx);
    let expected_count = parts[0].1;
    if parts.len() != expected_count as usize {
        return None;
    }
    for (i, (idx, cnt, _)) in parts.iter().enumerate() {
        if *cnt != expected_count || *idx != (i as u32 + 1) {
            return None;
        }
    }
    Some(parts.into_iter().map(|(_, _, p)| p).collect())
}

/// Discovers all complete GGUF models (single files, split shards, and `VARIANT/`
/// split subdirectories) in `dir`, automatically skipping `imatrix*.gguf` and
/// `mtp-*.gguf` and pairing ranked `mmproj-*.gguf` projectors (`bf16 > f16 > f32`).
pub fn discover_gguf_models(dir: &Path) -> Result<Vec<GgufModelFiles>, CoreError> {
    if !dir.is_dir() {
        return Err(CoreError::NotFound(format!(
            "GGUF directory not found: {}",
            dir.display()
        )));
    }

    let root_projs = find_projectors(dir);
    let mut models = Vec::new();

    // 1. Root-level `.gguf` files (single models + root split groups).
    let mut root_splits: BTreeMap<String, Vec<(u32, u32, PathBuf)>> = BTreeMap::new();
    for path in list_dir_ggufs(dir) {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if classify_gguf_filename(name) != GgufFileKind::Model {
            continue;
        }
        if let Some((prefix, idx, cnt)) = parse_split_filename(name) {
            root_splits.entry(prefix).or_default().push((idx, cnt, path));
        } else {
            let model_id = name[..name.len() - 5].to_string();
            models.push(GgufModelFiles {
                model_id,
                source_dir: dir.to_path_buf(),
                shards: vec![path],
                projectors: root_projs.clone(),
            });
        }
    }
    for (prefix, parts) in root_splits {
        if let Some(shards) = validate_complete_split(parts) {
            models.push(GgufModelFiles {
                model_id: prefix,
                source_dir: dir.to_path_buf(),
                shards,
                projectors: root_projs.clone(),
            });
        }
    }

    // 2. Immediate `VARIANT/` subdirectories containing split shards.
    if let Ok(entries) = fs::read_dir(dir) {
        let mut subdirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| !n.starts_with('.'))
                    && !p.join("config.json").is_file()
            })
            .collect();
        subdirs.sort();

        for subdir in subdirs {
            let Some(folder) = subdir.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let sub_files = list_dir_ggufs(&subdir);
            let mut variant_parts: Vec<(String, u32, u32, PathBuf)> = Vec::new();
            for path in &sub_files {
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if is_split_variant_pair(folder, name)
                    && let Some((prefix, idx, cnt)) = parse_split_filename(name)
                {
                    variant_parts.push((prefix, idx, cnt, path.clone()));
                }
            }
            if variant_parts.is_empty() {
                continue;
            }

            // First try grouping the entire VARIANT/ folder as one split set (handles
            // PLE table shards with distinct prefixes sharing shard numbering).
            let folder_tuple: Vec<(u32, u32, PathBuf)> = variant_parts
                .iter()
                .map(|(_, idx, cnt, p)| (*idx, *cnt, p.clone()))
                .collect();
            let paired = {
                let local = find_projectors(&subdir);
                if local.is_empty() {
                    root_projs.clone()
                } else {
                    local
                }
            };

            if let Some(shards) = validate_complete_split(folder_tuple) {
                let mut model_id = variant_parts
                    .iter()
                    .min_by_key(|(_, idx, _, _)| *idx)
                    .map(|(prefix, _, _, _)| prefix.clone())
                    .unwrap_or_else(|| folder.to_string());
                if !model_id
                    .to_ascii_lowercase()
                    .ends_with(&format!("-{}", folder.to_ascii_lowercase()))
                {
                    model_id = format!("{model_id}-{folder}");
                }
                models.push(GgufModelFiles {
                    model_id,
                    source_dir: dir.to_path_buf(),
                    shards,
                    projectors: paired,
                });
            } else {
                // Fallback: group by prefix within the VARIANT/ directory.
                let mut by_prefix: BTreeMap<String, Vec<(u32, u32, PathBuf)>> = BTreeMap::new();
                for (prefix, idx, cnt, path) in variant_parts {
                    by_prefix.entry(prefix).or_default().push((idx, cnt, path));
                }
                for (prefix, parts) in by_prefix {
                    if let Some(shards) = validate_complete_split(parts) {
                        models.push(GgufModelFiles {
                            model_id: prefix,
                            source_dir: dir.to_path_buf(),
                            shards,
                            projectors: paired.clone(),
                        });
                    }
                }
            }
        }
    }

    models.sort_by(|a, b| a.model_id.cmp(&b.model_id));
    Ok(models)
}

fn resolve_file_bundle(file_path: &Path) -> Result<GgufModelFiles, CoreError> {
    let file_name = file_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| CoreError::InvalidConfig("GGUF file has non-UTF8 filename".into()))?;
    if !file_name.to_ascii_lowercase().ends_with(".gguf") {
        return Err(CoreError::InvalidConfig(format!(
            "not a .gguf file: {}",
            file_path.display()
        )));
    }
    let parent = file_path.parent().unwrap_or_else(|| Path::new("."));
    let mut projectors = find_projectors(parent);
    if projectors.is_empty()
        && let Some(grandparent) = parent.parent()
        && let Some(folder_name) = parent.file_name().and_then(|n| n.to_str())
        && is_split_variant_pair(folder_name, file_name)
    {
        projectors = find_projectors(grandparent);
    }

    if let Some((prefix, _, expected_count)) = parse_split_filename(file_name) {
        let mut same_prefix = Vec::new();
        let mut same_count = Vec::new();
        for p in list_dir_ggufs(parent) {
            let Some(n) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if classify_gguf_filename(n) != GgufFileKind::Model {
                continue;
            }
            if let Some((pfx, idx, cnt)) = parse_split_filename(n)
                && cnt == expected_count
            {
                if pfx == prefix {
                    same_prefix.push((idx, cnt, p.clone()));
                }
                same_count.push((idx, cnt, p));
            }
        }
        let shards = validate_complete_split(same_prefix)
            .or_else(|| validate_complete_split(same_count))
            .ok_or_else(|| {
                CoreError::InvalidConfig(format!(
                    "incomplete split GGUF for `{prefix}` (expected {expected_count} shards in {})",
                    parent.display()
                ))
            })?;
        Ok(GgufModelFiles {
            model_id: prefix,
            source_dir: parent.to_path_buf(),
            shards,
            projectors,
        })
    } else {
        Ok(GgufModelFiles {
            model_id: file_name[..file_name.len() - 5].to_string(),
            source_dir: parent.to_path_buf(),
            shards: vec![file_path.to_path_buf()],
            projectors,
        })
    }
}

// ============================================================================
// High-Speed Buffered GGUF v2/v3 Binary Header Parser
// ============================================================================

struct BufHeaderReader {
    file: File,
    file_size: u64,
    pos: u64,
    buf: Vec<u8>,
    buf_start: u64,
    buf_len: usize,
}

impl BufHeaderReader {
    fn open(path: &Path) -> Result<Self, CoreError> {
        Self::open_at(path, 0)
    }

    fn open_at(path: &Path, start_offset: u64) -> Result<Self, CoreError> {
        let mut file = File::open(path)?;
        let file_size = file.metadata()?.len();
        if start_offset > file_size {
            return Err(CoreError::InvalidConfig(format!(
                "GGUF seek offset {start_offset} exceeds file size {file_size} for {}",
                path.display()
            )));
        }
        if start_offset > 0 {
            file.seek(SeekFrom::Start(start_offset))?;
        }
        Ok(Self {
            file,
            file_size,
            pos: start_offset,
            buf: vec![0u8; HEADER_BUF_BYTES],
            buf_start: start_offset,
            buf_len: 0,
        })
    }

    #[inline]
    fn pos(&self) -> u64 {
        self.pos
    }

    #[inline]
    fn require_remaining(&self, n: u64) -> Result<(), CoreError> {
        if n > self.file_size.saturating_sub(self.pos) {
            return Err(CoreError::InvalidConfig(format!(
                "truncated GGUF header at offset {} (needed {n} bytes, file size {})",
                self.pos, self.file_size
            )));
        }
        Ok(())
    }

    fn refill(&mut self) -> Result<(), CoreError> {
        self.file.seek(SeekFrom::Start(self.pos))?;
        let remaining = (self.file_size - self.pos) as usize;
        let to_read = remaining.min(self.buf.len());
        let mut filled = 0usize;
        while filled < to_read {
            let n = self.file.read(&mut self.buf[filled..to_read])?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        self.buf_start = self.pos;
        self.buf_len = filled;
        if filled == 0 {
            return Err(CoreError::InvalidConfig("unexpected EOF in GGUF header".into()));
        }
        Ok(())
    }

    fn read_exact_bytes(&mut self, mut dst: &mut [u8]) -> Result<(), CoreError> {
        self.require_remaining(dst.len() as u64)?;
        while !dst.is_empty() {
            if self.pos < self.buf_start || self.pos >= self.buf_start + self.buf_len as u64 {
                self.refill()?;
            }
            let offset = (self.pos - self.buf_start) as usize;
            let avail = self.buf_len - offset;
            let take = avail.min(dst.len());
            dst[..take].copy_from_slice(&self.buf[offset..offset + take]);
            self.pos += take as u64;
            dst = &mut dst[take..];
        }
        Ok(())
    }

    #[inline]
    fn skip(&mut self, n: u64) -> Result<(), CoreError> {
        self.require_remaining(n)?;
        self.pos += n;
        Ok(())
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, CoreError> {
        let mut b = [0u8; 1];
        self.read_exact_bytes(&mut b)?;
        Ok(b[0])
    }

    #[inline]
    fn read_i8(&mut self) -> Result<i8, CoreError> {
        Ok(self.read_u8()? as i8)
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16, CoreError> {
        let mut b = [0u8; 2];
        self.read_exact_bytes(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    #[inline]
    fn read_i16(&mut self) -> Result<i16, CoreError> {
        let mut b = [0u8; 2];
        self.read_exact_bytes(&mut b)?;
        Ok(i16::from_le_bytes(b))
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, CoreError> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    #[inline]
    fn read_i32(&mut self) -> Result<i32, CoreError> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(i32::from_le_bytes(b))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64, CoreError> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    #[inline]
    fn read_i64(&mut self) -> Result<i64, CoreError> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(i64::from_le_bytes(b))
    }

    #[inline]
    fn read_f32(&mut self) -> Result<f32, CoreError> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(f32::from_le_bytes(b))
    }

    #[inline]
    fn read_f64(&mut self) -> Result<f64, CoreError> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(f64::from_le_bytes(b))
    }

    fn read_string(&mut self) -> Result<String, CoreError> {
        let len = self.read_u64()?;
        if len > MAX_STRING_BYTES {
            return Err(CoreError::InvalidConfig(format!(
                "GGUF string length {len} exceeds bound {MAX_STRING_BYTES}"
            )));
        }
        let mut raw = vec![0u8; len as usize];
        if !raw.is_empty() {
            self.read_exact_bytes(&mut raw)?;
        }
        Ok(String::from_utf8(raw)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }

    #[inline]
    fn skip_string(&mut self) -> Result<(), CoreError> {
        let len = self.read_u64()?;
        if len > MAX_STRING_BYTES {
            return Err(CoreError::InvalidConfig(format!(
                "GGUF string length {len} exceeds bound {MAX_STRING_BYTES}"
            )));
        }
        self.skip(len)
    }

    fn skip_value(&mut self, vtype: u32, depth: u32) -> Result<(), CoreError> {
        if depth > MAX_NESTING_DEPTH {
            return Err(CoreError::InvalidConfig(
                "GGUF metadata array nesting depth exceeded".into(),
            ));
        }
        if let Some(sz) = scalar_byte_size(vtype) {
            return self.skip(sz);
        }
        match vtype {
            GGUF_TYPE_STRING => self.skip_string(),
            GGUF_TYPE_ARRAY => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()?;
                if count > MAX_ARRAY_LEN {
                    return Err(CoreError::InvalidConfig(format!(
                        "GGUF array length {count} exceeds bound {MAX_ARRAY_LEN}"
                    )));
                }
                self.skip_array_elements(elem_type, count, depth + 1)
            }
            other => Err(CoreError::InvalidConfig(format!(
                "unknown GGUF metadata value type {other}"
            ))),
        }
    }

    fn skip_array_elements(
        &mut self,
        elem_type: u32,
        count: u64,
        depth: u32,
    ) -> Result<(), CoreError> {
        if let Some(sz) = scalar_byte_size(elem_type) {
            let bytes = count.checked_mul(sz).ok_or_else(|| {
                CoreError::InvalidConfig("GGUF scalar array skip overflow".into())
            })?;
            return self.skip(bytes);
        }
        match elem_type {
            GGUF_TYPE_STRING => {
                for _ in 0..count {
                    self.skip_string()?;
                }
                Ok(())
            }
            GGUF_TYPE_ARRAY => {
                for _ in 0..count {
                    self.skip_value(GGUF_TYPE_ARRAY, depth)?;
                }
                Ok(())
            }
            other => Err(CoreError::InvalidConfig(format!(
                "unknown GGUF array element type {other}"
            ))),
        }
    }

    fn read_value(
        &mut self,
        vtype: u32,
        shard_index: usize,
        depth: u32,
    ) -> Result<GgufValue, CoreError> {
        if depth > MAX_NESTING_DEPTH {
            return Err(CoreError::InvalidConfig(
                "GGUF metadata array nesting depth exceeded".into(),
            ));
        }
        match vtype {
            GGUF_TYPE_UINT8 => Ok(GgufValue::U8(self.read_u8()?)),
            GGUF_TYPE_INT8 => Ok(GgufValue::I8(self.read_i8()?)),
            GGUF_TYPE_UINT16 => Ok(GgufValue::U16(self.read_u16()?)),
            GGUF_TYPE_INT16 => Ok(GgufValue::I16(self.read_i16()?)),
            GGUF_TYPE_UINT32 => Ok(GgufValue::U32(self.read_u32()?)),
            GGUF_TYPE_INT32 => Ok(GgufValue::I32(self.read_i32()?)),
            GGUF_TYPE_FLOAT32 => Ok(GgufValue::F32(self.read_f32()?)),
            GGUF_TYPE_BOOL => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            GGUF_TYPE_STRING => Ok(GgufValue::String(self.read_string()?)),
            GGUF_TYPE_UINT64 => Ok(GgufValue::U64(self.read_u64()?)),
            GGUF_TYPE_INT64 => Ok(GgufValue::I64(self.read_i64()?)),
            GGUF_TYPE_FLOAT64 => Ok(GgufValue::F64(self.read_f64()?)),
            GGUF_TYPE_ARRAY => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()?;
                if count > MAX_ARRAY_LEN {
                    return Err(CoreError::InvalidConfig(format!(
                        "GGUF array length {count} exceeds bound {MAX_ARRAY_LEN}"
                    )));
                }
                let elements_offset = self.pos();
                if count > INLINE_ARRAY_LIMIT {
                    self.skip_array_elements(elem_type, count, depth + 1)?;
                    Ok(GgufValue::SkippedArray {
                        element_type: elem_type,
                        len: count,
                        file_offset: elements_offset,
                        shard_index,
                    })
                } else {
                    let mut items = Vec::with_capacity(count as usize);
                    for _ in 0..count {
                        items.push(self.read_value(elem_type, shard_index, depth + 1)?);
                    }
                    Ok(GgufValue::Array(items))
                }
            }
            other => Err(CoreError::InvalidConfig(format!(
                "unknown GGUF metadata value type {other}"
            ))),
        }
    }
}

#[inline]
const fn scalar_byte_size(vtype: u32) -> Option<u64> {
    match vtype {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => Some(1),
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => Some(2),
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => Some(4),
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => Some(8),
        _ => None,
    }
}

struct ParsedShard {
    shard: GgufShardInfo,
    kv: BTreeMap<String, GgufValue>,
    split_no: Option<u64>,
    tensors: Vec<GgufTensorInfo>,
}

fn parse_single_shard(
    path: &Path,
    shard_index: usize,
    keep_kv: bool,
    default_alignment: u64,
) -> Result<ParsedShard, CoreError> {
    let mut reader = BufHeaderReader::open(path)?;
    let mut magic = [0u8; 4];
    reader.read_exact_bytes(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(CoreError::InvalidConfig(format!(
            "invalid GGUF magic in {}",
            path.display()
        )));
    }

    let version = reader.read_u32()?;
    if version != 2 && version != 3 {
        return Err(CoreError::InvalidConfig(format!(
            "unsupported GGUF version {version} in {} (supported: v2, v3)",
            path.display()
        )));
    }

    let tensor_count = reader.read_u64()?;
    let kv_count = reader.read_u64()?;
    if tensor_count > MAX_TENSOR_COUNT || kv_count > MAX_KV_COUNT {
        return Err(CoreError::InvalidConfig(format!(
            "implausible GGUF header counts (tensors={tensor_count}, kv={kv_count}) in {}",
            path.display()
        )));
    }

    let mut kv = BTreeMap::new();
    let mut alignment = default_alignment;
    let mut split_no: Option<u64> = None;

    for _ in 0..kv_count {
        let key = reader.read_string()?;
        let vtype = reader.read_u32()?;
        if keep_kv || key == "general.alignment" || key == "split.no" {
            let val = reader.read_value(vtype, shard_index, 0)?;
            if key == "general.alignment" {
                let a = val.as_u64().ok_or_else(|| {
                    CoreError::InvalidConfig(format!(
                        "non-integer general.alignment in {}",
                        path.display()
                    ))
                })?;
                if a < 8 || !a.is_power_of_two() {
                    return Err(CoreError::InvalidConfig(format!(
                        "invalid general.alignment {a} (must be power of two >= 8) in {}",
                        path.display()
                    )));
                }
                alignment = a;
            }
            if key == "split.no" {
                split_no = val.as_u64();
            }
            if keep_kv && kv.insert(key.clone(), val).is_some() {
                return Err(CoreError::InvalidConfig(format!(
                    "duplicate GGUF metadata key `{key}` in {}",
                    path.display()
                )));
            }
        } else {
            reader.skip_value(vtype, 0)?;
        }
    }

    struct RawTensorEntry {
        name: String,
        dims: Vec<u64>,
        ggml_type: GgmlType,
        relative_offset: u64,
        row_bytes: u64,
        num_rows: u64,
        byte_len: u64,
    }

    let mut raw_tensors = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = reader.read_string()?;
        let ndims = reader.read_u32()?;
        if ndims > 8 {
            return Err(CoreError::InvalidConfig(format!(
                "GGUF tensor `{name}` has unsupported rank {ndims}"
            )));
        }
        let mut dims = Vec::with_capacity(ndims as usize);
        for _ in 0..ndims {
            dims.push(reader.read_u64()?);
        }
        let raw_type = reader.read_u32()?;
        let ggml_type = GgmlType::from_u32(raw_type).ok_or_else(|| {
            CoreError::InvalidConfig(format!(
                "unsupported GGML tensor type {raw_type} for `{name}` in {}",
                path.display()
            ))
        })?;
        let relative_offset = reader.read_u64()?;
        let (row_bytes, num_rows, byte_len) = ggml_type.tensor_byte_layout(&dims)?;
        raw_tensors.push(RawTensorEntry {
            name,
            dims,
            ggml_type,
            relative_offset,
            row_bytes,
            num_rows,
            byte_len,
        });
    }

    if alignment < 8 || !alignment.is_power_of_two() {
        return Err(CoreError::InvalidConfig(format!(
            "invalid GGUF alignment {alignment} (must be power of two >= 8) in {}",
            path.display()
        )));
    }

    let header_end = reader.pos();
    let data_offset = if tensor_count == 0 && header_end == reader.file_size {
        header_end
    } else {
        header_end.div_ceil(alignment) * alignment
    };
    if data_offset > reader.file_size {
        return Err(CoreError::InvalidConfig(format!(
            "GGUF data section offset {data_offset} exceeds file size {} in {}",
            reader.file_size,
            path.display()
        )));
    }

    let mut tensors = Vec::with_capacity(raw_tensors.len());
    for entry in raw_tensors {
        let file_offset = data_offset
            .checked_add(entry.relative_offset)
            .ok_or_else(|| CoreError::InvalidConfig("GGUF tensor file_offset overflow".into()))?;
        let end_offset = file_offset
            .checked_add(entry.byte_len)
            .ok_or_else(|| CoreError::InvalidConfig("GGUF tensor end_offset overflow".into()))?;
        if end_offset > reader.file_size {
            return Err(CoreError::InvalidConfig(format!(
                "GGUF tensor `{}` range [{file_offset}..{end_offset}) exceeds shard size {} in {}",
                entry.name,
                reader.file_size,
                path.display()
            )));
        }
        tensors.push(GgufTensorInfo {
            name: entry.name,
            dims: entry.dims,
            ggml_type: entry.ggml_type,
            shard_index,
            shard_path: path.to_path_buf(),
            relative_offset: entry.relative_offset,
            file_offset,
            byte_len: entry.byte_len,
            row_bytes: entry.row_bytes,
            num_rows: entry.num_rows,
        });
    }

    Ok(ParsedShard {
        shard: GgufShardInfo {
            path: path.to_path_buf(),
            file_size: reader.file_size,
            version,
            alignment,
            data_offset,
            tensor_count,
        },
        kv,
        split_no,
        tensors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_split_filename_and_mmproj_ranking() {
        assert_eq!(
            parse_split_filename("Qwen3.8-Flash-Next-IQ3_XXS-00001-of-00002.gguf"),
            Some(("Qwen3.8-Flash-Next-IQ3_XXS".into(), 1, 2))
        );
        assert_eq!(parse_split_filename("single-model.gguf"), None);
        assert_eq!(parse_split_filename("bad-00000-of-00002.gguf"), None);
        assert_eq!(parse_split_filename("bad-00003-of-00002.gguf"), None);

        assert_eq!(classify_gguf_filename("imatrix.gguf"), GgufFileKind::Imatrix);
        assert_eq!(
            classify_gguf_filename("imatrix-qwen.gguf"),
            GgufFileKind::Imatrix
        );
        assert_eq!(
            classify_gguf_filename("mtp-qwen4-bf16.gguf"),
            GgufFileKind::Mtp
        );
        assert_eq!(
            classify_gguf_filename("mmproj-model-BF16.gguf"),
            GgufFileKind::Mmproj
        );
        assert_eq!(
            classify_gguf_filename("model-Q4_K_M.gguf"),
            GgufFileKind::Model
        );

        assert!(
            projector_rank("mmproj-BF16.gguf") < projector_rank("mmproj-F16.gguf")
                && projector_rank("mmproj-F16.gguf") < projector_rank("mmproj-F32.gguf")
        );
    }

    #[test]
    fn test_fast_skip_large_array_and_ondemand_read() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("vocab_test.gguf");
        let count = 2048usize;
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensors
        buf.extend_from_slice(&2u64.to_le_bytes()); // kvs

        // KV 0: skipped string array of 2048 entries
        let k0 = "tokenizer.ggml.tokens";
        buf.extend_from_slice(&(k0.len() as u64).to_le_bytes());
        buf.extend_from_slice(k0.as_bytes());
        buf.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
        buf.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
        buf.extend_from_slice(&(count as u64).to_le_bytes());
        for i in 0..count {
            let s = format!("tok_{i}");
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }

        // KV 1: skipped i32 array of 2048 entries
        let k1 = "tokenizer.ggml.token_type";
        buf.extend_from_slice(&(k1.len() as u64).to_le_bytes());
        buf.extend_from_slice(k1.as_bytes());
        buf.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
        buf.extend_from_slice(&GGUF_TYPE_INT32.to_le_bytes());
        buf.extend_from_slice(&(count as u64).to_le_bytes());
        for i in 0..count {
            buf.extend_from_slice(&((i % 5) as i32).to_le_bytes());
        }

        let aligned = (buf.len() as u64).div_ceil(32) * 32;
        buf.resize(aligned as usize, 0);
        File::create(&path).unwrap().write_all(&buf).unwrap();

        let idx = GgufMetadataIndex::open_dir_or_file(&path).unwrap();
        assert_eq!(idx.vocab_size(), Some(count));
        assert!(matches!(
            idx.kv("tokenizer.ggml.tokens"),
            Some(GgufValue::SkippedArray { len: 2048, .. })
        ));
        let tokens = idx.read_string_array("tokenizer.ggml.tokens").unwrap();
        assert_eq!(tokens.len(), count);
        assert_eq!(tokens[0], "tok_0");
        assert_eq!(tokens[2047], "tok_2047");

        let types = idx.read_i32_array("tokenizer.ggml.token_type").unwrap();
        assert_eq!(types.len(), count);
        assert_eq!(types[3], 3);
        assert_eq!(types[2047], 2047 % 5);
    }

    #[test]
    fn test_ggml_type_sizes_and_5class_routing() {
        let (rb, nr, total) = GgmlType::IQ4NL
            .tensor_byte_layout(&[160, 320_001_536])
            .unwrap();
        assert_eq!(rb, 90);
        assert_eq!(nr, 320_001_536);
        assert_eq!(total, 28_800_138_240);

        let make_info = |name: &str, dims: Vec<u64>, ggml_type: GgmlType| GgufTensorInfo {
            name: name.into(),
            dims,
            ggml_type,
            shard_index: 0,
            shard_path: PathBuf::from("dummy.gguf"),
            relative_offset: 0,
            file_offset: 0,
            byte_len: 0,
            row_bytes: 0,
            num_rows: 0,
        };

        assert_eq!(
            classify_tensor(&make_info(
                "per_layer_token_embd.weight",
                vec![160, 320_001_536],
                GgmlType::IQ4NL
            )),
            GgufTensorClass::SsdStreamingRows
        );
        assert_eq!(
            classify_tensor(&make_info(
                "token_embd.weight",
                vec![2560, 248320],
                GgmlType::IQ3S
            )),
            GgufTensorClass::RawEmbedRows
        );
        assert_eq!(
            classify_tensor(&make_info(
                "blk.0.hc_attn_inject.weight",
                vec![10240, 4],
                GgmlType::Q6K
            )),
            GgufTensorClass::SmallQuantDequant
        );
        assert_eq!(
            classify_tensor(&make_info(
                "blk.0.ssm_alpha.weight",
                vec![2560, 48],
                GgmlType::IQ3XXS
            )),
            GgufTensorClass::SmallQuantDequant
        );
        assert_eq!(
            classify_tensor(&make_info(
                "blk.0.ffn_gate_inp.weight",
                vec![2560, 512],
                GgmlType::F32
            )),
            GgufTensorClass::NativeFloat
        );
        assert_eq!(
            classify_tensor(&make_info(
                "blk.3.indexer.q_proj.weight",
                vec![2560, 512],
                GgmlType::BF16
            )),
            GgufTensorClass::NativeFloat
        );
        assert_eq!(
            classify_tensor(&make_info(
                "blk.0.ffn_gate_exps.weight",
                vec![2560, 640, 512],
                GgmlType::IQ3XXS
            )),
            GgufTensorClass::MdggPlanar
        );
    }

    #[test]
    fn test_split_gguf_inherits_alignment_and_allows_unpadded_metadata_only_shard() {
        let tmp = tempfile::tempdir().unwrap();
        let shard1 = tmp.path().join("demo-00001-of-00002.gguf");
        let shard2 = tmp.path().join("demo-00002-of-00002.gguf");

        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let push_u32_kv = |buf: &mut Vec<u8>, k: &str, v: u32| {
            push_str(buf, k);
            buf.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        };

        // Shard 0: pure metadata shard (tensor_count = 0), general.alignment = 4096,
        // ends right at header_end with NO trailing alignment padding.
        let mut s0 = Vec::new();
        s0.extend_from_slice(b"GGUF");
        s0.extend_from_slice(&3u32.to_le_bytes());
        s0.extend_from_slice(&0u64.to_le_bytes()); // tensor_count = 0
        s0.extend_from_slice(&4u64.to_le_bytes()); // kv_count = 4
        push_u32_kv(&mut s0, "general.alignment", 4096);
        push_u32_kv(&mut s0, "split.no", 0);
        push_u32_kv(&mut s0, "split.count", 2);
        push_u32_kv(&mut s0, "split.tensors.count", 1);
        assert_ne!(s0.len() % 4096, 0, "header_end should be unaligned to test EOF metadata shard");
        let s0_header_end = s0.len() as u64;
        File::create(&shard1).unwrap().write_all(&s0).unwrap();

        // Shard 1: does NOT repeat general.alignment; inherits 4096 from shard 0.
        let mut s1 = Vec::new();
        s1.extend_from_slice(b"GGUF");
        s1.extend_from_slice(&3u32.to_le_bytes());
        s1.extend_from_slice(&1u64.to_le_bytes()); // tensor_count = 1
        s1.extend_from_slice(&1u64.to_le_bytes()); // kv_count = 1
        push_u32_kv(&mut s1, "split.no", 1);
        // Tensor header: "blk.0.norm.weight", 1D [4], F32, relative_offset = 0
        push_str(&mut s1, "blk.0.norm.weight");
        s1.extend_from_slice(&1u32.to_le_bytes());
        s1.extend_from_slice(&4u64.to_le_bytes());
        s1.extend_from_slice(&0u32.to_le_bytes()); // F32
        s1.extend_from_slice(&0u64.to_le_bytes()); // relative_offset
        let s1_data_offset = (s1.len() as u64).div_ceil(4096) * 4096;
        assert_eq!(s1_data_offset, 4096);
        s1.resize(s1_data_offset as usize, 0);
        for v in [1.25f32, -2.5, 3.75, 4.0] {
            s1.extend_from_slice(&v.to_le_bytes());
        }
        File::create(&shard2).unwrap().write_all(&s1).unwrap();

        let idx = GgufMetadataIndex::open_dir_or_file(tmp.path()).unwrap();
        assert_eq!(idx.alignment, 4096);
        assert_eq!(idx.shards.len(), 2);
        assert_eq!(idx.shards[0].data_offset, s0_header_end);
        assert_eq!(idx.shards[1].alignment, 4096);
        assert_eq!(idx.shards[1].data_offset, 4096);
        let t = idx.tensor("blk.0.norm.weight").unwrap();
        assert_eq!(t.shard_index, 1);
        assert_eq!(t.file_offset, 4096);

        // Invalid general.alignment (< 8 or non-power-of-two) must be rejected.
        for bad_align in [0u32, 4, 24, 48] {
            let bad_path = tmp.path().join(format!("bad_align_{bad_align}.gguf"));
            let mut b = Vec::new();
            b.extend_from_slice(b"GGUF");
            b.extend_from_slice(&3u32.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            b.extend_from_slice(&1u64.to_le_bytes());
            push_u32_kv(&mut b, "general.alignment", bad_align);
            File::create(&bad_path).unwrap().write_all(&b).unwrap();
            assert!(
                GgufMetadataIndex::open_dir_or_file(&bad_path).is_err(),
                "expected invalid general.alignment={bad_align} to fail"
            );
        }
    }
}
