//! Zero-dependency pure-Rust PyTorch `.pt` (`ZIP_STORED` + minimal pickle) BF16 tensor loader.
//!
//! Designed specifically for loading precomputed BF16 2D text embeddings (`pos_emb.pt`,
//! `neg_emb.pt`) in `Topaz-StarLightPrecise` without Python or third-party ZIP/pickle crates.
//!
//! PyTorch `.pt` ZIP archives commonly set general-purpose bit 3 (data descriptor) so the Local
//! File Header stores `0` for `compressed_size`/`uncompressed_size` and pads payloads with
//! variable-length alignment extra fields. This loader therefore always obtains true entry sizes
//! and offsets from the Central Directory (`0x02014b50`) and skips the Local File Header's own
//! `(name_len + extra_len)` before slicing raw payload bytes.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use rumlx_mlx::{Dtype, MlxArray, MlxError};
use thiserror::Error;

const EOCD_SIG: u32 = 0x0605_4b50;
const ZIP64_EOCD_LOCATOR_SIG: u32 = 0x0706_4b50;
const ZIP64_EOCD_SIG: u32 = 0x0606_4b50;
const CD_SIG: u32 = 0x0201_4b50;
const LFH_SIG: u32 = 0x0403_4b50;
const ZIP_METHOD_STORED: u16 = 0;

/// Errors returned while parsing or loading a PyTorch `.pt` BF16 tensor archive.
#[derive(Debug, Error)]
pub enum PtLoadError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("MLX error: {0}")]
    Mlx(#[from] MlxError),

    #[error("invalid ZIP archive: {0}")]
    InvalidZip(String),

    #[error("missing required ZIP entry `{0}`")]
    MissingEntry(String),

    #[error("unsupported ZIP compression method {0} (expected 0 / ZIP_STORED)")]
    UnsupportedCompression(u16),

    #[error("unsupported tensor byteorder `{0}` (expected `little`)")]
    UnsupportedByteOrder(String),

    #[error("invalid pickle bytecode: {0}")]
    InvalidPickle(String),

    #[error("unsupported storage type `{0}` (expected `torch.BFloat16Storage`)")]
    UnsupportedStorageType(String),

    #[error("invalid tensor shape: {0}")]
    InvalidShape(String),

    #[error("unsupported tensor layout: {0}")]
    InvalidLayout(String),

    #[error("raw BF16 byte length mismatch: expected {expected} bytes, got {actual} bytes")]
    DataLengthMismatch { expected: usize, actual: usize },

    #[error("tensor shape exceeds i32 bounds: {0}")]
    ShapeOverflow(String),
}

/// Metadata extracted from a PyTorch `.pt` 2D BF16 tensor archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtTensorMetadata {
    pub rows: usize,
    pub cols: usize,
    pub storage_type: String,
    pub byte_order: String,
}

/// Parses raw bytes of a PyTorch `.pt` archive on CPU without touching MLX/GPU.
///
/// Validates:
/// - `ZIP_STORED` (`compress_type == 0`) on `*/data.pkl`, `*/byteorder`, and `*/data/<key>`
/// - `byteorder == "little"`
/// - pickle reconstructs a contiguous 2D `torch.BFloat16Storage` tensor with `storage_offset == 0`
/// - raw payload byte length strictly equals `rows * cols * 2`
pub fn parse_pt_bf16_bytes(bytes: &[u8]) -> Result<(Vec<u8>, PtTensorMetadata), PtLoadError> {
    let entries = parse_zip_central_directory(bytes)?;

    let pkl_entry = entries
        .iter()
        .find(|e| e.name == "data.pkl" || e.name.ends_with("/data.pkl"))
        .ok_or_else(|| PtLoadError::MissingEntry("*/data.pkl".into()))?;
    let archive_prefix = pkl_entry.name.strip_suffix("data.pkl").unwrap_or_default();

    let byteorder_expected = format!("{archive_prefix}byteorder");
    let byteorder_entry = entries
        .iter()
        .find(|e| e.name == byteorder_expected)
        .or_else(|| {
            entries
                .iter()
                .find(|e| e.name == "byteorder" || e.name.ends_with("/byteorder"))
        })
        .ok_or_else(|| PtLoadError::MissingEntry("*/byteorder".into()))?;

    let byteorder_raw = extract_stored_entry(bytes, byteorder_entry)?;
    let byte_order = std::str::from_utf8(byteorder_raw)
        .map_err(|e| PtLoadError::InvalidZip(format!("byteorder entry is not valid UTF-8: {e}")))?
        .trim()
        .to_string();
    if byte_order != "little" {
        return Err(PtLoadError::UnsupportedByteOrder(byte_order));
    }

    let pkl_bytes = extract_stored_entry(bytes, pkl_entry)?;
    let parsed = parse_tensor_pickle(pkl_bytes)?;

    if parsed.storage_key.is_empty()
        || parsed.storage_key.contains('/')
        || parsed.storage_key.contains('\\')
        || parsed.storage_key.contains("..")
    {
        return Err(PtLoadError::InvalidPickle(format!(
            "invalid storage key `{}`",
            parsed.storage_key
        )));
    }

    let data_expected = format!("{archive_prefix}data/{}", parsed.storage_key);
    let data_suffix = format!("/data/{}", parsed.storage_key);
    let data_bare = format!("data/{}", parsed.storage_key);
    let data_entry = entries
        .iter()
        .find(|e| e.name == data_expected)
        .or_else(|| {
            entries
                .iter()
                .find(|e| e.name == data_bare || e.name.ends_with(&data_suffix))
        })
        .ok_or_else(|| PtLoadError::MissingEntry(format!("*/data/{}", parsed.storage_key)))?;

    let raw = extract_stored_entry(bytes, data_entry)?;

    let expected_bytes = parsed
        .rows
        .checked_mul(parsed.cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| {
            PtLoadError::InvalidShape(format!(
                "byte length overflow for shape ({}, {})",
                parsed.rows, parsed.cols
            ))
        })?;
    if raw.len() != expected_bytes {
        return Err(PtLoadError::DataLengthMismatch {
            expected: expected_bytes,
            actual: raw.len(),
        });
    }

    let meta = PtTensorMetadata {
        rows: parsed.rows,
        cols: parsed.cols,
        storage_type: parsed.storage_type,
        byte_order,
    };
    Ok((raw.to_vec(), meta))
}

/// Loads a PyTorch `.pt` 2D BF16 tensor directly into an [`MlxArray`] (`Dtype::BFloat16`).
pub fn load_pt_bf16_tensor(path: &Path) -> Result<MlxArray, PtLoadError> {
    let bytes = fs::read(path)?;
    let (raw, meta) = parse_pt_bf16_bytes(&bytes)?;
    let rows = i32::try_from(meta.rows)
        .map_err(|_| PtLoadError::ShapeOverflow(format!("rows={} overflows i32", meta.rows)))?;
    let cols = i32::try_from(meta.cols)
        .map_err(|_| PtLoadError::ShapeOverflow(format!("cols={} overflows i32", meta.cols)))?;
    let arr = MlxArray::from_raw_bytes(&raw, &[rows, cols], Dtype::BFloat16)?;
    Ok(arr)
}

// ============================================================================
// Minimal ZIP_STORED reader (EOCD + ZIP64 + Central Directory + Local Header)
// ============================================================================

#[derive(Debug, Clone)]
struct ZipEntry {
    name: String,
    compress_type: u16,
    compressed_size: u64,
    uncompressed_size: u64,
    local_header_offset: u64,
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, PtLoadError> {
    let end = off
        .checked_add(2)
        .ok_or_else(|| PtLoadError::InvalidZip("u16 offset overflow".into()))?;
    let slice = bytes
        .get(off..end)
        .ok_or_else(|| PtLoadError::InvalidZip("unexpected EOF reading u16".into()))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, PtLoadError> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| PtLoadError::InvalidZip("u32 offset overflow".into()))?;
    let slice = bytes
        .get(off..end)
        .ok_or_else(|| PtLoadError::InvalidZip("unexpected EOF reading u32".into()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Result<u64, PtLoadError> {
    let end = off
        .checked_add(8)
        .ok_or_else(|| PtLoadError::InvalidZip("u64 offset overflow".into()))?;
    let slice = bytes
        .get(off..end)
        .ok_or_else(|| PtLoadError::InvalidZip("unexpected EOF reading u64".into()))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn find_eocd(bytes: &[u8]) -> Result<usize, PtLoadError> {
    if bytes.len() < 22 {
        return Err(PtLoadError::InvalidZip(
            "archive shorter than 22-byte EOCD".into(),
        ));
    }
    let max_pos = bytes.len() - 22;
    let min_pos = bytes.len().saturating_sub(22 + usize::from(u16::MAX));
    for pos in (min_pos..=max_pos).rev() {
        if read_u32_le(bytes, pos)? == EOCD_SIG {
            let comment_len = usize::from(read_u16_le(bytes, pos + 20)?);
            if pos + 22 + comment_len == bytes.len() {
                return Ok(pos);
            }
        }
    }
    Err(PtLoadError::InvalidZip(
        "ZIP End-of-Central-Directory (0x06054b50) not found".into(),
    ))
}

fn parse_zip_central_directory(bytes: &[u8]) -> Result<Vec<ZipEntry>, PtLoadError> {
    let eocd_pos = find_eocd(bytes)?;
    let disk_num = read_u16_le(bytes, eocd_pos + 4)?;
    let cd_disk = read_u16_le(bytes, eocd_pos + 6)?;
    let entries_total_u16 = read_u16_le(bytes, eocd_pos + 10)?;
    let cd_size_u32 = read_u32_le(bytes, eocd_pos + 12)?;
    let cd_offset_u32 = read_u32_le(bytes, eocd_pos + 16)?;

    let needs_zip64 = disk_num == u16::MAX
        || cd_disk == u16::MAX
        || entries_total_u16 == u16::MAX
        || cd_size_u32 == u32::MAX
        || cd_offset_u32 == u32::MAX;

    let (entries_total, cd_size, cd_offset) = if needs_zip64 {
        if eocd_pos < 20 {
            return Err(PtLoadError::InvalidZip(
                "ZIP64 sentinel set without ZIP64 EOCD locator".into(),
            ));
        }
        let loc_pos = eocd_pos - 20;
        if read_u32_le(bytes, loc_pos)? != ZIP64_EOCD_LOCATOR_SIG {
            return Err(PtLoadError::InvalidZip(
                "ZIP64 EOCD locator (0x07064b50) not found".into(),
            ));
        }
        let z64_off_u64 = read_u64_le(bytes, loc_pos + 8)?;
        let z64_off = usize::try_from(z64_off_u64)
            .map_err(|_| PtLoadError::InvalidZip("ZIP64 EOCD offset overflows usize".into()))?;
        if z64_off.checked_add(56).is_none_or(|end| end > bytes.len())
            || read_u32_le(bytes, z64_off)? != ZIP64_EOCD_SIG
        {
            return Err(PtLoadError::InvalidZip(
                "invalid ZIP64 EOCD record (0x06064b50)".into(),
            ));
        }
        let total = read_u64_le(bytes, z64_off + 32)?;
        let size = read_u64_le(bytes, z64_off + 40)?;
        let offset = read_u64_le(bytes, z64_off + 48)?;
        (total, size, offset)
    } else {
        if disk_num != 0 || cd_disk != 0 {
            return Err(PtLoadError::InvalidZip(
                "multi-disk ZIP archives are not supported".into(),
            ));
        }
        (
            u64::from(entries_total_u16),
            u64::from(cd_size_u32),
            u64::from(cd_offset_u32),
        )
    };

    let cd_start = usize::try_from(cd_offset)
        .map_err(|_| PtLoadError::InvalidZip("central directory offset overflows usize".into()))?;
    let cd_len = usize::try_from(cd_size)
        .map_err(|_| PtLoadError::InvalidZip("central directory size overflows usize".into()))?;
    let cd_end = cd_start
        .checked_add(cd_len)
        .ok_or_else(|| PtLoadError::InvalidZip("central directory range overflow".into()))?;
    if cd_end > eocd_pos {
        return Err(PtLoadError::InvalidZip(format!(
            "central directory end ({cd_end}) exceeds EOCD offset ({eocd_pos})"
        )));
    }

    let entries_cap = usize::try_from(entries_total)
        .map_err(|_| PtLoadError::InvalidZip("entry count overflows usize".into()))?
        .min(cd_len / 46);
    let mut entries = Vec::with_capacity(entries_cap);
    let mut cursor = cd_start;

    for _ in 0..entries_total {
        if cursor.checked_add(46).is_none_or(|end| end > cd_end) {
            return Err(PtLoadError::InvalidZip(
                "truncated central directory header".into(),
            ));
        }
        if read_u32_le(bytes, cursor)? != CD_SIG {
            return Err(PtLoadError::InvalidZip(format!(
                "invalid central directory signature at offset {cursor}"
            )));
        }

        let compress_type = read_u16_le(bytes, cursor + 10)?;
        let compressed_size_u32 = read_u32_le(bytes, cursor + 20)?;
        let uncompressed_size_u32 = read_u32_le(bytes, cursor + 24)?;
        let name_len = usize::from(read_u16_le(bytes, cursor + 28)?);
        let extra_len = usize::from(read_u16_le(bytes, cursor + 30)?);
        let comment_len = usize::from(read_u16_le(bytes, cursor + 32)?);
        let local_header_offset_u32 = read_u32_le(bytes, cursor + 42)?;

        let name_start = cursor + 46;
        let extra_start = name_start
            .checked_add(name_len)
            .ok_or_else(|| PtLoadError::InvalidZip("entry name length overflow".into()))?;
        let comment_start = extra_start
            .checked_add(extra_len)
            .ok_or_else(|| PtLoadError::InvalidZip("entry extra length overflow".into()))?;
        let next_cursor = comment_start
            .checked_add(comment_len)
            .ok_or_else(|| PtLoadError::InvalidZip("entry comment length overflow".into()))?;
        if next_cursor > cd_end {
            return Err(PtLoadError::InvalidZip(
                "central directory entry extends past central directory end".into(),
            ));
        }

        let name = std::str::from_utf8(&bytes[name_start..extra_start])
            .map_err(|e| PtLoadError::InvalidZip(format!("entry filename is not UTF-8: {e}")))?
            .to_string();

        let mut uncompressed_size = u64::from(uncompressed_size_u32);
        let mut compressed_size = u64::from(compressed_size_u32);
        let mut local_header_offset = u64::from(local_header_offset_u32);

        if uncompressed_size_u32 == u32::MAX
            || compressed_size_u32 == u32::MAX
            || local_header_offset_u32 == u32::MAX
        {
            parse_zip64_extra(
                &bytes[extra_start..comment_start],
                uncompressed_size_u32 == u32::MAX,
                compressed_size_u32 == u32::MAX,
                local_header_offset_u32 == u32::MAX,
                &mut uncompressed_size,
                &mut compressed_size,
                &mut local_header_offset,
            )?;
        }

        entries.push(ZipEntry {
            name,
            compress_type,
            compressed_size,
            uncompressed_size,
            local_header_offset,
        });
        cursor = next_cursor;
    }

    Ok(entries)
}

fn parse_zip64_extra(
    extra: &[u8],
    need_uncomp: bool,
    need_comp: bool,
    need_offset: bool,
    uncompressed_size: &mut u64,
    compressed_size: &mut u64,
    local_header_offset: &mut u64,
) -> Result<(), PtLoadError> {
    let mut pos = 0usize;
    while pos + 4 <= extra.len() {
        let header_id = u16::from_le_bytes([extra[pos], extra[pos + 1]]);
        let data_size = usize::from(u16::from_le_bytes([extra[pos + 2], extra[pos + 3]]));
        let data_start = pos + 4;
        let data_end = data_start
            .checked_add(data_size)
            .ok_or_else(|| PtLoadError::InvalidZip("ZIP64 extra field length overflow".into()))?;
        if data_end > extra.len() {
            return Err(PtLoadError::InvalidZip(
                "truncated ZIP extra field in central directory".into(),
            ));
        }
        if header_id == 0x0001 {
            let mut field_pos = data_start;
            if need_uncomp {
                *uncompressed_size = read_u64_le(extra, field_pos)?;
                field_pos += 8;
            }
            if need_comp {
                *compressed_size = read_u64_le(extra, field_pos)?;
                field_pos += 8;
            }
            if need_offset {
                *local_header_offset = read_u64_le(extra, field_pos)?;
                field_pos += 8;
            }
            if field_pos > data_end {
                return Err(PtLoadError::InvalidZip(
                    "ZIP64 extra field shorter than required values".into(),
                ));
            }
            return Ok(());
        }
        pos = data_end;
    }
    Err(PtLoadError::InvalidZip(
        "missing ZIP64 extra field (0x0001) for 0xFFFFFFFF central directory field".into(),
    ))
}

fn extract_stored_entry<'a>(bytes: &'a [u8], entry: &ZipEntry) -> Result<&'a [u8], PtLoadError> {
    if entry.compress_type != ZIP_METHOD_STORED {
        return Err(PtLoadError::UnsupportedCompression(entry.compress_type));
    }
    if entry.compressed_size != entry.uncompressed_size {
        return Err(PtLoadError::InvalidZip(format!(
            "ZIP_STORED entry `{}` has mismatched compressed ({}) vs uncompressed ({}) sizes",
            entry.name, entry.compressed_size, entry.uncompressed_size
        )));
    }

    let lfh_off = usize::try_from(entry.local_header_offset)
        .map_err(|_| PtLoadError::InvalidZip("local header offset overflows usize".into()))?;
    if lfh_off.checked_add(30).is_none_or(|end| end > bytes.len()) {
        return Err(PtLoadError::InvalidZip(format!(
            "local file header for `{}` out of bounds",
            entry.name
        )));
    }
    if read_u32_le(bytes, lfh_off)? != LFH_SIG {
        return Err(PtLoadError::InvalidZip(format!(
            "invalid local file header signature for `{}` at offset {lfh_off}",
            entry.name
        )));
    }
    let lfh_method = read_u16_le(bytes, lfh_off + 8)?;
    if lfh_method != ZIP_METHOD_STORED {
        return Err(PtLoadError::UnsupportedCompression(lfh_method));
    }

    let lfh_name_len = usize::from(read_u16_le(bytes, lfh_off + 26)?);
    let lfh_extra_len = usize::from(read_u16_le(bytes, lfh_off + 28)?);
    let payload_len = usize::try_from(entry.uncompressed_size)
        .map_err(|_| PtLoadError::InvalidZip("entry payload size overflows usize".into()))?;

    let data_start = lfh_off
        .checked_add(30)
        .and_then(|v| v.checked_add(lfh_name_len))
        .and_then(|v| v.checked_add(lfh_extra_len))
        .ok_or_else(|| PtLoadError::InvalidZip("payload start offset overflow".into()))?;
    let data_end = data_start
        .checked_add(payload_len)
        .ok_or_else(|| PtLoadError::InvalidZip("payload end offset overflow".into()))?;

    bytes.get(data_start..data_end).ok_or_else(|| {
        PtLoadError::InvalidZip(format!(
            "entry `{}` payload [{data_start}..{data_end}] exceeds archive length {}",
            entry.name,
            bytes.len()
        ))
    })
}

// ============================================================================
// Minimal Stack-Based Pickle VM (Protocols 2–4) for PyTorch Tensor Archives
// ============================================================================

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum PickleValue {
    Mark,
    None,
    Bool(bool),
    Int(i64),
    String(String),
    Bytes(Vec<u8>),
    Tuple(Vec<PickleValue>),
    List(Vec<PickleValue>),
    Dict(Vec<(PickleValue, PickleValue)>),
    Global {
        module: String,
        name: String,
    },
    PersId(Box<PickleValue>),
    Reduced {
        func: Box<PickleValue>,
        args: Vec<PickleValue>,
    },
}

struct ParsedTensorPickle {
    storage_type: String,
    storage_key: String,
    rows: usize,
    cols: usize,
}

fn parse_tensor_pickle(pkl: &[u8]) -> Result<ParsedTensorPickle, PtLoadError> {
    let root = execute_pickle(pkl)?;
    extract_tensor_spec(&root)
}

fn execute_pickle(pkl: &[u8]) -> Result<PickleValue, PtLoadError> {
    let mut cursor = 0usize;
    let mut stack: Vec<PickleValue> = Vec::with_capacity(32);
    let mut memo: HashMap<u32, PickleValue> = HashMap::new();

    while cursor < pkl.len() {
        let op = pkl[cursor];
        cursor += 1;

        match op {
            // PROTO (0x80): 1-byte protocol version
            0x80 => {
                let ver = read_pkl_u8(pkl, &mut cursor)?;
                if ver > 5 {
                    return Err(PtLoadError::InvalidPickle(format!(
                        "unsupported pickle protocol version {ver}"
                    )));
                }
            }
            // FRAME (0x95): 8-byte frame length (protocol 4+)
            0x95 => {
                let frame_len = read_pkl_u64_le(pkl, &mut cursor)?;
                let frame_len_usize = usize::try_from(frame_len).map_err(|_| {
                    PtLoadError::InvalidPickle("pickle FRAME length overflows usize".into())
                })?;
                if cursor
                    .checked_add(frame_len_usize)
                    .is_none_or(|end| end > pkl.len())
                {
                    return Err(PtLoadError::InvalidPickle(
                        "pickle FRAME extends past end of stream".into(),
                    ));
                }
            }
            // GLOBAL ('c'): module\nname\n
            b'c' => {
                let module = read_pkl_line(pkl, &mut cursor)?;
                let name = read_pkl_line(pkl, &mut cursor)?;
                stack.push(PickleValue::Global { module, name });
            }
            // STACK_GLOBAL (0x93): pop name, pop module -> Global
            0x93 => {
                let name = match pop_value(&mut stack, "STACK_GLOBAL name")? {
                    PickleValue::String(s) => s,
                    other => {
                        return Err(PtLoadError::InvalidPickle(format!(
                            "STACK_GLOBAL expected string name, got {other:?}"
                        )));
                    }
                };
                let module = match pop_value(&mut stack, "STACK_GLOBAL module")? {
                    PickleValue::String(s) => s,
                    other => {
                        return Err(PtLoadError::InvalidPickle(format!(
                            "STACK_GLOBAL expected string module, got {other:?}"
                        )));
                    }
                };
                stack.push(PickleValue::Global { module, name });
            }
            // BINUNICODE ('X'): 4-byte LE length + UTF-8
            b'X' => {
                let len = read_pkl_u32_le(pkl, &mut cursor)? as usize;
                let s = read_pkl_utf8(pkl, &mut cursor, len)?;
                stack.push(PickleValue::String(s));
            }
            // SHORT_BINUNICODE (0x8c): 1-byte length + UTF-8
            0x8c => {
                let len = usize::from(read_pkl_u8(pkl, &mut cursor)?);
                let s = read_pkl_utf8(pkl, &mut cursor, len)?;
                stack.push(PickleValue::String(s));
            }
            // BINUNICODE8 (0x8d): 8-byte LE length + UTF-8
            0x8d => {
                let len = usize::try_from(read_pkl_u64_le(pkl, &mut cursor)?).map_err(|_| {
                    PtLoadError::InvalidPickle("BINUNICODE8 length overflows usize".into())
                })?;
                let s = read_pkl_utf8(pkl, &mut cursor, len)?;
                stack.push(PickleValue::String(s));
            }
            // BINSTRING ('T'): 4-byte LE signed length + ASCII/UTF-8
            b'T' => {
                let len = read_pkl_i32_le(pkl, &mut cursor)?;
                if len < 0 {
                    return Err(PtLoadError::InvalidPickle(format!(
                        "negative BINSTRING length {len}"
                    )));
                }
                let s = read_pkl_utf8(pkl, &mut cursor, len as usize)?;
                stack.push(PickleValue::String(s));
            }
            // SHORT_BINSTRING ('U'): 1-byte length + ASCII/UTF-8
            b'U' => {
                let len = usize::from(read_pkl_u8(pkl, &mut cursor)?);
                let s = read_pkl_utf8(pkl, &mut cursor, len)?;
                stack.push(PickleValue::String(s));
            }
            // BINBYTES ('B'): 4-byte LE length + bytes
            b'B' => {
                let len = read_pkl_u32_le(pkl, &mut cursor)? as usize;
                let data = read_pkl_bytes(pkl, &mut cursor, len)?;
                stack.push(PickleValue::Bytes(data.to_vec()));
            }
            // SHORT_BINBYTES ('C'): 1-byte length + bytes
            b'C' => {
                let len = usize::from(read_pkl_u8(pkl, &mut cursor)?);
                let data = read_pkl_bytes(pkl, &mut cursor, len)?;
                stack.push(PickleValue::Bytes(data.to_vec()));
            }
            // BINBYTES8 (0x8e): 8-byte LE length + bytes
            0x8e => {
                let len = usize::try_from(read_pkl_u64_le(pkl, &mut cursor)?).map_err(|_| {
                    PtLoadError::InvalidPickle("BINBYTES8 length overflows usize".into())
                })?;
                let data = read_pkl_bytes(pkl, &mut cursor, len)?;
                stack.push(PickleValue::Bytes(data.to_vec()));
            }
            // BININT ('J'): 4-byte signed LE integer
            b'J' => {
                let val = read_pkl_i32_le(pkl, &mut cursor)?;
                stack.push(PickleValue::Int(i64::from(val)));
            }
            // BININT1 ('K'): 1-byte unsigned integer
            b'K' => {
                let val = read_pkl_u8(pkl, &mut cursor)?;
                stack.push(PickleValue::Int(i64::from(val)));
            }
            // BININT2 ('M'): 2-byte unsigned LE integer
            b'M' => {
                let val = read_pkl_u16_le(pkl, &mut cursor)?;
                stack.push(PickleValue::Int(i64::from(val)));
            }
            // INT ('I'): ASCII newline-terminated integer/bool
            b'I' => {
                let line = read_pkl_line(pkl, &mut cursor)?;
                if line == "00" {
                    stack.push(PickleValue::Bool(false));
                } else if line == "01" {
                    stack.push(PickleValue::Bool(true));
                } else {
                    let val = line.parse::<i64>().map_err(|e| {
                        PtLoadError::InvalidPickle(format!("invalid INT literal `{line}`: {e}"))
                    })?;
                    stack.push(PickleValue::Int(val));
                }
            }
            // LONG1 (0x8a): 1-byte len + two's-complement LE int
            0x8a => {
                let len = usize::from(read_pkl_u8(pkl, &mut cursor)?);
                let raw = read_pkl_bytes(pkl, &mut cursor, len)?;
                stack.push(PickleValue::Int(decode_signed_le_i64(raw)?));
            }
            // LONG4 (0x8b): 4-byte LE len + two's-complement LE int
            0x8b => {
                let len = read_pkl_i32_le(pkl, &mut cursor)?;
                if len < 0 {
                    return Err(PtLoadError::InvalidPickle(format!(
                        "negative LONG4 length {len}"
                    )));
                }
                let raw = read_pkl_bytes(pkl, &mut cursor, len as usize)?;
                stack.push(PickleValue::Int(decode_signed_le_i64(raw)?));
            }
            // BINPERSID ('Q'): pop persistent ID object
            b'Q' => {
                let pid = pop_value(&mut stack, "BINPERSID")?;
                stack.push(PickleValue::PersId(Box::new(pid)));
            }
            // MARK ('(')
            b'(' => {
                stack.push(PickleValue::Mark);
            }
            // TUPLE ('t'): pop items back to MARK
            b't' => {
                let items = pop_to_mark(&mut stack, "TUPLE")?;
                stack.push(PickleValue::Tuple(items));
            }
            // EMPTY_TUPLE (')')
            b')' => {
                stack.push(PickleValue::Tuple(Vec::new()));
            }
            // TUPLE1 (0x85)
            0x85 => {
                let a = pop_value(&mut stack, "TUPLE1")?;
                stack.push(PickleValue::Tuple(vec![a]));
            }
            // TUPLE2 (0x86)
            0x86 => {
                let b = pop_value(&mut stack, "TUPLE2[1]")?;
                let a = pop_value(&mut stack, "TUPLE2[0]")?;
                stack.push(PickleValue::Tuple(vec![a, b]));
            }
            // TUPLE3 (0x87)
            0x87 => {
                let c = pop_value(&mut stack, "TUPLE3[2]")?;
                let b = pop_value(&mut stack, "TUPLE3[1]")?;
                let a = pop_value(&mut stack, "TUPLE3[0]")?;
                stack.push(PickleValue::Tuple(vec![a, b, c]));
            }
            // EMPTY_LIST (']')
            b']' => {
                stack.push(PickleValue::List(Vec::new()));
            }
            // APPEND ('a')
            b'a' => {
                let item = pop_value(&mut stack, "APPEND item")?;
                match stack.last_mut() {
                    Some(PickleValue::List(list)) => list.push(item),
                    other => {
                        return Err(PtLoadError::InvalidPickle(format!(
                            "APPEND expected list on stack, got {other:?}"
                        )));
                    }
                }
            }
            // APPENDS ('e')
            b'e' => {
                let items = pop_to_mark(&mut stack, "APPENDS")?;
                match stack.last_mut() {
                    Some(PickleValue::List(list)) => list.extend(items),
                    other => {
                        return Err(PtLoadError::InvalidPickle(format!(
                            "APPENDS expected list on stack, got {other:?}"
                        )));
                    }
                }
            }
            // EMPTY_DICT ('}')
            b'}' => {
                stack.push(PickleValue::Dict(Vec::new()));
            }
            // SETITEM ('s')
            b's' => {
                let val = pop_value(&mut stack, "SETITEM value")?;
                let key = pop_value(&mut stack, "SETITEM key")?;
                match stack.last_mut() {
                    Some(PickleValue::Dict(dict)) => dict.push((key, val)),
                    other => {
                        return Err(PtLoadError::InvalidPickle(format!(
                            "SETITEM expected dict on stack, got {other:?}"
                        )));
                    }
                }
            }
            // SETITEMS ('u')
            b'u' => {
                let items = pop_to_mark(&mut stack, "SETITEMS")?;
                if items.len() % 2 != 0 {
                    return Err(PtLoadError::InvalidPickle(
                        "SETITEMS received odd number of key/value elements".into(),
                    ));
                }
                match stack.last_mut() {
                    Some(PickleValue::Dict(dict)) => {
                        let mut iter = items.into_iter();
                        while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
                            dict.push((k, v));
                        }
                    }
                    other => {
                        return Err(PtLoadError::InvalidPickle(format!(
                            "SETITEMS expected dict on stack, got {other:?}"
                        )));
                    }
                }
            }
            // REDUCE ('R') & NEWOBJ (0x81)
            b'R' | 0x81 => {
                let args = match pop_value(&mut stack, "REDUCE args")? {
                    PickleValue::Tuple(t) => t,
                    other => {
                        return Err(PtLoadError::InvalidPickle(format!(
                            "REDUCE expected tuple args, got {other:?}"
                        )));
                    }
                };
                let func = pop_value(&mut stack, "REDUCE func")?;
                stack.push(PickleValue::Reduced {
                    func: Box::new(func),
                    args,
                });
            }
            // NEWTRUE (0x88)
            0x88 => stack.push(PickleValue::Bool(true)),
            // NEWFALSE (0x89)
            0x89 => stack.push(PickleValue::Bool(false)),
            // NONE ('N')
            b'N' => stack.push(PickleValue::None),
            // PUT ('p'): newline-terminated memo key
            b'p' => {
                let line = read_pkl_line(pkl, &mut cursor)?;
                let idx = line.parse::<u32>().map_err(|e| {
                    PtLoadError::InvalidPickle(format!("invalid PUT memo index `{line}`: {e}"))
                })?;
                let top = peek_value(&stack, "PUT")?.clone();
                memo.insert(idx, top);
            }
            // BINPUT ('q'): 1-byte memo index
            b'q' => {
                let idx = u32::from(read_pkl_u8(pkl, &mut cursor)?);
                let top = peek_value(&stack, "BINPUT")?.clone();
                memo.insert(idx, top);
            }
            // LONG_BINPUT ('r'): 4-byte LE memo index
            b'r' => {
                let idx = read_pkl_u32_le(pkl, &mut cursor)?;
                let top = peek_value(&stack, "LONG_BINPUT")?.clone();
                memo.insert(idx, top);
            }
            // MEMOIZE (0x94): store top at memo[memo.len()]
            0x94 => {
                let idx = u32::try_from(memo.len()).map_err(|_| {
                    PtLoadError::InvalidPickle("pickle memo table exceeded u32::MAX".into())
                })?;
                let top = peek_value(&stack, "MEMOIZE")?.clone();
                memo.insert(idx, top);
            }
            // GET ('g'): newline-terminated memo key
            b'g' => {
                let line = read_pkl_line(pkl, &mut cursor)?;
                let idx = line.parse::<u32>().map_err(|e| {
                    PtLoadError::InvalidPickle(format!("invalid GET memo index `{line}`: {e}"))
                })?;
                let val = memo.get(&idx).cloned().ok_or_else(|| {
                    PtLoadError::InvalidPickle(format!("GET missing memo index {idx}"))
                })?;
                stack.push(val);
            }
            // BINGET ('h'): 1-byte memo key
            b'h' => {
                let idx = u32::from(read_pkl_u8(pkl, &mut cursor)?);
                let val = memo.get(&idx).cloned().ok_or_else(|| {
                    PtLoadError::InvalidPickle(format!("BINGET missing memo index {idx}"))
                })?;
                stack.push(val);
            }
            // LONG_BINGET ('j'): 4-byte LE memo key
            b'j' => {
                let idx = read_pkl_u32_le(pkl, &mut cursor)?;
                let val = memo.get(&idx).cloned().ok_or_else(|| {
                    PtLoadError::InvalidPickle(format!("LONG_BINGET missing memo index {idx}"))
                })?;
                stack.push(val);
            }
            // POP ('0')
            b'0' => {
                let _ = pop_value(&mut stack, "POP")?;
            }
            // POP_MARK ('1')
            b'1' => {
                let _ = pop_to_mark(&mut stack, "POP_MARK")?;
            }
            // DUP ('2')
            b'2' => {
                let top = peek_value(&stack, "DUP")?.clone();
                stack.push(top);
            }
            // BUILD ('b'): pop state object, keep instance on top
            b'b' => {
                let _state = pop_value(&mut stack, "BUILD state")?;
                let _ = peek_value(&stack, "BUILD target")?;
            }
            // STOP ('.')
            b'.' => {
                return pop_value(&mut stack, "STOP");
            }
            other => {
                return Err(PtLoadError::InvalidPickle(format!(
                    "unsupported pickle opcode 0x{other:02x} at byte offset {}",
                    cursor - 1
                )));
            }
        }
    }

    Err(PtLoadError::InvalidPickle(
        "pickle stream ended without STOP opcode".into(),
    ))
}

fn extract_tensor_spec(root: &PickleValue) -> Result<ParsedTensorPickle, PtLoadError> {
    let PickleValue::Reduced { func, args } = root else {
        return Err(PtLoadError::InvalidPickle(format!(
            "expected top-level tensor REDUCE call, got {root:?}"
        )));
    };

    let PickleValue::Global { module, name } = func.as_ref() else {
        return Err(PtLoadError::InvalidPickle(format!(
            "expected GLOBAL tensor rebuild function, got {func:?}"
        )));
    };

    let valid_rebuilder = module == "torch._utils"
        && matches!(
            name.as_str(),
            "_rebuild_tensor_v2" | "_rebuild_tensor_v3" | "_rebuild_tensor"
        );
    if !valid_rebuilder {
        return Err(PtLoadError::InvalidPickle(format!(
            "unexpected tensor rebuilder `{module}.{name}`"
        )));
    }
    if args.len() < 4 {
        return Err(PtLoadError::InvalidPickle(format!(
            "`{module}.{name}` requires at least 4 arguments, got {}",
            args.len()
        )));
    }

    // Arg 0: BINPERSID(('storage', Global(torch, BFloat16Storage), storage_key, device, numel))
    let PickleValue::PersId(pid) = &args[0] else {
        return Err(PtLoadError::InvalidPickle(format!(
            "expected PersId storage argument, got {:?}",
            args[0]
        )));
    };
    let PickleValue::Tuple(pers_items) = pid.as_ref() else {
        return Err(PtLoadError::InvalidPickle(format!(
            "expected tuple inside PersId, got {pid:?}"
        )));
    };
    if pers_items.len() < 5 {
        return Err(PtLoadError::InvalidPickle(format!(
            "expected >= 5 elements in PersId storage tuple, got {}",
            pers_items.len()
        )));
    }
    match &pers_items[0] {
        PickleValue::String(tag) if tag == "storage" => {}
        other => {
            return Err(PtLoadError::InvalidPickle(format!(
                "expected PersId tag `storage`, got {other:?}"
            )));
        }
    }

    let (storage_mod, storage_name) = match &pers_items[1] {
        PickleValue::Global { module, name } => (module.as_str(), name.as_str()),
        other => {
            return Err(PtLoadError::InvalidPickle(format!(
                "expected Global storage class in PersId, got {other:?}"
            )));
        }
    };
    let storage_type = if storage_mod.is_empty() {
        storage_name.to_string()
    } else {
        format!("{storage_mod}.{storage_name}")
    };
    let is_bf16_storage =
        storage_name == "BFloat16Storage" && matches!(storage_mod, "torch" | "torch.storage" | "");
    if !is_bf16_storage {
        return Err(PtLoadError::UnsupportedStorageType(storage_type));
    }

    let storage_key = match &pers_items[2] {
        PickleValue::String(key) => key.clone(),
        other => {
            return Err(PtLoadError::InvalidPickle(format!(
                "expected string storage key in PersId, got {other:?}"
            )));
        }
    };

    let storage_numel = match &pers_items[4] {
        PickleValue::Int(n) if *n >= 0 => usize::try_from(*n).map_err(|_| {
            PtLoadError::InvalidShape(format!("storage element count {n} overflows usize"))
        })?,
        other => {
            return Err(PtLoadError::InvalidPickle(format!(
                "expected non-negative integer storage size in PersId, got {other:?}"
            )));
        }
    };

    // Arg 1: storage_offset (must be 0)
    let storage_offset = match &args[1] {
        PickleValue::Int(off) => *off,
        other => {
            return Err(PtLoadError::InvalidPickle(format!(
                "expected integer storage_offset, got {other:?}"
            )));
        }
    };
    if storage_offset != 0 {
        return Err(PtLoadError::InvalidLayout(format!(
            "non-zero storage_offset ({storage_offset}) is not supported"
        )));
    }

    // Arg 2: 2D shape tuple (rows, cols)
    let size_tuple = match &args[2] {
        PickleValue::Tuple(t) => t,
        other => {
            return Err(PtLoadError::InvalidShape(format!(
                "expected shape tuple, got {other:?}"
            )));
        }
    };
    if size_tuple.len() != 2 {
        return Err(PtLoadError::InvalidShape(format!(
            "expected 2D tensor shape, got {}D",
            size_tuple.len()
        )));
    }
    let rows = parse_positive_dim(&size_tuple[0], "rows")?;
    let cols = parse_positive_dim(&size_tuple[1], "cols")?;

    let expected_numel = rows.checked_mul(cols).ok_or_else(|| {
        PtLoadError::InvalidShape(format!("shape ({rows}, {cols}) element count overflow"))
    })?;
    if storage_numel != expected_numel {
        return Err(PtLoadError::InvalidShape(format!(
            "storage numel ({storage_numel}) does not match shape ({rows}, {cols}) = {expected_numel}"
        )));
    }

    // Arg 3: 2D stride tuple (must be row-major contiguous)
    let stride_tuple = match &args[3] {
        PickleValue::Tuple(t) => t,
        other => {
            return Err(PtLoadError::InvalidLayout(format!(
                "expected stride tuple, got {other:?}"
            )));
        }
    };
    if stride_tuple.len() != 2 {
        return Err(PtLoadError::InvalidLayout(format!(
            "expected 2D stride tuple, got {} elements",
            stride_tuple.len()
        )));
    }
    let stride_0 = parse_nonneg_dim(&stride_tuple[0], "stride[0]")?;
    let stride_1 = parse_nonneg_dim(&stride_tuple[1], "stride[1]")?;
    let is_row_major_contiguous = (rows <= 1 || stride_0 == cols) && (cols <= 1 || stride_1 == 1);
    if !is_row_major_contiguous {
        return Err(PtLoadError::InvalidLayout(format!(
            "non-contiguous tensor strides ({stride_0}, {stride_1}) for shape ({rows}, {cols})"
        )));
    }

    Ok(ParsedTensorPickle {
        storage_type,
        storage_key,
        rows,
        cols,
    })
}

fn parse_positive_dim(val: &PickleValue, label: &str) -> Result<usize, PtLoadError> {
    match val {
        PickleValue::Int(n) if *n > 0 => usize::try_from(*n)
            .map_err(|_| PtLoadError::InvalidShape(format!("{label}={n} overflows usize"))),
        other => Err(PtLoadError::InvalidShape(format!(
            "expected positive integer for {label}, got {other:?}"
        ))),
    }
}

fn parse_nonneg_dim(val: &PickleValue, label: &str) -> Result<usize, PtLoadError> {
    match val {
        PickleValue::Int(n) if *n >= 0 => usize::try_from(*n)
            .map_err(|_| PtLoadError::InvalidLayout(format!("{label}={n} overflows usize"))),
        other => Err(PtLoadError::InvalidLayout(format!(
            "expected non-negative integer for {label}, got {other:?}"
        ))),
    }
}

fn pop_value(stack: &mut Vec<PickleValue>, ctx: &str) -> Result<PickleValue, PtLoadError> {
    match stack.pop() {
        Some(PickleValue::Mark) => Err(PtLoadError::InvalidPickle(format!(
            "{ctx}: unexpected MARK on stack"
        ))),
        Some(v) => Ok(v),
        None => Err(PtLoadError::InvalidPickle(format!(
            "{ctx}: pickle stack underflow"
        ))),
    }
}

fn peek_value<'a>(stack: &'a [PickleValue], ctx: &str) -> Result<&'a PickleValue, PtLoadError> {
    match stack.last() {
        Some(PickleValue::Mark) => Err(PtLoadError::InvalidPickle(format!(
            "{ctx}: unexpected MARK on stack"
        ))),
        Some(v) => Ok(v),
        None => Err(PtLoadError::InvalidPickle(format!(
            "{ctx}: pickle stack is empty"
        ))),
    }
}

fn pop_to_mark(stack: &mut Vec<PickleValue>, ctx: &str) -> Result<Vec<PickleValue>, PtLoadError> {
    let mut rev_items = Vec::new();
    while let Some(v) = stack.pop() {
        if matches!(v, PickleValue::Mark) {
            rev_items.reverse();
            return Ok(rev_items);
        }
        rev_items.push(v);
    }
    Err(PtLoadError::InvalidPickle(format!(
        "{ctx}: matching MARK not found on pickle stack"
    )))
}

fn read_pkl_bytes<'a>(
    pkl: &'a [u8],
    cursor: &mut usize,
    len: usize,
) -> Result<&'a [u8], PtLoadError> {
    let end = cursor
        .checked_add(len)
        .ok_or_else(|| PtLoadError::InvalidPickle("pickle read offset overflow".into()))?;
    let slice = pkl
        .get(*cursor..end)
        .ok_or_else(|| PtLoadError::InvalidPickle("unexpected EOF in pickle stream".into()))?;
    *cursor = end;
    Ok(slice)
}

fn read_pkl_u8(pkl: &[u8], cursor: &mut usize) -> Result<u8, PtLoadError> {
    Ok(read_pkl_bytes(pkl, cursor, 1)?[0])
}

fn read_pkl_u16_le(pkl: &[u8], cursor: &mut usize) -> Result<u16, PtLoadError> {
    let b = read_pkl_bytes(pkl, cursor, 2)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn read_pkl_u32_le(pkl: &[u8], cursor: &mut usize) -> Result<u32, PtLoadError> {
    let b = read_pkl_bytes(pkl, cursor, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_pkl_i32_le(pkl: &[u8], cursor: &mut usize) -> Result<i32, PtLoadError> {
    let b = read_pkl_bytes(pkl, cursor, 4)?;
    Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_pkl_u64_le(pkl: &[u8], cursor: &mut usize) -> Result<u64, PtLoadError> {
    let b = read_pkl_bytes(pkl, cursor, 8)?;
    Ok(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

fn read_pkl_utf8(pkl: &[u8], cursor: &mut usize, len: usize) -> Result<String, PtLoadError> {
    let raw = read_pkl_bytes(pkl, cursor, len)?;
    std::str::from_utf8(raw)
        .map(str::to_string)
        .map_err(|e| PtLoadError::InvalidPickle(format!("invalid UTF-8 string in pickle: {e}")))
}

fn read_pkl_line(pkl: &[u8], cursor: &mut usize) -> Result<String, PtLoadError> {
    let rest = pkl
        .get(*cursor..)
        .ok_or_else(|| PtLoadError::InvalidPickle("unexpected EOF reading pickle line".into()))?;
    let rel_nl = rest.iter().position(|&b| b == b'\n').ok_or_else(|| {
        PtLoadError::InvalidPickle("unterminated newline-delimited pickle string".into())
    })?;
    let line_bytes = &rest[..rel_nl];
    let trimmed = line_bytes.strip_suffix(b"\r").unwrap_or(line_bytes);
    *cursor += rel_nl + 1;
    std::str::from_utf8(trimmed)
        .map(str::to_string)
        .map_err(|e| PtLoadError::InvalidPickle(format!("invalid UTF-8 pickle line: {e}")))
}

fn decode_signed_le_i64(raw: &[u8]) -> Result<i64, PtLoadError> {
    if raw.is_empty() {
        return Ok(0);
    }
    if raw.len() > 8 {
        return Err(PtLoadError::InvalidPickle(format!(
            "pickle LONG ({} bytes) exceeds i64",
            raw.len()
        )));
    }
    let sign_byte = if (raw[raw.len() - 1] & 0x80) != 0 {
        0xFFu8
    } else {
        0x00u8
    };
    let mut buf = [sign_byte; 8];
    buf[..raw.len()].copy_from_slice(raw);
    Ok(i64::from_le_bytes(buf))
}
