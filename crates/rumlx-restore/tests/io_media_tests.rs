use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, MutexGuard};

use half::bf16;
use rumlx_mlx::{Dtype, init_embedded_mlx_runtime, ops};
use rumlx_restore::media::{
    MediaError, StreamingVideoReader, StreamingVideoWriter, crop_width_rgb24, discover_ffmpeg_bins,
    pad_width_symmetric_rgb24, probe_video, probe_video_cancellable,
    rgb24_to_bf16_normalized_bytes,
};
use rumlx_restore::pt_loader::{PtLoadError, load_pt_bf16_tensor, parse_pt_bf16_bytes};
use rumlx_restore::{
    JobCancelState, ResolutionMode, compute_geometry, resolve_same_dir_output_path,
};

const REAL_MODEL_DIR: &str = "/Volumes/DFBBDISK/ai/local/models/Topaz-StarLightPrecise";
const REAL_TEST_MP4: &str = "/Volumes/DFBBDISK/ai/topaz/videomod/test/test.mp4";

static MLX_TEST_LOCK: Mutex<()> = Mutex::new(());

fn init_test_mlx() -> MutexGuard<'static, ()> {
    let guard = MLX_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_embedded_mlx_runtime(None, None).expect("init embedded MLX runtime");
    guard
}

// ============================================================================
// Synthetic ZIP + PyTorch Pickle Builder Helpers (zero external deps)
// ============================================================================

struct SyntheticZipEntry<'a> {
    name: &'a str,
    data: &'a [u8],
    compress_type: u16,
    use_data_descriptor_zero_lfh: bool,
    lfh_extra: &'a [u8],
}

fn build_synthetic_zip(entries: &[SyntheticZipEntry<'_>]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cd = Vec::new();

    for entry in entries {
        let lfh_offset = out.len() as u32;
        let name_bytes = entry.name.as_bytes();
        let size = entry.data.len() as u32;
        let flags: u16 = if entry.use_data_descriptor_zero_lfh {
            0x0808
        } else {
            0x0000
        };
        let lfh_size: u32 = if entry.use_data_descriptor_zero_lfh {
            0
        } else {
            size
        };

        // Local File Header (30 bytes + name + extra)
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&entry.compress_type.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&0u32.to_le_bytes()); // crc32
        out.extend_from_slice(&lfh_size.to_le_bytes());
        out.extend_from_slice(&lfh_size.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entry.lfh_extra.len() as u16).to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(entry.lfh_extra);
        out.extend_from_slice(entry.data);

        // Optional data descriptor (16 bytes) when bit 3 is set
        if entry.use_data_descriptor_zero_lfh {
            out.extend_from_slice(&0x0807_4b50u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes()); // crc32
            out.extend_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&size.to_le_bytes());
        }

        // Central Directory File Header (46 bytes + name)
        cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes()); // version made by
        cd.extend_from_slice(&20u16.to_le_bytes()); // version needed
        cd.extend_from_slice(&flags.to_le_bytes());
        cd.extend_from_slice(&entry.compress_type.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes()); // mod time
        cd.extend_from_slice(&0u16.to_le_bytes()); // mod date
        cd.extend_from_slice(&0u32.to_le_bytes()); // crc32
        cd.extend_from_slice(&size.to_le_bytes()); // true compressed size
        cd.extend_from_slice(&size.to_le_bytes()); // true uncompressed size
        cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes()); // extra len
        cd.extend_from_slice(&0u16.to_le_bytes()); // comment len
        cd.extend_from_slice(&0u16.to_le_bytes()); // disk start
        cd.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        cd.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        cd.extend_from_slice(&lfh_offset.to_le_bytes());
        cd.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = cd.len() as u32;
    let entry_count = entries.len() as u16;
    out.extend_from_slice(&cd);

    // End of Central Directory (22 bytes)
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // disk number
    out.extend_from_slice(&0u16.to_le_bytes()); // cd start disk
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len
    out
}

fn push_pkl_binunicode(buf: &mut Vec<u8>, s: &str) {
    buf.push(b'X');
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_pkl_short_binunicode(buf: &mut Vec<u8>, s: &str) {
    buf.push(0x8c);
    buf.push(s.len() as u8);
    buf.extend_from_slice(s.as_bytes());
}

fn push_pkl_int(buf: &mut Vec<u8>, val: i32) {
    if (0..=255).contains(&val) {
        buf.push(b'K');
        buf.push(val as u8);
    } else if (0..=65535).contains(&val) {
        buf.push(b'M');
        buf.extend_from_slice(&(val as u16).to_le_bytes());
    } else {
        buf.push(b'J');
        buf.extend_from_slice(&val.to_le_bytes());
    }
}

/// Builds a PyTorch protocol-2 `data.pkl` payload matching real `pos_emb.pt` / `neg_emb.pt`.
fn build_pytorch_proto2_pickle(
    storage_class: &str,
    storage_key: &str,
    storage_offset: i32,
    rows: i32,
    cols: i32,
    stride0: i32,
    stride1: i32,
) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&[0x80, 0x02]); // PROTO 2
    p.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n");
    p.extend_from_slice(&[b'q', 0]); // BINPUT 0
    p.push(b'('); // MARK args
    p.push(b'('); // MARK persid tuple
    push_pkl_binunicode(&mut p, "storage");
    p.extend_from_slice(&[b'q', 1]);
    p.extend_from_slice(format!("ctorch\n{storage_class}\n").as_bytes());
    p.extend_from_slice(&[b'q', 2]);
    push_pkl_binunicode(&mut p, storage_key);
    p.extend_from_slice(&[b'q', 3]);
    push_pkl_binunicode(&mut p, "cpu");
    p.extend_from_slice(&[b'q', 4]);
    p.push(b'J'); // BININT numel
    p.extend_from_slice(&(rows * cols).to_le_bytes());
    p.push(b't'); // TUPLE
    p.extend_from_slice(&[b'q', 5]);
    p.push(b'Q'); // BINPERSID
    push_pkl_int(&mut p, storage_offset);
    push_pkl_int(&mut p, rows);
    push_pkl_int(&mut p, cols);
    p.push(0x86); // TUPLE2 size
    p.extend_from_slice(&[b'q', 6]);
    push_pkl_int(&mut p, stride0);
    push_pkl_int(&mut p, stride1);
    p.push(0x86); // TUPLE2 stride
    p.extend_from_slice(&[b'q', 7]);
    p.push(0x89); // NEWFALSE requires_grad
    p.extend_from_slice(b"ccollections\nOrderedDict\n");
    p.extend_from_slice(&[b'q', 8]);
    p.push(b')'); // EMPTY_TUPLE
    p.push(b'R'); // REDUCE
    p.extend_from_slice(&[b'q', 9]);
    p.push(b't'); // TUPLE
    p.extend_from_slice(&[b'q', 10]);
    p.push(b'R'); // REDUCE
    p.extend_from_slice(&[b'q', 11]);
    p.push(b'.'); // STOP
    p
}

/// Builds a PyTorch protocol-4 `data.pkl` using `FRAME`, `SHORT_BINUNICODE`, `STACK_GLOBAL`, `MEMOIZE`.
fn build_pytorch_proto4_pickle(rows: i32, cols: i32) -> Vec<u8> {
    let mut body = Vec::new();
    push_pkl_short_binunicode(&mut body, "torch._utils");
    body.push(0x94); // MEMOIZE
    push_pkl_short_binunicode(&mut body, "_rebuild_tensor_v2");
    body.push(0x94);
    body.push(0x93); // STACK_GLOBAL
    body.push(0x94);
    body.push(b'('); // MARK args
    body.push(b'('); // MARK persid
    push_pkl_short_binunicode(&mut body, "storage");
    push_pkl_short_binunicode(&mut body, "torch");
    push_pkl_short_binunicode(&mut body, "BFloat16Storage");
    body.push(0x93); // STACK_GLOBAL
    push_pkl_short_binunicode(&mut body, "0");
    push_pkl_short_binunicode(&mut body, "cpu");
    push_pkl_int(&mut body, rows * cols);
    body.push(b't');
    body.push(b'Q'); // BINPERSID
    push_pkl_int(&mut body, 0); // offset
    push_pkl_int(&mut body, rows);
    push_pkl_int(&mut body, cols);
    body.push(0x86); // TUPLE2 size
    push_pkl_int(&mut body, cols);
    push_pkl_int(&mut body, 1);
    body.push(0x86); // TUPLE2 stride
    body.push(0x89); // NEWFALSE
    body.push(b'N'); // NONE hooks
    body.push(b't');
    body.push(b'R');
    body.push(b'.');

    let mut p = Vec::new();
    p.extend_from_slice(&[0x80, 0x04]); // PROTO 4
    p.push(0x95); // FRAME
    p.extend_from_slice(&(body.len() as u64).to_le_bytes());
    p.extend_from_slice(&body);
    p
}

// ============================================================================
// Task 3 Tests: Pure-Rust `.pt` BF16 Loader
// ============================================================================

#[test]
fn test_pt_loader_synthetic_valid_bf16() {
    let pkl = build_pytorch_proto2_pickle("BFloat16Storage", "0", 0, 3, 4, 4, 1);
    let payload: Vec<u8> = (0..12)
        .flat_map(|i| {
            bf16::from_f32((i as f32) * 0.25 - 1.5)
                .to_bits()
                .to_le_bytes()
        })
        .collect();
    assert_eq!(payload.len(), 24);

    // 1. Standard ZIP_STORED archive
    let zip = build_synthetic_zip(&[
        SyntheticZipEntry {
            name: "archive/byteorder",
            data: b"little",
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
        SyntheticZipEntry {
            name: "archive/data.pkl",
            data: &pkl,
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
        SyntheticZipEntry {
            name: "archive/data/0",
            data: &payload,
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
    ]);

    let (raw, meta) = parse_pt_bf16_bytes(&zip).expect("valid synthetic .pt");
    assert_eq!(raw, payload);
    assert_eq!(meta.rows, 3);
    assert_eq!(meta.cols, 4);
    assert_eq!(meta.byte_order, "little");
    assert_eq!(meta.storage_type, "torch.BFloat16Storage");

    // 2. PyTorch-style data descriptor (LFH size == 0) + variable alignment extra fields
    let zip_dd = build_synthetic_zip(&[
        SyntheticZipEntry {
            name: "pos_emb/data.pkl",
            data: &pkl,
            compress_type: 0,
            use_data_descriptor_zero_lfh: true,
            lfh_extra: b"FB\x0e\x00ZZZZZZZZZZZZZZ",
        },
        SyntheticZipEntry {
            name: "pos_emb/byteorder",
            data: b"little\n",
            compress_type: 0,
            use_data_descriptor_zero_lfh: true,
            lfh_extra: &[0x5a; 31],
        },
        SyntheticZipEntry {
            name: "pos_emb/data/0",
            data: &payload,
            compress_type: 0,
            use_data_descriptor_zero_lfh: true,
            lfh_extra: &[0x5a; 62],
        },
    ]);
    let (raw_dd, meta_dd) = parse_pt_bf16_bytes(&zip_dd).expect("data-descriptor .pt");
    assert_eq!(raw_dd, payload);
    assert_eq!(meta_dd.rows, 3);
    assert_eq!(meta_dd.cols, 4);
    assert_eq!(meta_dd.byte_order, "little");

    // 3. Protocol-4 pickle with FRAME, SHORT_BINUNICODE, STACK_GLOBAL, MEMOIZE
    let pkl4 = build_pytorch_proto4_pickle(3, 4);
    let zip4 = build_synthetic_zip(&[
        SyntheticZipEntry {
            name: "archive/byteorder",
            data: b"little",
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
        SyntheticZipEntry {
            name: "archive/data.pkl",
            data: &pkl4,
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
        SyntheticZipEntry {
            name: "archive/data/0",
            data: &payload,
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
    ]);
    let (raw4, meta4) = parse_pt_bf16_bytes(&zip4).expect("protocol-4 .pt");
    assert_eq!(raw4, payload);
    assert_eq!(meta4.rows, 3);
    assert_eq!(meta4.cols, 4);

    // 4. Exact byte-for-byte pickle & data-descriptor layout of real `pos_emb.pt` [58, 5120]
    let pos_pkl_exact = build_pytorch_proto2_pickle("BFloat16Storage", "0", 0, 58, 5120, 5120, 1);
    assert_eq!(pos_pkl_exact.len(), 162);
    let pos_payload = vec![0x80u8; 58 * 5120 * 2]; // valid BF16 bytes (0x8080 = -1.175e-38, finite)
    let zip_pos_like = build_synthetic_zip(&[
        SyntheticZipEntry {
            name: "pos_emb/data.pkl",
            data: &pos_pkl_exact,
            compress_type: 0,
            use_data_descriptor_zero_lfh: true,
            lfh_extra: &[0x5a; 18],
        },
        SyntheticZipEntry {
            name: "pos_emb/byteorder",
            data: b"little",
            compress_type: 0,
            use_data_descriptor_zero_lfh: true,
            lfh_extra: &[0x5a; 31],
        },
        SyntheticZipEntry {
            name: "pos_emb/data/0",
            data: &pos_payload,
            compress_type: 0,
            use_data_descriptor_zero_lfh: true,
            lfh_extra: &[0x5a; 62],
        },
    ]);
    let (raw_pos, meta_pos) = parse_pt_bf16_bytes(&zip_pos_like).expect("pos_emb-like .pt");
    assert_eq!(raw_pos.len(), 593_920);
    assert_eq!(meta_pos.rows, 58);
    assert_eq!(meta_pos.cols, 5120);
}

#[test]
fn test_pt_loader_rejects_compressed_and_wrong_dtype_and_big_endian() {
    let valid_pkl = build_pytorch_proto2_pickle("BFloat16Storage", "0", 0, 3, 4, 4, 1);
    let valid_data = vec![0u8; 24];

    // 1. Deflate compression (compress_type = 8) on data/0 must return UnsupportedCompression(8)
    let zip_deflate = build_synthetic_zip(&[
        SyntheticZipEntry {
            name: "archive/byteorder",
            data: b"little",
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
        SyntheticZipEntry {
            name: "archive/data.pkl",
            data: &valid_pkl,
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
        SyntheticZipEntry {
            name: "archive/data/0",
            data: &valid_data,
            compress_type: 8,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
    ]);
    let err_comp = parse_pt_bf16_bytes(&zip_deflate).expect_err("must reject deflate");
    assert!(
        matches!(err_comp, PtLoadError::UnsupportedCompression(8)),
        "expected UnsupportedCompression(8), got {err_comp:?}"
    );

    // 2. Big-endian byteorder must fail
    let zip_be = build_synthetic_zip(&[
        SyntheticZipEntry {
            name: "archive/byteorder",
            data: b"big",
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
        SyntheticZipEntry {
            name: "archive/data.pkl",
            data: &valid_pkl,
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
        SyntheticZipEntry {
            name: "archive/data/0",
            data: &valid_data,
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
    ]);
    let err_be = parse_pt_bf16_bytes(&zip_be).expect_err("must reject big-endian");
    assert!(
        matches!(err_be, PtLoadError::UnsupportedByteOrder(ref bo) if bo == "big"),
        "expected UnsupportedByteOrder(\"big\"), got {err_be:?}"
    );

    // 3. Wrong storage dtype (`torch.FloatStorage`) must fail
    let float_pkl = build_pytorch_proto2_pickle("FloatStorage", "0", 0, 3, 4, 4, 1);
    let zip_float = build_synthetic_zip(&[
        SyntheticZipEntry {
            name: "archive/byteorder",
            data: b"little",
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
        SyntheticZipEntry {
            name: "archive/data.pkl",
            data: &float_pkl,
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
        SyntheticZipEntry {
            name: "archive/data/0",
            data: &valid_data,
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
    ]);
    let err_dtype = parse_pt_bf16_bytes(&zip_float).expect_err("must reject FloatStorage");
    assert!(
        matches!(err_dtype, PtLoadError::UnsupportedStorageType(_)),
        "expected UnsupportedStorageType, got {err_dtype:?}"
    );

    // 4. Truncated data/0 must fail with DataLengthMismatch
    let truncated = vec![0u8; 18];
    let zip_trunc = build_synthetic_zip(&[
        SyntheticZipEntry {
            name: "archive/byteorder",
            data: b"little",
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
        SyntheticZipEntry {
            name: "archive/data.pkl",
            data: &valid_pkl,
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
        SyntheticZipEntry {
            name: "archive/data/0",
            data: &truncated,
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
    ]);
    let err_trunc = parse_pt_bf16_bytes(&zip_trunc).expect_err("must reject truncated data/0");
    assert!(
        matches!(
            err_trunc,
            PtLoadError::DataLengthMismatch {
                expected: 24,
                actual: 18
            }
        ),
        "expected DataLengthMismatch {{ expected: 24, actual: 18 }}, got {err_trunc:?}"
    );

    // 5. Non-zero storage offset and non-contiguous strides must fail
    let bad_offset_pkl = build_pytorch_proto2_pickle("BFloat16Storage", "0", 1, 3, 4, 4, 1);
    let zip_bad_off = build_synthetic_zip(&[
        SyntheticZipEntry {
            name: "archive/byteorder",
            data: b"little",
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
        SyntheticZipEntry {
            name: "archive/data.pkl",
            data: &bad_offset_pkl,
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
        SyntheticZipEntry {
            name: "archive/data/0",
            data: &valid_data,
            compress_type: 0,
            use_data_descriptor_zero_lfh: false,
            lfh_extra: &[],
        },
    ]);
    assert!(matches!(
        parse_pt_bf16_bytes(&zip_bad_off),
        Err(PtLoadError::InvalidLayout(_))
    ));
}

#[test]
fn test_pt_loader_real_model_embeddings() {
    let pos_path = Path::new(REAL_MODEL_DIR).join("pos_emb.pt");
    let neg_path = Path::new(REAL_MODEL_DIR).join("neg_emb.pt");
    if !pos_path.exists() || !neg_path.exists() {
        eprintln!(
            "skipping test_pt_loader_real_model_embeddings: {} not present",
            REAL_MODEL_DIR
        );
        return;
    }

    // 1. CPU parser verification against real model files
    let pos_bytes = fs::read(&pos_path).expect("read pos_emb.pt");
    let (pos_raw, pos_meta) = parse_pt_bf16_bytes(&pos_bytes).expect("parse pos_emb.pt");
    assert_eq!(pos_meta.rows, 58);
    assert_eq!(pos_meta.cols, 5120);
    assert_eq!(pos_meta.byte_order, "little");
    assert_eq!(pos_meta.storage_type, "torch.BFloat16Storage");
    assert_eq!(pos_raw.len(), 58 * 5120 * 2);
    assert!(
        pos_raw
            .as_chunks::<2>()
            .0
            .iter()
            .all(|&c| bf16::from_bits(u16::from_le_bytes(c)).is_finite()),
        "pos_emb.pt contains non-finite BF16 values"
    );

    let neg_bytes = fs::read(&neg_path).expect("read neg_emb.pt");
    let (neg_raw, neg_meta) = parse_pt_bf16_bytes(&neg_bytes).expect("parse neg_emb.pt");
    assert_eq!(neg_meta.rows, 64);
    assert_eq!(neg_meta.cols, 5120);
    assert_eq!(neg_meta.byte_order, "little");
    assert_eq!(neg_meta.storage_type, "torch.BFloat16Storage");
    assert_eq!(neg_raw.len(), 64 * 5120 * 2);
    assert!(
        neg_raw
            .as_chunks::<2>()
            .0
            .iter()
            .all(|&c| bf16::from_bits(u16::from_le_bytes(c)).is_finite()),
        "neg_emb.pt contains non-finite BF16 values"
    );

    // 2. MLX GPU tensor load verification
    let _mlx_guard = init_test_mlx();
    let pos = load_pt_bf16_tensor(&pos_path).expect("load pos_emb.pt into MLX");
    assert_eq!(pos.shape(), vec![58, 5120]);
    assert_eq!(pos.dtype(), Dtype::BFloat16);
    let pos_finite = ops::isfinite(&pos).expect("pos isfinite");
    assert!(
        ops::all(&pos_finite, false)
            .expect("pos all finite")
            .item_bool()
            .expect("pos item_bool"),
        "MLX pos_emb contains non-finite values"
    );

    let neg = load_pt_bf16_tensor(&neg_path).expect("load neg_emb.pt into MLX");
    assert_eq!(neg.shape(), vec![64, 5120]);
    assert_eq!(neg.dtype(), Dtype::BFloat16);
    let neg_finite = ops::isfinite(&neg).expect("neg isfinite");
    assert!(
        ops::all(&neg_finite, false)
            .expect("neg all finite")
            .item_bool()
            .expect("neg item_bool"),
        "MLX neg_emb contains non-finite values"
    );

    // Verify exact bit fidelity for leading elements
    let pos_vec = pos.to_vec_bf16().expect("pos to_vec_bf16");
    for (idx, &chunk) in pos_raw.as_chunks::<2>().0.iter().take(16).enumerate() {
        let expected_bits = u16::from_le_bytes(chunk);
        assert_eq!(pos_vec[idx].to_bits(), expected_bits);
    }
}

// ============================================================================
// Task 4 Tests: Symmetric Width Padding, Video Probe, Streaming Reader/Writer
// ============================================================================

#[test]
fn test_width_symmetric_pad_and_crop_roundtrip() {
    // Helper creating an RGB24 frame where pixel (y, x) = [x as u8, y as u8, (x ^ y) as u8].
    let make_frame = |w: usize, h: usize| -> Vec<u8> {
        let mut buf = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                buf.push((x & 0xff) as u8);
                buf.push((y & 0xff) as u8);
                buf.push(((x ^ y) & 0xff) as u8);
            }
        }
        buf
    };

    // Case 1: scaled_w=6 -> padded_w=16 (pad_right=10)
    // Exact NumPy mode="symmetric": [0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3]
    let f6 = make_frame(6, 3);
    let p6 = pad_width_symmetric_rgb24(&f6, 6, 3, 16);
    assert_eq!(p6.len(), 16 * 3 * 3);
    let expected_cols_6 = [0usize, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3];
    for y in 0..3 {
        let actual_r: Vec<usize> = (0..16).map(|x| p6[(y * 16 + x) * 3] as usize).collect();
        assert_eq!(actual_r, expected_cols_6);
        for (x, &src_x) in expected_cols_6.iter().enumerate() {
            let off = (y * 16 + x) * 3;
            assert_eq!(p6[off + 1], y as u8);
            assert_eq!(p6[off + 2], (src_x ^ y) as u8);
        }
    }
    assert_eq!(crop_width_rgb24(&p6, 16, 3, 6), f6);

    // Case 2: scaled_w=2 -> padded_w=16 (pad_right=14)
    // Exact NumPy mode="symmetric": [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0]
    let f2 = make_frame(2, 2);
    let p2 = pad_width_symmetric_rgb24(&f2, 2, 2, 16);
    let expected_cols_2 = [0usize, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0];
    for y in 0..2 {
        let actual_r: Vec<usize> = (0..16).map(|x| p2[(y * 16 + x) * 3] as usize).collect();
        assert_eq!(actual_r, expected_cols_2);
    }
    assert_eq!(crop_width_rgb24(&p2, 16, 2, 2), f2);

    // Case 3: scaled_w=854 -> padded_w=864 (pad_right=10, realistic 480p 16:9 width)
    let mut f854 = Vec::with_capacity(854 * 3);
    for x in 0..854usize {
        f854.push((x >> 8) as u8);
        f854.push((x & 0xff) as u8);
        f854.push(0xaa);
    }
    let p854 = pad_width_symmetric_rgb24(&f854, 854, 1, 864);
    let tail_cols: Vec<usize> = (852..864)
        .map(|x| ((p854[x * 3] as usize) << 8) | (p854[x * 3 + 1] as usize))
        .collect();
    assert_eq!(
        tail_cols,
        vec![852, 853, 853, 852, 851, 850, 849, 848, 847, 846, 845, 844]
    );
    assert_eq!(crop_width_rgb24(&p854, 864, 1, 854), f854);

    // Case 4: No-op when padded_w == w
    let f16 = make_frame(16, 2);
    let p16 = pad_width_symmetric_rgb24(&f16, 16, 2, 16);
    assert_eq!(p16, f16);
    assert_eq!(crop_width_rgb24(&p16, 16, 2, 16), f16);

    // Case 5: BF16 normalized LUT exact values (`rgb / 127.5 - 1.0`)
    let bf16_bytes = rgb24_to_bf16_normalized_bytes(&[0, 127, 128, 255]);
    assert_eq!(bf16_bytes.len(), 8);
    let vals: Vec<f32> = bf16_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_bits(u16::from_le_bytes(c)).to_f32())
        .collect();
    assert_eq!(vals[0], -1.0);
    assert!((vals[1] - (127.0 / 127.5 - 1.0)).abs() < 1e-2);
    assert!((vals[2] - (128.0 / 127.5 - 1.0)).abs() < 1e-2);
    assert_eq!(vals[3], 1.0);
}

#[test]
fn test_probe_real_test_mp4() {
    let test_mp4 = Path::new(REAL_TEST_MP4);
    if !test_mp4.exists() {
        eprintln!("skipping test_probe_real_test_mp4: {REAL_TEST_MP4} not present");
        return;
    }

    let bins = discover_ffmpeg_bins().expect("discover ffmpeg/ffprobe");
    let probe = probe_video(&bins, test_mp4).expect("probe test.mp4");
    assert_eq!(probe.width, 384);
    assert_eq!(probe.height, 288);
    assert_eq!(probe.frame_count, 46);
    assert!(probe.has_audio);
    assert!(
        (probe.fps_f64 - 25.0).abs() < 1e-3,
        "expected ~25.0 fps, got {} ({})",
        probe.fps_f64,
        probe.fps_expr
    );
    assert_eq!(probe.fps_expr, "25/1");
}

#[test]
fn test_streaming_reader_writer_roundtrip_and_audioless_and_abort() {
    let bins = discover_ffmpeg_bins().expect("discover ffmpeg/ffprobe");
    let tmp = tempfile::tempdir().expect("tempdir");

    // ------------------------------------------------------------------------
    // 1. 46-frame 384x288 25fps + AAC audio (`Auto` -> 640x480, 46 -> 49 padded)
    //    Uses real test.mp4 when present, plus always tests a synthetic 46-frame + AAC clip.
    // ------------------------------------------------------------------------
    let synth46_aac = tmp.path().join("synth46_aac.mp4");
    let status_aac = Command::new(&bins.ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=384x288:rate=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100",
            "-frames:v",
            "46",
            "-t",
            "2.2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
        ])
        .arg(&synth46_aac)
        .status()
        .expect("spawn ffmpeg lavfi 46-frame aac");
    assert!(
        status_aac.success(),
        "synthetic 46-frame AAC creation failed"
    );

    let mut audio_roundtrip_inputs: Vec<(&str, &Path)> = vec![("synth46_aac", &synth46_aac)];
    let real_mp4 = Path::new(REAL_TEST_MP4);
    if real_mp4.exists() {
        audio_roundtrip_inputs.push(("real_test_mp4", real_mp4));
    }

    for (tag, src_mp4) in audio_roundtrip_inputs {
        let probe = probe_video(&bins, src_mp4).expect("probe 46-frame AAC video");
        assert_eq!(probe.width, 384, "{tag}: width");
        assert_eq!(probe.height, 288, "{tag}: height");
        assert_eq!(probe.frame_count, 46, "{tag}: frame_count");
        assert!(probe.has_audio, "{tag}: has_audio");

        let geom = compute_geometry(
            probe.width,
            probe.height,
            probe.frame_count,
            ResolutionMode::Auto,
        )
        .expect("compute_geometry Auto");
        assert_eq!(geom.scaled_w, 640);
        assert_eq!(geom.target_h, 480);
        assert_eq!(geom.padded_w, 640);
        assert_eq!(geom.orig_frames, 46);
        assert_eq!(geom.padded_frames, 49);

        let out_mp4 = tmp.path().join(format!("{tag}_roundtrip_slp.mp4"));
        let mut reader = StreamingVideoReader::open(&bins, src_mp4, &geom).expect("open reader");
        let mut writer = StreamingVideoWriter::open(&bins, src_mp4, &out_mp4, &geom, &probe, false)
            .expect("open writer");

        let frame_bytes = geom.padded_w * geom.target_h * 3;
        let mut total_read = 0usize;
        let mut slice_idx = 0usize;
        let mut captured_tail_src: [Option<Vec<u8>>; 3] = [None, None, None]; // frames 42, 43, 44

        loop {
            let req = if slice_idx == 0 { 5 } else { 4 };
            let Some((buf, n)) = reader.next_slice_rgb_u8(req).expect("read slice") else {
                break;
            };
            assert_eq!(buf.len(), n * frame_bytes);
            for local_i in 0..n {
                let global_i = total_read + local_i;
                let frame_slice = &buf[local_i * frame_bytes..(local_i + 1) * frame_bytes];
                if (42..=44).contains(&global_i) {
                    captured_tail_src[global_i - 42] = Some(frame_slice.to_vec());
                } else if global_i == 46 {
                    assert_eq!(
                        frame_slice,
                        captured_tail_src[2].as_deref().unwrap(),
                        "{tag}: padded frame 46 must mirror source frame 44"
                    );
                } else if global_i == 47 {
                    assert_eq!(
                        frame_slice,
                        captured_tail_src[1].as_deref().unwrap(),
                        "{tag}: padded frame 47 must mirror source frame 43"
                    );
                } else if global_i == 48 {
                    assert_eq!(
                        frame_slice,
                        captured_tail_src[0].as_deref().unwrap(),
                        "{tag}: padded frame 48 must mirror source frame 42"
                    );
                }
            }
            writer
                .write_frames_rgb24(&buf, n)
                .expect("write slice to writer");
            total_read += n;
            slice_idx += 1;
        }

        assert_eq!(total_read, 49, "{tag}: total padded frames");
        assert_eq!(writer.frames_written(), 46, "{tag}: frames written");
        let committed = writer.finish().expect("finish 46-frame AAC roundtrip");
        assert_eq!(committed, out_mp4);

        let out_probe = probe_video(&bins, &committed).expect("re-probe roundtrip output");
        assert_eq!(out_probe.width, 640, "{tag}: out width");
        assert_eq!(out_probe.height, 480, "{tag}: out height");
        assert_eq!(out_probe.frame_count, 46, "{tag}: out frame_count");
        assert!(out_probe.has_audio, "{tag}: out has_audio");
        assert!((out_probe.fps_f64 - 25.0).abs() < 1e-3, "{tag}: out fps");
    }

    // ------------------------------------------------------------------------
    // 2. Synthetic 2-frame audio-less MP4 (exercises width padding + N=2 tail + no audio)
    //    plus MKV missing container `nb_frames` exact-count fallback
    // ------------------------------------------------------------------------
    let synth_dir = tmp.path().join("synth");
    fs::create_dir_all(&synth_dir).expect("create synth dir");
    let synth_mp4 = synth_dir.join("clip.mp4");
    let synth_mkv = synth_dir.join("clip.mkv");

    let status_mp4 = Command::new(&bins.ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=70x48:rate=25",
            "-frames:v",
            "2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&synth_mp4)
        .status()
        .expect("spawn ffmpeg lavfi mp4");
    assert!(
        status_mp4.success(),
        "synthetic 2-frame mp4 creation failed"
    );

    let status_mkv = Command::new(&bins.ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=70x48:rate=25",
            "-frames:v",
            "2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&synth_mkv)
        .status()
        .expect("spawn ffmpeg lavfi mkv");
    assert!(
        status_mkv.success(),
        "synthetic 2-frame mkv creation failed"
    );

    let mkv_probe = probe_video(&bins, &synth_mkv).expect("probe mkv without nb_frames");
    assert_eq!(mkv_probe.frame_count, 2);
    assert!(!mkv_probe.has_audio);

    let synth_probe = probe_video(&bins, &synth_mp4).expect("probe synthetic 2-frame mp4");
    assert_eq!(synth_probe.width, 70);
    assert_eq!(synth_probe.height, 48);
    assert_eq!(synth_probe.frame_count, 2);
    assert!(!synth_probe.has_audio);

    // Auto -> target_h=480, scaled_w=700, padded_w=704 (pad_right=4), padded_frames=5 ([0,1,1,1,1])
    let synth_geom = compute_geometry(
        synth_probe.width,
        synth_probe.height,
        synth_probe.frame_count,
        ResolutionMode::Auto,
    )
    .expect("synth geometry");
    assert_eq!(synth_geom.scaled_w, 700);
    assert_eq!(synth_geom.target_h, 480);
    assert_eq!(synth_geom.padded_w, 704);
    assert_eq!(synth_geom.pad_right, 4);
    assert_eq!(synth_geom.padded_frames, 5);

    let audioless_out = synth_dir.join("audioless_out.mp4");
    let mut reader =
        StreamingVideoReader::open(&bins, &synth_mp4, &synth_geom).expect("open synth reader");
    let mut writer = StreamingVideoWriter::open(
        &bins,
        &synth_mp4,
        &audioless_out,
        &synth_geom,
        &synth_probe,
        false,
    )
    .expect("open synth writer");

    let (padded_buf, count) = reader
        .next_slice_rgb_u8(5)
        .expect("read 5 padded frames")
        .expect("expected slice");
    assert_eq!(count, 5);
    assert!(reader.next_slice_rgb_u8(4).expect("eof read").is_none());

    // Verify N=2 temporal padding [0, 1, 1, 1, 1]
    let padded_fb = synth_geom.padded_w * synth_geom.target_h * 3;
    let f1 = &padded_buf[padded_fb..2 * padded_fb];
    for rep_idx in 2..5 {
        assert_eq!(
            &padded_buf[rep_idx * padded_fb..(rep_idx + 1) * padded_fb],
            f1,
            "N=2 padded frame {rep_idx} must repeat frame 1"
        );
    }

    writer
        .write_frames_rgb24(&padded_buf, count)
        .expect("write audio-less padded slice");
    assert_eq!(writer.frames_written(), 2);
    let committed_audioless = writer.finish().expect("finish audio-less mp4");
    assert_eq!(committed_audioless, audioless_out);

    let re_probe = probe_video(&bins, &committed_audioless).expect("re-probe audio-less output");
    assert_eq!(re_probe.width, 700);
    assert_eq!(re_probe.height, 480);
    assert_eq!(re_probe.frame_count, 2);
    assert!(!re_probe.has_audio);

    // ------------------------------------------------------------------------
    // 3. Writer abort() deletes .tmp and never creates final_output
    // ------------------------------------------------------------------------
    let abort_out = synth_dir.join("aborted_slp.mp4");
    let mut abort_writer = StreamingVideoWriter::open(
        &bins,
        &synth_mp4,
        &abort_out,
        &synth_geom,
        &synth_probe,
        false,
    )
    .expect("open writer for abort test");
    let abort_tmp = abort_writer.temp_path().to_path_buf();
    abort_writer
        .write_frames_rgb24(&padded_buf[..padded_fb], 1)
        .expect("write 1 frame before abort");
    abort_writer.abort();
    assert!(
        !abort_tmp.exists(),
        "temp file {} must be deleted on abort()",
        abort_tmp.display()
    );
    assert!(
        !abort_out.exists(),
        "final output {} must not exist after abort()",
        abort_out.display()
    );

    // ------------------------------------------------------------------------
    // 4. Concurrent collision on non-overwriting finish() auto-numbers `_slp_1.mp4`
    // ------------------------------------------------------------------------
    let expected_slp = resolve_same_dir_output_path(&synth_mp4).expect("resolve same dir");
    assert_eq!(expected_slp, synth_dir.join("clip_slp.mp4"));

    let mut race_writer = StreamingVideoWriter::open(
        &bins,
        &synth_mp4,
        &expected_slp,
        &synth_geom,
        &synth_probe,
        false,
    )
    .expect("open writer for concurrent collision test");
    let race_tmp = race_writer.temp_path().to_path_buf();
    race_writer
        .write_frames_rgb24(&padded_buf[..2 * padded_fb], 2)
        .expect("write 2 frames");

    // Simulate another process creating `clip_slp.mp4` before finish() commits.
    fs::write(&expected_slp, b"concurrent-winner").expect("simulate concurrent file");

    let actual_committed = race_writer
        .finish()
        .expect("non-overwriting finish must auto-number on collision");
    assert_eq!(actual_committed, synth_dir.join("clip_slp_1.mp4"));
    assert!(actual_committed.is_file());
    assert!(
        !race_tmp.exists(),
        "temp file {} must be cleaned up after commit",
        race_tmp.display()
    );
    assert_eq!(
        fs::read(&expected_slp).expect("read existing file"),
        b"concurrent-winner",
        "existing colliding output file must never be overwritten"
    );

    let race_probe = probe_video(&bins, &actual_committed).expect("probe auto-numbered output");
    assert_eq!(race_probe.width, 700);
    assert_eq!(race_probe.height, 480);
    assert_eq!(race_probe.frame_count, 2);

    // ------------------------------------------------------------------------
    // 5. Reader abort() cleans up cleanly and rejects subsequent reads
    // ------------------------------------------------------------------------
    let mut reader_abort =
        StreamingVideoReader::open(&bins, &synth_mp4, &synth_geom).expect("open reader for abort");
    reader_abort.abort();
    assert!(reader_abort.next_slice_rgb_u8(1).is_err());

    // ------------------------------------------------------------------------
    // 6. Writer refuses final_output == input even when allow_overwrite == true,
    //    and atomically replaces existing non-input file when allow_overwrite == true
    // ------------------------------------------------------------------------
    let err_self = StreamingVideoWriter::open(
        &bins,
        &synth_mp4,
        &synth_mp4,
        &synth_geom,
        &synth_probe,
        true,
    );
    assert!(
        err_self.is_err(),
        "writer must refuse overwriting input video even when allow_overwrite=true"
    );

    let overwrite_target = synth_dir.join("explicit_overwrite.mp4");
    fs::write(&overwrite_target, b"stale-old-video").expect("seed existing target");
    let mut overwrite_writer = StreamingVideoWriter::open(
        &bins,
        &synth_mp4,
        &overwrite_target,
        &synth_geom,
        &synth_probe,
        true,
    )
    .expect("open writer with allow_overwrite=true");
    overwrite_writer
        .write_frames_rgb24(&padded_buf[..2 * padded_fb], 2)
        .expect("write frames for overwrite");
    let overwritten_path = overwrite_writer.finish().expect("finish overwrite");
    assert_eq!(overwritten_path, overwrite_target);
    let ow_probe = probe_video(&bins, &overwritten_path).expect("probe overwritten mp4");
    assert_eq!(ow_probe.width, 700);
    assert_eq!(ow_probe.height, 480);
    assert_eq!(ow_probe.frame_count, 2);
}

#[test]
fn test_streaming_reader_bf16_and_mlx_conversion() {
    let bins = discover_ffmpeg_bins().expect("discover ffmpeg/ffprobe");
    let tmp = tempfile::tempdir().expect("tempdir");
    let synth_mp4 = tmp.path().join("mini.mp4");

    let status = Command::new(&bins.ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=25",
            "-frames:v",
            "2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&synth_mp4)
        .status()
        .expect("spawn ffmpeg");
    assert!(status.success());

    let probe = probe_video(&bins, &synth_mp4).expect("probe mini.mp4");
    let geom = compute_geometry(
        probe.width,
        probe.height,
        probe.frame_count,
        ResolutionMode::Auto,
    )
    .expect("geom");

    // 1. Pure CPU BF16 byte slice path
    let mut r_cpu = StreamingVideoReader::open(&bins, &synth_mp4, &geom).expect("open cpu reader");
    let (bf16_raw, frames) = r_cpu
        .next_slice_rgb_bf16(5)
        .expect("next_slice_rgb_bf16")
        .expect("expected 5 frames");
    assert_eq!(frames, 5);
    assert_eq!(bf16_raw.len(), 5 * geom.target_h * geom.padded_w * 3 * 2);
    for &chunk in bf16_raw.as_chunks::<2>().0.iter().step_by(997) {
        let v = bf16::from_bits(u16::from_le_bytes(chunk)).to_f32();
        assert!(
            v.is_finite() && (-1.0..=1.0).contains(&v),
            "out of range: {v}"
        );
    }

    // 2. Direct MLX NDHWC BF16 path
    let _mlx_guard = init_test_mlx();
    let mut r_mlx = StreamingVideoReader::open(&bins, &synth_mp4, &geom).expect("open mlx reader");
    let (arr, mlx_frames) = r_mlx
        .next_slice_rgb_bf16_mlx(5)
        .expect("next_slice_rgb_bf16_mlx")
        .expect("expected 5 frames");
    assert_eq!(mlx_frames, 5);
    assert_eq!(arr.dtype(), Dtype::BFloat16);
    assert_eq!(
        arr.shape(),
        vec![1, 5, geom.target_h as i32, geom.padded_w as i32, 3]
    );
    let finite = ops::isfinite(&arr).expect("arr isfinite");
    assert!(
        ops::all(&finite, false)
            .expect("arr all finite")
            .item_bool()
            .expect("item_bool")
    );
}

#[test]
fn test_probe_and_reader_rotation_90_and_nonsquare_sar() {
    let bins = discover_ffmpeg_bins().expect("discover ffmpeg/ffprobe");
    let tmp = tempfile::tempdir().expect("tempdir");

    // ------------------------------------------------------------------------
    // (a) Synthetic 160x96 video (top half red, bottom half blue) with 90°
    //     display rotation metadata -> probe_video reports portrait 96x160
    //     and StreamingVideoReader produces portrait unstretched frames.
    // ------------------------------------------------------------------------
    let base_mp4 = tmp.path().join("base_160x96.mp4");
    let st_base = Command::new(&bins.ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:size=160x48:rate=25,pad=160:96:0:0:color=blue",
            "-frames:v",
            "4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&base_mp4)
        .status()
        .expect("spawn base 160x96");
    assert!(st_base.success(), "creating base 160x96 mp4 failed");

    let rot90_mp4 = tmp.path().join("rot90_160x96.mp4");
    let st_rot = Command::new(&bins.ffmpeg)
        .args(["-y", "-v", "error", "-display_rotation", "90", "-i"])
        .arg(&base_mp4)
        .args(["-c", "copy"])
        .arg(&rot90_mp4)
        .status()
        .expect("spawn display_rotation 90 remux");
    assert!(st_rot.success(), "remuxing with display_rotation 90 failed");

    let rot_probe = probe_video(&bins, &rot90_mp4).expect("probe rotated mp4");
    assert_eq!(rot_probe.width, 96, "90° rotation must swap display width");
    assert_eq!(
        rot_probe.height, 160,
        "90° rotation must swap display height"
    );
    assert_eq!(rot_probe.frame_count, 4);

    // Auto mode -> target_h = 480, scaled_w = 96 * 480 / 160 = 288 (portrait, unstretched).
    let rot_geom = compute_geometry(
        rot_probe.width,
        rot_probe.height,
        rot_probe.frame_count,
        ResolutionMode::Auto,
    )
    .expect("geometry for rotated portrait video");
    assert_eq!(rot_geom.target_h, 480);
    assert_eq!(rot_geom.scaled_w, 288);
    assert_eq!(rot_geom.padded_w, 288);
    assert_eq!(rot_geom.padded_frames, 5);

    let mut reader = StreamingVideoReader::open_with_stream(
        &bins,
        &rot90_mp4,
        &rot_geom,
        rot_probe.video_stream_index,
        None,
    )
    .expect("open rotated reader");
    let (buf, n_frames) = reader
        .next_slice_rgb_u8(5)
        .expect("read rotated slice")
        .expect("expected 5 padded frames");
    assert_eq!(n_frames, 5);
    assert!(reader.next_slice_rgb_u8(4).expect("eof").is_none());

    // After 90° CCW auto-rotation of a top-red / bottom-blue landscape frame,
    // left/right halves of the portrait frame must carry distinct red vs blue colors.
    let w = rot_geom.padded_w;
    let px = |x: usize, y: usize| -> (u8, u8, u8) {
        let off = (y * w + x) * 3;
        (buf[off], buf[off + 1], buf[off + 2])
    };
    let left_px = px(30, 240);
    let right_px = px(250, 240);
    let left_is_red = left_px.0 > 180 && left_px.2 < 60;
    let right_is_blue = right_px.2 > 180 && right_px.0 < 60;
    let left_is_blue = left_px.2 > 180 && left_px.0 < 60;
    let right_is_red = right_px.0 > 180 && right_px.2 < 60;
    assert!(
        (left_is_red && right_is_blue) || (left_is_blue && right_is_red),
        "expected rotated portrait frame to split red/blue horizontally, got left={left_px:?}, right={right_px:?}"
    );

    // Round-trip through writer and verify explicit 1:1 SAR portrait output with no rotation.
    let rot_out = tmp.path().join("rot90_out.mp4");
    let mut writer =
        StreamingVideoWriter::open(&bins, &rot90_mp4, &rot_out, &rot_geom, &rot_probe, false)
            .expect("open writer for rotated clip");
    writer
        .write_frames_rgb24(&buf, n_frames)
        .expect("write rotated frames");
    let committed = writer.finish().expect("finish rotated clip");
    let out_probe = probe_video(&bins, &committed).expect("re-probe rotated output");
    assert_eq!(out_probe.width, 288);
    assert_eq!(out_probe.height, 480);
    assert_eq!(out_probe.frame_count, 4);

    // ------------------------------------------------------------------------
    // (b) Non-square SAR (4:3 SAR on 120x96 coded video -> effective display 160x96)
    // ------------------------------------------------------------------------
    let sar_mp4 = tmp.path().join("sar43_120x96.mp4");
    let st_sar = Command::new(&bins.ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=120x96:rate=25",
            "-vf",
            "setsar=4/3",
            "-frames:v",
            "4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&sar_mp4)
        .status()
        .expect("spawn sar 4:3 mp4");
    assert!(st_sar.success(), "creating 4:3 SAR mp4 failed");

    let sar_probe = probe_video(&bins, &sar_mp4).expect("probe 4:3 SAR mp4");
    assert_eq!(
        sar_probe.width, 160,
        "4:3 SAR on 120px coded width must yield 160px square display width"
    );
    assert_eq!(sar_probe.height, 96);
    assert_eq!(sar_probe.frame_count, 4);

    let sar_geom = compute_geometry(
        sar_probe.width,
        sar_probe.height,
        sar_probe.frame_count,
        ResolutionMode::Auto,
    )
    .expect("geometry for 4:3 SAR clip");
    assert_eq!(sar_geom.scaled_w, 800);
    assert_eq!(sar_geom.target_h, 480);
}

#[test]
fn test_multi_video_track_stream_consistency() {
    let bins = discover_ffmpeg_bins().expect("discover ffmpeg/ffprobe");
    let tmp = tempfile::tempdir().expect("tempdir");

    // Track 0: 4 frames 64x48; Track 1: 8 frames 128x96 (marked default).
    let t0 = tmp.path().join("track0_64x48_4f.mp4");
    let t1 = tmp.path().join("track1_128x96_8f.mp4");
    let multi = tmp.path().join("multi_track.mp4");

    assert!(
        Command::new(&bins.ffmpeg)
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x48:rate=25",
                "-frames:v",
                "4",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&t0)
            .status()
            .expect("spawn track 0")
            .success()
    );
    assert!(
        Command::new(&bins.ffmpeg)
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=128x96:rate=25",
                "-frames:v",
                "8",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&t1)
            .status()
            .expect("spawn track 1")
            .success()
    );
    assert!(
        Command::new(&bins.ffmpeg)
            .args(["-y", "-v", "error", "-i"])
            .arg(&t0)
            .arg("-i")
            .arg(&t1)
            .args([
                "-map",
                "0:v:0",
                "-map",
                "1:v:0",
                "-c",
                "copy",
                "-disposition:v:0",
                "0",
                "-disposition:v:1",
                "default",
            ])
            .arg(&multi)
            .status()
            .expect("mux multi-track mp4")
            .success()
    );

    let probe = probe_video(&bins, &multi).expect("probe 2-video-track mp4");
    assert_eq!(
        probe.video_stream_index, 1,
        "must select default video track 1"
    );
    assert_eq!(probe.width, 128);
    assert_eq!(probe.height, 96);
    assert_eq!(probe.frame_count, 8);

    let geom = compute_geometry(
        probe.width,
        probe.height,
        probe.frame_count,
        ResolutionMode::Auto,
    )
    .expect("compute_geometry for track 1");
    assert_eq!(geom.orig_frames, 8);
    assert_eq!(geom.padded_frames, 9);

    let mut reader = StreamingVideoReader::open_with_stream(
        &bins,
        &multi,
        &geom,
        probe.video_stream_index,
        None,
    )
    .expect("open reader for probed stream index 1");

    let mut total_read = 0usize;
    while let Some((buf, n)) = reader
        .next_slice_rgb_u8(5)
        .expect("must decode probed track 1 with zero FrameCountMismatch")
    {
        assert_eq!(buf.len(), n * geom.padded_w * geom.target_h * 3);
        total_read += n;
    }
    assert_eq!(total_read, 9);
}

#[test]
fn test_media_cancellable_and_hardlink_refusal() {
    let bins = discover_ffmpeg_bins().expect("discover ffmpeg/ffprobe");
    let tmp = tempfile::tempdir().expect("tempdir");
    let src = tmp.path().join("clip.mp4");
    assert!(
        Command::new(&bins.ffmpeg)
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x48:rate=25",
                "-frames:v",
                "5",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&src)
            .status()
            .expect("spawn clip.mp4")
            .success()
    );

    // 1. Pre-cancelled probe returns MediaError::Cancelled.
    let cancelled_flag = AtomicBool::new(true);
    let err_probe = probe_video_cancellable(&bins, &src, &cancelled_flag)
        .expect_err("cancelled probe must fail with MediaError::Cancelled");
    assert!(matches!(err_probe, MediaError::Cancelled));

    let probe = probe_video(&bins, &src).expect("probe clip");
    let geom = compute_geometry(
        probe.width,
        probe.height,
        probe.frame_count,
        ResolutionMode::Auto,
    )
    .expect("geom");

    // 2. StreamingVideoWriter refuses a hard-link alias of input even with allow_overwrite=true.
    let hardlink = tmp.path().join("clip_hardlink.mp4");
    fs::hard_link(&src, &hardlink).expect("create hard link");
    let err_hl = StreamingVideoWriter::open(&bins, &src, &hardlink, &geom, &probe, true);
    assert!(
        err_hl.is_err(),
        "writer must refuse hard-link alias of input even when allow_overwrite=true"
    );

    // 3. StreamingVideoReader cancels mid-stream cleanly.
    let reader_cancel = Arc::new(AtomicBool::new(false));
    let mut reader = StreamingVideoReader::open_with_stream(
        &bins,
        &src,
        &geom,
        probe.video_stream_index,
        Some(Arc::clone(&reader_cancel)),
    )
    .expect("open cancellable reader");
    let (first_slice, n1) = reader
        .next_slice_rgb_u8(2)
        .expect("read first 2 frames")
        .expect("slice");
    assert_eq!(n1, 2);
    reader_cancel.store(true, std::sync::atomic::Ordering::SeqCst);
    let err_r = reader
        .next_slice_rgb_u8(3)
        .expect_err("cancelled reader must return MediaError::Cancelled");
    assert!(matches!(err_r, MediaError::Cancelled));

    // 4. StreamingVideoWriter::finish_cancellable aborts and deletes temp file if JobCancelState
    //    is cancelled before commit.
    let out_cancelled = tmp.path().join("never_committed.mp4");
    let mut writer = StreamingVideoWriter::open_cancellable(
        &bins,
        &src,
        &out_cancelled,
        &geom,
        &probe,
        false,
        None,
    )
    .expect("open cancellable writer");
    let tmp_path = writer.temp_path().to_path_buf();
    let frame_bytes = geom.padded_w * geom.target_h * 3;
    writer
        .write_frames_rgb24(&first_slice[..2 * frame_bytes], 2)
        .expect("write 2 frames");
    let dummy_3 = vec![0u8; 3 * frame_bytes];
    writer
        .write_frames_rgb24(&dummy_3, 3)
        .expect("write remaining 3 frames");
    let cancel_state = JobCancelState::new();
    assert!(cancel_state.request_cancel());
    let err_fin = writer
        .finish_cancellable(&cancel_state)
        .expect_err("cancelled JobCancelState must prevent commit");
    assert!(matches!(err_fin, MediaError::Cancelled));
    assert!(
        !tmp_path.exists(),
        "temp file must be unlinked when finish_cancellable is cancelled"
    );
    assert!(
        !out_cancelled.exists(),
        "final output must not exist when finish_cancellable is cancelled"
    );
}
