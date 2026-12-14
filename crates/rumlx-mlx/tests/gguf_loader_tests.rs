//! TDD integration & numerical verification suite for Phase 2 — Task 5:
//! - Pure-Rust zero-GPU GGUF v2/v3 split/VARIANT/mmproj metadata scanner (`rumlx-core::gguf_meta`)
//! - In-memory `tokenizers::Tokenizer` (`qwen35`/`qwen4`/`inkling2` BPE profiles)
//! - Exact 5-class tensor routing (`MdggPlanar`, `SmallQuantDequant`, `NativeFloat`,
//!   `RawEmbedRows`, `SsdStreamingRows`)
//! - `F_NOCACHE` <= 32 MiB streaming loader + GPU `gguf_repack.metal` (`MDGG0001`) lossless
//!   roundtrip across all 11 quantized/BF16 formats plus lossless 16-bit `MXFP8` expert detection.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use half::{bf16, f16};
use rumlx_core::gguf_meta::{GgmlType, GgufMetadataIndex, GgufTensorClass, classify_tensor};
use rumlx_mlx::gguf::{
    GgufArchive, GgufLoadedTensor, GgufQuantFormat, MAX_GGUF_STAGING_BYTES,
    dequantize_ggml_row_f32, dequantize_mdgg_linear_f32, repack_raw_rows_to_mdgg,
    try_encode_mxfp8_block,
};
use rumlx_mlx::{Dtype, init_embedded_mlx_runtime};

const FLASH_NEXT_GGUF_DIR: &str =
    "/Volumes/DFBBDISK/ai/local/models/Qwen3.8-Flash-Next-Uncensored-GGUF";

// ============================================================================
// Minimal GGUF v2/v3 Synthetic Writer for Deterministic Unit Tests
// ============================================================================

struct SynthKv {
    key: String,
    vtype: u32,
    payload: Vec<u8>,
}

struct SynthTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    data: Vec<u8>,
}

fn kv_str(key: &str, val: &str) -> SynthKv {
    let mut p = Vec::new();
    p.extend_from_slice(&(val.len() as u64).to_le_bytes());
    p.extend_from_slice(val.as_bytes());
    SynthKv {
        key: key.to_string(),
        vtype: 8,
        payload: p,
    }
}

fn kv_u32(key: &str, val: u32) -> SynthKv {
    SynthKv {
        key: key.to_string(),
        vtype: 4,
        payload: val.to_le_bytes().to_vec(),
    }
}

fn kv_u16(key: &str, val: u16) -> SynthKv {
    SynthKv {
        key: key.to_string(),
        vtype: 2,
        payload: val.to_le_bytes().to_vec(),
    }
}

fn kv_str_array(key: &str, vals: &[&str]) -> SynthKv {
    let mut p = Vec::new();
    p.extend_from_slice(&8u32.to_le_bytes());
    p.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for s in vals {
        p.extend_from_slice(&(s.len() as u64).to_le_bytes());
        p.extend_from_slice(s.as_bytes());
    }
    SynthKv {
        key: key.to_string(),
        vtype: 9,
        payload: p,
    }
}

fn kv_i32_array(key: &str, vals: &[i32]) -> SynthKv {
    let mut p = Vec::new();
    p.extend_from_slice(&5u32.to_le_bytes());
    p.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        p.extend_from_slice(&v.to_le_bytes());
    }
    SynthKv {
        key: key.to_string(),
        vtype: 9,
        payload: p,
    }
}

fn write_synthetic_gguf(
    path: &Path,
    version: u32,
    alignment: u64,
    kvs: &[SynthKv],
    tensors: &[SynthTensor],
) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&version.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

    for kv in kvs {
        buf.extend_from_slice(&(kv.key.len() as u64).to_le_bytes());
        buf.extend_from_slice(kv.key.as_bytes());
        buf.extend_from_slice(&kv.vtype.to_le_bytes());
        buf.extend_from_slice(&kv.payload);
    }

    let mut rel_offset = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        offsets.push(rel_offset);
        let len = t.data.len() as u64;
        rel_offset = (rel_offset + len).div_ceil(alignment) * alignment;
    }

    for (t, &off) in tensors.iter().zip(&offsets) {
        buf.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
        buf.extend_from_slice(t.name.as_bytes());
        buf.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&(t.ggml_type as u32).to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
    }

    let data_start = (buf.len() as u64).div_ceil(alignment) * alignment;
    buf.resize(data_start as usize, 0);

    for (t, &off) in tensors.iter().zip(&offsets) {
        let target = (data_start + off) as usize;
        if buf.len() < target {
            buf.resize(target, 0);
        }
        buf.extend_from_slice(&t.data);
    }

    let mut file = File::create(path).expect("create synthetic gguf");
    file.write_all(&buf).expect("write synthetic gguf");
}

// Deterministic xorshift64 PRNG for reproducible test fixtures.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_u8(&mut self) -> u8 {
        (self.next_u64() & 0xFF) as u8
    }
    fn next_f16_scale(&mut self) -> u16 {
        // Finite non-zero half scale in [-2.0, -0.02] U [0.02, 2.0]
        let sign = if (self.next_u64() & 1) == 0 { 1.0f32 } else { -1.0f32 };
        let mag = 0.02f32 + ((self.next_u64() % 1000) as f32) * 0.0015f32;
        f16::from_f32(sign * mag).to_bits()
    }
    fn next_pos_f16_scale(&mut self) -> u16 {
        let mag = 0.02f32 + ((self.next_u64() % 1000) as f32) * 0.0015f32;
        f16::from_f32(mag).to_bits()
    }
}

/// Generates deterministic, well-formed (finite scale, non-NaN) native GGML block bytes
/// for any of the 11 tested formats.
fn make_valid_ggml_bytes(ggml_type: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng(seed ^ 0x9E37_79B9_7F4A_7C15);
    let be = ggml_type.block_elements() as usize;
    let bb = ggml_type.block_bytes() as usize;
    assert_eq!(cols % be, 0);
    let blocks_per_row = cols / be;
    let total_blocks = rows * blocks_per_row;
    let mut out = vec![0u8; total_blocks * bb];

    for b in 0..total_blocks {
        let blk = &mut out[b * bb..(b + 1) * bb];
        for byte in blk.iter_mut() {
            *byte = rng.next_u8();
        }
        match ggml_type {
            GgmlType::Q4K | GgmlType::Q5K => {
                // d (f16) at 0..2, dmin (f16) at 2..4
                blk[0..2].copy_from_slice(&rng.next_pos_f16_scale().to_le_bytes());
                blk[2..4].copy_from_slice(&rng.next_pos_f16_scale().to_le_bytes());
            }
            GgmlType::Q6K => {
                // d (f16) at 208..210
                blk[208..210].copy_from_slice(&rng.next_f16_scale().to_le_bytes());
            }
            GgmlType::Q8_0 | GgmlType::IQ4NL | GgmlType::IQ3XXS | GgmlType::IQ3S | GgmlType::IQ2S => {
                // d (f16) at 0..2
                blk[0..2].copy_from_slice(&rng.next_f16_scale().to_le_bytes());
            }
            GgmlType::MXFP4 => {
                // e (E8M0) at 0: keep finite non-NaN exponent in [115..140]
                blk[0] = 115 + (rng.next_u8() % 26);
            }
            GgmlType::NVFP4 => {
                // block_nvfp4 (64 elems, 36 bytes): d[4] UE4M3 scales at 0..4, qs[32] at 4..36
                for sc in blk.iter_mut().take(4) {
                    // Valid positive E4M3 codes (0x01..=0x7E, avoiding 0x7F NaN)
                    *sc = 0x10 + (rng.next_u8() % 0x58);
                }
            }
            GgmlType::BF16 => {
                let v = (((rng.next_u64() % 2001) as f32) - 1000.0) * 0.01;
                blk[0..2].copy_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            GgmlType::F16 => {
                let v = (((rng.next_u64() % 2001) as f32) - 1000.0) * 0.01;
                blk[0..2].copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
            }
            GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::IQ4XS | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ1S | GgmlType::Q2_0 | GgmlType::PQ2_0 => {
                blk[0..2].copy_from_slice(&rng.next_f16_scale().to_le_bytes());
            }
            GgmlType::Q4_1 | GgmlType::Q5_1 => {
                blk[0..2].copy_from_slice(&rng.next_pos_f16_scale().to_le_bytes());
                blk[2..4].copy_from_slice(&rng.next_f16_scale().to_le_bytes());
            }
            GgmlType::Q2K => {
                blk[80..82].copy_from_slice(&rng.next_pos_f16_scale().to_le_bytes());
                blk[82..84].copy_from_slice(&rng.next_pos_f16_scale().to_le_bytes());
            }
            GgmlType::Q3K => {
                blk[108..110].copy_from_slice(&rng.next_f16_scale().to_le_bytes());
            }
            GgmlType::IQ1M => {
                // Embed finite half scale d into top nibbles of scales[0..4] (bytes 48..56).
                let d_bits = rng.next_pos_f16_scale();
                for w in 0..4 {
                    let mut u = u16::from_le_bytes([blk[48 + 2 * w], blk[48 + 2 * w + 1]]);
                    u = (u & 0x0FFF) | (((d_bits >> (4 * w)) & 0x0F) << 12);
                    blk[48 + 2 * w..48 + 2 * w + 2].copy_from_slice(&u.to_le_bytes());
                }
            }
            other => panic!("unexpected format in make_valid_ggml_bytes: {other:?}"),
        }
    }
    out
}

// ============================================================================
// Test 1: Split Real Flash-Next Headers, Tokenizer & 5-Class Routing (+ v2/VARIANT/skip)
// ============================================================================

#[test]
fn test_gguf_parse_split_real_flash_next_headers_tokenizer_and_5class_routing() {
    // Part A: Synthetic GGUF v2 + VARIANT/ subdir + mmproj ranking (bf16 > f16 > f32)
    //         + automatic skipping of `imatrix*.gguf` and `mtp-*.gguf`
    //         + synthetic `qwen4` and `inkling2` tokenizer profiles.
    let tmp = tempfile::tempdir().expect("tempdir");
    let variant_dir = tmp.path().join("IQ3_XXS");
    fs::create_dir_all(&variant_dir).expect("mkdir variant");

    // Decoy files that MUST be ignored:
    File::create(tmp.path().join("imatrix.gguf")).unwrap();
    File::create(tmp.path().join("imatrix-flash.gguf")).unwrap();
    File::create(tmp.path().join("mtp-draft-BF16.gguf")).unwrap();

    // Multiple mmproj precisions: bf16 MUST beat f16 and f32!
    let mmproj_tensor = SynthTensor {
        name: "v.patch_embd.weight".into(),
        dims: vec![16],
        ggml_type: GgmlType::F32,
        data: vec![0u8; 64],
    };
    write_synthetic_gguf(
        &tmp.path().join("mmproj-model-f32.gguf"),
        3,
        32,
        &[kv_str("general.architecture", "clip")],
        &[mmproj_tensor],
    );
    let mmproj_bf16_tensor = SynthTensor {
        name: "v.patch_embd.weight".into(),
        dims: vec![16],
        ggml_type: GgmlType::BF16,
        data: vec![0u8; 32],
    };
    write_synthetic_gguf(
        &tmp.path().join("mmproj-model-bf16.gguf"),
        2,
        32,
        &[kv_str("general.architecture", "clip")],
        &[mmproj_bf16_tensor],
    );

    // Build synthetic 2-shard split inside VARIANT/ (GGUF v2!) with inkling2 profile:
    let base_tokens: Vec<&str> = vec![
        "h", "e", "l", "o", "Ġ", "w", "r", "d", "he", "ll", "lo", "hell", "hello", "Ġw",
        "Ġwo", "Ġwor", "Ġworl", "Ġworld", "<|endoftext|>", "<|im_start|>", "<|im_end|>",
    ];
    let base_types: Vec<i32> = vec![
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3,
    ];
    let base_merges: Vec<&str> = vec![
        "h e", "l l", "l o", "he ll", "hell o", "Ġ w", "Ġw o", "Ġwo r", "Ġwor l", "Ġworl d",
    ];

    let shard1_kvs = vec![
        kv_str("general.architecture", "inkling2"),
        kv_u16("split.no", 0),
        kv_u16("split.count", 2),
        kv_u32("split.tensors.count", 2),
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_str("tokenizer.ggml.pre", "inkling2"),
        kv_str_array("tokenizer.ggml.tokens", &base_tokens),
        kv_i32_array("tokenizer.ggml.token_type", &base_types),
        kv_str_array("tokenizer.ggml.merges", &base_merges),
    ];
    let shard2_kvs = vec![
        kv_u16("split.no", 1),
        kv_u16("split.count", 2),
        kv_u32("split.tensors.count", 2),
    ];
    write_synthetic_gguf(
        &variant_dir.join("Demo-IQ3_XXS-00001-of-00002.gguf"),
        2,
        32,
        &shard1_kvs,
        &[SynthTensor {
            name: "blk.0.attn_norm.weight".into(),
            dims: vec![64],
            ggml_type: GgmlType::F32,
            data: vec![0u8; 256],
        }],
    );
    write_synthetic_gguf(
        &variant_dir.join("Demo-IQ3_XXS-00002-of-00002.gguf"),
        2,
        32,
        &shard2_kvs,
        &[SynthTensor {
            name: "blk.0.attn_q.weight".into(),
            dims: vec![64, 64],
            ggml_type: GgmlType::Q8_0,
            data: vec![0u8; 64 * 2 * 34],
        }],
    );

    let synth_idx = GgufMetadataIndex::open_dir_or_file(tmp.path())
        .expect("open synthetic VARIANT/ split GGUF v2 dir");
    assert_eq!(synth_idx.version, 2);
    assert_eq!(synth_idx.shards.len(), 2);
    assert_eq!(synth_idx.tensors.len(), 2);
    assert_eq!(
        synth_idx
            .mmproj
            .as_ref()
            .expect("paired mmproj")
            .path
            .file_name()
            .unwrap(),
        "mmproj-model-bf16.gguf",
        "bf16 mmproj must rank above f32"
    );
    let synth_arch = GgufArchive::open(tmp.path()).expect("open synthetic archive");
    let inkling_tok = synth_arch
        .build_tokenizer()
        .expect("build inkling2 tokenizer in memory");
    let enc = inkling_tok.encode("hello world", false).expect("encode");
    let dec = inkling_tok.decode(enc.get_ids(), false).expect("decode");
    assert_eq!(dec, "hello world");

    // Also test synthetic `qwen4` tokenizer profile:
    let qwen4_path = tmp.path().join("qwen4_profile.gguf");
    let qwen4_kvs = vec![
        kv_str("general.architecture", "qwen4exp"),
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_str("tokenizer.ggml.pre", "qwen4"),
        kv_str_array("tokenizer.ggml.tokens", &base_tokens),
        kv_i32_array("tokenizer.ggml.token_type", &base_types),
        kv_str_array("tokenizer.ggml.merges", &base_merges),
    ];
    write_synthetic_gguf(&qwen4_path, 3, 32, &qwen4_kvs, &[]);
    let qwen4_arch = GgufArchive::open(&qwen4_path).expect("open qwen4 profile");
    let qwen4_tok = qwen4_arch
        .build_tokenizer()
        .expect("build qwen4 tokenizer in memory");
    let enc4 = qwen4_tok.encode("hello world", false).expect("encode qwen4");
    assert_eq!(qwen4_tok.decode(enc4.get_ids(), false).unwrap(), "hello world");

    // Part B: Real Flash-Next split GGUF directory (read-only header + tokenizer + 5-class routing).
    let real_dir = Path::new(FLASH_NEXT_GGUF_DIR);
    assert!(
        real_dir.is_dir(),
        "real Flash-Next GGUF fixture missing at {}",
        real_dir.display()
    );

    let t0 = Instant::now();
    let idx = GgufMetadataIndex::open_dir_or_file(real_dir)
        .expect("open real Qwen3.8-Flash-Next-Uncensored-GGUF");
    let scan_ms = t0.elapsed().as_millis();
    assert!(
        scan_ms < 2000,
        "header scan with fast-skip of 250K vocab should be fast, took {scan_ms} ms"
    );

    assert_eq!(idx.version, 3);
    assert_eq!(idx.shards.len(), 2, "expected 2 split shards");
    assert_eq!(idx.tensors.len(), 1224, "expected 1,224 main tensors");

    let mmproj = idx.mmproj.as_ref().expect("expected paired mmproj");
    assert_eq!(mmproj.tensors.len(), 334, "expected 334 mmproj tensors");

    // Assert exact 11 distinct GGML types in main tensors.
    let main_types: BTreeSet<GgmlType> = idx.tensors.iter().map(|t| t.ggml_type).collect();
    assert_eq!(
        main_types.len(),
        11,
        "expected exactly 11 GGML tensor types, got: {main_types:?}"
    );
    for expected in [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::BF16,
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::IQ3XXS,
        GgmlType::IQ4NL,
        GgmlType::IQ3S,
        GgmlType::IQ2S,
    ] {
        assert!(
            main_types.contains(&expected),
            "missing expected GGML type {expected:?}"
        );
    }

    // Assert critical Qwen4Exp PLE / EOS KV metadata.
    assert_eq!(idx.architecture(), Some("qwen4exp"));
    assert_eq!(idx.get_u64("qwen4exp.ple.eos_token_id"), Some(248_044));
    assert_eq!(idx.get_u64("tokenizer.ggml.eos_token_id"), Some(248_046));
    assert_eq!(idx.get_u64_array("qwen4exp.ple.layers"), Some(vec![1]));
    assert_eq!(idx.vocab_size(), Some(248_320));

    // Assert exact 5-class routing across real Flash-Next tensors.
    let ple = idx
        .tensor("per_layer_token_embd.weight")
        .expect("per_layer_token_embd.weight");
    assert_eq!(classify_tensor(ple), GgufTensorClass::SsdStreamingRows);
    assert_eq!(ple.ggml_type, GgmlType::IQ4NL);
    assert_eq!(ple.dims, vec![160, 320_001_536]);
    assert_eq!(ple.row_bytes, 90);
    assert_eq!(ple.byte_len, 28_800_138_240);

    let tok_embd = idx.tensor("token_embd.weight").expect("token_embd.weight");
    assert_eq!(classify_tensor(tok_embd), GgufTensorClass::RawEmbedRows);
    assert_eq!(tok_embd.ggml_type, GgmlType::IQ3S);

    for name in [
        "blk.0.hc_attn_inject.weight",
        "blk.0.hc_ffn_inject.weight",
        "blk.0.ssm_alpha.weight",
        "blk.0.ssm_beta.weight",
    ] {
        let t = idx.tensor(name).unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(
            classify_tensor(t),
            GgufTensorClass::SmallQuantDequant,
            "{name} (dims={:?}, type={:?}) must route to SmallQuantDequant",
            t.dims,
            t.ggml_type
        );
    }

    for name in [
        "blk.0.ffn_gate_inp.weight",
        "blk.0.ffn_gate_inp_shexp.weight",
        "blk.3.indexer.q_proj.weight",
        "blk.3.indexer.k_proj.weight",
        "blk.0.hc_attn_norm.weight",
    ] {
        let t = idx.tensor(name).unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(
            classify_tensor(t),
            GgufTensorClass::NativeFloat,
            "{name} must route to NativeFloat"
        );
    }

    for name in [
        "blk.0.attn_qkv.weight",
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_down_exps.weight",
        "output.weight",
    ] {
        let t = idx.tensor(name).unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(
            classify_tensor(t),
            GgufTensorClass::MdggPlanar,
            "{name} must route to MdggPlanar"
        );
    }

    // Verify in-memory Tokenizer construction & 100% Chinese/English roundtrip accuracy.
    let archive = GgufArchive::open(real_dir).expect("open GgufArchive on real Flash-Next");
    let tokenizer = archive
        .build_tokenizer()
        .expect("build qwen35 BPE tokenizer from Flash-Next GGUF");

    let samples = [
        "Hello, world! Rust + Metal 4 NAX on Apple M5 Max: 1234567890.",
        "你好，世界！纯 Rust 原生 GGUF 流式加载与 MDGG0001 重排测试。",
        "Mixed 中英文 + JSON {\"key\": [1, 2.5, true]} + newline\n\tindented code();",
        "Special punctuation & symbols: —…「」『』@#%^&*()_+-=[]{}|;':\",./<>?",
    ];
    for text in samples {
        let encoding = tokenizer
            .encode(text, false)
            .unwrap_or_else(|e| panic!("encode failed for {text:?}: {e}"));
        assert!(!encoding.get_ids().is_empty());
        let decoded = tokenizer
            .decode(encoding.get_ids(), false)
            .unwrap_or_else(|e| panic!("decode failed for {text:?}: {e}"));
        assert_eq!(decoded, text, "100% exact roundtrip failed for {text:?}");
    }

    // Verify control & user-defined special token IDs match Flash-Next KV exact IDs.
    assert_eq!(
        tokenizer.encode("<|endoftext|>", true).unwrap().get_ids(),
        &[248_044]
    );
    assert_eq!(
        tokenizer.encode("<|im_start|>", true).unwrap().get_ids(),
        &[248_045]
    );
    assert_eq!(
        tokenizer.encode("<|im_end|>", true).unwrap().get_ids(),
        &[248_046]
    );
    assert_eq!(
        tokenizer.encode("<think>", true).unwrap().get_ids(),
        &[248_068]
    );

    // Verify SsdStreamingRows opens without loading 26.822 GiB into RAM and can pread row 0.
    let ple_handle = archive
        .open_ssd_streaming_rows("per_layer_token_embd.weight")
        .expect("open SSD handle for PLE");
    assert_eq!(ple_handle.byte_len, 28_800_138_240);
    assert_eq!(ple_handle.row_bytes, 90);
    let row0 = ple_handle
        .dequantize_row_f32(0)
        .expect("pread & dequantize PLE row 0");
    assert_eq!(row0.len(), 160);
    assert!(row0.iter().all(|v| v.is_finite()));

    // Live read-only spot-check of real tensors across shard 0, shard 1, and mmproj!
    init_embedded_mlx_runtime(None, None).expect("init MLX runtime");
    // Shard 0 SmallQuantDequant (N=4 Q6_K)
    let hc_inj = archive
        .load_small_quant_dequant("blk.0.hc_attn_inject.weight", Dtype::Float32)
        .expect("load real blk.0.hc_attn_inject.weight");
    assert_eq!(hc_inj.shape(), vec![4, 10240]);
    assert!(hc_inj.to_vec_f32().unwrap().iter().all(|v| v.is_finite()));

    // Shard 1 SmallQuantDequant (N=48 IQ3_XXS)
    let ssm_alpha = archive
        .load_small_quant_dequant("blk.14.ssm_alpha.weight", Dtype::BFloat16)
        .expect("load real shard-1 blk.14.ssm_alpha.weight");
    assert_eq!(ssm_alpha.shape(), vec![48, 2560]);

    // Shard 0 MdggPlanar GPU repack (Q6_K [10240, 320])
    let (hc_down, hc_stats) = archive
        .load_mdgg_linear_with_stats("blk.0.hc_attn_down.weight")
        .expect("GPU repack real blk.0.hc_attn_down.weight");
    assert_eq!(hc_down.fmt, GgufQuantFormat::Q6K);
    assert_eq!(hc_down.in_features, 10240);
    assert_eq!(hc_down.out_features, 320);
    assert!(hc_stats.peak_total_bytes <= MAX_GGUF_STAGING_BYTES);

    // Paired mmproj BF16/F32 weight
    let mm_bias = archive
        .load_mmproj_tensor("v.blk.0.ffn_up.bias")
        .expect("load real mmproj tensor");
    assert_eq!(mm_bias.shape(), vec![4304]);
    assert!(mm_bias.to_vec_f32().unwrap().iter().all(|v| v.is_finite()));
}

// ============================================================================
// Test 2: All 11 Quant Formats GPU MDGG0001 Repack Roundtrip + <= 32 MiB Staging
// ============================================================================

#[test]
fn test_gguf_repack_all_11_quant_formats_lossless_roundtrip() {
    init_embedded_mlx_runtime(None, None).expect("init MLX runtime");

    let formats: &[(GgmlType, GgufQuantFormat, usize, usize)] = &[
        // Core 11 formats required by Task 5
        (GgmlType::IQ3XXS, GgufQuantFormat::Iq3Xxs, 128, 256),
        (GgmlType::IQ4NL, GgufQuantFormat::Iq4Nl, 128, 256),
        (GgmlType::IQ2S, GgufQuantFormat::Iq2S, 128, 256),
        (GgmlType::IQ3S, GgufQuantFormat::Iq3S, 128, 256),
        (GgmlType::Q4K, GgufQuantFormat::Q4K, 128, 256),
        (GgmlType::Q5K, GgufQuantFormat::Q5K, 128, 256),
        (GgmlType::Q6K, GgufQuantFormat::Q6K, 128, 256),
        (GgmlType::Q8_0, GgufQuantFormat::Q8_0, 128, 256),
        (GgmlType::MXFP4, GgufQuantFormat::Mxfp4, 128, 256),
        (GgmlType::NVFP4, GgufQuantFormat::Nvfp4, 128, 256),
        (GgmlType::BF16, GgufQuantFormat::Bf16, 128, 256),
        // Extended GGML formats & 64-element variants
        (GgmlType::IQ4XS, GgufQuantFormat::Iq4Xs, 64, 256),
        (GgmlType::Q2K, GgufQuantFormat::Q2K, 64, 256),
        (GgmlType::Q3K, GgufQuantFormat::Q3K, 64, 256),
        (GgmlType::Q4_0, GgufQuantFormat::Q4_0, 64, 256),
        (GgmlType::Q4_1, GgufQuantFormat::Q4_1, 64, 256),
        (GgmlType::Q5_0, GgufQuantFormat::Q5_0, 64, 256),
        (GgmlType::Q5_1, GgufQuantFormat::Q5_1, 64, 256),
        (GgmlType::IQ2XXS, GgufQuantFormat::Iq2Xxs, 64, 256),
        (GgmlType::IQ2XS, GgufQuantFormat::Iq2Xs, 64, 256),
        (GgmlType::IQ1S, GgufQuantFormat::Iq1S, 64, 256),
        (GgmlType::IQ1M, GgufQuantFormat::Iq1M, 64, 256),
        (GgmlType::F16, GgufQuantFormat::F16, 64, 256),
        (GgmlType::Q2_0, GgufQuantFormat::Q2_0, 64, 256),
        (GgmlType::PQ2_0, GgufQuantFormat::Pq2_0, 64, 256),
        (GgmlType::NVFP4, GgufQuantFormat::Nvfp464, 64, 192),
        (GgmlType::BF16, GgufQuantFormat::Bf1664, 64, 192),
    ];

    for (idx, &(ggml_type, expected_fmt, rows, cols)) in formats.iter().enumerate() {
        let raw = make_valid_ggml_bytes(ggml_type, rows, cols, 0x1000 + idx as u64);
        let row_bytes = raw.len() / rows;

        // Pure-Rust reference GGML dequantization directly from native blocks.
        let mut ref_vals = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dequantize_ggml_row_f32(
                ggml_type,
                &raw[r * row_bytes..(r + 1) * row_bytes],
                cols,
                &mut ref_vals[r * cols..(r + 1) * cols],
            )
            .unwrap_or_else(|e| panic!("ref dequant failed for {ggml_type:?}: {e}"));
        }

        // GPU `gguf_repack.metal` -> MDGG0001 planar `GgufLinear`.
        let (linear, stats) =
            repack_raw_rows_to_mdgg(&raw, ggml_type, cols, rows, MAX_GGUF_STAGING_BYTES)
                .unwrap_or_else(|e| panic!("GPU repack failed for {ggml_type:?}: {e}"));
        assert_eq!(linear.fmt, expected_fmt);
        assert_eq!(linear.in_features, cols);
        assert_eq!(linear.out_features, rows);
        assert!(
            stats.peak_total_bytes <= MAX_GGUF_STAGING_BYTES,
            "{ggml_type:?} staging peak {} exceeded 32 MiB",
            stats.peak_total_bytes
        );

        // Unpack MDGG0001 planes back to F32 and compare element-by-element.
        let unpacked = dequantize_mdgg_linear_f32(&linear)
            .unwrap_or_else(|e| panic!("MDGG unpack failed for {ggml_type:?}: {e}"));
        assert_eq!(unpacked.len(), ref_vals.len());

        let mut max_abs_diff = 0.0f32;
        for (i, (&a, &b)) in ref_vals.iter().zip(unpacked.iter()).enumerate() {
            assert!(
                a.is_finite() && b.is_finite(),
                "{ggml_type:?} non-finite at {i}: ref={a} unpacked={b}"
            );
            let diff = (a - b).abs();
            if diff > max_abs_diff {
                max_abs_diff = diff;
            }
            let tol = 1e-6f32 * a.abs().max(1.0);
            assert!(
                diff <= tol,
                "{ggml_type:?} mismatch at elem {i} (row {}, col {}): ref={a} (0x{:08x}), unpacked={b} (0x{:08x}), diff={diff}",
                i / cols,
                i % cols,
                a.to_bits(),
                b.to_bits()
            );
        }
        assert!(
            max_abs_diff <= 1e-5,
            "{ggml_type:?} max_abs_diff={max_abs_diff} too large"
        );
    }

    // Verify 16-bit lossless MXFP8 expert auto-detection & repack roundtrip.
    let tmp = tempfile::tempdir().expect("tempdir");
    let mxfp8_gguf = tmp.path().join("mxfp8_experts.gguf");
    let e_count = 2usize;
    let n_rows = 64usize;
    let k_cols = 64usize;
    let mut bf16_exact_bytes = Vec::with_capacity(e_count * n_rows * k_cols * 2);
    let mut ref_mxfp8_vals = Vec::with_capacity(e_count * n_rows * k_cols);
    // Construct BF16 values that are exact powers-of-two / E4M3 multiples per 32-block.
    for e in 0..e_count {
        for r in 0..n_rows {
            for b in 0..(k_cols / 32) {
                let scale = if (e + r + b) % 2 == 0 { 0.25f32 } else { 1.0f32 };
                let mut block_vals = [0.0f32; 32];
                for (j, slot) in block_vals.iter_mut().enumerate() {
                    let sign = if (j & 1) == 0 { 1.0f32 } else { -1.0f32 };
                    let m = ((j % 7) as f32) * 0.25f32;
                    let v = bf16::from_f32(sign * scale * (1.0 + m)).to_f32();
                    *slot = v;
                    bf16_exact_bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                    ref_mxfp8_vals.push(v);
                }
                let mut enc_blk = [0u8; 33];
                assert!(try_encode_mxfp8_block(&block_vals, &mut enc_blk));
            }
        }
    }
    write_synthetic_gguf(
        &mxfp8_gguf,
        3,
        32,
        &[kv_str("general.architecture", "inkling2")],
        &[SynthTensor {
            name: "blk.0.ffn_gate_exps.weight".into(),
            dims: vec![k_cols as u64, n_rows as u64, e_count as u64],
            ggml_type: GgmlType::BF16,
            data: bf16_exact_bytes,
        }],
    );
    let mxfp8_arch = GgufArchive::open(&mxfp8_gguf).expect("open mxfp8 gguf");
    match mxfp8_arch
        .load_tensor("blk.0.ffn_gate_exps.weight")
        .expect("load 16-bit mxfp8 experts")
    {
        GgufLoadedTensor::MdggExperts(experts) => {
            assert_eq!(
                experts.fmt,
                GgufQuantFormat::Mxfp8,
                "lossless 16-bit experts must auto-convert to MXFP8"
            );
            assert_eq!(experts.num_experts, e_count);
            for e in 0..e_count {
                let lin = experts.expert_linear(e).expect("expert slice");
                let got = dequantize_mdgg_linear_f32(&lin).expect("dequant mxfp8 expert");
                let expected = &ref_mxfp8_vals[e * n_rows * k_cols..(e + 1) * n_rows * k_cols];
                assert_eq!(got, expected, "MXFP8 expert {e} must be bit-exact lossless");
            }
        }
        other => panic!("expected MdggExperts, got {other:?}"),
    }

    // Verify F_NOCACHE streaming chunked repack enforces peak total staging <= 32 MiB
    // on a > 32 MiB tensor (~40 MiB BF16 [4096, 5120] streamed from disk!).
    let big_gguf = tmp.path().join("big_stream.gguf");
    let big_rows = 4096usize;
    let big_cols = 5120usize; // 4096 * 5120 * 2 = 41,943,040 B = 40 MiB (> 32 MiB!)
    let mut big_bytes = vec![0u8; big_rows * big_cols * 2];
    for r in 0..big_rows {
        let base_val = ((r % 127) as f32 - 63.0) * 0.125;
        let bits = bf16::from_f32(base_val).to_bits().to_le_bytes();
        let row_off = r * big_cols * 2;
        // Fill first and last columns of every row distinctly to catch chunk boundary bugs
        big_bytes[row_off..row_off + 2].copy_from_slice(&bits);
        let tail_bits = bf16::from_f32(-base_val).to_bits().to_le_bytes();
        big_bytes[row_off + (big_cols - 1) * 2..row_off + big_cols * 2]
            .copy_from_slice(&tail_bits);
    }
    write_synthetic_gguf(
        &big_gguf,
        3,
        32,
        &[kv_str("general.architecture", "qwen4exp")],
        &[SynthTensor {
            name: "blk.0.big_proj.weight".into(),
            dims: vec![big_cols as u64, big_rows as u64],
            ggml_type: GgmlType::BF16,
            data: big_bytes,
        }],
    );
    let big_arch = GgufArchive::open(&big_gguf).expect("open big gguf");
    let (big_lin, big_stats) = big_arch
        .load_mdgg_linear_with_stats("blk.0.big_proj.weight")
        .expect("stream-repack 40 MiB tensor");
    assert_eq!(big_lin.fmt, GgufQuantFormat::Bf16);
    assert!(
        big_stats.chunks_processed >= 2,
        "40 MiB tensor must stream across >= 2 chunks, got {}",
        big_stats.chunks_processed
    );
    assert!(
        big_stats.peak_total_bytes <= MAX_GGUF_STAGING_BYTES,
        "measured staging peak {} bytes exceeded 32 MiB ({} bytes)",
        big_stats.peak_total_bytes,
        MAX_GGUF_STAGING_BYTES
    );
    // Spot-check unpacked values across chunk boundaries (row 0, middle chunk boundary, last row).
    let big_unpacked = dequantize_mdgg_linear_f32(&big_lin).expect("unpack 40 MiB BF16 MDGG");
    for r in [0usize, 63, 64, 1536, 2048, 4095] {
        let expected = bf16::from_f32(((r % 127) as f32 - 63.0) * 0.125).to_f32();
        assert_eq!(big_unpacked[r * big_cols], expected, "chunk boundary row {r} col 0 mismatch");
        assert_eq!(
            big_unpacked[r * big_cols + big_cols - 1],
            -expected,
            "chunk boundary row {r} col last mismatch"
        );
    }

    // Verify non-MXFP8 16-bit 3D experts stay BF16_64 cleanly (no false-positive MXFP8 conversion).
    let non_mxfp8_gguf = tmp.path().join("non_mxfp8_experts.gguf");
    let mut non_mxfp8_bytes = Vec::with_capacity(e_count * n_rows * k_cols * 2);
    for i in 0..(e_count * n_rows * k_cols) {
        // Fine BF16 mantissa (7 bits) with wide dynamic range inside one 32-block -> not exact E4M3.
        let v = if i % 32 == 0 {
            100.0f32
        } else {
            1.0 + ((i % 31) as f32) * (1.0 / 128.0)
        };
        non_mxfp8_bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    write_synthetic_gguf(
        &non_mxfp8_gguf,
        3,
        32,
        &[kv_str("general.architecture", "inkling2")],
        &[SynthTensor {
            name: "blk.0.ffn_up_exps.weight".into(),
            dims: vec![k_cols as u64, n_rows as u64, e_count as u64],
            ggml_type: GgmlType::BF16,
            data: non_mxfp8_bytes,
        }],
    );
    let non_mxfp8_arch = GgufArchive::open(&non_mxfp8_gguf).expect("open non-mxfp8 gguf");
    match non_mxfp8_arch
        .load_tensor("blk.0.ffn_up_exps.weight")
        .expect("load non-mxfp8 16-bit experts")
    {
        GgufLoadedTensor::MdggExperts(experts) => {
            assert_eq!(
                experts.fmt,
                GgufQuantFormat::Bf1664,
                "non-exact 16-bit experts must remain BF16_64"
            );
        }
        other => panic!("expected MdggExperts, got {other:?}"),
    }

    // Also verify SmallQuantDequant on a synthetic N=4 Q6_K tensor loads cleanly to BF16/F32.
    let small_gguf = tmp.path().join("small_quant.gguf");
    let small_raw = make_valid_ggml_bytes(GgmlType::Q6K, 4, 256, 0xBEEF);
    write_synthetic_gguf(
        &small_gguf,
        3,
        32,
        &[kv_str("general.architecture", "qwen4exp")],
        &[SynthTensor {
            name: "blk.0.hc_attn_inject.weight".into(),
            dims: vec![256, 4],
            ggml_type: GgmlType::Q6K,
            data: small_raw.clone(),
        }],
    );
    let small_arch = GgufArchive::open(&small_gguf).expect("open small quant gguf");
    let deq_arr = small_arch
        .load_small_quant_dequant("blk.0.hc_attn_inject.weight", Dtype::Float32)
        .expect("load SmallQuantDequant");
    assert_eq!(deq_arr.shape(), vec![4, 256]);
    let got_small = deq_arr.to_vec_f32().expect("read small f32");
    let mut ref_small = vec![0.0f32; 4 * 256];
    for r in 0..4 {
        dequantize_ggml_row_f32(GgmlType::Q6K, &small_raw[r * 210..(r + 1) * 210], 256, &mut ref_small[r * 256..(r + 1) * 256]).unwrap();
    }
    assert_eq!(got_small, ref_small);
}

// ============================================================================
// Test 3 (Task 6 TDD): Real-Time GGUF Metal 3.2 & Metal 4.0 NAX Kernels,
// MoE 512E/10A SwitchLinear::Gguf, Native Row Embedding Gather & NAX Fallback
// ============================================================================

/// Generates deterministic, well-conditioned GGML block bytes whose dequantized
/// weights stay within realistic neural-network magnitudes (no FP16 overflow).
fn make_gemm_ggml_bytes(ggml_type: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng(seed ^ 0xD1B5_4A32_D192_ED03);
    let be = ggml_type.block_elements() as usize;
    let bb = ggml_type.block_bytes() as usize;
    assert_eq!(cols % be, 0);
    let blocks_per_row = cols / be;
    let total_blocks = rows * blocks_per_row;
    let mut out = vec![0u8; total_blocks * bb];

    let next_small_f16 = |r: &mut Rng, max_mag: f32, signed: bool| -> u16 {
        let sign = if signed && (r.next_u64() & 1) == 1 {
            -1.0f32
        } else {
            1.0f32
        };
        let mag = 0.001f32 + ((r.next_u64() % 1000) as f32) * (max_mag / 1000.0f32);
        f16::from_f32(sign * mag).to_bits()
    };

    for b in 0..total_blocks {
        let blk = &mut out[b * bb..(b + 1) * bb];
        for byte in blk.iter_mut() {
            *byte = rng.next_u8();
        }
        match ggml_type {
            GgmlType::Q4K | GgmlType::Q5K => {
                blk[0..2].copy_from_slice(&next_small_f16(&mut rng, 0.02, false).to_le_bytes());
                blk[2..4].copy_from_slice(&next_small_f16(&mut rng, 0.02, false).to_le_bytes());
            }
            GgmlType::Q6K => {
                blk[208..210].copy_from_slice(&next_small_f16(&mut rng, 0.01, true).to_le_bytes());
            }
            GgmlType::Q8_0 => {
                blk[0..2].copy_from_slice(&next_small_f16(&mut rng, 0.03, true).to_le_bytes());
            }
            GgmlType::IQ4NL => {
                blk[0..2].copy_from_slice(&next_small_f16(&mut rng, 0.03, true).to_le_bytes());
            }
            GgmlType::IQ3S => {
                blk[0..2].copy_from_slice(&next_small_f16(&mut rng, 0.015, true).to_le_bytes());
            }
            GgmlType::IQ3XXS | GgmlType::IQ2S => {
                blk[0..2].copy_from_slice(&next_small_f16(&mut rng, 0.04, true).to_le_bytes());
            }
            GgmlType::MXFP4 => {
                // E8M0 exponent in [118..=129] -> scale in [2^-10, 2^1]
                blk[0] = 118 + (rng.next_u8() % 12);
            }
            GgmlType::NVFP4 => {
                // block_nvfp4 (64 elems, 36B): 4 positive E4M3 scales in [0.0625, 4.0]
                for sc in blk.iter_mut().take(4) {
                    *sc = 0x18 + (rng.next_u8() % 0x30);
                }
            }
            GgmlType::BF16 => {
                let v = (((rng.next_u64() % 2001) as f32) - 1000.0) * 0.002;
                blk[0..2].copy_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            other => {
                let fallback = make_valid_ggml_bytes(other, 1, be, seed ^ (b as u64));
                blk.copy_from_slice(&fallback);
            }
        }
    }
    out
}

fn ref_gemm_bf16_f32(x_bf16: &[f32], w_f32: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f64;
            for j in 0..k {
                acc += f64::from(x_bf16[r * k + j]) * f64::from(w_f32[c * k + j]);
            }
            out[r * n + c] = acc as f32;
        }
    }
    out
}

fn relative_l2_err(got: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(got.len(), expected.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        assert!(g.is_finite(), "non-finite GPU output {g} (expected {e})");
        let d = f64::from(g) - f64::from(e);
        num += d * d;
        den += f64::from(e) * f64::from(e);
    }
    (num.sqrt() / den.sqrt().max(1e-6)) as f32
}

#[test]
fn test_gguf_realtime_kernels_match_dequant_reference_across_m_and_nax_fallback() {
    use rumlx_mlx::gguf::{GgufEmbedding, GgufRawEmbedTable};
    use rumlx_mlx::nn::{GgufSwitchLinear, MaybeQuantizedEmbedding, MaybeQuantizedLinear, SwitchLinear};
    use rumlx_mlx::{
        GgufKernelKind, MlxArray, gguf_kernel_dispatch_count, gguf_kernel_last_dispatched,
        has_metal4_nax, reset_gguf_kernel_dispatch_stats,
    };

    init_embedded_mlx_runtime(None, None).expect("init embedded MLX runtime");
    let nax_enabled = has_metal4_nax();

    // ------------------------------------------------------------------------
    // Part A: MaybeQuantizedLinear::Gguf across all 11 formats & M in {1,2,3,4,8,64}
    // ------------------------------------------------------------------------
    let formats = [
        GgmlType::IQ3XXS,
        GgmlType::IQ4NL,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Q8_0,
        GgmlType::IQ2S,
        GgmlType::IQ3S,
        GgmlType::BF16,
        GgmlType::MXFP4,
        GgmlType::NVFP4,
    ];
    let n_out = 128usize;
    let k_in = 256usize;
    let m_values = [1usize, 2, 3, 4, 8, 64];

    for (fmt_idx, &ggml_type) in formats.iter().enumerate() {
        let raw = make_gemm_ggml_bytes(ggml_type, n_out, k_in, 0xA11C_E000 + fmt_idx as u64);
        let row_bytes = (k_in / ggml_type.block_elements() as usize) * ggml_type.block_bytes() as usize;
        let mut w_ref = vec![0.0f32; n_out * k_in];
        for r in 0..n_out {
            dequantize_ggml_row_f32(
                ggml_type,
                &raw[r * row_bytes..(r + 1) * row_bytes],
                k_in,
                &mut w_ref[r * k_in..(r + 1) * k_in],
            )
            .unwrap();
        }
        let (gguf_lin, _stats) = repack_raw_rows_to_mdgg(
            &raw,
            ggml_type,
            k_in,
            n_out,
            MAX_GGUF_STAGING_BYTES,
        )
        .expect("repack MDGG");
        let is_int8_whitelisted = gguf_lin.fmt.is_int8_prefill_whitelisted();
        let lin = MaybeQuantizedLinear::Gguf(gguf_lin);
        lin.eval_weights().expect("eval GGUF weights");
        assert_eq!(lin.in_features(), k_in as i32);
        assert_eq!(lin.out_features(), n_out as i32);
        assert_eq!(lin.activation_dtype(), Dtype::BFloat16);

        let mut eval_arrs = Vec::new();
        lin.collect_eval_arrays(&mut eval_arrs);
        assert!(eval_arrs.len() >= 2);

        let mut rng = Rng(0x1234_5678 + fmt_idx as u64);
        for &m in &m_values {
            let mut x_f32 = Vec::with_capacity(m * k_in);
            let mut x_bf16_rounded = Vec::with_capacity(m * k_in);
            for _ in 0..(m * k_in) {
                let v = (((rng.next_u64() % 2001) as f32) - 1000.0) * 0.0015;
                let bv = bf16::from_f32(v).to_f32();
                x_f32.push(v);
                x_bf16_rounded.push(bv);
            }
            let x = MlxArray::from_slice_f32(&x_f32, &[m as i32, k_in as i32])
                .unwrap()
                .astype(Dtype::BFloat16)
                .unwrap();
            x.eval().unwrap();

            reset_gguf_kernel_dispatch_stats();
            let y = lin.forward(&x).expect("MaybeQuantizedLinear::Gguf forward");
            y.eval().unwrap();
            assert_eq!(y.shape(), vec![m as i32, n_out as i32]);
            assert_eq!(y.dtype(), Dtype::BFloat16);

            // Hard-assert exact kernel dispatch routing + INT8 Prefill whitelist!
            let expected_kind = if m <= 2 {
                GgufKernelKind::Column
            } else if nax_enabled && m >= 4 {
                if m >= 32 && is_int8_whitelisted {
                    GgufKernelKind::StagedNaxInt8
                } else {
                    GgufKernelKind::StagedNax
                }
            } else {
                GgufKernelKind::SgMatrix
            };
            assert_eq!(
                gguf_kernel_last_dispatched(),
                Some(expected_kind),
                "format={} M={m} nax={nax_enabled} expected {:?}, got {:?}",
                ggml_type.name(),
                expected_kind,
                gguf_kernel_last_dispatched()
            );
            assert_eq!(gguf_kernel_dispatch_count(expected_kind), 1);
            if !is_int8_whitelisted {
                assert_eq!(
                    gguf_kernel_dispatch_count(GgufKernelKind::StagedNaxInt8),
                    0,
                    "non-whitelisted format {} MUST NEVER enter INT8 Prefill!",
                    ggml_type.name()
                );
            }

            let got = y.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
            let expected = ref_gemm_bf16_f32(&x_bf16_rounded, &w_ref, m, n_out, k_in);
            let rel = relative_l2_err(&got, &expected);
            assert!(
                rel < 1.5e-2,
                "format={} M={m} nax={nax_enabled} kind={:?}: relative L2 error {rel:.5} >= 1.5e-2",
                ggml_type.name(),
                expected_kind
            );
        }
    }

    // ------------------------------------------------------------------------
    // Part B: SwitchLinear::Gguf MoE 512E/10A + 1-expert view data_size() check
    // ------------------------------------------------------------------------
    let tmp = tempfile::tempdir().expect("tempdir");
    let moe_gguf_path = tmp.path().join("moe_512e_iq4nl.gguf");
    let num_experts = 512usize;
    let moe_n = 64usize;
    let moe_k = 256usize;
    let top_k = 10usize;
    let moe_raw = make_gemm_ggml_bytes(GgmlType::IQ4NL, num_experts * moe_n, moe_k, 0x512E_0010);
    let moe_row_bytes =
        (moe_k / GgmlType::IQ4NL.block_elements() as usize) * GgmlType::IQ4NL.block_bytes() as usize;

    write_synthetic_gguf(
        &moe_gguf_path,
        3,
        32,
        &[kv_str("general.architecture", "qwen4exp")],
        &[SynthTensor {
            name: "blk.0.ffn_down_exps.weight".into(),
            dims: vec![moe_k as u64, moe_n as u64, num_experts as u64],
            ggml_type: GgmlType::IQ4NL,
            data: moe_raw.clone(),
        }],
    );
    let moe_arch = GgufArchive::open(&moe_gguf_path).expect("open 512E MoE GGUF");
    let experts = match moe_arch
        .load_tensor("blk.0.ffn_down_exps.weight")
        .expect("load 512E GgufExperts")
    {
        GgufLoadedTensor::MdggExperts(exps) => exps,
        other => panic!("expected MdggExperts, got {other:?}"),
    };
    assert_eq!(experts.num_experts, num_experts);
    // Verify 1-expert views shrink MLX data_size() by 1/512 to bypass 50 MiB auto-flush!
    assert_eq!(
        experts.one_expert_views.plane0_view.size() * num_experts,
        experts.plane0.size(),
        "plane0_view must shrink data_size() to 1/E"
    );
    assert_eq!(
        experts.one_expert_views.meta_view.size() * num_experts,
        experts.meta.size(),
        "meta_view must shrink data_size() to 1/E"
    );

    let sw = SwitchLinear::Gguf(GgufSwitchLinear::from_experts(experts));

    // Test both decode (M=1, 10 routes) and prefill (M=32, 320 routes with skewed hot experts
    // having > 16 routes and cold experts having 1..2 routes so BOTH column and 16-row tiles run!)
    let mut rng_moe = Rng(0x70E_512A);
    for &m_tokens in &[1usize, 32usize] {
        let mut x_vals = Vec::with_capacity(m_tokens * moe_k);
        let mut x_bf16 = Vec::with_capacity(m_tokens * moe_k);
        for _ in 0..(m_tokens * moe_k) {
            let v = (((rng_moe.next_u64() % 2001) as f32) - 1000.0) * 0.002;
            x_vals.push(v);
            x_bf16.push(bf16::from_f32(v).to_f32());
        }
        let mut route_ids = Vec::with_capacity(m_tokens * top_k);
        for t in 0..m_tokens {
            for r in 0..top_k {
                let eid = if r < 2 {
                    // Skewed hot experts (0 and 511) get >= 32 routes each -> tests multi-tile 16-row NAX!
                    if r == 0 { 0u32 } else { (num_experts - 1) as u32 }
                } else {
                    ((t * 17 + r * 53) % num_experts) as u32
                };
                route_ids.push(eid as i32);
            }
        }
        let x_arr = MlxArray::from_slice_f32(&x_vals, &[1, m_tokens as i32, 1, 1, moe_k as i32])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        let idx_arr = MlxArray::from_slice_i32(&route_ids, &[1, m_tokens as i32, top_k as i32])
            .unwrap();
        x_arr.eval().unwrap();
        idx_arr.eval().unwrap();

        reset_gguf_kernel_dispatch_stats();
        let out = sw
            .apply(&x_arr, &idx_arr, false)
            .expect("SwitchLinear::Gguf apply");
        out.eval().unwrap();
        assert_eq!(out.shape(), vec![1, m_tokens as i32, top_k as i32, 1, moe_n as i32]);

        let expected_moe_kind = if nax_enabled {
            GgufKernelKind::MoeNax
        } else {
            GgufKernelKind::MoeBase
        };
        assert_eq!(
            gguf_kernel_last_dispatched(),
            Some(expected_moe_kind),
            "MoE 512E/10A M={m_tokens} nax={nax_enabled} expected {:?}",
            expected_moe_kind
        );

        let got = out.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
        let mut expected = vec![0.0f32; m_tokens * top_k * moe_n];
        let mut w_exp = vec![0.0f32; moe_n * moe_k];
        for t in 0..m_tokens {
            for r in 0..top_k {
                let e = route_ids[t * top_k + r] as usize;
                let e_base = e * moe_n * moe_row_bytes;
                for row in 0..moe_n {
                    dequantize_ggml_row_f32(
                        GgmlType::IQ4NL,
                        &moe_raw[e_base + row * moe_row_bytes..e_base + (row + 1) * moe_row_bytes],
                        moe_k,
                        &mut w_exp[row * moe_k..(row + 1) * moe_k],
                    )
                    .unwrap();
                }
                let y_ref = ref_gemm_bf16_f32(
                    &x_bf16[t * moe_k..(t + 1) * moe_k],
                    &w_exp,
                    1,
                    moe_n,
                    moe_k,
                );
                let dst_off = (t * top_k + r) * moe_n;
                expected[dst_off..dst_off + moe_n].copy_from_slice(&y_ref);
            }
        }
        let rel = relative_l2_err(&got, &expected);
        assert!(
            rel < 1.5e-2,
            "MoE 512E/10A M={m_tokens} nax={nax_enabled}: relative L2 error {rel:.5} >= 1.5e-2"
        );
    }

    // ------------------------------------------------------------------------
    // Part C: MaybeQuantizedEmbedding::Gguf (IQ3_S & IQ4_NL & Q6_K/Q8_0/NVFP4)
    // ------------------------------------------------------------------------
    let vocab = 64usize;
    let dim = 256usize;
    let token_ids = [0i32, 7, 19, 63, 12, 0];
    let tok_arr = MlxArray::from_slice_i32(&token_ids, &[2, 3]).unwrap();
    tok_arr.eval().unwrap();

    for (idx, &emb_type) in [
        GgmlType::IQ3S,
        GgmlType::IQ4NL,
        GgmlType::Q6K,
        GgmlType::Q8_0,
        GgmlType::IQ2S,
        GgmlType::IQ3XXS,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::MXFP4,
        GgmlType::NVFP4,
        GgmlType::BF16,
    ]
    .iter()
    .enumerate()
    {
        let raw = make_gemm_ggml_bytes(emb_type, vocab, dim, 0xE3B0_0000 + idx as u64);
        let row_bytes = (dim / emb_type.block_elements() as usize) * emb_type.block_bytes() as usize;
        let raw_arr = MlxArray::from_slice_u8(&raw, &[vocab as i32, row_bytes as i32]).unwrap();
        raw_arr.eval().unwrap();

        let table = GgufRawEmbedTable {
            raw_rows: raw_arr,
            ggml_type: emb_type,
            vocab_size: vocab,
            embed_dim: dim,
            row_bytes,
        };
        let emb = MaybeQuantizedEmbedding::Gguf(
            GgufEmbedding::from_raw_table(table).with_dtype(Dtype::Float32),
        );
        emb.eval_weights().expect("eval GGUF embedding");
        assert_eq!(emb.activation_dtype(), Dtype::Float32);

        reset_gguf_kernel_dispatch_stats();
        let gathered = emb.forward(&tok_arr).expect("MaybeQuantizedEmbedding::Gguf forward");
        gathered.eval().unwrap();
        assert_eq!(gathered.shape(), vec![2, 3, dim as i32]);
        assert_eq!(gathered.dtype(), Dtype::Float32);
        assert_eq!(gguf_kernel_last_dispatched(), Some(GgufKernelKind::EmbedGather));
        assert_eq!(gguf_kernel_dispatch_count(GgufKernelKind::EmbedGather), 1);

        let got = gathered.to_vec_f32().unwrap();
        let mut expected = vec![0.0f32; token_ids.len() * dim];
        for (row_i, &tok) in token_ids.iter().enumerate() {
            let t = tok as usize;
            dequantize_ggml_row_f32(
                emb_type,
                &raw[t * row_bytes..(t + 1) * row_bytes],
                dim,
                &mut expected[row_i * dim..(row_i + 1) * dim],
            )
            .unwrap();
        }
        let rel = relative_l2_err(&got, &expected);
        assert!(
            rel < 1e-3,
            "MaybeQuantizedEmbedding::Gguf ({}) gather relative L2 error {rel:.6} >= 1e-3",
            emb_type.name()
        );
    }

    // Also test default BF16 output gather + tied `as_linear` on IQ3_S embedding.
    {
        let raw_iq3s = make_gemm_ggml_bytes(GgmlType::IQ3S, 64, dim, 0x1035_BF16);
        let rb = (dim / GgmlType::IQ3S.block_elements() as usize) * GgmlType::IQ3S.block_bytes() as usize;
        let raw_arr = MlxArray::from_slice_u8(&raw_iq3s, &[64, rb as i32]).unwrap();
        raw_arr.eval().unwrap();
        let (tied_lin, _) =
            repack_raw_rows_to_mdgg(&raw_iq3s, GgmlType::IQ3S, dim, 64, MAX_GGUF_STAGING_BYTES)
                .unwrap();
        let emb_bf16 = MaybeQuantizedEmbedding::Gguf(
            GgufEmbedding::from_raw_table(GgufRawEmbedTable {
                raw_rows: raw_arr,
                ggml_type: GgmlType::IQ3S,
                vocab_size: 64,
                embed_dim: dim,
                row_bytes: rb,
            })
            .with_tied_linear(tied_lin),
        );
        assert_eq!(emb_bf16.activation_dtype(), Dtype::BFloat16);
        let h_emb = emb_bf16.forward(&tok_arr).expect("BF16 IQ3_S embed gather");
        let logits = emb_bf16.as_linear(&h_emb).expect("BF16 IQ3_S tied as_linear");
        logits.eval().unwrap();
        assert_eq!(logits.shape(), vec![2, 3, 64]);
        assert_eq!(logits.dtype(), Dtype::BFloat16);
    }

    // ------------------------------------------------------------------------
    // Part D: Bias addition, concat_out_features, & C++ INT8 Prefill Whitelist Guard
    // ------------------------------------------------------------------------
    {
        let raw_a = make_gemm_ggml_bytes(GgmlType::Q4K, 64, 256, 0xC0CA_0001);
        let raw_b = make_gemm_ggml_bytes(GgmlType::Q4K, 64, 256, 0xC0CA_0002);
        let (mut la, _) =
            repack_raw_rows_to_mdgg(&raw_a, GgmlType::Q4K, 256, 64, MAX_GGUF_STAGING_BYTES)
                .unwrap();
        let (mut lb, _) =
            repack_raw_rows_to_mdgg(&raw_b, GgmlType::Q4K, 256, 64, MAX_GGUF_STAGING_BYTES)
                .unwrap();
        let bias_a: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.01).collect();
        let bias_b: Vec<f32> = (0..64).map(|i| (32.0 - i as f32) * 0.01).collect();
        la.bias = Some(
            MlxArray::from_slice_f32(&bias_a, &[64])
                .unwrap()
                .astype(Dtype::BFloat16)
                .unwrap(),
        );
        lb.bias = Some(
            MlxArray::from_slice_f32(&bias_b, &[64])
                .unwrap()
                .astype(Dtype::BFloat16)
                .unwrap(),
        );
        let ma = MaybeQuantizedLinear::Gguf(la);
        let mb = MaybeQuantizedLinear::Gguf(lb);
        let fused = MaybeQuantizedLinear::concat_out_features(&[&ma, &mb])
            .expect("concat homogeneous GgufLinear layers");
        assert_eq!(fused.out_features(), 128);
        assert_eq!(fused.in_features(), 256);

        let x_vec: Vec<f32> = (0..4 * 256).map(|i| ((i % 29) as f32 - 14.0) * 0.01).collect();
        let x4 = MlxArray::from_slice_f32(&x_vec, &[4, 256])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        let ya = ma.forward(&x4).unwrap().astype(Dtype::Float32).unwrap();
        let yb = mb.forward(&x4).unwrap().astype(Dtype::Float32).unwrap();
        let yf = fused.forward(&x4).unwrap().astype(Dtype::Float32).unwrap();
        let y_cat = rumlx_mlx::ops::concatenate(&[&ya, &yb], -1).unwrap();
        y_cat.eval().unwrap();
        yf.eval().unwrap();
        let rel = relative_l2_err(&yf.to_vec_f32().unwrap(), &y_cat.to_vec_f32().unwrap());
        assert!(rel < 1e-4, "concat_out_features GGUF mismatch: rel={rel}");

        // Verify C++ primitive hard-rejects non-whitelisted Q4_K on INT8 Prefill (mode=3).
        if let MaybeQuantizedLinear::Gguf(gl) = &ma {
            let err = rumlx_mlx::gguf_linear_prim(
                &x4,
                &gl.plane0,
                gl.plane1.as_ref(),
                &gl.meta,
                gl.bias.as_ref(),
                64,
                256,
                gl.fmt.id(),
                3,
            );
            assert!(
                err.is_err(),
                "non-whitelisted Q4_K MUST be rejected by C++ INT8 Prefill guard"
            );
        }
    }

    // ------------------------------------------------------------------------
    // Part E: AF4G64 / AF5G64 / AF8G64 INT8 Prefill Whitelist End-to-End Verification
    // ------------------------------------------------------------------------
    {
        for &af_fmt in &[
            GgufQuantFormat::Af4G64,
            GgufQuantFormat::Af5G64,
            GgufQuantFormat::Af8G64,
        ] {
            assert!(af_fmt.is_int8_prefill_whitelisted());
            let rows = 64usize;
            let cols = 128usize;
            let bb = af_fmt.block_bytes();
            let blocks_per_row = cols / 64;
            let mut rng = Rng(0xAF64_0000 + af_fmt.id() as u64);
            let mut raw = vec![0u8; rows * blocks_per_row * bb];
            for b in 0..(rows * blocks_per_row) {
                let blk = &mut raw[b * bb..(b + 1) * bb];
                let s = bf16::from_f32(0.015 + ((rng.next_u64() % 100) as f32) * 0.0002);
                let z = bf16::from_f32(-0.1 + ((rng.next_u64() % 100) as f32) * 0.002);
                blk[0..2].copy_from_slice(&s.to_bits().to_le_bytes());
                blk[2..4].copy_from_slice(&z.to_bits().to_le_bytes());
                for byte in blk[4..].iter_mut() {
                    *byte = rng.next_u8();
                }
            }
            let src_arr =
                MlxArray::from_slice_u8(&raw, &[rows as i32, (blocks_per_row * bb) as i32])
                    .unwrap();
            let (p0, p1, meta) = rumlx_mlx::gguf_repack_prim(
                &src_arr,
                rows as u32,
                cols as u32,
                af_fmt.id(),
                af_fmt.plane1_bytes() > 0,
            )
            .expect("repack AF*G64 to MDGG");
            let gl = rumlx_mlx::GgufLinear {
                plane0: p0,
                plane1: p1,
                meta,
                fmt: af_fmt,
                in_features: cols,
                out_features: rows,
                bias: None,
            };
            gl.eval_weights().unwrap();
            let w_ref = dequantize_mdgg_linear_f32(&gl).unwrap();

            let m = 64usize;
            let mut x_f32 = Vec::with_capacity(m * cols);
            let mut x_bf16 = Vec::with_capacity(m * cols);
            for _ in 0..(m * cols) {
                let v = (((rng.next_u64() % 2001) as f32) - 1000.0) * 0.002;
                x_f32.push(v);
                x_bf16.push(bf16::from_f32(v).to_f32());
            }
            let x = MlxArray::from_slice_f32(&x_f32, &[m as i32, cols as i32])
                .unwrap()
                .astype(Dtype::BFloat16)
                .unwrap();
            x.eval().unwrap();

            reset_gguf_kernel_dispatch_stats();
            let y = MaybeQuantizedLinear::Gguf(gl).forward(&x).unwrap();
            y.eval().unwrap();
            let expected_kind = if nax_enabled {
                GgufKernelKind::StagedNaxInt8
            } else {
                GgufKernelKind::SgMatrix
            };
            assert_eq!(gguf_kernel_last_dispatched(), Some(expected_kind));
            let got = y.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
            let expected = ref_gemm_bf16_f32(&x_bf16, &w_ref, m, rows, cols);
            let rel = relative_l2_err(&got, &expected);
            assert!(
                rel < 1.5e-2,
                "INT8 Prefill {:?} M=64 nax={nax_enabled}: rel={rel:.5} >= 1.5e-2",
                af_fmt
            );
        }
    }

    println!(
        "[Task 6 GGUF Kernels] PASS (has_metal4_nax={nax_enabled}): 11 GGML formats x 6 M values + AF4/5/8G64 INT8 whitelist + MoE 512E/10A (1-expert views) + 11-format RawEmbedRows gather all verified"
    );
}

#[test]
fn test_p2_carbon_gguf_companion_scales_nvfp4_2d_3d_and_non_nvfp4_moe() {
    init_embedded_mlx_runtime(None, None).unwrap();
    use rumlx_mlx::gguf::dequantize_ggml_row_f32_scaled;
    use rumlx_mlx::kernels::gguf::moe_gguf_switch_apply;
    use rumlx_mlx::{MlxArray, OffloadSwitchLinear, eval};

    let tmp = tempfile::tempdir().unwrap();
    let gguf_path = tmp.path().join("scaled_nvfp4_and_moe.gguf");

    let k = 256usize;
    let n = 64usize;
    let e = 4usize;

    let raw_nvfp4_2d = make_gemm_ggml_bytes(GgmlType::NVFP4, n, k, 0x1111_0001);
    let scale_2d = 0.0025f32;

    let raw_nvfp4_small = make_gemm_ggml_bytes(GgmlType::NVFP4, 4, 64, 0x1111_0002);
    let scale_small = 0.005f32;

    let raw_nvfp4_3d = make_gemm_ggml_bytes(GgmlType::NVFP4, e * n, k, 0x1111_0003);
    let scales_nvfp4_3d = [0.002f32, 0.01f32, 0.005f32, 0.02f32];

    let raw_q4k_3d = make_gemm_ggml_bytes(GgmlType::Q4K, e * n, k, 0x1111_0004);
    let scales_q4k_3d = [0.25f32, 2.0f32, 0.5f32, 4.0f32];

    // Also include a malformed scale count tensor to verify strict shape rejection.
    let raw_bad = make_gemm_ggml_bytes(GgmlType::NVFP4, n, k, 0x1111_0005);

    let f32_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };

    let tensors = vec![
        SynthTensor {
            name: "blk.0.attn_q.weight".into(),
            dims: vec![k as u64, n as u64],
            ggml_type: GgmlType::NVFP4,
            data: raw_nvfp4_2d.clone(),
        },
        SynthTensor {
            name: "blk.0.attn_q.scale".into(),
            dims: vec![1],
            ggml_type: GgmlType::F32,
            data: f32_bytes(&[scale_2d]),
        },
        SynthTensor {
            name: "blk.0.hc_attn_inject.weight".into(),
            dims: vec![64, 4],
            ggml_type: GgmlType::NVFP4,
            data: raw_nvfp4_small.clone(),
        },
        SynthTensor {
            name: "blk.0.hc_attn_inject.scale".into(),
            dims: vec![1],
            ggml_type: GgmlType::F32,
            data: f32_bytes(&[scale_small]),
        },
        SynthTensor {
            name: "blk.0.ffn_gate_exps.weight".into(),
            dims: vec![k as u64, n as u64, e as u64],
            ggml_type: GgmlType::NVFP4,
            data: raw_nvfp4_3d.clone(),
        },
        SynthTensor {
            name: "blk.0.ffn_gate_exps.scale".into(),
            dims: vec![e as u64],
            ggml_type: GgmlType::F32,
            data: f32_bytes(&scales_nvfp4_3d),
        },
        SynthTensor {
            name: "blk.0.ffn_up_exps.weight".into(),
            dims: vec![k as u64, n as u64, e as u64],
            ggml_type: GgmlType::Q4K,
            data: raw_q4k_3d.clone(),
        },
        SynthTensor {
            name: "blk.0.ffn_up_exps.scale".into(),
            dims: vec![e as u64],
            ggml_type: GgmlType::F32,
            data: f32_bytes(&scales_q4k_3d),
        },
        SynthTensor {
            name: "blk.0.bad_proj.weight".into(),
            dims: vec![k as u64, n as u64],
            ggml_type: GgmlType::NVFP4,
            data: raw_bad,
        },
        SynthTensor {
            name: "blk.0.bad_proj.scale".into(),
            dims: vec![2],
            ggml_type: GgmlType::F32,
            data: f32_bytes(&[0.5, 0.5]),
        },
    ];
    write_synthetic_gguf(&gguf_path, 3, 32, &[kv_str("general.architecture", "qwen4exp")], &tensors);

    let archive = GgufArchive::open(&gguf_path).unwrap();

    // 1. 2D NVFP4 with non-1.0 companion scale
    let lin_2d = archive.load_mdgg_linear("blk.0.attn_q.weight").unwrap();
    let got_w2d = dequantize_mdgg_linear_f32(&lin_2d).unwrap();
    let rb_nv = GgmlType::NVFP4.row_bytes(k as u64).unwrap() as usize;
    let mut ref_w2d = vec![0.0f32; n * k];
    for r in 0..n {
        dequantize_ggml_row_f32_scaled(
            GgmlType::NVFP4,
            &raw_nvfp4_2d[r * rb_nv..(r + 1) * rb_nv],
            k,
            scale_2d,
            &mut ref_w2d[r * k..(r + 1) * k],
        )
        .unwrap();
    }
    let rel_2d = relative_l2_err(&got_w2d, &ref_w2d);
    assert!(
        rel_2d < 1e-4,
        "2D NVFP4 companion scale mismatch: rel={rel_2d} (was scale ignored?)"
    );

    // 2. SmallQuantDequant NVFP4 with non-1.0 companion scale
    let small_arr = archive
        .load_small_quant_dequant("blk.0.hc_attn_inject.weight", Dtype::Float32)
        .unwrap();
    eval(&[&small_arr]).unwrap();
    let got_small = small_arr.to_vec_f32().unwrap();
    let rb_sm = GgmlType::NVFP4.row_bytes(64).unwrap() as usize;
    let mut ref_small = vec![0.0f32; 4 * 64];
    for r in 0..4 {
        dequantize_ggml_row_f32_scaled(
            GgmlType::NVFP4,
            &raw_nvfp4_small[r * rb_sm..(r + 1) * rb_sm],
            64,
            scale_small,
            &mut ref_small[r * 64..(r + 1) * 64],
        )
        .unwrap();
    }
    let rel_small = relative_l2_err(&got_small, &ref_small);
    assert!(rel_small < 1e-5, "SmallQuantDequant NVFP4 scale mismatch: rel={rel_small}");

    // 3. 3D NVFP4 MoE with distinct per-expert scales
    let nv_exps = archive.load_mdgg_experts("blk.0.ffn_gate_exps.weight").unwrap();
    assert!(
        nv_exps.expert_scales.is_none(),
        "NVFP4 3D MoE folds scale into meta and must not double-scale via expert_scales"
    );
    let x_vec: Vec<f32> = (0..(e * k))
        .map(|i| bf16::from_f32(((i % 19) as f32 - 9.0) * 0.05).to_f32())
        .collect();
    let x_arr = MlxArray::from_slice_f32(&x_vec, &[e as i32, k as i32])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let idx_arr = MlxArray::from_slice_u32(&[0, 1, 2, 3], &[e as i32]).unwrap();
    let y_nv = moe_gguf_switch_apply(&nv_exps, &x_arr, &idx_arr, true)
        .unwrap()
        .astype(Dtype::Float32)
        .unwrap();
    eval(&[&y_nv]).unwrap();
    let got_nv = y_nv.to_vec_f32().unwrap();
    let mut ref_nv = vec![0.0f32; e * n];
    for exp in 0..e {
        let mut ew = vec![0.0f32; n * k];
        for r in 0..n {
            let gr = exp * n + r;
            dequantize_ggml_row_f32_scaled(
                GgmlType::NVFP4,
                &raw_nvfp4_3d[gr * rb_nv..(gr + 1) * rb_nv],
                k,
                scales_nvfp4_3d[exp],
                &mut ew[r * k..(r + 1) * k],
            )
            .unwrap();
        }
        let out_e = ref_gemm_bf16_f32(&x_vec[exp * k..(exp + 1) * k], &ew, 1, n, k);
        ref_nv[exp * n..(exp + 1) * n].copy_from_slice(&out_e);
    }
    let rel_nv3d = relative_l2_err(&got_nv, &ref_nv);
    assert!(rel_nv3d < 1.5e-2, "3D NVFP4 MoE per-expert scale mismatch: rel={rel_nv3d}");

    // 4. 3D non-NVFP4 (Q4_K) MoE with distinct per-expert companion scales
    let q4_exps = archive.load_mdgg_experts("blk.0.ffn_up_exps.weight").unwrap();
    assert!(
        q4_exps.expert_scales.is_some(),
        "non-NVFP4 3D MoE with .scale must populate GgufExperts::expert_scales"
    );
    let rb_q4 = GgmlType::Q4K.row_bytes(k as u64).unwrap() as usize;
    let mut ref_q4 = vec![0.0f32; e * n];
    for exp in 0..e {
        let mut ew = vec![0.0f32; n * k];
        for r in 0..n {
            let gr = exp * n + r;
            dequantize_ggml_row_f32_scaled(
                GgmlType::Q4K,
                &raw_q4k_3d[gr * rb_q4..(gr + 1) * rb_q4],
                k,
                scales_q4k_3d[exp],
                &mut ew[r * k..(r + 1) * k],
            )
            .unwrap();
        }
        let out_e = ref_gemm_bf16_f32(&x_vec[exp * k..(exp + 1) * k], &ew, 1, n, k);
        ref_q4[exp * n..(exp + 1) * n].copy_from_slice(&out_e);
    }
    for sorted in [true, false] {
        let y_q4 = moe_gguf_switch_apply(&q4_exps, &x_arr, &idx_arr, sorted)
            .unwrap()
            .astype(Dtype::Float32)
            .unwrap();
        eval(&[&y_q4]).unwrap();
        let rel = relative_l2_err(&y_q4.to_vec_f32().unwrap(), &ref_q4);
        assert!(rel < 1.5e-2, "3D Q4_K MoE expert_scales (sorted={sorted}) mismatch: rel={rel}");
    }

    // 5. OffloadSwitchLinear GGUF with companion scales matches resident output
    let info_q4 = archive.index().tensor("blk.0.ffn_up_exps.weight").unwrap();
    let off_q4 = OffloadSwitchLinear::from_gguf_file_with_scales(
        &info_q4.shard_path,
        info_q4.file_offset,
        info_q4.ggml_type,
        e,
        k,
        n,
        2,
        Some(scales_q4k_3d.to_vec()),
    )
    .unwrap();
    let y_off = off_q4.apply(&x_arr, &idx_arr, false).unwrap().astype(Dtype::Float32).unwrap();
    eval(&[&y_off]).unwrap();
    let rel_off = relative_l2_err(&y_off.to_vec_f32().unwrap(), &ref_q4);
    assert!(rel_off < 1.5e-2, "OffloadSwitchLinear GGUF expert_scales mismatch: rel={rel_off}");

    // 6. Malformed 2D scale element count (2 instead of 1) must error
    assert!(
        archive.load_mdgg_linear("blk.0.bad_proj.weight").is_err(),
        "2D weight with 2-element .scale must be rejected"
    );
}

#[test]
fn test_p2_carbon_moe_gguf_sentinel_expert_ids_and_fragmented_indices() {
    init_embedded_mlx_runtime(None, None).unwrap();
    use rumlx_mlx::kernels::gguf::moe_gguf_switch_apply;
    use rumlx_mlx::{MlxArray, eval};

    let tmp = tempfile::tempdir().unwrap();
    let gguf_path = tmp.path().join("sentinel_frag_moe.gguf");
    let k = 256usize;
    let n = 64usize;
    let e = 2usize;

    let raw = make_gemm_ggml_bytes(GgmlType::Q4K, e * n, k, 0x3333_0001);
    let scales_3d = [1.5f32, 0.75f32];
    let mut scale_bytes = Vec::new();
    for v in scales_3d {
        scale_bytes.extend_from_slice(&v.to_le_bytes());
    }
    write_synthetic_gguf(
        &gguf_path,
        3,
        32,
        &[kv_str("general.architecture", "qwen4exp")],
        &[
            SynthTensor {
                name: "blk.0.ffn_gate_exps.weight".into(),
                dims: vec![k as u64, n as u64, e as u64],
                ggml_type: GgmlType::Q4K,
                data: raw.clone(),
            },
            SynthTensor {
                name: "blk.0.ffn_gate_exps.scale".into(),
                dims: vec![e as u64],
                ggml_type: GgmlType::F32,
                data: scale_bytes,
            },
        ],
    );

    let archive = GgufArchive::open(&gguf_path).unwrap();
    let experts = archive.load_mdgg_experts("blk.0.ffn_gate_exps.weight").unwrap();

    // Poison MLX buffer pool with NaNs of matching sizes so uninitialized reuse exposes bugs.
    {
        let poison6 = MlxArray::from_slice_f32(&vec![f32::NAN; 6 * n], &[6, 1, n as i32])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        let poison64 = MlxArray::from_slice_f32(&vec![f32::NAN; 64 * n], &[64, 1, n as i32])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        eval(&[&poison6, &poison64]).unwrap();
        drop(poison6);
        drop(poison64);
    }

    // Reference expert weights
    let rb = GgmlType::Q4K.row_bytes(k as u64).unwrap() as usize;
    let mut ew_ref = vec![vec![0.0f32; n * k]; e];
    for exp in 0..e {
        for r in 0..n {
            let gr = exp * n + r;
            rumlx_mlx::gguf::dequantize_ggml_row_f32_scaled(
                GgmlType::Q4K,
                &raw[gr * rb..(gr + 1) * rb],
                k,
                scales_3d[exp],
                &mut ew_ref[exp][r * k..(r + 1) * k],
            )
            .unwrap();
        }
    }

    // Case A: Sentinel expert IDs (`>= num_experts`, including `u32::MAX`) with `sorted_indices = true`
    let m_sent = 6usize;
    let x_sent_v: Vec<f32> = (0..(m_sent * k))
        .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.08).to_f32())
        .collect();
    let x_sent = MlxArray::from_slice_f32(&x_sent_v, &[m_sent as i32, k as i32])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let sent_ids: [u32; 6] = [0, u32::MAX, 1, e as u32, 0, u32::MAX];
    let idx_sent = MlxArray::from_slice_u32(&sent_ids, &[m_sent as i32]).unwrap();
    let y_sent = moe_gguf_switch_apply(&experts, &x_sent, &idx_sent, true)
        .unwrap()
        .astype(Dtype::Float32)
        .unwrap();
    eval(&[&y_sent]).unwrap();
    let got_sent = y_sent.to_vec_f32().unwrap();
    assert!(got_sent.iter().all(|v| v.is_finite()), "sentinel MoE output must have no NaN/Inf");
    for (row, &eid) in sent_ids.iter().enumerate() {
        let row_slice = &got_sent[row * n..(row + 1) * n];
        if (eid as usize) >= e {
            assert!(
                row_slice.iter().all(|&v| v == 0.0),
                "sentinel row {row} (expert={eid}) must be exact 0.0, got {:?}",
                &row_slice[..4]
            );
        } else {
            let expected =
                ref_gemm_bf16_f32(&x_sent_v[row * k..(row + 1) * k], &ew_ref[eid as usize], 1, n, k);
            let rel = relative_l2_err(row_slice, &expected);
            assert!(rel < 1.5e-2, "valid row {row} beside sentinel mismatch: rel={rel}");
        }
    }

    // Case B: Fragmented alternating `sorted_indices = true` (M=64, E=2 -> 64 segments >> old max_tiles=6)
    let m_frag = 64usize;
    let x_frag_v: Vec<f32> = (0..(m_frag * k))
        .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.05).to_f32())
        .collect();
    let x_frag = MlxArray::from_slice_f32(&x_frag_v, &[m_frag as i32, k as i32])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let frag_ids: Vec<u32> = (0..m_frag).map(|i| (i % e) as u32).collect();
    let idx_frag = MlxArray::from_slice_u32(&frag_ids, &[m_frag as i32]).unwrap();
    let y_frag = moe_gguf_switch_apply(&experts, &x_frag, &idx_frag, true)
        .unwrap()
        .astype(Dtype::Float32)
        .unwrap();
    eval(&[&y_frag]).unwrap();
    let got_frag = y_frag.to_vec_f32().unwrap();
    assert!(got_frag.iter().all(|v| v.is_finite()), "fragmented MoE output must be all finite");
    let mut ref_frag = vec![0.0f32; m_frag * n];
    for r in 0..m_frag {
        let eid = frag_ids[r] as usize;
        let out_r = ref_gemm_bf16_f32(&x_frag_v[r * k..(r + 1) * k], &ew_ref[eid], 1, n, k);
        ref_frag[r * n..(r + 1) * n].copy_from_slice(&out_r);
    }
    let rel_frag = relative_l2_err(&got_frag, &ref_frag);
    assert!(rel_frag < 1.5e-2, "fragmented 64-segment sorted_indices mismatch: rel={rel_frag}");
}

#[test]
fn test_p2_carbon_nvfp4_kv_head_dim_sparse_2d_and_commit_guards() {
    init_embedded_mlx_runtime(None, None).unwrap();
    use rumlx_mlx::{
        MlxArray, eval, nvfp4_kv_attend_prim, nvfp4_kv_commit_prim, nvfp4_kv_sdpa,
        nvfp4_kv_sparse_sdpa, nvfp4_kv_write,
    };

    // 1. Unsupported head_dim in {96, 160, 192, 224} MUST be rejected cleanly by C++ guard
    for bad_d in [96i32, 160, 192, 224] {
        let q = MlxArray::zeros(&[1, 8, 1, bad_d], Dtype::BFloat16).unwrap();
        let k = MlxArray::zeros(&[1, 1, 4, bad_d], Dtype::BFloat16).unwrap();
        let v = MlxArray::zeros(&[1, 1, 4, bad_d], Dtype::BFloat16).unwrap();
        let (kb, vb) = nvfp4_kv_write(&k, &v, 8).unwrap();
        eval(&[&kb.codes, &kb.scales, &vb.codes, &vb.scales]).unwrap();
        let res = nvfp4_kv_sdpa(&q, &kb, &vb, 4, 8, 1.0 / (bad_d as f32).sqrt(), false, None);
        assert!(
            res.is_err(),
            "NVFP4 KV SDPA must reject unsupported head_dim={bad_d}"
        );
    }

    // 2. Sparse 2D `[B*S, k_sel]` token_indices (S=3) must NOT collapse all query rows to row 0
    for valid_d in [64i32, 128, 256] {
        let b = 2i32;
        let hkv = 1i32;
        let hq = 8i32;
        let s = 3i32;
        let t_cap = 12i32;
        let scale = 1.0 / (valid_d as f32).sqrt();

        let q_v: Vec<f32> = (0..(b * hq * s * valid_d) as usize)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.08)
            .collect();
        let k_v: Vec<f32> = (0..(b * hkv * t_cap * valid_d) as usize)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.07)
            .collect();
        let v_v: Vec<f32> = (0..(b * hkv * t_cap * valid_d) as usize)
            .map(|i| (((i * 7) % 31) as f32 - 15.0) * 0.06)
            .collect();

        let q = MlxArray::from_slice_f32(&q_v, &[b, hq, s, valid_d])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        let k = MlxArray::from_slice_f32(&k_v, &[b, hkv, t_cap, valid_d])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        let v = MlxArray::from_slice_f32(&v_v, &[b, hkv, t_cap, valid_d])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        let (kb, vb) = nvfp4_kv_write(&k, &v, 8).unwrap();
        eval(&[&q, &kb.codes, &kb.scales, &vb.codes, &vb.scales]).unwrap();

        // Distinct token selections per (batch, query row)
        let sel_flat: Vec<i32> = vec![
            0, 1, 2, // b=0, r=0
            3, 4, 5, // b=0, r=1
            6, 7, 8, // b=0, r=2
            1, 3, 5, // b=1, r=0
            2, 4, 6, // b=1, r=1
            9, 10, 11, // b=1, r=2
        ];
        let tidx_2d = MlxArray::from_slice_i32(&sel_flat, &[b * s, 3]).unwrap();
        let tidx_3d = MlxArray::from_slice_i32(&sel_flat, &[b, s, 3]).unwrap();

        let out_2d = nvfp4_kv_sparse_sdpa(&q, &kb, &vb, t_cap, &tidx_2d, None, 8, scale)
            .unwrap()
            .astype(Dtype::Float32)
            .unwrap();
        let out_3d = nvfp4_kv_sparse_sdpa(&q, &kb, &vb, t_cap, &tidx_3d, None, 8, scale)
            .unwrap()
            .astype(Dtype::Float32)
            .unwrap();
        eval(&[&out_2d, &out_3d]).unwrap();
        let v2 = out_2d.to_vec_f32().unwrap();
        let v3 = out_3d.to_vec_f32().unwrap();
        let rel = relative_l2_err(&v2, &v3);
        assert!(
            rel < 1e-6,
            "NVFP4 sparse 2D [B*S, k_sel] must match 3D [B, S, k_sel] for D={valid_d}, rel={rel}"
        );

        // Verify wrong dtypes / undersized ancestors_mask are rejected cleanly
        let bad_tidx = MlxArray::zeros(&[b, s, 3], Dtype::Float32).unwrap();
        assert!(
            nvfp4_kv_attend_prim(
                &q, &kb.codes, &kb.scales, &vb.codes, &vb.scales,
                Some(&bad_tidx), None, None, t_cap, 8, scale, false,
            )
            .is_err(),
            "non-int32 token_indices must be rejected"
        );
        let bad_anc = MlxArray::zeros(&[1], Dtype::UInt32).unwrap(); // size 1 < S=3
        assert!(
            nvfp4_kv_attend_prim(
                &q, &kb.codes, &kb.scales, &vb.codes, &vb.scales,
                None, None, Some(&bad_anc), t_cap, 8, scale, true,
            )
            .is_err(),
            "undersized ancestors_mask (< S) must be rejected"
        );
    }

    // 3. nvfp4_kv_commit dtype, base_offset + n_accepted <= T_cap, and GPU OOB row guards
    let k = MlxArray::ones(&[1, 1, 8, 128], Dtype::BFloat16).unwrap();
    let v = MlxArray::ones(&[1, 1, 8, 128], Dtype::BFloat16).unwrap();
    let (kb, vb) = nvfp4_kv_write(&k, &v, 8).unwrap();
    eval(&[&kb.codes, &kb.scales, &vb.codes, &vb.scales]).unwrap();

    // Non-int32 accepted_rows -> Err
    let bad_acc_dt = MlxArray::zeros(&[2], Dtype::Float32).unwrap();
    assert!(
        nvfp4_kv_commit_prim(&kb.codes, &kb.scales, &vb.codes, &vb.scales, &bad_acc_dt, 2, 8)
            .is_err(),
        "non-int32 accepted_rows must be rejected"
    );

    // base_offset + n_accepted > T_cap -> Err (6 + 4 = 10 > 8)
    let overflow_acc = MlxArray::from_slice_i32(&[0, 1, 2, 3], &[4]).unwrap();
    assert!(
        nvfp4_kv_commit_prim(&kb.codes, &kb.scales, &vb.codes, &vb.scales, &overflow_acc, 6, 8)
            .is_err(),
        "base_offset + n_accepted > T_cap must be rejected"
    );

    // Valid length, but GPU-side out-of-range indices (negative and >= T_cap) safely zero-fill
    let oob_acc = MlxArray::from_slice_i32(&[-10, 999], &[2]).unwrap();
    let (okc, oks, ovc, ovs) =
        nvfp4_kv_commit_prim(&kb.codes, &kb.scales, &vb.codes, &vb.scales, &oob_acc, 4, 8).unwrap();
    eval(&[&okc, &oks, &ovc, &ovs]).unwrap();
    let kc_bytes = okc.to_vec_u8().unwrap();
    let row_b = 64usize; // D/2 = 64
    // Rows 4 and 5 had OOB source indices -> safely zero-filled
    assert!(kc_bytes[4 * row_b..6 * row_b].iter().all(|&b| b == 0));
}
