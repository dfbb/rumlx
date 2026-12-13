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
