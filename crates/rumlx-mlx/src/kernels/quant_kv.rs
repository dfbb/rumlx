//! Fused Quantized KV Cache encoding (optional deterministic RHT orthogonal rotation)
//! and 2-Pass Fused Quantized SDPA Metal kernel (`quantized_kv_sdpa`, P0-9).
//!
//! Operates directly on packed MLX affine-quantized KV tensors (`bits ∈ {2,3,4,5,6,8}`,
//! `group_size ∈ {32,64,128}`, supporting asymmetric `k_bits != v_bits` such as K=3/4 + V=4
//! or K=8 + V=4) without ever dequantizing historical KV buffers back to BF16/FP16.

use std::sync::OnceLock;

use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::fast::{MetalKernel, TemplateArg};
use crate::kernels::qsa::sparse_gqa_attention;
use crate::metallib::metal_is_available;
use crate::ops;
use crate::primitives::{
    nvfp4_kv_attend_prim, nvfp4_kv_commit_prim, nvfp4_kv_dequant_prim, nvfp4_kv_write_prim,
};
use crate::telemetry::{KernelId, record_dispatch};

/// Exact 4.5 bpw NVFP4 packed KV tensor:
/// - `codes`: `UInt8 [B, Hkv, T, D / 2]` (2 E2M1 codes per byte, no global scale)
/// - `scales`: `UInt8 [B, Hkv, T, D / 16]` (1 FP8 E4M3 scale byte per 16 values)
#[derive(Debug, Clone)]
pub struct Nvfp4Tensor {
    pub codes: MlxArray,
    pub scales: MlxArray,
}

impl Nvfp4Tensor {
    pub fn slice_seq(&self, end: i32) -> Result<Self, MlxError> {
        Ok(Self {
            codes: self.codes.slice_axis(2, 0, end)?,
            scales: self.scales.slice_axis(2, 0, end)?,
        })
    }

    pub fn slice_seq_range(&self, start: i32, end: i32) -> Result<Self, MlxError> {
        Ok(Self {
            codes: self.codes.slice_axis(2, start, end)?,
            scales: self.scales.slice_axis(2, start, end)?,
        })
    }

    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        Ok(Self {
            codes: self.codes.deep_copy()?,
            scales: self.scales.deep_copy()?,
        })
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.codes);
        out.push(&self.scales);
    }

    /// Exact byte size of active tokens `[0..visible)` (4.5 bpw = 9 bytes per 16 values).
    pub fn active_nbytes(&self, visible: usize) -> usize {
        let shape_c = self.codes.shape();
        let shape_s = self.scales.shape();
        if shape_c.len() != 4 || shape_s.len() != 4 {
            return 0;
        }
        let b = shape_c[0].max(0) as usize;
        let hkv = shape_c[1].max(0) as usize;
        let c_dim = shape_c[3].max(0) as usize;
        let s_dim = shape_s[3].max(0) as usize;
        b * hkv * visible * (c_dim + s_dim)
    }
}

/// Quantized tuple `(packed_data, scales, biases)` stored inside `QuantizedKvCache`.
#[derive(Debug, Clone)]
pub struct QuantizedTensor {
    pub weight: MlxArray,
    pub scales: MlxArray,
    pub biases: Option<MlxArray>,
}

impl QuantizedTensor {
    pub fn slice_seq(&self, stop: i32) -> Result<Self, MlxError> {
        Ok(Self {
            weight: self.weight.slice_axis(2, 0, stop)?,
            scales: self.scales.slice_axis(2, 0, stop)?,
            biases: match &self.biases {
                Some(b) => Some(b.slice_axis(2, 0, stop)?),
                None => None,
            },
        })
    }

    pub fn deep_copy_seq(&self, stop: i32) -> Result<Self, MlxError> {
        Ok(Self {
            weight: self.weight.slice_axis(2, 0, stop)?.deep_copy()?,
            scales: self.scales.slice_axis(2, 0, stop)?.deep_copy()?,
            biases: match &self.biases {
                Some(b) => Some(b.slice_axis(2, 0, stop)?.deep_copy()?),
                None => None,
            },
        })
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.weight);
        out.push(&self.scales);
        if let Some(b) = &self.biases {
            out.push(b);
        }
    }
}

// ============================================================================
// 1. Deterministic Orthogonal Randomized Hadamard Transform (RHT) for KV Quant
// ============================================================================

/// Generates a deterministic ±1.0 sign vector `[dim]` (`Float32`) from `seed`
/// using SplitMix64 (matches orthogonal RHT rotation `R = H * diag(signs)`).
pub fn rht_sign_vector(dim: i32, seed: u64) -> Result<MlxArray, MlxError> {
    if dim <= 0 {
        return Err(MlxError::InvalidArg(format!(
            "rht_sign_vector requires positive dim, got {dim}"
        )));
    }
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut signs = Vec::with_capacity(dim as usize);
    for _ in 0..dim {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        signs.push(if (z & 1) == 0 { 1.0f32 } else { -1.0f32 });
    }
    MlxArray::from_slice_f32(&signs, &[dim])
}

/// Applies forward orthogonal RHT rotation `H_D (signs * x)` along the last axis
/// (preserves exact inner products `<R q, R k> = <q, k>` for power-of-2 `D`).
pub fn rht_rotate_forward(x: &MlxArray, signs: &MlxArray) -> Result<MlxArray, MlxError> {
    let orig_dtype = x.dtype();
    let x_f32 = if orig_dtype == Dtype::Float32 {
        x.clone()
    } else {
        x.astype(Dtype::Float32)?
    };
    let signed = x_f32.mul(signs)?;
    let rot = ops::hadamard_transform(&signed, None)?;
    if orig_dtype == Dtype::Float32 {
        Ok(rot)
    } else {
        rot.astype(orig_dtype)
    }
}

/// Applies inverse orthogonal RHT rotation `signs * (H_D x)` along the last axis.
pub fn rht_rotate_inverse(x: &MlxArray, signs: &MlxArray) -> Result<MlxArray, MlxError> {
    let orig_dtype = x.dtype();
    let x_f32 = if orig_dtype == Dtype::Float32 {
        x.clone()
    } else {
        x.astype(Dtype::Float32)?
    };
    let inv = ops::hadamard_transform(&x_f32, None)?.mul(signs)?;
    if orig_dtype == Dtype::Float32 {
        Ok(inv)
    } else {
        inv.astype(orig_dtype)
    }
}

// ============================================================================
// 2. 2-Pass Fused Quantized SDPA Metal Kernel (`quantized_kv_sdpa`)
// ============================================================================

const QUANT_KV_UNPACK_HEADER: &str = r#"
template <int BITS>
inline uint qkv_unpack_code(const device uint8_t* row_bytes, int d) {
    constexpr uint MASK = (1u << BITS) - 1u;
    const int bit_pos = d * BITS;
    const int byte_idx = bit_pos >> 3;
    const int bit_off = bit_pos & 7;
    uint val = uint(row_bytes[byte_idx]) >> bit_off;
    if ((bit_off + BITS) > 8) {
        val |= uint(row_bytes[byte_idx + 1]) << (8 - bit_off);
    }
    return val & MASK;
}
"#;

const QUANT_KV_SDPA_PASS1_SOURCE: &str = r#"
    // Grid: (Hkv * GQA_CHUNKS * 32, B * GQA_TG, BLOCKS)
    // Threadgroup: (32, GQA_TG, 1)
    // Unpacks packed MLX affine K/V codes directly per token and scores all QRows
    // query rows with online softmax and optional inline causal masking.
    constexpr int EPT = D / 32;
    constexpr int K_ROW_BYTES = (D * K_BITS) / 8;
    constexpr int V_ROW_BYTES = (D * V_BITS) / 8;
    constexpr int K_GROUPS = D / K_GS;
    constexpr int V_GROUPS = D / V_GS;

    const int gx = int(threadgroup_position_in_grid.x);
    const int kvh = gx / GQA_CHUNKS;
    const int gqa_chunk = gx % GQA_CHUNKS;
    const int batch = int(threadgroup_position_in_grid.y);
    const int block_idx = int(threadgroup_position_in_grid.z);
    const int lane = int(thread_index_in_simdgroup);
    const int g_local = int(simdgroup_index_in_threadgroup);
    const int g = gqa_chunk * GQA_TG + g_local;
    if (g >= GQA) return;

    const int hq = kvh * GQA + g;
    const int visible = params_i32[0];
    const int k_cap = params_i32[1];
    const float sc = scale_buf[0];

    const size_t bh = size_t(batch) * uint(HKV) + uint(kvh);
    const size_t bqh = size_t(batch) * uint(HKV * GQA) + uint(hq);

    const device uint8_t* k_pk = (const device uint8_t*)k_weight + bh * size_t(k_cap) * size_t(K_ROW_BYTES);
    const device S* k_sc = k_scales + bh * size_t(k_cap) * size_t(K_GROUPS);
    const device S* k_bi = k_biases + bh * size_t(k_cap) * size_t(K_GROUPS);

    const device uint8_t* v_pk = (const device uint8_t*)v_weight + bh * size_t(k_cap) * size_t(V_ROW_BYTES);
    const device S* v_sc = v_scales + bh * size_t(k_cap) * size_t(V_GROUPS);
    const device S* v_bi = v_biases + bh * size_t(k_cap) * size_t(V_GROUPS);

    float q_reg[QROWS][EPT];
    for (int r = 0; r < QROWS; ++r) {
        const device T* qp = queries + (bqh * uint(QROWS) + uint(r)) * uint(D) + uint(lane * EPT);
        for (int i = 0; i < EPT; ++i) {
            q_reg[r][i] = float(qp[i]) * sc;
        }
    }

    float o[QROWS][EPT];
    float max_s[QROWS];
    float sum_e[QROWS];
    for (int r = 0; r < QROWS; ++r) {
        max_s[r] = -INFINITY;
        sum_e[r] = 0.0f;
        for (int i = 0; i < EPT; ++i) o[r][i] = 0.0f;
    }

    const int d_base = lane * EPT;
    for (int t = block_idx; t < visible; t += BLOCKS) {
        const device uint8_t* kb = k_pk + size_t(t) * size_t(K_ROW_BYTES);
        const device S* ks_row = k_sc + size_t(t) * size_t(K_GROUPS);
        const device S* kb_row = k_bi + size_t(t) * size_t(K_GROUPS);
        float k_el[EPT];
        for (int i = 0; i < EPT; ++i) {
            const int d = d_base + i;
            const int grp = d / K_GS;
            const uint code = qkv_unpack_code<K_BITS>(kb, d);
            k_el[i] = float(ks_row[grp]) * float(code) + float(kb_row[grp]);
        }

        const device uint8_t* vb = v_pk + size_t(t) * size_t(V_ROW_BYTES);
        const device S* vs_row = v_sc + size_t(t) * size_t(V_GROUPS);
        const device S* vb_row = v_bi + size_t(t) * size_t(V_GROUPS);
        float v_el[EPT];
        for (int i = 0; i < EPT; ++i) {
            const int d = d_base + i;
            const int grp = d / V_GS;
            const uint code = qkv_unpack_code<V_BITS>(vb, d);
            v_el[i] = float(vs_row[grp]) * float(code) + float(vb_row[grp]);
        }

        // Causal visibility: row r sits at global position (visible - QROWS + r)
        const int first_row = CAUSAL ? (t - (visible - QROWS)) : 0;
        for (int r = 0; r < QROWS; ++r) {
            float dot = 0.0f;
            for (int i = 0; i < EPT; ++i) dot = fma(q_reg[r][i], k_el[i], dot);
            float score = simd_sum(dot);
            if (r >= first_row) {
                float nm = max(max_s[r], score);
                float factor = (max_s[r] == -INFINITY) ? 0.0f : metal::fast::exp(max_s[r] - nm);
                float ex = metal::fast::exp(score - nm);
                max_s[r] = nm;
                sum_e[r] = sum_e[r] * factor + ex;
                for (int i = 0; i < EPT; ++i) {
                    o[r][i] = fma(ex, v_el[i], o[r][i] * factor);
                }
            }
        }
    }

    for (int r = 0; r < QROWS; ++r) {
        const size_t row_out = bqh * uint(QROWS) + uint(r);
        const size_t slot = row_out * uint(BLOCKS) + uint(block_idx);
        if (lane == 0) {
            out_sums[slot] = sum_e[r];
            out_maxs[slot] = max_s[r];
        }
        for (int i = 0; i < EPT; ++i) {
            out_acc[slot * uint(D) + uint(d_base + i)] = o[r][i];
        }
    }
"#;

const QUANT_KV_SDPA_PASS2_SOURCE: &str = r#"
    constexpr int EPT = D / 32;
    const size_t row = size_t(threadgroup_position_in_grid.x);
    const int lane = int(thread_index_in_simdgroup);

    float m = -INFINITY;
    for (int b = 0; b < BLOCKS; ++b) {
        m = max(m, in_maxs[row * uint(BLOCKS) + uint(b)]);
    }
    float s = 0.0f;
    float o[EPT];
    for (int i = 0; i < EPT; ++i) o[i] = 0.0f;
    for (int b = 0; b < BLOCKS; ++b) {
        const size_t slot = row * uint(BLOCKS) + uint(b);
        const float mb = in_maxs[slot];
        const float f = (mb == -INFINITY) ? 0.0f : metal::fast::exp(mb - m);
        s += f * in_sums[slot];
        for (int i = 0; i < EPT; ++i) {
            o[i] += f * in_acc[slot * uint(D) + uint(lane * EPT + i)];
        }
    }
    const float inv = (s == 0.0f) ? 0.0f : (1.0f / s);
    for (int i = 0; i < EPT; ++i) {
        out[row * uint(D) + uint(lane * EPT + i)] = static_cast<T>(o[i] * inv);
    }
"#;

static QUANT_KV_PASS1_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();
static QUANT_KV_SPARSE_PASS1_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();
static QUANT_KV_PASS2_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

const QUANT_KV_SPARSE_SDPA_PASS1_SOURCE: &str = r#"
    // Grid: (Hkv * GQA_CHUNKS * 32, B * QRows * GQA_TG, BLOCKS)
    // Threadgroup: (32, GQA_TG, 1)
    // Direct-index sparse quantized KV SDPA pass 1:
    // Cooperatively unpacks tiles of TT selected packed affine K/V tokens per
    // (row = b * QRows + qr, kvh, block_idx) into threadgroup memory, then all
    // GQA_TG query heads score against the unpacked tile with online softmax.
    constexpr int EPT = D / 32;
    constexpr int K_ROW_BYTES = (D * K_BITS) / 8;
    constexpr int V_ROW_BYTES = (D * V_BITS) / 8;
    constexpr int K_GROUPS = D / K_GS;
    constexpr int V_GROUPS = D / V_GS;

    threadgroup float ks[TT * D];
    threadgroup float vs[TT * D];
    threadgroup int tv[TT];

    const int gx = int(threadgroup_position_in_grid.x);
    const int kvh = gx / GQA_CHUNKS;
    const int gqa_chunk = gx % GQA_CHUNKS;
    const int row = int(threadgroup_position_in_grid.y);
    const int block_idx = int(threadgroup_position_in_grid.z);

    const int lane = int(thread_index_in_simdgroup);
    const int g_local = int(simdgroup_index_in_threadgroup);
    const int g = gqa_chunk * GQA_TG + g_local;
    const bool valid_head = (g < GQA);
    const int tid = g_local * 32 + lane;
    const int nthreads = 32 * GQA_TG;

    const int kv_len = params_i32[0];
    const int k_cap = params_i32[1];
    const int v_cap = params_i32[2];
    const int max_sel = params_i32[3];
    const int q_rows = params_i32[4];
    const float sc = scale_buf[0];

    const int batch = row / q_rows;
    const int qr = row - batch * q_rows;
    const int hq = kvh * GQA + g;

    const size_t bh = size_t(batch) * uint(HKV) + uint(kvh);
    const device uint8_t* k_pk = (const device uint8_t*)k_weight + bh * size_t(k_cap) * size_t(K_ROW_BYTES);
    const device S* k_sc = k_scales + bh * size_t(k_cap) * size_t(K_GROUPS);
    const device S* k_bi = k_biases + bh * size_t(k_cap) * size_t(K_GROUPS);

    const device uint8_t* v_pk = (const device uint8_t*)v_weight + bh * size_t(v_cap) * size_t(V_ROW_BYTES);
    const device S* v_sc = v_scales + bh * size_t(v_cap) * size_t(V_GROUPS);
    const device S* v_bi = v_biases + bh * size_t(v_cap) * size_t(V_GROUPS);

    const device int* tl = token_indices + size_t(row) * size_t(max_sel);
    const int raw_count = token_counts[row];
    const int count = clamp(raw_count, 0, max_sel);
    const int per_part = (count + BLOCKS - 1) / BLOCKS;
    const int t0 = block_idx * per_part;
    const int t1 = min(count, t0 + per_part);

    const int d_base = lane * EPT;
    float q_reg[EPT];
    if (valid_head) {
        const size_t bqh = size_t(batch) * uint(HKV * GQA) + uint(hq);
        const device T* qp = queries + (bqh * uint(q_rows) + uint(qr)) * uint(D) + uint(d_base);
        for (int i = 0; i < EPT; ++i) {
            q_reg[i] = float(qp[i]) * sc;
        }
    } else {
        for (int i = 0; i < EPT; ++i) q_reg[i] = 0.0f;
    }

    float m = -INFINITY;
    float s = 0.0f;
    float o[EPT];
    for (int i = 0; i < EPT; ++i) o[i] = 0.0f;

    for (int base = t0; base < t1; base += TT) {
        const int nt = min(TT, t1 - base);
        if (tid < nt) {
            const int pos = tl[base + tid];
            tv[tid] = (pos >= 0 && pos < kv_len) ? pos : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int e = tid; e < nt * D; e += nthreads) {
            const int j = e / D;
            const int d = e - j * D;
            const int kv_pos = tv[j];
            if (kv_pos >= 0) {
                const device uint8_t* kb = k_pk + size_t(kv_pos) * size_t(K_ROW_BYTES);
                const device S* ks_row = k_sc + size_t(kv_pos) * size_t(K_GROUPS);
                const device S* kb_row = k_bi + size_t(kv_pos) * size_t(K_GROUPS);
                const int k_grp = d / K_GS;
                const uint k_code = qkv_unpack_code<K_BITS>(kb, d);
                ks[e] = float(ks_row[k_grp]) * float(k_code) + float(kb_row[k_grp]);

                const device uint8_t* vb = v_pk + size_t(kv_pos) * size_t(V_ROW_BYTES);
                const device S* vs_row = v_sc + size_t(kv_pos) * size_t(V_GROUPS);
                const device S* vb_row = v_bi + size_t(kv_pos) * size_t(V_GROUPS);
                const int v_grp = d / V_GS;
                const uint v_code = qkv_unpack_code<V_BITS>(vb, d);
                vs[e] = float(vs_row[v_grp]) * float(v_code) + float(vb_row[v_grp]);
            } else {
                ks[e] = 0.0f;
                vs[e] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_head) {
            float scs[TT];
            float cm = m;
            for (int j = 0; j < nt; ++j) {
                if (tv[j] < 0) {
                    scs[j] = -INFINITY;
                    continue;
                }
                float dot = 0.0f;
                const int off = j * D + d_base;
                for (int i = 0; i < EPT; ++i) {
                    dot = fma(q_reg[i], ks[off + i], dot);
                }
                scs[j] = simd_sum(dot);
                cm = max(cm, scs[j]);
            }
            if (cm != -INFINITY) {
                const float f = (m == -INFINITY) ? 0.0f : metal::fast::exp(m - cm);
                s *= f;
                for (int i = 0; i < EPT; ++i) o[i] *= f;
                for (int j = 0; j < nt; ++j) {
                    if (scs[j] == -INFINITY) continue;
                    const float ex = metal::fast::exp(scs[j] - cm);
                    s += ex;
                    const int off = j * D + d_base;
                    for (int i = 0; i < EPT; ++i) {
                        o[i] = fma(ex, vs[off + i], o[i]);
                    }
                }
                m = cm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_head) {
        const size_t bqh = size_t(batch) * uint(HKV * GQA) + uint(hq);
        const size_t row_out = bqh * uint(q_rows) + uint(qr);
        const size_t slot = row_out * uint(BLOCKS) + uint(block_idx);
        if (lane == 0) {
            out_sums[slot] = s;
            out_maxs[slot] = m;
        }
        for (int i = 0; i < EPT; ++i) {
            out_acc[slot * uint(D) + uint(d_base + i)] = o[i];
        }
    }
"#;

fn get_quant_kv_sparse_pass1_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = QUANT_KV_SPARSE_PASS1_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_quant_kv_sparse_sdpa_pass1",
            &[
                "queries",
                "k_weight",
                "k_scales",
                "k_biases",
                "v_weight",
                "v_scales",
                "v_biases",
                "token_indices",
                "token_counts",
                "params_i32",
                "scale_buf",
            ],
            &["out_acc", "out_sums", "out_maxs"],
            QUANT_KV_SPARSE_SDPA_PASS1_SOURCE,
            QUANT_KV_UNPACK_HEADER,
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_quant_kv_pass1_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = QUANT_KV_PASS1_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_quant_kv_sdpa_pass1",
            &[
                "queries",
                "k_weight",
                "k_scales",
                "k_biases",
                "v_weight",
                "v_scales",
                "v_biases",
                "params_i32",
                "scale_buf",
            ],
            &["out_acc", "out_sums", "out_maxs"],
            QUANT_KV_SDPA_PASS1_SOURCE,
            QUANT_KV_UNPACK_HEADER,
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_quant_kv_pass2_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = QUANT_KV_PASS2_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_quant_kv_sdpa_pass2",
            &["in_acc", "in_sums", "in_maxs"],
            &["out"],
            QUANT_KV_SDPA_PASS2_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// 2-Pass Fused Quantized KV Scaled Dot-Product Attention Metal kernel:
/// directly unpacks MLX affine-quantized K (`k_bits`, `group_size`) and V
/// (`v_bits`, `group_size`) per group inside the kernel to compute `QK^T` and `PV`
/// without materializing dequantized BF16/FP16 history KV tensors.
///
/// - `queries`: `[B, Hq, QRows, D]` (`F16`/`BF16`/`F32`)
/// - `k_quant`, `v_quant`: active quantized KV tensors (`weight: [B, Hkv, kv_len, packed_D]`,
///   `scales`/`biases: [B, Hkv, kv_len, D / group_size]`)
/// - `k_bits`, `v_bits`: `2 | 3 | 4 | 5 | 6 | 8` (supports asymmetric K/V bit widths!)
/// - `group_size`: `32 | 64 | 128` (`D % group_size == 0`)
/// - `scale`: attention scale (`1 / sqrt(D)`)
/// - `causal`: if `true` and `QRows > 1`, applies causal mask assuming queries align to
///   the trailing `QRows` positions of `0..kv_len`.
///
/// Returns `[B, Hq, QRows, D]` in `queries.dtype()`.
#[allow(non_snake_case, clippy::too_many_arguments)]
pub fn quantized_kv_sdpa(
    queries: &MlxArray,
    k_quant: &QuantizedTensor,
    v_quant: &QuantizedTensor,
    k_bits: i32,
    v_bits: i32,
    group_size: i32,
    scale: f32,
    causal: bool,
) -> Result<MlxArray, MlxError> {
    let kv_len = k_quant.weight.dim(2);
    quantized_kv_sdpa_with_visible(
        queries, k_quant, v_quant, kv_len, k_bits, v_bits, group_size, scale, causal,
    )
}

/// Same as [`quantized_kv_sdpa`], but accepts preallocated backing cache buffers
/// of physical length `capacity >= visible_len` and reads only `[0..visible_len)`
/// directly without slicing/copying the cache buffer.
#[allow(non_snake_case, clippy::too_many_arguments)]
pub fn quantized_kv_sdpa_with_visible(
    queries: &MlxArray,
    k_quant: &QuantizedTensor,
    v_quant: &QuantizedTensor,
    visible_len: i32,
    k_bits: i32,
    v_bits: i32,
    group_size: i32,
    scale: f32,
    causal: bool,
) -> Result<MlxArray, MlxError> {
    let q_shape = queries.shape();
    let kw_shape = k_quant.weight.shape();
    if q_shape.len() != 4 || kw_shape.len() != 4 {
        return Err(MlxError::ShapeMismatch(format!(
            "quantized_kv_sdpa expects 4D q={q_shape:?}, k_weight={kw_shape:?}"
        )));
    }
    let (B, Hq, QRows, D) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let (Hkv, k_cap) = (kw_shape[1], kw_shape[2]);
    let kv_len = visible_len.min(k_cap);
    if kw_shape[0] != B || Hq % Hkv != 0 {
        return Err(MlxError::ShapeMismatch(format!(
            "quantized_kv_sdpa incompatible shapes: q={q_shape:?}, k_weight={kw_shape:?}"
        )));
    }
    let dtype = queries.dtype();
    if B == 0 || QRows == 0 || kv_len <= 0 {
        return MlxArray::zeros(&[B, Hq, QRows, D], dtype);
    }

    let bits_ok = matches!(k_bits, 2 | 3 | 4 | 5 | 6 | 8) && matches!(v_bits, 2 | 3 | 4 | 5 | 6 | 8);
    let gs_ok = matches!(group_size, 32 | 64 | 128) && D % group_size == 0;
    let biases_ok = k_quant.biases.is_some() && v_quant.biases.is_some();
    let scale_dtype = k_quant.scales.dtype();

    if metal_is_available()
        && bits_ok
        && gs_ok
        && biases_ok
        && D >= 32
        && D % 32 == 0
        && D <= 256
        && matches!(dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
        && matches!(scale_dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
    {
        // For prefill `QRows > 8`, tile over 8-row query chunks directly against the
        // preallocated backing buffer (zero slice/copy!).
        if QRows > 8 {
            let mut chunks = Vec::new();
            let mut start = 0;
            while start < QRows {
                let end = (start + 8).min(QRows);
                let q_chunk = queries.slice_axis(2, start, end)?;
                let visible_end = if causal {
                    kv_len - (QRows - end)
                } else {
                    kv_len
                };
                chunks.push(quantized_kv_sdpa_with_visible(
                    &q_chunk, k_quant, v_quant, visible_end, k_bits, v_bits, group_size, scale,
                    causal,
                )?);
                start = end;
            }
            let refs: Vec<&MlxArray> = chunks.iter().collect();
            return ops::concatenate(&refs, 2);
        }

        let gqa = Hq / Hkv;
        let gqa_tg = gqa.min(8);
        let gqa_chunks = (gqa + gqa_tg - 1) / gqa_tg;
        let blocks = if kv_len >= 512 {
            32
        } else if kv_len >= 128 {
            16
        } else if kv_len >= 32 {
            8
        } else {
            1
        };

        let k_s = k_quant.scales.clone();
        let k_b = k_quant.biases.as_ref().unwrap().astype(scale_dtype)?;
        let v_s = v_quant.scales.astype(scale_dtype)?;
        let v_b = v_quant.biases.as_ref().unwrap().astype(scale_dtype)?;
        let params_i32 = MlxArray::from_slice_i32(&[kv_len, k_cap], &[2])?;
        let scale_buf = MlxArray::from_slice_f32(&[scale], &[1])?;

        let total_q_rows = B * Hq * QRows;
        let p1 = get_quant_kv_pass1_kernel()?;
        let p1_outs = p1.apply(
            &[
                queries,
                &k_quant.weight,
                &k_s,
                &k_b,
                &v_quant.weight,
                &v_s,
                &v_b,
                &params_i32,
                &scale_buf,
            ],
            &[
                &[total_q_rows, blocks, D],
                &[total_q_rows, blocks],
                &[total_q_rows, blocks],
            ],
            &[Dtype::Float32, Dtype::Float32, Dtype::Float32],
            (Hkv * gqa_chunks * 32, B * gqa_tg, blocks),
            (32, gqa_tg, 1),
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("S", TemplateArg::Dtype(scale_dtype)),
                ("D", TemplateArg::Int(D)),
                ("HKV", TemplateArg::Int(Hkv)),
                ("GQA", TemplateArg::Int(gqa)),
                ("GQA_TG", TemplateArg::Int(gqa_tg)),
                ("GQA_CHUNKS", TemplateArg::Int(gqa_chunks)),
                ("QROWS", TemplateArg::Int(QRows)),
                ("BLOCKS", TemplateArg::Int(blocks)),
                ("K_BITS", TemplateArg::Int(k_bits)),
                ("V_BITS", TemplateArg::Int(v_bits)),
                ("K_GS", TemplateArg::Int(group_size)),
                ("V_GS", TemplateArg::Int(group_size)),
                ("CAUSAL", TemplateArg::Bool(causal && QRows > 1)),
            ],
            None,
            false,
        )?;
        let p2 = get_quant_kv_pass2_kernel()?;
        let mut outs = p2.apply(
            &[&p1_outs[0], &p1_outs[1], &p1_outs[2]],
            &[&[B, Hq, QRows, D]],
            &[dtype],
            (total_q_rows * 32, 1, 1),
            (32, 1, 1),
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("D", TemplateArg::Int(D)),
                ("BLOCKS", TemplateArg::Int(blocks)),
            ],
            None,
            false,
        )?;
        return Ok(outs.pop().unwrap());
    }

    // Fallback: slice visible prefix, dequantize, and run stock SDPA
    let k_w = k_quant.weight.slice_axis(2, 0, kv_len)?;
    let k_s = k_quant.scales.slice_axis(2, 0, kv_len)?;
    let k_b = k_quant
        .biases
        .as_ref()
        .map(|b| b.slice_axis(2, 0, kv_len))
        .transpose()?;
    let v_w = v_quant.weight.slice_axis(2, 0, kv_len)?;
    let v_s = v_quant.scales.slice_axis(2, 0, kv_len)?;
    let v_b = v_quant
        .biases
        .as_ref()
        .map(|b| b.slice_axis(2, 0, kv_len))
        .transpose()?;
    let k_deq = ops::dequantize(
        &k_w,
        &k_s,
        k_b.as_ref(),
        Some(group_size),
        Some(k_bits),
        "affine",
        Some(dtype),
    )?;
    let v_deq = ops::dequantize(
        &v_w,
        &v_s,
        v_b.as_ref(),
        Some(group_size),
        Some(v_bits),
        "affine",
        Some(dtype),
    )?;
    let mask_mode = if causal && QRows > 1 { "causal" } else { "" };
    crate::fast::scaled_dot_product_attention(queries, &k_deq, &v_deq, scale, mask_mode, None, None)
}

/// 2-Pass Direct-Index Sparse Fused Quantized KV Scaled Dot-Product Attention Metal kernel:
/// directly indexes packed affine-quantized `k_quant`/`v_quant` backing buffers using
/// per-row `token_indices: [B, QRows, M]` (`Int32`/`UInt32`) and optional
/// `token_counts: [B, QRows]` (`Int32`/`UInt32`) with ZERO `take_axis` KV gather copies
/// and ZERO full-history `ops::dequantize` allocations!
///
/// Supports arbitrary `QRows` (Decode `S=1`, MTP Verify `S=2..9`, Chunked Prefill `S=512+`)
/// via automatic `QRows` chunk tiling (`<= 64` rows per launch).
#[allow(non_snake_case, clippy::too_many_arguments)]
pub fn quantized_kv_sparse_sdpa_with_visible(
    queries: &MlxArray,
    k_quant: &QuantizedTensor,
    v_quant: &QuantizedTensor,
    visible_len: i32,
    token_indices: &MlxArray,
    token_counts: Option<&MlxArray>,
    k_bits: i32,
    v_bits: i32,
    group_size: i32,
    scale: f32,
) -> Result<MlxArray, MlxError> {
    let q_shape = queries.shape();
    let kw_shape = k_quant.weight.shape();
    let vw_shape = v_quant.weight.shape();
    let idx_shape = token_indices.shape();
    if q_shape.len() != 4 || kw_shape.len() != 4 || vw_shape.len() != 4 || idx_shape.len() != 3 {
        return Err(MlxError::ShapeMismatch(format!(
            "quantized_kv_sparse_sdpa_with_visible expects q=[B,Hq,QRows,D], k/v=[B,Hkv,cap,packed], indices=[B,QRows,M], got q={q_shape:?}, k={kw_shape:?}, v={vw_shape:?}, idx={idx_shape:?}"
        )));
    }
    let (B, Hq, QRows, D) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let (Hkv, k_cap) = (kw_shape[1], kw_shape[2]);
    let v_cap = vw_shape[2];
    let M = idx_shape[2];
    let kv_len = visible_len.min(k_cap).min(v_cap);
    if kw_shape[0] != B
        || vw_shape[0] != B
        || vw_shape[1] != Hkv
        || Hq % Hkv != 0
        || idx_shape[0] != B
        || idx_shape[1] != QRows
    {
        return Err(MlxError::ShapeMismatch(format!(
            "quantized_kv_sparse_sdpa_with_visible incompatible shapes: q={q_shape:?}, k={kw_shape:?}, v={vw_shape:?}, idx={idx_shape:?}"
        )));
    }
    if !matches!(token_indices.dtype(), Dtype::Int32 | Dtype::UInt32) {
        return Err(MlxError::InvalidArg(format!(
            "quantized_kv_sparse_sdpa_with_visible requires Int32/UInt32 token_indices, got {:?}",
            token_indices.dtype()
        )));
    }
    if let Some(cnt) = token_counts {
        if cnt.shape() != [B, QRows] {
            return Err(MlxError::ShapeMismatch(format!(
                "quantized_kv_sparse_sdpa_with_visible token_counts shape {:?} != [{B}, {QRows}]",
                cnt.shape()
            )));
        }
        if !matches!(cnt.dtype(), Dtype::Int32 | Dtype::UInt32) {
            return Err(MlxError::InvalidArg(format!(
                "quantized_kv_sparse_sdpa_with_visible requires Int32/UInt32 token_counts, got {:?}",
                cnt.dtype()
            )));
        }
    }

    let dtype = queries.dtype();
    if B == 0 || QRows == 0 || kv_len <= 0 || M <= 0 {
        return MlxArray::zeros(&[B, Hq, QRows, D], dtype);
    }

    let idx_i32 = if token_indices.dtype() == Dtype::Int32 {
        token_indices.clone()
    } else {
        token_indices.astype(Dtype::Int32)?
    };
    let counts_i32 = match token_counts {
        Some(c) if c.dtype() == Dtype::Int32 => c.clone(),
        Some(c) => c.astype(Dtype::Int32)?,
        None => MlxArray::from_slice_i32(&vec![M; (B * QRows) as usize], &[B, QRows])?,
    };

    let bits_ok = matches!(k_bits, 2 | 3 | 4 | 5 | 6 | 8) && matches!(v_bits, 2 | 3 | 4 | 5 | 6 | 8);
    let gs_ok = matches!(group_size, 32 | 64 | 128) && D % group_size == 0;
    let biases_ok = k_quant.biases.is_some() && v_quant.biases.is_some();
    let scale_dtype = k_quant.scales.dtype();

    if metal_is_available()
        && bits_ok
        && gs_ok
        && biases_ok
        && D >= 32
        && D % 32 == 0
        && D <= 256
        && matches!(dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
        && matches!(scale_dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
    {
        // Tile large `QRows` (e.g. Chunked Prefill S=512) into <= 64-row chunks to bound
        // Pass 1 intermediate accumulator memory (`<= 8 MB`) while saturating the GPU.
        const Q_TILE: i32 = 64;
        if QRows > Q_TILE {
            let mut chunks = Vec::new();
            let mut start = 0;
            while start < QRows {
                let end = (start + Q_TILE).min(QRows);
                let q_chunk = queries.slice_axis(2, start, end)?;
                let idx_chunk = idx_i32.slice_axis(1, start, end)?;
                let cnt_chunk = counts_i32.slice_axis(1, start, end)?;
                chunks.push(quantized_kv_sparse_sdpa_with_visible(
                    &q_chunk,
                    k_quant,
                    v_quant,
                    kv_len,
                    &idx_chunk,
                    Some(&cnt_chunk),
                    k_bits,
                    v_bits,
                    group_size,
                    scale,
                )?);
                start = end;
            }
            let refs: Vec<&MlxArray> = chunks.iter().collect();
            return ops::concatenate(&refs, 2);
        }

        let gqa = Hq / Hkv;
        let gqa_tg = gqa.min(8);
        let gqa_chunks = (gqa + gqa_tg - 1) / gqa_tg;
        let total_rows = B * QRows;
        let blocks = if total_rows == 1 {
            if M >= 1024 {
                32
            } else if M >= 256 {
                16
            } else if M >= 64 {
                8
            } else {
                1
            }
        } else if total_rows <= 16 {
            if M >= 512 {
                16
            } else if M >= 128 {
                8
            } else if M >= 32 {
                4
            } else {
                1
            }
        } else if M >= 512 {
            4
        } else if M >= 128 {
            2
        } else {
            1
        };
        let tt = 8i32;

        let k_s = k_quant.scales.clone();
        let k_b = k_quant.biases.as_ref().unwrap().astype(scale_dtype)?;
        let v_s = v_quant.scales.astype(scale_dtype)?;
        let v_b = v_quant.biases.as_ref().unwrap().astype(scale_dtype)?;
        let params_i32 = MlxArray::from_slice_i32(&[kv_len, k_cap, v_cap, M, QRows], &[5])?;
        let scale_buf = MlxArray::from_slice_f32(&[scale], &[1])?;

        let total_q_rows = B * Hq * QRows;
        let p1 = get_quant_kv_sparse_pass1_kernel()?;
        let p1_outs = p1.apply(
            &[
                queries,
                &k_quant.weight,
                &k_s,
                &k_b,
                &v_quant.weight,
                &v_s,
                &v_b,
                &idx_i32,
                &counts_i32,
                &params_i32,
                &scale_buf,
            ],
            &[
                &[total_q_rows, blocks, D],
                &[total_q_rows, blocks],
                &[total_q_rows, blocks],
            ],
            &[Dtype::Float32, Dtype::Float32, Dtype::Float32],
            (Hkv * gqa_chunks * 32, total_rows * gqa_tg, blocks),
            (32, gqa_tg, 1),
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("S", TemplateArg::Dtype(scale_dtype)),
                ("D", TemplateArg::Int(D)),
                ("HKV", TemplateArg::Int(Hkv)),
                ("GQA", TemplateArg::Int(gqa)),
                ("GQA_TG", TemplateArg::Int(gqa_tg)),
                ("GQA_CHUNKS", TemplateArg::Int(gqa_chunks)),
                ("BLOCKS", TemplateArg::Int(blocks)),
                ("K_BITS", TemplateArg::Int(k_bits)),
                ("V_BITS", TemplateArg::Int(v_bits)),
                ("K_GS", TemplateArg::Int(group_size)),
                ("V_GS", TemplateArg::Int(group_size)),
                ("TT", TemplateArg::Int(tt)),
            ],
            None,
            false,
        )?;
        let p2 = get_quant_kv_pass2_kernel()?;
        let mut outs = p2.apply(
            &[&p1_outs[0], &p1_outs[1], &p1_outs[2]],
            &[&[B, Hq, QRows, D]],
            &[dtype],
            (total_q_rows * 32, 1, 1),
            (32, 1, 1),
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("D", TemplateArg::Int(D)),
                ("BLOCKS", TemplateArg::Int(blocks)),
            ],
            None,
            false,
        )?;
        return Ok(outs.pop().unwrap());
    }

    // Non-Metal / unsupported bit-width fallback: dequantize visible prefix + sparse GQA
    let k_w = k_quant.weight.slice_axis(2, 0, kv_len)?;
    let k_s = k_quant.scales.slice_axis(2, 0, kv_len)?;
    let k_b = k_quant
        .biases
        .as_ref()
        .map(|b| b.slice_axis(2, 0, kv_len))
        .transpose()?;
    let v_w = v_quant.weight.slice_axis(2, 0, kv_len)?;
    let v_s = v_quant.scales.slice_axis(2, 0, kv_len)?;
    let v_b = v_quant
        .biases
        .as_ref()
        .map(|b| b.slice_axis(2, 0, kv_len))
        .transpose()?;
    let k_deq = ops::dequantize(
        &k_w,
        &k_s,
        k_b.as_ref(),
        Some(group_size),
        Some(k_bits),
        "affine",
        Some(dtype),
    )?;
    let v_deq = ops::dequantize(
        &v_w,
        &v_s,
        v_b.as_ref(),
        Some(group_size),
        Some(v_bits),
        "affine",
        Some(dtype),
    )?;
    sparse_gqa_attention(queries, &k_deq, &v_deq, &idx_i32, Some(&counts_i32), scale, None)
}

// ============================================================================
// 3. Exact 4.5 bpw NVFP4 KV Cache Dispatchers (GQA8 & GQA12 Independent Kernels)
// ============================================================================

fn record_nvfp4_dispatch(gqa_ratio: i32) {
    match gqa_ratio {
        8 => record_dispatch(KernelId::Nvfp4KvGqa8),
        12 => record_dispatch(KernelId::Nvfp4KvGqa12),
        _ => {}
    }
}

/// Quantizes `k_in`, `v_in` (`[B, Hkv, S, D]`) into exact 4.5 bpw NVFP4 storage
/// (8B packed FP4 E2M1 codes + 1B FP8 E4M3 scale per 16 values, NO global scale)
/// using the independent GQA8 or GQA12 Metal 3.2 kernel.
pub fn nvfp4_kv_write(
    k_in: &MlxArray,
    v_in: &MlxArray,
    gqa_ratio: i32,
) -> Result<(Nvfp4Tensor, Nvfp4Tensor), MlxError> {
    let (kc, ks, vc, vs) = nvfp4_kv_write_prim(k_in, v_in, gqa_ratio)?;
    record_nvfp4_dispatch(gqa_ratio);
    Ok((
        Nvfp4Tensor {
            codes: kc,
            scales: ks,
        },
        Nvfp4Tensor {
            codes: vc,
            scales: vs,
        },
    ))
}

/// Dense 2-pass exact 4.5 bpw NVFP4 KV SDPA using independent GQA8 (`16Q/2KV/256D`)
/// or GQA12 (`24Q/2KV/256D`) kernels directly on packed buffers.
#[allow(clippy::too_many_arguments)]
pub fn nvfp4_kv_sdpa(
    queries: &MlxArray,
    k_buf: &Nvfp4Tensor,
    v_buf: &Nvfp4Tensor,
    visible: i32,
    gqa_ratio: i32,
    scale: f32,
    causal: bool,
    ancestors_mask: Option<&MlxArray>,
) -> Result<MlxArray, MlxError> {
    let out = nvfp4_kv_attend_prim(
        queries,
        &k_buf.codes,
        &k_buf.scales,
        &v_buf.codes,
        &v_buf.scales,
        None,
        None,
        ancestors_mask,
        visible,
        gqa_ratio,
        scale,
        causal,
    )?;
    record_nvfp4_dispatch(gqa_ratio);
    Ok(out)
}

/// Direct-index sparse 2-pass exact 4.5 bpw NVFP4 KV SDPA using independent GQA8
/// or GQA12 kernels (reads selected `token_indices` directly from packed 4.5 bpw buffers).
#[allow(clippy::too_many_arguments)]
pub fn nvfp4_kv_sparse_sdpa(
    queries: &MlxArray,
    k_buf: &Nvfp4Tensor,
    v_buf: &Nvfp4Tensor,
    visible: i32,
    token_indices: &MlxArray,
    token_counts: Option<&MlxArray>,
    gqa_ratio: i32,
    scale: f32,
) -> Result<MlxArray, MlxError> {
    let idx_i32 = if token_indices.dtype() == Dtype::Int32 {
        token_indices.clone()
    } else {
        token_indices.astype(Dtype::Int32)?
    };
    let counts_i32 = match token_counts {
        Some(c) if c.dtype() == Dtype::Int32 => Some(c.clone()),
        Some(c) => Some(c.astype(Dtype::Int32)?),
        None => None,
    };
    let out = nvfp4_kv_attend_prim(
        queries,
        &k_buf.codes,
        &k_buf.scales,
        &v_buf.codes,
        &v_buf.scales,
        Some(&idx_i32),
        counts_i32.as_ref(),
        None,
        visible,
        gqa_ratio,
        scale,
        false,
    )?;
    record_nvfp4_dispatch(gqa_ratio);
    Ok(out)
}

/// Compacts accepted speculative verify rows directly inside packed 4.5 bpw NVFP4 buffers.
pub fn nvfp4_kv_commit(
    k_buf: &Nvfp4Tensor,
    v_buf: &Nvfp4Tensor,
    accepted_rows: &[usize],
    base_offset: i32,
    gqa_ratio: i32,
) -> Result<(Nvfp4Tensor, Nvfp4Tensor), MlxError> {
    let rows_i32: Vec<i32> = accepted_rows.iter().map(|&r| r as i32).collect();
    let acc_arr = MlxArray::from_slice_i32(&rows_i32, &[rows_i32.len() as i32])?;
    let (kc, ks, vc, vs) = nvfp4_kv_commit_prim(
        &k_buf.codes,
        &k_buf.scales,
        &v_buf.codes,
        &v_buf.scales,
        &acc_arr,
        base_offset,
        gqa_ratio,
    )?;
    record_nvfp4_dispatch(gqa_ratio);
    Ok((
        Nvfp4Tensor {
            codes: kc,
            scales: ks,
        },
        Nvfp4Tensor {
            codes: vc,
            scales: vs,
        },
    ))
}

/// Dequantizes packed 4.5 bpw NVFP4 codes + E4M3 scales into `out_dtype`.
pub fn nvfp4_kv_dequant(
    tensor: &Nvfp4Tensor,
    out_dtype: Dtype,
) -> Result<MlxArray, MlxError> {
    let dt_id = match out_dtype {
        Dtype::BFloat16 => 0,
        Dtype::Float16 => 1,
        Dtype::Float32 => 2,
        other => {
            return Err(MlxError::InvalidArg(format!(
                "nvfp4_kv_dequant supports BF16/FP16/F32, got {other:?}"
            )));
        }
    };
    nvfp4_kv_dequant_prim(&tensor.codes, &tensor.scales, dt_id)
}
