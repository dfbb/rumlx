// Baseline Metal 3.2 exact 4.5 bpw NVFP4 KV cache kernels compiled offline into
// `rumlx_mlx_base.metallib` (`-std=metal3.2 -mmacosx-version-min=15.0`, M1-M6 compatible).
//
// Exact 4.5 bpw storage layout (aligned with `3rd/splash/runtime/metal/kernels/common/kv_nvfp4.h`):
// - Each block of 16 consecutive head-dim elements holds:
//   - 8 bytes of packed FP4 E2M1 codes (`codes`: uint8 `[B, Hkv, T, D/2]`,
//     dim `2j` in low nibble, dim `2j+1` in high nibble; bit 3 is sign).
//   - 1 byte of FP8 E4M3 scale (`scales`: uint8 `[B, Hkv, T, D/16]`, NO global scale).
// - Total: (8 + 1) bytes = 72 bits per 16 values = EXACT 4.5 bits/weight.
//
// Independent GQA8 (`16Q/2KV/256D`, Qwen4-35B) and GQA12 (`24Q/2KV/256D`, Flash-Next)
// write / dense-read / sparse-read / path-commit kernels.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// ============================================================================
// Exact NVFP4 (FP4 E2M1 + per-16 FP8 E4M3 scale, no global scale) math
// ============================================================================

constant float NVFP4_MIDPOINTS[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
constant uint NVFP4_NAN_SCALE = 0x7Fu;

inline float nvfp4_scale_f32(float amax) {
  const float y = clamp(amax * (1.0f / 6.0f), 0x1p-9f, 448.0f);
  const uint exponent = max(as_type<uint>(y) >> 23, 127u - 6u) - 3u;
  const float quantum = as_type<float>(exponent << 23);
  const float inverse = as_type<float>((254u - exponent) << 23);
  return rint(y * inverse) * quantum;
}

inline uint nvfp4_scale_byte(float scale) {
  return uint(as_type<ushort>(half(scale * (1.0f / 256.0f)))) >> 7;
}

inline float nvfp4_scale_of(uint byte) {
  return float(as_type<half>(ushort((byte & 0x7Fu) << 7))) * 256.0f;
}

inline uint nvfp4_code_f32(float value, float scale) {
  const float magnitude = fabs(value);
  uint code = 0u;
#pragma unroll
  for (uint m = 0u; m < 7u; ++m) {
    code += uint((m & 1u) ? (magnitude >= NVFP4_MIDPOINTS[m] * scale)
                          : (magnitude > NVFP4_MIDPOINTS[m] * scale));
  }
  const uint neg = (as_type<uint>(value) & 0x80000000u) != 0u ? 1u : 0u;
  return (code != 0u && neg != 0u) ? (code | 8u) : code;
}

inline float nvfp4_dequant_code(uint code, float scale, bool is_nan) {
  if (is_nan) {
    return NAN;
  }
  const float mag = float(as_type<half>(ushort((code & 7u) << 9))) * 16384.0f;
  const float val = mag * scale;
  return (code & 8u) ? -val : val;
}

struct Nvfp4LaneOut {
  uint code;
  uint scale_byte;
};

inline Nvfp4LaneOut nvfp4_quantize_lane16(float value) {
  uint bits = as_type<uint>(value);
  uint nonfinite = ((bits & 0x7F800000u) == 0x7F800000u) ? 1u : 0u;
  float amax = nonfinite ? 0.0f : fabs(value);
#pragma unroll
  for (ushort mask = 8; mask > 0; mask >>= 1) {
    amax = max(amax, simd_shuffle_xor(amax, mask));
    nonfinite |= simd_shuffle_xor(nonfinite, mask);
  }
  const float scale = nvfp4_scale_f32(amax);
  const uint code = nvfp4_code_f32(value, scale);
  const uint sbyte = nonfinite ? NVFP4_NAN_SCALE : nvfp4_scale_byte(scale);
  return {code, sbyte};
}

// ============================================================================
// 1. NVFP4 KV Write / Quantize Kernel (GQA8 & GQA12 independent entry points)
// ============================================================================

struct Nvfp4WriteParams {
  int32_t B;
  int32_t Hkv;
  int32_t S;
  int32_t D;
};

template <typename T, int GQA_RATIO>
inline void nvfp4_kv_write_impl(
    const device T* k_in,
    const device T* v_in,
    device uchar* k_codes,
    device uchar* k_scales,
    device uchar* v_codes,
    device uchar* v_scales,
    constant Nvfp4WriteParams& params,
    uint3 group,
    uint tid) {
  (void)GQA_RATIO;
  const int t = int(group.x);
  const int hkv = int(group.y);
  const int b = int(group.z);
  const int D = params.D;
  if (t >= params.S || hkv >= params.Hkv || b >= params.B) {
    return;
  }

  const size_t row_idx = (size_t(b) * size_t(params.Hkv) + size_t(hkv)) * size_t(params.S) + size_t(t);
  const device T* kr = k_in + row_idx * size_t(D);
  const device T* vr = v_in + row_idx * size_t(D);
  device uchar* kc = k_codes + row_idx * size_t(D / 2);
  device uchar* ks = k_scales + row_idx * size_t(D / 16);
  device uchar* vc = v_codes + row_idx * size_t(D / 2);
  device uchar* vs = v_scales + row_idx * size_t(D / 16);

  for (int d = int(tid); d < D; d += 256) {
    const Nvfp4LaneOut kq = nvfp4_quantize_lane16(float(kr[d]));
    const Nvfp4LaneOut vq = nvfp4_quantize_lane16(float(vr[d]));
    const uint k_pair = simd_shuffle_xor(kq.code, 1);
    const uint v_pair = simd_shuffle_xor(vq.code, 1);
    if ((d & 1) == 0) {
      kc[d >> 1] = uchar(kq.code | (k_pair << 4));
      vc[d >> 1] = uchar(vq.code | (v_pair << 4));
    }
    if ((d & 15) == 0) {
      ks[d >> 4] = uchar(kq.scale_byte);
      vs[d >> 4] = uchar(vq.scale_byte);
    }
  }
}

#define DEFINE_NVFP4_WRITE_KERNEL(NAME, T, GQA_RATIO)                                      \
  kernel void NAME(                                                                        \
      const device T* k_in [[buffer(0)]],                                                  \
      const device T* v_in [[buffer(1)]],                                                  \
      device uchar* k_codes [[buffer(2)]],                                                 \
      device uchar* k_scales [[buffer(3)]],                                                \
      device uchar* v_codes [[buffer(4)]],                                                 \
      device uchar* v_scales [[buffer(5)]],                                                \
      constant Nvfp4WriteParams& params [[buffer(6)]],                                     \
      uint3 group [[threadgroup_position_in_grid]],                                        \
      uint tid [[thread_index_in_threadgroup]]) {                                          \
    nvfp4_kv_write_impl<T, GQA_RATIO>(                                                     \
        k_in, v_in, k_codes, k_scales, v_codes, v_scales, params, group, tid);             \
  }

DEFINE_NVFP4_WRITE_KERNEL(nvfp4_kv_write_gqa8_bf16, bfloat, 8)
DEFINE_NVFP4_WRITE_KERNEL(nvfp4_kv_write_gqa8_fp16, half, 8)
DEFINE_NVFP4_WRITE_KERNEL(nvfp4_kv_write_gqa8_f32, float, 8)
DEFINE_NVFP4_WRITE_KERNEL(nvfp4_kv_write_gqa12_bf16, bfloat, 12)
DEFINE_NVFP4_WRITE_KERNEL(nvfp4_kv_write_gqa12_fp16, half, 12)
DEFINE_NVFP4_WRITE_KERNEL(nvfp4_kv_write_gqa12_f32, float, 12)

// ============================================================================
// 2. NVFP4 KV Dense & Sparse SDPA Pass 1 + Pass 2 (GQA8 & GQA12 specialized)
// ============================================================================

constant uint NVFP4_ATTN_FLAG_CAUSAL = 1u << 0;
constant uint NVFP4_ATTN_FLAG_SPARSE = 1u << 1;
constant uint NVFP4_ATTN_FLAG_HAS_COUNTS = 1u << 2;
constant uint NVFP4_ATTN_FLAG_HAS_ANCESTORS = 1u << 3;

struct Nvfp4AttnParams {
  int32_t B;
  int32_t Hkv;
  int32_t S;
  int32_t visible;
  int32_t k_cap;
  int32_t D;
  int32_t blocks;
  int32_t k_sel;
  int32_t q_idx_len;
  float scale;
  uint32_t flags;
  uint32_t _pad;
};

template <typename T, int GQA_RATIO, bool IS_SPARSE>
inline void nvfp4_kv_sdpa_pass1_impl(
    const device T* queries,
    const device uchar* k_codes,
    const device uchar* k_scales,
    const device uchar* v_codes,
    const device uchar* v_scales,
    const device int32_t* token_indices,
    const device int32_t* token_counts,
    const device uint32_t* ancestors_mask,
    device float* out_partials,
    device float* out_maxs,
    device float* out_sums,
    constant Nvfp4AttnParams& params,
    uint3 group,
    uint lane,
    uint simd_group) {
  constexpr int GQA_TG = 4;
  constexpr int GQA_CHUNKS = (GQA_RATIO + GQA_TG - 1) / GQA_TG;

  const int gx = int(group.x);
  const int kvh = gx / GQA_CHUNKS;
  const int gqa_chunk = gx % GQA_CHUNKS;
  const int g = gqa_chunk * GQA_TG + int(simd_group);
  if (kvh >= params.Hkv || g >= GQA_RATIO) {
    return;
  }

  const int by = int(group.y);
  const int batch = by / params.S;
  const int r = by % params.S;
  const int block_idx = int(group.z);
  if (batch >= params.B || r >= params.S || block_idx >= params.blocks) {
    return;
  }

  const int D = params.D;
  const int ept = D / 32; // 8 for D=256 (max 8 supported in registers)
  const int hq = kvh * GQA_RATIO + g;
  const int visible = params.visible;
  const int k_cap = params.k_cap;
  const int blocks = params.blocks;
  const size_t bh = size_t(batch) * size_t(params.Hkv) + size_t(kvh);
  const size_t bqh = size_t(batch) * size_t(params.Hkv * GQA_RATIO) + size_t(hq);
  const size_t code_row_bytes = size_t(D / 2);
  const size_t scale_row_bytes = size_t(D / 16);

  const device uchar* kc_head = k_codes + bh * size_t(k_cap) * code_row_bytes;
  const device uchar* ks_head = k_scales + bh * size_t(k_cap) * scale_row_bytes;
  const device uchar* vc_head = v_codes + bh * size_t(k_cap) * code_row_bytes;
  const device uchar* vs_head = v_scales + bh * size_t(k_cap) * scale_row_bytes;

  const device T* q_ptr = queries + (bqh * size_t(params.S) + size_t(r)) * size_t(D) + size_t(int(lane) * ept);
  float q_reg[8];
  float o_reg[8];
  for (int i = 0; i < ept; ++i) {
    q_reg[i] = float(q_ptr[i]) * params.scale;
    o_reg[i] = 0.0f;
  }

  float max_s = -INFINITY;
  float sum_e = 0.0f;
  const int d_base = int(lane) * ept;
  const int byte_base = d_base >> 1;
  const int scale_grp = d_base >> 4;

  const bool causal = (params.flags & NVFP4_ATTN_FLAG_CAUSAL) != 0u;
  const bool has_counts = (params.flags & NVFP4_ATTN_FLAG_HAS_COUNTS) != 0u;
  const bool has_ancestors = (params.flags & NVFP4_ATTN_FLAG_HAS_ANCESTORS) != 0u;
  const int prefix_len = visible - params.S;
  const uint32_t anc_bits = has_ancestors ? ancestors_mask[r] : 0u;

  if constexpr (!IS_SPARSE) {
    const int limit = causal && !has_ancestors ? min(visible, prefix_len + r + 1) : visible;
    for (int t = block_idx; t < limit; t += blocks) {
      if (has_ancestors && t >= prefix_len) {
        const int rel = t - prefix_len;
        if (rel >= 32 || ((anc_bits >> uint(rel)) & 1u) == 0u) {
          continue;
        }
      }
      const device uchar* kb = kc_head + size_t(t) * code_row_bytes + size_t(byte_base);
      const uint ks_byte = uint(ks_head[size_t(t) * scale_row_bytes + size_t(scale_grp)]);
      const float ks_val = nvfp4_scale_of(ks_byte);
      const bool ks_nan = (ks_byte == NVFP4_NAN_SCALE);

      float dot = 0.0f;
      for (int j = 0; j < ept / 2; ++j) {
        const uint packed = uint(kb[j]);
        const float k0 = nvfp4_dequant_code(packed & 0xFu, ks_val, ks_nan);
        const float k1 = nvfp4_dequant_code(packed >> 4, ks_val, ks_nan);
        dot = fma(q_reg[2 * j], k0, dot);
        dot = fma(q_reg[2 * j + 1], k1, dot);
      }
      const float score = simd_sum(dot);
      const float nm = max(max_s, score);
      const float factor = (max_s == -INFINITY) ? 0.0f : metal::precise::exp(max_s - nm);
      const float ex = metal::precise::exp(score - nm);
      max_s = nm;
      sum_e = sum_e * factor + ex;

      const device uchar* vb = vc_head + size_t(t) * code_row_bytes + size_t(byte_base);
      const uint vs_byte = uint(vs_head[size_t(t) * scale_row_bytes + size_t(scale_grp)]);
      const float vs_val = nvfp4_scale_of(vs_byte);
      const bool vs_nan = (vs_byte == NVFP4_NAN_SCALE);
      for (int j = 0; j < ept / 2; ++j) {
        const uint packed = uint(vb[j]);
        const float v0 = nvfp4_dequant_code(packed & 0xFu, vs_val, vs_nan);
        const float v1 = nvfp4_dequant_code(packed >> 4, vs_val, vs_nan);
        o_reg[2 * j] = fma(ex, v0, o_reg[2 * j] * factor);
        o_reg[2 * j + 1] = fma(ex, v1, o_reg[2 * j + 1] * factor);
      }
    }
  } else {
    const int r_idx = (params.q_idx_len > 1) ? r : 0;
    const size_t idx_row = size_t(batch) * size_t(params.q_idx_len) + size_t(r_idx);
    const device int32_t* sel_row = token_indices + idx_row * size_t(params.k_sel);
    const int eff_k = has_counts ? min(token_counts[idx_row], params.k_sel) : params.k_sel;
    for (int i = block_idx; i < eff_k; i += blocks) {
      const int t = sel_row[i];
      if (t < 0 || t >= visible) {
        continue;
      }
      const device uchar* kb = kc_head + size_t(t) * code_row_bytes + size_t(byte_base);
      const uint ks_byte = uint(ks_head[size_t(t) * scale_row_bytes + size_t(scale_grp)]);
      const float ks_val = nvfp4_scale_of(ks_byte);
      const bool ks_nan = (ks_byte == NVFP4_NAN_SCALE);

      float dot = 0.0f;
      for (int j = 0; j < ept / 2; ++j) {
        const uint packed = uint(kb[j]);
        const float k0 = nvfp4_dequant_code(packed & 0xFu, ks_val, ks_nan);
        const float k1 = nvfp4_dequant_code(packed >> 4, ks_val, ks_nan);
        dot = fma(q_reg[2 * j], k0, dot);
        dot = fma(q_reg[2 * j + 1], k1, dot);
      }
      const float score = simd_sum(dot);
      const float nm = max(max_s, score);
      const float factor = (max_s == -INFINITY) ? 0.0f : metal::precise::exp(max_s - nm);
      const float ex = metal::precise::exp(score - nm);
      max_s = nm;
      sum_e = sum_e * factor + ex;

      const device uchar* vb = vc_head + size_t(t) * code_row_bytes + size_t(byte_base);
      const uint vs_byte = uint(vs_head[size_t(t) * scale_row_bytes + size_t(scale_grp)]);
      const float vs_val = nvfp4_scale_of(vs_byte);
      const bool vs_nan = (vs_byte == NVFP4_NAN_SCALE);
      for (int j = 0; j < ept / 2; ++j) {
        const uint packed = uint(vb[j]);
        const float v0 = nvfp4_dequant_code(packed & 0xFu, vs_val, vs_nan);
        const float v1 = nvfp4_dequant_code(packed >> 4, vs_val, vs_nan);
        o_reg[2 * j] = fma(ex, v0, o_reg[2 * j] * factor);
        o_reg[2 * j + 1] = fma(ex, v1, o_reg[2 * j + 1] * factor);
      }
    }
  }

  const size_t row_out = bqh * size_t(params.S) + size_t(r);
  const size_t slot = row_out * size_t(blocks) + size_t(block_idx);
  if (lane == 0) {
    out_maxs[slot] = max_s;
    out_sums[slot] = sum_e;
  }
  device float* po = out_partials + slot * size_t(D) + size_t(d_base);
  for (int i = 0; i < ept; ++i) {
    po[i] = o_reg[i];
  }
}

#define DEFINE_NVFP4_SDPA_PASS1(NAME, T, GQA_RATIO, IS_SPARSE)                             \
  kernel void NAME(                                                                        \
      const device T* queries [[buffer(0)]],                                               \
      const device uchar* k_codes [[buffer(1)]],                                           \
      const device uchar* k_scales [[buffer(2)]],                                          \
      const device uchar* v_codes [[buffer(3)]],                                           \
      const device uchar* v_scales [[buffer(4)]],                                          \
      const device int32_t* token_indices [[buffer(5)]],                                   \
      const device int32_t* token_counts [[buffer(6)]],                                    \
      const device uint32_t* ancestors_mask [[buffer(7)]],                                 \
      device float* out_partials [[buffer(8)]],                                            \
      device float* out_maxs [[buffer(9)]],                                                \
      device float* out_sums [[buffer(10)]],                                               \
      constant Nvfp4AttnParams& params [[buffer(11)]],                                     \
      uint3 group [[threadgroup_position_in_grid]],                                        \
      uint lane [[thread_index_in_simdgroup]],                                             \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                                \
    nvfp4_kv_sdpa_pass1_impl<T, GQA_RATIO, IS_SPARSE>(                                     \
        queries, k_codes, k_scales, v_codes, v_scales, token_indices, token_counts,        \
        ancestors_mask, out_partials, out_maxs, out_sums, params, group, lane, simd_group);\
  }

DEFINE_NVFP4_SDPA_PASS1(nvfp4_kv_sdpa_pass1_gqa8_bf16, bfloat, 8, false)
DEFINE_NVFP4_SDPA_PASS1(nvfp4_kv_sdpa_pass1_gqa8_fp16, half, 8, false)
DEFINE_NVFP4_SDPA_PASS1(nvfp4_kv_sdpa_pass1_gqa8_f32, float, 8, false)
DEFINE_NVFP4_SDPA_PASS1(nvfp4_kv_sdpa_pass1_gqa12_bf16, bfloat, 12, false)
DEFINE_NVFP4_SDPA_PASS1(nvfp4_kv_sdpa_pass1_gqa12_fp16, half, 12, false)
DEFINE_NVFP4_SDPA_PASS1(nvfp4_kv_sdpa_pass1_gqa12_f32, float, 12, false)

DEFINE_NVFP4_SDPA_PASS1(nvfp4_kv_sparse_sdpa_pass1_gqa8_bf16, bfloat, 8, true)
DEFINE_NVFP4_SDPA_PASS1(nvfp4_kv_sparse_sdpa_pass1_gqa8_fp16, half, 8, true)
DEFINE_NVFP4_SDPA_PASS1(nvfp4_kv_sparse_sdpa_pass1_gqa8_f32, float, 8, true)
DEFINE_NVFP4_SDPA_PASS1(nvfp4_kv_sparse_sdpa_pass1_gqa12_bf16, bfloat, 12, true)
DEFINE_NVFP4_SDPA_PASS1(nvfp4_kv_sparse_sdpa_pass1_gqa12_fp16, half, 12, true)
DEFINE_NVFP4_SDPA_PASS1(nvfp4_kv_sparse_sdpa_pass1_gqa12_f32, float, 12, true)

struct Nvfp4Pass2Params {
  int32_t B;
  int32_t Hq;
  int32_t S;
  int32_t D;
  int32_t blocks;
  int32_t _pad;
};

template <typename T>
inline void nvfp4_kv_sdpa_pass2_impl(
    const device float* partials,
    const device float* maxs,
    const device float* sums,
    device T* out,
    constant Nvfp4Pass2Params& params,
    uint3 group,
    uint lane) {
  const int hq = int(group.x);
  const int by = int(group.y);
  const int batch = by / params.S;
  const int r = by % params.S;
  if (hq >= params.Hq || batch >= params.B || r >= params.S) {
    return;
  }

  const int D = params.D;
  const int ept = D / 32;
  const int blocks = params.blocks;
  const size_t row_out = (size_t(batch) * size_t(params.Hq) + size_t(hq)) * size_t(params.S) + size_t(r);
  const size_t slot_base = row_out * size_t(blocks);

  float global_max = -INFINITY;
  for (int b = 0; b < blocks; ++b) {
    global_max = max(global_max, maxs[slot_base + size_t(b)]);
  }

  float total_sum = 0.0f;
  float acc[8];
  for (int i = 0; i < ept; ++i) {
    acc[i] = 0.0f;
  }
  const int d_base = int(lane) * ept;
  for (int b = 0; b < blocks; ++b) {
    const float mb = maxs[slot_base + size_t(b)];
    const float sb = sums[slot_base + size_t(b)];
    if (sb > 0.0f && mb > -INFINITY) {
      const float scale_b = metal::precise::exp(mb - global_max);
      total_sum += sb * scale_b;
      const device float* pb = partials + (slot_base + size_t(b)) * size_t(D) + size_t(d_base);
      for (int i = 0; i < ept; ++i) {
        acc[i] = fma(pb[i], scale_b, acc[i]);
      }
    }
  }

  const float inv = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
  device T* dst = out + row_out * size_t(D) + size_t(d_base);
  for (int i = 0; i < ept; ++i) {
    dst[i] = T(acc[i] * inv);
  }
}

#define DEFINE_NVFP4_SDPA_PASS2(NAME, T)                                                   \
  kernel void NAME(                                                                        \
      const device float* partials [[buffer(0)]],                                          \
      const device float* maxs [[buffer(1)]],                                              \
      const device float* sums [[buffer(2)]],                                              \
      device T* out [[buffer(3)]],                                                         \
      constant Nvfp4Pass2Params& params [[buffer(4)]],                                     \
      uint3 group [[threadgroup_position_in_grid]],                                        \
      uint lane [[thread_index_in_simdgroup]]) {                                           \
    nvfp4_kv_sdpa_pass2_impl<T>(partials, maxs, sums, out, params, group, lane);           \
  }

DEFINE_NVFP4_SDPA_PASS2(nvfp4_kv_sdpa_pass2_bf16, bfloat)
DEFINE_NVFP4_SDPA_PASS2(nvfp4_kv_sdpa_pass2_fp16, half)
DEFINE_NVFP4_SDPA_PASS2(nvfp4_kv_sdpa_pass2_f32, float)

// ============================================================================
// 3. NVFP4 KV Speculative Path Commit / Compaction (GQA8 & GQA12)
// ============================================================================

struct Nvfp4CommitParams {
  int32_t B;
  int32_t Hkv;
  int32_t T_cap;
  int32_t base_offset;
  int32_t n_accepted;
  int32_t D;
};

template <int GQA_RATIO>
inline void nvfp4_kv_commit_impl(
    const device uchar* src_kc,
    const device uchar* src_ks,
    const device uchar* src_vc,
    const device uchar* src_vs,
    const device int32_t* accepted_rows,
    device uchar* dst_kc,
    device uchar* dst_ks,
    device uchar* dst_vc,
    device uchar* dst_vs,
    constant Nvfp4CommitParams& params,
    uint3 group,
    uint tid) {
  (void)GQA_RATIO;
  const int t_dst = int(group.x);
  const int hkv = int(group.y);
  const int b = int(group.z);
  const int new_len = params.base_offset + params.n_accepted;
  if (t_dst >= params.T_cap || hkv >= params.Hkv || b >= params.B) {
    return;
  }

  const size_t code_bytes = size_t(params.D / 2);
  const size_t scale_bytes = size_t(params.D / 16);
  const size_t bh = size_t(b) * size_t(params.Hkv) + size_t(hkv);
  const size_t dst_row = bh * size_t(params.T_cap) + size_t(t_dst);

  if (t_dst >= new_len) {
    for (size_t i = tid; i < code_bytes; i += 128) {
      dst_kc[dst_row * code_bytes + i] = 0;
      dst_vc[dst_row * code_bytes + i] = 0;
    }
    for (size_t i = tid; i < scale_bytes; i += 128) {
      dst_ks[dst_row * scale_bytes + i] = 0;
      dst_vs[dst_row * scale_bytes + i] = 0;
    }
    return;
  }

  const int t_src = (t_dst < params.base_offset)
      ? t_dst
      : (params.base_offset + accepted_rows[t_dst - params.base_offset]);
  if (t_src < 0 || t_src >= params.T_cap) {
    for (size_t i = tid; i < code_bytes; i += 128) {
      dst_kc[dst_row * code_bytes + i] = 0;
      dst_vc[dst_row * code_bytes + i] = 0;
    }
    for (size_t i = tid; i < scale_bytes; i += 128) {
      dst_ks[dst_row * scale_bytes + i] = 0;
      dst_vs[dst_row * scale_bytes + i] = 0;
    }
    return;
  }
  const size_t src_row = bh * size_t(params.T_cap) + size_t(t_src);

  for (size_t i = tid; i < code_bytes; i += 128) {
    dst_kc[dst_row * code_bytes + i] = src_kc[src_row * code_bytes + i];
    dst_vc[dst_row * code_bytes + i] = src_vc[src_row * code_bytes + i];
  }
  for (size_t i = tid; i < scale_bytes; i += 128) {
    dst_ks[dst_row * scale_bytes + i] = src_ks[src_row * scale_bytes + i];
    dst_vs[dst_row * scale_bytes + i] = src_vs[src_row * scale_bytes + i];
  }
}

kernel void nvfp4_kv_commit_gqa8(
    const device uchar* src_kc [[buffer(0)]],
    const device uchar* src_ks [[buffer(1)]],
    const device uchar* src_vc [[buffer(2)]],
    const device uchar* src_vs [[buffer(3)]],
    const device int32_t* accepted_rows [[buffer(4)]],
    device uchar* dst_kc [[buffer(5)]],
    device uchar* dst_ks [[buffer(6)]],
    device uchar* dst_vc [[buffer(7)]],
    device uchar* dst_vs [[buffer(8)]],
    constant Nvfp4CommitParams& params [[buffer(9)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  nvfp4_kv_commit_impl<8>(
      src_kc, src_ks, src_vc, src_vs, accepted_rows,
      dst_kc, dst_ks, dst_vc, dst_vs, params, group, tid);
}

kernel void nvfp4_kv_commit_gqa12(
    const device uchar* src_kc [[buffer(0)]],
    const device uchar* src_ks [[buffer(1)]],
    const device uchar* src_vc [[buffer(2)]],
    const device uchar* src_vs [[buffer(3)]],
    const device int32_t* accepted_rows [[buffer(4)]],
    device uchar* dst_kc [[buffer(5)]],
    device uchar* dst_ks [[buffer(6)]],
    device uchar* dst_vc [[buffer(7)]],
    device uchar* dst_vs [[buffer(8)]],
    constant Nvfp4CommitParams& params [[buffer(9)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  nvfp4_kv_commit_impl<12>(
      src_kc, src_ks, src_vc, src_vs, accepted_rows,
      dst_kc, dst_ks, dst_vc, dst_vs, params, group, tid);
}

// ============================================================================
// 4. NVFP4 KV Dequantize Helper Kernel
// ============================================================================

struct Nvfp4DequantParams {
  int32_t rows;
  int32_t D;
};

template <typename T>
inline void nvfp4_kv_dequant_impl(
    const device uchar* codes,
    const device uchar* scales,
    device T* out,
    constant Nvfp4DequantParams& params,
    uint2 gid) {
  const int d = int(gid.x);
  const int row = int(gid.y);
  if (d >= params.D || row >= params.rows) {
    return;
  }
  const uint sbyte = uint(scales[size_t(row) * size_t(params.D / 16) + size_t(d >> 4)]);
  const float scale = nvfp4_scale_of(sbyte);
  const bool is_nan = (sbyte == NVFP4_NAN_SCALE);
  const uint packed = uint(codes[size_t(row) * size_t(params.D / 2) + size_t(d >> 1)]);
  const uint code = (d & 1) ? (packed >> 4) : (packed & 0xFu);
  out[size_t(row) * size_t(params.D) + size_t(d)] = T(nvfp4_dequant_code(code, scale, is_nan));
}

#define DEFINE_NVFP4_DEQUANT(NAME, T)                                                      \
  kernel void NAME(                                                                        \
      const device uchar* codes [[buffer(0)]],                                             \
      const device uchar* scales [[buffer(1)]],                                            \
      device T* out [[buffer(2)]],                                                         \
      constant Nvfp4DequantParams& params [[buffer(3)]],                                   \
      uint2 gid [[thread_position_in_grid]]) {                                             \
    nvfp4_kv_dequant_impl<T>(codes, scales, out, params, gid);                             \
  }

DEFINE_NVFP4_DEQUANT(nvfp4_kv_dequant_bf16, bfloat)
DEFINE_NVFP4_DEQUANT(nvfp4_kv_dequant_fp16, half)
DEFINE_NVFP4_DEQUANT(nvfp4_kv_dequant_f32, float)
