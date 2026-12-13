// Baseline Metal 3.2 16-Head GPU Resident PLE N-gram Hashing & Multi-Shard
// Windowed Gather/Concat kernels compiled offline into `rumlx_mlx_base.metallib`
// with `-std=metal3.2 -mmacosx-version-min=15.0` (compatible with M1–M6).
//
// Exact semantics:
// - Strictly `(ngram_size - 1) * heads_per_ngram` heads (16 heads for ngram_size=3,
//   heads_per_ngram=8), hashed with checkpoint `layer_multipliers`,
//   `head_vocab_sizes`, `head_offsets`, and dedicated `ple_eos_token_id`.
// - 100% bit-identical 64-bit Euclidean modulo row indices vs CPU `compute_ngram_indices`.
// - Gathers each head independently and concatenates into `[B, L, ngram_heads * head_dim]`
//   (e.g. 35B `16 * 128 = 2048` and Flash-Next `16 * 160 = 2560`), supporting both
//   dense BF16/F16/F32 and affine quantized (2/3/4/5/6/8-bit) multi-shard resident tables.

#include <metal_stdlib>

using namespace metal;

// ============================================================================
// 1. 16-Head GPU N-gram Hashing + Next-History Update
// ============================================================================

struct PleHashParams {
  int32_t B;
  int32_t L;
  int32_t ctx_len;
  int32_t ngram_size;
  int32_t heads_per_ngram;
  int32_t ngram_heads;
  int64_t ple_eos_token_id;
};

template <typename IdT>
inline int64_t ple_load_hist_token(
    const device int64_t* prev_row,
    const device IdT* ids_row,
    int ctx_len,
    int pos) {
  return (pos < ctx_len) ? prev_row[pos] : static_cast<int64_t>(ids_row[pos - ctx_len]);
}

template <typename IdT>
kernel void rumlx_ple_gpu_hash_impl(
    const device int64_t* prev_history [[buffer(0)]],
    const device IdT* input_ids [[buffer(1)]],
    const device int64_t* layer_multipliers [[buffer(2)]],
    const device int64_t* head_vocab_sizes [[buffer(3)]],
    const device int64_t* head_offsets [[buffer(4)]],
    device int64_t* row_indices [[buffer(5)]],
    device int64_t* next_history [[buffer(6)]],
    constant PleHashParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int b = int(gid.y);
  const int out_t = int(gid.x);
  if (b >= p.B || out_t >= p.L) {
    return;
  }

  const int ctx_len = p.ctx_len;
  const int L = p.L;
  const int ngram_size = p.ngram_size;
  const int hpn = p.heads_per_ngram;
  const int H = p.ngram_heads;
  const int64_t eos = p.ple_eos_token_id;

  const device int64_t* prev_row = prev_history + size_t(b) * size_t(ctx_len);
  const device IdT* ids_row = input_ids + size_t(b) * size_t(L);

  // Update next_history [B, ctx_len] using threads with out_t < ctx_len (or out_t == 0 loop)
  if (out_t == 0) {
    device int64_t* next_row = next_history + size_t(b) * size_t(ctx_len);
    for (int c = 0; c < ctx_len; ++c) {
      next_row[c] = ple_load_hist_token(prev_row, ids_row, ctx_len, L + c);
    }
  }

  // Exact EOS-boundary-aware right shifts at combined position `t = ctx_len + out_t`.
  // Walking backward `s = 1..ngram_size-1`: once any preceding token `t - s` equals
  // `ple_eos_token_id` (or `t < s`), all larger shifts clamp to `ple_eos_token_id`.
  const int t = ctx_len + out_t;
  int64_t shifted[8];
  shifted[0] = ple_load_hist_token(prev_row, ids_row, ctx_len, t);
  bool hit_eos = false;
  for (int s = 1; s < ngram_size; ++s) {
    if (t < s) {
      hit_eos = true;
    } else {
      const int64_t tok = ple_load_hist_token(prev_row, ids_row, ctx_len, t - s);
      if (tok == eos) {
        hit_eos = true;
      }
      shifted[s] = hit_eos ? eos : tok;
    }
    if (hit_eos) {
      shifted[s] = eos;
    }
  }

  device int64_t* dst = row_indices + (size_t(b) * size_t(L) + size_t(out_t)) * size_t(H);
  uint64_t mixed_u = static_cast<uint64_t>(shifted[0]) * static_cast<uint64_t>(layer_multipliers[0]);
  for (int ngram = 2; ngram <= ngram_size; ++ngram) {
    mixed_u ^= static_cast<uint64_t>(shifted[ngram - 1])
               * static_cast<uint64_t>(layer_multipliers[ngram - 1]);
    const int64_t mixed = static_cast<int64_t>(mixed_u);
    const int start_h = (ngram - 2) * hpn;
    for (int i = 0; i < hpn; ++i) {
      const int h = start_h + i;
      const int64_t v = head_vocab_sizes[h];
      int64_t rem = mixed % v;
      if (rem < 0) {
        rem += v;
      }
      dst[h] = rem + head_offsets[h];
    }
  }
}

template [[host_name("rumlx_ple_gpu_hash_i64")]]
kernel void rumlx_ple_gpu_hash_impl<int64_t>(
    const device int64_t*, const device int64_t*, const device int64_t*,
    const device int64_t*, const device int64_t*, device int64_t*, device int64_t*,
    constant PleHashParams&, uint2);

template [[host_name("rumlx_ple_gpu_hash_i32")]]
kernel void rumlx_ple_gpu_hash_impl<int32_t>(
    const device int64_t*, const device int32_t*, const device int64_t*,
    const device int64_t*, const device int64_t*, device int64_t*, device int64_t*,
    constant PleHashParams&, uint2);

// ============================================================================
// 2. Windowed Multi-Shard Dense & Affine-Quantized 16-Head Concat Gather
// ============================================================================

struct PleGatherParams {
  int32_t total_entries; // B * L * H
  int32_t head_dim;
  int32_t num_shards;    // 1..=8 in this window chunk
  int32_t bits;          // 2/3/4/5/6/8 (quantized only)
  int32_t group_size;    // 32/64/128 (quantized only)
  int32_t packed_row_bytes;
  int32_t groups_per_row;
  uint32_t flags;        // bit 0: has_weight_scale, bit 1: has_biases
};

constant uint PLE_GATHER_FLAG_HAS_SCALE = 1u << 0;
constant uint PLE_GATHER_FLAG_HAS_BIASES = 1u << 1;

inline uint ple_unpack_code(const device uint8_t* row_bytes, int d, int bits) {
  const uint mask = (1u << uint(bits)) - 1u;
  const int bit_pos = d * bits;
  const int byte_idx = bit_pos >> 3;
  const int bit_off = bit_pos & 7;
  uint val = uint(row_bytes[byte_idx]) >> uint(bit_off);
  if ((bit_off + bits) > 8) {
    val |= uint(row_bytes[byte_idx + 1]) << uint(8 - bit_off);
  }
  return val & mask;
}

template <typename T>
kernel void rumlx_ple_gather_window_dense_impl(
    const device int64_t* row_indices [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant int64_t* shard_offsets [[buffer(2)]],
    const device float* weight_scale [[buffer(3)]],
    const device T* s0 [[buffer(4)]],
    const device T* s1 [[buffer(5)]],
    const device T* s2 [[buffer(6)]],
    const device T* s3 [[buffer(7)]],
    const device T* s4 [[buffer(8)]],
    const device T* s5 [[buffer(9)]],
    const device T* s6 [[buffer(10)]],
    const device T* s7 [[buffer(11)]],
    constant PleGatherParams& p [[buffer(12)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
  const int entry = int(tg_idx);
  if (entry >= p.total_entries) {
    return;
  }
  const int64_t g_row = row_indices[entry];
  const int k = p.num_shards;
  if (g_row < shard_offsets[0] || g_row >= shard_offsets[k]) {
    return;
  }

  int sid = 0;
  for (int s = 0; s < k; ++s) {
    if (g_row < shard_offsets[s + 1]) {
      sid = s;
      break;
    }
  }
  const int64_t local_row = g_row - shard_offsets[sid];
  const device T* shards[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
  const device T* src = shards[sid] + size_t(local_row) * size_t(p.head_dim);
  device T* dst = out + size_t(entry) * size_t(p.head_dim);

  const bool has_scale = (p.flags & PLE_GATHER_FLAG_HAS_SCALE) != 0u;
  const float scale = has_scale ? weight_scale[0] : 1.0f;

  const T scale_t = static_cast<T>(scale);
  for (int d = int(lid); d < p.head_dim; d += 64) {
    dst[d] = has_scale ? (src[d] * scale_t) : src[d];
  }
}

template <typename T>
kernel void rumlx_ple_gather_window_quant_impl(
    const device int64_t* row_indices [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant int64_t* shard_offsets [[buffer(2)]],
    const device float* weight_scale [[buffer(3)]],
    const device uint8_t* w0 [[buffer(4)]],
    const device uint8_t* w1 [[buffer(5)]],
    const device uint8_t* w2 [[buffer(6)]],
    const device uint8_t* w3 [[buffer(7)]],
    const device uint8_t* w4 [[buffer(8)]],
    const device uint8_t* w5 [[buffer(9)]],
    const device uint8_t* w6 [[buffer(10)]],
    const device uint8_t* w7 [[buffer(11)]],
    const device T* sc0 [[buffer(12)]],
    const device T* sc1 [[buffer(13)]],
    const device T* sc2 [[buffer(14)]],
    const device T* sc3 [[buffer(15)]],
    const device T* sc4 [[buffer(16)]],
    const device T* sc5 [[buffer(17)]],
    const device T* sc6 [[buffer(18)]],
    const device T* sc7 [[buffer(19)]],
    const device T* bi0 [[buffer(20)]],
    const device T* bi1 [[buffer(21)]],
    const device T* bi2 [[buffer(22)]],
    const device T* bi3 [[buffer(23)]],
    const device T* bi4 [[buffer(24)]],
    const device T* bi5 [[buffer(25)]],
    const device T* bi6 [[buffer(26)]],
    const device T* bi7 [[buffer(27)]],
    constant PleGatherParams& p [[buffer(28)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
  const int entry = int(tg_idx);
  if (entry >= p.total_entries) {
    return;
  }
  const int64_t g_row = row_indices[entry];
  const int k = p.num_shards;
  if (g_row < shard_offsets[0] || g_row >= shard_offsets[k]) {
    return;
  }

  int sid = 0;
  for (int s = 0; s < k; ++s) {
    if (g_row < shard_offsets[s + 1]) {
      sid = s;
      break;
    }
  }
  const int64_t local_row = g_row - shard_offsets[sid];
  const device uint8_t* ws[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
  const device T* scs[8] = {sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7};
  const device T* bis[8] = {bi0, bi1, bi2, bi3, bi4, bi5, bi6, bi7};

  const device uint8_t* w_row = ws[sid] + size_t(local_row) * size_t(p.packed_row_bytes);
  const device T* sc_row = scs[sid] + size_t(local_row) * size_t(p.groups_per_row);
  const device T* bi_row = bis[sid] + size_t(local_row) * size_t(p.groups_per_row);
  device T* dst = out + size_t(entry) * size_t(p.head_dim);

  const bool has_scale = (p.flags & PLE_GATHER_FLAG_HAS_SCALE) != 0u;
  const bool has_biases = (p.flags & PLE_GATHER_FLAG_HAS_BIASES) != 0u;
  const float w_scale = has_scale ? weight_scale[0] : 1.0f;

  const T w_scale_t = static_cast<T>(w_scale);
  for (int d = int(lid); d < p.head_dim; d += 64) {
    const uint code = ple_unpack_code(w_row, d, p.bits);
    const int g = d / p.group_size;
    T val = static_cast<T>(code) * sc_row[g] + (has_biases ? bi_row[g] : static_cast<T>(0.0f));
    dst[d] = has_scale ? (val * w_scale_t) : val;
  }
}

#define INSTANTIATE_PLE_GATHER(SUF, T)                                                       \
  template [[host_name("rumlx_ple_gather_window_dense_" #SUF)]]                              \
  kernel void rumlx_ple_gather_window_dense_impl<T>(                                         \
      const device int64_t*, device T*, constant int64_t*, const device float*,          \
      const device T*, const device T*, const device T*, const device T*,                    \
      const device T*, const device T*, const device T*, const device T*,                    \
      constant PleGatherParams&, uint, uint);                                                \
  template [[host_name("rumlx_ple_gather_window_quant_" #SUF)]]                              \
  kernel void rumlx_ple_gather_window_quant_impl<T>(                                         \
      const device int64_t*, device T*, constant int64_t*, const device float*,          \
      const device uint8_t*, const device uint8_t*, const device uint8_t*,                   \
      const device uint8_t*, const device uint8_t*, const device uint8_t*,                   \
      const device uint8_t*, const device uint8_t*,                                          \
      const device T*, const device T*, const device T*, const device T*,                    \
      const device T*, const device T*, const device T*, const device T*,                    \
      const device T*, const device T*, const device T*, const device T*,                    \
      const device T*, const device T*, const device T*, const device T*,                    \
      constant PleGatherParams&, uint, uint)

INSTANTIATE_PLE_GATHER(bf16, bfloat);
INSTANTIATE_PLE_GATHER(fp16, half);
INSTANTIATE_PLE_GATHER(f32, float);
