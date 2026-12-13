//! Fused MoE Metal kernels (P0-1 / P0-2), aligned with `3rd/omlx`:
//! - [`make_one_expert_view`]: 1-expert view binding to avoid MLX's 50MB Command Buffer auto-flush
//! - [`router_gemv`] & [`router_softmax_topk`] & [`router_gemv_topk`]: single-launch router GEMV +
//!   BF16 packed-key `simd_max` Top-K + Softmax (`qwen35_moe_router.py`)
//! - [`moe_routed_decode_verify`]: 2-Launch fused routed + optional shared expert decode/verify
//!   (`bits ∈ {4, 5, 6, 8}`, `GS ∈ {32, 64, 128}`, `M <= 16`, `qwen35_moe_routed_decode.py`)
//! - [`moe_weighted_sum_tiled`]: prefill zero-scatter weighted sum (`affine_quantized.h`)

use std::sync::OnceLock;

use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::fast::{MetalKernel, TemplateArg};
use crate::kernels::verify_qmm::{VerifyQmmKernelKind, record_dispatched_kernel};
use crate::metallib::metal_is_available;
use crate::nn::linear::{MaybeQuantizedLinear, QuantizedLinear};
use crate::ops;
use crate::quant::QuantMode;

// ============================================================================
// Shared Affine QMV Metal Header (bits ∈ {2,3,4,5,6,8}, GS ∈ {32,64,128})
// ============================================================================

/// Reusable templated affine quantized mat-vec helpers matching MLX 0.32.x
/// `quantized.h` packing layout (exported crate-wide for MoE & HC kernels).
pub(crate) const QMV_AFFINE_HEADER: &str = r#"
using namespace metal;

template <int BITS>
constexpr int qmv_pack_factor() {
  return (BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : (32 / BITS));
}

template <int BITS>
constexpr int qmv_bytes_per_pack() {
  return ((BITS & (BITS - 1)) == 0) ? 4 : (BITS == 5 ? 5 : 3);
}

template <typename U>
inline U rumlx_sigmoid(U x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

inline const device uint8_t* qmv_as_u8(const device uint32_t* p) {
  return (const device uint8_t*)p;
}
inline const constant uint8_t* qmv_as_u8(const constant uint32_t* p) {
  return (const constant uint8_t*)p;
}
inline const device uint8_t* qmv_as_u8(const device uint8_t* p) { return p; }
inline const constant uint8_t* qmv_as_u8(const constant uint8_t* p) { return p; }
inline const device uint16_t* qmv_as_u16(const device uint8_t* p) {
  return (const device uint16_t*)p;
}
inline const constant uint16_t* qmv_as_u16(const constant uint8_t* p) {
  return (const constant uint16_t*)p;
}

template <typename T, int BITS, int VPT, typename XPtr>
inline float qmv_load_vector(XPtr x, thread float* x_thread) {
  float sum = 0.0f;
  if constexpr (BITS == 2) {
    for (int i = 0; i < VPT; i += 4) {
      float x0 = float(x[i]), x1 = float(x[i + 1]), x2 = float(x[i + 2]), x3 = float(x[i + 3]);
      sum += x0 + x1 + x2 + x3;
      x_thread[i] = x0;
      x_thread[i + 1] = x1 / 4.0f;
      x_thread[i + 2] = x2 / 16.0f;
      x_thread[i + 3] = x3 / 64.0f;
    }
  } else if constexpr (BITS == 3) {
    for (int i = 0; i < VPT; i += 8) {
      float x0 = float(x[i]), x1 = float(x[i + 1]), x2 = float(x[i + 2]), x3 = float(x[i + 3]);
      float x4 = float(x[i + 4]), x5 = float(x[i + 5]), x6 = float(x[i + 6]), x7 = float(x[i + 7]);
      sum += x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
      x_thread[i] = x0;
      x_thread[i + 1] = x1 / 8.0f;
      x_thread[i + 2] = x2 / 64.0f;
      x_thread[i + 3] = x3 / 2.0f;
      x_thread[i + 4] = x4 / 16.0f;
      x_thread[i + 5] = x5 / 128.0f;
      x_thread[i + 6] = x6 / 4.0f;
      x_thread[i + 7] = x7 / 32.0f;
    }
  } else if constexpr (BITS == 4) {
    for (int i = 0; i < VPT; i += 4) {
      float x0 = float(x[i]), x1 = float(x[i + 1]), x2 = float(x[i + 2]), x3 = float(x[i + 3]);
      sum += x0 + x1 + x2 + x3;
      x_thread[i] = x0;
      x_thread[i + 1] = x1 / 16.0f;
      x_thread[i + 2] = x2 / 256.0f;
      x_thread[i + 3] = x3 / 4096.0f;
    }
  } else if constexpr (BITS == 5) {
    for (int i = 0; i < VPT; i += 8) {
      float x0 = float(x[i]), x1 = float(x[i + 1]), x2 = float(x[i + 2]), x3 = float(x[i + 3]);
      float x4 = float(x[i + 4]), x5 = float(x[i + 5]), x6 = float(x[i + 6]), x7 = float(x[i + 7]);
      sum += x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
      x_thread[i] = x0;
      x_thread[i + 1] = x1 / 32.0f;
      x_thread[i + 2] = x2 / 4.0f;
      x_thread[i + 3] = x3 / 128.0f;
      x_thread[i + 4] = x4 / 16.0f;
      x_thread[i + 5] = x5 / 2.0f;
      x_thread[i + 6] = x6 / 64.0f;
      x_thread[i + 7] = x7 / 8.0f;
    }
  } else if constexpr (BITS == 6) {
    for (int i = 0; i < VPT; i += 4) {
      float x0 = float(x[i]), x1 = float(x[i + 1]), x2 = float(x[i + 2]), x3 = float(x[i + 3]);
      sum += x0 + x1 + x2 + x3;
      x_thread[i] = x0;
      x_thread[i + 1] = x1 / 64.0f;
      x_thread[i + 2] = x2 / 16.0f;
      x_thread[i + 3] = x3 / 4.0f;
    }
  } else if constexpr (BITS == 8) {
    for (int i = 0; i < VPT; i++) {
      float xi = float(x[i]);
      sum += xi;
      x_thread[i] = xi;
    }
  }
  return sum;
}

template <typename T, int BITS, int VPT, typename XPtr>
inline float qmv_load_vector_safe(XPtr x, thread float* x_thread, int N) {
  float sum = 0.0f;
  if constexpr (BITS == 2) {
    for (int i = 0; i < N; i += 4) {
      float x0 = float(x[i]), x1 = float(x[i + 1]), x2 = float(x[i + 2]), x3 = float(x[i + 3]);
      sum += x0 + x1 + x2 + x3;
      x_thread[i] = x0;
      x_thread[i + 1] = x1 / 4.0f;
      x_thread[i + 2] = x2 / 16.0f;
      x_thread[i + 3] = x3 / 64.0f;
    }
  } else if constexpr (BITS == 3) {
    for (int i = 0; i < N; i += 8) {
      float x0 = float(x[i]), x1 = float(x[i + 1]), x2 = float(x[i + 2]), x3 = float(x[i + 3]);
      float x4 = float(x[i + 4]), x5 = float(x[i + 5]), x6 = float(x[i + 6]), x7 = float(x[i + 7]);
      sum += x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
      x_thread[i] = x0;
      x_thread[i + 1] = x1 / 8.0f;
      x_thread[i + 2] = x2 / 64.0f;
      x_thread[i + 3] = x3 / 2.0f;
      x_thread[i + 4] = x4 / 16.0f;
      x_thread[i + 5] = x5 / 128.0f;
      x_thread[i + 6] = x6 / 4.0f;
      x_thread[i + 7] = x7 / 32.0f;
    }
  } else if constexpr (BITS == 4) {
    for (int i = 0; i < N; i += 4) {
      float x0 = float(x[i]), x1 = float(x[i + 1]), x2 = float(x[i + 2]), x3 = float(x[i + 3]);
      sum += x0 + x1 + x2 + x3;
      x_thread[i] = x0;
      x_thread[i + 1] = x1 / 16.0f;
      x_thread[i + 2] = x2 / 256.0f;
      x_thread[i + 3] = x3 / 4096.0f;
    }
  } else if constexpr (BITS == 5) {
    for (int i = 0; i < N; i += 8) {
      float x0 = float(x[i]), x1 = float(x[i + 1]), x2 = float(x[i + 2]), x3 = float(x[i + 3]);
      float x4 = float(x[i + 4]), x5 = float(x[i + 5]), x6 = float(x[i + 6]), x7 = float(x[i + 7]);
      sum += x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
      x_thread[i] = x0;
      x_thread[i + 1] = x1 / 32.0f;
      x_thread[i + 2] = x2 / 4.0f;
      x_thread[i + 3] = x3 / 128.0f;
      x_thread[i + 4] = x4 / 16.0f;
      x_thread[i + 5] = x5 / 2.0f;
      x_thread[i + 6] = x6 / 64.0f;
      x_thread[i + 7] = x7 / 8.0f;
    }
  } else if constexpr (BITS == 6) {
    for (int i = 0; i < N; i += 4) {
      float x0 = float(x[i]), x1 = float(x[i + 1]), x2 = float(x[i + 2]), x3 = float(x[i + 3]);
      sum += x0 + x1 + x2 + x3;
      x_thread[i] = x0;
      x_thread[i + 1] = x1 / 64.0f;
      x_thread[i + 2] = x2 / 16.0f;
      x_thread[i + 3] = x3 / 4.0f;
    }
  } else if constexpr (BITS == 8) {
    for (int i = 0; i < N; i++) {
      float xi = float(x[i]);
      sum += xi;
      x_thread[i] = xi;
    }
  }
  for (int i = N; i < VPT; i++) {
    x_thread[i] = 0.0f;
  }
  return sum;
}

template <int BITS, typename WPtr>
inline float qmv_qdot_n(
    WPtr w,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum,
    int N) {
  float accum = 0.0f;
  if constexpr (BITS == 2) {
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  } else if constexpr (BITS == 3) {
    for (int i = 0; i < (N / 8); i++) {
      const thread float* xt = x_thread + 8 * i;
      const auto wp = w + 3 * i;
      accum += (wp[0] & 0x07) * xt[0];
      accum += (wp[0] & 0x38) * xt[1];
      accum += (wp[0] & 0xc0) * xt[2];
      accum += (wp[1] & 0x01) * (xt[2] * 256.0f);
      accum += (wp[1] & 0x0e) * xt[3];
      accum += (wp[1] & 0x70) * xt[4];
      accum += (wp[1] & 0x80) * xt[5];
      accum += (wp[2] & 0x03) * (xt[5] * 256.0f);
      accum += (wp[2] & 0x1c) * xt[6];
      accum += (wp[2] & 0xe0) * xt[7];
    }
  } else if constexpr (BITS == 4) {
    const auto ws = qmv_as_u16(w);
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  } else if constexpr (BITS == 5) {
    for (int i = 0; i < (N / 8); i++) {
      const thread float* xt = x_thread + 8 * i;
      const auto wp = w + 5 * i;
      accum += (wp[0] & 0x1f) * xt[0];
      accum += (wp[0] & 0xe0) * xt[1];
      accum += (wp[1] & 0x03) * (xt[1] * 256.0f);
      accum += (wp[1] & 0x7c) * xt[2];
      accum += (wp[1] & 0x80) * xt[3];
      accum += (wp[2] & 0x0f) * (xt[3] * 256.0f);
      accum += (wp[2] & 0xf0) * xt[4];
      accum += (wp[3] & 0x01) * (xt[4] * 256.0f);
      accum += (wp[3] & 0x3e) * xt[5];
      accum += (wp[3] & 0xc0) * xt[6];
      accum += (wp[4] & 0x07) * (xt[6] * 256.0f);
      accum += (wp[4] & 0xf8) * xt[7];
    }
  } else if constexpr (BITS == 6) {
    for (int i = 0; i < (N / 4); i++) {
      const thread float* xt = x_thread + 4 * i;
      const auto wp = w + 3 * i;
      accum += (wp[0] & 0x3f) * xt[0];
      accum += (wp[0] & 0xc0) * xt[1];
      accum += (wp[1] & 0x0f) * (xt[1] * 256.0f);
      accum += (wp[1] & 0xf0) * xt[2];
      accum += (wp[2] & 0x03) * (xt[2] * 256.0f);
      accum += (wp[2] & 0xfc) * xt[3];
    }
  } else if constexpr (BITS == 8) {
    for (int i = 0; i < N; i++) {
      accum += x_thread[i] * w[i];
    }
  }
  return scale * accum + sum * bias;
}

template <
    typename T, int BITS, int GS, int FAST, int K, int NA, int NB,
    typename WPtrA, typename SPtrA, typename BPtrA,
    typename WPtrB, typename SPtrB, typename BPtrB,
    typename XPtr>
METAL_FUNC void qmv_affine_rows(
    WPtrA wa,
    SPtrA sa,
    BPtrA ba,
    size_t row_a,
    WPtrB wb,
    SPtrB sb,
    BPtrB bb,
    size_t row_b,
    XPtr x,
    uint simd_lid,
    thread float* result) {
  constexpr int PF = qmv_pack_factor<BITS>();
  constexpr int BP = qmv_bytes_per_pack<BITS>();
  constexpr int PPT = (FAST && BITS > 2) ? 2 : 1;
  constexpr int VPT = PF * PPT;
  constexpr int BLOCK_SIZE = VPT * 32;
  constexpr int SCALE_STEP = GS / VPT;
  constexpr int in_vec_size_w = K * BP / PF;
  constexpr int in_vec_size_g = K / GS;
  const int lane_w = int(simd_lid) * PPT * BP;
  const int lane_g = int(simd_lid) / SCALE_STEP;
  wa += row_a * size_t(in_vec_size_w) + lane_w;
  sa += row_a * size_t(in_vec_size_g) + lane_g;
  ba += row_a * size_t(in_vec_size_g) + lane_g;
  wb += row_b * size_t(in_vec_size_w) + lane_w;
  sb += row_b * size_t(in_vec_size_g) + lane_g;
  bb += row_b * size_t(in_vec_size_g) + lane_g;
  x += int(simd_lid) * VPT;

  float x_thread[VPT];
  for (int row = 0; row < NA + NB; row++) {
    result[row] = 0.0f;
  }
  int k = 0;
  for (; k < (FAST ? K : K - BLOCK_SIZE); k += BLOCK_SIZE) {
    float sum = qmv_load_vector<T, BITS, VPT>(x, x_thread);
    for (int r = 0; r < NA; r++) {
      const auto wl = wa + size_t(r) * in_vec_size_w;
      float s = float(sa[size_t(r) * in_vec_size_g]);
      float b = float(ba[size_t(r) * in_vec_size_g]);
      result[r] += qmv_qdot_n<BITS>(wl, x_thread, s, b, sum, VPT);
    }
    for (int r = 0; r < NB; r++) {
      const auto wl = wb + size_t(r) * in_vec_size_w;
      float s = float(sb[size_t(r) * in_vec_size_g]);
      float b = float(bb[size_t(r) * in_vec_size_g]);
      result[NA + r] += qmv_qdot_n<BITS>(wl, x_thread, s, b, sum, VPT);
    }
    wa += BLOCK_SIZE * BP / PF;
    wb += BLOCK_SIZE * BP / PF;
    sa += BLOCK_SIZE / GS;
    ba += BLOCK_SIZE / GS;
    sb += BLOCK_SIZE / GS;
    bb += BLOCK_SIZE / GS;
    x += BLOCK_SIZE;
  }
  if constexpr (!FAST) {
    const int remaining = clamp(
        int(K - k - int(simd_lid) * VPT), 0, VPT);
    if (remaining > 0) {
      float sum = qmv_load_vector_safe<T, BITS, VPT>(x, x_thread, remaining);
      for (int r = 0; r < NA; r++) {
        const auto wl = wa + size_t(r) * in_vec_size_w;
        float s = float(sa[size_t(r) * in_vec_size_g]);
        float b = float(ba[size_t(r) * in_vec_size_g]);
        result[r] += qmv_qdot_n<BITS>(wl, x_thread, s, b, sum, remaining);
      }
      for (int r = 0; r < NB; r++) {
        const auto wl = wb + size_t(r) * in_vec_size_w;
        float s = float(sb[size_t(r) * in_vec_size_g]);
        float b = float(bb[size_t(r) * in_vec_size_g]);
        result[NA + r] += qmv_qdot_n<BITS>(wl, x_thread, s, b, sum, remaining);
      }
    }
  }
  for (int row = 0; row < NA + NB; row++) {
    result[row] = simd_sum(result[row]);
  }
}

template <typename T, int K, int R, typename WPtr, typename XPtr>
METAL_FUNC void qmv_dense_rows(
    WPtr mat,
    XPtr x,
    uint simd_lid,
    thread float* result) {
  for (int r = 0; r < R; r++) {
    result[r] = 0.0f;
  }
  for (int col = int(simd_lid); col < K; col += 32) {
    float xv = float(x[col]);
    for (int r = 0; r < R; r++) {
      result[r] += float(mat[size_t(r) * K + col]) * xv;
    }
  }
  for (int r = 0; r < R; r++) {
    result[r] = simd_sum(result[r]);
  }
}
"#;

// ============================================================================
// 1. 1-Expert View Binding Helper (avoids MLX 50MB Command Buffer auto-flush)
// ============================================================================

/// Returns a 1-expert view `arr[0:1]` when it provably shares `arr`'s backing
/// buffer at byte offset 0 (both row-contiguous with identical `data_ptr`),
/// falling back to `arr.clone()` otherwise.
///
/// MLX commits a Metal command buffer whenever the sum of bound array byte sizes
/// exceeds 50 MB. Binding a 1-expert view (1/256th the nominal byte count) while
/// indexing all experts from offset 0 avoids 40 forced command-buffer flushes per
/// decode token (`3rd/omlx/omlx/patches/qwen35_moe_routed_decode.py:69-76,870-881`).
pub fn make_one_expert_view(arr: &MlxArray) -> Result<MlxArray, MlxError> {
    if arr.ndim() < 2 || arr.dim(0) <= 1 {
        return Ok(arr.clone());
    }
    arr.eval()?;
    if !arr.is_row_contiguous()? {
        return Ok(arr.clone());
    }
    let view = arr.slice_axis(0, 0, 1)?;
    view.eval()?;
    if view.is_row_contiguous()? && view.data_ptr()? == arr.data_ptr()? {
        Ok(view)
    } else {
        Ok(arr.clone())
    }
}

/// Returns `true` if MLX's `qmv_fast` block layout (`2` packs/thread for `bits > 2`)
/// divides `k` evenly.
#[inline]
pub fn qmv_fast_layout(k: i32, bits: i32) -> bool {
    let pack_factor = if bits == 3 || bits == 5 {
        8
    } else if bits == 6 {
        4
    } else {
        32 / bits
    };
    let ppt = if bits == 2 { 1 } else { 2 };
    k % (pack_factor * ppt * 32) == 0
}

// ============================================================================
// 2. Fused Router GEMV + Softmax + BF16 Packed-Key Top-K
// ============================================================================

const ROUTER_GEMV_HEADER: &str = r#"
template <typename T, int K, typename WPtr, typename XPtr>
METAL_FUNC float rumlx_router_gemv_row(
    WPtr mat, XPtr x, uint lane) {
  float acc = 0.0f;
  for (int i = 0; i < K / 128; i++) {
    const int bn = int(lane) * 4 + i * 128;
    float x0 = float(x[bn]), x1 = float(x[bn + 1]), x2 = float(x[bn + 2]), x3 = float(x[bn + 3]);
    acc += float(mat[bn]) * x0 + float(mat[bn + 1]) * x1
         + float(mat[bn + 2]) * x2 + float(mat[bn + 3]) * x3;
  }
  for (ushort sn = 16; sn >= 1; sn >>= 1) {
    acc += simd_shuffle_down(acc, sn);
  }
  return acc;
}
"#;

const ROUTER_GEMV_SOURCE: &str = r#"
    const uint lane = thread_index_in_simdgroup;
    const int s = int(threadgroup_position_in_grid.y) * NSG
                + int(simdgroup_index_in_threadgroup);
    if (s >= N * M) return;
    const int expert = s / M;
    const int m = s % M;
    float v = rumlx_router_gemv_row<T, K>(w + size_t(expert) * K, x + size_t(m) * K, lane);
    if (lane == 0) {
      y[size_t(m) * N + expert] = static_cast<T>(v);
    }
"#;

const ROUTER_TOPK_HEADER: &str = r#"
template <typename T, int NE, typename LPtr>
METAL_FUNC void rumlx_router_softmax_row(
    LPtr logits, uint lane, thread float* vals) {
  constexpr int PER = NE / 32;
  float mx = -INFINITY;
  for (int i = 0; i < PER; ++i) {
    float v = float(logits[lane * PER + i]);
    vals[i] = v;
    mx = max(mx, v);
  }
  const float maxval = simd_max(mx);
  float s = 0.0f;
  for (int i = 0; i < PER; ++i) {
    float e = metal::precise::exp(vals[i] - maxval);
    vals[i] = e;
    s += e;
  }
  const float inv = 1.0f / simd_sum(s);
  for (int i = 0; i < PER; ++i) {
    vals[i] = float(static_cast<T>(vals[i] * inv));
  }
}

template <typename T, int NE, int K, bool NORM_TOPK>
struct rumlx_router_topk_selector {
  enum : uint { PER = uint(NE) / 32 };

  template <typename LPtr>
  static METAL_FUNC void run(
      LPtr logits, uint lane, device int32_t* indices, device float* scores) {
    float vals[PER];
    rumlx_router_softmax_row<T, NE>(logits, lane, vals);
    bool taken[PER];
    for (uint i = 0; i < PER; ++i) taken[i] = false;

    float sel_p[K];
    uint sel_i[K];
    for (int j = 0; j < K; ++j) {
      float best = -INFINITY;
      uint best_i = uint(NE);
      uint best_slot = 0;
      for (uint i = 0; i < PER; ++i) {
        if (!taken[i] && vals[i] >= best) {
          best = vals[i];
          best_i = lane * PER + i;
          best_slot = i;
        }
      }
      float gbest = simd_max(best);
      uint cand = (best == gbest) ? best_i : 0u;
      uint gbest_i = simd_max(cand);
      if (best == gbest && best_i == gbest_i) {
        taken[best_slot] = true;
      }
      sel_p[j] = gbest;
      sel_i[j] = gbest_i;
    }

    if (lane == 0) {
      float total = 0.0f;
      if constexpr (NORM_TOPK) {
        for (int j = 0; j < K; ++j) total += sel_p[j];
      }
      float inv = (NORM_TOPK && total > 0.0f) ? (1.0f / total) : 1.0f;
      for (int j = 0; j < K; ++j) {
        indices[j] = int32_t(sel_i[j]);
        scores[j] = sel_p[j] * inv;
      }
    }
  }

  template <typename LPtr>
  static METAL_FUNC uint nth(LPtr logits, uint lane, int slot) {
    float vals[PER];
    rumlx_router_softmax_row<T, NE>(logits, lane, vals);
    bool taken[PER];
    for (uint i = 0; i < PER; ++i) taken[i] = false;
    uint gbest_i = 0u;
    for (int j = 0; j <= slot; ++j) {
      float best = -INFINITY;
      uint best_i = uint(NE);
      uint best_slot = 0;
      for (uint i = 0; i < PER; ++i) {
        if (!taken[i] && vals[i] >= best) {
          best = vals[i];
          best_i = lane * PER + i;
          best_slot = i;
        }
      }
      float gbest = simd_max(best);
      uint cand = (best == gbest) ? best_i : 0u;
      gbest_i = simd_max(cand);
      if (best == gbest && best_i == gbest_i) {
        taken[best_slot] = true;
      }
    }
    return gbest_i;
  }
};

// BF16 packed-key specialization: `((bf16_bits + 1) << 16) | expert` enables
// single-instruction `simd_max` Top-K selection (`qwen35_moe_router.py:190-269`).
template <int NE, int K, bool NORM_TOPK>
struct rumlx_router_topk_selector<bfloat16_t, NE, K, NORM_TOPK> {
  enum : uint { PER = uint(NE) / 32 };

  static METAL_FUNC void top3(thread const uint* key, uint below, thread uint* head) {
    uint a = 0u, b = 0u, c = 0u;
    for (uint k = 0; k < PER; ++k) {
      const uint v = key[k] < below ? key[k] : 0u;
      const bool ga = v > a, gb = v > b, gc = v > c;
      c = gb ? b : (gc ? v : c);
      b = ga ? a : (gb ? v : b);
      a = ga ? v : a;
    }
    head[0] = a;
    head[1] = b;
    head[2] = c;
  }

  static METAL_FUNC uint step(thread const uint* key, thread uint* head, thread int& left) {
    const uint sel = simd_max(head[0]);
    if (sel != 0u && head[0] == sel) {
      head[0] = head[1];
      head[1] = head[2];
      head[2] = 0u;
      if (--left == 0) {
        top3(key, sel, head);
        left = 3;
      }
    }
    return sel;
  }

  template <typename LPtr>
  static METAL_FUNC void run(
      LPtr logits, uint lane, device int32_t* indices, device float* scores) {
    float vals[PER];
    rumlx_router_softmax_row<bfloat16_t, NE>(logits, lane, vals);
    uint key[PER];
    for (uint k = 0; k < PER; ++k) {
      const uint expert = lane * PER + k;
      key[k] = metal::isnan(vals[k])
          ? 0u
          : ((((as_type<uint>(vals[k]) >> 16) + 1u) << 16) | expert);
    }
    uint head[3];
    top3(key, 0xffffffffu, head);
    int left = 3;
    float sel_p[K];
    uint sel_i[K];
    for (int j = 0; j < K; ++j) {
      const uint sel = step(key, head, left);
      sel_p[j] = sel == 0u ? 0.0f : as_type<float>(((sel >> 16) - 1u) << 16);
      sel_i[j] = sel == 0u ? 0u : (sel & 0xffffu);
    }
    if (lane == 0) {
      float total = 0.0f;
      if constexpr (NORM_TOPK) {
        for (int j = 0; j < K; ++j) total += sel_p[j];
      }
      float inv = (NORM_TOPK && total > 0.0f) ? (1.0f / total) : 1.0f;
      for (int j = 0; j < K; ++j) {
        indices[j] = int32_t(sel_i[j]);
        scores[j] = sel_p[j] * inv;
      }
    }
  }

  template <typename LPtr>
  static METAL_FUNC uint nth(LPtr logits, uint lane, int slot) {
    float vals[PER];
    rumlx_router_softmax_row<bfloat16_t, NE>(logits, lane, vals);
    uint key[PER];
    for (uint k = 0; k < PER; ++k) {
      const uint expert = lane * PER + k;
      key[k] = metal::isnan(vals[k])
          ? 0u
          : ((((as_type<uint>(vals[k]) >> 16) + 1u) << 16) | expert);
    }
    uint head[3];
    top3(key, 0xffffffffu, head);
    int left = 3;
    uint sel = 0u;
    for (int j = 0; j <= slot; ++j) {
      sel = step(key, head, left);
    }
    return sel == 0u ? 0u : (sel & 0xffffu);
  }
};
"#;

const ROUTER_TOPK_SOURCE: &str = r#"
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_position_in_threadgroup.x;
    rumlx_router_topk_selector<T, NE, K, NORM_TOPK>::run(
        logits + size_t(row) * uint(NE),
        lane,
        indices + size_t(row) * uint(K),
        scores + size_t(row) * uint(K));
"#;

static ROUTER_GEMV_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();
static ROUTER_TOPK_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_router_gemv_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = ROUTER_GEMV_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_moe_router_gemv",
            &["x", "w"],
            &["y"],
            ROUTER_GEMV_SOURCE,
            ROUTER_GEMV_HEADER,
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_router_topk_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = ROUTER_TOPK_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_moe_router_softmax_topk",
            &["logits"],
            &["indices", "scores"],
            ROUTER_TOPK_SOURCE,
            ROUTER_TOPK_HEADER,
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Fused router GEMV (`x @ gate_weight^T`) spreading 1 simdgroup per `(expert, row)`.
///
/// Eligible for bias-free `Float16`/`BFloat16`/`Float32` `gate_weight: [NE, K]` when
/// `K % 128 == 0`, `NE >= 32`, and `rows <= 16`; falls back cleanly to `matmul` otherwise.
pub fn router_gemv(x: &MlxArray, gate_weight: &MlxArray) -> Result<MlxArray, MlxError> {
    let x_shape = x.shape();
    let w_shape = gate_weight.shape();
    if x_shape.len() < 2 || w_shape.len() != 2 {
        return Err(MlxError::ShapeMismatch(format!(
            "router_gemv expects x=[..., K] and gate_weight=[NE, K], got x={x_shape:?}, w={w_shape:?}"
        )));
    }
    let n = w_shape[0];
    let k = w_shape[1];
    if *x_shape.last().unwrap() != k {
        return Err(MlxError::ShapeMismatch(format!(
            "router_gemv K mismatch: x={x_shape:?}, w={w_shape:?}"
        )));
    }
    let lead = &x_shape[..x_shape.len() - 1];
    let rows: i32 = lead.iter().copied().product();
    let dtype = x.dtype();
    let w_same = if gate_weight.dtype() == dtype {
        gate_weight.clone()
    } else {
        gate_weight.astype(dtype)?
    };

    if metal_is_available()
        && rows > 0
        && rows <= 16
        && k % 128 == 0
        && n >= 32
        && matches!(dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
    {
        let kernel = get_router_gemv_kernel()?;
        let nsg = 4i32;
        let total_sgs = n * rows;
        let num_tgs = (total_sgs + nsg - 1) / nsg;
        let mut out_shape = lead.to_vec();
        out_shape.push(n);
        let mut outs = kernel.apply(
            &[&x.reshape(&[rows, k])?, &w_same],
            &[&out_shape],
            &[dtype],
            (32, num_tgs * nsg, 1),
            (32, nsg, 1),
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("K", TemplateArg::Int(k)),
                ("N", TemplateArg::Int(n)),
                ("M", TemplateArg::Int(rows)),
                ("NSG", TemplateArg::Int(nsg)),
            ],
            None,
            false,
        )?;
        Ok(outs.pop().unwrap())
    } else {
        x.matmul(&w_same.transpose()?)
    }
}

/// Fused single-simdgroup Softmax + Top-K expert selection (`indices: Int32`,
/// `scores: Float32`). Uses BF16 packed-key `simd_max` selection for BFloat16 inputs.
pub fn router_softmax_topk(
    logits: &MlxArray,
    top_k: i32,
    norm_topk_prob: bool,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let shape = logits.shape();
    if shape.is_empty() {
        return Err(MlxError::ShapeMismatch(
            "router_softmax_topk requires non-scalar logits".into(),
        ));
    }
    let ne = *shape.last().unwrap();
    if top_k <= 0 || top_k > ne {
        return Err(MlxError::InvalidArg(format!(
            "router_softmax_topk top_k ({top_k}) must be in 1..={ne}"
        )));
    }
    let lead = &shape[..shape.len() - 1];
    let rows: i32 = lead.iter().copied().product::<i32>().max(1);
    let dtype = logits.dtype();

    if metal_is_available()
        && ne % 32 == 0
        && ne <= 512
        && top_k <= 16
        && rows <= 64
        && matches!(dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
    {
        let kernel = get_router_topk_kernel()?;
        let mut out_shape = lead.to_vec();
        out_shape.push(top_k);
        let outs = kernel.apply(
            &[&logits.reshape(&[rows, ne])?],
            &[&out_shape, &out_shape],
            &[Dtype::Int32, Dtype::Float32],
            (32, rows, 1),
            (32, 1, 1),
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("NE", TemplateArg::Int(ne)),
                ("K", TemplateArg::Int(top_k)),
                ("NORM_TOPK", TemplateArg::Bool(norm_topk_prob)),
            ],
            None,
            false,
        )?;
        let mut iter = outs.into_iter();
        return Ok((iter.next().unwrap(), iter.next().unwrap()));
    }

    // Composed fallback
    let logits_f32 = logits.astype(Dtype::Float32)?;
    let probs = ops::softmax_axis(&logits_f32, -1, true)?;
    let last_ax = (shape.len() - 1) as i32;
    let indices = if top_k < ne {
        let part = ops::argpartition_axis(&probs.neg()?, top_k - 1, -1)?;
        part.slice_axis(last_ax, 0, top_k)?.astype(Dtype::Int32)?
    } else {
        let all = MlxArray::arange(0.0, ne as f64, 1.0, Dtype::Int32)?;
        let mut bshape = vec![1i32; shape.len()];
        bshape[shape.len() - 1] = ne;
        ops::broadcast_to(&all.reshape(&bshape)?, &shape)?
    };
    let mut scores = ops::take_along_axis(&probs, &indices, -1)?;
    if norm_topk_prob {
        let denom = scores.sum_axis(-1, true)?;
        scores = scores.div(&denom)?;
    }
    Ok((indices, scores))
}

/// Fused router GEMV + Softmax + Top-K expert selection (`indices: [..., top_k] Int32`,
/// `weights: [..., top_k] Float32`).
pub fn router_gemv_topk(
    x: &MlxArray,
    gate_weight: &MlxArray,
    top_k: i32,
    norm_topk_prob: bool,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let logits = router_gemv(x, gate_weight)?;
    router_softmax_topk(&logits, top_k, norm_topk_prob)
}

// ============================================================================
// 3. 2-Launch Fused MoE Decode/Verify (`moe_routed_decode_verify`)
// ============================================================================

const MOE_LAUNCH1_ROUTED_ONLY_SOURCE: &str = r#"
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    const int window_row = int(threadgroup_position_in_grid.y) % M;
    const int b = int(threadgroup_position_in_grid.y) / M;
    const int blocks_per_expert = NI / ROWS;
    const int slot = b / blocks_per_expert;
    const int out_row = (b % blocks_per_expert) * ROWS + int(simd_gid) * RPS;
    const auto x_row = x + size_t(window_row) * K;
    const size_t expert = size_t(rhs[size_t(window_row) * TOPK + slot]);
    device T* y_row = y + size_t(window_row) * (TOPK * NI);

    float result[2 * RPS];
    qmv_affine_rows<T, R_BITS, R_GS, R_FAST, K, RPS, RPS>(
        qmv_as_u8(w), scales, biases, expert * size_t(2 * NI) + size_t(out_row),
        qmv_as_u8(w), scales, biases, expert * size_t(2 * NI) + size_t(NI + out_row),
        x_row, simd_lid, result);
    if (simd_lid == 0) {
      for (int r = 0; r < RPS; r++) {
        float g = float(static_cast<T>(result[r]));
        float u = float(static_cast<T>(result[r + RPS]));
        float sig = rumlx_sigmoid<float>(g);
        y_row[size_t(slot) * NI + out_row + r] = static_cast<T>((g * sig) * u);
      }
    }
"#;

const MOE_LAUNCH1_WITH_SHARED_SOURCE: &str = r#"
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    const int window_row = int(threadgroup_position_in_grid.y) % M;
    int b = int(threadgroup_position_in_grid.y) / M;
    const auto x_row = x + size_t(window_row) * K;
    device T* y_row = y + size_t(window_row) * (TOPK * NI + NS + 1);

    float result[2 * RPS];
    if (b == 0) {
      // Shared expert gate scalar (dense or quantized): placed first to overlap serial K walk.
      if (simd_gid == 0) {
        if constexpr (G_DENSE) {
          qmv_dense_rows<T, K, 1>(g_w_dense, x_row, simd_lid, result);
        } else {
          qmv_affine_rows<T, G_BITS, G_GS, G_FAST, K, 1, 0>(
              qmv_as_u8(g_w), g_s, g_b, 0,
              qmv_as_u8(g_w), g_s, g_b, 0,
              x_row, simd_lid, result);
        }
        if (simd_lid == 0) {
          y_row[TOPK * NI + NS] = static_cast<T>(result[0]);
        }
      }
      return;
    }
    const int shared_blocks = NS / ROWS;
    if (b <= shared_blocks) {
      const int out_row = (b - 1) * ROWS + int(simd_gid) * RPS;
      qmv_affine_rows<T, S_BITS, S_GS, S_FAST, K, RPS, RPS>(
          qmv_as_u8(sg_w), sg_s, sg_b, size_t(out_row),
          qmv_as_u8(su_w), su_s, su_b, size_t(out_row),
          x_row, simd_lid, result);
      if (simd_lid == 0) {
        for (int r = 0; r < RPS; r++) {
          float g = float(static_cast<T>(result[r]));
          float u = float(static_cast<T>(result[r + RPS]));
          float sig = rumlx_sigmoid<float>(g);
          y_row[TOPK * NI + out_row + r] = static_cast<T>((g * sig) * u);
        }
      }
      return;
    }
    b -= 1 + shared_blocks;
    const int blocks_per_expert = NI / ROWS;
    const int slot = b / blocks_per_expert;
    const int out_row = (b % blocks_per_expert) * ROWS + int(simd_gid) * RPS;
    const size_t expert = size_t(rhs[size_t(window_row) * TOPK + slot]);
    qmv_affine_rows<T, R_BITS, R_GS, R_FAST, K, RPS, RPS>(
        qmv_as_u8(w), scales, biases, expert * size_t(2 * NI) + size_t(out_row),
        qmv_as_u8(w), scales, biases, expert * size_t(2 * NI) + size_t(NI + out_row),
        x_row, simd_lid, result);
    if (simd_lid == 0) {
      for (int r = 0; r < RPS; r++) {
        float g = float(static_cast<T>(result[r]));
        float u = float(static_cast<T>(result[r + RPS]));
        float sig = rumlx_sigmoid<float>(g);
        y_row[size_t(slot) * NI + out_row + r] = static_cast<T>((g * sig) * u);
      }
    }
"#;

const MOE_LAUNCH2_ROUTED_ONLY_SOURCE: &str = r#"
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int window_row = int(tid.y) % M;
    const int out_row = (int(tid.y) / M) * RPS;
    const int slot = int(simd_gid);
    threadgroup float part[TOPK * RPS];
    float result[RPS];

    const auto x_row = x + size_t(window_row) * (TOPK * K);
    const auto rhs_row = rhs + size_t(window_row) * TOPK;
    const auto scores_row = scores + size_t(window_row) * TOPK;
    device T* y_row = y + size_t(window_row) * N;

    const size_t expert = size_t(rhs_row[slot]);
    qmv_affine_rows<T, RD_BITS, RD_GS, RD_FAST, K, RPS, 0>(
        qmv_as_u8(w), scales, biases, expert * size_t(N) + size_t(out_row),
        qmv_as_u8(w), scales, biases, expert * size_t(N) + size_t(out_row),
        x_row + size_t(slot) * K, simd_lid, result);

    if (simd_lid == 0) {
      for (int r = 0; r < RPS; r++) {
        part[slot * RPS + r] = float(static_cast<T>(result[r]));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0 && int(simd_lid) < RPS) {
      const int r = int(simd_lid);
      float acc = 0.0f;
      for (int j = 0; j < TOPK; ++j) {
        acc += part[j * RPS + r] * scores_row[j];
      }
      y_row[out_row + r] = static_cast<T>(acc);
    }
"#;

const MOE_LAUNCH2_WITH_SHARED_SOURCE: &str = r#"
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int window_row = int(tid.y) % M;
    const int out_row = (int(tid.y) / M) * RPS;
    const int slot = int(simd_gid);
    threadgroup float part[(TOPK + 1) * RPS];
    float result[RPS];

    const auto x_row = x + size_t(window_row) * (TOPK * K + KS + 1);
    const auto rhs_row = rhs + size_t(window_row) * TOPK;
    const auto scores_row = scores + size_t(window_row) * TOPK;
    device T* y_row = y + size_t(window_row) * N;

    if (slot == TOPK) {
      qmv_affine_rows<T, SD_BITS, SD_GS, SD_FAST, KS, RPS, 0>(
          qmv_as_u8(sd_w), sd_s, sd_b, size_t(out_row),
          qmv_as_u8(sd_w), sd_s, sd_b, size_t(out_row),
          x_row + size_t(TOPK) * K, simd_lid, result);
    } else {
      const size_t expert = size_t(rhs_row[slot]);
      qmv_affine_rows<T, RD_BITS, RD_GS, RD_FAST, K, RPS, 0>(
          qmv_as_u8(w), scales, biases, expert * size_t(N) + size_t(out_row),
          qmv_as_u8(w), scales, biases, expert * size_t(N) + size_t(out_row),
          x_row + size_t(slot) * K, simd_lid, result);
    }

    if (simd_lid == 0) {
      for (int r = 0; r < RPS; r++) {
        part[slot * RPS + r] = float(static_cast<T>(result[r]));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0 && int(simd_lid) < RPS) {
      const int r = int(simd_lid);
      float acc = 0.0f;
      for (int j = 0; j < TOPK; ++j) {
        acc += part[j * RPS + r] * scores_row[j];
      }
      float sh_val = part[TOPK * RPS + r];
      if constexpr (HAS_SHARED_GATE) {
        float g = float(x_row[TOPK * K + KS]);
        float sg = rumlx_sigmoid<float>(g);
        acc += sg * sh_val;
      } else {
        acc += sh_val;
      }
      y_row[out_row + r] = static_cast<T>(acc);
    }
"#;

const MOE_LAUNCH1_INLINE_ROUTED_SOURCE: &str = r#"
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    const int window_row = int(threadgroup_position_in_grid.y) % M;
    int b = int(threadgroup_position_in_grid.y) / M;
    const auto logits_row = logits + size_t(window_row) * NE;

    if (b == 0) {
      if (simd_gid == 0) {
        rumlx_router_topk_selector<L_T, NE, TOPK, NORM_TOPK>::run(
            logits_row,
            simd_lid,
            indices + size_t(window_row) * TOPK,
            scores + size_t(window_row) * TOPK);
      }
      return;
    }

    b -= 1;
    const int blocks_per_expert = NI / ROWS;
    const int slot = b / blocks_per_expert;
    const int out_row = (b % blocks_per_expert) * ROWS + int(simd_gid) * RPS;
    const auto x_row = x + size_t(window_row) * K;
    const size_t expert = size_t(
        rumlx_router_topk_selector<L_T, NE, TOPK, NORM_TOPK>::nth(logits_row, simd_lid, slot));
    device T* y_row = y + size_t(window_row) * (TOPK * NI);

    float result[2 * RPS];
    qmv_affine_rows<T, R_BITS, R_GS, R_FAST, K, RPS, RPS>(
        qmv_as_u8(w), scales, biases, expert * size_t(2 * NI) + size_t(out_row),
        qmv_as_u8(w), scales, biases, expert * size_t(2 * NI) + size_t(NI + out_row),
        x_row, simd_lid, result);
    if (simd_lid == 0) {
      for (int r = 0; r < RPS; r++) {
        float g = float(static_cast<T>(result[r]));
        float u = float(static_cast<T>(result[r + RPS]));
        float sig = rumlx_sigmoid<float>(g);
        y_row[size_t(slot) * NI + out_row + r] = static_cast<T>((g * sig) * u);
      }
    }
"#;

const MOE_LAUNCH1_INLINE_SHARED_SOURCE: &str = r#"
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    const int window_row = int(threadgroup_position_in_grid.y) % M;
    int b = int(threadgroup_position_in_grid.y) / M;
    const auto x_row = x + size_t(window_row) * K;
    const auto logits_row = logits + size_t(window_row) * NE;
    device T* y_row = y + size_t(window_row) * (TOPK * NI + NS + 1);

    float result[2 * RPS];
    if (b == 0) {
      if (simd_gid == 0) {
        if constexpr (G_DENSE) {
          qmv_dense_rows<T, K, 1>(g_w_dense, x_row, simd_lid, result);
        } else {
          qmv_affine_rows<T, G_BITS, G_GS, G_FAST, K, 1, 0>(
              qmv_as_u8(g_w), g_s, g_b, 0,
              qmv_as_u8(g_w), g_s, g_b, 0,
              x_row, simd_lid, result);
        }
        if (simd_lid == 0) {
          y_row[TOPK * NI + NS] = static_cast<T>(result[0]);
        }
      } else if (simd_gid == 1) {
        rumlx_router_topk_selector<L_T, NE, TOPK, NORM_TOPK>::run(
            logits_row,
            simd_lid,
            indices + size_t(window_row) * TOPK,
            scores + size_t(window_row) * TOPK);
      }
      return;
    }
    const int shared_blocks = NS / ROWS;
    if (b <= shared_blocks) {
      const int out_row = (b - 1) * ROWS + int(simd_gid) * RPS;
      qmv_affine_rows<T, S_BITS, S_GS, S_FAST, K, RPS, RPS>(
          qmv_as_u8(sg_w), sg_s, sg_b, size_t(out_row),
          qmv_as_u8(su_w), su_s, su_b, size_t(out_row),
          x_row, simd_lid, result);
      if (simd_lid == 0) {
        for (int r = 0; r < RPS; r++) {
          float g = float(static_cast<T>(result[r]));
          float u = float(static_cast<T>(result[r + RPS]));
          float sig = rumlx_sigmoid<float>(g);
          y_row[TOPK * NI + out_row + r] = static_cast<T>((g * sig) * u);
        }
      }
      return;
    }
    b -= 1 + shared_blocks;
    const int blocks_per_expert = NI / ROWS;
    const int slot = b / blocks_per_expert;
    const int out_row = (b % blocks_per_expert) * ROWS + int(simd_gid) * RPS;
    const size_t expert = size_t(
        rumlx_router_topk_selector<L_T, NE, TOPK, NORM_TOPK>::nth(logits_row, simd_lid, slot));
    qmv_affine_rows<T, R_BITS, R_GS, R_FAST, K, RPS, RPS>(
        qmv_as_u8(w), scales, biases, expert * size_t(2 * NI) + size_t(out_row),
        qmv_as_u8(w), scales, biases, expert * size_t(2 * NI) + size_t(NI + out_row),
        x_row, simd_lid, result);
    if (simd_lid == 0) {
      for (int r = 0; r < RPS; r++) {
        float g = float(static_cast<T>(result[r]));
        float u = float(static_cast<T>(result[r + RPS]));
        float sig = rumlx_sigmoid<float>(g);
        y_row[size_t(slot) * NI + out_row + r] = static_cast<T>((g * sig) * u);
      }
    }
"#;

static MOE_L1_ROUTED_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();
static MOE_L1_SHARED_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();
static MOE_L1_INLINE_ROUTED_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();
static MOE_L1_INLINE_SHARED_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();
static MOE_L2_ROUTED_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();
static MOE_L2_SHARED_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_moe_l1_inline_routed_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = MOE_L1_INLINE_ROUTED_KERNEL.get_or_init(|| {
        let header = format!("{QMV_AFFINE_HEADER}\n{ROUTER_TOPK_HEADER}");
        MetalKernel::new(
            "rumlx_moe_l1_inline_routed_gate_up_swiglu",
            &["x", "w", "scales", "biases", "logits"],
            &["y", "indices", "scores"],
            MOE_LAUNCH1_INLINE_ROUTED_SOURCE,
            &header,
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_moe_l1_inline_shared_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = MOE_L1_INLINE_SHARED_KERNEL.get_or_init(|| {
        let header = format!("{QMV_AFFINE_HEADER}\n{ROUTER_TOPK_HEADER}");
        MetalKernel::new(
            "rumlx_moe_l1_inline_shared_gate_up_swiglu",
            &[
                "x",
                "w",
                "scales",
                "biases",
                "logits",
                "sg_w",
                "sg_s",
                "sg_b",
                "su_w",
                "su_s",
                "su_b",
                "g_w",
                "g_s",
                "g_b",
                "g_w_dense",
            ],
            &["y", "indices", "scores"],
            MOE_LAUNCH1_INLINE_SHARED_SOURCE,
            &header,
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_moe_l1_routed_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = MOE_L1_ROUTED_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_moe_l1_routed_gate_up_swiglu",
            &["x", "w", "scales", "biases", "rhs"],
            &["y"],
            MOE_LAUNCH1_ROUTED_ONLY_SOURCE,
            QMV_AFFINE_HEADER,
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_moe_l1_shared_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = MOE_L1_SHARED_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_moe_l1_shared_gate_up_swiglu",
            &[
                "x",
                "w",
                "scales",
                "biases",
                "rhs",
                "sg_w",
                "sg_s",
                "sg_b",
                "su_w",
                "su_s",
                "su_b",
                "g_w",
                "g_s",
                "g_b",
                "g_w_dense",
            ],
            &["y"],
            MOE_LAUNCH1_WITH_SHARED_SOURCE,
            QMV_AFFINE_HEADER,
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_moe_l2_routed_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = MOE_L2_ROUTED_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_moe_l2_routed_down_combine",
            &["x", "w", "scales", "biases", "rhs", "scores"],
            &["y"],
            MOE_LAUNCH2_ROUTED_ONLY_SOURCE,
            QMV_AFFINE_HEADER,
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_moe_l2_shared_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = MOE_L2_SHARED_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_moe_l2_shared_down_combine",
            &[
                "x", "w", "scales", "biases", "sd_w", "sd_s", "sd_b", "rhs", "scores",
            ],
            &["y"],
            MOE_LAUNCH2_WITH_SHARED_SOURCE,
            QMV_AFFINE_HEADER,
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Parameters for one affine quantized expert bank bound via 1-expert views.
#[derive(Debug, Clone)]
pub struct MoeQuantBankView<'a> {
    /// 1-expert view (or full stacked array) of packed `[E, out_dims, packed_in]`.
    pub weight_view: &'a MlxArray,
    /// 1-expert view (or full stacked array) of scales `[E, out_dims, in / gs]`.
    pub scales_view: &'a MlxArray,
    /// 1-expert view (or full stacked array) of biases `[E, out_dims, in / gs]`.
    pub biases_view: &'a MlxArray,
    pub group_size: i32,
    pub bits: i32,
    pub out_dims: i32,
    pub in_dims: i32,
}

/// Optional shared expert + gate bundle folded directly into [`moe_routed_decode_verify`].
#[derive(Debug, Clone)]
pub struct MoeSharedExpertBundle<'a> {
    pub gate_proj: &'a QuantizedLinear,
    pub up_proj: &'a QuantizedLinear,
    pub down_proj: &'a QuantizedLinear,
    /// Optional sigmoid-gated scalar projection (`[1, hidden]`).
    pub shared_gate: Option<&'a MaybeQuantizedLinear>,
}

fn affine_fmt_supported(bits: i32, gs: i32, mode: QuantMode) -> bool {
    mode == QuantMode::Affine && matches!(bits, 4 | 5 | 6 | 8) && matches!(gs, 32 | 64 | 128)
}

/// 2-Launch fused MoE decode / MTP verify kernel (`M = B * L <= 16`):
/// - **Launch 1**: routed `gate_up + SwiGLU` (and optionally shared `gate_up + SwiGLU` +
///   `shared_expert_gate`) using 1-expert views to bypass MLX's 50MB Command Buffer cap.
/// - **Launch 2**: `TOPK` (+ 1 shared) parallel simdgroups computing `down_proj` +
///   score-weighted sum + `sigmoid(shared_gate) * shared_out` in one write to `[B, L, H]`.
///
/// Supports `bits ∈ {4, 5, 6, 8}`, `group_size ∈ {32, 64, 128}`, `Float16`/`BFloat16`.
/// Returns `Ok(None)` if inputs fall outside fused geometry so callers fall back cleanly.
#[allow(non_snake_case)]
pub fn moe_routed_decode_verify(
    x: &MlxArray,
    indices: &MlxArray,
    scores: &MlxArray,
    gate_up: &MoeQuantBankView<'_>,
    down: &MoeQuantBankView<'_>,
    shared: Option<&MoeSharedExpertBundle<'_>>,
) -> Result<Option<MlxArray>, MlxError> {
    if !metal_is_available() {
        return Ok(None);
    }
    let x_shape = x.shape();
    if x_shape.len() != 3 {
        return Ok(None);
    }
    let (B, L, H) = (x_shape[0], x_shape[1], x_shape[2]);
    let M = B * L;
    let dtype = x.dtype();
    if M <= 0 || M > 16 || !matches!(dtype, Dtype::Float16 | Dtype::BFloat16) {
        return Ok(None);
    }
    let top_k = indices.dim(2);
    if top_k <= 0 || top_k > 15 {
        return Ok(None);
    }

    let ni = gate_up.out_dims / 2;
    if gate_up.out_dims != 2 * ni || gate_up.in_dims != H || down.in_dims != ni || down.out_dims != H
    {
        return Ok(None);
    }
    if !affine_fmt_supported(gate_up.bits, gate_up.group_size, QuantMode::Affine)
        || !affine_fmt_supported(down.bits, down.group_size, QuantMode::Affine)
    {
        return Ok(None);
    }
    if gate_up.scales_view.dtype() != dtype
        || gate_up.biases_view.dtype() != dtype
        || down.scales_view.dtype() != dtype
        || down.biases_view.dtype() != dtype
    {
        return Ok(None);
    }

    // Tile geometry: Launch 1 uses NSG=2, RPS=2 (ROWS=4); Launch 2 uses RPS=2 (M=1) or 4 (M>1)
    let l1_nsg = 2i32;
    let l1_rps = 2i32;
    let l1_rows = l1_nsg * l1_rps; // 4
    let l2_rps = if M == 1 || H % 4 != 0 { 2i32 } else { 4i32 };
    if ni % l1_rows != 0 || H % l2_rps != 0 || H % gate_up.group_size != 0 || ni % down.group_size != 0
    {
        return Ok(None);
    }

    let r_fast = i32::from(qmv_fast_layout(H, gate_up.bits));
    let rd_fast = i32::from(qmv_fast_layout(ni, down.bits));
    let x_2d = x.reshape(&[M, H])?;
    let rhs_2d = indices.astype(Dtype::Int32)?.reshape(&[M, top_k])?;
    let scores_2d = scores.astype(Dtype::Float32)?.reshape(&[M, top_k])?;

    if let Some(sh) = shared {
        // Check shared expert eligibility (quantized affine, matching dtype, no linear bias)
        let ns = sh.gate_proj.out_features();
        let sh_ok = sh.up_proj.out_features() == ns
            && sh.gate_proj.in_features() == H
            && sh.up_proj.in_features() == H
            && sh.down_proj.in_features() == ns
            && sh.down_proj.out_features() == H
            && sh.gate_proj.bits == sh.up_proj.bits
            && sh.gate_proj.group_size == sh.up_proj.group_size
            && sh.gate_proj.mode == QuantMode::Affine
            && sh.up_proj.mode == QuantMode::Affine
            && sh.down_proj.mode == QuantMode::Affine
            && affine_fmt_supported(sh.gate_proj.bits, sh.gate_proj.group_size, sh.gate_proj.mode)
            && affine_fmt_supported(sh.down_proj.bits, sh.down_proj.group_size, sh.down_proj.mode)
            && sh.gate_proj.biases.is_some()
            && sh.up_proj.biases.is_some()
            && sh.down_proj.biases.is_some()
            && sh.gate_proj.bias.is_none()
            && sh.up_proj.bias.is_none()
            && sh.down_proj.bias.is_none()
            && sh.gate_proj.scales.dtype() == dtype
            && sh.up_proj.scales.dtype() == dtype
            && sh.down_proj.scales.dtype() == dtype
            && ns % l1_rows == 0
            && ns % sh.down_proj.group_size == 0
            && H % sh.gate_proj.group_size == 0;
        if !sh_ok {
            return Ok(None);
        }

        // Prepare shared_gate operands (dense or quantized or dummy when absent)
        let dummy_u32 = MlxArray::zeros(&[1], Dtype::UInt32)?;
        let dummy_t = MlxArray::zeros(&[1], dtype)?;
        let (has_shared_gate, g_dense, g_bits, g_gs, g_fast, g_w, g_s, g_b, g_w_dense) =
            match sh.shared_gate {
                None => (
                    false,
                    true,
                    4i32,
                    64i32,
                    0i32,
                    dummy_u32.clone(),
                    dummy_t.clone(),
                    dummy_t.clone(),
                    MlxArray::zeros(&[1, H], dtype)?,
                ),
                Some(MaybeQuantizedLinear::Dense(lin)) => {
                    if lin.bias.is_some() || lin.out_features() != 1 || lin.in_features() != H {
                        return Ok(None);
                    }
                    let gw = if lin.weight.dtype() == dtype {
                        lin.weight.clone()
                    } else {
                        lin.weight.astype(dtype)?
                    };
                    (
                        true,
                        true,
                        4i32,
                        64i32,
                        0i32,
                        dummy_u32.clone(),
                        dummy_t.clone(),
                        dummy_t.clone(),
                        gw,
                    )
                }
                Some(MaybeQuantizedLinear::Quantized(ql)) => {
                    if ql.bias.is_some()
                        || ql.biases.is_none()
                        || ql.out_features() != 1
                        || ql.in_features() != H
                        || ql.scales.dtype() != dtype
                        || !affine_fmt_supported(ql.bits, ql.group_size, ql.mode)
                    {
                        return Ok(None);
                    }
                    (
                        true,
                        false,
                        ql.bits,
                        ql.group_size,
                        i32::from(qmv_fast_layout(H, ql.bits)),
                        ql.weight.clone(),
                        ql.scales.clone(),
                        ql.biases.as_ref().unwrap().clone(),
                        dummy_t.clone(),
                    )
                }
                Some(
                    MaybeQuantizedLinear::Gguf(_)
                    | MaybeQuantizedLinear::Oqh(_)
                    | MaybeQuantizedLinear::Trellis(_),
                ) => return Ok(None),
            };

        let s_fast = i32::from(qmv_fast_layout(H, sh.gate_proj.bits));
        let sd_fast = i32::from(qmv_fast_layout(ns, sh.down_proj.bits));
        let l1_blocks = 1 + (ns / l1_rows) + top_k * (ni / l1_rows);
        let inter_width = top_k * ni + ns + 1;

        let k1 = get_moe_l1_shared_kernel()?;
        let mut inter_outs = k1.apply(
            &[
                &x_2d,
                gate_up.weight_view,
                gate_up.scales_view,
                gate_up.biases_view,
                &rhs_2d,
                &sh.gate_proj.weight,
                &sh.gate_proj.scales,
                sh.gate_proj.biases.as_ref().unwrap(),
                &sh.up_proj.weight,
                &sh.up_proj.scales,
                sh.up_proj.biases.as_ref().unwrap(),
                &g_w,
                &g_s,
                &g_b,
                &g_w_dense,
            ],
            &[&[M, inter_width]],
            &[dtype],
            (32, l1_blocks * M * l1_nsg, 1),
            (32, l1_nsg, 1),
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("K", TemplateArg::Int(H)),
                ("NI", TemplateArg::Int(ni)),
                ("NS", TemplateArg::Int(ns)),
                ("TOPK", TemplateArg::Int(top_k)),
                ("M", TemplateArg::Int(M)),
                ("NSG", TemplateArg::Int(l1_nsg)),
                ("RPS", TemplateArg::Int(l1_rps)),
                ("R_BITS", TemplateArg::Int(gate_up.bits)),
                ("R_GS", TemplateArg::Int(gate_up.group_size)),
                ("R_FAST", TemplateArg::Int(r_fast)),
                ("S_BITS", TemplateArg::Int(sh.gate_proj.bits)),
                ("S_GS", TemplateArg::Int(sh.gate_proj.group_size)),
                ("S_FAST", TemplateArg::Int(s_fast)),
                ("G_DENSE", TemplateArg::Bool(g_dense)),
                ("G_BITS", TemplateArg::Int(g_bits)),
                ("G_GS", TemplateArg::Int(g_gs)),
                ("G_FAST", TemplateArg::Int(g_fast)),
            ],
            None,
            false,
        )?;
        let inter = inter_outs.pop().unwrap();

        let k2 = get_moe_l2_shared_kernel()?;
        let npart = top_k + 1;
        let l2_tgs_y = (H / l2_rps) * M;
        let mut final_outs = k2.apply(
            &[
                &inter,
                down.weight_view,
                down.scales_view,
                down.biases_view,
                &sh.down_proj.weight,
                &sh.down_proj.scales,
                sh.down_proj.biases.as_ref().unwrap(),
                &rhs_2d,
                &scores_2d,
            ],
            &[&[B, L, H]],
            &[dtype],
            (32, l2_tgs_y * npart, 1),
            (32, npart, 1),
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("K", TemplateArg::Int(ni)),
                ("KS", TemplateArg::Int(ns)),
                ("N", TemplateArg::Int(H)),
                ("TOPK", TemplateArg::Int(top_k)),
                ("M", TemplateArg::Int(M)),
                ("RPS", TemplateArg::Int(l2_rps)),
                ("RD_BITS", TemplateArg::Int(down.bits)),
                ("RD_GS", TemplateArg::Int(down.group_size)),
                ("RD_FAST", TemplateArg::Int(rd_fast)),
                ("SD_BITS", TemplateArg::Int(sh.down_proj.bits)),
                ("SD_GS", TemplateArg::Int(sh.down_proj.group_size)),
                ("SD_FAST", TemplateArg::Int(sd_fast)),
                ("HAS_SHARED_GATE", TemplateArg::Bool(has_shared_gate)),
            ],
            None,
            false,
        )?;
        record_dispatched_kernel(VerifyQmmKernelKind::MoeRoutedDecodeVerify);
        return Ok(Some(final_outs.pop().unwrap()));
    }

    // Routed-only 2-launch path
    let l1_blocks = top_k * (ni / l1_rows);
    let k1 = get_moe_l1_routed_kernel()?;
    let mut inter_outs = k1.apply(
        &[
            &x_2d,
            gate_up.weight_view,
            gate_up.scales_view,
            gate_up.biases_view,
            &rhs_2d,
        ],
        &[&[M, top_k * ni]],
        &[dtype],
        (32, l1_blocks * M * l1_nsg, 1),
        (32, l1_nsg, 1),
        &[
            ("T", TemplateArg::Dtype(dtype)),
            ("K", TemplateArg::Int(H)),
            ("NI", TemplateArg::Int(ni)),
            ("TOPK", TemplateArg::Int(top_k)),
            ("M", TemplateArg::Int(M)),
            ("NSG", TemplateArg::Int(l1_nsg)),
            ("RPS", TemplateArg::Int(l1_rps)),
            ("R_BITS", TemplateArg::Int(gate_up.bits)),
            ("R_GS", TemplateArg::Int(gate_up.group_size)),
            ("R_FAST", TemplateArg::Int(r_fast)),
        ],
        None,
        false,
    )?;
    let inter = inter_outs.pop().unwrap();

    let k2 = get_moe_l2_routed_kernel()?;
    let l2_tgs_y = (H / l2_rps) * M;
    let mut final_outs = k2.apply(
        &[
            &inter,
            down.weight_view,
            down.scales_view,
            down.biases_view,
            &rhs_2d,
            &scores_2d,
        ],
        &[&[B, L, H]],
        &[dtype],
        (32, l2_tgs_y * top_k, 1),
        (32, top_k, 1),
        &[
            ("T", TemplateArg::Dtype(dtype)),
            ("K", TemplateArg::Int(ni)),
            ("N", TemplateArg::Int(H)),
            ("TOPK", TemplateArg::Int(top_k)),
            ("M", TemplateArg::Int(M)),
            ("RPS", TemplateArg::Int(l2_rps)),
            ("RD_BITS", TemplateArg::Int(down.bits)),
            ("RD_GS", TemplateArg::Int(down.group_size)),
            ("RD_FAST", TemplateArg::Int(rd_fast)),
        ],
        None,
        false,
    )?;
    record_dispatched_kernel(VerifyQmmKernelKind::MoeRoutedDecodeVerify);
    Ok(Some(final_outs.pop().unwrap()))
}

/// 2-Launch fused MoE decode/verify with **inline softmax + top-k** folded into
/// Launch 1 (`M <= 3`), eliminating the standalone router softmax+top-k launch
/// (40 layers save 40 Metal launches per decode/verify cycle).
///
/// Consumes raw router `logits: [B, L, num_experts]` directly, writes exact
/// `(indices: [B, L, top_k] Int32, scores: [B, L, top_k] Float32)` inside Launch 1
/// block 0 (identical arithmetic and tie-breaking to [`router_softmax_topk`]),
/// and recomputes each expert's selection in registers inside routed blocks.
///
/// Returns `Ok(Some((hidden, indices)))` when executed, or `Ok(None)` to fall back.
#[allow(non_snake_case, clippy::too_many_arguments)]
pub fn moe_routed_decode_verify_inline_router(
    x: &MlxArray,
    logits: &MlxArray,
    top_k: i32,
    norm_topk_prob: bool,
    gate_up: &MoeQuantBankView<'_>,
    down: &MoeQuantBankView<'_>,
    shared: Option<&MoeSharedExpertBundle<'_>>,
) -> Result<Option<(MlxArray, MlxArray)>, MlxError> {
    if !metal_is_available() {
        return Ok(None);
    }
    let x_shape = x.shape();
    let l_shape = logits.shape();
    if x_shape.len() != 3 || l_shape.len() != 3 {
        return Ok(None);
    }
    let (B, L, H) = (x_shape[0], x_shape[1], x_shape[2]);
    let M = B * L;
    let ne = l_shape[2];
    let dtype = x.dtype();
    let l_dtype = logits.dtype();
    if M <= 0
        || M > 3
        || l_shape[0] != B
        || l_shape[1] != L
        || ne % 32 != 0
        || ne <= 0
        || ne > 512
        || top_k <= 0
        || top_k > 15
        || !matches!(dtype, Dtype::Float16 | Dtype::BFloat16)
        || !matches!(l_dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
    {
        return Ok(None);
    }

    let ni = gate_up.out_dims / 2;
    if gate_up.out_dims != 2 * ni || gate_up.in_dims != H || down.in_dims != ni || down.out_dims != H
    {
        return Ok(None);
    }
    if !affine_fmt_supported(gate_up.bits, gate_up.group_size, QuantMode::Affine)
        || !affine_fmt_supported(down.bits, down.group_size, QuantMode::Affine)
    {
        return Ok(None);
    }
    if gate_up.scales_view.dtype() != dtype
        || gate_up.biases_view.dtype() != dtype
        || down.scales_view.dtype() != dtype
        || down.biases_view.dtype() != dtype
    {
        return Ok(None);
    }

    let l1_nsg = 2i32;
    let l1_rps = 2i32;
    let l1_rows = l1_nsg * l1_rps;
    let l2_rps = if M == 1 || H % 4 != 0 { 2i32 } else { 4i32 };
    if ni % l1_rows != 0 || H % l2_rps != 0 || H % gate_up.group_size != 0 || ni % down.group_size != 0
    {
        return Ok(None);
    }

    let r_fast = i32::from(qmv_fast_layout(H, gate_up.bits));
    let rd_fast = i32::from(qmv_fast_layout(ni, down.bits));
    let x_2d = x.reshape(&[M, H])?;
    let logits_2d = logits.reshape(&[M, ne])?;

    if let Some(sh) = shared {
        let ns = sh.gate_proj.out_features();
        let sh_ok = sh.up_proj.out_features() == ns
            && sh.gate_proj.in_features() == H
            && sh.up_proj.in_features() == H
            && sh.down_proj.in_features() == ns
            && sh.down_proj.out_features() == H
            && sh.gate_proj.bits == sh.up_proj.bits
            && sh.gate_proj.group_size == sh.up_proj.group_size
            && sh.gate_proj.mode == QuantMode::Affine
            && sh.up_proj.mode == QuantMode::Affine
            && sh.down_proj.mode == QuantMode::Affine
            && affine_fmt_supported(sh.gate_proj.bits, sh.gate_proj.group_size, sh.gate_proj.mode)
            && affine_fmt_supported(sh.down_proj.bits, sh.down_proj.group_size, sh.down_proj.mode)
            && sh.gate_proj.biases.is_some()
            && sh.up_proj.biases.is_some()
            && sh.down_proj.biases.is_some()
            && sh.gate_proj.bias.is_none()
            && sh.up_proj.bias.is_none()
            && sh.down_proj.bias.is_none()
            && sh.gate_proj.scales.dtype() == dtype
            && sh.up_proj.scales.dtype() == dtype
            && sh.down_proj.scales.dtype() == dtype
            && ns % l1_rows == 0
            && ns % sh.down_proj.group_size == 0
            && H % sh.gate_proj.group_size == 0;
        if !sh_ok {
            return Ok(None);
        }

        let dummy_u32 = MlxArray::zeros(&[1], Dtype::UInt32)?;
        let dummy_t = MlxArray::zeros(&[1], dtype)?;
        let (has_shared_gate, g_dense, g_bits, g_gs, g_fast, g_w, g_s, g_b, g_w_dense) =
            match sh.shared_gate {
                None => (
                    false,
                    true,
                    4i32,
                    64i32,
                    0i32,
                    dummy_u32.clone(),
                    dummy_t.clone(),
                    dummy_t.clone(),
                    MlxArray::zeros(&[1, H], dtype)?,
                ),
                Some(MaybeQuantizedLinear::Dense(lin)) => {
                    if lin.bias.is_some() || lin.out_features() != 1 || lin.in_features() != H {
                        return Ok(None);
                    }
                    let gw = if lin.weight.dtype() == dtype {
                        lin.weight.clone()
                    } else {
                        lin.weight.astype(dtype)?
                    };
                    (
                        true,
                        true,
                        4i32,
                        64i32,
                        0i32,
                        dummy_u32.clone(),
                        dummy_t.clone(),
                        dummy_t.clone(),
                        gw,
                    )
                }
                Some(MaybeQuantizedLinear::Quantized(ql)) => {
                    if ql.bias.is_some()
                        || ql.biases.is_none()
                        || ql.out_features() != 1
                        || ql.in_features() != H
                        || ql.scales.dtype() != dtype
                        || !affine_fmt_supported(ql.bits, ql.group_size, ql.mode)
                    {
                        return Ok(None);
                    }
                    (
                        true,
                        false,
                        ql.bits,
                        ql.group_size,
                        i32::from(qmv_fast_layout(H, ql.bits)),
                        ql.weight.clone(),
                        ql.scales.clone(),
                        ql.biases.as_ref().unwrap().clone(),
                        dummy_t.clone(),
                    )
                }
                Some(
                    MaybeQuantizedLinear::Gguf(_)
                    | MaybeQuantizedLinear::Oqh(_)
                    | MaybeQuantizedLinear::Trellis(_),
                ) => return Ok(None),
            };

        let s_fast = i32::from(qmv_fast_layout(H, sh.gate_proj.bits));
        let sd_fast = i32::from(qmv_fast_layout(ns, sh.down_proj.bits));
        let l1_blocks = 1 + (ns / l1_rows) + top_k * (ni / l1_rows);
        let inter_width = top_k * ni + ns + 1;

        let k1 = get_moe_l1_inline_shared_kernel()?;
        let outs1 = k1.apply(
            &[
                &x_2d,
                gate_up.weight_view,
                gate_up.scales_view,
                gate_up.biases_view,
                &logits_2d,
                &sh.gate_proj.weight,
                &sh.gate_proj.scales,
                sh.gate_proj.biases.as_ref().unwrap(),
                &sh.up_proj.weight,
                &sh.up_proj.scales,
                sh.up_proj.biases.as_ref().unwrap(),
                &g_w,
                &g_s,
                &g_b,
                &g_w_dense,
            ],
            &[&[M, inter_width], &[M, top_k], &[M, top_k]],
            &[dtype, Dtype::Int32, Dtype::Float32],
            (32, l1_blocks * M * l1_nsg, 1),
            (32, l1_nsg, 1),
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("L_T", TemplateArg::Dtype(l_dtype)),
                ("NE", TemplateArg::Int(ne)),
                ("NORM_TOPK", TemplateArg::Bool(norm_topk_prob)),
                ("K", TemplateArg::Int(H)),
                ("NI", TemplateArg::Int(ni)),
                ("NS", TemplateArg::Int(ns)),
                ("TOPK", TemplateArg::Int(top_k)),
                ("M", TemplateArg::Int(M)),
                ("NSG", TemplateArg::Int(l1_nsg)),
                ("RPS", TemplateArg::Int(l1_rps)),
                ("R_BITS", TemplateArg::Int(gate_up.bits)),
                ("R_GS", TemplateArg::Int(gate_up.group_size)),
                ("R_FAST", TemplateArg::Int(r_fast)),
                ("S_BITS", TemplateArg::Int(sh.gate_proj.bits)),
                ("S_GS", TemplateArg::Int(sh.gate_proj.group_size)),
                ("S_FAST", TemplateArg::Int(s_fast)),
                ("G_DENSE", TemplateArg::Bool(g_dense)),
                ("G_BITS", TemplateArg::Int(g_bits)),
                ("G_GS", TemplateArg::Int(g_gs)),
                ("G_FAST", TemplateArg::Int(g_fast)),
            ],
            None,
            false,
        )?;
        let mut iter = outs1.into_iter();
        let inter = iter.next().unwrap();
        let rhs_2d = iter.next().unwrap();
        let scores_2d = iter.next().unwrap();

        let k2 = get_moe_l2_shared_kernel()?;
        let npart = top_k + 1;
        let l2_tgs_y = (H / l2_rps) * M;
        let mut final_outs = k2.apply(
            &[
                &inter,
                down.weight_view,
                down.scales_view,
                down.biases_view,
                &sh.down_proj.weight,
                &sh.down_proj.scales,
                sh.down_proj.biases.as_ref().unwrap(),
                &rhs_2d,
                &scores_2d,
            ],
            &[&[B, L, H]],
            &[dtype],
            (32, l2_tgs_y * npart, 1),
            (32, npart, 1),
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("K", TemplateArg::Int(ni)),
                ("KS", TemplateArg::Int(ns)),
                ("N", TemplateArg::Int(H)),
                ("TOPK", TemplateArg::Int(top_k)),
                ("M", TemplateArg::Int(M)),
                ("RPS", TemplateArg::Int(l2_rps)),
                ("RD_BITS", TemplateArg::Int(down.bits)),
                ("RD_GS", TemplateArg::Int(down.group_size)),
                ("RD_FAST", TemplateArg::Int(rd_fast)),
                ("SD_BITS", TemplateArg::Int(sh.down_proj.bits)),
                ("SD_GS", TemplateArg::Int(sh.down_proj.group_size)),
                ("SD_FAST", TemplateArg::Int(sd_fast)),
                ("HAS_SHARED_GATE", TemplateArg::Bool(has_shared_gate)),
            ],
            None,
            false,
        )?;
        record_dispatched_kernel(VerifyQmmKernelKind::MoeInlineRouterGateUp);
        return Ok(Some((
            final_outs.pop().unwrap(),
            rhs_2d.reshape(&[B, L, top_k])?,
        )));
    }

    // Routed-only inline-router 2-launch path
    let l1_blocks = 1 + top_k * (ni / l1_rows);
    let k1 = get_moe_l1_inline_routed_kernel()?;
    let outs1 = k1.apply(
        &[
            &x_2d,
            gate_up.weight_view,
            gate_up.scales_view,
            gate_up.biases_view,
            &logits_2d,
        ],
        &[&[M, top_k * ni], &[M, top_k], &[M, top_k]],
        &[dtype, Dtype::Int32, Dtype::Float32],
        (32, l1_blocks * M * l1_nsg, 1),
        (32, l1_nsg, 1),
        &[
            ("T", TemplateArg::Dtype(dtype)),
            ("L_T", TemplateArg::Dtype(l_dtype)),
            ("NE", TemplateArg::Int(ne)),
            ("NORM_TOPK", TemplateArg::Bool(norm_topk_prob)),
            ("K", TemplateArg::Int(H)),
            ("NI", TemplateArg::Int(ni)),
            ("TOPK", TemplateArg::Int(top_k)),
            ("M", TemplateArg::Int(M)),
            ("NSG", TemplateArg::Int(l1_nsg)),
            ("RPS", TemplateArg::Int(l1_rps)),
            ("R_BITS", TemplateArg::Int(gate_up.bits)),
            ("R_GS", TemplateArg::Int(gate_up.group_size)),
            ("R_FAST", TemplateArg::Int(r_fast)),
        ],
        None,
        false,
    )?;
    let mut iter = outs1.into_iter();
    let inter = iter.next().unwrap();
    let rhs_2d = iter.next().unwrap();
    let scores_2d = iter.next().unwrap();

    let k2 = get_moe_l2_routed_kernel()?;
    let l2_tgs_y = (H / l2_rps) * M;
    let mut final_outs = k2.apply(
        &[
            &inter,
            down.weight_view,
            down.scales_view,
            down.biases_view,
            &rhs_2d,
            &scores_2d,
        ],
        &[&[B, L, H]],
        &[dtype],
        (32, l2_tgs_y * top_k, 1),
        (32, top_k, 1),
        &[
            ("T", TemplateArg::Dtype(dtype)),
            ("K", TemplateArg::Int(ni)),
            ("N", TemplateArg::Int(H)),
            ("TOPK", TemplateArg::Int(top_k)),
            ("M", TemplateArg::Int(M)),
            ("RPS", TemplateArg::Int(l2_rps)),
            ("RD_BITS", TemplateArg::Int(down.bits)),
            ("RD_GS", TemplateArg::Int(down.group_size)),
            ("RD_FAST", TemplateArg::Int(rd_fast)),
        ],
        None,
        false,
    )?;
    record_dispatched_kernel(VerifyQmmKernelKind::MoeInlineRouterGateUp);
    Ok(Some((
        final_outs.pop().unwrap(),
        rhs_2d.reshape(&[B, L, top_k])?,
    )))
}

// ============================================================================
// 4. Prefill `moe_weighted_sum_tiled` (eliminates scatter_unsort & FP32 copies)
// ============================================================================

const MOE_WEIGHTED_SUM_TILED_SOURCE: &str = r#"
    constexpr int THREADS = 256;
    const uint token = threadgroup_position_in_grid.x;
    const uint lid = thread_index_in_threadgroup;
    if (token >= uint(TOKENS)) return;

    threadgroup uint rows[TOPK];
    threadgroup float score_tg[TOPK];
    const size_t route_base = size_t(token) * uint(TOPK);
    if (int(lid) < TOPK) {
      rows[lid] = uint(inv_order[route_base + lid]);
      score_tg[lid] = float(scores[route_base + lid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int d = int(lid); d < D; d += THREADS) {
      float acc = 0.0f;
      for (int k = 0; k < TOPK; ++k) {
        acc += float(x_sorted[size_t(rows[k]) * D + d]) * score_tg[k];
      }
      y[size_t(token) * D + d] = static_cast<T>(acc);
    }
"#;

static MOE_WEIGHTED_SUM_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_moe_weighted_sum_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = MOE_WEIGHTED_SUM_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_moe_weighted_sum_tiled",
            &["x_sorted", "inv_order", "scores"],
            &["y"],
            MOE_WEIGHTED_SUM_TILED_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Prefill MoE weighted sum consuming sorted expert outputs directly via `inv_order`,
/// eliminating `scatter_unsort` and `[B, L, top_k, D]` FP32 temporary allocations
/// (`3rd/omlx/omlx/custom_kernels/quant_matmul/csrc/affine_quantized.h:2629-2659`).
///
/// - `x_sorted`: `[tokens * top_k, D]` (or `[tokens * top_k, 1, D]`) in `F16`/`BF16`/`F32`
/// - `inv_order`: `[tokens * top_k]` (`UInt32` or `Int32`) mapping original `(token * top_k + k)`
///   to its row in `x_sorted`
/// - `scores`: `[..., top_k]` router weights
///
/// Returns `[tokens, D]` in `x_sorted.dtype()`.
pub fn moe_weighted_sum_tiled(
    x_sorted: &MlxArray,
    inv_order: &MlxArray,
    scores: &MlxArray,
    top_k: i32,
) -> Result<MlxArray, MlxError> {
    let x_shape = x_sorted.shape();
    let d = *x_shape.last().ok_or_else(|| {
        MlxError::ShapeMismatch("moe_weighted_sum_tiled expects non-scalar x_sorted".into())
    })?;
    let total_rows = (x_sorted.size() / (d as usize)) as i32;
    if top_k <= 0 || total_rows % top_k != 0 {
        return Err(MlxError::ShapeMismatch(format!(
            "moe_weighted_sum_tiled total_rows ({total_rows}) not divisible by top_k ({top_k})"
        )));
    }
    let tokens = total_rows / top_k;
    let dtype = x_sorted.dtype();
    if tokens == 0 {
        return MlxArray::zeros(&[0, d], dtype);
    }

    if metal_is_available()
        && top_k <= 32
        && matches!(dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
    {
        let kernel = get_moe_weighted_sum_kernel()?;
        let x_2d = x_sorted.reshape(&[total_rows, d])?;
        let inv_u32 = inv_order.astype(Dtype::UInt32)?.reshape(&[total_rows])?;
        let scores_f32 = scores.astype(Dtype::Float32)?.reshape(&[tokens, top_k])?;
        let mut outs = kernel.apply(
            &[&x_2d, &inv_u32, &scores_f32],
            &[&[tokens, d]],
            &[dtype],
            (tokens * 256, 1, 1),
            (256, 1, 1),
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("TOKENS", TemplateArg::Int(tokens)),
                ("TOPK", TemplateArg::Int(top_k)),
                ("D", TemplateArg::Int(d)),
            ],
            None,
            false,
        )?;
        return Ok(outs.pop().unwrap());
    }

    // Fallback
    let x_2d = x_sorted.reshape(&[total_rows, d])?;
    let unsorted = ops::take_axis(&x_2d, &inv_order.reshape(&[total_rows])?, 0)?
        .reshape(&[tokens, top_k, d])?;
    let sc = scores.astype(Dtype::Float32)?.reshape(&[tokens, top_k, 1])?;
    unsorted
        .astype(Dtype::Float32)?
        .mul(&sc)?
        .sum_axis(-2, false)?
        .astype(dtype)
}
