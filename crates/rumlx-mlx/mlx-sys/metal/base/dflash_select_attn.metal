// Baseline Metal 3.2 DFlash2 Turbo kernels compiled offline into
// `rumlx_mlx_base.metallib` with `-std=metal3.2 -mmacosx-version-min=15.0`
// (compatible with Apple Silicon M1–M6, NAX-free):
//
//   1. `rumlx_dflash2_select_{bf16,fp16,f32}`:
//      Single-launch fused left-to-right bilinear CandidateSelector with
//      trilinear predecessor/projection/successor codebook scoring, optional
//      softcap, greedy argmax or top_k / top_p / min_p / temperature inverse-CDF
//      stochastic sampling, and sparse log-probability density + confidence output.
//   2. `rumlx_dflash_block_attention_{d256,d512}_{bf16,fp16,f32}`:
//      Zero-copy in-place ring-cache sliding-window causal/bidirectional block
//      attention reading strided ring KV + current block KV directly without any
//      history concatenation copy.
//
// Invariants:
// - Never mutates any non-donated input buffer (`const device ...`).
// - Zero divergent `threadgroup_barrier` calls.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// ============================================================================
// 1. Fused Single-Launch DFlash2 CandidateSelector
// ============================================================================

struct DFlashSelectParams {
  int32_t B;
  int32_t P;
  int32_t C;
  int32_t R;
  int32_t V;
  int32_t _pad0;
};

template <typename T>
kernel void rumlx_dflash2_select_impl(
    const device int* cand [[buffer(0)]],
    const device float* unary [[buffer(1)]],
    const device T* proj [[buffer(2)]],
    const device int* anchors [[buffer(3)]],
    const device T* pcb [[buffer(4)]],
    const device T* scb [[buffer(5)]],
    const device float* row_params [[buffer(6)]],
    const device float* uniforms [[buffer(7)]],
    device int* out_tokens [[buffer(8)]],
    device float* out_logq [[buffer(9)]],
    device float* out_conf [[buffer(10)]],
    constant DFlashSelectParams& params [[buffer(11)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]) {
  const int b = int(tg_pos.x);
  if (b >= params.B) {
    return;
  }

  const uint lane = lid.x; // 0..31
  const uint sg = lid.y;   // 0..15 (16 simdgroups = 512 threads)

  const int P = params.P;
  const int C = params.C;
  const int R = params.R;
  const int V = params.V;

  threadgroup float scores[32];
  threadgroup int pred_tg;

  if (sg == 0u && lane == 0u) {
    pred_tg = anchors[b];
  }
  const float temp = row_params[b * 5 + 0];
  const float top_p = row_params[b * 5 + 1];
  const int top_k = int(row_params[b * 5 + 2]);
  const float min_p = row_params[b * 5 + 3];
  const float post_softcap = row_params[b * 5 + 4];

  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int p = 0; p < P; ++p) {
    const int row = b * P + p;
    const int pred = clamp(pred_tg, 0, V - 1);
    const device T* pc = pcb + size_t(pred) * size_t(R);
    const device T* pj = proj + size_t(row) * size_t(R);

    for (int c_idx = int(sg); c_idx < C; c_idx += 16) {
      const int cid = clamp(cand[size_t(row) * size_t(C) + size_t(c_idx)], 0, V - 1);
      const device T* sc = scb + size_t(cid) * size_t(R);
      float acc = 0.0f;
      for (int d = int(lane); d < R; d += 32) {
        acc += float(pc[d]) * float(pj[d]) * float(sc[d]);
      }
      acc = simd_sum(acc);
      if (lane == 0u) {
        float score = unary[size_t(row) * size_t(C) + size_t(c_idx)] + acc;
        if (post_softcap > 0.0f) {
          score = post_softcap * metal::precise::tanh(score / post_softcap);
        }
        scores[c_idx] = score;
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      const bool live = int(lane) < C;
      const float s = live ? scores[lane] : -INFINITY;
      const float m = simd_max(s);
      int pick = 0;
      float q = -INFINITY;
      float sure = 0.0f;

      if (temp <= 0.0f) {
        pick = simd_min((live && s == m) ? int(lane) : C);
        if (pick >= C) {
          pick = 0;
        }
        q = (int(lane) == pick) ? 0.0f : -INFINITY;
        const float sum_exp = simd_sum(live ? metal::precise::exp(s - m) : 0.0f);
        sure = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
      } else {
        const float sum_exp = simd_sum(live ? metal::precise::exp(s - m) : 0.0f);
        float lp = live ? (s - m - metal::precise::log(max(sum_exp, 1e-30f))) : -INFINITY;

        if (top_k > 0 && top_k < C) {
          int greater = 0;
          for (int j = 0; j < C; ++j) {
            const float o = simd_shuffle(lp, ushort(j));
            greater += (o > lp || (o == lp && j < int(lane))) ? 1 : 0;
          }
          if (greater >= top_k) {
            lp = -INFINITY;
          }
        }

        if (top_p > 0.0f && top_p < 1.0f) {
          float prefix = 0.0f;
          for (int j = 0; j < C; ++j) {
            const float o = simd_shuffle(lp, ushort(j));
            if (o != -INFINITY && (o > lp || (o == lp && j < int(lane)))) {
              prefix += metal::precise::exp(o);
            }
          }
          if (!(prefix < top_p)) {
            lp = -INFINITY;
          }
        }

        if (min_p > 0.0f) {
          const float floor_val = simd_max(lp) + metal::precise::log(min_p);
          if (lp < floor_val) {
            lp = -INFINITY;
          }
        }

        const float scaled = (lp == -INFINITY) ? -INFINITY : (lp / temp);
        const float sm = simd_max(scaled);
        const float e = (scaled == -INFINITY) ? 0.0f : metal::precise::exp(scaled - sm);
        const float total = simd_sum(e);
        q = (scaled == -INFINITY || total <= 0.0f)
            ? -INFINITY
            : (scaled - sm - metal::precise::log(total));
        sure = (total > 0.0f) ? (1.0f / total) : 0.0f;
        const float cdf = (total > 0.0f) ? (simd_prefix_inclusive_sum(e) / total) : 1.0f;
        const float u = uniforms[row];
        const int first = simd_min((e > 0.0f && cdf > u) ? int(lane) : C);
        const int last = simd_max((e > 0.0f) ? int(lane) : -1);
        pick = (first < C) ? first : ((last >= 0) ? last : 0);
      }

      if (live) {
        out_logq[size_t(row) * size_t(C) + size_t(lane)] = q;
      }
      if (lane == 0u) {
        const int token = cand[size_t(row) * size_t(C) + size_t(pick)];
        out_tokens[row] = token;
        out_conf[row] = sure;
        pred_tg = token;
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template [[host_name("rumlx_dflash2_select_bf16")]]
kernel void rumlx_dflash2_select_impl<bfloat>(
    const device int*, const device float*, const device bfloat*, const device int*,
    const device bfloat*, const device bfloat*, const device float*, const device float*,
    device int*, device float*, device float*, constant DFlashSelectParams&, uint2, uint2);

template [[host_name("rumlx_dflash2_select_fp16")]]
kernel void rumlx_dflash2_select_impl<half>(
    const device int*, const device float*, const device half*, const device int*,
    const device half*, const device half*, const device float*, const device float*,
    device int*, device float*, device float*, constant DFlashSelectParams&, uint2, uint2);

template [[host_name("rumlx_dflash2_select_f32")]]
kernel void rumlx_dflash2_select_impl<float>(
    const device int*, const device float*, const device float*, const device int*,
    const device float*, const device float*, const device float*, const device float*,
    device int*, device float*, device float*, constant DFlashSelectParams&, uint2, uint2);

// ============================================================================
// 2. Zero-Copy In-Place Ring-Cache Block Attention
// ============================================================================

struct DFlashBlockAttnParams {
  int32_t B_batch;
  int32_t H;
  int32_t KV;
  int32_t B_blk;
  int32_t C;
  int32_t D;
  float scale;
  int32_t _pad0;
  int64_t rk_s0;
  int64_t rk_s1;
  int64_t rk_s2;
  int64_t rv_s0;
  int64_t rv_s1;
  int64_t rv_s2;
};

template <typename T, int STRIPES, int MAX_D>
kernel void rumlx_dflash_block_attention_impl(
    const device T* q [[buffer(0)]],
    const device T* rk [[buffer(1)]],
    const device T* rv [[buffer(2)]],
    const device T* pk [[buffer(3)]],
    const device T* pv [[buffer(4)]],
    const device uchar* mask [[buffer(5)]],
    device T* out [[buffer(6)]],
    constant DFlashBlockAttnParams& p [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
  const uint head = tg_pos.x;
  const uint row = tg_pos.y;
  const uint b = tg_pos.z;
  if (int(head) >= p.H || int(row) >= p.B_blk || int(b) >= p.B_batch) {
    return;
  }

  const uint lane = lid.x; // 0..31
  const uint sg = lid.y;   // 0..STRIPES-1
  const uint kv = head / uint(p.H / p.KV);
  const uint C = uint(p.C);
  const uint B_blk = uint(p.B_blk);
  const uint D = uint(p.D);
  const uint KEYS = C + B_blk;
  constexpr uint MAX_PER = uint(MAX_D) / 32u;

  threadgroup float tg_acc[STRIPES * MAX_D];
  threadgroup float tg_best[STRIPES];
  threadgroup float tg_sum[STRIPES];

  const size_t mask_off = (size_t(b) * size_t(B_blk) + size_t(row)) * size_t(KEYS);
  const device uchar* mrow = mask + mask_off;

  const size_t q_off = ((size_t(b) * size_t(p.H) + size_t(head)) * size_t(B_blk) + size_t(row)) * size_t(D);
  const device T* qp = q + q_off;

  float qv[MAX_PER];
  float acc[MAX_PER];
  const uint n_per = (D + 31u) / 32u;
  for (uint i = 0u; i < n_per; ++i) {
    const uint d = lane + i * 32u;
    qv[i] = (d < D) ? (float(qp[d]) * p.scale) : 0.0f;
    acc[i] = 0.0f;
  }

  const int64_t rk_base = int64_t(b) * p.rk_s0 + int64_t(kv) * p.rk_s1;
  const int64_t rv_base = int64_t(b) * p.rv_s0 + int64_t(kv) * p.rv_s1;
  const size_t pk_base = (size_t(b) * size_t(p.KV) + size_t(kv)) * size_t(B_blk) * size_t(D);

  float best = -1e30f;
  float sum = 0.0f;

  for (uint j = sg; j < KEYS; j += uint(STRIPES)) {
    if (mrow[j] == 0u) {
      continue;
    }
    const device T* kp;
    const device T* vp;
    if (j < C) {
      kp = rk + (rk_base + int64_t(j) * p.rk_s2);
      vp = rv + (rv_base + int64_t(j) * p.rv_s2);
    } else {
      const size_t bj = size_t(j - C) * size_t(D);
      kp = pk + pk_base + bj;
      vp = pv + pk_base + bj;
    }

    float part = 0.0f;
    for (uint i = 0u; i < n_per; ++i) {
      const uint d = lane + i * 32u;
      if (d < D) {
        part += qv[i] * float(kp[d]);
      }
    }
    const float score = simd_sum(part);

    if (score > best) {
      const float keep = (sum > 0.0f) ? metal::precise::exp(max(best - score, -80.0f)) : 0.0f;
      sum = sum * keep + 1.0f;
      for (uint i = 0u; i < n_per; ++i) {
        const uint d = lane + i * 32u;
        if (d < D) {
          acc[i] = acc[i] * keep + float(vp[d]);
        }
      }
      best = score;
    } else if (sum > 0.0f && (score - best) > -60.0f) {
      const float prob = metal::precise::exp(score - best);
      sum += prob;
      for (uint i = 0u; i < n_per; ++i) {
        const uint d = lane + i * 32u;
        if (d < D) {
          acc[i] += prob * float(vp[d]);
        }
      }
    }
  }

  for (uint i = 0u; i < n_per; ++i) {
    const uint d = lane + i * 32u;
    if (d < D) {
      tg_acc[sg * uint(MAX_D) + d] = acc[i];
    }
  }
  if (lane == 0u) {
    tg_best[sg] = best;
    tg_sum[sg] = sum;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint tid = sg * 32u + lane;
  for (uint d = tid; d < D; d += uint(STRIPES) * 32u) {
    float top = -1e30f;
    for (int g = 0; g < STRIPES; ++g) {
      if (tg_sum[g] > 0.0f) {
        top = max(top, tg_best[g]);
      }
    }
    float total = 0.0f;
    float val = 0.0f;
    for (int g = 0; g < STRIPES; ++g) {
      if (tg_sum[g] <= 0.0f) {
        continue;
      }
      const float gap = tg_best[g] - top;
      if (gap < -60.0f) {
        continue;
      }
      const float w = metal::precise::exp(gap);
      total += tg_sum[g] * w;
      val += tg_acc[uint(g) * uint(MAX_D) + d] * w;
    }
    out[q_off + d] = (total > 0.0f) ? static_cast<T>(val / total) : static_cast<T>(0.0f);
  }
}

template [[host_name("rumlx_dflash_block_attention_d256_bf16")]]
kernel void rumlx_dflash_block_attention_impl<bfloat, 16, 256>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, const device bfloat*, const device uchar*,
    device bfloat*, constant DFlashBlockAttnParams&, uint3, uint3);

template [[host_name("rumlx_dflash_block_attention_d256_fp16")]]
kernel void rumlx_dflash_block_attention_impl<half, 16, 256>(
    const device half*, const device half*, const device half*,
    const device half*, const device half*, const device uchar*,
    device half*, constant DFlashBlockAttnParams&, uint3, uint3);

template [[host_name("rumlx_dflash_block_attention_d256_f32")]]
kernel void rumlx_dflash_block_attention_impl<float, 16, 256>(
    const device float*, const device float*, const device float*,
    const device float*, const device float*, const device uchar*,
    device float*, constant DFlashBlockAttnParams&, uint3, uint3);

template [[host_name("rumlx_dflash_block_attention_d512_bf16")]]
kernel void rumlx_dflash_block_attention_impl<bfloat, 8, 512>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, const device bfloat*, const device uchar*,
    device bfloat*, constant DFlashBlockAttnParams&, uint3, uint3);

template [[host_name("rumlx_dflash_block_attention_d512_fp16")]]
kernel void rumlx_dflash_block_attention_impl<half, 8, 512>(
    const device half*, const device half*, const device half*,
    const device half*, const device half*, const device uchar*,
    device half*, constant DFlashBlockAttnParams&, uint3, uint3);

template [[host_name("rumlx_dflash_block_attention_d512_f32")]]
kernel void rumlx_dflash_block_attention_impl<float, 8, 512>(
    const device float*, const device float*, const device float*,
    const device float*, const device float*, const device uchar*,
    device float*, constant DFlashBlockAttnParams&, uint3, uint3);
