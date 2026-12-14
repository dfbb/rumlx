#ifndef RUMLX_PRIMITIVES_H
#define RUMLX_PRIMITIVES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "mlx/c/array.h"
#include "mlx/c/stream.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Registers the extracted cache directories containing `rumlx_mlx_base.metallib`
 * and `rumlx_mlx_nax.metallib`. Must be called before dispatching custom
 * `RumlxMetalPrimitive` operations.
 *
 * Returns 0 on success, non-zero on error.
 */
int rumlx_primitives_set_metallib_dirs(
    const char* base_dir,
    const char* nax_dir);

/**
 * Eagerly loads a registered metallib (`"rumlx_mlx_base"` or `"rumlx_mlx_nax"`)
 * into MLX's Metal device library cache via `d.get_library(name, cache_dir)`.
 *
 * Returns 0 on success, non-zero on error.
 */
int rumlx_primitives_preload_library(const char* lib_name);

/**
 * Registers the embedded Metal 4.0 NAX runtime-JIT shader sources
 * (`nax_skinny_qmm.metal`, `m5_gather_qmm_nax.metal`, `oq_a8_nax.metal`).
 * Only invoked when `has_metal4_nax()` is true.
 *
 * Returns 0 on success, non-zero on error.
 */
int rumlx_primitives_set_nax_jit_sources(
    const char* nax_skinny_src,
    size_t nax_skinny_len,
    const char* m5_gather_src,
    size_t m5_gather_len,
    const char* oq_a8_src,
    size_t oq_a8_len);

/**
 * Dynamically probes Metal 4 `mpp::tensor_ops` `FragmentLayout` on MLX's live
 * Metal GPU device (cached once per device).
 *
 * Returns:
 *   0 = Unknown / unavailable
 *   1 = Consecutive (Apple M5/M6 NAX native)
 *   2 = Pairs (M1–M4 macOS 26+)
 */
uint32_t rumlx_primitives_probe_nax_fragment_layout(void);

/**
 * Smoke-test `RumlxMetalPrimitive`: computes elementwise `a + b` (float32).
 */
int rumlx_prim_smoke_add(
    mlx_array* res,
    const mlx_array a,
    const mlx_array b,
    bool use_nax,
    const mlx_stream s);

/**
 * Metal 3.2 `msg` verify QMM (`N >= 16384`, `M in 1..=16`, 4/5/6/8-bit affine).
 */
int rumlx_prim_verify_msg(
    mlx_array* res,
    const mlx_array x,
    const mlx_array w,
    const mlx_array scales,
    const mlx_array biases,
    int group_size,
    int bits,
    const mlx_stream s);

/**
 * Metal 3.2 `sg8` verify QMM (`M in 1..=16`, 2/3/4/5/6/8-bit affine).
 */
int rumlx_prim_verify_sg8(
    mlx_array* res,
    const mlx_array x,
    const mlx_array w,
    const mlx_array scales,
    const mlx_array biases,
    int group_size,
    int bits,
    const mlx_stream s);

/**
 * Metal 3.2 `vk_swiglu_sg8` fused gate+up+SwiGLU `128+q` single-launch MLP.
 */
int rumlx_prim_verify_swiglu_sg8(
    mlx_array* res,
    const mlx_array x,
    const mlx_array wg,
    const mlx_array sg,
    const mlx_array bg,
    const mlx_array wu,
    const mlx_array su,
    const mlx_array bu,
    int group_size,
    int bits,
    const mlx_stream s);

/**
 * Metal 3.2 `vk_group_sg8` 2/3/4-way grouped multi-projection single launch
 * supporting mixed bit widths in `{2, 3, 4, 5, 6, 8}` with shared `group_size`.
 * `out_res[0..count]` must be valid `mlx_array` handles.
 */
int rumlx_prim_verify_group_sg8(
    mlx_array* out_res,
    int count,
    const mlx_array x,
    const mlx_array* ws,
    const mlx_array* ss,
    const mlx_array* bs,
    const int* bits_arr,
    int group_size,
    const mlx_stream s);

/**
 * Metal 3.2 `row_exact_qmv` single or 2/3/4-way grouped bit-exact M=1
 * MLX v0.32.5 `qmv_fast` / `qmv` arithmetic.
 * `out_res[0..count]` must be valid `mlx_array` handles.
 */
int rumlx_prim_row_exact_qmv(
    mlx_array* out_res,
    int count,
    const mlx_array x,
    const mlx_array* ws,
    const mlx_array* ss,
    const mlx_array* bs,
    int group_size,
    int bits,
    bool fast_layout,
    const mlx_stream s);

/**
 * Metal 3.2 Stage-A INT8 activation quantizer for `oq_a8_nax`:
 * produces `(qa [..., K] int8, sa [M] or [K/64, M] f32, ra [K/64, M] int16)`.
 */
int rumlx_prim_oq_a8_quantize(
    mlx_array* out_qa,
    mlx_array* out_sa,
    mlx_array* out_ra,
    const mlx_array x,
    int act_mode,
    bool v8_permute,
    const mlx_stream s);

/**
 * Metal 4.0 NAX runtime-JIT `nax_skinny_qmm` (`M in 1..=48`, 4/5/6/8-bit GS64/GS128).
 */
int rumlx_prim_nax_skinny_qmm(
    mlx_array* res,
    const mlx_array x,
    const mlx_array w,
    const mlx_array scales,
    const mlx_array biases,
    int group_size,
    int bits,
    const mlx_stream s);

/**
 * Metal 4.0 NAX runtime-JIT `oq_a8_nax` INT8-activation GEMM (AF4/5/6/8G64).
 */
int rumlx_prim_oq_a8_nax_qmm(
    mlx_array* res,
    const mlx_array qa,
    const mlx_array sa,
    const mlx_array ra,
    const mlx_array w,
    const mlx_array scales,
    const mlx_array biases,
    int bits,
    int act_mode,
    const mlx_stream s);

/**
 * Metal 4.0 NAX runtime-JIT `m5_gather_qmm_nax` segmented single-expert MoE
 * gather QMM with optional fused SwiGLU epilogue (`epi = 1`) and zero-copy
 * `row_map` (`use_row_map = true`), binding 1-expert views to avoid MLX's
 * 50 MiB command buffer auto-flush.
 */
int rumlx_prim_m5_gather_qmm_nax(
    mlx_array* res,
    const mlx_array x,
    const mlx_array w_view,
    const mlx_array scales_view,
    const mlx_array biases_view,
    const mlx_array sorted_indices,
    const mlx_array row_map,
    int num_experts,
    int n_out,
    int k_in,
    int group_size,
    int bits,
    int epi,
    bool use_row_map,
    const mlx_stream s);

/**
 * Metal 3.2 single-launch fused GDN step (`rumlx_mlx_base.metallib`):
 * conv1d(K=4, linear or VerifyTree parent backtrack) + SiLU + split + L2 +
 * decay + beta + optional pending replay + recurrence (chain or VerifyTree) +
 * 1-centered RmsNormGated (Sigmoid/SiLU) + optional `tiled_v_heads` permutation.
 *
 * When `deferred` is true, `out_step_k/v/decay/beta` must be valid `mlx_array`
 * handles and receive the step's post-conv/norm tensors for deferred commit.
 */
int rumlx_prim_gdn_step_fused(
    mlx_array* out_gated,
    mlx_array* out_state,
    mlx_array* out_conv_state,
    mlx_array* out_step_k,
    mlx_array* out_step_v,
    mlx_array* out_step_decay,
    mlx_array* out_step_beta,
    const mlx_array qkv,
    const mlx_array z,
    const mlx_array a,
    const mlx_array b,
    const mlx_array conv_w,
    const mlx_array conv_state_in,
    const mlx_array a_scale,
    const mlx_array dt_bias,
    const mlx_array norm_w,
    const mlx_array state_in,
    const mlx_array tree_parent,
    const mlx_array tree_ancestors,
    const mlx_array prev_k,
    const mlx_array prev_v,
    const mlx_array prev_decay,
    const mlx_array prev_beta,
    int num_k_heads,
    int num_v_heads,
    int key_head_dim,
    int value_head_dim,
    int keep_steps,
    float rms_norm_eps,
    uint32_t flags,
    const mlx_stream s);

/**
 * Metal 3.2 single-launch fused QSA Q/K RMSNorm + optional gate split +
 * partial NeoX RoPE (1D positions) or 3D M-RoPE (cos/sin) + transpose `[B,H,S,D]`.
 */
int rumlx_prim_qsa_prep_qk_mrope(
    mlx_array* out_q,
    mlx_array* out_k,
    mlx_array* out_gate,
    const mlx_array q_proj,
    const mlx_array k_proj,
    const mlx_array q_norm_w,
    const mlx_array k_norm_w,
    const mlx_array positions,
    const mlx_array inv_freq,
    const mlx_array cos_buf,
    const mlx_array sin_buf,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int rotary_dim,
    float rms_norm_eps,
    uint32_t flags,
    const mlx_stream s);

/**
 * Metal 3.2 zero-copy QSA verify SDPA reading strided KV cache directly
 * with inline causal or 32-bit `VerifyTree` `ancestors_mask` sibling masking.
 */
int rumlx_prim_qsa_verify_sdpa(
    mlx_array* out,
    const mlx_array queries,
    const mlx_array keys,
    const mlx_array values,
    const mlx_array ancestors,
    int kv_len,
    float scale,
    bool use_ancestors_mask,
    const mlx_stream s);

/**
 * Metal 3.2 16-head GPU Resident PLE N-gram hashing + windowed multi-shard
 * gather & concat (supports dense & affine-quantized multi-shard tables).
 */
int rumlx_prim_ple_hash_gather_16head(
    mlx_array* out_embeddings,
    mlx_array* out_row_indices,
    mlx_array* out_next_history,
    const mlx_array prev_history,
    const mlx_array input_ids,
    const mlx_array layer_multipliers,
    const mlx_array head_vocab_sizes,
    const mlx_array head_offsets,
    const mlx_array weight_scale,
    const mlx_array* shard_weights,
    const mlx_array* shard_scales,
    const mlx_array* shard_biases,
    const int64_t* shard_offsets,
    int num_shards,
    int ngram_size,
    int heads_per_ngram,
    int head_dim,
    int64_t ple_eos_token_id,
    bool is_quantized,
    int bits,
    int group_size,
    bool has_biases,
    bool has_weight_scale,
    const mlx_stream s);

/**
 * Metal 3.2 single-launch fused DFlash2 left-to-right CandidateSelector
 * (`rumlx_mlx_base.metallib`): trilinear codebook edge scoring + optional
 * softcap + greedy/stochastic inverse-CDF sampling + sparse logq & confidence.
 */
int rumlx_prim_dflash2_select(
    mlx_array* out_tokens,
    mlx_array* out_logq,
    mlx_array* out_conf,
    const mlx_array cand,
    const mlx_array unary,
    const mlx_array proj,
    const mlx_array anchors,
    const mlx_array pcb,
    const mlx_array scb,
    const mlx_array row_params,
    const mlx_array uniforms,
    const mlx_stream s);

/**
 * Metal 3.2 zero-copy in-place ring-cache DFlash2 block attention
 * (`rumlx_mlx_base.metallib`): attends queries `[B, H, B_blk, D]` directly over
 * strided ring KV `[B, KV, C, D]` and block KV `[B, KV, B_blk, D]` under boolean
 * `mask` `[B, 1, B_blk, C + B_blk]` (or `[B, B_blk, C + B_blk]`) without any
 * history concatenation copy.
 */
int rumlx_prim_dflash_block_attention(
    mlx_array* out,
    const mlx_array q,
    const mlx_array rk,
    const mlx_array rv,
    const mlx_array pk,
    const mlx_array pv,
    const mlx_array mask,
    float scale,
    const mlx_stream s);

/**
 * Metal 3.2 exact Top-K (`1 <= k <= min(64, V)`) over the last axis of
 * BF16/FP16/F32 logits (`rumlx_mlx_base.metallib`), returning sorted descending
 * `(out_indices [..., k] Int32, out_values [..., k] Float32)`.
 */
int rumlx_prim_topk_indices(
    mlx_array* out_indices,
    mlx_array* out_values,
    const mlx_array x,
    int k,
    const mlx_stream s);

/**
 * Metal 3.2 GGUF native-row -> `MDGG0001` three-plane GPU repacker
 * (`rumlx_mlx_base.metallib`, universal M1-M6).
 *
 * Input `src` must be 2-D `uint8 [rows, src_row_bytes]` with `rows > 0`,
 * `rows % 64 == 0`, and `input_size % max(32, block_elements) == 0`.
 * Outputs:
 *   - `out_plane0`: `uint8 [rows / 64, K / 32, 64, plane0_bytes]`
 *   - `out_plane1`: `uint8 [rows / 64, K / 32, 64, plane1_bytes]` when
 *                   `plane1_bytes > 0`, else a 1-byte dummy `[1]` `uint8`
 *   - `out_meta`:   `uint8 [rows / 64, (K / 32) / meta_groups, 64, meta_bytes]`
 */
int rumlx_prim_gguf_repack(
    mlx_array* out_plane0,
    mlx_array* out_plane1,
    mlx_array* out_meta,
    const mlx_array src,
    uint32_t rows,
    uint32_t input_size,
    uint32_t fmt,
    const mlx_stream s);

/**
 * On-the-fly GGUF MDGG0001 linear projection (`y = x @ W^T [+ bias]`):
 *   mode = 0 -> `gguf_column`          (`rumlx_mlx_base.metallib`, M in 1..=2)
 *   mode = 1 -> `gguf_sgmatrix`        (`rumlx_mlx_base.metallib`, universal M1-M6)
 *   mode = 2 -> `gguf_staged_nax`      (`rumlx_mlx_nax.metallib`, M5/M6 BF16/FP16 exact)
 *   mode = 3 -> `gguf_staged_nax_int8` (`rumlx_mlx_nax.metallib`, M5/M6 INT8 Prefill,
 *                                       strictly whitelisted: Q8_0/AF4G64/AF5G64/AF8G64)
 */
int rumlx_prim_gguf_linear(
    mlx_array* res,
    const mlx_array x,
    const mlx_array plane0,
    const mlx_array plane1,
    const mlx_array meta,
    const mlx_array bias,
    uint32_t out_features,
    uint32_t in_features,
    uint32_t fmt,
    bool has_bias,
    int mode,
    const mlx_stream s);

/**
 * On-the-fly GGUF MDGG0001 segmented 16-row single-expert MoE GEMM using
 * zero-copy 1-expert views (`GgufOneExpertViews`) to shrink MLX `data_size()`
 * and avoid MLX's 50 MiB command-buffer auto-flush:
 *   use_nax = true  -> `moe_gguf_nax`  (`rumlx_mlx_nax.metallib`, M5/M6 plural execution_simdgroups<4>)
 *   use_nax = false -> `moe_gguf_base` (`rumlx_mlx_base.metallib`, M1-M6 Metal 3.2 fallback)
 */
int rumlx_prim_moe_gguf(
    mlx_array* res,
    const mlx_array x,
    const mlx_array p0_view,
    const mlx_array p1_view,
    const mlx_array meta_view,
    const mlx_array sorted_indices,
    const mlx_array row_map,
    uint32_t num_experts,
    uint32_t out_features,
    uint32_t in_features,
    uint32_t fmt,
    uint64_t expert_stride_p0,
    uint64_t expert_stride_p1,
    uint64_t expert_stride_meta,
    bool use_row_map,
    bool use_nax,
    const mlx_stream s);

/**
 * Metal 3.2 on-the-fly native GGML row gather (`rumlx_mlx_base.metallib`):
 *   `tokens`   : integer `[...]` (int32 or uint32)
 *   `raw_rows` : uint8 `[vocab_size, row_bytes]`
 *   `out_dtype`: 0 = BFloat16, 1 = Float16, 2 = Float32
 */
int rumlx_prim_gguf_embed_gather(
    mlx_array* res,
    const mlx_array tokens,
    const mlx_array raw_rows,
    uint32_t ggml_type,
    uint32_t vocab_size,
    uint32_t embed_dim,
    uint32_t row_bytes,
    int out_dtype,
    const mlx_stream s);

/**
 * Metal 3.2 exact 4.5 bpw NVFP4 KV cache quantize/write primitive
 * (`rumlx_mlx_base.metallib`, M1-M6):
 *   - `gqa_ratio == 8`  -> `nvfp4_kv_write_gqa8_*`  (16Q/2KV/256D)
 *   - `gqa_ratio == 12` -> `nvfp4_kv_write_gqa12_*` (24Q/2KV/256D)
 * Inputs: `k_in`, `v_in` `[B, Hkv, S, D]` (`BF16`/`FP16`/`F32`, `D % 32 == 0`).
 * Outputs (all `UInt8`):
 *   - `out_k_codes`, `out_v_codes`: `[B, Hkv, S, D/2]`
 *   - `out_k_scales`, `out_v_scales`: `[B, Hkv, S, D/16]`
 */
int rumlx_prim_nvfp4_kv_write(
    mlx_array* out_k_codes,
    mlx_array* out_k_scales,
    mlx_array* out_v_codes,
    mlx_array* out_v_scales,
    const mlx_array k_in,
    const mlx_array v_in,
    int gqa_ratio,
    const mlx_stream s);

/**
 * Metal 3.2 exact 4.5 bpw NVFP4 KV cache dense or sparse SDPA primitive
 * (`rumlx_mlx_base.metallib`, M1-M6) with independent GQA8 (`16Q/2KV/256D`)
 * and GQA12 (`24Q/2KV/256D`) pass-1 kernels + pass-2 online-softmax reduction.
 */
int rumlx_prim_nvfp4_kv_attend(
    mlx_array* res,
    const mlx_array queries,
    const mlx_array k_codes,
    const mlx_array k_scales,
    const mlx_array v_codes,
    const mlx_array v_scales,
    const mlx_array token_indices,
    const mlx_array token_counts,
    const mlx_array ancestors_mask,
    int visible,
    int gqa_ratio,
    float scale,
    bool causal,
    bool is_sparse,
    bool has_counts,
    bool has_ancestors,
    const mlx_stream s);

/**
 * Metal 3.2 exact 4.5 bpw NVFP4 KV cache speculative path commit/compaction
 * (`nvfp4_kv_commit_gqa8` / `nvfp4_kv_commit_gqa12`): compacts accepted rows
 * directly in packed 4.5 bpw `UInt8` storage without dequantizing.
 */
int rumlx_prim_nvfp4_kv_commit(
    mlx_array* out_k_codes,
    mlx_array* out_k_scales,
    mlx_array* out_v_codes,
    mlx_array* out_v_scales,
    const mlx_array k_codes,
    const mlx_array k_scales,
    const mlx_array v_codes,
    const mlx_array v_scales,
    const mlx_array accepted_rows,
    int base_offset,
    int gqa_ratio,
    const mlx_stream s);

/**
 * Metal 3.2 exact 4.5 bpw NVFP4 KV dequantize helper (`nvfp4_kv_dequant_*`):
 * `out_dtype`: 0 = BFloat16, 1 = Float16, 2 = Float32.
 */
int rumlx_prim_nvfp4_kv_dequant(
    mlx_array* res,
    const mlx_array codes,
    const mlx_array scales,
    int out_dtype,
    const mlx_stream s);

/**
 * Returns MLX's unique per-array identity (`mlx::core::array::id()`).
 */
uint64_t rumlx_array_id(const mlx_array a);

/**
 * Registers the embedded Metal 4.0 NAX runtime-JIT shader source for
 * `oQh v2 Trellis` (`trellis_nax.metal`, plural `execution_simdgroups<4>`).
 * Only invoked when `has_metal4_nax()` is true.
 */
int rumlx_primitives_set_trellis_nax_jit_source(
    const char* trellis_nax_src,
    size_t trellis_nax_len);

/* ============================================================================
 * oQh v1 Primitives (`rumlx_mlx_base.metallib`, `oqh_v1.metal`)
 * ============================================================================ */

int rumlx_prim_oqh_qmv(
    mlx_array* res,
    const mlx_array x,
    const mlx_array w,
    const mlx_array rscale,
    const mlx_array w_b,
    const mlx_array rscale_b,
    int bits,
    bool has_pair,
    const mlx_stream s);

int rumlx_prim_oqh_gather_qmv(
    mlx_array* res,
    const mlx_array x,
    const mlx_array w,
    const mlx_array rscale,
    const mlx_array indices,
    const mlx_array w_b,
    const mlx_array rscale_b,
    int bits,
    bool has_pair,
    const mlx_stream s);

int rumlx_prim_oqh_rmsnorm_had(
    mlx_array* out_rot,
    mlx_array* out_plain,
    const mlx_array x,
    const mlx_array weight,
    const mlx_array signs,
    float eps,
    const mlx_stream s);

int rumlx_prim_oqh_act_had(
    mlx_array* res,
    const mlx_array a,
    const mlx_array b,
    const mlx_array signs,
    int block,
    int mode,
    bool split,
    float limit,
    const mlx_stream s);

int rumlx_prim_oqh_gnorm_had(
    mlx_array* out_rot,
    mlx_array* out_plain,
    const mlx_array x,
    const mlx_array z,
    const mlx_array weight,
    const mlx_array signs,
    float eps,
    int block,
    int gate_act,
    const mlx_stream s);

/* ============================================================================
 * oQh v2 FITQ 16x16 Trellis Primitives (`trellis_v2.metal` + `trellis_nax.metal`)
 * ============================================================================ */

int rumlx_prim_trellis_dense_gemv(
    mlx_array* res,
    const mlx_array words,
    const mlx_array x,
    const mlx_array isign,
    const mlx_array osign,
    const mlx_array rs,
    int code_id,
    int n_out,
    int k_in,
    int rot_in,
    const mlx_stream s);

int rumlx_prim_trellis_rotate(
    mlx_array* out_xr,
    mlx_array* out_xsum,
    const mlx_array x,
    const mlx_array isign,
    int rot_in,
    int pad_m,
    const mlx_stream s);

int rumlx_prim_trellis_dense_gemm(
    mlx_array* res,
    const mlx_array words,
    const mlx_array xr,
    const mlx_array xsum,
    const mlx_array rs,
    const mlx_array osign,
    int code_id,
    int m_rows,
    int n_out,
    int k_in,
    int rot_in,
    bool use_nax,
    const mlx_stream s);

int rumlx_prim_trellis_dequant(
    mlx_array* res,
    const mlx_array words,
    const mlx_array rs,
    const mlx_array isign,
    const mlx_array osign,
    int code_id,
    int n_out,
    int k_in,
    int rot_in,
    const mlx_stream s);

int rumlx_prim_trellis_moe_decode_gu(
    mlx_array* res,
    const mlx_array w_view1,
    const mlx_array rs,
    const mlx_array os,
    const mlx_array wsh,
    const mlx_array isg,
    const mlx_array x,
    const mlx_array inds,
    const mlx_array gw,
    int code_id,
    int shared_code_id,
    int hidden,
    int inter,
    int num_experts,
    int top_k,
    bool has_shared,
    const mlx_stream s);

int rumlx_prim_trellis_moe_decode_dn(
    mlx_array* res,
    const mlx_array w_view1,
    const mlx_array rs,
    const mlx_array os,
    const mlx_array isx,
    const mlx_array wsh,
    const mlx_array parts,
    const mlx_array inds,
    const mlx_array scores,
    const mlx_array residual,
    int code_id,
    int shared_code_id,
    int hidden,
    int inter,
    int num_experts,
    int top_k,
    bool has_shared,
    bool has_residual,
    bool sum_slots,
    int act_kind,
    float act_p0,
    float act_p1,
    int out_dtype,
    const mlx_stream s);

int rumlx_prim_trellis_moe_plan(
    mlx_array* out_tiles,
    mlx_array* out_inv,
    const mlx_array order,
    const mlx_array flat,
    int num_experts,
    int bm,
    int p_rows,
    int tmax,
    const mlx_stream s);

int rumlx_prim_trellis_moe_act_rotate(
    mlx_array* out_hr,
    mlx_array* out_hs,
    const mlx_array gu,
    const mlx_array order,
    const mlx_array flat,
    const mlx_array isx,
    int p_rows,
    int inter,
    int rot_dn,
    int num_experts,
    bool has_shared,
    int act_kind,
    float act_p0,
    float act_p1,
    const mlx_stream s);

int rumlx_prim_trellis_moe_gemm(
    mlx_array* res,
    const mlx_array w_view1,
    const mlx_array wsh,
    const mlx_array x,
    const mlx_array xsum,
    const mlx_array rs,
    const mlx_array rssh,
    const mlx_array os,
    const mlx_array ossh,
    const mlx_array tiles,
    const mlx_array order,
    const mlx_array scores,
    const mlx_array sgl,
    int code_id,
    int shared_code_id,
    int n_out,
    int k_in,
    int rot_in,
    int num_experts,
    int topk1,
    bool has_shared,
    bool is_down,
    int bm,
    int p_rows,
    bool use_nax,
    const mlx_stream s);

int rumlx_prim_trellis_moe_combine(
    mlx_array* res,
    const mlx_array residual,
    const mlx_array contrib,
    const mlx_array inv,
    int m_rows,
    int hidden,
    int topk1,
    bool has_residual,
    int out_dtype,
    const mlx_stream s);

/**
 * Metal 3.2 Inkling-2 causal short convolution (`sconv(K<=8)`) with weight-dtype
 * rounding before residual add, optional FP32 external residual, and FP32 padded
 * window `out_xp` `[B, L+K-1, C]` for O(1) speculative verify rollback.
 */
int rumlx_prim_inkling2_short_conv(
    mlx_array* out,
    mlx_array* out_xp,
    const mlx_array x,
    const mlx_array w,
    const mlx_array state,
    const mlx_array residual,
    float scale,
    bool has_residual,
    bool out_f32,
    const mlx_stream s);

/**
 * Metal 3.2 Inkling-2 full-attention K/V dynamic causal short convolution
 * (`static_w[lag] + dyn[head, lag]`, lag 0 = current) + FP32 rollback window.
 */
int rumlx_prim_inkling2_dynamic_conv(
    mlx_array* out,
    mlx_array* out_xp,
    const mlx_array x,
    const mlx_array dyn,
    const mlx_array static_w,
    const mlx_array state,
    int heads,
    float scale,
    bool out_f32,
    const mlx_stream s);

/**
 * Metal 3.2 Inkling-2 fused Q/R scale + L2 clip, K L2 clip, V weightless unit-RMS,
 * and optional long-context log-tau scaling.
 */
int rumlx_prim_inkling2_qkv_post(
    mlx_array* out_q,
    mlx_array* out_k,
    mlx_array* out_v,
    mlx_array* out_r,
    const mlx_array q,
    const mlx_array k,
    const mlx_array v,
    const mlx_array r,
    const mlx_array q_scale,
    const mlx_array r_scale,
    const mlx_array tau,
    int n_heads,
    int n_kv_heads,
    float qk_clip,
    float r_clip,
    bool has_tau,
    const mlx_stream s);

/**
 * Metal 3.2 Inkling-2 No-RoPE GQA banded relative-bias + per-query zero-value
 * sink logit attention (row-exact across decode and verify).
 */
int rumlx_prim_inkling2_banded_sink_attn(
    mlx_array* out,
    const mlx_array q,
    const mlx_array k,
    const mlx_array v,
    const mlx_array rel,
    const mlx_array sink,
    float scale,
    int window,
    const mlx_stream s);

/**
 * Metal 3.2 Inkling-2 FP32 unbiased sigmoid MoE router (`sigmoid(logits) + bias`
 * selects Top-K; weights use unbiased `sigmoid(logits)[inds]` normalized * `route_scale`).
 */
int rumlx_prim_inkling2_route_topk(
    mlx_array* out_inds,
    mlx_array* out_weights,
    const mlx_array logits,
    const mlx_array bias,
    int top_k,
    float route_scale,
    const mlx_stream s);

/**
 * Metal 3.2 Inkling-2 interleaved (Safetensors `w13`) or split-half (GGUF
 * `ffn_gate_up_exps`) `SiTU(gcap, ucap)` activation with optional NVFP4
 * `global_scale / 2688.0` applied strictly BEFORE softcapping.
 */
int rumlx_prim_inkling2_situ_interleaved(
    mlx_array* out,
    const mlx_array w13_out,
    const mlx_array global_scale,
    const mlx_array expert_inds,
    float gcap,
    float ucap,
    bool has_global_scale,
    bool is_interleaved,
    const mlx_stream s);

/**
 * Metal 3.2 Inkling-2 fused Attention-Residuals + unit-RMS + optional output
 * RMSNorm & cast (`rumlx_inkling2_attn_res_fused_*`).
 * `out_dtype`: 0 = BF16, 1 = FP16, 2 = F32.
 */
int rumlx_prim_inkling2_attn_res_fused(
    mlx_array* out,
    mlx_array* out_f32,
    mlx_array* out_pn,
    const mlx_array partial,
    const mlx_array query,
    const mlx_array norm_w,
    const mlx_array b0,
    const mlx_array b1,
    const mlx_array b2,
    const mlx_array b3,
    const mlx_array b4,
    const mlx_array b5,
    int num_blocks,
    float scale,
    float unit_eps,
    float norm_eps,
    bool has_norm,
    int out_dtype,
    bool want_f32,
    bool want_pn,
    bool skip_partial_norm,
    const mlx_stream s);

/**
 * Metal 3.2 Inkling-2 fused 3-pass BF16 loop controller (`loop_down_bf16` +
 * `loop_gates_bf16` + `loop_out` with RMSNorm & optional F32 mirror).
 * `out_dtype`: 0 = BF16, 1 = FP16, 2 = F32.
 */
int rumlx_prim_inkling2_loop_mix(
    mlx_array* out,
    mlx_array* out_f32,
    const mlx_array mixed,
    const mlx_array messages,
    const mlx_array down_t_bf16,
    const mlx_array gf_t_bf16,
    const mlx_array norm_w,
    int m0,
    int n_streams,
    float unit_eps,
    float norm_eps,
    int out_dtype,
    bool want_f32,
    const mlx_stream s);

/**
 * Metal 3.2 Inkling-2 fused attention output transpose + sigmoid output gate
 * (`attended [B,HQ,L,D] * sigmoid(gate [B,L,HQ*D]) -> [B,L,HQ*D]`).
 */
int rumlx_prim_inkling2_output_gate(
    mlx_array* out,
    const mlx_array attended,
    const mlx_array gate,
    const mlx_stream s);

/**
 * Metal 3.2 Inkling-2 row-exact FP32 MoE router GEMV (`x[N,H] @ w^T[H,E]`),
 * bit-identical across decode (N=1) and speculative verify (N=2..16).
 */
int rumlx_prim_inkling2_router_gemv(
    mlx_array* out_logits,
    const mlx_array x,
    const mlx_array w,
    const mlx_stream s);

/**
 * Metal 3.2 Inkling-2 fused MoE weighted sum + optional NVFP4 scale + causal
 * short convolution + FP32 residual add (`out [B,L,C]`, `out_xp [B,L+K-1,C]`).
 */
int rumlx_prim_inkling2_moe_short_conv(
    mlx_array* out,
    mlx_array* out_xp,
    const mlx_array z,
    const mlx_array weights,
    const mlx_array gscale,
    const mlx_array inds,
    const mlx_array w,
    const mlx_array state,
    const mlx_array residual,
    int B,
    int L,
    float conv_scale,
    bool has_gs,
    const mlx_stream s);

/**
 * Metal 3.2 Inkling-2 expert-grouped NVFP4 (`bits=4, gs=16`) / MXFP8
 * (`bits=8, gs=32`) MoE GEMV + optional fused interleaved SiTU(gcap, ucap),
 * accepting zero-copy 1-expert views (`w_view1`, `scales_view1`) to bypass
 * MLX's 50 MiB command-buffer auto-flush cap.
 */
int rumlx_prim_inkling2_fp_experts(
    mlx_array* out,
    const mlx_array x,
    const mlx_array w_view1,
    const mlx_array scales_view1,
    const mlx_array gscale,
    const mlx_array rhs,
    int num_experts,
    int n_out,
    int k_in,
    int bits,
    int lhs_div,
    bool fused_situ,
    bool has_gs,
    bool apply_scale_in_out,
    float gcap,
    float ucap,
    const mlx_stream s);

/**
 * Metal 3.2 Gemma 4 fused MoE router Top-K + softmax over kept logits +
 * `per_expert_scale` product (bit-identical to `gemma4_moe_decode.py`).
 */
int rumlx_prim_gemma4_moe_router_topk(
    mlx_array* out_inds,
    mlx_array* out_weights,
    const mlx_array scores,
    const mlx_array expert_scale,
    int top_k,
    const mlx_stream s);

/**
 * Metal 3.2 Gemma 4 fused MoE weighted expert combine
 * `(weights[..., None] * routed).sum(-2)` (bit-identical to `gemma4_moe_decode.py`).
 */
int rumlx_prim_gemma4_moe_combine(
    mlx_array* out,
    const mlx_array routed,
    const mlx_array weights,
    const mlx_stream s);

/**
 * Metal 3.2 Gemma 4 fused logit softcap `tanh(x / softcap) * softcap`.
 */
int rumlx_prim_gemma4_logit_softcap(
    mlx_array* out,
    const mlx_array x,
    float softcap,
    const mlx_stream s);

/**
 * Metal 3.2 Gemma 4 fused GeGLU `gelu_approx(gate) * up`.
 */
int rumlx_prim_gemma4_geglu(
    mlx_array* out,
    const mlx_array gate,
    const mlx_array up,
    const mlx_stream s);

#ifdef __cplusplus
}
#endif

#endif // RUMLX_PRIMITIVES_H
