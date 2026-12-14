//! Safe, ergonomic Apple Silicon MLX runtime, tensor operations, custom Metal
//! kernels, mmap safetensors loader, and parameterized shared neural-network
//! building blocks for `rumlx` (LLM, Image, TTS, and ASR workers).

pub mod array;
pub mod compile;
pub mod error;
pub mod fast;
pub mod gguf;
mod gguf_tables;
pub mod kernels;
pub mod metallib;
pub mod nn;
pub mod ops;
pub mod oqh;
pub mod primitives;
pub mod quant;
pub mod runtime;

pub use array::{
    Dtype, MetalDeviceInfoSummary, MlxArray, Stream, active_memory, async_eval, cache_memory,
    clear_cache, device_recommended_max_working_set_size, eval, eval_with_retry,
    get_active_memory, get_cache_memory, get_peak_memory, metal_device_info, peak_memory,
    reset_peak_memory, safe_clear_cache, safe_clear_cache_on, set_cache_limit,
    set_chunk_memory_limit, set_memory_limit, set_wired_limit, synchronize_default_gpu_stream,
};
pub use compile::{
    CompileMode, CompiledFn, clear_compile_cache, disable_compile, enable_compile,
    set_compile_mode,
};
pub use error::MlxError;
pub use fast::{MetalKernel, TemplateArg};
pub use gguf::{
    GgufArchive, GgufEmbedding, GgufExperts, GgufLinear, GgufLoadedTensor, GgufOneExpertViews,
    GgufQuantFormat, GgufRawEmbedTable, GgufSsdTableHandle, GgufStagingStats, GgufTensorClass,
    GgufTiledVHeadRowOrder, MAX_GGUF_STAGING_BYTES,
};
pub use kernels::{
    DELTANET_STEP_METAL_SOURCE, GatedNormAct, GgufDispatchCounts, GgufKernelKind, GpuSampleResult,
    GpuSamplingConfig, HcQuantDecodeOutput, MoeQuantBankView, MoeSharedExpertBundle,
    QmmDispatchMode, QsaPrepRope, QsaTopkSelection, TRELLIS_DECODE_MAX_M,
    TRELLIS_MOE_DECODE_ROWS, TRELLIS_ROT_OUT, TrellisActivation, TrellisCode, VerifyQmmKernelKind,
    VerifyTree, apply_min_p, apply_presence_frequency_penalty, apply_repetition_penalty,
    apply_top_k, apply_top_p, current_qmm_dispatch_mode, fused_gated_delta_step,
    fused_gated_delta_step_with_trace, fused_gdn_decode, fused_gdn_prefill_pipelined,
    fused_gdn_replay_state, fused_gdn_step_single_launch, fused_gdn_verify_with_replay,
    fused_hc_grouped_norm_inject, fused_hc_post_combine, fused_hc_pre_mix,
    fused_hc_quantized_decode, fused_qk_norm_rope, fused_qk_norm_rope_ex, fused_residual_rmsnorm,
    fused_snake1d, fused_swiglu, fused_topk_logprobs, gated_delta_recurrence_ops,
    gdn_step_fused_dispatch_count, gguf_embed_gather, gguf_kernel_dispatch_count,
    gguf_kernel_dispatch_counts, gguf_kernel_last_dispatched, gguf_linear_forward, gpu_sample,
    gpu_sample_with_density, grouped_linear_forward, m5_gather_qmm_nax_dispatch,
    make_one_expert_view, mlx_qmv_fast_layout, moe_gguf_switch_apply, moe_routed_decode_verify,
    moe_routed_decode_verify_inline_router, moe_weighted_sum_tiled, nvfp4_kv_commit,
    nvfp4_kv_dequant, nvfp4_kv_gqa8_dispatch_count, nvfp4_kv_gqa12_dispatch_count, nvfp4_kv_sdpa,
    nvfp4_kv_sparse_sdpa, nvfp4_kv_write, oqh_act_pair_had, oqh_act_split_had,
    oqh_dequantize_group_affine, oqh_dequantize_group_affine_rotated, oqh_dequantize_row_scale,
    oqh_dequantize_row_scale_rotated, oqh_gather_qmm, oqh_gather_qmv, oqh_gnorm_had, oqh_qmm,
    oqh_qmv, oqh_rmsnorm_had, oqh_rotate, prep_qk_mrope_fused, qmv_fast_layout,
    qsa_indexer_score_topk, qsa_prep_qk_mrope_fused_dispatch_count,
    qsa_verify_sdpa_fused_dispatch_count, quantized_kv_sdpa, quantized_kv_sdpa_with_visible,
    quantized_kv_sparse_sdpa_with_visible, quantized_linear_forward_dispatched,
    reset_gdn_step_fused_dispatch_count, reset_gguf_kernel_dispatch_stats,
    reset_nvfp4_kv_dispatch_counts, reset_qsa_fused_dispatch_counts,
    reset_trellis_dispatch_counts, reset_verify_qmm_dispatch_stats, rht_rotate_forward,
    rht_rotate_inverse, rht_sign_vector, router_gemv, router_gemv_topk, router_softmax_topk,
    sparse_gqa_attention, swiglu_mlp_forward_dispatched, trellis_dense_gemm, trellis_dense_gemv,
    trellis_dequant, trellis_moe_act_rotate, trellis_moe_combine, trellis_moe_decode_dn,
    trellis_moe_decode_gu, trellis_moe_gemm, trellis_moe_plan, trellis_nax_dispatch_count,
    trellis_rot_in_for, trellis_rotate, trellis_simd_dispatch_count, verify_qmm_dispatch_count,
    verify_qmm_last_dispatched_kernel, verify_sdpa_fused, with_qmm_dispatch_mode,
};
pub use oqh::{
    OqhLinear, OqhProducerFusion, OqhScaleKind, OqhSwitchLinear, TrellisExpertStack,
    TrellisExperts, TrellisFoldedMoE, TrellisLinear, TrellisMoE,
};
pub use metallib::{
    MLX_METALLIB_BYTES, MetallibArtifact, MetallibInventory, RUMLX_MLX_BASE_METALLIB_BYTES,
    RUMLX_MLX_NAX_METALLIB_BYTES, current_metallib_path, default_metallib_cache_dir,
    embedded_metallib_sha256, embedded_mlx_base_metallib_sha256, embedded_mlx_nax_metallib_sha256,
    ensure_all_metallibs_loaded, extract_all_metallibs_to, extract_embedded_metallib_to,
    has_nax_jit_consecutive, init_embedded_mlx_runtime, is_nax_available, metal_is_available,
};
pub use nn::{
    ArraysCache, BatchKvCache, DeltaNetCache, DeltaNetDeferredVerify, DeltaNetPendingReplay,
    DeltaNetSpeculativeSnapshot, Embedding, GatedDeltaNetConfig, GatedDeltaNetLayer,
    GdnStepOptions, GgufSwitchLinear, KvCache, KvQuantFormat, LayerNorm, Linear,
    MaybeQuantizedEmbedding, MaybeQuantizedLinear, MoeLayer, MoeOffloadBudgetPlan, MoeOutput,
    NVFP4_KV_LAYOUT_VERSION, Nvfp4KvCache, Nvfp4Tensor, OffloadExpertSource, OffloadSwitchLinear,
    OffloadSwitchLinearStats, OneExpertQuantViews, OutputGateAct, QuantizedEmbedding,
    QuantizedKvCache, QuantizedLinear, QuantizedTensor, RmsNorm, RmsNormConfig, RmsNormGated,
    RotatingKvCache, SharedMlp, StaticPrefixKvCache, SwitchGlu, SwitchLinear, ladder_capacity,
    normalize_conv1d_weight, simulate_moe_offload_budget,
};
pub use primitives::{
    dflash_block_attention_dispatch_count, dflash_block_attention_prim,
    dflash_select_fused_dispatch_count, dflash2_select_prim, gemma4_geglu, gemma4_logit_softcap,
    gemma4_moe_combine, gemma4_moe_router_topk, gguf_embed_gather_prim, gguf_linear_prim,
    gguf_repack_prim, moe_gguf_prim, nvfp4_kv_attend_prim, nvfp4_kv_commit_prim,
    nvfp4_kv_dequant_prim, nvfp4_kv_write_prim, reset_dflash_block_attention_dispatch_count,
    reset_dflash_select_fused_dispatch_count, reset_topk_indices_dispatch_count,
    topk_indices_dispatch_count, topk_indices_prim,
};
pub use quant::{LinearWeightKind, QuantConfig, QuantMode, SafetensorsLoader, TensorMeta};
pub use runtime::{
    GpuJob, MlxGpuExecutor, has_metal4_nax, probe_hardware_profile, recommended_safe_wired_limit,
};
