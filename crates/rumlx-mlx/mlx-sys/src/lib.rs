#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(dead_code)]
#![allow(clippy::all)]

use std::os::raw::{c_char, c_int};

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));

/// Embedded `mlx.metallib` built alongside `libmlx.a`.
///
/// Exported directly from `mlx-sys` because `cargo:rustc-env` variables are
/// package-local. `rumlx-mlx::init_embedded_mlx_runtime` extracts these bytes
/// atomically by SHA-256 and injects the path via [`rumlx_mlx_set_metallib_path`].
pub const MLX_METALLIB_BYTES: &[u8] = include_bytes!(env!("RUMLX_MLX_METALLIB_PATH"));

/// Embedded baseline Metal 3.2 custom MLX shader library (`rumlx_mlx_base.metallib`),
/// compiled with `-std=metal3.2 -mmacosx-version-min=15.0` (M1–M6 compatible).
pub const RUMLX_MLX_BASE_METALLIB_BYTES: &[u8] =
    include_bytes!(env!("RUMLX_MLX_BASE_METALLIB_PATH"));

/// Embedded Metal 4.0 NAX custom MLX shader library (`rumlx_mlx_nax.metallib`),
/// compiled with `-std=metal4.0 -mmacosx-version-min=26.2` (loaded only on M5/M6 macOS 26.2+).
pub const RUMLX_MLX_NAX_METALLIB_BYTES: &[u8] =
    include_bytes!(env!("RUMLX_MLX_NAX_METALLIB_PATH"));

/// Embedded Metal 4.0 NAX runtime-JIT shader sources (singular `execution_simdgroup`
/// kernels compiled online via `newLibraryWithSource:`, never placed in offline `metal/nax/`).
pub const RUMLX_NAX_SKINNY_QMM_METAL_SRC: &str =
    include_str!("../metal/nax_jit_src/nax_skinny_qmm.metal");
pub const RUMLX_M5_GATHER_QMM_NAX_METAL_SRC: &str =
    include_str!("../metal/nax_jit_src/m5_gather_qmm_nax.metal");
pub const RUMLX_OQ_A8_NAX_METAL_SRC: &str =
    include_str!("../metal/nax_jit_src/oq_a8_nax.metal");
/// Embedded Metal 4.0 NAX runtime-JIT shader source for oQh v2 Trellis (`execution_simdgroups<4>`).
pub const RUMLX_TRELLIS_NAX_METAL_SRC: &str =
    include_str!("../metal/nax_jit_src/trellis_nax.metal");

unsafe extern "C" {
    /// Overrides MLX's default `mlx.metallib` search path.
    ///
    /// MUST be called before any other MLX API call (including device/stream queries).
    /// Returns `0` on success, non-zero on error.
    pub fn rumlx_mlx_set_metallib_path(path: *const c_char) -> c_int;

    /// Copies the currently configured MLX metallib override path into `buf`.
    /// Returns `0` on success, non-zero on error.
    pub fn rumlx_mlx_get_metallib_path(buf: *mut c_char, buf_len: usize) -> c_int;

    /// Returns `true` when MLX's native `mlx::core::metal::is_nax_available()`
    /// reports NAX acceleration is enabled and supported.
    pub fn mlx_metal_is_nax_available() -> bool;

    /// Backwards-compatible alias for [`mlx_metal_is_nax_available`].
    pub fn rumlx_mlx_is_nax_available() -> bool;

    /// Independent host Metal 4 NAX probe (`macOS >= 26.2` + `GPUFamilyMetal4` +
    /// `GPUFamilyApple10`), decoupled from MLX compile-time macros.
    pub fn rumlx_host_has_metal4_nax() -> bool;

    /// Registers the cache directories containing extracted `rumlx_mlx_base.metallib`
    /// and `rumlx_mlx_nax.metallib` for `RumlxMetalPrimitive` lookups.
    pub fn rumlx_primitives_set_metallib_dirs(
        base_dir: *const c_char,
        nax_dir: *const c_char,
    ) -> c_int;

    /// Preloads `"rumlx_mlx_base"` or `"rumlx_mlx_nax"` into MLX's Metal device library cache.
    pub fn rumlx_primitives_preload_library(lib_name: *const c_char) -> c_int;

    /// Registers the embedded Metal 4.0 NAX runtime-JIT shader sources.
    pub fn rumlx_primitives_set_nax_jit_sources(
        nax_skinny_src: *const c_char,
        nax_skinny_len: usize,
        m5_gather_src: *const c_char,
        m5_gather_len: usize,
        oq_a8_src: *const c_char,
        oq_a8_len: usize,
    ) -> c_int;

    /// Dynamically probes `mpp::tensor_ops` `FragmentLayout` (0=Unknown, 1=Consecutive, 2=Pairs).
    pub fn rumlx_primitives_probe_nax_fragment_layout() -> u32;

    /// Smoke-test `RumlxMetalPrimitive` computing `a + b` (float32).
    pub fn rumlx_prim_smoke_add(
        res: *mut mlx_array,
        a: mlx_array,
        b: mlx_array,
        use_nax: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_verify_msg(
        res: *mut mlx_array,
        x: mlx_array,
        w: mlx_array,
        scales: mlx_array,
        biases: mlx_array,
        group_size: c_int,
        bits: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_verify_sg8(
        res: *mut mlx_array,
        x: mlx_array,
        w: mlx_array,
        scales: mlx_array,
        biases: mlx_array,
        group_size: c_int,
        bits: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_verify_swiglu_sg8(
        res: *mut mlx_array,
        x: mlx_array,
        wg: mlx_array,
        sg: mlx_array,
        bg: mlx_array,
        wu: mlx_array,
        su: mlx_array,
        bu: mlx_array,
        group_size: c_int,
        bits: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_verify_group_sg8(
        out_res: *mut mlx_array,
        count: c_int,
        x: mlx_array,
        ws: *const mlx_array,
        ss: *const mlx_array,
        bs: *const mlx_array,
        bits_arr: *const c_int,
        group_size: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_row_exact_qmv(
        out_res: *mut mlx_array,
        count: c_int,
        x: mlx_array,
        ws: *const mlx_array,
        ss: *const mlx_array,
        bs: *const mlx_array,
        group_size: c_int,
        bits: c_int,
        fast_layout: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_oq_a8_quantize(
        out_qa: *mut mlx_array,
        out_sa: *mut mlx_array,
        out_ra: *mut mlx_array,
        x: mlx_array,
        act_mode: c_int,
        v8_permute: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_nax_skinny_qmm(
        res: *mut mlx_array,
        x: mlx_array,
        w: mlx_array,
        scales: mlx_array,
        biases: mlx_array,
        group_size: c_int,
        bits: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_oq_a8_nax_qmm(
        res: *mut mlx_array,
        qa: mlx_array,
        sa: mlx_array,
        ra: mlx_array,
        w: mlx_array,
        scales: mlx_array,
        biases: mlx_array,
        bits: c_int,
        act_mode: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_m5_gather_qmm_nax(
        res: *mut mlx_array,
        x: mlx_array,
        w_view: mlx_array,
        scales_view: mlx_array,
        biases_view: mlx_array,
        sorted_indices: mlx_array,
        row_map: mlx_array,
        num_experts: c_int,
        n_out: c_int,
        k_in: c_int,
        group_size: c_int,
        bits: c_int,
        epi: c_int,
        use_row_map: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_gdn_step_fused(
        out_gated: *mut mlx_array,
        out_state: *mut mlx_array,
        out_conv_state: *mut mlx_array,
        out_step_k: *mut mlx_array,
        out_step_v: *mut mlx_array,
        out_step_decay: *mut mlx_array,
        out_step_beta: *mut mlx_array,
        qkv: mlx_array,
        z: mlx_array,
        a: mlx_array,
        b: mlx_array,
        conv_w: mlx_array,
        conv_state_in: mlx_array,
        a_scale: mlx_array,
        dt_bias: mlx_array,
        norm_w: mlx_array,
        state_in: mlx_array,
        tree_parent: mlx_array,
        tree_ancestors: mlx_array,
        prev_k: mlx_array,
        prev_v: mlx_array,
        prev_decay: mlx_array,
        prev_beta: mlx_array,
        num_k_heads: c_int,
        num_v_heads: c_int,
        key_head_dim: c_int,
        value_head_dim: c_int,
        keep_steps: c_int,
        rms_norm_eps: f32,
        flags: u32,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_qsa_prep_qk_mrope(
        out_q: *mut mlx_array,
        out_k: *mut mlx_array,
        out_gate: *mut mlx_array,
        q_proj: mlx_array,
        k_proj: mlx_array,
        q_norm_w: mlx_array,
        k_norm_w: mlx_array,
        positions: mlx_array,
        inv_freq: mlx_array,
        cos_buf: mlx_array,
        sin_buf: mlx_array,
        n_heads: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        rotary_dim: c_int,
        rms_norm_eps: f32,
        flags: u32,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_qsa_verify_sdpa(
        out: *mut mlx_array,
        queries: mlx_array,
        keys: mlx_array,
        values: mlx_array,
        ancestors: mlx_array,
        kv_len: c_int,
        scale: f32,
        use_ancestors_mask: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_ple_hash_gather_16head(
        out_embeddings: *mut mlx_array,
        out_row_indices: *mut mlx_array,
        out_next_history: *mut mlx_array,
        prev_history: mlx_array,
        input_ids: mlx_array,
        layer_multipliers: mlx_array,
        head_vocab_sizes: mlx_array,
        head_offsets: mlx_array,
        weight_scale: mlx_array,
        shard_weights: *const mlx_array,
        shard_scales: *const mlx_array,
        shard_biases: *const mlx_array,
        shard_offsets: *const i64,
        num_shards: c_int,
        ngram_size: c_int,
        heads_per_ngram: c_int,
        head_dim: c_int,
        ple_eos_token_id: i64,
        is_quantized: bool,
        bits: c_int,
        group_size: c_int,
        has_biases: bool,
        has_weight_scale: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_dflash2_select(
        out_tokens: *mut mlx_array,
        out_logq: *mut mlx_array,
        out_conf: *mut mlx_array,
        cand: mlx_array,
        unary: mlx_array,
        proj: mlx_array,
        anchors: mlx_array,
        pcb: mlx_array,
        scb: mlx_array,
        row_params: mlx_array,
        uniforms: mlx_array,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_dflash_block_attention(
        out: *mut mlx_array,
        q: mlx_array,
        rk: mlx_array,
        rv: mlx_array,
        pk: mlx_array,
        pv: mlx_array,
        mask: mlx_array,
        scale: f32,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_topk_indices(
        out_indices: *mut mlx_array,
        out_values: *mut mlx_array,
        x: mlx_array,
        k: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_gguf_repack(
        out_plane0: *mut mlx_array,
        out_plane1: *mut mlx_array,
        out_meta: *mut mlx_array,
        src: mlx_array,
        rows: u32,
        input_size: u32,
        fmt: u32,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_gguf_linear(
        res: *mut mlx_array,
        x: mlx_array,
        plane0: mlx_array,
        plane1: mlx_array,
        meta: mlx_array,
        bias: mlx_array,
        out_features: u32,
        in_features: u32,
        fmt: u32,
        has_bias: bool,
        mode: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_moe_gguf(
        res: *mut mlx_array,
        x: mlx_array,
        p0_view: mlx_array,
        p1_view: mlx_array,
        meta_view: mlx_array,
        sorted_indices: mlx_array,
        row_map: mlx_array,
        num_experts: u32,
        out_features: u32,
        in_features: u32,
        fmt: u32,
        expert_stride_p0: u64,
        expert_stride_p1: u64,
        expert_stride_meta: u64,
        use_row_map: bool,
        use_nax: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_gguf_embed_gather(
        res: *mut mlx_array,
        tokens: mlx_array,
        raw_rows: mlx_array,
        ggml_type: u32,
        vocab_size: u32,
        embed_dim: u32,
        row_bytes: u32,
        out_dtype: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_nvfp4_kv_write(
        out_k_codes: *mut mlx_array,
        out_k_scales: *mut mlx_array,
        out_v_codes: *mut mlx_array,
        out_v_scales: *mut mlx_array,
        k_in: mlx_array,
        v_in: mlx_array,
        gqa_ratio: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_nvfp4_kv_attend(
        res: *mut mlx_array,
        queries: mlx_array,
        k_codes: mlx_array,
        k_scales: mlx_array,
        v_codes: mlx_array,
        v_scales: mlx_array,
        token_indices: mlx_array,
        token_counts: mlx_array,
        ancestors_mask: mlx_array,
        visible: c_int,
        gqa_ratio: c_int,
        scale: f32,
        causal: bool,
        is_sparse: bool,
        has_counts: bool,
        has_ancestors: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_nvfp4_kv_commit(
        out_k_codes: *mut mlx_array,
        out_k_scales: *mut mlx_array,
        out_v_codes: *mut mlx_array,
        out_v_scales: *mut mlx_array,
        k_codes: mlx_array,
        k_scales: mlx_array,
        v_codes: mlx_array,
        v_scales: mlx_array,
        accepted_rows: mlx_array,
        base_offset: c_int,
        gqa_ratio: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_nvfp4_kv_dequant(
        res: *mut mlx_array,
        codes: mlx_array,
        scales: mlx_array,
        out_dtype: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_array_id(a: mlx_array) -> u64;

    pub fn rumlx_primitives_set_trellis_nax_jit_source(
        trellis_nax_src: *const c_char,
        trellis_nax_len: usize,
    ) -> c_int;

    pub fn rumlx_prim_oqh_qmv(
        res: *mut mlx_array,
        x: mlx_array,
        w: mlx_array,
        rscale: mlx_array,
        w_b: mlx_array,
        rscale_b: mlx_array,
        bits: c_int,
        has_pair: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_oqh_gather_qmv(
        res: *mut mlx_array,
        x: mlx_array,
        w: mlx_array,
        rscale: mlx_array,
        indices: mlx_array,
        w_b: mlx_array,
        rscale_b: mlx_array,
        bits: c_int,
        has_pair: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_oqh_rmsnorm_had(
        out_rot: *mut mlx_array,
        out_plain: *mut mlx_array,
        x: mlx_array,
        weight: mlx_array,
        signs: mlx_array,
        eps: f32,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_oqh_act_had(
        res: *mut mlx_array,
        a: mlx_array,
        b: mlx_array,
        signs: mlx_array,
        block: c_int,
        mode: c_int,
        split: bool,
        limit: f32,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_oqh_gnorm_had(
        out_rot: *mut mlx_array,
        out_plain: *mut mlx_array,
        x: mlx_array,
        z: mlx_array,
        weight: mlx_array,
        signs: mlx_array,
        eps: f32,
        block: c_int,
        gate_act: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_trellis_dense_gemv(
        res: *mut mlx_array,
        words: mlx_array,
        x: mlx_array,
        isign: mlx_array,
        osign: mlx_array,
        rs: mlx_array,
        code_id: c_int,
        n_out: c_int,
        k_in: c_int,
        rot_in: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_trellis_rotate(
        out_xr: *mut mlx_array,
        out_xsum: *mut mlx_array,
        x: mlx_array,
        isign: mlx_array,
        rot_in: c_int,
        pad_m: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_trellis_dense_gemm(
        res: *mut mlx_array,
        words: mlx_array,
        xr: mlx_array,
        xsum: mlx_array,
        rs: mlx_array,
        osign: mlx_array,
        code_id: c_int,
        m_rows: c_int,
        n_out: c_int,
        k_in: c_int,
        rot_in: c_int,
        use_nax: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_trellis_dequant(
        res: *mut mlx_array,
        words: mlx_array,
        rs: mlx_array,
        isign: mlx_array,
        osign: mlx_array,
        code_id: c_int,
        n_out: c_int,
        k_in: c_int,
        rot_in: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_trellis_moe_decode_gu(
        res: *mut mlx_array,
        w_view1: mlx_array,
        rs: mlx_array,
        os: mlx_array,
        wsh: mlx_array,
        isg: mlx_array,
        x: mlx_array,
        inds: mlx_array,
        gw: mlx_array,
        code_id: c_int,
        shared_code_id: c_int,
        hidden: c_int,
        inter: c_int,
        num_experts: c_int,
        top_k: c_int,
        has_shared: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_trellis_moe_decode_dn(
        res: *mut mlx_array,
        w_view1: mlx_array,
        rs: mlx_array,
        os: mlx_array,
        isx: mlx_array,
        wsh: mlx_array,
        parts: mlx_array,
        inds: mlx_array,
        scores: mlx_array,
        residual: mlx_array,
        code_id: c_int,
        shared_code_id: c_int,
        hidden: c_int,
        inter: c_int,
        num_experts: c_int,
        top_k: c_int,
        has_shared: bool,
        has_residual: bool,
        sum_slots: bool,
        act_kind: c_int,
        act_p0: f32,
        act_p1: f32,
        out_dtype: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_trellis_moe_plan(
        out_tiles: *mut mlx_array,
        out_inv: *mut mlx_array,
        order: mlx_array,
        flat: mlx_array,
        num_experts: c_int,
        bm: c_int,
        p_rows: c_int,
        tmax: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_trellis_moe_act_rotate(
        out_hr: *mut mlx_array,
        out_hs: *mut mlx_array,
        gu: mlx_array,
        order: mlx_array,
        flat: mlx_array,
        isx: mlx_array,
        p_rows: c_int,
        inter: c_int,
        rot_dn: c_int,
        num_experts: c_int,
        has_shared: bool,
        act_kind: c_int,
        act_p0: f32,
        act_p1: f32,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_trellis_moe_gemm(
        res: *mut mlx_array,
        w_view1: mlx_array,
        wsh: mlx_array,
        x: mlx_array,
        xsum: mlx_array,
        rs: mlx_array,
        rssh: mlx_array,
        os: mlx_array,
        ossh: mlx_array,
        tiles: mlx_array,
        order: mlx_array,
        scores: mlx_array,
        sgl: mlx_array,
        code_id: c_int,
        shared_code_id: c_int,
        n_out: c_int,
        k_in: c_int,
        rot_in: c_int,
        num_experts: c_int,
        topk1: c_int,
        has_shared: bool,
        is_down: bool,
        bm: c_int,
        p_rows: c_int,
        use_nax: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_trellis_moe_combine(
        res: *mut mlx_array,
        residual: mlx_array,
        contrib: mlx_array,
        inv: mlx_array,
        m_rows: c_int,
        hidden: c_int,
        topk1: c_int,
        has_residual: bool,
        out_dtype: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_inkling2_short_conv(
        out: *mut mlx_array,
        out_xp: *mut mlx_array,
        x: mlx_array,
        w: mlx_array,
        state: mlx_array,
        residual: mlx_array,
        scale: f32,
        has_residual: bool,
        out_f32: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_inkling2_dynamic_conv(
        out: *mut mlx_array,
        out_xp: *mut mlx_array,
        x: mlx_array,
        dyn_taps: mlx_array,
        static_w: mlx_array,
        state: mlx_array,
        heads: c_int,
        scale: f32,
        out_f32: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_inkling2_qkv_post(
        out_q: *mut mlx_array,
        out_k: *mut mlx_array,
        out_v: *mut mlx_array,
        out_r: *mut mlx_array,
        q: mlx_array,
        k: mlx_array,
        v: mlx_array,
        r: mlx_array,
        q_scale: mlx_array,
        r_scale: mlx_array,
        tau: mlx_array,
        n_heads: c_int,
        n_kv_heads: c_int,
        qk_clip: f32,
        r_clip: f32,
        has_tau: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_inkling2_banded_sink_attn(
        out: *mut mlx_array,
        q: mlx_array,
        k: mlx_array,
        v: mlx_array,
        rel: mlx_array,
        sink: mlx_array,
        scale: f32,
        window: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_inkling2_route_topk(
        out_inds: *mut mlx_array,
        out_weights: *mut mlx_array,
        logits: mlx_array,
        bias: mlx_array,
        top_k: c_int,
        route_scale: f32,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_inkling2_situ_interleaved(
        out: *mut mlx_array,
        w13_out: mlx_array,
        global_scale: mlx_array,
        expert_inds: mlx_array,
        gcap: f32,
        ucap: f32,
        has_global_scale: bool,
        is_interleaved: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_inkling2_attn_res_fused(
        out: *mut mlx_array,
        out_f32: *mut mlx_array,
        out_pn: *mut mlx_array,
        partial: mlx_array,
        query: mlx_array,
        norm_w: mlx_array,
        b0: mlx_array,
        b1: mlx_array,
        b2: mlx_array,
        b3: mlx_array,
        b4: mlx_array,
        b5: mlx_array,
        num_blocks: c_int,
        scale: f32,
        unit_eps: f32,
        norm_eps: f32,
        has_norm: bool,
        out_dtype: c_int,
        want_f32: bool,
        want_pn: bool,
        skip_partial_norm: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_inkling2_loop_mix(
        out: *mut mlx_array,
        out_f32: *mut mlx_array,
        mixed: mlx_array,
        messages: mlx_array,
        down_t_bf16: mlx_array,
        gf_t_bf16: mlx_array,
        norm_w: mlx_array,
        m0: c_int,
        n_streams: c_int,
        unit_eps: f32,
        norm_eps: f32,
        out_dtype: c_int,
        want_f32: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_inkling2_output_gate(
        out: *mut mlx_array,
        attended: mlx_array,
        gate: mlx_array,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_inkling2_router_gemv(
        out_logits: *mut mlx_array,
        x: mlx_array,
        w: mlx_array,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_inkling2_moe_short_conv(
        out: *mut mlx_array,
        out_xp: *mut mlx_array,
        z: mlx_array,
        weights: mlx_array,
        gscale: mlx_array,
        inds: mlx_array,
        w: mlx_array,
        state: mlx_array,
        residual: mlx_array,
        b: c_int,
        l: c_int,
        conv_scale: f32,
        has_gs: bool,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_inkling2_fp_experts(
        out: *mut mlx_array,
        x: mlx_array,
        w_view1: mlx_array,
        scales_view1: mlx_array,
        gscale: mlx_array,
        rhs: mlx_array,
        num_experts: c_int,
        n_out: c_int,
        k_in: c_int,
        bits: c_int,
        lhs_div: c_int,
        fused_situ: bool,
        has_gs: bool,
        apply_scale_in_out: bool,
        gcap: f32,
        ucap: f32,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_gemma4_moe_router_topk(
        out_inds: *mut mlx_array,
        out_weights: *mut mlx_array,
        scores: mlx_array,
        expert_scale: mlx_array,
        top_k: c_int,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_gemma4_moe_combine(
        out: *mut mlx_array,
        routed: mlx_array,
        weights: mlx_array,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_gemma4_logit_softcap(
        out: *mut mlx_array,
        x: mlx_array,
        softcap: f32,
        s: mlx_stream,
    ) -> c_int;

    pub fn rumlx_prim_gemma4_geglu(
        out: *mut mlx_array,
        gate: mlx_array,
        up: mlx_array,
        s: mlx_stream,
    ) -> c_int;
}
