//! Dedicated single-thread MLX GPU inference scheduler with chunked prefill,
//! block-16 prefix cache reuse, MTP speculative decoding, `async_eval` pipelining,
//! zero-overhead `TraceRegistry` accounting, and real-time `/api/stats` updates.

use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;
use rumlx_core::{EngineStats, TraceRegistry};
use rumlx_mlx::{MlxArray, MlxError, MlxGpuExecutor, MoeLayer, async_eval, eval, ops};
use rumlx_server::WorkerServerState;
use serde_json::json;
use tokio::sync::{Semaphore, mpsc};

use crate::cache::{PREFIX_BLOCK_SIZE, PrefixCachePool, Qwen4BoundarySnapshot, Qwen4SpeculativeWindow};
use crate::config::LlmEffectiveParams;
use crate::qwen4::model::{ForwardOutput, Qwen4Model};
use crate::qwen4::mtp::MtpStep0Snapshot;
use crate::qwen4::vision::{PreprocessedImage, compute_mrope_prefill, preprocess_image_bytes};
use crate::tokenizer::{
    ChatMessage, ChatOptions, ChatPart, IMAGE_PAD_ID, IncrementalTokenDecoder, Qwen4ChatEncoder,
    Qwen4Tokenizer, StreamingDelta, StreamingResponseParser, ToolDefinition,
};

// ============================================================================
// Sampling Configuration & Deterministic SplitMix64 RNG
// ============================================================================

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub max_tokens: usize,
    pub seed: Option<u64>,
    pub stop_token_ids: Vec<u32>,
    pub stop_sequences: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            repetition_penalty: 1.0,
            max_tokens: 2048,
            seed: None,
            stop_token_ids: vec![248_046, 248_044],
            stop_sequences: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

fn apply_repetition_penalty(logits: &mut [f32], history: &[u32], penalty: f32) {
    if (penalty - 1.0).abs() < 1e-6 || history.is_empty() {
        return;
    }
    for &tok in history {
        if let Some(v) = logits.get_mut(tok as usize) {
            if *v > 0.0 {
                *v /= penalty;
            } else {
                *v *= penalty;
            }
        }
    }
}

fn argmax_slice(vals: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

fn logits_to_probs(logits: &[f32], temperature: f32, top_p: f32, top_k: usize) -> Vec<f32> {
    let inv_t = 1.0 / temperature.max(1e-6);
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits
        .iter()
        .map(|&v| ((v - max_val) * inv_t).exp())
        .collect();
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 {
        for p in &mut probs {
            *p /= sum;
        }
    }

    let apply_top_k = top_k > 0 && top_k < probs.len();
    let apply_top_p = top_p > 0.0 && top_p < 1.0;
    if apply_top_k || apply_top_p {
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        let mut keep = vec![false; probs.len()];
        let mut cum = 0.0f32;
        let limit = if apply_top_k { top_k } else { probs.len() };
        for &idx in order.iter().take(limit) {
            keep[idx] = true;
            cum += probs[idx];
            if apply_top_p && cum >= top_p {
                break;
            }
        }
        let mut renorm = 0.0f32;
        for (i, p) in probs.iter_mut().enumerate() {
            if !keep[i] {
                *p = 0.0;
            } else {
                renorm += *p;
            }
        }
        if renorm > 0.0 {
            for p in &mut probs {
                *p /= renorm;
            }
        }
    }
    probs
}

fn sample_categorical(probs: &[f32], rng: &mut SimpleRng) -> u32 {
    let u = rng.next_f64();
    let mut acc = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        acc += p as f64;
        if u < acc {
            return i as u32;
        }
    }
    probs.len().saturating_sub(1) as u32
}

fn sample_from_logits(
    logits: &mut [f32],
    history: &[u32],
    params: &SamplingParams,
    rng: &mut SimpleRng,
) -> u32 {
    apply_repetition_penalty(logits, history, params.repetition_penalty);
    if params.temperature <= 0.0 {
        argmax_slice(logits)
    } else {
        let probs = logits_to_probs(logits, params.temperature, params.top_p, params.top_k);
        sample_categorical(&probs, rng)
    }
}

// ============================================================================
// Streamed Generation Events & Request Payload
// ============================================================================

#[derive(Debug, Clone)]
pub enum GenerationEvent {
    Delta(StreamingDelta),
    Finished(GenerationSummary),
    Error(String),
}

#[derive(Debug, Clone)]
pub struct GenerationSummary {
    pub finish_reason: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub ttft_ms: f64,
    pub mtp_drafted: u64,
    pub mtp_accepted: u64,
}

#[derive(Debug, Clone)]
pub struct ChatGenerationRequest {
    pub messages: Vec<ChatMessage>,
    pub raw_images: Vec<Vec<u8>>,
    pub tools: Vec<ToolDefinition>,
    pub chat_options: ChatOptions,
    pub sampling: SamplingParams,
}

// ============================================================================
// LlmEngine (Dedicated GPU Executor + Bounded Prefix Pool + Stats)
// ============================================================================

#[derive(Debug, Default)]
struct CumulativeTelemetry {
    total_mtp_drafted: u64,
    total_mtp_accepted: u64,
}

/// Thread-safe LLM inference engine wrapping a dedicated single-thread [`MlxGpuExecutor`],
/// the loaded [`Qwen4Model`], [`Qwen4Tokenizer`], hard-capped [`PrefixCachePool`], and
/// shared [`WorkerServerState`].
pub struct LlmEngine {
    pub executor: MlxGpuExecutor,
    model: Mutex<Qwen4Model>,
    has_vision_loaded: bool,
    pub tokenizer: Arc<Qwen4Tokenizer>,
    pub params: LlmEffectiveParams,
    pub base_state: Arc<WorkerServerState>,
    prefix_pool: Arc<Mutex<PrefixCachePool>>,
    concurrency: Arc<Semaphore>,
    telemetry: Arc<Mutex<CumulativeTelemetry>>,
}

impl LlmEngine {
    pub fn new(
        executor: MlxGpuExecutor,
        model: Qwen4Model,
        tokenizer: Arc<Qwen4Tokenizer>,
        params: LlmEffectiveParams,
        base_state: Arc<WorkerServerState>,
        prefix_cache_max_bytes: u64,
    ) -> Self {
        let pool = PrefixCachePool::new(
            prefix_cache_max_bytes,
            params.kv_bits,
            params.mtp_enabled && model.mtp.is_some(),
        );
        let has_vision_loaded = model.vision_tower.is_some();
        let max_conc = params.max_concurrent_requests.max(1);
        Self {
            executor,
            model: Mutex::new(model),
            has_vision_loaded,
            tokenizer,
            params,
            base_state,
            prefix_pool: Arc::new(Mutex::new(pool)),
            concurrency: Arc::new(Semaphore::new(max_conc)),
            telemetry: Arc::new(Mutex::new(CumulativeTelemetry::default())),
        }
    }

    pub fn has_vision(&self) -> bool {
        !self.params.language_only && self.has_vision_loaded
    }

    /// Submits a chat generation request, returning an async stream of [`GenerationEvent`]s.
    pub async fn submit_chat(
        self: &Arc<Self>,
        req: ChatGenerationRequest,
    ) -> Result<mpsc::UnboundedReceiver<GenerationEvent>, String> {
        if !req.raw_images.is_empty() && !self.has_vision() {
            return Err("vision input is disabled (language_only=true or vision_tower absent)".into());
        }

        let permit = self
            .concurrency
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| "LLM concurrency semaphore closed".to_string())?;

        let (tx, rx) = mpsc::unbounded_channel::<GenerationEvent>();
        let engine = Arc::clone(self);

        self.base_state.reset_cancel();
        self.base_state.update_stats(|s| {
            s.requests_active = s.requests_active.saturating_add(1);
        });

        let submit_res = self.executor.submit(move || {
            let _permit = permit;
            let outcome = run_single_chat_request(&engine, req, &tx);
            engine.base_state.update_stats(|s| {
                s.requests_active = s.requests_active.saturating_sub(1);
            });
            if let Err(err) = outcome {
                let _ = tx.send(GenerationEvent::Error(err.to_string()));
            }
            Ok(())
        });

        if let Err(e) = submit_res {
            self.base_state.update_stats(|s| {
                s.requests_active = s.requests_active.saturating_sub(1);
            });
            return Err(format!("failed to enqueue GPU job: {e}"));
        }

        Ok(rx)
    }
}

/// Evaluates `target_arrays` + any lazy `expert_indices` in ONE batched MLX `eval()`,
/// then records post-eval MoE expert histograms ONLY when `trace.expert_tracing_enabled()`.
fn eval_and_record_experts(
    primary: &[&MlxArray],
    expert_indices: &[(usize, MlxArray)],
    trace: &TraceRegistry,
) -> Result<(), MlxError> {
    if !trace.expert_tracing_enabled() || expert_indices.is_empty() {
        return eval(primary);
    }
    let mut all: Vec<&MlxArray> = Vec::with_capacity(primary.len() + expert_indices.len());
    all.extend_from_slice(primary);
    for (_, idx_arr) in expert_indices {
        all.push(idx_arr);
    }
    eval(&all)?;
    for (node_id, idx_arr) in expert_indices {
        MoeLayer::record_post_eval_experts(trace, *node_id, idx_arr)?;
    }
    Ok(())
}

fn run_single_chat_request(
    engine: &LlmEngine,
    mut req: ChatGenerationRequest,
    tx: &mpsc::UnboundedSender<GenerationEvent>,
) -> Result<(), MlxError> {
    let model_guard = engine.model.lock();
    let model = &*model_guard;
    let tokenizer = &engine.tokenizer;
    let trace = &engine.base_state.trace;
    let params = &engine.params;

    // 1. Preprocess images (if any) before rendering chat template so image_pad counts match exact grids.
    let mut preproc_images: Vec<PreprocessedImage> = Vec::new();
    if !req.raw_images.is_empty() {
        let vt = model
            .vision_tower
            .as_ref()
            .ok_or_else(|| MlxError::InvalidArg("vision_tower not loaded".into()))?;
        for bytes in &req.raw_images {
            preproc_images.push(preprocess_image_bytes(bytes, &vt.preprocessor)?);
        }
        // Patch placeholder `ChatPart::Image { num_tokens }` counts in order.
        let mut img_cursor = 0usize;
        for m in &mut req.messages {
            for part in &mut m.parts {
                if let ChatPart::Image { num_tokens } = part
                    && let Some(pi) = preproc_images.get(img_cursor)
                {
                    *num_tokens = pi.num_vision_tokens;
                    img_cursor += 1;
                }
            }
        }
    }

    // 2. Render chat template into anti-injection Qwen4 token IDs
    let encoder = Qwen4ChatEncoder::new();
    let (mut prompt_ids, in_thinking) = encoder
        .render_tokens(&req.messages, &req.tools, &req.chat_options, tokenizer)
        .map_err(|e| MlxError::InvalidArg(format!("chat encoding failed: {e}")))?;

    if prompt_ids.is_empty() {
        return Err(MlxError::InvalidArg("prompt produced 0 tokens".into()));
    }
    if prompt_ids.len() > params.max_context {
        let keep_from = prompt_ids.len() - params.max_context;
        prompt_ids.drain(..keep_from);
    }
    let prompt_len = prompt_ids.len();

    let mut stop_ids = req.sampling.stop_token_ids.clone();
    for id in model.config.stop_token_ids() {
        if !stop_ids.contains(&id) {
            stop_ids.push(id);
        }
    }

    let seed = req.sampling.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(42)
    });
    let mut rng = SimpleRng::new(seed);

    let use_mtp = params.mtp_enabled && model.mtp.is_some();
    let mut cache = model.make_cache(params.kv_bits);
    let mut mtp_cache = if use_mtp {
        model.make_mtp_cache(params.kv_bits)
    } else {
        None
    };

    let t_start = Instant::now();
    let mut cached_tokens = 0usize;
    let mut prev_last_hc: Option<MlxArray> = None;

    // 3. Prefix cache lookup (text-only prompts; multimodal images use 3D M-RoPE prefill)
    if preproc_images.is_empty() {
        let matched = engine.prefix_pool.lock().match_longest_prefix(&prompt_ids);
        if let Some((hit_len, snap)) = matched {
            prev_last_hc = snap.restore_into(&mut cache, mtp_cache.as_deref_mut())?;
            cached_tokens = hit_len;
        }
    }

    // 4. Prefill (multimodal or chunked text prefill, saving block-16 boundary snapshots)
    let mut last_prefill_out: Option<ForwardOutput> = None;

    if !preproc_images.is_empty() {
        let vt = model.vision_tower.as_ref().unwrap();
        if let Some(vid) = model.graph_ids.vision {
            trace.inc_node(vid);
        }
        let px_refs: Vec<&MlxArray> = preproc_images.iter().map(|p| &p.pixel_values).collect();
        let all_pixels = if px_refs.len() == 1 {
            px_refs[0].clone()
        } else {
            ops::concatenate(&px_refs, 0)?
        };
        let grids: Vec<[i32; 3]> = preproc_images.iter().map(|p| p.grid_thw).collect();
        let visual_embeds = vt.forward(&all_pixels, &grids)?; // [N_vis, H]

        // Splice visual embeddings onto `<|image_pad|>` slots
        let ids_i32: Vec<i32> = prompt_ids.iter().map(|&t| t as i32).collect();
        let ids_i64: Vec<i64> = prompt_ids.iter().map(|&t| t as i64).collect();
        let ids_arr = MlxArray::from_slice_i32(&ids_i32, &[1, prompt_len as i32])?;
        trace.inc_node(model.graph_ids.embed);
        let text_embeds = model.embed_tokens(&ids_arr)?; // [1, L, H]
        let vis_cast = visual_embeds.astype(text_embeds.dtype())?;
        let spliced = splice_visual_embeddings(&text_embeds, &prompt_ids, IMAGE_PAD_ID, &vis_cast)?;

        let mrope = compute_mrope_prefill(
            &prompt_ids,
            IMAGE_PAD_ID,
            &grids,
            vt.config.spatial_merge_size,
            model.config.text_config.rotary_dim() as usize,
            model.config.text_config.rope_parameters.rope_theta,
            model.config.text_config.mrope_section_array(),
            model.config.text_config.rope_parameters.mrope_interleaved,
        )?;
        cache.mrope_position_delta = mrope.mrope_position_delta;

        let out = model.forward_embeddings(
            &spliced,
            Some(&ids_i64),
            &mut cache,
            Some((&mrope.cos, &mrope.sin)),
            false,
            Some(trace.as_ref()),
        )?;

        if let (Some(mtp), Some(mc)) = (model.mtp.as_ref(), mtp_cache.as_mut())
            && prompt_len > 1
        {
            let prime_h = out.hc_hidden.slice_axis(1, 0, (prompt_len - 1) as i32)?;
            let prime_ids: Vec<i32> = prompt_ids[1..].iter().map(|&t| t as i32).collect();
            let prime_arr = MlxArray::from_slice_i32(&prime_ids, &[1, (prompt_len - 1) as i32])?;
            let prime_emb = model.embed_tokens(&prime_arr)?;
            let _ = mtp.forward(
                &prime_h,
                &prime_emb,
                mc,
                cache.mrope_position_delta,
                Some(trace.as_ref()),
                model.graph_ids.mtp,
            )?;
        }

        eval_and_record_experts(&[&out.logits, &out.hc_hidden], &out.expert_indices, trace)?;
        last_prefill_out = Some(out);
    } else {
        // Chunked text prefill aligned to PREFIX_BLOCK_SIZE = 16
        let chunk_size = params.prefill_chunk_size.max(PREFIX_BLOCK_SIZE);
        let mut cursor = cached_tokens;
        while cursor < prompt_len {
            if engine.base_state.is_cancelled() || tx.is_closed() {
                return Ok(());
            }
            let remaining = prompt_len - cursor;
            let take = if remaining > chunk_size {
                // Keep intermediate chunk boundaries aligned to PREFIX_BLOCK_SIZE = 16
                let aligned_end = ((cursor + chunk_size) / PREFIX_BLOCK_SIZE) * PREFIX_BLOCK_SIZE;
                aligned_end.saturating_sub(cursor).max(PREFIX_BLOCK_SIZE).min(remaining)
            } else {
                remaining
            };
            let chunk_tokens = &prompt_ids[cursor..cursor + take];
            let out = model.forward_tokens(chunk_tokens, &mut cache, false, Some(trace.as_ref()))?;

            // Prime MTP incrementally across chunks with exact `prev_last_hc` bridge
            let mut mtp_topk_opt = None;
            if let (Some(mtp), Some(mc)) = (model.mtp.as_ref(), mtp_cache.as_mut()) {
                if let Some(prev_h) = prev_last_hc.take() {
                    let sync_h = if take > 1 {
                        let tail_h = out.hc_hidden.slice_axis(1, 0, (take - 1) as i32)?;
                        ops::concatenate(&[&prev_h, &tail_h], 1)?
                    } else {
                        prev_h
                    };
                    let ids_i32: Vec<i32> = chunk_tokens.iter().map(|&t| t as i32).collect();
                    let ids_arr = MlxArray::from_slice_i32(&ids_i32, &[1, take as i32])?;
                    let emb = model.embed_tokens(&ids_arr)?;
                    let (_, _, tk) = mtp.forward(
                        &sync_h,
                        &emb,
                        mc,
                        cache.mrope_position_delta,
                        Some(trace.as_ref()),
                        model.graph_ids.mtp,
                    )?;
                    mtp_topk_opt = tk;
                } else if take > 1 {
                    let sync_h = out.hc_hidden.slice_axis(1, 0, (take - 1) as i32)?;
                    let ids_i32: Vec<i32> = chunk_tokens[1..].iter().map(|&t| t as i32).collect();
                    let ids_arr = MlxArray::from_slice_i32(&ids_i32, &[1, (take - 1) as i32])?;
                    let emb = model.embed_tokens(&ids_arr)?;
                    let (_, _, tk) = mtp.forward(
                        &sync_h,
                        &emb,
                        mc,
                        cache.mrope_position_delta,
                        Some(trace.as_ref()),
                        model.graph_ids.mtp,
                    )?;
                    mtp_topk_opt = tk;
                }
            }

            let last_h = out
                .hc_hidden
                .slice_axis(1, (take - 1) as i32, take as i32)?;
            let mut extra_experts = out.expert_indices.clone();
            if let (Some(nid), Some(tk)) = (model.graph_ids.mtp, mtp_topk_opt) {
                extra_experts.push((nid, tk));
            }
            eval_and_record_experts(&[&out.logits, &last_h], &extra_experts, trace)?;

            cursor += take;

            // Save block-16 aligned boundary snapshot for future prefix reuse
            if cursor.is_multiple_of(PREFIX_BLOCK_SIZE)
                && cursor > cached_tokens
                && let Ok(snap) = Qwen4BoundarySnapshot::capture(
                    &cache,
                    mtp_cache.as_deref(),
                    Some(&last_h),
                    &model.config.text_config,
                )
            {
                engine.prefix_pool.lock().insert(&prompt_ids[..cursor], snap);
            }

            prev_last_hc = Some(last_h);
            last_prefill_out = Some(out);
        }
    }

    let prefill_out = last_prefill_out
        .ok_or_else(|| MlxError::InvalidArg("prefill produced no output".into()))?;
    let last_pos = prefill_out.logits.dim(1) - 1;
    let first_logits_arr = prefill_out
        .logits
        .slice_axis(1, last_pos, last_pos + 1)?
        .squeeze_axis(0)?
        .squeeze_axis(0)?;
    let mut first_logits = first_logits_arr.to_vec_f32()?;
    let mut last_hc = prefill_out
        .hc_hidden
        .slice_axis(1, last_pos, last_pos + 1)?;

    let prefill_elapsed = t_start.elapsed().as_secs_f64();
    let ttft_ms = prefill_elapsed * 1000.0;
    let computed_prompt_tokens = prompt_len.saturating_sub(cached_tokens).max(1);
    let prefill_tok_s = if prefill_elapsed > 1e-6 {
        (computed_prompt_tokens as f64) / prefill_elapsed
    } else {
        0.0
    };

    let mut generated_ids: Vec<u32> = Vec::new();
    let mut utf8_decoder = IncrementalTokenDecoder::new();
    let mut resp_parser = StreamingResponseParser::new(in_thinking);
    let mut emitted_text = String::new();

    let first_tok = sample_from_logits(&mut first_logits, &generated_ids, &req.sampling, &mut rng);
    let mut finish_reason = "length".to_string();

    let emit_token = |tok: u32,
                      generated_ids: &mut Vec<u32>,
                      utf8_decoder: &mut IncrementalTokenDecoder,
                      resp_parser: &mut StreamingResponseParser,
                      emitted_text: &mut String|
     -> Option<String> {
        if stop_ids.contains(&tok) {
            return Some("stop".to_string());
        }
        generated_ids.push(tok);
        let chunk = utf8_decoder.push_token(tokenizer, tok);
        if !chunk.is_empty() {
            emitted_text.push_str(&chunk);
            for stop_seq in &req.sampling.stop_sequences {
                if !stop_seq.is_empty() && emitted_text.ends_with(stop_seq) {
                    return Some("stop".to_string());
                }
            }
            let delta = resp_parser.push(&chunk);
            if !delta.reasoning_delta.is_empty()
                || !delta.content_delta.is_empty()
                || !delta.tool_calls.is_empty()
            {
                let _ = tx.send(GenerationEvent::Delta(delta));
            }
        }
        None
    };

    let mut stopped = false;
    if req.sampling.max_tokens == 0 {
        stopped = true;
    } else if let Some(reason) = emit_token(
        first_tok,
        &mut generated_ids,
        &mut utf8_decoder,
        &mut resp_parser,
        &mut emitted_text,
    ) {
        finish_reason = reason;
        stopped = true;
    }

    let t_decode_start = Instant::now();
    let mut last_tok = first_tok;
    let mut mtp_drafted: u64 = 0;
    let mut mtp_accepted: u64 = 0;

    // 5. Decode loop: MTP speculative decoding OR pipelined `async_eval` single-token decode
    if !stopped && generated_ids.len() < req.sampling.max_tokens {
        if let (Some(mtp), Some(mc)) = (model.mtp.as_ref().filter(|_| use_mtp), mtp_cache.as_mut())
        {
            let k = params.num_draft_tokens.clamp(1, 8);
            while generated_ids.len() < req.sampling.max_tokens {
                if engine.base_state.is_cancelled() || tx.is_closed() {
                    finish_reason = "cancelled".to_string();
                    break;
                }
                let remaining_budget = req.sampling.max_tokens - generated_ids.len();
                let draft_k = k.min(remaining_budget.max(1));

                // 5a. Draft `draft_k` candidate tokens autoregressively via 1-layer MTP head
                let mut draft_tokens = Vec::with_capacity(draft_k);
                let mut draft_probs: Vec<Vec<f32>> = Vec::with_capacity(draft_k);
                let mut cur_h = last_hc.clone();
                let mut cur_tok = last_tok;
                let mut step0_snap: Option<MtpStep0Snapshot> = None;

                for step_i in 0..draft_k {
                    let tok_arr = MlxArray::from_slice_i32(&[cur_tok as i32], &[1, 1])?;
                    let tok_emb = model.embed_tokens(&tok_arr)?;
                    let (mixed, next_h, topk_opt) = mtp.forward(
                        &cur_h,
                        &tok_emb,
                        mc,
                        cache.mrope_position_delta,
                        Some(trace.as_ref()),
                        model.graph_ids.mtp,
                    )?;
                    let d_logits_arr = model.apply_lm_head(&mixed)?;
                    let mut exp = Vec::new();
                    if let (Some(nid), Some(tk)) = (model.graph_ids.mtp, topk_opt) {
                        exp.push((nid, tk));
                    }
                    eval_and_record_experts(&[&d_logits_arr, &next_h], &exp, trace)?;

                    if step_i == 0 {
                        // Capture exact MTP cache state right after step 0 (`mtp_offset_before + 1`)
                        step0_snap = Some(MtpStep0Snapshot::capture(mc));
                    }

                    let mut d_logits = d_logits_arr
                        .squeeze_axis(0)?
                        .squeeze_axis(0)?
                        .to_vec_f32()?;
                    apply_repetition_penalty(
                        &mut d_logits,
                        &generated_ids,
                        req.sampling.repetition_penalty,
                    );
                    let d_tok = if req.sampling.temperature <= 0.0 {
                        argmax_slice(&d_logits)
                    } else {
                        let q = logits_to_probs(
                            &d_logits,
                            req.sampling.temperature,
                            req.sampling.top_p,
                            req.sampling.top_k,
                        );
                        let tok = sample_categorical(&q, &mut rng);
                        draft_probs.push(q);
                        tok
                    };
                    draft_tokens.push(d_tok);
                    cur_h = next_h;
                    cur_tok = d_tok;
                }

                // 5b. Verify `[last_tok, d_0..d_{K-1}]` in ONE batched target forward
                let window = Qwen4SpeculativeWindow {
                    num_drafts: draft_k,
                    draft_tokens: draft_tokens.clone(),
                    mtp_step0_snap: step0_snap.expect("draft_k >= 1"),
                };
                let verify_out =
                    window.verify_target(model, &mut cache, last_tok, Some(trace.as_ref()))?;
                eval_and_record_experts(
                    &[&verify_out.logits, &verify_out.hc_hidden],
                    &verify_out.expert_indices,
                    trace,
                )?;

                let vocab = verify_out.logits.dim(2) as usize;
                let target_flat = verify_out.logits.squeeze_axis(0)?.to_vec_f32()?;

                // 5c. Exact greedy or lossless rejection sampling
                let mut accepted = 0usize;
                let mut emitted_round = Vec::with_capacity(draft_k + 1);
                let mut correction_tok: Option<u32> = None;

                for i in 0..draft_k {
                    let mut t_logits = target_flat[i * vocab..(i + 1) * vocab].to_vec();
                    apply_repetition_penalty(
                        &mut t_logits,
                        &generated_ids,
                        req.sampling.repetition_penalty,
                    );
                    let d_tok = draft_tokens[i];
                    if req.sampling.temperature <= 0.0 {
                        let target_tok = argmax_slice(&t_logits);
                        if d_tok == target_tok {
                            emitted_round.push(d_tok);
                            accepted += 1;
                        } else {
                            correction_tok = Some(target_tok);
                            break;
                        }
                    } else {
                        let p = logits_to_probs(
                            &t_logits,
                            req.sampling.temperature,
                            req.sampling.top_p,
                            req.sampling.top_k,
                        );
                        let q = &draft_probs[i];
                        let p_d = p[d_tok as usize] as f64;
                        let q_d = q[d_tok as usize] as f64;
                        let accept_prob = if q_d <= 0.0 {
                            if p_d > 0.0 { 1.0 } else { 0.0 }
                        } else {
                            (p_d / q_d).min(1.0)
                        };
                        if rng.next_f64() < accept_prob {
                            emitted_round.push(d_tok);
                            accepted += 1;
                        } else {
                            let mut residual: Vec<f32> = p
                                .iter()
                                .zip(q.iter())
                                .map(|(&pi, &qi)| (pi - qi).max(0.0))
                                .collect();
                            let r_sum: f32 = residual.iter().sum();
                            let corr = if r_sum > 0.0 {
                                for r in &mut residual {
                                    *r /= r_sum;
                                }
                                sample_categorical(&residual, &mut rng)
                            } else {
                                sample_categorical(&p, &mut rng)
                            };
                            correction_tok = Some(corr);
                            break;
                        }
                    }
                }

                let final_tok = match correction_tok {
                    Some(tok) => tok,
                    None => {
                        let mut bonus_logits =
                            target_flat[draft_k * vocab..(draft_k + 1) * vocab].to_vec();
                        sample_from_logits(&mut bonus_logits, &generated_ids, &req.sampling, &mut rng)
                    }
                };
                emitted_round.push(final_tok);

                mtp_drafted += draft_k as u64;
                mtp_accepted += accepted as u64;

                // 5d. Roll back ALL 5 state groups + single-batch MTP target-hidden replay
                let (next_hc, replay_topk) = window.rollback_and_resync(
                    model,
                    &mut cache,
                    mtp,
                    mc,
                    &verify_out,
                    accepted,
                    Some(trace.as_ref()),
                )?;
                if let (Some(nid), Some(tk)) = (model.graph_ids.mtp, replay_topk) {
                    eval_and_record_experts(&[&next_hc], &[(nid, tk)], trace)?;
                }

                last_tok = final_tok;
                last_hc = next_hc;

                let mut hit_stop = false;
                for tok in emitted_round {
                    if let Some(reason) = emit_token(
                        tok,
                        &mut generated_ids,
                        &mut utf8_decoder,
                        &mut resp_parser,
                        &mut emitted_text,
                    ) {
                        finish_reason = reason;
                        hit_stop = true;
                        break;
                    }
                    if generated_ids.len() >= req.sampling.max_tokens {
                        hit_stop = true;
                        break;
                    }
                }
                if hit_stop {
                    break;
                }
            }
        } else {
            // Standard `async_eval`-pipelined autoregressive decode loop
            let mut next_out =
                model.forward_tokens(&[last_tok], &mut cache, false, Some(trace.as_ref()))?;
            let mut async_refs: Vec<&MlxArray> = vec![&next_out.logits];
            if trace.expert_tracing_enabled() {
                for (_, tk) in &next_out.expert_indices {
                    async_refs.push(tk);
                }
            }
            async_eval(&async_refs)?;

            while generated_ids.len() < req.sampling.max_tokens {
                if engine.base_state.is_cancelled() || tx.is_closed() {
                    finish_reason = "cancelled".to_string();
                    break;
                }
                eval_and_record_experts(&[&next_out.logits], &next_out.expert_indices, trace)?;
                let mut logits = next_out
                    .logits
                    .squeeze_axis(0)?
                    .squeeze_axis(0)?
                    .to_vec_f32()?;
                let tok = sample_from_logits(&mut logits, &generated_ids, &req.sampling, &mut rng);

                if let Some(reason) = emit_token(
                    tok,
                    &mut generated_ids,
                    &mut utf8_decoder,
                    &mut resp_parser,
                    &mut emitted_text,
                ) {
                    finish_reason = reason;
                    break;
                }
                if generated_ids.len() >= req.sampling.max_tokens {
                    break;
                }

                // Overlap GPU scheduling of next step with HTTP SSE streaming of current token
                next_out = model.forward_tokens(&[tok], &mut cache, false, Some(trace.as_ref()))?;
                let mut async_refs: Vec<&MlxArray> = vec![&next_out.logits];
                if trace.expert_tracing_enabled() {
                    for (_, tk) in &next_out.expert_indices {
                        async_refs.push(tk);
                    }
                }
                async_eval(&async_refs)?;
            }
        }
    }

    // Flush remaining UTF-8 / parser buffers
    let tail_text = utf8_decoder.finish();
    if !tail_text.is_empty() {
        let delta = resp_parser.push(&tail_text);
        if !delta.reasoning_delta.is_empty()
            || !delta.content_delta.is_empty()
            || !delta.tool_calls.is_empty()
        {
            let _ = tx.send(GenerationEvent::Delta(delta));
        }
    }
    let final_delta = resp_parser.finish();
    if !final_delta.reasoning_delta.is_empty()
        || !final_delta.content_delta.is_empty()
        || !final_delta.tool_calls.is_empty()
    {
        let _ = tx.send(GenerationEvent::Delta(final_delta));
    }

    let decode_elapsed = t_decode_start.elapsed().as_secs_f64();
    let completion_tokens = generated_ids.len();
    let decode_tok_s = if decode_elapsed > 1e-6 && completion_tokens > 0 {
        (completion_tokens as f64) / decode_elapsed
    } else {
        0.0
    };

    // Update cumulative stats in `WorkerServerState` for `GET /api/stats`
    let (cum_mtp_rate, prefix_hit_rate) = {
        let mut tel = engine.telemetry.lock();
        tel.total_mtp_drafted = tel.total_mtp_drafted.saturating_add(mtp_drafted);
        tel.total_mtp_accepted = tel.total_mtp_accepted.saturating_add(mtp_accepted);
        let mtp_rate = if tel.total_mtp_drafted > 0 {
            Some((tel.total_mtp_accepted as f64) / (tel.total_mtp_drafted as f64))
        } else {
            None
        };
        let p_stats = engine.prefix_pool.lock().stats();
        let hit_rate = if p_stats.total_prompt_tokens > 0 {
            Some(p_stats.hit_rate())
        } else {
            None
        };
        (mtp_rate, hit_rate)
    };

    engine.base_state.update_stats(|s: &mut EngineStats| {
        s.requests_completed = s.requests_completed.saturating_add(1);
        s.decode_tok_s = Some(decode_tok_s);
        s.prefill_tok_s = Some(prefill_tok_s);
        s.ttft_ms = Some(ttft_ms);
        s.prompt_tokens = s.prompt_tokens.saturating_add(prompt_len as u64);
        s.completion_tokens = s.completion_tokens.saturating_add(completion_tokens as u64);
        s.total_tokens = s.prompt_tokens.saturating_add(s.completion_tokens);
        s.mtp_acceptance_rate = cum_mtp_rate;
        s.prefix_cache_hit_rate = prefix_hit_rate;
        if let Some(r) = cum_mtp_rate {
            s.extra.insert("mtp_accept_rate".into(), json!(r));
        }
        if let Some(r) = prefix_hit_rate {
            s.extra.insert("prefix_hit_rate".into(), json!(r));
        }
    });

    let _ = tx.send(GenerationEvent::Finished(GenerationSummary {
        finish_reason,
        prompt_tokens: prompt_len,
        cached_tokens,
        completion_tokens,
        prefill_tok_s,
        decode_tok_s,
        ttft_ms,
        mtp_drafted,
        mtp_accepted,
    }));

    Ok(())
}

/// Replaces `<|image_pad|>` rows in `text_embeds` (`[1, L, H]`) with `visual_embeds` (`[N_vis, H]`).
fn splice_visual_embeddings(
    text_embeds: &MlxArray,
    input_ids: &[u32],
    image_token_id: u32,
    visual_embeds: &MlxArray,
) -> Result<MlxArray, MlxError> {
    let seq_len = input_ids.len();
    let hidden = text_embeds.dim(2);
    let n_vis = visual_embeds.dim(0) as usize;
    let pad_positions: Vec<usize> = input_ids
        .iter()
        .enumerate()
        .filter_map(|(i, &id)| (id == image_token_id).then_some(i))
        .collect();
    if pad_positions.len() != n_vis {
        return Err(MlxError::ShapeMismatch(format!(
            "image_pad token count ({}) != visual_embeds rows ({n_vis})",
            pad_positions.len()
        )));
    }
    if n_vis == 0 {
        return Ok(text_embeds.clone());
    }

    // Build contiguous segments of text and visual embeddings and concatenate along axis 1.
    let mut segments: Vec<MlxArray> = Vec::new();
    let mut text_cursor = 0usize;
    let mut vis_cursor = 0usize;

    let mut i = 0usize;
    while i < pad_positions.len() {
        let run_start = pad_positions[i];
        let mut run_len = 1usize;
        while i + run_len < pad_positions.len() && pad_positions[i + run_len] == run_start + run_len
        {
            run_len += 1;
        }
        if run_start > text_cursor {
            segments.push(text_embeds.slice_axis(1, text_cursor as i32, run_start as i32)?);
        }
        let vis_slice = visual_embeds
            .slice_axis(0, vis_cursor as i32, (vis_cursor + run_len) as i32)?
            .reshape(&[1, run_len as i32, hidden])?;
        segments.push(vis_slice);
        text_cursor = run_start + run_len;
        vis_cursor += run_len;
        i += run_len;
    }
    if text_cursor < seq_len {
        segments.push(text_embeds.slice_axis(1, text_cursor as i32, seq_len as i32)?);
    }

    let refs: Vec<&MlxArray> = segments.iter().collect();
    ops::concatenate(&refs, 1)
}
