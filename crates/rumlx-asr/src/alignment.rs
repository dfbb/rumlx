//! Optional word-level alignment heads (L8 CTC Word Timestamp Head + L24 Dilated Conv1D
//! `[1, 2, 4, 8]` Word Boundary Head) and pure-Rust Viterbi CTC + boundary DP aligner.
//!
//! Aligned with `3rd/mlx-audio/mlx_audio/stt/models/cohere_asr_v2/{cohere_asr_v2.py,alignment.py}`.

use std::collections::{HashMap, HashSet};

use rumlx_core::TraceRegistry;
use rumlx_mlx::{Dtype, Linear, MaybeQuantizedLinear, MlxArray, SafetensorsLoader, eval, ops};
use serde::{Deserialize, Serialize};
use tokenizers::normalizers::NFKC;
use tokenizers::{NormalizedString, Normalizer, Tokenizer};

use crate::config::{AlignmentHeadConfig, AsrError, AsrGraphNodes, EncoderConfig, ProcessorSettings};
use crate::conformer::{Conv1dLayer, PointwiseConv1d, collect_linear_eval_arrays};

const SPM_WORD_START: char = '\u{2581}'; // '▁'
const CTC_UNKNOWN_PIECE: &str = "<unk>";

/// Word-level timestamp entry returned in verbose/word-granular ASR outputs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WordTimestamp {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

/// GroupNorm with `num_groups = 1` over NLC `[B, T, C]` Float32 tensors
/// (matches `mlx.nn.GroupNorm(1, d, eps=1e-5, pytorch_compatible=True)`).
#[derive(Debug, Clone)]
struct GroupNorm1Group {
    weight: MlxArray,
    bias: MlxArray,
    eps: f32,
}

impl GroupNorm1Group {
    fn load(loader: &SafetensorsLoader, prefix: &str, eps: f32) -> Result<Self, AsrError> {
        let weight = loader
            .load_tensor(&format!("{prefix}.weight"))?
            .astype(Dtype::Float32)?;
        let bias = loader
            .load_tensor(&format!("{prefix}.bias"))?
            .astype(Dtype::Float32)?;
        Ok(Self { weight, bias, eps })
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.weight);
        out.push(&self.bias);
    }

    fn forward(&self, x: &MlxArray) -> Result<MlxArray, AsrError> {
        let xf = if x.dtype() == Dtype::Float32 {
            x.clone()
        } else {
            x.astype(Dtype::Float32)?
        };
        let mean = ops::mean_axes(&xf, &[1, 2], true)?;
        let diff = xf.sub(&mean)?;
        let var = ops::mean_axes(&diff.square()?, &[1, 2], true)?;
        let inv_std = var.add(&MlxArray::from_f32(self.eps))?.rsqrt()?;
        let normed = diff.mul(&inv_std)?;
        Ok(normed.mul(&self.weight)?.add(&self.bias)?)
    }
}

/// Dilated residual Conv1D block inside `WordBoundaryHead` (`dilations = [1, 2, 4, 8]`).
#[derive(Debug, Clone)]
struct BoundaryBlock {
    norm: GroupNorm1Group,
    conv: Conv1dLayer,
    pointwise_conv: PointwiseConv1d,
}

impl BoundaryBlock {
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        d: i32,
        k: i32,
        dilation: i32,
    ) -> Result<Self, AsrError> {
        let norm = GroupNorm1Group::load(loader, &format!("{prefix}.norm"), 1e-5)?;
        let mut conv = Conv1dLayer::load(
            loader,
            &format!("{prefix}.conv"),
            d,
            k,
            d,
            1,
            dilation * (k / 2),
            dilation,
            1,
        )?;
        conv.weight = conv.weight.astype(Dtype::Float32)?;
        if let Some(b) = conv.bias.take() {
            conv.bias = Some(b.astype(Dtype::Float32)?);
        }
        let pointwise_conv =
            PointwiseConv1d::load_f32(loader, &format!("{prefix}.pointwise_conv"), d, d)?;
        Ok(Self {
            norm,
            conv,
            pointwise_conv,
        })
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.norm.collect_eval_arrays(out);
        self.conv.collect_eval_arrays(out);
        self.pointwise_conv.collect_eval_arrays(out);
    }

    fn forward(&self, x: &MlxArray) -> Result<MlxArray, AsrError> {
        let h = self.norm.forward(x)?;
        let h = self.conv.forward(&h)?;
        let h = ops::gelu(&h)?;
        let h = self.pointwise_conv.forward(&h)?;
        Ok(x.add(&h)?)
    }
}

/// L8 CTC Word Timestamp projection head (`F32 [vocab_size, hidden_size]`).
///
/// Supports both full-vocabulary projection (`forward`) and sparse unique-label subset
/// projection (`forward_subset`), reducing compute and GPU→CPU transfer by ~150×
/// (~100 active classes ≈ 175 KiB vs 14,965 classes ≈ 26.2 MiB).
#[derive(Debug, Clone)]
pub struct WordTimestampHead {
    pub layer_idx: usize,
    pub vocab_size: usize,
    /// Row-major F32 projection matrix `[vocab_size, hidden_size]`.
    weight_2d: MlxArray,
    /// Pre-transposed `[hidden_size, vocab_size]` view for full-vocab projection.
    weight_t: MlxArray,
    /// Optional F32 bias `[vocab_size]`.
    bias: Option<MlxArray>,
}

impl WordTimestampHead {
    pub fn from_weights(
        layer_idx: usize,
        weight_2d: MlxArray,
        bias: Option<MlxArray>,
    ) -> Result<Self, AsrError> {
        let shape = weight_2d.shape();
        if shape.len() != 2 {
            return Err(AsrError::Config(format!(
                "WordTimestampHead weight_2d expected 2D [vocab, hidden], got {shape:?}"
            )));
        }
        let vocab_size = shape[0] as usize;
        let weight_2d = if weight_2d.dtype() == Dtype::Float32 {
            weight_2d.contiguous()?
        } else {
            weight_2d.astype(Dtype::Float32)?.contiguous()?
        };
        let weight_t = weight_2d.transpose()?;
        let bias = match bias {
            Some(b) => Some(if b.dtype() == Dtype::Float32 {
                b
            } else {
                b.astype(Dtype::Float32)?
            }),
            None => None,
        };
        let head = Self {
            layer_idx,
            vocab_size,
            weight_2d,
            weight_t,
            bias,
        };
        head.eval_weights()?;
        Ok(head)
    }

    pub fn new_synthetic(
        layer_idx: usize,
        vocab_size: usize,
        hidden_size: usize,
        has_bias: bool,
    ) -> Result<Self, AsrError> {
        let scale = (1.0 / (hidden_size.max(1) as f32)).sqrt();
        let weight_2d = ops::random_normal(
            &[vocab_size as i32, hidden_size as i32],
            Dtype::Float32,
            0.0,
            scale,
            None,
        )?;
        let bias = if has_bias {
            Some(ops::random_normal(
                &[vocab_size as i32],
                Dtype::Float32,
                0.0,
                0.05,
                None,
            )?)
        } else {
            None
        };
        Self::from_weights(layer_idx, weight_2d, bias)
    }

    pub fn load(
        loader: &SafetensorsLoader,
        enc_cfg: &EncoderConfig,
        align_cfg: &AlignmentHeadConfig,
    ) -> Result<Self, AsrError> {
        let layer_idx = align_cfg.word_timestamp_layer.ok_or_else(|| {
            AsrError::Config("missing word_timestamp_layer in alignment_head_config".into())
        })?;
        let vocab_size = align_cfg.vocab_size.ok_or_else(|| {
            AsrError::Config("missing vocab_size in alignment_head_config".into())
        })?;
        let conv = Conv1dLayer::load(
            loader,
            &format!("word_timestamp_head.{layer_idx}"),
            vocab_size as i32,
            1,
            enc_cfg.hidden_size as i32,
            1,
            0,
            1,
            1,
        )?;
        let weight_2d = conv.weight.squeeze_axis(1)?.astype(Dtype::Float32)?;
        let bias = match conv.bias {
            Some(b) => Some(b.astype(Dtype::Float32)?),
            None => None,
        };
        Self::from_weights(layer_idx, weight_2d, bias)
    }

    pub fn eval_weights(&self) -> Result<(), AsrError> {
        let mut to_eval: Vec<&MlxArray> = vec![&self.weight_2d, &self.weight_t];
        if let Some(b) = &self.bias {
            to_eval.push(b);
        }
        eval(&to_eval)?;
        Ok(())
    }

    /// Computes full `[B, T_enc, vocab_size]` Float32 CTC logits from encoder layer `layer_idx`
    /// states via `addmm` / `matmul`.
    pub fn forward(&self, enc_state: &MlxArray) -> Result<MlxArray, AsrError> {
        let xf = if enc_state.dtype() == Dtype::Float32 {
            enc_state.clone()
        } else {
            enc_state.astype(Dtype::Float32)?
        };
        match &self.bias {
            Some(b) => Ok(ops::addmm(b, &xf, &self.weight_t, 1.0, 1.0)?),
            None => Ok(xf.matmul(&self.weight_t)?),
        }
    }

    /// Computes sparse `[B, T_enc, class_indices.len()]` Float32 CTC logits exclusively for
    /// `class_indices` (`unique_labels + blank`) by gathering rows on GPU via `take_axis`
    /// before `addmm` / `matmul`.
    pub fn forward_subset(
        &self,
        enc_state: &MlxArray,
        class_indices: &[i32],
    ) -> Result<MlxArray, AsrError> {
        if class_indices.is_empty() {
            return Err(AsrError::InvalidArg(
                "WordTimestampHead::forward_subset requires non-empty class_indices".into(),
            ));
        }
        for &idx in class_indices {
            if idx < 0 || (idx as usize) >= self.vocab_size {
                return Err(AsrError::InvalidArg(format!(
                    "WordTimestampHead::forward_subset class index {idx} out of range (vocab_size={})",
                    self.vocab_size
                )));
            }
        }
        let xf = if enc_state.dtype() == Dtype::Float32 {
            enc_state.clone()
        } else {
            enc_state.astype(Dtype::Float32)?
        };
        let idx_arr = MlxArray::from_slice_i32(class_indices, &[class_indices.len() as i32])?;
        let w_sub = ops::take_axis(&self.weight_2d, &idx_arr, 0)?; // [K, hidden_size]
        let wt_sub = w_sub.transpose()?; // [hidden_size, K]
        match &self.bias {
            Some(b) => {
                let b_sub = ops::take_axis(b, &idx_arr, 0)?; // [K]
                Ok(ops::addmm(&b_sub, &xf, &wt_sub, 1.0, 1.0)?)
            }
            None => Ok(xf.matmul(&wt_sub)?),
        }
    }
}

/// L24 Dilated Conv1D (`[1, 2, 4, 8]`) Word Boundary head (`F32`).
#[derive(Debug, Clone)]
pub struct WordBoundaryHead {
    pub layer_idx: usize,
    hidden_size: i32,
    encoder_projection: MaybeQuantizedLinear,
    subframe_embeddings: MlxArray,
    mel_projection: Conv1dLayer,
    blocks: Vec<BoundaryBlock>,
    classifier: PointwiseConv1d,
}

impl WordBoundaryHead {
    pub fn load(
        loader: &SafetensorsLoader,
        enc_cfg: &EncoderConfig,
        align_cfg: &AlignmentHeadConfig,
    ) -> Result<Self, AsrError> {
        let layer_idx = align_cfg.word_boundary_layer.ok_or_else(|| {
            AsrError::Config("missing word_boundary_layer in alignment_head_config".into())
        })?;
        let d = align_cfg.hidden_size as i32;
        let k = align_cfg.kernel_size as i32;

        let encoder_projection = match loader.load_linear("word_boundary_head.encoder_projection")? {
            MaybeQuantizedLinear::Dense(l) => {
                let w = if l.weight.dtype() == Dtype::Float32 {
                    l.weight
                } else {
                    l.weight.astype(Dtype::Float32)?
                };
                let b = match l.bias {
                    Some(bias) => Some(if bias.dtype() == Dtype::Float32 {
                        bias
                    } else {
                        bias.astype(Dtype::Float32)?
                    }),
                    None => None,
                };
                MaybeQuantizedLinear::Dense(Linear::from_weights(w, b))
            }
            q => q,
        };
        let subframe_embeddings = loader
            .load_tensor("word_boundary_head.subframe_embeddings")?
            .astype(Dtype::Float32)?;
        let mut mel_projection = Conv1dLayer::load(
            loader,
            "word_boundary_head.mel_projection",
            d,
            5,
            enc_cfg.num_mel_bins as i32,
            1,
            2,
            1,
            1,
        )?;
        mel_projection.weight = mel_projection.weight.astype(Dtype::Float32)?;
        if let Some(b) = mel_projection.bias.take() {
            mel_projection.bias = Some(b.astype(Dtype::Float32)?);
        }

        let mut blocks = Vec::with_capacity(align_cfg.word_boundary_dilations.len());
        for (i, &rate) in align_cfg.word_boundary_dilations.iter().enumerate() {
            blocks.push(BoundaryBlock::load(
                loader,
                &format!("word_boundary_head.blocks.{i}"),
                d,
                k,
                rate as i32,
            )?);
        }

        let classifier = PointwiseConv1d::load_f32(loader, "word_boundary_head.classifier", 2, d)?;

        let head = Self {
            layer_idx,
            hidden_size: d,
            encoder_projection,
            subframe_embeddings,
            mel_projection,
            blocks,
            classifier,
        };
        head.eval_weights()?;
        Ok(head)
    }

    pub fn eval_weights(&self) -> Result<(), AsrError> {
        let mut to_eval = Vec::new();
        collect_linear_eval_arrays(&self.encoder_projection, &mut to_eval);
        to_eval.push(&self.subframe_embeddings);
        self.mel_projection.collect_eval_arrays(&mut to_eval);
        for block in &self.blocks {
            block.collect_eval_arrays(&mut to_eval);
        }
        self.classifier.collect_eval_arrays(&mut to_eval);
        if !to_eval.is_empty() {
            eval(&to_eval)?;
        }
        Ok(())
    }

    /// Computes `[B, mel_len, 2]` Float32 word start/end boundary logits from L24 encoder states
    /// (`[B, ceil(mel_len / 8), 1280]`) and original `[B, mel_len, 128]` Float32 Mel features.
    pub fn forward(
        &self,
        enc_state: &MlxArray,
        mel_features: &MlxArray,
    ) -> Result<MlxArray, AsrError> {
        let enc_f32 = enc_state.astype(Dtype::Float32)?;
        let mel_f32 = mel_features.astype(Dtype::Float32)?;
        let b = enc_f32.dim(0);
        let mel_len = mel_f32.dim(1);

        let enc_proj = self.encoder_projection.forward(&enc_f32)?;
        let mut x = enc_proj.expand_dims(2)?.add(&self.subframe_embeddings)?;
        x = x.reshape(&[b, -1, self.hidden_size])?;

        if x.dim(1) < mel_len {
            let pad_right = mel_len - x.dim(1);
            x = ops::pad(
                &x,
                &[1],
                &[0],
                &[pad_right],
                &MlxArray::from_f32(0.0),
                "constant",
            )?;
        }
        x = x.slice_axis(1, 0, mel_len)?;
        x = x.add(&self.mel_projection.forward(&mel_f32)?)?;

        for block in &self.blocks {
            x = block.forward(&x)?;
        }
        self.classifier.forward(&x)
    }
}

/// Combined neural alignment heads (`L8 CTC` + `L24 Dilated Boundary`).
#[derive(Debug, Clone)]
pub struct AlignmentHeads {
    pub timestamp_head: WordTimestampHead,
    pub boundary_head: WordBoundaryHead,
}

impl AlignmentHeads {
    pub fn load_opt(
        loader: &SafetensorsLoader,
        enc_cfg: &EncoderConfig,
        align_cfg: Option<&AlignmentHeadConfig>,
    ) -> Result<Option<Self>, AsrError> {
        let Some(cfg) = align_cfg else {
            return Ok(None);
        };
        let (Some(ts_layer), Some(_bd_layer)) =
            (cfg.word_timestamp_layer, cfg.word_boundary_layer)
        else {
            return Ok(None);
        };
        if !loader.contains(&format!("word_timestamp_head.{ts_layer}.weight"))
            || !loader.contains("word_boundary_head.classifier.weight")
        {
            return Ok(None);
        }
        let timestamp_head = WordTimestampHead::load(loader, enc_cfg, cfg)?;
        let boundary_head = WordBoundaryHead::load(loader, enc_cfg, cfg)?;
        Ok(Some(Self {
            timestamp_head,
            boundary_head,
        }))
    }

    pub fn capture_layers(&self) -> [usize; 2] {
        [self.timestamp_head.layer_idx, self.boundary_head.layer_idx]
    }

    /// Runs both L8 CTC and L24 Word Boundary heads for a single audio chunk.
    pub fn forward_chunk(
        &self,
        captured: &HashMap<usize, MlxArray>,
        mel_features_f32: &MlxArray,
        mel_length: usize,
        trace: Option<(&TraceRegistry, &AsrGraphNodes)>,
    ) -> Result<(MlxArray, MlxArray), AsrError> {
        let ts_state = captured.get(&self.timestamp_head.layer_idx).ok_or_else(|| {
            AsrError::Config(format!(
                "missing captured encoder state at L{}",
                self.timestamp_head.layer_idx
            ))
        })?;
        let bd_state = captured.get(&self.boundary_head.layer_idx).ok_or_else(|| {
            AsrError::Config(format!(
                "missing captured encoder state at L{}",
                self.boundary_head.layer_idx
            ))
        })?;

        if let Some((reg, nodes)) = trace {
            if let Some(id) = nodes.word_timestamp_head {
                reg.inc_node(id);
            }
            if let Some(id) = nodes.word_boundary_head {
                reg.inc_node(id);
            }
        }

        let sub_len = mel_length.div_ceil(8) as i32;
        let ts_sliced = ts_state.slice_axis(1, 0, sub_len.min(ts_state.dim(1)))?;
        let bd_sliced = bd_state.slice_axis(1, 0, sub_len.min(bd_state.dim(1)))?;
        let mel_sliced =
            mel_features_f32.slice_axis(1, 0, (mel_length as i32).min(mel_features_f32.dim(1)))?;

        let ctc_logits = self.timestamp_head.forward(&ts_sliced)?;
        let boundary_logits = self.boundary_head.forward(&bd_sliced, &mel_sliced)?;
        Ok((ctc_logits, boundary_logits))
    }

    /// Runs sparse L8 CTC (`class_indices` = `unique_labels + blank`, ~150× less compute &
    /// host copy) and L24 Word Boundary heads for a single audio chunk.
    pub fn forward_chunk_sparse(
        &self,
        captured: &HashMap<usize, MlxArray>,
        mel_features_f32: &MlxArray,
        mel_length: usize,
        class_indices: &[i32],
        trace: Option<(&TraceRegistry, &AsrGraphNodes)>,
    ) -> Result<(MlxArray, MlxArray), AsrError> {
        let ts_state = captured.get(&self.timestamp_head.layer_idx).ok_or_else(|| {
            AsrError::Config(format!(
                "missing captured encoder state at L{}",
                self.timestamp_head.layer_idx
            ))
        })?;
        let bd_state = captured.get(&self.boundary_head.layer_idx).ok_or_else(|| {
            AsrError::Config(format!(
                "missing captured encoder state at L{}",
                self.boundary_head.layer_idx
            ))
        })?;

        if let Some((reg, nodes)) = trace {
            if let Some(id) = nodes.word_timestamp_head {
                reg.inc_node(id);
            }
            if let Some(id) = nodes.word_boundary_head {
                reg.inc_node(id);
            }
        }

        let sub_len = mel_length.div_ceil(8) as i32;
        let ts_sliced = ts_state.slice_axis(1, 0, sub_len.min(ts_state.dim(1)))?;
        let bd_sliced = bd_state.slice_axis(1, 0, sub_len.min(bd_state.dim(1)))?;
        let mel_sliced =
            mel_features_f32.slice_axis(1, 0, (mel_length as i32).min(mel_features_f32.dim(1)))?;

        let ctc_logits = self.timestamp_head.forward_subset(&ts_sliced, class_indices)?;
        let boundary_logits = self.boundary_head.forward(&bd_sliced, &mel_sliced)?;
        Ok((ctc_logits, boundary_logits))
    }
}

/// CPU-prepared sparse alignment plan mapping a transcript's words into compact unique CTC
/// class indices (`0..U-1`) plus `blank` (`U`), ready for GPU `take_axis` sparse projection.
#[derive(Debug, Clone)]
pub struct PreparedAlignmentPlan {
    /// Original word texts paired with their compact label IDs in `0..unique_class_indices.len()-1`.
    pub row_words: Vec<(String, Vec<usize>)>,
    /// Flattened compact label sequence fed directly into [`ctc_spans`].
    pub flat_compact_labels: Vec<usize>,
    /// Original CTC vocabulary IDs (`[unique_label_0, ..., unique_label_{U-1}, blank]`).
    pub unique_class_indices: Vec<i32>,
    /// Expected full vocabulary size (`ctc_vocab.len() + 1`, e.g. `14_965`).
    pub expected_full_classes: usize,
}

impl PreparedAlignmentPlan {
    /// Compact index of the CTC blank class inside `unique_class_indices`.
    pub fn compact_blank(&self) -> usize {
        self.unique_class_indices.len().saturating_sub(1)
    }

    /// Number of compact classes projected on GPU (`unique_labels.len() + 1`).
    pub fn compact_num_classes(&self) -> usize {
        self.unique_class_indices.len()
    }
}

/// Pure-Rust word aligner constructing the normalized CTC vocabulary from `tokenizer.json`
/// and running Viterbi CTC alignment + word-boundary dynamic programming.
pub struct WordAligner {
    ctc_vocab: HashMap<String, usize>,
}

impl WordAligner {
    /// Builds the normalized CTC vocabulary from the model's `Tokenizer`.
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Result<Self, AsrError> {
        let json_str = tokenizer
            .to_string(false)
            .map_err(|e| AsrError::Tokenizer(format!("failed to serialize tokenizer: {e}")))?;
        let parsed: serde_json::Value = serde_json::from_str(&json_str)?;

        let mut special: HashSet<String> = HashSet::new();
        if let Some(added) = parsed.get("added_tokens").and_then(|v| v.as_array()) {
            for entry in added {
                if entry.get("special").and_then(|v| v.as_bool()) == Some(true)
                    && let Some(content) = entry.get("content").and_then(|v| v.as_str())
                {
                    special.insert(content.to_string());
                }
            }
        }

        let mut ctc_vocab = HashMap::new();
        ctc_vocab.insert(CTC_UNKNOWN_PIECE.to_string(), 0usize);

        let vocab_size = tokenizer.get_vocab_size(true);
        for id in 0..vocab_size {
            if let Some(piece) = tokenizer.id_to_token(id as u32)
                && !special.contains(&piece)
            {
                let normalized = normalize_ctc_piece(&piece);
                if !normalized.is_empty() && !ctc_vocab.contains_key(&normalized) {
                    let next_id = ctc_vocab.len();
                    ctc_vocab.insert(normalized, next_id);
                }
            }
        }

        Ok(Self { ctc_vocab })
    }

    pub fn ctc_vocab_len(&self) -> usize {
        self.ctc_vocab.len()
    }

    /// Constructs a [`WordAligner`] directly from an explicit CTC vocabulary map (for tests).
    pub fn from_ctc_vocab(ctc_vocab: HashMap<String, usize>) -> Self {
        Self { ctc_vocab }
    }

    /// Prepares the CPU word-to-unique-CTC-label mapping BEFORE running the GPU L8 CTC head,
    /// enabling ~150× sparse projection over only `unique_labels + blank`.
    pub fn prepare_plan(
        &self,
        tokenizer: &Tokenizer,
        text: &str,
        language: &str,
    ) -> Result<Option<PreparedAlignmentPlan>, AsrError> {
        if text.trim().is_empty() {
            return Ok(None);
        }

        let encoding = tokenizer
            .encode(text, false)
            .map_err(|e| AsrError::Tokenizer(format!("align encode failed: {e}")))?;
        let pieces: Vec<String> = encoding.get_tokens().to_vec();
        let groups = group_word_pieces(&pieces, language);

        let mut unique_class_indices: Vec<i32> = Vec::new();
        let mut orig_to_compact: HashMap<usize, usize> = HashMap::new();
        let mut row_words: Vec<(String, Vec<usize>)> = Vec::new();
        let mut flat_compact_labels: Vec<usize> = Vec::new();

        for group in groups {
            let ids: Vec<u32> = group
                .iter()
                .filter_map(|p| tokenizer.token_to_id(p))
                .collect();
            let word = tokenizer
                .decode(&ids, false)
                .map_err(|e| AsrError::Tokenizer(format!("align decode failed: {e}")))?;
            let normalized = normalize_ctc_text(&word, true, Some(language));
            let mut compact_labels = Vec::new();
            if !normalized.is_empty() {
                let norm_enc = tokenizer
                    .encode(normalized.as_str(), false)
                    .map_err(|e| AsrError::Tokenizer(format!("align norm encode failed: {e}")))?;
                for piece in norm_enc.get_tokens() {
                    let key = if piece == CTC_UNKNOWN_PIECE {
                        CTC_UNKNOWN_PIECE.to_string()
                    } else {
                        normalize_ctc_piece(piece)
                    };
                    let orig_label = if let Some(&label_id) = self.ctc_vocab.get(&key) {
                        Some(label_id)
                    } else if !key.is_empty() {
                        // Fall back to `<unk>` instead of hard-failing on rare unseen Unicode glyphs.
                        Some(0)
                    } else {
                        None
                    };
                    if let Some(orig) = orig_label {
                        let compact = *orig_to_compact.entry(orig).or_insert_with(|| {
                            let idx = unique_class_indices.len();
                            unique_class_indices.push(orig as i32);
                            idx
                        });
                        compact_labels.push(compact);
                        flat_compact_labels.push(compact);
                    }
                }
            }
            if !compact_labels.is_empty() {
                row_words.push((word, compact_labels));
            }
        }

        if flat_compact_labels.is_empty() {
            return Ok(None);
        }

        let blank = self.ctc_vocab.len();
        unique_class_indices.push(blank as i32);
        Ok(Some(PreparedAlignmentPlan {
            row_words,
            flat_compact_labels,
            unique_class_indices,
            expected_full_classes: blank + 1,
        }))
    }

    /// Runs Viterbi CTC alignment + word-boundary DP using sparse GPU CTC logits
    /// (`[t_ctc, plan.compact_num_classes()]`) matching [`Self::prepare_plan`].
    #[allow(clippy::too_many_arguments)]
    pub fn align_with_plan(
        &self,
        plan: &PreparedAlignmentPlan,
        sparse_ctc_logits: &[f32],
        boundary_logits: &[f32],
        mel_length: usize,
        offset_secs: f64,
        settings: &ProcessorSettings,
    ) -> Result<Vec<WordTimestamp>, AsrError> {
        if plan.flat_compact_labels.is_empty() || mel_length == 0 {
            return Ok(Vec::new());
        }
        let compact_classes = plan.compact_num_classes();
        if compact_classes == 0 {
            return Ok(Vec::new());
        }
        self.align_core(
            &plan.row_words,
            &plan.flat_compact_labels,
            plan.compact_blank(),
            sparse_ctc_logits,
            compact_classes,
            boundary_logits,
            mel_length,
            offset_secs,
            settings,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn align_core(
        &self,
        row_words: &[(String, Vec<usize>)],
        flat_labels: &[usize],
        blank: usize,
        ctc_logits: &[f32],
        ctc_classes: usize,
        boundary_logits: &[f32],
        mel_length: usize,
        offset_secs: f64,
        settings: &ProcessorSettings,
    ) -> Result<Vec<WordTimestamp>, AsrError> {
        let max_ctc_frames = mel_length.div_ceil(8);
        let available_ctc_frames = (ctc_logits.len() / ctc_classes).min(max_ctc_frames);
        if available_ctc_frames == 0 {
            return Ok(Vec::new());
        }

        let adjacent_dups = flat_labels.windows(2).filter(|w| w[0] == w[1]).count();
        let required = flat_labels.len() + adjacent_dups;
        if required > 2 * available_ctc_frames {
            tracing::warn!(
                offset_secs,
                required,
                available_ctc_frames,
                "not enough CTC frames for word timestamps; skipping word alignment for segment"
            );
            return Ok(Vec::new());
        }

        let split = if required > available_ctc_frames { 2 } else { 1 };
        let step = 8 / split;

        let spans = match ctc_spans(
            &ctc_logits[..available_ctc_frames * ctc_classes],
            available_ctc_frames,
            ctc_classes,
            flat_labels,
            blank,
            split,
        ) {
            Some(s) => s,
            None => return Ok(Vec::new()),
        };

        let mut span_iter = spans.into_iter();
        let mut anchors: Vec<(f64, f64)> = Vec::with_capacity(row_words.len());
        for (_, word_labels) in row_words {
            let mut first = 0usize;
            let mut last = 0usize;
            for (idx, _) in word_labels.iter().enumerate() {
                if let Some((s, e)) = span_iter.next() {
                    if idx == 0 {
                        first = s;
                    }
                    last = e;
                }
            }
            anchors.push(((first * step) as f64, (last * step) as f64));
        }

        let bd_frames = (boundary_logits.len() / 2).min(mel_length);
        if bd_frames == 0 {
            return Ok(Vec::new());
        }

        let mut start_scores = Vec::with_capacity(bd_frames + 1);
        let mut end_scores = Vec::with_capacity(bd_frames + 1);
        for t in 0..bd_frames {
            start_scores.push(log_sigmoid(f64::from(boundary_logits[t * 2])));
            end_scores.push(log_sigmoid(f64::from(boundary_logits[t * 2 + 1])));
        }
        if let (Some(&ls), Some(&le)) = (start_scores.last(), end_scores.last()) {
            start_scores.push(ls);
            end_scores.push(le);
        }

        let boundaries = match place_word_boundaries(
            &start_scores,
            &end_scores,
            &anchors,
            settings.word_boundary_window_frames as f64,
            settings.word_boundary_penalty,
            settings.word_boundary_min_duration_frames,
        ) {
            Some(b) => b,
            None => {
                if anchors
                    .last()
                    .is_some_and(|&(s, _)| (s as usize) >= mel_length)
                {
                    return Ok(Vec::new());
                }
                anchors
                    .iter()
                    .map(|&(s, e)| (s as usize, (e as usize).min(mel_length)))
                    .collect()
            }
        };

        let mut out = Vec::with_capacity(row_words.len());
        for ((word, _), (start_f, end_f)) in row_words.iter().zip(boundaries) {
            let start = round3(offset_secs + (start_f as f64) * 0.01);
            let end = round3(offset_secs + (end_f as f64) * 0.01);
            out.push(WordTimestamp {
                word: word.clone(),
                start,
                end,
            });
        }
        Ok(out)
    }

    /// Aligns `text` against flat row-major full-vocab `ctc_logits` (`[t_ctc, ctc_classes]`)
    /// and `boundary_logits` (`[mel_len, 2]`), returning word timestamps offset by `offset_secs`.
    #[allow(clippy::too_many_arguments)]
    pub fn align(
        &self,
        tokenizer: &Tokenizer,
        text: &str,
        language: &str,
        ctc_logits: &[f32],
        ctc_classes: usize,
        boundary_logits: &[f32],
        mel_length: usize,
        offset_secs: f64,
        settings: &ProcessorSettings,
    ) -> Result<Vec<WordTimestamp>, AsrError> {
        if text.trim().is_empty() || mel_length == 0 {
            return Ok(Vec::new());
        }
        let Some(plan) = self.prepare_plan(tokenizer, text, language)? else {
            return Ok(Vec::new());
        };
        if ctc_classes != plan.expected_full_classes {
            return Err(AsrError::Config(format!(
                "CTC head vocab size ({ctc_classes}) does not match tokenizer CTC vocab + blank ({})",
                plan.expected_full_classes
            )));
        }

        let max_ctc_frames = mel_length.div_ceil(8);
        let available_ctc_frames = (ctc_logits.len() / ctc_classes).min(max_ctc_frames);
        if available_ctc_frames == 0 {
            return Ok(Vec::new());
        }

        // Gather only the active compact columns so full and sparse paths share identical DP.
        let compact_classes = plan.compact_num_classes();
        let mut sparse_logits = Vec::with_capacity(available_ctc_frames * compact_classes);
        for t in 0..available_ctc_frames {
            let row = &ctc_logits[t * ctc_classes..(t + 1) * ctc_classes];
            for &orig_idx in &plan.unique_class_indices {
                sparse_logits.push(row[orig_idx as usize]);
            }
        }
        self.align_with_plan(
            &plan,
            &sparse_logits,
            boundary_logits,
            mel_length,
            offset_secs,
            settings,
        )
    }
}

#[inline]
fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[inline]
fn log_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        -((-x).exp().ln_1p())
    } else {
        x - (x.exp().ln_1p())
    }
}

/// Viterbi CTC alignment scoring each logit frame over `split` sub-steps (`1` or `2`).
pub fn ctc_spans(
    logits: &[f32],
    num_frames: usize,
    num_classes: usize,
    labels: &[usize],
    blank: usize,
    split: usize,
) -> Option<Vec<(usize, usize)>> {
    if labels.is_empty() {
        return Some(Vec::new());
    }
    if num_frames == 0 || split == 0 {
        return None;
    }

    let states = 2 * labels.len() + 1;
    let mut targets = vec![blank; states];
    for (i, &label) in labels.iter().enumerate() {
        targets[2 * i + 1] = label;
    }

    let frames = num_frames * split;
    let mut prev = vec![f64::NEG_INFINITY; states];
    let mut next = vec![f64::NEG_INFINITY; states];
    prev[0] = f64::from(logits[blank]);
    prev[1] = f64::from(logits[labels[0]]);

    let mut back = vec![0u8; frames * states];
    let mut skip = vec![false; states];
    for s in 2..states {
        skip[s] = targets[s] != blank && targets[s] != targets[s - 2];
    }

    for frame in 1..frames {
        let logit_row = &logits[(frame / split) * num_classes..(frame / split + 1) * num_classes];
        let back_row = &mut back[frame * states..(frame + 1) * states];

        for s in 0..states {
            let mut best_val = prev[s];
            let mut best_step = 0u8;

            if s >= 1 && prev[s - 1] > best_val {
                best_val = prev[s - 1];
                best_step = 1;
            }
            if s >= 2 && skip[s] && prev[s - 2] > best_val {
                best_val = prev[s - 2];
                best_step = 2;
            }
            back_row[s] = best_step;
            next[s] = best_val + f64::from(logit_row[targets[s]]);
        }
        std::mem::swap(&mut prev, &mut next);
    }

    let mut state = if prev[states - 1] >= prev[states - 2] {
        states - 1
    } else {
        states - 2
    };
    if !prev[state].is_finite() {
        return None;
    }

    // Single-pass O(T) reverse traceback directly collecting (first, last+1) per odd label state
    // (replaces O(L * T) post-scan and avoids allocating a separate `path` buffer).
    let num_labels = labels.len();
    let mut first = vec![usize::MAX; num_labels];
    let mut last = vec![0usize; num_labels];
    for frame in (0..frames).rev() {
        if state % 2 == 1 {
            let idx = state / 2;
            if first[idx] == usize::MAX {
                last[idx] = frame;
            }
            first[idx] = frame;
        }
        state = state.saturating_sub(usize::from(back[frame * states + state]));
    }

    let mut spans = Vec::with_capacity(num_labels);
    for i in 0..num_labels {
        if first[i] == usize::MAX {
            return None;
        }
        spans.push((first[i], last[i] + 1));
    }
    Some(spans)
}

/// Dynamic program placing monotonic word `(start, end)` frame boundaries maximizing
/// `sum(boundary_scores) - penalty * |pos - anchor|` subject to `end_i - start_i >= min_duration`.
pub fn place_word_boundaries(
    start_scores: &[f64],
    end_scores: &[f64],
    anchors: &[(f64, f64)],
    window: f64,
    penalty: f64,
    min_duration: usize,
) -> Option<Vec<(usize, usize)>> {
    if anchors.is_empty() {
        return Some(Vec::new());
    }
    let num_positions = start_scores.len();
    if num_positions == 0 || end_scores.len() != num_positions {
        return None;
    }

    const UNREACHABLE: f64 = -1e18;
    let total_boundaries = 2 * anchors.len();
    let mut backpointers: Vec<Option<(usize, Vec<usize>)>> = Vec::with_capacity(total_boundaries);

    let mut prev_start = 0usize;
    let mut prev_values: Vec<f64> = Vec::new();
    let mut prev_best: Vec<f64> = Vec::new();
    let mut prev_best_idx: Vec<usize> = Vec::new();

    for boundary in 0..total_boundaries {
        let (a_start, a_end) = anchors[boundary / 2];
        let anchor = if boundary % 2 == 0 { a_start } else { a_end };
        let low = (anchor - window).floor().max(0.0) as usize;
        let high = (anchor + window)
            .ceil()
            .min((num_positions - 1) as f64) as usize;
        if low > high {
            return None;
        }
        let len = high - low + 1;
        let base_scores = if boundary % 2 == 0 {
            start_scores
        } else {
            end_scores
        };

        let mut values = vec![UNREACHABLE; len];
        if boundary == 0 {
            for (offset, slot) in values.iter_mut().enumerate() {
                let pos = low + offset;
                *slot = base_scores[pos] - penalty * ((pos as f64) - anchor).abs();
            }
            backpointers.push(None);
        } else {
            let gap = if boundary % 2 == 1 { min_duration } else { 0 };
            let prev_max_pos = prev_start + prev_values.len() - 1;
            let mut bp_indices = vec![0usize; len];

            for (offset, (slot, bp)) in values.iter_mut().zip(bp_indices.iter_mut()).enumerate() {
                let pos = low + offset;
                let score = base_scores[pos] - penalty * ((pos as f64) - anchor).abs();
                if pos >= gap {
                    let target_prev = (pos - gap).min(prev_max_pos);
                    if target_prev >= prev_start {
                        let rel = target_prev - prev_start;
                        let best = prev_best[rel];
                        if best > UNREACHABLE / 2.0 {
                            *slot = score + best;
                            *bp = prev_best_idx[rel];
                        }
                    }
                }
            }
            backpointers.push(Some((prev_start, bp_indices)));
        }

        let max_val = values
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if max_val < UNREACHABLE / 2.0 {
            return None;
        }

        // Running maximum and latest argmax index
        let mut best = Vec::with_capacity(len);
        let mut best_idx = Vec::with_capacity(len);
        let mut cur_best = f64::NEG_INFINITY;
        let mut cur_idx = 0usize;
        for (i, &v) in values.iter().enumerate() {
            if v >= cur_best {
                cur_best = v;
                cur_idx = i;
            }
            best.push(cur_best);
            best_idx.push(cur_idx);
        }

        prev_start = low;
        prev_values = values;
        prev_best = best;
        prev_best_idx = best_idx;
    }

    let mut best_last_offset = 0usize;
    let mut best_last_val = f64::NEG_INFINITY;
    for (i, &v) in prev_values.iter().enumerate() {
        if v > best_last_val {
            best_last_val = v;
            best_last_offset = i;
        }
    }

    let mut pos = prev_start + best_last_offset;
    let mut path = Vec::with_capacity(total_boundaries);
    path.push(pos);
    let mut window_start = prev_start;

    for boundary in (1..total_boundaries).rev() {
        let (start, indices) = backpointers[boundary].as_ref()?;
        pos = *start + indices[pos - window_start];
        window_start = *start;
        path.push(pos);
    }
    path.reverse();

    let mut out = Vec::with_capacity(anchors.len());
    for w in 0..anchors.len() {
        out.push((path[2 * w], path[2 * w + 1]));
    }
    Some(out)
}

fn is_no_space_lang(lang: Option<&str>) -> bool {
    matches!(lang, Some("ja" | "zh"))
}

fn is_byte_fallback_piece(piece: &str) -> bool {
    let bytes = piece.as_bytes();
    bytes.len() == 6
        && bytes[0] == b'<'
        && bytes[1] == b'0'
        && bytes[2] == b'x'
        && bytes[5] == b'>'
        && bytes[3].is_ascii_hexdigit()
        && bytes[4].is_ascii_hexdigit()
}

fn parse_byte_fallback_hex(piece: &str) -> Option<u8> {
    if !is_byte_fallback_piece(piece) {
        return None;
    }
    u8::from_str_radix(&piece[3..5], 16).ok()
}

fn group_word_pieces(pieces: &[String], language: &str) -> Vec<Vec<String>> {
    let no_space = is_no_space_lang(Some(language));
    let mut words: Vec<Vec<String>> = Vec::new();
    for piece in pieces {
        let continuation = if no_space {
            parse_byte_fallback_hex(piece).is_some_and(|b| (0x80..0xC0).contains(&b))
        } else {
            !piece.starts_with(SPM_WORD_START)
        };
        if !words.is_empty() && continuation {
            if let Some(last) = words.last_mut() {
                last.push(piece.clone());
            }
        } else {
            words.push(vec![piece.clone()]);
        }
    }
    words
}

fn nfkc_normalize(text: &str) -> String {
    let mut ns = NormalizedString::from(text);
    if NFKC.normalize(&mut ns).is_ok() {
        ns.get().to_string()
    } else {
        text.to_string()
    }
}

fn is_unicode_control_or_format(ch: char) -> bool {
    if ch.is_control() {
        return true;
    }
    let cp = ch as u32;
    matches!(
        cp,
        0x00AD
            | 0x061C
            | 0x180E
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x206F
            | 0xFEFF
            | 0xFFF9..=0xFFFB
    )
}

fn is_unicode_mark(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06ED
            | 0x0900..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x0E31
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0x302A..=0x302F
            | 0x3099..=0x309A
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
    )
}

fn push_casefolded(ch: char, out: &mut String) {
    match ch {
        'ß' | 'ẞ' => out.push_str("ss"),
        'ς' => out.push('σ'),
        'İ' => out.push_str("i\u{0307}"),
        _ => {
            for c in ch.to_lowercase() {
                out.push(c);
            }
        }
    }
}

/// Normalizes text for the word timestamp head's CTC vocabulary: NFKC, Unicode casefold,
/// strip control characters, punctuation and symbols (preserving decimal point between digits).
pub fn normalize_ctc_text(text: &str, keep_spaces: bool, language: Option<&str>) -> String {
    let keep_spaces = keep_spaces && !is_no_space_lang(language);
    let nfkc = nfkc_normalize(text);
    let chars_vec: Vec<char> = nfkc.chars().collect();
    let mut out = String::with_capacity(nfkc.len());
    let mut last_was_space = false;

    for (index, &ch) in chars_vec.iter().enumerate() {
        if ch.is_whitespace() {
            if keep_spaces && !out.is_empty() && !last_was_space {
                out.push(' ');
                last_was_space = true;
            }
            continue;
        }
        last_was_space = false;

        if is_unicode_control_or_format(ch) {
            continue;
        }

        if ch.is_alphanumeric() || is_unicode_mark(ch) {
            push_casefolded(ch, &mut out);
        } else {
            // Punctuation or Symbol: keep decimal point if between digits or !keep_spaces
            let between_digits = index > 0
                && index + 1 < chars_vec.len()
                && chars_vec[index - 1].is_numeric()
                && chars_vec[index + 1].is_numeric();
            if (ch == '.' || ch == '٫') && (between_digits || !keep_spaces) {
                out.push('.');
            }
        }
    }

    let trimmed = out.trim();
    if keep_spaces {
        trimmed.to_string()
    } else {
        trimmed.replace(' ', "")
    }
}

/// Normalizes a single tokenizer piece into the CTC vocabulary key space.
pub fn normalize_ctc_piece(piece: &str) -> String {
    if is_byte_fallback_piece(piece) {
        return piece.to_string();
    }
    let (prefix, rest) = if let Some(stripped) = piece.strip_prefix(SPM_WORD_START) {
        (true, stripped)
    } else {
        (false, piece)
    };
    let body = normalize_ctc_text(rest, false, None);
    if body.is_empty() {
        String::new()
    } else if prefix {
        format!("{SPM_WORD_START}{body}")
    } else {
        body
    }
}

/// Returns `true` for CJK ideographs and Japanese kana.
pub fn is_chinese_or_japanese_char(ch: char) -> bool {
    let cp = ch as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x20000..=0x2A6DF).contains(&cp)
        || (0x2A700..=0x2B73F).contains(&cp)
        || (0x2B740..=0x2B81F).contains(&cp)
        || (0x2B820..=0x2CEAF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x2F800..=0x2FA1F).contains(&cp)
        || (0x3040..=0x30FF).contains(&cp)
        || (0x31F0..=0x31FF).contains(&cp)
        || (0xFF66..=0xFF9F).contains(&cp)
}

/// Heuristic detecting whether the majority of letters in `text` are CJK or Japanese kana.
pub fn is_chinese_or_japanese_script(text: &str) -> bool {
    let mut total_letters = 0usize;
    let mut cj_letters = 0usize;
    for ch in text.chars() {
        if ch.is_alphabetic() {
            total_letters += 1;
            if is_chinese_or_japanese_char(ch) {
                cj_letters += 1;
            }
        }
    }
    2 * cj_letters > total_letters
}
