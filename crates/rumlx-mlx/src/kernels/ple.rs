//! 16-head GPU-resident PLE N-gram hashing & multi-shard windowed gather (Tier 2).

use crate::array::MlxArray;
use crate::error::MlxError;
use crate::primitives;
use crate::telemetry::{KernelId, record_dispatch};

/// Borrowed descriptor bundling all static table metadata and shards for
/// [`ple_hash_gather_16head`], collapsing the 19-argument internal primitive into 3 arguments.
#[derive(Clone, Copy)]
pub struct PleShardedTableView<'a> {
    pub layer_multipliers: &'a MlxArray,
    pub head_vocab_sizes: &'a MlxArray,
    pub head_offsets: &'a MlxArray,
    pub weight_scale: &'a MlxArray,
    pub shard_weights: &'a [&'a MlxArray],
    pub shard_scales: Option<&'a [&'a MlxArray]>,
    pub shard_biases: Option<&'a [&'a MlxArray]>,
    pub shard_offsets: &'a [i64],
    pub ngram_size: i32,
    pub heads_per_ngram: i32,
    pub head_dim: i32,
    pub ple_eos_token_id: i64,
    pub bits: i32,
    pub group_size: i32,
    pub has_biases: bool,
    pub has_weight_scale: bool,
}

/// Executes Metal 3.2 16-head GPU-resident PLE N-gram hashing + windowed multi-shard
/// gather & concat, returning `(embeddings, row_indices, next_history)`.
pub fn ple_hash_gather_16head(
    table: &PleShardedTableView<'_>,
    prev_history: &MlxArray,
    input_ids: &MlxArray,
) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
    let out = primitives::ple_hash_gather_16head_prim(
        prev_history,
        input_ids,
        table.layer_multipliers,
        table.head_vocab_sizes,
        table.head_offsets,
        table.weight_scale,
        table.shard_weights,
        table.shard_scales,
        table.shard_biases,
        table.shard_offsets,
        table.ngram_size,
        table.heads_per_ngram,
        table.head_dim,
        table.ple_eos_token_id,
        table.bits,
        table.group_size,
        table.has_biases,
        table.has_weight_scale,
    )?;
    record_dispatch(KernelId::PleHashGather);
    Ok(out)
}
