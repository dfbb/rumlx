//! Configuration types, video geometry/padding planning, 2 GiB VAE decode step guard,
//! safe same-directory output path resolution, `RestoreFactory`, and 5-node graph spec.

use std::fmt;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU8, Ordering};

use rumlx_core::{GIB, HardwareProfile};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::dit::DitOptFlags;
pub use crate::factory::{RestoreFactory, build_restore_graph_spec, estimate_restore_budget};
pub use crate::fs_util::{atomic_move_no_overwrite, write_bytes_atomic};
use crate::vae::VaeOptFlags;

/// Default BF16 3D Causal VAE decoder checkpoint filename.
pub const DEFAULT_DECODER_FILENAME: &str = rumlx_core::TOPAZ_SLP_DEFAULT_DECODER;
/// Alternate VAE decoder variant (`m05`).
pub const DECODER_M05_FILENAME: &str = "vae_decoder_m05_bf16.safetensors";
/// Alternate VAE decoder variant (`m10`).
pub const DECODER_M10_FILENAME: &str = "vae_decoder_m10_bf16.safetensors";

/// Minimum and default starting block index for Q8 mixed-precision NaDiT quantization
/// (`RUMLX_RESTORE_Q8_START_BLOCK`; Blocks `0..2` remain BF16-protected).
pub const DEFAULT_Q8_START_BLOCK: usize = 2;
/// Default relative-L1 threshold for `FirstBlockCache` (`RUMLX_RESTORE_FB_THRESH`).
pub const DEFAULT_FB_THRESH: f32 = 0.06;
/// Default relative-L1 threshold for `TaylorSeerCache` (`RUMLX_RESTORE_TAYLOR_THRESH`).
pub const DEFAULT_TAYLOR_THRESH: f32 = 0.08;
/// Default cumulative relative-L1 threshold for `TeaCache` (`RUMLX_RESTORE_TEA_THRESH`).
pub const DEFAULT_TEA_THRESH: f32 = 0.08;
/// Default cumulative magnitude-ratio threshold for `MagCache` (`RUMLX_RESTORE_MAG_THRESH`).
pub const DEFAULT_MAG_THRESH: f32 = 0.05;
/// Default relative-L1 probe threshold for `ErrorGuardedVelocityCache` (`RUMLX_RESTORE_VEL_THRESH`).
pub const DEFAULT_VEL_THRESH: f32 = 0.05;

/// Static DAG node indices for [`build_restore_graph_spec`].
pub const NODE_FFMPEG_DECODE: usize = 0;
pub const NODE_VAE_ENCODE: usize = 1;
pub const NODE_NADIT_3B: usize = 2;
pub const NODE_VAE_DECODE: usize = 3;
pub const NODE_FFMPEG_ENCODE: usize = 4;

/// Maximum safe BF16 activation buffer size under signed 32-bit indexing (`2 GiB - 64 MiB`).
const MAX_DECODE_STEP2_ACTIVATION_BYTES: u128 = (1u128 << 31) - (64 * 1024 * 1024);

/// Configuration and path-planning errors for `rumlx-restore`.
#[derive(Debug, Error)]
pub enum RestoreConfigError {
    #[error("invalid video dimensions ({width}x{height}, {frames} frames): {reason}")]
    InvalidDimensions {
        width: usize,
        height: usize,
        frames: usize,
        reason: String,
    },

    #[error("invalid restore parameter `{name}` = `{value}`: {reason}")]
    InvalidParam {
        name: String,
        value: String,
        reason: String,
    },

    #[error("invalid output path `{}`: {reason}", path.display())]
    InvalidOutputPath { path: PathBuf, reason: String },

    #[error("refusing to overwrite input video `{}`", path.display())]
    OutputMatchesInput { path: PathBuf },

    #[error("output path `{}` already exists (pass --overwrite to replace)", path.display())]
    OutputAlreadyExists { path: PathBuf },

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

/// Target vertical resolution strategy (`auto`: `<=480 -> 480p`, `>480 -> 720p`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ResolutionMode {
    #[default]
    Auto,
    #[serde(rename = "480", alias = "480p", alias = "p480")]
    P480,
    #[serde(rename = "720", alias = "720p", alias = "p720")]
    P720,
}

impl ResolutionMode {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::P480 => "480",
            Self::P720 => "720",
        }
    }
}

impl fmt::Display for ResolutionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ResolutionMode {
    type Err = RestoreConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "480" | "480p" | "p480" => Ok(Self::P480),
            "720" | "720p" | "p720" => Ok(Self::P720),
            other => Err(RestoreConfigError::InvalidParam {
                name: "resolution_mode".into(),
                value: other.to_string(),
                reason: "expected one of: auto, 480, 720".into(),
            }),
        }
    }
}

/// NaDiT 32-block residency policy (`resident` on `>= 24 GiB` hosts, `streaming` on `< 24 GiB`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockResidency {
    #[default]
    Resident,
    Streaming,
}

impl BlockResidency {
    pub const fn for_total_ram(total_ram_bytes: u64) -> Self {
        if total_ram_bytes >= 24 * GIB {
            Self::Resident
        } else {
            Self::Streaming
        }
    }

    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::Streaming => "streaming",
        }
    }
}

impl fmt::Display for BlockResidency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for BlockResidency {
    type Err = RestoreConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "resident" => Ok(Self::Resident),
            "streaming" => Ok(Self::Streaming),
            other => Err(RestoreConfigError::InvalidParam {
                name: "block_residency".into(),
                value: other.to_string(),
                reason: "expected one of: resident, streaming".into(),
            }),
        }
    }
}

/// Weight precision mode for NaDiT blocks (`q8_mixed` applies only in `resident` mode).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrecisionMode {
    #[default]
    Bf16,
    Q8Mixed,
}

impl PrecisionMode {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8Mixed => "q8_mixed",
        }
    }
}

impl fmt::Display for PrecisionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PrecisionMode {
    type Err = RestoreConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" => Ok(Self::Bf16),
            "q8_mixed" | "q8" => Ok(Self::Q8Mixed),
            other => Err(RestoreConfigError::InvalidParam {
                name: "precision".into(),
                value: other.to_string(),
                reason: "expected one of: bf16, q8_mixed".into(),
            }),
        }
    }
}

/// Optimization tier profile for `mac-host` A/B benchmarking and runtime selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptProfile {
    Baseline,
    Tier1,
    #[default]
    Tier2,
}

impl OptProfile {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Tier1 => "tier1",
            Self::Tier2 => "tier2",
        }
    }
}

impl fmt::Display for OptProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OptProfile {
    type Err = RestoreConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "baseline" => Ok(Self::Baseline),
            "tier1" => Ok(Self::Tier1),
            "tier2" => Ok(Self::Tier2),
            other => Err(RestoreConfigError::InvalidParam {
                name: "opt_profile".into(),
                value: other.to_string(),
                reason: "expected one of: baseline, tier1, tier2".into(),
            }),
        }
    }
}

/// Tier 2 algorithmic step-cache strategy (strictly preserving 50-step full CFG semantics).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepCacheMode {
    Off,
    #[serde(alias = "fb")]
    FbCache,
    #[serde(alias = "taylor")]
    TaylorSeer,
    #[default]
    #[serde(alias = "tea")]
    TeaCache,
    #[serde(alias = "mag")]
    MagCache,
    #[serde(alias = "vel")]
    VelocityGuard,
}

impl StepCacheMode {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::FbCache => "fb_cache",
            Self::TaylorSeer => "taylor_seer",
            Self::TeaCache => "tea_cache",
            Self::MagCache => "mag_cache",
            Self::VelocityGuard => "velocity_guard",
        }
    }
}

impl fmt::Display for StepCacheMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for StepCacheMode {
    type Err = RestoreConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Ok(Self::Off),
            "fb" | "fb_cache" | "fbcache" => Ok(Self::FbCache),
            "taylor" | "taylor_seer" | "taylorseer" => Ok(Self::TaylorSeer),
            "tea" | "tea_cache" | "teacache" => Ok(Self::TeaCache),
            "mag" | "mag_cache" | "magcache" => Ok(Self::MagCache),
            "vel" | "velocity_guard" | "velocityguard" => Ok(Self::VelocityGuard),
            other => Err(RestoreConfigError::InvalidParam {
                name: "step_cache_mode".into(),
                value: other.to_string(),
                reason: "expected one of: off, fb_cache, taylor_seer, tea_cache, mag_cache, velocity_guard".into(),
            }),
        }
    }
}

/// Returns the default [`StepCacheMode`] for a given [`OptProfile`]:
/// `Baseline | Tier1 => Off`, `Tier2 => TeaCache`.
pub const fn default_step_cache_for_profile(profile: OptProfile) -> StepCacheMode {
    match profile {
        OptProfile::Baseline | OptProfile::Tier1 => StepCacheMode::Off,
        OptProfile::Tier2 => StepCacheMode::TeaCache,
    }
}

/// Returns the canonical [`OptProfile`] paired with a [`StepCacheMode`]:
/// `Off => Tier1`, any active cache => `Tier2`.
pub const fn profile_for_step_cache(cache: StepCacheMode) -> OptProfile {
    match cache {
        StepCacheMode::Off => OptProfile::Tier1,
        StepCacheMode::FbCache
        | StepCacheMode::TaylorSeer
        | StepCacheMode::TeaCache
        | StepCacheMode::MagCache
        | StepCacheMode::VelocityGuard => OptProfile::Tier2,
    }
}

/// Validates that `(opt_profile, step_cache_mode)` satisfies the tier consistency rule:
/// step caching requires [`OptProfile::Tier2`].
pub fn validate_profile_and_cache(
    opt_profile: OptProfile,
    step_cache_mode: StepCacheMode,
) -> Result<(), RestoreConfigError> {
    if opt_profile != OptProfile::Tier2 && step_cache_mode != StepCacheMode::Off {
        return Err(RestoreConfigError::InvalidParam {
            name: "step_cache_mode".into(),
            value: step_cache_mode.to_string(),
            reason: format!(
                "step_cache_mode must be `off` when opt_profile is `{opt_profile}` (step caching requires `tier2`)"
            ),
        });
    }
    Ok(())
}

/// Resolves an optional explicit [`StepCacheMode`] override against `opt_profile` and enforces
/// [`validate_profile_and_cache`].
pub fn resolve_step_cache_for_profile(
    opt_profile: OptProfile,
    explicit: Option<StepCacheMode>,
) -> Result<StepCacheMode, RestoreConfigError> {
    match explicit {
        None => Ok(default_step_cache_for_profile(opt_profile)),
        Some(mode) => {
            validate_profile_and_cache(opt_profile, mode)?;
            Ok(mode)
        }
    }
}

const JOB_STATE_RUNNING: u8 = 0;
const JOB_STATE_CANCELLING: u8 = 1;
const JOB_STATE_COMMITTING: u8 = 2;

/// Atomic job lifecycle state coordinating cancellation (`Running -> Cancelling`) against
/// the irrevocable output commit phase (`Running -> Committing`).
#[derive(Debug)]
pub struct JobCancelState {
    state: AtomicU8,
}

impl Default for JobCancelState {
    fn default() -> Self {
        Self::new()
    }
}

impl JobCancelState {
    /// Creates a new [`JobCancelState`] in the `Running` state.
    pub const fn new() -> Self {
        Self {
            state: AtomicU8::new(JOB_STATE_RUNNING),
        }
    }

    /// Requests cancellation of the job.
    ///
    /// - `Running -> Cancelling` returns `true`.
    /// - Already `Cancelling` returns `true`.
    /// - Already `Committing` refuses cancellation and returns `false`.
    pub fn request_cancel(&self) -> bool {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            match cur {
                JOB_STATE_RUNNING => {
                    match self.state.compare_exchange_weak(
                        JOB_STATE_RUNNING,
                        JOB_STATE_CANCELLING,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => return true,
                        Err(actual) => cur = actual,
                    }
                }
                JOB_STATE_CANCELLING => return true,
                JOB_STATE_COMMITTING => return false,
                _ => return false,
            }
        }
    }

    /// Attempts to enter the irrevocable `Committing` phase (`Running -> Committing`).
    ///
    /// Returns `true` if transitioned from `Running -> Committing`, or `false` if already
    /// `Cancelling` (or already `Committing`).
    pub fn try_begin_commit(&self) -> bool {
        self.state
            .compare_exchange(
                JOB_STATE_RUNNING,
                JOB_STATE_COMMITTING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    /// Returns `true` when the job has transitioned to `Cancelling`.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.state.load(Ordering::Acquire) == JOB_STATE_CANCELLING
    }

    /// Returns `true` when the job has entered the irrevocable `Committing` phase.
    #[inline]
    pub fn is_committing(&self) -> bool {
        self.state.load(Ordering::Acquire) == JOB_STATE_COMMITTING
    }
}

/// Spatial and temporal video geometry plan derived from input video metadata and target mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeometryPlan {
    pub orig_w: usize,
    pub orig_h: usize,
    pub target_h: usize,
    pub scaled_w: usize,
    pub padded_w: usize,
    pub pad_right: usize,
    pub orig_frames: usize,
    pub padded_frames: usize,
}

/// Computes target scaling height, even width, right-side 16-pixel padding, and `4k + 1`
/// temporal reflection frame count.
pub fn compute_geometry(
    orig_w: usize,
    orig_h: usize,
    orig_frames: usize,
    mode: ResolutionMode,
) -> Result<GeometryPlan, RestoreConfigError> {
    if orig_w == 0 || orig_h == 0 || orig_frames == 0 {
        return Err(RestoreConfigError::InvalidDimensions {
            width: orig_w,
            height: orig_h,
            frames: orig_frames,
            reason: "width, height, and frame count must all be >= 1".into(),
        });
    }

    let target_h = match mode {
        ResolutionMode::Auto => {
            if orig_h <= 480 {
                480
            } else {
                720
            }
        }
        ResolutionMode::P480 => 480,
        ResolutionMode::P720 => 720,
    };

    // Exact floor(orig_w * target_h / orig_h), rounded down to an even integer, clamped >= 2.
    let raw_scaled_w = ((orig_w as u128 * target_h as u128) / (orig_h as u128)) as usize;
    let scaled_w = (raw_scaled_w & !1).max(2);
    let padded_w = scaled_w.div_ceil(16) * 16;
    let pad_right = padded_w - scaled_w;
    let padded_frames = 1 + 4 * (orig_frames - 1).div_ceil(4);

    Ok(GeometryPlan {
        orig_w,
        orig_h,
        target_h,
        scaled_w,
        padded_w,
        pad_right,
        orig_frames,
        padded_frames,
    })
}

/// Computes temporal reflection indices to pad `orig_frames` up to `4k + 1` frames.
///
/// Exact `dfbb/videomod@a8d541a` (`slp26.py:1896-1910`) semantics:
/// - `orig_frames == 0` -> `[]`
/// - `missing == 0` -> `0..orig_frames` (e.g. `N=1 -> [0]`, `N=5 -> [0, 1, 2, 3, 4]`)
/// - `N <= 2` -> append `N - 1` `missing` times (`N=2 -> [0, 1, 1, 1, 1]`)
/// - `N >= 3` -> reflect `tail = [N-2, N-3, ..., 0]` without repeating boundary frame `N-1`,
///   tiled as needed (`N=46 -> len 49 ending [..., 44, 45, 44, 43, 42]`,
///   `N=92 -> len 93 ending [..., 90, 91, 90]`).
pub fn padded_frame_indices(orig_frames: usize) -> Vec<usize> {
    if orig_frames == 0 {
        return Vec::new();
    }
    let padded_n = 1 + 4 * (orig_frames - 1).div_ceil(4);
    let mut indices: Vec<usize> = (0..orig_frames).collect();
    let missing = padded_n - orig_frames;
    if missing == 0 {
        return indices;
    }
    if orig_frames <= 2 {
        indices.extend(std::iter::repeat_n(orig_frames - 1, missing));
    } else {
        let tail: Vec<usize> = (0..=(orig_frames - 2)).rev().collect();
        indices.extend(tail.into_iter().cycle().take(missing));
    }
    indices
}

/// Computes `(latent_step, first_step)` for streaming 3D Causal VAE decoding with the
/// `2 GiB - 64 MiB` activation guard against int32 buffer overflow (Spec 5.4,
/// `dfbb/videomod@a8d541a` `slp26.py:911-920`).
pub fn effective_decode_latent_step(
    split_size: usize,
    z_h: usize,
    z_w: usize,
    allow_step2: bool,
) -> (usize, usize) {
    let base_step = (split_size / 4).max(1);
    let latent_step = if allow_step2 && base_step == 1 && z_h > 0 && z_w > 0 {
        let bytes_for_step2 = (4u128 * 2 + 3)
            .saturating_mul(128)
            .saturating_mul((z_h as u128).saturating_mul(8))
            .saturating_mul((z_w as u128).saturating_mul(8))
            .saturating_mul(2);
        if bytes_for_step2 < MAX_DECODE_STEP2_ACTIVATION_BYTES {
            2
        } else {
            1
        }
    } else {
        base_step
    };
    (latent_step, latent_step + 1)
}

/// Resolves a non-overwriting output path strictly in the same directory as `input`:
/// `<parent>/<stem>_slp.mp4`, auto-numbering `_slp_1.mp4`, `_slp_2.mp4`, ... on collision.
///
/// Guarantees the returned path never refers to `input`.
pub fn resolve_same_dir_output_path(input: &Path) -> Result<PathBuf, RestoreConfigError> {
    let (parent, stem) = extract_parent_and_stem(input)?;

    let first = parent.join(format!("{stem}_slp.mp4"));
    if first.symlink_metadata().is_err() && !paths_refer_to_same_file(input, &first) {
        return Ok(first);
    }

    for n in 1u64..=100_000 {
        let candidate = parent.join(format!("{stem}_slp_{n}.mp4"));
        if candidate.symlink_metadata().is_err() && !paths_refer_to_same_file(input, &candidate) {
            return Ok(candidate);
        }
    }

    Err(RestoreConfigError::InvalidOutputPath {
        path: first,
        reason: "exhausted unique _slp_N filename suffix candidates".into(),
    })
}

/// Resolves the output path for the CLI `rumlx restore` command.
///
/// - When `explicit_output` is `None`:
///   - `overwrite == false` -> delegates to [`resolve_same_dir_output_path`].
///   - `overwrite == true` -> returns `<parent>/<stem>_slp.mp4` (still rejecting if it matches `input`).
/// - When `explicit_output` is `Some(out)`:
///   - Always rejects if `out` refers to the same file as `input`, even when `overwrite == true`.
///   - Rejects existing directories, and rejects existing files when `overwrite == false`.
pub fn resolve_cli_output_path(
    input: &Path,
    explicit_output: Option<&Path>,
    overwrite: bool,
) -> Result<PathBuf, RestoreConfigError> {
    match explicit_output {
        None => {
            if !overwrite {
                resolve_same_dir_output_path(input)
            } else {
                let (parent, stem) = extract_parent_and_stem(input)?;
                let candidate = parent.join(format!("{stem}_slp.mp4"));
                if paths_refer_to_same_file(input, &candidate) {
                    return Err(RestoreConfigError::OutputMatchesInput { path: candidate });
                }
                Ok(candidate)
            }
        }
        Some(out) => {
            if out.as_os_str().is_empty() {
                return Err(RestoreConfigError::InvalidOutputPath {
                    path: out.to_path_buf(),
                    reason: "output path must not be empty".into(),
                });
            }
            if out.is_dir() {
                return Err(RestoreConfigError::InvalidOutputPath {
                    path: out.to_path_buf(),
                    reason: "output path is a directory".into(),
                });
            }
            if paths_refer_to_same_file(input, out) {
                return Err(RestoreConfigError::OutputMatchesInput {
                    path: out.to_path_buf(),
                });
            }
            if !overwrite && out.symlink_metadata().is_ok() {
                return Err(RestoreConfigError::OutputAlreadyExists {
                    path: out.to_path_buf(),
                });
            }
            Ok(out.to_path_buf())
        }
    }
}

fn extract_parent_and_stem(input: &Path) -> Result<(PathBuf, String), RestoreConfigError> {
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| RestoreConfigError::InvalidOutputPath {
            path: input.to_path_buf(),
            reason: "input path has no valid file stem".into(),
        })?
        .to_string();

    let parent = match input.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    Ok((parent, stem))
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };

    let mut out = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Returns `true` if `a` and `b` refer to the same file, catching lexical equivalence,
/// symlinks (including symlinked parent directories for non-existent targets), and Unix
/// hard-link aliases via `(dev, ino)` comparison.
pub fn paths_refer_to_same_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    if normalize_lexical(a) == normalize_lexical(b) {
        return true;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(ma), Ok(mb)) = (fs::metadata(a), fs::metadata(b))
            && ma.dev() == mb.dev()
            && ma.ino() == mb.ino()
        {
            return true;
        }
    }
    if let (Ok(ca), Ok(cb)) = (fs::canonicalize(a), fs::canonicalize(b))
        && ca == cb
    {
        return true;
    }
    // Handle symlinked parent directories (e.g. macOS `/tmp` -> `/private/tmp`) when the
    // target file itself does not yet exist on disk.
    if let (Some(pa), Some(pb), Some(fa), Some(fb)) =
        (a.parent(), b.parent(), a.file_name(), b.file_name())
    {
        let pa = if pa.as_os_str().is_empty() {
            Path::new(".")
        } else {
            pa
        };
        let pb = if pb.as_os_str().is_empty() {
            Path::new(".")
        } else {
            pb
        };
        if fa == fb
            && let (Ok(cpa), Ok(cpb)) = (fs::canonicalize(pa), fs::canonicalize(pb))
            && cpa == cpb
        {
            return true;
        }
    }
    false
}

/// Normalizes a VAE decoder selector (`"default"`, `"m05"`, `"m10"`, or explicit `.safetensors`
/// filename without directory traversal).
pub fn normalize_decoder_filename(raw: &str) -> Result<String, RestoreConfigError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_DECODER_FILENAME.to_string());
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "default" | "vae_decoder_bf16.safetensors" => Ok(DEFAULT_DECODER_FILENAME.to_string()),
        "m05" | "vae_decoder_m05_bf16.safetensors" => Ok(DECODER_M05_FILENAME.to_string()),
        "m10" | "vae_decoder_m10_bf16.safetensors" => Ok(DECODER_M10_FILENAME.to_string()),
        _ => {
            if trimmed.contains('/')
                || trimmed.contains('\\')
                || trimmed.contains("..")
                || !trimmed.ends_with(".safetensors")
            {
                return Err(RestoreConfigError::InvalidParam {
                    name: "decoder".into(),
                    value: trimmed.to_string(),
                    reason: "must be a safe .safetensors filename (e.g. vae_decoder_bf16.safetensors, m05, m10)".into(),
                });
            }
            Ok(trimmed.to_string())
        }
    }
}

/// Effective startup and default per-job parameters parsed from `effective_params` JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RestoreEffectiveParams {
    pub block_residency: BlockResidency,
    pub precision: PrecisionMode,
    pub resolution_mode: ResolutionMode,
    pub decoder: String,
    pub step_cache_mode: StepCacheMode,
    pub steps: usize,
    pub cfg_scale: f32,
    pub cfg_cache: bool,
    pub noise_scale: f32,
    pub seed: u64,
    pub shared_noise: bool,
    pub chunk_size: usize,
    pub overlap: usize,
    pub vae_split_size: usize,
}

impl Default for RestoreEffectiveParams {
    fn default() -> Self {
        Self {
            block_residency: BlockResidency::Resident,
            precision: PrecisionMode::Bf16,
            resolution_mode: ResolutionMode::Auto,
            decoder: DEFAULT_DECODER_FILENAME.to_string(),
            step_cache_mode: StepCacheMode::TeaCache,
            steps: 50,
            cfg_scale: 7.5,
            cfg_cache: false,
            noise_scale: 0.25,
            seed: 42,
            shared_noise: false,
            chunk_size: 9,
            overlap: 3,
            vae_split_size: 4,
        }
    }
}

impl RestoreEffectiveParams {
    /// Parses `effective_params` JSON, applying hardware-adaptive defaults when `hw` is provided.
    pub fn from_json(
        params: &Value,
        hw: Option<&HardwareProfile>,
    ) -> Result<Self, RestoreConfigError> {
        let mut out = Self::default();
        if let Some(hw) = hw {
            out.block_residency = BlockResidency::for_total_ram(hw.total_ram_bytes);
        }

        if let Some(s) = params.get("block_residency").and_then(Value::as_str) {
            out.block_residency = s.parse()?;
        }
        if let Some(s) = params.get("precision").and_then(Value::as_str) {
            out.precision = s.parse()?;
        }
        if let Some(s) = params.get("resolution_mode").and_then(Value::as_str) {
            out.resolution_mode = s.parse()?;
        }
        if let Some(s) = params.get("decoder").and_then(Value::as_str) {
            out.decoder = normalize_decoder_filename(s)?;
        }
        if let Some(s) = params.get("step_cache_mode").and_then(Value::as_str) {
            out.step_cache_mode = s.parse()?;
        }
        if let Some(v) = params.get("steps").and_then(Value::as_u64) {
            out.steps = v as usize;
        }
        if let Some(v) = params.get("cfg_scale").and_then(Value::as_f64) {
            out.cfg_scale = v as f32;
        }
        if let Some(v) = params.get("cfg_cache").and_then(Value::as_bool) {
            out.cfg_cache = v;
        }
        if let Some(v) = params.get("noise_scale").and_then(Value::as_f64) {
            out.noise_scale = v as f32;
        }
        if let Some(v) = params.get("seed").and_then(Value::as_u64) {
            out.seed = v;
        }
        if let Some(v) = params.get("shared_noise").and_then(Value::as_bool) {
            out.shared_noise = v;
        }
        if let Some(v) = params.get("chunk_size").and_then(Value::as_u64) {
            out.chunk_size = v as usize;
        }
        if let Some(v) = params.get("overlap").and_then(Value::as_u64) {
            out.overlap = v as usize;
        }
        if let Some(v) = params.get("vae_split_size").and_then(Value::as_u64) {
            out.vae_split_size = v as usize;
        }

        out.validate()?;
        Ok(out)
    }

    /// Validates numeric and decoder filename invariants on all parameters.
    pub fn validate(&self) -> Result<(), RestoreConfigError> {
        validate_common_restore_params(
            &self.decoder,
            self.steps,
            self.cfg_scale,
            self.noise_scale,
            self.chunk_size,
            self.overlap,
            self.vae_split_size,
        )
    }

    /// Effective runtime precision: `streaming` mode always stays BF16 to avoid per-step
    /// re-quantization overhead (Spec 4.1).
    pub const fn effective_precision(&self) -> PrecisionMode {
        effective_precision_for(self.block_residency, self.precision)
    }
}

/// Effective runtime precision for `(residency, precision)`: `streaming` always stays BF16.
pub const fn effective_precision_for(
    residency: BlockResidency,
    precision: PrecisionMode,
) -> PrecisionMode {
    match residency {
        BlockResidency::Streaming => PrecisionMode::Bf16,
        BlockResidency::Resident => precision,
    }
}

fn validate_common_restore_params(
    decoder: &str,
    steps: usize,
    cfg_scale: f32,
    noise_scale: f32,
    chunk_size: usize,
    overlap: usize,
    vae_split_size: usize,
) -> Result<(), RestoreConfigError> {
    normalize_decoder_filename(decoder)?;
    if steps == 0 {
        return Err(RestoreConfigError::InvalidParam {
            name: "steps".into(),
            value: "0".into(),
            reason: "steps must be >= 1".into(),
        });
    }
    if !cfg_scale.is_finite() || cfg_scale < 0.0 {
        return Err(RestoreConfigError::InvalidParam {
            name: "cfg_scale".into(),
            value: cfg_scale.to_string(),
            reason: "cfg_scale must be finite and >= 0.0".into(),
        });
    }
    if !noise_scale.is_finite() || !(0.0..=1.0).contains(&noise_scale) {
        return Err(RestoreConfigError::InvalidParam {
            name: "noise_scale".into(),
            value: noise_scale.to_string(),
            reason: "noise_scale must be finite and within [0.0, 1.0]".into(),
        });
    }
    if chunk_size == 0 {
        return Err(RestoreConfigError::InvalidParam {
            name: "chunk_size".into(),
            value: "0".into(),
            reason: "chunk_size must be >= 1".into(),
        });
    }
    if overlap >= chunk_size {
        return Err(RestoreConfigError::InvalidParam {
            name: "overlap".into(),
            value: overlap.to_string(),
            reason: format!("overlap must be < chunk_size ({chunk_size})"),
        });
    }
    if vae_split_size < 4 || !vae_split_size.is_multiple_of(4) {
        return Err(RestoreConfigError::InvalidParam {
            name: "vae_split_size".into(),
            value: vae_split_size.to_string(),
            reason: "vae_split_size must be >= 4 and a multiple of 4".into(),
        });
    }
    Ok(())
}

/// Per-job restoration parameters for `RestorePipeline::run_file`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RestoreJobParams {
    pub resolution_mode: ResolutionMode,
    pub decoder: String,
    pub steps: usize,
    pub cfg_scale: f32,
    pub cfg_cache: bool,
    pub noise_scale: f32,
    pub seed: u64,
    pub shared_noise: bool,
    pub chunk_size: usize,
    pub overlap: usize,
    pub vae_split_size: usize,
    pub opt_profile: OptProfile,
    pub step_cache_mode: StepCacheMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_dump: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_load: Option<PathBuf>,
}

/// Alias matching CLI/worker job request terminology.
pub type RestoreJobRequest = RestoreJobParams;

impl Default for RestoreJobParams {
    fn default() -> Self {
        Self::from_effective(&RestoreEffectiveParams::default())
    }
}

impl RestoreJobParams {
    /// Builds job parameters inheriting all runtime defaults from [`RestoreEffectiveParams`].
    pub fn from_effective(eff: &RestoreEffectiveParams) -> Self {
        Self {
            resolution_mode: eff.resolution_mode,
            decoder: eff.decoder.clone(),
            steps: eff.steps,
            cfg_scale: eff.cfg_scale,
            cfg_cache: eff.cfg_cache,
            noise_scale: eff.noise_scale,
            seed: eff.seed,
            shared_noise: eff.shared_noise,
            chunk_size: eff.chunk_size,
            overlap: eff.overlap,
            vae_split_size: eff.vae_split_size,
            opt_profile: profile_for_step_cache(eff.step_cache_mode),
            step_cache_mode: eff.step_cache_mode,
            noise_dump: None,
            noise_load: None,
        }
    }

    /// Projects these job parameters back into startup [`RestoreEffectiveParams`].
    pub fn to_effective(
        &self,
        block_residency: BlockResidency,
        precision: PrecisionMode,
    ) -> RestoreEffectiveParams {
        RestoreEffectiveParams {
            block_residency,
            precision,
            resolution_mode: self.resolution_mode,
            decoder: self.decoder.clone(),
            step_cache_mode: self.step_cache_mode,
            steps: self.steps,
            cfg_scale: self.cfg_scale,
            cfg_cache: self.cfg_cache,
            noise_scale: self.noise_scale,
            seed: self.seed,
            shared_noise: self.shared_noise,
            chunk_size: self.chunk_size,
            overlap: self.overlap,
            vae_split_size: self.vae_split_size,
        }
    }

    /// Validates all per-job numeric, decoder filename, and profile/step-cache invariants.
    pub fn validate(&self) -> Result<(), RestoreConfigError> {
        validate_common_restore_params(
            &self.decoder,
            self.steps,
            self.cfg_scale,
            self.noise_scale,
            self.chunk_size,
            self.overlap,
            self.vae_split_size,
        )?;
        validate_profile_and_cache(self.opt_profile, self.step_cache_mode)
    }
}

/// Threshold settings for Tier 2 diffusion step-cache controllers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepCacheThresholds {
    pub fb: f32,
    pub taylor: f32,
    pub tea: f32,
    pub mag: f32,
    pub vel: f32,
}

impl Default for StepCacheThresholds {
    fn default() -> Self {
        Self {
            fb: DEFAULT_FB_THRESH,
            taylor: DEFAULT_TAYLOR_THRESH,
            tea: DEFAULT_TEA_THRESH,
            mag: DEFAULT_MAG_THRESH,
            vel: DEFAULT_VEL_THRESH,
        }
    }
}

/// Runtime optimization overrides parsed once from `RUMLX_RESTORE_*` environment variables.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RestoreOptOverrides {
    pub block0_shared_qkv: Option<bool>,
    pub batched_cfg_vid_gemm: Option<bool>,
    pub fused_mlp_gu: Option<bool>,
    pub bucketed_window_sdpa: Option<bool>,
    pub use_metal_kernels: Option<bool>,
    pub vae_kernels: Option<bool>,
    pub enc_conv2d: Option<bool>,
    pub dec_conv2d: Option<bool>,
    pub decode_step2: Option<bool>,
    pub q8_start_block: usize,
    pub step_cache_thresholds: StepCacheThresholds,
}

impl Default for RestoreOptOverrides {
    fn default() -> Self {
        Self {
            block0_shared_qkv: None,
            batched_cfg_vid_gemm: None,
            fused_mlp_gu: None,
            bucketed_window_sdpa: None,
            use_metal_kernels: None,
            vae_kernels: None,
            enc_conv2d: None,
            dec_conv2d: None,
            decode_step2: None,
            q8_start_block: DEFAULT_Q8_START_BLOCK,
            step_cache_thresholds: StepCacheThresholds::default(),
        }
    }
}

impl RestoreOptOverrides {
    /// Reads all `RUMLX_RESTORE_*` overrides once from the process environment.
    pub fn from_env() -> Self {
        Self::from_env_lookup(|name| std::env::var(name).ok())
    }

    /// Parses all `RUMLX_RESTORE_*` overrides from an injected lookup function (pure, race-free).
    pub fn from_env_lookup(mut lookup: impl FnMut(&str) -> Option<String>) -> Self {
        let parse_opt_bool = |lookup: &mut dyn FnMut(&str) -> Option<String>, name: &str| {
            match lookup(name).as_deref().map(str::trim) {
                Some("1") => Some(true),
                Some("0") => Some(false),
                _ => None,
            }
        };
        let parse_f32 = |lookup: &mut dyn FnMut(&str) -> Option<String>, name: &str, default: f32| {
            lookup(name)
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(default)
        };
        let legacy_conv2d = parse_opt_bool(&mut lookup, "RUMLX_RESTORE_T1_CONV2D_DECOMP");
        let q8_start_block = lookup("RUMLX_RESTORE_Q8_START_BLOCK")
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|v| v.max(DEFAULT_Q8_START_BLOCK))
            .unwrap_or(DEFAULT_Q8_START_BLOCK);

        Self {
            block0_shared_qkv: parse_opt_bool(&mut lookup, "RUMLX_RESTORE_T1_BLOCK0_QKV"),
            batched_cfg_vid_gemm: parse_opt_bool(&mut lookup, "RUMLX_RESTORE_T1_BATCH_CFG"),
            fused_mlp_gu: parse_opt_bool(&mut lookup, "RUMLX_RESTORE_T1_FUSED_MLP"),
            bucketed_window_sdpa: parse_opt_bool(&mut lookup, "RUMLX_RESTORE_T1_BUCKET_SDPA"),
            use_metal_kernels: parse_opt_bool(&mut lookup, "RUMLX_RESTORE_T1_KERNELS"),
            vae_kernels: parse_opt_bool(&mut lookup, "RUMLX_RESTORE_T1_VAE_KERNELS"),
            enc_conv2d: parse_opt_bool(&mut lookup, "RUMLX_RESTORE_T1_ENC_CONV2D")
                .or(legacy_conv2d),
            dec_conv2d: parse_opt_bool(&mut lookup, "RUMLX_RESTORE_T1_DEC_CONV2D")
                .or(legacy_conv2d),
            decode_step2: parse_opt_bool(&mut lookup, "RUMLX_RESTORE_T1_DECODE_STEP2"),
            q8_start_block,
            step_cache_thresholds: StepCacheThresholds {
                fb: parse_f32(&mut lookup, "RUMLX_RESTORE_FB_THRESH", DEFAULT_FB_THRESH),
                taylor: parse_f32(
                    &mut lookup,
                    "RUMLX_RESTORE_TAYLOR_THRESH",
                    DEFAULT_TAYLOR_THRESH,
                ),
                tea: parse_f32(&mut lookup, "RUMLX_RESTORE_TEA_THRESH", DEFAULT_TEA_THRESH),
                mag: parse_f32(&mut lookup, "RUMLX_RESTORE_MAG_THRESH", DEFAULT_MAG_THRESH),
                vel: parse_f32(&mut lookup, "RUMLX_RESTORE_VEL_THRESH", DEFAULT_VEL_THRESH),
            },
        }
    }

    /// Resolves effective NaDiT optimization flags for `profile`.
    ///
    /// Only bit-identical (`PSNR = inf / SSIM = 1.0000`) NaDiT optimizations are enabled by
    /// default in Tier 1 / Tier 2. `batched_cfg_vid_gemm` introduces 1-ULP Metal GEMM tiling
    /// differences amplified by CFG 7.5 to ~38 dB and stays behind `RUMLX_RESTORE_T1_BATCH_CFG=1`.
    pub fn resolve_dit_opt_flags(&self, profile: OptProfile) -> DitOptFlags {
        let base = match profile {
            OptProfile::Baseline => DitOptFlags::default(),
            OptProfile::Tier1 | OptProfile::Tier2 => DitOptFlags {
                block0_shared_qkv: true,
                batched_cfg_vid_gemm: false,
                fused_mlp_gu: true,
                bucketed_window_sdpa: true,
                use_metal_kernels: true,
                cache_txt_in: true,
            },
        };
        DitOptFlags {
            block0_shared_qkv: self.block0_shared_qkv.unwrap_or(base.block0_shared_qkv),
            batched_cfg_vid_gemm: self
                .batched_cfg_vid_gemm
                .unwrap_or(base.batched_cfg_vid_gemm),
            fused_mlp_gu: self.fused_mlp_gu.unwrap_or(base.fused_mlp_gu),
            bucketed_window_sdpa: self
                .bucketed_window_sdpa
                .unwrap_or(base.bucketed_window_sdpa),
            use_metal_kernels: self.use_metal_kernels.unwrap_or(base.use_metal_kernels),
            cache_txt_in: base.cache_txt_in,
        }
    }

    /// Resolves `(encoder, decoder)` VAE optimization flags for `profile`.
    ///
    /// Custom fused VAE GroupNorm/Upsample kernels (`RUMLX_RESTORE_T1_VAE_KERNELS`) and
    /// `conv3d_via_conv2d` (`RUMLX_RESTORE_T1_ENC_CONV2D` / `RUMLX_RESTORE_T1_DEC_CONV2D`)
    /// default to `false` so Tier 1 stays bit-identical on native `conv3d`. Measured `Decoder3D`
    /// `conv3d_via_conv2d` is near-lossless Tier 2 class (`~41.4-42.3 dB / 0.9876`, `-21 GiB`
    /// peak Metal memory at 720p), available via `RUMLX_RESTORE_T1_DEC_CONV2D=1`.
    pub fn resolve_vae_opt_flags(&self, _profile: OptProfile) -> (VaeOptFlags, VaeOptFlags) {
        let use_vae_kernels = self.vae_kernels.unwrap_or(false);
        let enc = VaeOptFlags {
            fused_groupnorm_silu_pad: use_vae_kernels,
            fused_upsample_shuffle_pad: use_vae_kernels,
            conv3d_via_conv2d: self.enc_conv2d.unwrap_or(false),
        };
        let dec = VaeOptFlags {
            fused_groupnorm_silu_pad: use_vae_kernels,
            fused_upsample_shuffle_pad: use_vae_kernels,
            conv3d_via_conv2d: self.dec_conv2d.unwrap_or(false),
        };
        (enc, dec)
    }

    /// Resolves whether VAE decode `latent_step = 2` is enabled (defaults to `false` after
    /// Apple M5 Max regression: 58.89s -> 88.16s, peak 57.16 GiB -> 92.34 GiB).
    pub fn resolve_decode_step2(&self, _profile: OptProfile) -> bool {
        self.decode_step2.unwrap_or(false)
    }
}

/// Validated, resolved runtime restoration policy combining worker residency/precision,
/// canonicalized job parameters, and one-shot `RUMLX_RESTORE_*` optimization overrides.
#[derive(Debug, Clone, PartialEq)]
pub struct RestorePolicy {
    pub block_residency: BlockResidency,
    pub precision: PrecisionMode,
    pub job: RestoreJobParams,
    pub opt_overrides: RestoreOptOverrides,
}

impl RestorePolicy {
    /// Resolves and validates policy directly from job parameters, reading
    /// `RUMLX_RESTORE_*` overrides from the process environment once.
    pub fn from_job_params(
        job: &RestoreJobParams,
        block_residency: BlockResidency,
        precision: PrecisionMode,
    ) -> Result<Self, RestoreConfigError> {
        Self::from_job_params_with_overrides(
            job,
            block_residency,
            precision,
            RestoreOptOverrides::from_env(),
        )
    }

    /// Resolves and validates policy from job parameters and pre-parsed overrides.
    pub fn from_job_params_with_overrides(
        job: &RestoreJobParams,
        block_residency: BlockResidency,
        precision: PrecisionMode,
        opt_overrides: RestoreOptOverrides,
    ) -> Result<Self, RestoreConfigError> {
        job.validate()?;
        let mut canonical_job = job.clone();
        canonical_job.decoder = normalize_decoder_filename(&canonical_job.decoder)?;
        Ok(Self {
            block_residency,
            precision,
            job: canonical_job,
            opt_overrides,
        })
    }

    /// Resolves and validates policy using overrides read from the process environment.
    pub fn resolve(
        effective: &RestoreEffectiveParams,
        job: &RestoreJobParams,
    ) -> Result<Self, RestoreConfigError> {
        Self::resolve_with_overrides(effective, job, RestoreOptOverrides::from_env())
    }

    /// Resolves and validates policy using an injected environment lookup closure.
    pub fn resolve_with_env(
        effective: &RestoreEffectiveParams,
        job: &RestoreJobParams,
        lookup: impl FnMut(&str) -> Option<String>,
    ) -> Result<Self, RestoreConfigError> {
        Self::resolve_with_overrides(
            effective,
            job,
            RestoreOptOverrides::from_env_lookup(lookup),
        )
    }

    /// Resolves and validates policy using pre-parsed [`RestoreOptOverrides`].
    pub fn resolve_with_overrides(
        effective: &RestoreEffectiveParams,
        job: &RestoreJobParams,
        opt_overrides: RestoreOptOverrides,
    ) -> Result<Self, RestoreConfigError> {
        effective.validate()?;
        Self::from_job_params_with_overrides(
            job,
            effective.block_residency,
            effective.precision,
            opt_overrides,
        )
    }

    /// Effective runtime precision (`Streaming` always forces BF16).
    pub const fn effective_precision(&self) -> PrecisionMode {
        effective_precision_for(self.block_residency, self.precision)
    }

    /// Effective `cfg_cache` flag (`VelocityGuard` strictly enforces full CFG).
    pub const fn effective_cfg_cache(&self) -> bool {
        self.job.cfg_cache && !matches!(self.job.step_cache_mode, StepCacheMode::VelocityGuard)
    }

    /// Resolved NaDiT optimization flags.
    pub fn dit_opt_flags(&self) -> DitOptFlags {
        self.opt_overrides
            .resolve_dit_opt_flags(self.job.opt_profile)
    }

    /// Resolved `(encoder, decoder)` VAE optimization flags.
    pub fn vae_opt_flags(&self) -> (VaeOptFlags, VaeOptFlags) {
        self.opt_overrides
            .resolve_vae_opt_flags(self.job.opt_profile)
    }

    /// Resolved VAE decode `latent_step = 2` override.
    pub fn decode_step2(&self) -> bool {
        self.opt_overrides
            .resolve_decode_step2(self.job.opt_profile)
    }

    /// Clamped Q8 mixed-precision starting block index (`>= DEFAULT_Q8_START_BLOCK`).
    pub fn q8_start_block(&self) -> usize {
        self.opt_overrides
            .q8_start_block
            .max(DEFAULT_Q8_START_BLOCK)
    }

    /// Returns resolved Tier 2 step-cache thresholds.
    pub const fn step_cache_thresholds(&self) -> StepCacheThresholds {
        self.opt_overrides.step_cache_thresholds
    }

    /// Returns `true` when `block_idx` should be quantized to affine Q8 under this policy.
    pub fn should_quantize_block(&self, block_idx: usize) -> bool {
        crate::dit::should_quantize_block_from(
            block_idx,
            self.effective_precision(),
            self.block_residency,
            self.q8_start_block(),
        )
    }
}
