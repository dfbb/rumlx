//! Unified lock-free dispatch telemetry and thread-local [`DispatchPolicy`] for
//! `rumlx-mlx` (Tier 0 — zero dependency on `primitives`, `kernels`, `nn`, or formats).
//!
//! Replaces the three fragmented registries previously scattered across
//! `kernels/telemetry.rs`, `kernels/gguf.rs`, and `kernels/verify_qmm.rs`
//! (eliminating the `RefCell<HashMap<...>>` allocation on the hot path).

use std::cell::Cell;
use std::ops::Index;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

/// Concrete kernel path selected by quantized matmul / MoE dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum QmmKernel {
    StockQuantizedMatmul = 0,
    Msg = 1,
    Sg8 = 2,
    VkGroupSg8 = 3,
    VkSwigluSg8 = 4,
    RowExactQmv = 5,
    RowExactQmvGroup = 6,
    NaxSkinnyQmm = 7,
    OqA8Nax = 8,
    M5GatherQmmNax = 9,
    M5GatherQmmNaxSwiglu = 10,
    MoeInlineRouterGateUp = 11,
    MoeRoutedDecodeVerify = 12,
}

impl QmmKernel {
    pub const COUNT: usize = 13;

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::StockQuantizedMatmul),
            1 => Some(Self::Msg),
            2 => Some(Self::Sg8),
            3 => Some(Self::VkGroupSg8),
            4 => Some(Self::VkSwigluSg8),
            5 => Some(Self::RowExactQmv),
            6 => Some(Self::RowExactQmvGroup),
            7 => Some(Self::NaxSkinnyQmm),
            8 => Some(Self::OqA8Nax),
            9 => Some(Self::M5GatherQmmNax),
            10 => Some(Self::M5GatherQmmNaxSwiglu),
            11 => Some(Self::MoeInlineRouterGateUp),
            12 => Some(Self::MoeRoutedDecodeVerify),
            _ => None,
        }
    }
}

/// Real-time GGUF `MDGG0001` / native-row Metal kernel variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum GgufKernel {
    /// Metal 3.2 register-resident column GEMV (`M in 1..=2`).
    Column = 0,
    /// Metal 3.2 universal `simdgroup_matrix<half, 8, 8>` GEMM (`M=3` or non-NAX fallback).
    SgMatrix = 1,
    /// Metal 4.0 NAX exact BF16/FP16 dequantized staged GEMM (`execution_simdgroups<4>`).
    StagedNax = 2,
    /// Metal 4.0 NAX INT8 Prefill GEMM (strict whitelist: `Q8_0`/`AF4G64`/`AF5G64`/`AF8G64`).
    StagedNaxInt8 = 3,
    /// Metal 4.0 NAX 16-row single-expert MoE GEMM (`execution_simdgroups<4>`, 1-expert views).
    MoeNax = 4,
    /// Metal 3.2 16-row single-expert MoE GEMM fallback (M1–M4 / NAX-disabled, 1-expert views).
    MoeBase = 5,
    /// Metal 3.2 native GGML row embedding gather (`IQ3_S`, `IQ4_NL`, `Q6_K`, `Q8_0`, ...).
    EmbedGather = 6,
}

impl GgufKernel {
    pub const COUNT: usize = 7;

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Column),
            1 => Some(Self::SgMatrix),
            2 => Some(Self::StagedNax),
            3 => Some(Self::StagedNaxInt8),
            4 => Some(Self::MoeNax),
            5 => Some(Self::MoeBase),
            6 => Some(Self::EmbedGather),
            _ => None,
        }
    }
}

/// Dense `0..COUNT` unified kernel dispatch identifier spanning QMM, GGUF,
/// speculative decoding, attention, recurrent GDN, NVFP4 KV, and Trellis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum KernelId {
    QmmStockQuantizedMatmul = 0,
    QmmMsg = 1,
    QmmSg8 = 2,
    QmmVkGroupSg8 = 3,
    QmmVkSwigluSg8 = 4,
    QmmRowExactQmv = 5,
    QmmRowExactQmvGroup = 6,
    QmmNaxSkinnyQmm = 7,
    QmmOqA8Nax = 8,
    QmmM5GatherQmmNax = 9,
    QmmM5GatherQmmNaxSwiglu = 10,
    QmmMoeInlineRouterGateUp = 11,
    QmmMoeRoutedDecodeVerify = 12,
    GgufColumn = 13,
    GgufSgMatrix = 14,
    GgufStagedNax = 15,
    GgufStagedNaxInt8 = 16,
    GgufMoeNax = 17,
    GgufMoeBase = 18,
    GgufEmbedGather = 19,
    TopkIndices = 20,
    DFlashSelectFused = 21,
    DFlashBlockAttn = 22,
    GdnStepFused = 23,
    QsaPrepQkMrope = 24,
    QsaVerifySdpa = 25,
    Nvfp4KvGqa8 = 26,
    Nvfp4KvGqa12 = 27,
    TrellisNax = 28,
    TrellisSimd = 29,
    // Model-specific kernels (Gemma 4, Inkling-2, PLE)
    Gemma4MoeRouterTopk = 30,
    Gemma4MoeCombine = 31,
    Gemma4LogitSoftcap = 32,
    Gemma4Geglu = 33,
    Inkling2ShortConv = 34,
    Inkling2DynamicConv = 35,
    Inkling2QkvPost = 36,
    Inkling2BandedSinkAttn = 37,
    Inkling2RouteTopk = 38,
    Inkling2Situ = 39,
    Inkling2AttnRes = 40,
    Inkling2LoopMix = 41,
    Inkling2OutputGate = 42,
    Inkling2RouterGemv = 43,
    Inkling2MoeShortConv = 44,
    Inkling2FpExperts = 45,
    PleHashGather = 46,
}

impl KernelId {
    pub const COUNT: usize = 47;

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::QmmStockQuantizedMatmul),
            1 => Some(Self::QmmMsg),
            2 => Some(Self::QmmSg8),
            3 => Some(Self::QmmVkGroupSg8),
            4 => Some(Self::QmmVkSwigluSg8),
            5 => Some(Self::QmmRowExactQmv),
            6 => Some(Self::QmmRowExactQmvGroup),
            7 => Some(Self::QmmNaxSkinnyQmm),
            8 => Some(Self::QmmOqA8Nax),
            9 => Some(Self::QmmM5GatherQmmNax),
            10 => Some(Self::QmmM5GatherQmmNaxSwiglu),
            11 => Some(Self::QmmMoeInlineRouterGateUp),
            12 => Some(Self::QmmMoeRoutedDecodeVerify),
            13 => Some(Self::GgufColumn),
            14 => Some(Self::GgufSgMatrix),
            15 => Some(Self::GgufStagedNax),
            16 => Some(Self::GgufStagedNaxInt8),
            17 => Some(Self::GgufMoeNax),
            18 => Some(Self::GgufMoeBase),
            19 => Some(Self::GgufEmbedGather),
            20 => Some(Self::TopkIndices),
            21 => Some(Self::DFlashSelectFused),
            22 => Some(Self::DFlashBlockAttn),
            23 => Some(Self::GdnStepFused),
            24 => Some(Self::QsaPrepQkMrope),
            25 => Some(Self::QsaVerifySdpa),
            26 => Some(Self::Nvfp4KvGqa8),
            27 => Some(Self::Nvfp4KvGqa12),
            28 => Some(Self::TrellisNax),
            29 => Some(Self::TrellisSimd),
            30 => Some(Self::Gemma4MoeRouterTopk),
            31 => Some(Self::Gemma4MoeCombine),
            32 => Some(Self::Gemma4LogitSoftcap),
            33 => Some(Self::Gemma4Geglu),
            34 => Some(Self::Inkling2ShortConv),
            35 => Some(Self::Inkling2DynamicConv),
            36 => Some(Self::Inkling2QkvPost),
            37 => Some(Self::Inkling2BandedSinkAttn),
            38 => Some(Self::Inkling2RouteTopk),
            39 => Some(Self::Inkling2Situ),
            40 => Some(Self::Inkling2AttnRes),
            41 => Some(Self::Inkling2LoopMix),
            42 => Some(Self::Inkling2OutputGate),
            43 => Some(Self::Inkling2RouterGemv),
            44 => Some(Self::Inkling2MoeShortConv),
            45 => Some(Self::Inkling2FpExperts),
            46 => Some(Self::PleHashGather),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_qmm(self) -> Option<QmmKernel> {
        let v = self as u8;
        if (v as usize) < QmmKernel::COUNT {
            QmmKernel::from_u8(v)
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_gguf(self) -> Option<GgufKernel> {
        let v = self as u8;
        if v >= 13 && v < 13 + GgufKernel::COUNT as u8 {
            GgufKernel::from_u8(v - 13)
        } else {
            None
        }
    }
}

impl From<QmmKernel> for KernelId {
    #[inline]
    fn from(k: QmmKernel) -> Self {
        KernelId::from_u8(k as u8).expect("valid QmmKernel discriminant")
    }
}

impl From<GgufKernel> for KernelId {
    #[inline]
    fn from(k: GgufKernel) -> Self {
        KernelId::from_u8(13 + k as u8).expect("valid GgufKernel discriminant")
    }
}

const NO_LAST: u8 = u8::MAX;

thread_local! {
    static TL_COUNTS: [Cell<u64>; KernelId::COUNT] = const { [const { Cell::new(0) }; KernelId::COUNT] };
    static TL_LAST: Cell<u8> = const { Cell::new(NO_LAST) };
    static TL_LAST_QMM: Cell<u8> = const { Cell::new(NO_LAST) };
    static TL_LAST_GGUF: Cell<u8> = const { Cell::new(NO_LAST) };
    static DISPATCH_POLICY: Cell<DispatchPolicy> = const {
        Cell::new(DispatchPolicy {
            qmm_mode: QmmDispatchMode::Normal,
            nax: NaxOverride::Auto,
        })
    };
}

static GLOBAL_COUNTS: [AtomicU64; KernelId::COUNT] =
    [const { AtomicU64::new(0) }; KernelId::COUNT];
static GLOBAL_LAST: AtomicU8 = AtomicU8::new(NO_LAST);
static GLOBAL_LAST_QMM: AtomicU8 = AtomicU8::new(NO_LAST);
static GLOBAL_LAST_GGUF: AtomicU8 = AtomicU8::new(NO_LAST);

/// Records a dispatch for `id` in both thread-local and process-wide counters.
#[inline]
pub(crate) fn record_dispatch(id: KernelId) {
    let idx = id.index();
    let raw = id as u8;
    TL_COUNTS.with(|c| {
        let cell = &c[idx];
        cell.set(cell.get().saturating_add(1));
    });
    TL_LAST.with(|l| l.set(raw));
    GLOBAL_COUNTS[idx].fetch_add(1, Ordering::Relaxed);
    GLOBAL_LAST.store(raw, Ordering::Relaxed);

    if let Some(qmm) = id.as_qmm() {
        let qr = qmm as u8;
        TL_LAST_QMM.with(|l| l.set(qr));
        GLOBAL_LAST_QMM.store(qr, Ordering::Relaxed);
    } else if let Some(gguf) = id.as_gguf() {
        let gr = gguf as u8;
        TL_LAST_GGUF.with(|l| l.set(gr));
        GLOBAL_LAST_GGUF.store(gr, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn record_qmm(kernel: QmmKernel) {
    record_dispatch(kernel.into());
}

#[inline]
pub(crate) fn record_gguf(kernel: GgufKernel) {
    record_dispatch(kernel.into());
}

/// Snapshot delta of kernel dispatches captured by [`DispatchProbe`] or
/// [`capture_dispatches`] / [`try_capture_dispatches`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DispatchReport {
    counts: [u64; KernelId::COUNT],
    last: Option<KernelId>,
    last_qmm: Option<QmmKernel>,
    last_gguf: Option<GgufKernel>,
}

impl Default for DispatchReport {
    fn default() -> Self {
        Self {
            counts: [0; KernelId::COUNT],
            last: None,
            last_qmm: None,
            last_gguf: None,
        }
    }
}

impl DispatchReport {
    /// Total dispatches recorded for `kernel` within the capture window.
    #[inline]
    pub fn count(&self, kernel: impl Into<KernelId>) -> u64 {
        self.counts[kernel.into().index()]
    }

    /// Returns `true` if `kernel` fired at least once within the capture window.
    #[inline]
    pub fn fired(&self, kernel: impl Into<KernelId>) -> bool {
        self.count(kernel) > 0
    }

    /// Most recent kernel dispatched within the capture window, if any.
    #[inline]
    pub fn last(&self) -> Option<KernelId> {
        self.last
    }

    /// Most recent [`QmmKernel`] dispatched within the capture window, if any.
    #[inline]
    pub fn last_qmm(&self) -> Option<QmmKernel> {
        self.last_qmm
    }

    /// Most recent [`GgufKernel`] dispatched within the capture window, if any.
    #[inline]
    pub fn last_gguf(&self) -> Option<GgufKernel> {
        self.last_gguf
    }

    /// Sum of all dispatches across every [`KernelId`] in the capture window.
    #[inline]
    pub fn total(&self) -> u64 {
        self.counts.iter().copied().sum()
    }
}

impl<K: Into<KernelId> + Copy> Index<K> for DispatchReport {
    type Output = u64;

    #[inline]
    fn index(&self, index: K) -> &Self::Output {
        &self.counts[index.into().index()]
    }
}

/// Non-destructive delta probe capturing kernel dispatches between start and
/// [`Self::finish`] without clearing shared counters.
pub struct DispatchProbe {
    baseline: [u64; KernelId::COUNT],
    process_wide: bool,
    prev_last: u8,
    prev_last_qmm: u8,
    prev_last_gguf: u8,
    finished: bool,
}

impl DispatchProbe {
    /// Starts a thread-local dispatch capture window on the current thread.
    pub fn start() -> Self {
        let mut baseline = [0u64; KernelId::COUNT];
        TL_COUNTS.with(|c| {
            for (slot, cell) in baseline.iter_mut().zip(c.iter()) {
                *slot = cell.get();
            }
        });
        let prev_last = TL_LAST.with(|l| l.replace(NO_LAST));
        let prev_last_qmm = TL_LAST_QMM.with(|l| l.replace(NO_LAST));
        let prev_last_gguf = TL_LAST_GGUF.with(|l| l.replace(NO_LAST));
        Self {
            baseline,
            process_wide: false,
            prev_last,
            prev_last_qmm,
            prev_last_gguf,
            finished: false,
        }
    }

    /// Starts a process-wide atomic capture window observing all threads
    /// (including work routed onto [`crate::runtime::MlxGpuExecutor`]).
    pub fn process_wide() -> Self {
        let mut baseline = [0u64; KernelId::COUNT];
        for (slot, counter) in baseline.iter_mut().zip(GLOBAL_COUNTS.iter()) {
            *slot = counter.load(Ordering::Relaxed);
        }
        Self {
            baseline,
            process_wide: true,
            prev_last: NO_LAST,
            prev_last_qmm: NO_LAST,
            prev_last_gguf: NO_LAST,
            finished: false,
        }
    }

    fn restore_thread_local_last(&self) {
        if self.process_wide {
            return;
        }
        TL_LAST.with(|l| {
            if l.get() == NO_LAST {
                l.set(self.prev_last);
            }
        });
        TL_LAST_QMM.with(|l| {
            if l.get() == NO_LAST {
                l.set(self.prev_last_qmm);
            }
        });
        TL_LAST_GGUF.with(|l| {
            if l.get() == NO_LAST {
                l.set(self.prev_last_gguf);
            }
        });
    }

    /// Ends the capture window and returns the exact dispatch delta.
    pub fn finish(mut self) -> DispatchReport {
        self.finished = true;
        let mut counts = [0u64; KernelId::COUNT];
        if self.process_wide {
            for ((out, counter), base) in counts
                .iter_mut()
                .zip(GLOBAL_COUNTS.iter())
                .zip(self.baseline.iter())
            {
                *out = counter.load(Ordering::Relaxed).saturating_sub(*base);
            }
            let last = KernelId::from_u8(GLOBAL_LAST.load(Ordering::Relaxed))
                .filter(|&k| counts[k.index()] > 0);
            let last_qmm = QmmKernel::from_u8(GLOBAL_LAST_QMM.load(Ordering::Relaxed))
                .filter(|&k| counts[KernelId::from(k).index()] > 0);
            let last_gguf = GgufKernel::from_u8(GLOBAL_LAST_GGUF.load(Ordering::Relaxed))
                .filter(|&k| counts[KernelId::from(k).index()] > 0);
            DispatchReport {
                counts,
                last,
                last_qmm,
                last_gguf,
            }
        } else {
            TL_COUNTS.with(|c| {
                for ((out, cell), base) in counts
                    .iter_mut()
                    .zip(c.iter())
                    .zip(self.baseline.iter())
                {
                    *out = cell.get().saturating_sub(*base);
                }
            });
            let cur_last = TL_LAST.with(Cell::get);
            let cur_last_qmm = TL_LAST_QMM.with(Cell::get);
            let cur_last_gguf = TL_LAST_GGUF.with(Cell::get);
            self.restore_thread_local_last();
            DispatchReport {
                counts,
                last: KernelId::from_u8(cur_last),
                last_qmm: QmmKernel::from_u8(cur_last_qmm),
                last_gguf: GgufKernel::from_u8(cur_last_gguf),
            }
        }
    }
}

impl Drop for DispatchProbe {
    fn drop(&mut self) {
        if !self.finished {
            self.restore_thread_local_last();
        }
    }
}

/// Runs `f` inside a thread-local [`DispatchProbe`] window and returns `(output, report)`.
pub fn capture_dispatches<F, R>(f: F) -> (R, DispatchReport)
where
    F: FnOnce() -> R,
{
    let probe = DispatchProbe::start();
    let out = f();
    let report = probe.finish();
    (out, report)
}

/// Fallible counterpart to [`capture_dispatches`], returning `Err(e)` cleanly
/// while preserving any enclosing probe's `last` markers on early return.
pub fn try_capture_dispatches<F, R, E>(f: F) -> Result<(R, DispatchReport), E>
where
    F: FnOnce() -> Result<R, E>,
{
    let probe = DispatchProbe::start();
    let out = f()?;
    let report = probe.finish();
    Ok((out, report))
}

/// Thread-local dispatch policy for quantized matrix multiplications.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QmmDispatchMode {
    /// Standard decode & prefill dispatch (enables `oq_a8_nax` on M5/M6 `M >= 128`).
    #[default]
    Normal,
    /// Speculative verification fast-path dispatch (`msg`, `sg8`, `vk_group_sg8`,
    /// `vk_swiglu_sg8`, `nax_skinny_qmm`, `oq_a8_nax`).
    VerifyFast,
    /// Row-exact speculative verification (`row_exact_qmv`), guaranteeing every row
    /// matches `M=1` serial decode `quantized_matmul` bit-for-bit.
    VerifyRowExact,
}

/// Thread-local override controlling whether Metal 4.0 NAX paths are eligible.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NaxOverride {
    /// Follow host hardware probing (and `RUMLX_FORCE_DISABLE_NAX` env var if set).
    #[default]
    Auto,
    /// Force universal Metal 3.2 base kernels on the current thread (zero env-var races).
    ForceBaseMetal32,
}

/// Combined thread-local dispatch policy controlling QMM routing and NAX eligibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DispatchPolicy {
    pub qmm_mode: QmmDispatchMode,
    pub nax: NaxOverride,
}

struct PolicyResetGuard {
    prev: DispatchPolicy,
}

impl Drop for PolicyResetGuard {
    fn drop(&mut self) {
        DISPATCH_POLICY.with(|c| c.set(self.prev));
    }
}

/// Returns the active thread-local [`DispatchPolicy`].
#[inline]
pub fn current_dispatch_policy() -> DispatchPolicy {
    DISPATCH_POLICY.with(Cell::get)
}

/// Returns the active thread-local [`QmmDispatchMode`].
#[inline]
pub fn current_qmm_dispatch_mode() -> QmmDispatchMode {
    current_dispatch_policy().qmm_mode
}

/// Returns the active thread-local [`NaxOverride`].
#[inline]
pub fn current_nax_override() -> NaxOverride {
    current_dispatch_policy().nax
}

/// Runs `f` with the thread-local [`DispatchPolicy`] set to `policy`, restoring
/// the previous policy via RAII even on panic or early `?` return.
pub fn with_dispatch_policy<F, R>(policy: DispatchPolicy, f: F) -> R
where
    F: FnOnce() -> R,
{
    let prev = DISPATCH_POLICY.with(|c| c.replace(policy));
    let _guard = PolicyResetGuard { prev };
    f()
}

/// Runs `f` with the thread-local [`QmmDispatchMode`] armed to `mode` while
/// preserving the current [`NaxOverride`], restoring via RAII on unwind.
pub fn with_qmm_dispatch_mode<F, R>(mode: QmmDispatchMode, f: F) -> R
where
    F: FnOnce() -> R,
{
    let mut next = current_dispatch_policy();
    next.qmm_mode = mode;
    with_dispatch_policy(next, f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_wide_last_matches_window_counts() {
        record_qmm(QmmKernel::Msg);
        record_gguf(GgufKernel::Column);

        let report = DispatchProbe::process_wide().finish();
        if let Some(k) = report.last() {
            assert!(report.count(k) > 0);
        }
        if let Some(q) = report.last_qmm() {
            assert!(report.count(q) > 0);
        }
        if let Some(g) = report.last_gguf() {
            assert!(report.count(g) > 0);
        }
        if report.total() == 0 {
            assert_eq!(report.last(), None);
            assert_eq!(report.last_qmm(), None);
            assert_eq!(report.last_gguf(), None);
        }
    }
}
