//! Low-level `oQh v2` FITQ 16x16 Trellis code definitions, exact CPU reference
//! decoder/repacker, and Metal 3.2 / Metal 4.0 NAX primitive dispatch helpers.
//!
//! All 7 FITQ trellis codes (`T2`, `T2p5`, `T3`, `T3p5`, `T4`, `T5`, `T6`) share
//! `rot_out = 128` and `rot_in = min(K & -K, 4096)`.
//! Row scale `tq_rscale` ALREADY includes FITQ `UNIT[code]` — NEVER multiply by
//! `UNIT[code]` again.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::primitives::{
    trellis_dense_gemm_prim, trellis_dense_gemv_prim, trellis_dequant_prim,
    trellis_moe_act_rotate_prim, trellis_moe_combine_prim, trellis_moe_decode_dn_prim,
    trellis_moe_decode_gu_prim, trellis_moe_gemm_prim, trellis_moe_plan_prim, trellis_rotate_prim,
};
use crate::runtime::has_metal4_nax;

/// Output Hadamard rotation width (fixed at 128 for all FITQ 16x16 Trellis codes).
pub const TRELLIS_ROT_OUT: i32 = 128;

/// Maximum rows for the fused dense decode GEMV kernel (`M in 1..=4`).
pub const TRELLIS_DECODE_MAX_M: i32 = 4;

/// Maximum rows for the fused MoE decode kernel (`M <= 64`).
pub const TRELLIS_MOE_DECODE_ROWS: i32 = 64;

const SYAV_K: [u32; 4] = [0x229C_08B7, 0x1721_C301, 0x1CBE_79B1, 0xEF93_FDED];
const STEP_K0: [u32; 4] = [0xA4B0_A0D3, 0x56A3_8BFB, 0x67BC_822D, 0xED74_4423];
const STEP_K1: [u32; 4] = [0xCA26_0199, 0xE0A3_BAE7, 0x3054_1CA5, 0x6764_AA37];

static TRELLIS_NAX_DISPATCH_COUNT: AtomicU64 = AtomicU64::new(0);
static TRELLIS_SIMD_DISPATCH_COUNT: AtomicU64 = AtomicU64::new(0);

/// Returns the number of Metal 4 NAX Trellis GEMM dispatches since last reset.
pub fn trellis_nax_dispatch_count() -> u64 {
    TRELLIS_NAX_DISPATCH_COUNT.load(Ordering::Relaxed)
}

/// Returns the number of Metal 3.2 SIMD Trellis GEMM dispatches since last reset.
pub fn trellis_simd_dispatch_count() -> u64 {
    TRELLIS_SIMD_DISPATCH_COUNT.load(Ordering::Relaxed)
}

/// Resets Trellis NAX/SIMD dispatch telemetry counters.
pub fn reset_trellis_dispatch_counts() {
    TRELLIS_NAX_DISPATCH_COUNT.store(0, Ordering::Relaxed);
    TRELLIS_SIMD_DISPATCH_COUNT.store(0, Ordering::Relaxed);
}

/// Computes the FITQ input Hadamard block width `rot_in = min(K & -K, 4096)`.
#[inline]
pub const fn trellis_rot_in_for(k: i32) -> i32 {
    let lsb = k.isolate_lowest_one();
    if lsb < 4096 { lsb } else { 4096 }
}

/// All 7 FITQ 16x16 Trellis codebook formats (`t2` .. `t6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrellisCode {
    /// 2.0 bpw SyAv (`W = 16` u32 words / 16x16 tile).
    T2 = 0,
    /// 2.5 bpw SyAv (`W = 20` u32 words / 16x16 tile).
    T2p5 = 1,
    /// 3.0 bpw SyAv (`W = 24` u32 words / 16x16 tile).
    T3 = 2,
    /// 3.5 bpw split-step (`W = 28` u32 words / 16x16 tile).
    T3p5 = 3,
    /// 4.0 bpw split-step (`W = 32` u32 words / 16x16 tile).
    T4 = 4,
    /// 5.0 bpw split-step (`W = 40` u32 words / 16x16 tile).
    T5 = 5,
    /// 6.0 bpw split-step (`W = 48` u32 words / 16x16 tile).
    T6 = 6,
}

impl TrellisCode {
    pub const ALL: [Self; 7] = [
        Self::T2,
        Self::T2p5,
        Self::T3,
        Self::T3p5,
        Self::T4,
        Self::T5,
        Self::T6,
    ];

    #[inline]
    pub const fn code_id(self) -> i32 {
        self as i32
    }

    pub fn from_code_id(id: i32) -> Result<Self, MlxError> {
        match id {
            0 => Ok(Self::T2),
            1 => Ok(Self::T2p5),
            2 => Ok(Self::T3),
            3 => Ok(Self::T3p5),
            4 => Ok(Self::T4),
            5 => Ok(Self::T5),
            6 => Ok(Self::T6),
            _ => Err(MlxError::InvalidArg(format!(
                "invalid TrellisCode id={id} (expected 0..=6)"
            ))),
        }
    }

    /// Number of 32-bit words per 16x16 trellis tile (`W in {16, 20, 24, 28, 32, 40, 48}`).
    #[inline]
    pub const fn words_per_tile(self) -> i32 {
        match self {
            Self::T2 => 16,
            Self::T2p5 => 20,
            Self::T3 => 24,
            Self::T3p5 => 28,
            Self::T4 => 32,
            Self::T5 => 40,
            Self::T6 => 48,
        }
    }

    pub fn from_words_per_tile(w: i32) -> Result<Self, MlxError> {
        match w {
            16 => Ok(Self::T2),
            20 => Ok(Self::T2p5),
            24 => Ok(Self::T3),
            28 => Ok(Self::T3p5),
            32 => Ok(Self::T4),
            40 => Ok(Self::T5),
            48 => Ok(Self::T6),
            _ => Err(MlxError::InvalidArg(format!(
                "unsupported FITQ words_per_tile={w} (expected 16,20,24,28,32,40,48)"
            ))),
        }
    }

    /// Infers the FITQ code from repacked `tq_words` last dimension (`cols = K * W / 256`).
    pub fn from_repacked_cols(k: i32, cols: i32) -> Result<Self, MlxError> {
        if k <= 0 || cols <= 0 || (cols as i64 * 256) % (k as i64) != 0 {
            return Err(MlxError::ShapeMismatch(format!(
                "invalid Trellis tq_words cols={cols} for K={k}"
            )));
        }
        let w = ((cols as i64 * 256) / (k as i64)) as i32;
        Self::from_words_per_tile(w)
    }

    /// Exact FITQ byte centre subtracted from decoded `uchar` bytes `[0..=255]`.
    #[inline]
    pub const fn centre(self) -> f32 {
        match self {
            Self::T2 | Self::T2p5 | Self::T3 => 32347.0 / 256.0,
            Self::T3p5 => 21.0,
            Self::T4 => 28.5,
            Self::T5 => 114.5,
            Self::T6 => 112.5,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::T2 => "t2",
            Self::T2p5 => "t2p5",
            Self::T3 => "t3",
            Self::T3p5 => "t3p5",
            Self::T4 => "t4",
            Self::T5 => "t5",
            Self::T6 => "t6",
        }
    }

    pub fn parse(s: &str) -> Result<Self, MlxError> {
        match s.to_ascii_lowercase().as_str() {
            "t2" => Ok(Self::T2),
            "t2p5" => Ok(Self::T2p5),
            "t3" => Ok(Self::T3),
            "t3p5" => Ok(Self::T3p5),
            "t4" => Ok(Self::T4),
            "t5" => Ok(Self::T5),
            "t6" => Ok(Self::T6),
            _ => Err(MlxError::InvalidArg(format!(
                "unsupported Trellis code: '{s}'"
            ))),
        }
    }

    #[inline]
    const fn is_step(self) -> bool {
        matches!(self, Self::T3p5 | Self::T4 | Self::T5 | Self::T6)
    }

    #[inline]
    const fn step_params(self) -> (usize, usize, usize, usize, u32, u32) {
        // (F, KS, LBITS, NN, SC, DELTA)
        match self {
            Self::T3p5 => (2, 6, 24, 2, 1, 4),
            Self::T4 => (2, 8, 32, 3, 1, 4),
            Self::T5 => (3, 8, 32, 3, 4, 7),
            Self::T6 => (4, 8, 32, 3, 4, 3),
            _ => (0, 0, 0, 0, 0, 0),
        }
    }

    #[inline]
    const fn syav_ks(self) -> usize {
        match self {
            Self::T2 => 8,
            Self::T2p5 => 10,
            Self::T3 => 12,
            _ => 0,
        }
    }

    /// Exact CPU FITQ decoder mapping tile-major words `[num_tiles * W]` -> tile-major
    /// decoded unsigned bytes `[num_tiles * 256]`, bit-identical to `trellis_codes.h`.
    pub fn decode_fitq_tile_bytes(self, fitq_words: &[u32]) -> Vec<u8> {
        let nw = self.words_per_tile() as usize;
        assert_eq!(fitq_words.len() % nw, 0);
        let num_tiles = fitq_words.len() / nw;
        let mut out = vec![0u8; num_tiles * 256];

        for tile in 0..num_tiles {
            let t = &fitq_words[tile * nw..(tile + 1) * nw];
            // Build the 4 row-groups matching `codes.py:repack`
            let mut groups: [Vec<u32>; 4] = Default::default();
            if self.is_step() {
                let (f_bits, ks, _, _, _, _) = self.step_params();
                let nf = 2 * f_bits;
                let nc = ks / 2;
                let wc = 2 * ks;
                for (g, grp) in groups.iter_mut().enumerate() {
                    grp.reserve(nf + nc);
                    for i in 0..nf {
                        grp.push(t[wc + nf * g + i]);
                    }
                    for i in 0..nc {
                        grp.push(t[nc * g + i]);
                    }
                }
            } else {
                let wg = nw / 4;
                for (g, grp) in groups.iter_mut().enumerate() {
                    grp.extend_from_slice(&t[wg * g..wg * (g + 1)]);
                }
            }

            let tile_out = &mut out[tile * 256..(tile + 1) * 256];
            for g in 0..4 {
                let prev = &groups[(g + 3) & 3];
                let pv = *prev.last().unwrap();
                let grp = &groups[g];
                let c = [grp[0], grp[1], grp[2], grp[3]];
                let e = &grp[4..];
                for ql in 0..16 {
                    let d = self.decode_quad_u32(ql, pv, c, e);
                    let row = 4 * g + (ql >> 2);
                    let col0 = 4 * (ql & 3);
                    let bytes = d.to_le_bytes();
                    tile_out[row * 16 + col0..row * 16 + col0 + 4].copy_from_slice(&bytes);
                }
            }
        }
        out
    }

    fn decode_quad_u32(self, ql: usize, pv: u32, c: [u32; 4], e: &[u32]) -> u32 {
        if !self.is_step() {
            let ks = self.syav_ks();
            let mut words = [0u32; 8];
            words[0] = pv;
            words[1] = c[0];
            words[2] = c[1];
            words[3] = c[2];
            words[4] = c[3];
            for (i, &ev) in e.iter().enumerate() {
                words[5 + i] = ev;
            }
            let st = ks * (ql + 1);
            let i0 = st >> 5;
            let r = (st & 31) as u32;
            let win = if r == 0 {
                words[i0]
            } else {
                (words[i0] << r) | (words[i0 + 1] >> (32 - r))
            };
            let r1 = win.wrapping_mul(SYAV_K[ql & 3]);
            (r1 & 0x8787_8787).wrapping_mul(0x11).wrapping_add(r1)
        } else {
            let (f_bits, ks, lbits, nn, sc, delta) = self.step_params();
            let nf = 2 * f_bits;
            let mut fine_words = [0u32; 8];
            fine_words[0] = c[0];
            fine_words[1] = c[1];
            fine_words[2] = c[2];
            fine_words[3] = c[3];
            let extra_fine = nf.saturating_sub(4);
            fine_words[4..(4 + extra_fine)].copy_from_slice(&e[..extra_fine]);
            let mut coarse = [0u32; 8];
            coarse[0] = pv;
            let nc = ks / 2;
            coarse[1..(1 + nc)].copy_from_slice(&e[(nf - 4)..(nf - 4 + nc)]);
            let st = ks * (ql + 1);
            let i0 = st >> 5;
            let r = (st & 31) as u32;
            let mut xw = if r == 0 {
                coarse[i0]
            } else {
                (coarse[i0] << r) | (coarse[i0 + 1] >> (32 - r))
            };
            if lbits < 32 {
                xw &= (1u32 << lbits) - 1;
            }
            let p = ql & 3;
            let ak = xw.wrapping_mul(STEP_K0[p]);
            let mut cval = ak.wrapping_sub(15u32.wrapping_mul((ak >> 4) & 0x0F0F_0F0F));
            if nn == 3 {
                let bk = xw.wrapping_mul(STEP_K1[p]);
                cval = cval.wrapping_add(bk & 0x0F0F_0F0F);
            }
            if f_bits == 2 {
                let fw = fine_words[ql >> 2];
                let sh = 2 * (ql & 3);
                let fine4 = match sh {
                    0 => (fw << 2) & 0x0C0C_0C0C,
                    2 => fw & 0x0C0C_0C0C,
                    4 => (fw >> 2) & 0x0C0C_0C0C,
                    _ => (fw >> 4) & 0x0C0C_0C0C,
                };
                cval.wrapping_add(fine4)
            } else if f_bits == 4 {
                let fw = fine_words[ql >> 1];
                let fine = if (ql & 1) != 0 {
                    (fw >> 4) & 0x0F0F_0F0F
                } else {
                    fw & 0x0F0F_0F0F
                };
                cval.wrapping_mul(sc)
                    .wrapping_add(fine.wrapping_mul(delta))
            } else {
                let g8 = ql >> 3;
                let sl = ql & 7;
                let b0 = fine_words[3 * g8];
                let b1 = fine_words[3 * g8 + 1];
                let b2 = fine_words[3 * g8 + 2];
                let fine = match sl {
                    0 => b0 & 0x0707_0707,
                    1 => (b0 >> 3) & 0x0707_0707,
                    2 => b1 & 0x0707_0707,
                    3 => (b1 >> 3) & 0x0707_0707,
                    4 => b2 & 0x0707_0707,
                    5 => (b2 >> 3) & 0x0707_0707,
                    6 => ((b0 >> 6) & 0x0303_0303) | ((b1 >> 4) & 0x0404_0404),
                    _ => ((b1 >> 7) & 0x0101_0101) | ((b2 >> 5) & 0x0606_0606),
                };
                cval.wrapping_mul(sc)
                    .wrapping_add(fine.wrapping_mul(delta))
            }
        }
    }

    /// Repacks FITQ tile-major words `[n/16, k/16, W]` into the kernel's 32-tile column-group
    /// `uint4`-leading layout (`codes.py:repack`).
    pub fn repack_words(self, fitq_words: &[u32], n: usize, k: usize) -> Vec<u32> {
        let nw = self.words_per_tile() as usize;
        let w4 = nw / 4;
        assert_eq!(n % 16, 0);
        assert_eq!(k % 16, 0);
        let nr = n / 16;
        let nc_tiles = k / 16;
        assert_eq!(fitq_words.len(), nr * nc_tiles * nw);

        let mut order = Vec::with_capacity(nw);
        let mut groups: [Vec<usize>; 4] = Default::default();
        if self.is_step() {
            let (f_bits, ks, _, _, _, _) = self.step_params();
            let nf = 2 * f_bits;
            let nc = ks / 2;
            let wc = 2 * ks;
            for (g, grp) in groups.iter_mut().enumerate() {
                for i in 0..nf {
                    grp.push(wc + nf * g + i);
                }
                for i in 0..nc {
                    grp.push(nc * g + i);
                }
            }
        } else {
            let wg = nw / 4;
            for (g, grp) in groups.iter_mut().enumerate() {
                for i in 0..wg {
                    grp.push(wg * g + i);
                }
            }
        }
        for grp in &groups {
            order.extend_from_slice(&grp[..4]);
        }
        for grp in &groups {
            order.extend_from_slice(&grp[4..]);
        }
        assert_eq!(order.len(), nw);

        let full_groups = nc_tiles / 32;
        let rem = nc_tiles % 32;
        let mut out = Vec::with_capacity(fitq_words.len());

        for r in 0..nr {
            // Full 32-tile column groups
            for cg in 0..full_groups {
                for q4 in 0..w4 {
                    for c_in_g in 0..32 {
                        let tc = cg * 32 + c_in_g;
                        let base = (r * nc_tiles + tc) * nw;
                        for lane4 in 0..4 {
                            out.push(fitq_words[base + order[q4 * 4 + lane4]]);
                        }
                    }
                }
            }
            // Tail group (< 32 tiles) when k % 512 != 0
            if rem > 0 {
                for q4 in 0..w4 {
                    for c_in_g in 0..rem {
                        let tc = full_groups * 32 + c_in_g;
                        let base = (r * nc_tiles + tc) * nw;
                        for lane4 in 0..4 {
                            out.push(fitq_words[base + order[q4 * 4 + lane4]]);
                        }
                    }
                }
            }
        }
        out
    }
}

/// MoE activation applied between Trellis `gate_up` and `down`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrellisActivation {
    /// Standard SwiGLU: `silu(g) * u`.
    SiLU,
    /// DeepSeek-V4.1 clamped SwiGLU: `silu(min(g, limit)) * clamp(u, -limit, limit)`.
    ClampedSiLU { limit: f32 },
    /// Inkling2 SiTU: `beta * tanh(g / beta) / (1 + exp(-g)) * (linear_beta * tanh(u / linear_beta))`.
    SiTU { beta: f32, linear_beta: f32 },
}

impl TrellisActivation {
    #[inline]
    pub const fn to_kernel_args(self) -> (i32, f32, f32) {
        match self {
            Self::SiLU => (0, 0.0, 0.0),
            Self::ClampedSiLU { limit } => (1, limit, 0.0),
            Self::SiTU { beta, linear_beta } => (2, beta, linear_beta),
        }
    }
}

pub(crate) fn dtype_to_trellis_out_code(dt: Dtype) -> Result<i32, MlxError> {
    match dt {
        Dtype::BFloat16 => Ok(0),
        Dtype::Float16 => Ok(1),
        Dtype::Float32 => Ok(2),
        other => Err(MlxError::InvalidArg(format!(
            "unsupported Trellis MoE output dtype {other} (expected BF16/FP16/F32)"
        ))),
    }
}

/// Dense decode GEMV (`1 <= M <= 4`) using `rumlx_trellis_dense_gemv`.
#[allow(clippy::too_many_arguments)]
pub fn trellis_dense_gemv(
    words: &MlxArray,
    x: &MlxArray,
    isign: &MlxArray,
    osign: &MlxArray,
    rs_decode: &MlxArray,
    code: TrellisCode,
    n_out: i32,
    k_in: i32,
    rot_in: i32,
) -> Result<MlxArray, MlxError> {
    trellis_dense_gemv_prim(
        words,
        x,
        isign,
        osign,
        rs_decode,
        code.code_id(),
        n_out,
        k_in,
        rot_in,
    )
}

/// Prefill input rotation (`x [M, K] bf16 -> (xr [pad_m, K] fp16, xsum [pad_m, K/XG] f32)`).
pub fn trellis_rotate(
    x: &MlxArray,
    isign: &MlxArray,
    rot_in: i32,
    pad_m: i32,
) -> Result<(MlxArray, MlxArray), MlxError> {
    trellis_rotate_prim(x, isign, rot_in, pad_m)
}

/// Dense prefill GEMM: dispatches Metal 4.0 NAX runtime JIT on M5+ (`has_metal4_nax()`)
/// and seamlessly falls back to Metal 3.2 `trellis_v2.metal` on M1–M4 or when
/// `RUMLX_FORCE_DISABLE_NAX=1`.
#[allow(clippy::too_many_arguments)]
pub fn trellis_dense_gemm(
    words: &MlxArray,
    xr: &MlxArray,
    xsum: &MlxArray,
    rs_prefill: &MlxArray,
    osign: &MlxArray,
    code: TrellisCode,
    m_rows: i32,
    n_out: i32,
    k_in: i32,
    rot_in: i32,
) -> Result<MlxArray, MlxError> {
    let use_nax = has_metal4_nax();
    if use_nax {
        TRELLIS_NAX_DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
    } else {
        TRELLIS_SIMD_DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
    }
    trellis_dense_gemm_prim(
        words,
        xr,
        xsum,
        rs_prefill,
        osign,
        code.code_id(),
        m_rows,
        n_out,
        k_in,
        rot_in,
        use_nax,
    )
}

/// Dense weight dequantize (`[N, K]` BF16) via `rumlx_trellis_expand` + `rumlx_trellis_unrotate`.
#[allow(clippy::too_many_arguments)]
pub fn trellis_dequant(
    words: &MlxArray,
    rs_prefill: &MlxArray,
    isign: &MlxArray,
    osign: &MlxArray,
    code: TrellisCode,
    n_out: i32,
    k_in: i32,
    rot_in: i32,
) -> Result<MlxArray, MlxError> {
    trellis_dequant_prim(
        words,
        rs_prefill,
        isign,
        osign,
        code.code_id(),
        n_out,
        k_in,
        rot_in,
    )
}

/// MoE decode gate+up (`M <= 64`).
#[allow(clippy::too_many_arguments)]
pub fn trellis_moe_decode_gu(
    w_view1: &MlxArray,
    rs: &MlxArray,
    os: &MlxArray,
    wsh: &MlxArray,
    isg: &MlxArray,
    x: &MlxArray,
    inds: &MlxArray,
    gw: &MlxArray,
    code: TrellisCode,
    shared_code: TrellisCode,
    hidden: i32,
    inter: i32,
    num_experts: i32,
    top_k: i32,
    has_shared: bool,
) -> Result<MlxArray, MlxError> {
    trellis_moe_decode_gu_prim(
        w_view1,
        rs,
        os,
        wsh,
        isg,
        x,
        inds,
        gw,
        code.code_id(),
        shared_code.code_id(),
        hidden,
        inter,
        num_experts,
        top_k,
        has_shared,
    )
}

/// MoE decode down (`M <= 64`, `sum_slots = true` sums into `[M, H]`, `false` returns slots/parts).
#[allow(clippy::too_many_arguments)]
pub fn trellis_moe_decode_dn(
    w_view1: &MlxArray,
    rs: &MlxArray,
    os: &MlxArray,
    isx: &MlxArray,
    wsh: &MlxArray,
    parts: &MlxArray,
    inds: &MlxArray,
    scores: &MlxArray,
    residual: Option<&MlxArray>,
    code: TrellisCode,
    shared_code: TrellisCode,
    hidden: i32,
    inter: i32,
    num_experts: i32,
    top_k: i32,
    has_shared: bool,
    sum_slots: bool,
    activation: TrellisActivation,
    out_dtype: Dtype,
) -> Result<MlxArray, MlxError> {
    let (act_kind, act_p0, act_p1) = activation.to_kernel_args();
    let odt = dtype_to_trellis_out_code(out_dtype)?;
    trellis_moe_decode_dn_prim(
        w_view1,
        rs,
        os,
        isx,
        wsh,
        parts,
        inds,
        scores,
        residual,
        code.code_id(),
        shared_code.code_id(),
        hidden,
        inter,
        num_experts,
        top_k,
        has_shared,
        sum_slots,
        act_kind,
        act_p0,
        act_p1,
        odt,
    )
}

/// MoE prefill tile planner.
pub fn trellis_moe_plan(
    order: &MlxArray,
    flat: &MlxArray,
    num_experts: i32,
    bm: i32,
    p_rows: i32,
    tmax: i32,
) -> Result<(MlxArray, MlxArray), MlxError> {
    trellis_moe_plan_prim(order, flat, num_experts, bm, p_rows, tmax)
}

/// MoE prefill activation + per-expert input rotation.
#[allow(clippy::too_many_arguments)]
pub fn trellis_moe_act_rotate(
    gu: &MlxArray,
    order: &MlxArray,
    flat: &MlxArray,
    isx: &MlxArray,
    p_rows: i32,
    inter: i32,
    rot_dn: i32,
    num_experts: i32,
    has_shared: bool,
    activation: TrellisActivation,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let (act_kind, act_p0, act_p1) = activation.to_kernel_args();
    trellis_moe_act_rotate_prim(
        gu,
        order,
        flat,
        isx,
        p_rows,
        inter,
        rot_dn,
        num_experts,
        has_shared,
        act_kind,
        act_p0,
        act_p1,
    )
}

/// MoE prefill gather GEMM (dispatches Metal 4 NAX on M5+ or Metal 3.2 SIMD fallback).
#[allow(clippy::too_many_arguments)]
pub fn trellis_moe_gemm(
    w_view1: &MlxArray,
    wsh: &MlxArray,
    x: &MlxArray,
    xsum: &MlxArray,
    rs: &MlxArray,
    rssh: &MlxArray,
    os: &MlxArray,
    ossh: &MlxArray,
    tiles: &MlxArray,
    order: &MlxArray,
    scores: &MlxArray,
    sgl: &MlxArray,
    code: TrellisCode,
    shared_code: TrellisCode,
    n_out: i32,
    k_in: i32,
    rot_in: i32,
    num_experts: i32,
    topk1: i32,
    has_shared: bool,
    is_down: bool,
    bm: i32,
    p_rows: i32,
) -> Result<MlxArray, MlxError> {
    let use_nax = has_metal4_nax();
    if use_nax {
        TRELLIS_NAX_DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
    } else {
        TRELLIS_SIMD_DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
    }
    trellis_moe_gemm_prim(
        w_view1,
        wsh,
        x,
        xsum,
        rs,
        rssh,
        os,
        ossh,
        tiles,
        order,
        scores,
        sgl,
        code.code_id(),
        shared_code.code_id(),
        n_out,
        k_in,
        rot_in,
        num_experts,
        topk1,
        has_shared,
        is_down,
        bm,
        p_rows,
        use_nax,
    )
}

/// MoE prefill combine (`residual + sum_k contrib[inv[t, k]]`).
pub fn trellis_moe_combine(
    residual: Option<&MlxArray>,
    contrib: &MlxArray,
    inv: &MlxArray,
    m_rows: i32,
    hidden: i32,
    topk1: i32,
    out_dtype: Dtype,
) -> Result<MlxArray, MlxError> {
    let odt = dtype_to_trellis_out_code(out_dtype)?;
    trellis_moe_combine_prim(residual, contrib, inv, m_rows, hidden, topk1, odt)
}
