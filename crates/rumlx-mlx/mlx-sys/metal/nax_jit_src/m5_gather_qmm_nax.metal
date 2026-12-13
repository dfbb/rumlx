// Runtime-JIT Metal 4.0 NAX segmented single-expert MoE gather_qmm kernel
// (`m5_gather_qmm_nax`), supporting:
//   - Single-expert segmented row tiles (`BM in {64, 96, 128}`) via 1-TG pre-pass
//   - Segmented (`SCHED=0`) and double-buffered (`SCHED=1`) schedules
//   - Fused SwiGLU epilogue (`EPI=1`) with paired `[gate; up]` weight loading
//   - Zero-copy `row_map` activation indirection (`MAP=1`) eliminating `[T*k, 1, K]` copies
//   - Safe `K % 64 != 0` tail block handling (`ALIGN_K=0`, e.g. `K=2080, GS=32`)
//   - 1-expert view weight binding (50 MiB command buffer flush guard)
//   - 100% uniform `threadgroup_barrier` (zero divergent barriers on partial tiles)
//
// IMPORTANT: Uses singular `metal::execution_simdgroup` register-level
// `mpp::tensor_ops::matmul2d` and MUST ONLY be compiled online via
// `MTLDevice::newLibraryWithSource:` (never offline into `.metallib`).

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

#ifndef RUMLX_T
#define RUMLX_T bfloat
#endif
#ifndef RUMLX_BITS
#define RUMLX_BITS 4
#endif
#ifndef RUMLX_GS
#define RUMLX_GS 64
#endif
#ifndef RUMLX_BM
#define RUMLX_BM 64
#endif
#ifndef RUMLX_BK
#define RUMLX_BK 64
#endif
#ifndef RUMLX_SCHED
#define RUMLX_SCHED 0
#endif
#ifndef RUMLX_ALIGN_N
#define RUMLX_ALIGN_N 1
#endif
#ifndef RUMLX_ALIGN_K
#define RUMLX_ALIGN_K 1
#endif
#ifndef RUMLX_EPI
#define RUMLX_EPI 0
#endif
#ifndef RUMLX_MAP
#define RUMLX_MAP 0
#endif
#ifndef RUMLX_GX
#define RUMLX_GX 0
#endif
#ifndef RUMLX_PAD
#define RUMLX_PAD 0
#endif

#define RUMLX_UNROLL _Pragma("clang loop unroll(full)")
#define RUMLX_NO_UNROLL _Pragma("clang loop unroll(disable)")

namespace rumlx_gqmm {

static constant constexpr int kMaxExperts = 2048;
static constant constexpr int kBN = 64;
static constant constexpr int kWN = 2;
static constant constexpr short kSM = 32;
static constant constexpr short kSN = kBN / kWN; // 32
static constant constexpr short kSK = 32;
static constant constexpr short kTM = kSM / 16; // 2
static constant constexpr short kTN = kSN / 16; // 2
static constant constexpr short kTK = kSK / 16; // 2

struct BaseNAXFrag {
  static constant constexpr short kFragRows = 16;
  static constant constexpr short kFragCols = 16;
  static constant constexpr short kElemsPerFrag = 8;
  static constant constexpr short kElemRows = 2;
  static constant constexpr short kElemCols = 4;
  static constant constexpr short kElemRowsJump = 8;

  template <typename U>
  using dtype_frag_t = metal::vec<U, kElemsPerFrag>;

  static inline short2 get_coord() {
    const ushort lid = __metal_get_thread_index_in_simdgroup(ushort());
    const short qid = lid >> 2;
    const short fm = ((qid & 4) | ((lid >> 1) & 3));
    const short fn = ((qid & 2) | (lid & 1)) * 4;
    return short2{fn, fm};
  }

  template <typename T, typename SrcPtr>
  static inline void load(
      thread dtype_frag_t<T>& dst,
      SrcPtr src,
      int str_x,
      short off_x,
      short off_y) {
    const short2 sc = get_coord();
    src += int(sc.y) * str_x + int(sc.x);
    RUMLX_UNROLL
    for (short i = 0; i < kElemRows; ++i) {
      const int r = int(off_x) + int(i) * kElemRowsJump;
      const int c = int(off_y);
      RUMLX_UNROLL
      for (short j = 0; j < kElemCols; ++j) {
        dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + c + j]);
      }
    }
  }

  template <typename T, typename SrcPtr>
  static inline void load_safe(
      thread dtype_frag_t<T>& dst,
      SrcPtr src,
      int str_x,
      short lim_x,
      short lim_y,
      short off_x,
      short off_y) {
    const short2 sc = get_coord();
    src += int(sc.y) * str_x + int(sc.x);
    const short lx = lim_x - sc.y;
    const short ly = lim_y - sc.x;
    RUMLX_UNROLL
    for (short i = 0; i < kElemRows; ++i) {
      const short r = off_x + i * kElemRowsJump;
      const short c = off_y;
      RUMLX_UNROLL
      for (short j = 0; j < kElemCols; ++j) {
        if (r < lx && (c + j) < ly) {
          dst[i * kElemCols + j] = static_cast<T>(src[int(r) * str_x + int(c + j)]);
        } else {
          dst[i * kElemCols + j] = T(0);
        }
      }
    }
  }

  template <typename T, typename U>
  static inline void store(
      const thread dtype_frag_t<T>& src,
      device U* dst,
      int str_x,
      short off_x,
      short off_y) {
    const short2 sc = get_coord();
    dst += size_t(sc.y) * size_t(str_x) + size_t(sc.x);
    RUMLX_UNROLL
    for (short i = 0; i < kElemRows; ++i) {
      const int r = int(off_x) + int(i) * kElemRowsJump;
      const int c = int(off_y);
      RUMLX_UNROLL
      for (short j = 0; j < kElemCols; ++j) {
        dst[size_t(r) * size_t(str_x) + size_t(c + j)] = static_cast<U>(src[i * kElemCols + j]);
      }
    }
  }

  template <typename T, typename U>
  static inline void store_safe(
      const thread dtype_frag_t<T>& src,
      device U* dst,
      int str_x,
      short lim_x,
      short lim_y,
      short off_x,
      short off_y) {
    const short2 sc = get_coord();
    dst += size_t(sc.y) * size_t(str_x) + size_t(sc.x);
    const short lx = lim_x - sc.y;
    const short ly = lim_y - sc.x;
    RUMLX_UNROLL
    for (short i = 0; i < kElemRows; ++i) {
      const short r = off_x + i * kElemRowsJump;
      const short c = off_y;
      RUMLX_UNROLL
      for (short j = 0; j < kElemCols; ++j) {
        if (r < lx && (c + j) < ly) {
          dst[size_t(r) * size_t(str_x) + size_t(c + j)] = static_cast<U>(src[i * kElemCols + j]);
        }
      }
    }
  }

  template <typename CType, typename AType, typename BType>
  static inline void mma_nt(
      thread dtype_frag_t<CType>& Cn0,
      thread dtype_frag_t<CType>& Cn1,
      const thread dtype_frag_t<AType>& A,
      const thread dtype_frag_t<BType>& Bn0,
      const thread dtype_frag_t<BType>& Bn1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16,
        32,
        16,
        false,
        true,
        true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;

    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<AType, BType, CType>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<AType, BType, CType>();
    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        CType>();

    RUMLX_UNROLL
    for (short i = 0; i < kElemsPerFrag; ++i) {
      ct_a[i] = A[i];
      ct_b[i] = Bn0[i];
      ct_b[kElemsPerFrag + i] = Bn1[i];
      ct_c[i] = Cn0[i];
      ct_c[kElemsPerFrag + i] = Cn1[i];
    }

    gemm_op.run(ct_a, ct_b, ct_c);

    RUMLX_UNROLL
    for (short i = 0; i < kElemsPerFrag; ++i) {
      Cn0[i] = ct_c[i];
      Cn1[i] = ct_c[kElemsPerFrag + i];
    }
  }
};

template <typename T, short kTileRows_, short kTileCols_>
struct NAXTile {
  static constant constexpr short kTileRows = kTileRows_;
  static constant constexpr short kTileCols = kTileCols_;
  static constant constexpr short kNumFrags = kTileRows * kTileCols;
  using frag_type = BaseNAXFrag::dtype_frag_t<T>;
  frag_type val_frags[kNumFrags];

  inline void clear() thread {
    RUMLX_UNROLL
    for (short i = 0; i < kNumFrags; ++i) {
      val_frags[i] = frag_type(0);
    }
  }

  inline thread frag_type& frag_at(short i, short j) thread {
    return val_frags[i * kTileCols + j];
  }
  inline const thread frag_type& frag_at(short i, short j) const thread {
    return val_frags[i * kTileCols + j];
  }

  template <typename SrcPtr>
  inline void load(SrcPtr src, int ld) thread {
    RUMLX_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      RUMLX_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        BaseNAXFrag::load(frag_at(i, j), src, ld, i * 16, j * 16);
      }
    }
  }

  template <typename SrcPtr>
  inline void load_safe(SrcPtr src, int ld, short2 dims) thread {
    RUMLX_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      RUMLX_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        BaseNAXFrag::load_safe(frag_at(i, j), src, ld, dims.y, dims.x, i * 16, j * 16);
      }
    }
  }

  template <typename U>
  inline void store(device U* dst, int ld) const thread {
    RUMLX_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      RUMLX_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        BaseNAXFrag::store(frag_at(i, j), dst, ld, i * 16, j * 16);
      }
    }
  }

  template <typename U>
  inline void store_safe(device U* dst, int ld, short2 dims) const thread {
    RUMLX_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      RUMLX_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        BaseNAXFrag::store_safe(frag_at(i, j), dst, ld, dims.y, dims.x, i * 16, j * 16);
      }
    }
  }
};

template <typename T, typename WT>
inline void tile_matmad_nt(
    thread NAXTile<float, kTM, kTN>& C,
    const thread NAXTile<T, kTM, kTK>& A,
    const thread NAXTile<WT, kTN, kTK>& B) {
  RUMLX_UNROLL
  for (short mm = 0; mm < kTM; ++mm) {
    RUMLX_UNROLL
    for (short nn = 0; nn < kTN; nn += 2) {
      RUMLX_UNROLL
      for (short kk = 0; kk < kTK; ++kk) {
        BaseNAXFrag::mma_nt(
            C.frag_at(mm, nn),
            C.frag_at(mm, nn + 1),
            A.frag_at(mm, kk),
            B.frag_at(nn, kk),
            B.frag_at(nn + 1, kk));
      }
    }
  }
}

template <int BM, int BK>
struct Geo {
  static constant constexpr int kBM = BM;
  static constant constexpr int kBK = BK;
  static constant constexpr int kWM = BM / kSM;
  static constant constexpr int kThreads = kWM * kWN * 32;
  static constant constexpr int kLT = (kThreads & (kThreads - 1)) == 0
      ? kThreads
      : (kThreads > 256 ? 256 : (kThreads > 128 ? 128 : 64));
  static constant constexpr int kVPT = kBN * BK / kLT;
  static constant constexpr int kTPR = BK / kVPT;
};

template <typename T, int GS, int BITS>
struct AffineQ {
  using WT = T;
  static constant constexpr int kBits = BITS;
  static constant constexpr int kGroup = GS;
  const device T* scales;
  const device T* biases;

  struct P {
    float s;
    float b;
  };

  inline void advance(size_t n) thread {
    scales += n;
    biases += n;
  }
  inline P params(int g) const thread {
    return P{float(scales[g]), float(biases[g])};
  }
  static inline WT dq(const thread P& p, uint32_t q) {
    return static_cast<WT>(p.s * float(q) + p.b);
  }
};

inline int pair_row(int r, int half_n) {
  return ((r >> 4) & 1) * half_n + ((r >> 5) << 4) + (r & 15);
}

template <typename Q, typename G, bool PAIR>
struct TileLoader {
  using WT = typename Q::WT;
  using P = typename Q::P;
  static constant constexpr int kBits = Q::kBits;
  static constant constexpr int kVPT = G::kVPT;
  static constant constexpr bool kShort5 = (kBits == 5 && (kVPT * kBits) % 32 != 0);
  static constant constexpr int kWords = kShort5 ? 1 : (kVPT * kBits / 32);
  static constant constexpr int kShorts = kShort5 ? (kVPT * kBits / 16) : 1;
  static constant constexpr int kPer = 32 / kBits;
  static constant constexpr uint32_t kMask = (1u << kBits) - 1u;
  static constant constexpr int kGV = kVPT < Q::kGroup ? kVPT : Q::kGroup;
  static constant constexpr int kNG = kVPT / kGV;
  static constant constexpr int kWPG = kShort5 ? 1 : (kGV * kBits / 32);
  static constant constexpr int kBKP = G::kBK + 16 / sizeof(WT);

  const device uint32_t* src;
  const device uint16_t* src16;
  Q q;
  const short row;
  const short col;
  uint32_t raw[kWords];
  uint16_t raw16[kShorts];
  P p[kNG];

  inline TileLoader(
      const device uint8_t* w_tile,
      int K,
      const thread Q& q_,
      uint lid,
      int half_n) thread
      : q(q_),
        row(short(lid / G::kTPR)),
        col(short((lid % G::kTPR) * kVPT)) {
    const size_t w_off = PAIR ? size_t(pair_row(row, half_n)) : size_t(row);
    const size_t row_bytes = (size_t(K) * size_t(kBits)) >> 3;
    const device uint8_t* base = w_tile + w_off * row_bytes + size_t((col * kBits) >> 3);
    src = reinterpret_cast<const device uint32_t*>(base);
    src16 = reinterpret_cast<const device uint16_t*>(base);
    q.advance(w_off * size_t(K / Q::kGroup));
  }

  inline void fetch(int kb) thread {
    if constexpr (kShort5) {
      const device uint16_t* ptr = src16 + size_t(kb) * size_t((G::kBK * kBits) / 16);
      RUMLX_UNROLL
      for (short i = 0; i < kShorts; ++i) {
        raw16[i] = ptr[i];
      }
    } else {
      const device uint32_t* ptr = src + size_t(kb) * size_t((G::kBK * kBits) / 32);
      RUMLX_UNROLL
      for (short i = 0; i < kWords; ++i) {
        raw[i] = ptr[i];
      }
    }
    RUMLX_UNROLL
    for (short g = 0; g < kNG; ++g) {
      p[g] = q.params((kb * G::kBK + col + g * kGV) / Q::kGroup);
    }
  }

  inline void fetch_tail(int kb, int k_valid) thread {
    if constexpr (kShort5) {
      const device uint16_t* ptr = src16 + size_t(kb) * size_t((G::kBK * kBits) / 16);
      RUMLX_UNROLL
      for (short i = 0; i < kShorts; ++i) {
        if (col + (i * 16) / kBits < k_valid) {
          raw16[i] = ptr[i];
        }
      }
    } else {
      const device uint32_t* ptr = src + size_t(kb) * size_t((G::kBK * kBits) / 32);
      RUMLX_UNROLL
      for (short i = 0; i < kWords; ++i) {
        if constexpr (kBits == 3 || kBits == 5 || kBits == 6) {
          if (col + (i * 32) / kBits < k_valid) {
            raw[i] = ptr[i];
          }
        } else if (col + i * kPer < k_valid) {
          raw[i] = ptr[i];
        }
      }
    }
    RUMLX_UNROLL
    for (short g = 0; g < kNG; ++g) {
      if (col + g * kGV < k_valid) {
        p[g] = q.params((kb * G::kBK + col + g * kGV) / Q::kGroup);
      }
    }
  }

  inline void store_words(threadgroup WT* Ws, int k_valid) const thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    if constexpr (kShort5) {
      RUMLX_UNROLL
      for (short i = 0; i < kVPT; ++i) {
        if (col + i < k_valid) {
          const short bit = i * 5;
          const short word = bit / 16;
          const short shift = bit % 16;
          uint32_t code = uint32_t(raw16[word]) >> shift;
          if (shift > 11 && word + 1 < kShorts) {
            code |= uint32_t(raw16[word + 1]) << (16 - shift);
          }
          dst[i] = Q::dq(p[i / kGV], code & kMask);
        }
      }
    } else if constexpr (kBits == 3 || kBits == 5 || kBits == 6) {
      RUMLX_UNROLL
      for (short i = 0; i < kVPT; ++i) {
        if (col + i < k_valid) {
          const short bit = i * kBits;
          const short word = bit / 32;
          const short shift = bit % 32;
          uint32_t code = raw[word] >> shift;
          if (shift > 32 - kBits && word + 1 < kWords) {
            code |= raw[word + 1] << (32 - shift);
          }
          dst[i] = Q::dq(p[i / kGV], code & kMask);
        }
      }
    } else {
      RUMLX_UNROLL
      for (short i = 0; i < kWords; ++i) {
        if (col + i * kPer < k_valid) {
          vec<WT, kPer> v;
          RUMLX_UNROLL
          for (short j = 0; j < kPer; ++j) {
            v[j] = Q::dq(p[i / kWPG], (raw[i] >> (kBits * j)) & kMask);
          }
          *reinterpret_cast<threadgroup vec<WT, kPer>*>(dst + i * kPer) = v;
        }
      }
    }
  }

  inline void store(threadgroup WT* Ws) const thread {
    store_words(Ws, G::kBK);
  }

  inline void zero(threadgroup WT* Ws) const thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    RUMLX_UNROLL
    for (short i = 0; i < kVPT; ++i) {
      dst[i] = WT(0);
    }
  }
};

template <typename T, short R>
inline void load_a_map(
    thread NAXTile<T, R, kTK>& A,
    const device T* xk,
    const thread uint (&a_off)[kTM][2],
    short i0) {
  RUMLX_UNROLL
  for (short r = 0; r < R; ++r) {
    RUMLX_UNROLL
    for (short h = 0; h < 2; ++h) {
      const device T* xp = xk + a_off[i0 + r][h];
      RUMLX_UNROLL
      for (short kk = 0; kk < kTK; ++kk) {
        const vec<T, 4> v = *reinterpret_cast<const device vec<T, 4>*>(xp + kk * 16);
        RUMLX_UNROLL
        for (short c = 0; c < 4; ++c) {
          A.frag_at(r, kk)[h * 4 + c] = v[c];
        }
      }
    }
  }
}

inline void map_rows(
    thread uint (&a_off)[kTM][2],
    const device uint32_t* rmap,
    int row_start,
    int tile_rows,
    int m0,
    int K) {
  const short2 sc = BaseNAXFrag::get_coord();
  RUMLX_UNROLL
  for (short i = 0; i < kTM; ++i) {
    RUMLX_UNROLL
    for (short h = 0; h < 2; ++h) {
      const int r = min(m0 + int(i) * 16 + int(h) * 8 + int(sc.y), tile_rows - 1);
      a_off[i][h] = rmap[row_start + r] * uint(K) + uint(sc.x);
    }
  }
}

template <typename T, typename WT, int BKP, bool FULL>
inline void sub_step(
    thread NAXTile<float, kTM, kTN>& Dtile,
    const device T* xn,
    const threadgroup WT* ws,
    int K,
    short sgp_sm) {
  NAXTile<WT, kTN, kTK> Btile;
  Btile.load(ws, BKP);
  if constexpr (FULL) {
    NAXTile<T, kTM, kTK> Atile;
    Atile.load(xn, K);
    tile_matmad_nt(Dtile, Atile, Btile);
  } else {
    RUMLX_UNROLL
    for (short mm = 0; mm < kTM; ++mm) {
      if (mm * 16 < sgp_sm) {
        NAXTile<T, 1, kTK> Arow;
        Arow.load_safe(xn + size_t(mm * 16) * size_t(K), K, short2(kSK, sgp_sm - mm * 16));
        RUMLX_UNROLL
        for (short nn = 0; nn < kTN; nn += 2) {
          RUMLX_UNROLL
          for (short kk = 0; kk < kTK; ++kk) {
            BaseNAXFrag::mma_nt(
                Dtile.frag_at(mm, nn),
                Dtile.frag_at(mm, nn + 1),
                Arow.frag_at(0, kk),
                Btile.frag_at(nn, kk),
                Btile.frag_at(nn + 1, kk));
          }
        }
      }
    }
  }
}

template <typename T, typename WT, int BKP, bool FULL>
inline void sub_step_map(
    thread NAXTile<float, kTM, kTN>& Dtile,
    const device T* xk,
    const thread uint (&a_off)[kTM][2],
    const threadgroup WT* ws,
    short sgp_sm) {
  NAXTile<WT, kTN, kTK> Btile;
  Btile.load(ws, BKP);
  if constexpr (FULL) {
    NAXTile<T, kTM, kTK> Atile;
    load_a_map<T, kTM>(Atile, xk, a_off, 0);
    tile_matmad_nt(Dtile, Atile, Btile);
  } else {
    const short2 sc = BaseNAXFrag::get_coord();
    RUMLX_UNROLL
    for (short mm = 0; mm < kTM; ++mm) {
      if (mm * 16 < sgp_sm) {
        NAXTile<T, 1, kTK> Arow;
        load_a_map<T, 1>(Arow, xk, a_off, mm);
        RUMLX_UNROLL
        for (short h = 0; h < 2; ++h) {
          if (mm * 16 + h * 8 + sc.y >= sgp_sm) {
            RUMLX_UNROLL
            for (short kk = 0; kk < kTK; ++kk) {
              RUMLX_UNROLL
              for (short c = 0; c < 4; ++c) {
                Arow.frag_at(0, kk)[h * 4 + c] = T(0);
              }
            }
          }
        }
        RUMLX_UNROLL
        for (short nn = 0; nn < kTN; nn += 2) {
          RUMLX_UNROLL
          for (short kk = 0; kk < kTK; ++kk) {
            BaseNAXFrag::mma_nt(
                Dtile.frag_at(mm, nn),
                Dtile.frag_at(mm, nn + 1),
                Arow.frag_at(0, kk),
                Btile.frag_at(nn, kk),
                Btile.frag_at(nn + 1, kk));
          }
        }
      }
    }
  }
}

template <typename T>
inline T swiglu_epilogue(T g, T u) {
  float gf = float(g);
  float sig = 1.0f / (1.0f + metal::precise::exp(-gf));
  return static_cast<T>(gf * sig * float(u));
}

template <typename T>
inline void store_swiglu(
    const thread NAXTile<float, kTM, kTN>& D,
    device T* y,
    int ld,
    int rows) {
  const short2 sc = BaseNAXFrag::get_coord();
  RUMLX_UNROLL
  for (short i = 0; i < kTM; ++i) {
    RUMLX_UNROLL
    for (short h = 0; h < BaseNAXFrag::kElemRows; ++h) {
      const int r = int(i) * 16 + int(h) * 8 + int(sc.y);
      if (r < rows) {
        vec<T, 4> v;
        RUMLX_UNROLL
        for (short j = 0; j < 4; ++j) {
          const short e = h * 4 + j;
          v[j] = swiglu_epilogue<T>(
              static_cast<T>(D.frag_at(i, 0)[e]),
              static_cast<T>(D.frag_at(i, 1)[e]));
        }
        *reinterpret_cast<device vec<T, 4>*>(y + size_t(r) * size_t(ld) + size_t(sc.x)) = v;
      }
    }
  }
}

template <int GX>
inline bool tile_of(
    const device uint32_t* tiles,
    uint tile_count,
    uint3 tid,
    int N,
    thread uint4& desc,
    thread int& y_col) {
  uint t, c;
  if constexpr (GX > 0) {
    const uint n_cols = uint((N + kBN - 1) / kBN);
    t = (tid.y / n_cols) * uint(GX) + tid.x;
    c = tid.y % n_cols;
  } else {
    t = tid.y;
    c = tid.x;
  }
  if (t >= tile_count) {
    return false;
  }
  desc = reinterpret_cast<const device uint4*>(tiles)[t];
  y_col = int(c) * kBN;
  return true;
}

template <
    typename T,
    typename Q,
    typename G,
    bool ALIGN_N,
    bool ALIGN_K,
    int EPI,
    bool MAP>
inline void gather_seg(
    const device T* x,
    const device uint32_t* rmap,
    const device uint8_t* w,
    thread Q& q,
    uint4 desc,
    int y_col,
    device T* y,
    int N,
    int K,
    threadgroup typename Q::WT* Ws,
    uint sgid,
    uint lane) {
  using WT = typename Q::WT;
  constexpr bool kPair = (EPI != 0);
  constexpr int BKP = G::kBK + 16 / sizeof(WT);

  const int row_start = int(desc.x);
  const uint32_t expert = desc.y;
  const int rows = int(desc.z);

  const size_t K_w = (size_t(K) * size_t(Q::kBits)) >> 3;
  const size_t K_g = size_t(K / Q::kGroup);
  const int K_it = K / G::kBK;
  const short tgp_bn = ALIGN_N ? short(kBN) : short(min(kBN, N - y_col));
  const int k_remain = K - K_it * G::kBK;
  const int half_n = N >> 1;
  const int w_col = kPair ? (y_col >> 1) : y_col;
  const int ldy = kPair ? half_n : N;

  const size_t w_row = size_t(expert) * size_t(N) + size_t(w_col);
  q.advance(w_row * K_g);
  TileLoader<Q, G, kPair> loader(w + w_row * K_w, K, q, sgid * 32u + lane, half_n);
  const bool loads = (G::kLT == G::kThreads) || (sgid * 32u + lane < uint(G::kLT));
  const bool row_live = ALIGN_N || loader.row < tgp_bn;

  if constexpr (!MAP) {
    x += size_t(row_start) * size_t(K);
  }
  y += size_t(row_start) * size_t(ldy) + size_t(w_col);

  const short tm = kSM * short(sgid / kWN);
  const short tn = kSN * short(sgid % kWN);
  const short sgp_sm = short(min(int(kSM), max(0, rows - int(tm))));
  const short sgp_sn = ALIGN_N ? kSN : short(min(int(kSN), max(0, N - (y_col + int(tn)))));
  const bool sg_active = sgp_sm > 0;
  const bool sg_full_m = (sgp_sm == kSM);

  uint a_off[kTM][2];
  if constexpr (MAP) {
    map_rows(a_off, rmap, row_start, rows, int(tm), K);
  }

  NAXTile<float, kTM, kTN> Dtile;
  Dtile.clear();
  const device T* xn = MAP ? x : (x + size_t(tm) * size_t(K));
  const threadgroup WT* ws = Ws + int(tn) * BKP;

  // All threadgroup_barrier() calls sit outside any per-simdgroup branch -> 100% uniform.
  for (int k = 0; k < K_it; ++k) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (loads) {
      if (row_live) {
        loader.fetch(k);
        loader.store(Ws);
      } else {
        loader.zero(Ws);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    RUMLX_NO_UNROLL
    for (int kk1 = 0; kk1 < G::kBK; kk1 += kSK) {
      if (sg_active) {
        if constexpr (MAP) {
          if (sg_full_m) {
            sub_step_map<T, WT, BKP, true>(Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
          } else {
            sub_step_map<T, WT, BKP, false>(Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
          }
        } else {
          if (sg_full_m) {
            sub_step<T, WT, BKP, true>(Dtile, xn + kk1, ws + kk1, K, sgp_sm);
          } else {
            sub_step<T, WT, BKP, false>(Dtile, xn + kk1, ws + kk1, K, sgp_sm);
          }
        }
      }
    }
    xn += G::kBK;
  }

  if constexpr (!ALIGN_K) {
    if (k_remain > 0) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (loads) {
        if (row_live) {
          loader.fetch_tail(K_it, k_remain);
          loader.store_words(Ws, k_remain);
        } else {
          loader.zero(Ws);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      RUMLX_NO_UNROLL
      for (int kk1 = 0; kk1 < k_remain; kk1 += kSK) {
        if (sg_active) {
          if constexpr (MAP) {
            if (sg_full_m) {
              sub_step_map<T, WT, BKP, true>(Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
            } else {
              sub_step_map<T, WT, BKP, false>(Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
            }
          } else {
            if (sg_full_m) {
              sub_step<T, WT, BKP, true>(Dtile, xn + kk1, ws + kk1, K, sgp_sm);
            } else {
              sub_step<T, WT, BKP, false>(Dtile, xn + kk1, ws + kk1, K, sgp_sm);
            }
          }
        }
      }
    }
  }

  if constexpr (kPair) {
    if (sg_active) {
      store_swiglu<T>(Dtile, y + size_t(tm) * size_t(ldy) + size_t(tn >> 1), ldy, int(sgp_sm));
    }
  } else if (sg_full_m && sgp_sn == kSN) {
    Dtile.store(y + size_t(tm) * size_t(N) + size_t(tn), N);
  } else if (sg_active) {
    Dtile.store_safe(y + size_t(tm) * size_t(N) + size_t(tn), N, short2(sgp_sn, sgp_sm));
  }
}

template <typename T, typename Q, typename G, int EPI, bool MAP>
inline void gather_db(
    const device T* x,
    const device uint32_t* rmap,
    const device uint8_t* w,
    thread Q& q,
    uint4 desc,
    int y_col,
    device T* y,
    int N,
    int K,
    threadgroup typename Q::WT* Ws,
    uint sgid,
    uint lane) {
  using WT = typename Q::WT;
  constexpr bool kPair = (EPI != 0);
  constexpr int BKP = G::kBK + 16 / sizeof(WT);
  constexpr int kTile = kBN * BKP;

  const int row_start = int(desc.x);
  const uint32_t expert = desc.y;
  const int tile_rows = int(desc.z);

  const size_t K_w = (size_t(K) * size_t(Q::kBits)) >> 3;
  const size_t K_g = size_t(K / Q::kGroup);
  const int K_it = K / G::kBK;
  const int half_n = N >> 1;
  const int w_col = kPair ? (y_col >> 1) : y_col;

  const size_t w_row = size_t(expert) * size_t(N) + size_t(w_col);
  q.advance(w_row * K_g);
  TileLoader<Q, G, kPair> loader(w + w_row * K_w, K, q, sgid * 32u + lane, half_n);
  const bool loads = (G::kLT == G::kThreads) || (sgid * 32u + lane < uint(G::kLT));

  const int m0 = int(kSM) * int(sgid / kWN);
  const int rows = min(int(kSM), tile_rows - m0);
  const device T* xs = MAP
      ? x
      : (x + size_t(row_start + max(0, min(m0, tile_rows - 1))) * size_t(K));

  const short2 sc = BaseNAXFrag::get_coord();
  uint x_off[kTM][2];
  RUMLX_UNROLL
  for (short i = 0; i < kTM; ++i) {
    RUMLX_UNROLL
    for (short h = 0; h < 2; ++h) {
      const int r = min(int(i) * 16 + int(sc.y) + int(h) * 8, max(rows, 1) - 1);
      if constexpr (MAP) {
        x_off[i][h] = rmap[row_start + min(m0 + r, tile_rows - 1)] * uint(K) + uint(sc.x);
      } else {
        x_off[i][h] = uint(r * K + int(sc.x));
      }
    }
  }
  const short m_frags = rows > 0 ? short((rows + 15) / 16) : short(0);
  const threadgroup WT* wsg = Ws + int(sgid % kWN) * int(kSN) * BKP;

  NAXTile<float, kTM, kTN> D;
  D.clear();

  if (loads) {
    loader.fetch(0);
    loader.store(Ws);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int kb = 0; kb < K_it; ++kb) {
    const bool more = (kb + 1 < K_it);
    if (more && loads) {
      loader.fetch(kb + 1);
    }
    const threadgroup WT* wb = wsg + (kb & 1) * kTile;
    RUMLX_UNROLL
    for (short kk1 = 0; kk1 < G::kBK; kk1 += kSK) {
      NAXTile<WT, kTN, 2> Btile;
      Btile.load(wb + kk1, BKP);
      const int k = kb * G::kBK + int(kk1);
      RUMLX_UNROLL
      for (short i = 0; i < kTM; ++i) {
        if (i < m_frags) {
          NAXTile<T, 1, 2> Atile;
          RUMLX_UNROLL
          for (short h = 0; h < 2; ++h) {
            const device T* xp = xs + x_off[i][h] + k;
            const vec<T, 4> a0 = *reinterpret_cast<const device vec<T, 4>*>(xp);
            const vec<T, 4> a1 = *reinterpret_cast<const device vec<T, 4>*>(xp + 16);
            RUMLX_UNROLL
            for (short c = 0; c < 4; ++c) {
              Atile.frag_at(0, 0)[h * 4 + c] = a0[c];
              Atile.frag_at(0, 1)[h * 4 + c] = a1[c];
            }
          }
          RUMLX_UNROLL
          for (short kk = 0; kk < 2; ++kk) {
            RUMLX_UNROLL
            for (short j = 0; j < kTN; j += 2) {
              BaseNAXFrag::mma_nt(
                  D.frag_at(i, j),
                  D.frag_at(i, j + 1),
                  Atile.frag_at(0, kk),
                  Btile.frag_at(j, kk),
                  Btile.frag_at(j + 1, kk));
            }
          }
        }
      }
    }
    if (more && loads) {
      loader.store(Ws + ((kb + 1) & 1) * kTile);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if constexpr (kPair) {
    if (rows > 0) {
      store_swiglu<T>(
          D,
          y + size_t(row_start + m0) * size_t(half_n) + size_t(w_col) +
              size_t((kSN >> 1) * int(sgid % kWN)),
          half_n,
          rows);
    }
  } else {
    device T* yb = y + size_t(row_start + m0) * size_t(N) + size_t(y_col) +
        size_t(int(kSN) * int(sgid % kWN));
    if (rows >= kSM) {
      D.store(yb, N);
    } else if (rows > 0) {
      D.store_safe(yb, N, short2(kSN, short(rows)));
    }
  }
}

} // namespace rumlx_gqmm

// Pre-pass: 1 threadgroup cuts sorted expert IDs into single-expert tiles of <= BM rows.
kernel void rumlx_gqmm_tile_scan(
    const device uint32_t* idx [[buffer(0)]],
    device uint32_t* tiles [[buffer(1)]],
    device uint32_t* tile_count [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& E [[buffer(4)]],
    constant uint32_t& max_tiles [[buffer(5)]],
    uint lid [[thread_index_in_threadgroup]],
    uint3 tg_dim [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int BM = RUMLX_BM;
  const uint tg_size = tg_dim.x;
  threadgroup uint32_t run_start[rumlx_gqmm::kMaxExperts];
  threadgroup uint32_t run_end[rumlx_gqmm::kMaxExperts];
  threadgroup uint32_t simd_tot[32];

  for (int e = int(lid); e < E; e += int(tg_size)) {
    run_start[e] = 0;
    run_end[e] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int g0 = 4 * int(lid); g0 < M; g0 += 4 * int(tg_size)) {
    const int cnt = min(4, M - g0);
    uint32_t v[6];
    v[0] = g0 > 0 ? idx[g0 - 1] : 0xffffffffu;
    for (int j = 0; j < 4; ++j) {
      v[j + 1] = j < cnt ? idx[g0 + j] : 0xffffffffu;
    }
    v[5] = g0 + 4 < M ? idx[g0 + 4] : 0xffffffffu;
    for (int j = 0; j < cnt; ++j) {
      const uint32_t e = v[j + 1];
      if (e < uint32_t(E)) {
        if (v[j] != e) {
          run_start[e] = uint32_t(g0 + j);
        }
        if (v[j + 2] != e) {
          run_end[e] = uint32_t(g0 + j + 1);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_simd = (tg_size + 31u) / 32u;
  uint32_t running = 0;
  for (int base = 0; base < E; base += int(tg_size)) {
    const int e = base + int(lid);
    uint32_t start = 0;
    uint32_t cnt = 0;
    if (e < E) {
      start = run_start[e];
      const uint32_t end = run_end[e];
      cnt = end > start ? (end - start) : 0;
    }
    const uint32_t nt = (cnt + uint32_t(BM) - 1u) / uint32_t(BM);
    const uint32_t local = simd_prefix_exclusive_sum(nt);
    const uint32_t stot = simd_sum(nt);
    if (lane == 0) {
      simd_tot[sg] = stot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t prefix = 0;
    uint32_t total = 0;
    for (uint s = 0; s < n_simd; ++s) {
      const uint32_t val = simd_tot[s];
      prefix += (s < sg) ? val : 0u;
      total += val;
    }
    const uint32_t off = running + prefix + local;
    for (uint32_t j = 0; j < nt && off + j < max_tiles; ++j) {
      const uint32_t r = start + j * uint32_t(BM);
      reinterpret_cast<device uint4*>(tiles)[off + j] =
          uint4(r, uint32_t(e), min(uint32_t(BM), start + cnt - r), 0u);
    }
    running += total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lid == 0) {
    tile_count[0] = min(running, max_tiles);
  }
}

kernel void rumlx_m5_gather_qmm_nax(
    const device RUMLX_T* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device RUMLX_T* scales [[buffer(2)]],
    const device RUMLX_T* biases [[buffer(3)]],
    const device uint32_t* tiles [[buffer(4)]],
    const device uint32_t* tile_count [[buffer(5)]],
    const device uint32_t* rmap [[buffer(6)]],
    device RUMLX_T* y [[buffer(7)]],
    constant int& N [[buffer(8)]],
    constant int& K [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using T = RUMLX_T;
  using Q = rumlx_gqmm::AffineQ<T, RUMLX_GS, RUMLX_BITS>;
  using G = rumlx_gqmm::Geo<RUMLX_BM, RUMLX_BK>;
  using WT = typename Q::WT;
  constexpr int BKP = RUMLX_BK + 16 / sizeof(WT);
  threadgroup WT Ws[(RUMLX_SCHED == 1 ? 2 : 1) * rumlx_gqmm::kBN * BKP +
                    (RUMLX_PAD / sizeof(WT))];

  uint4 desc;
  int y_col;
  if (!rumlx_gqmm::tile_of<RUMLX_GX>(tiles, tile_count[0], tgid, N, desc, y_col)) {
    return;
  }

  Q q{scales, biases};
  if constexpr (RUMLX_SCHED == 1) {
    rumlx_gqmm::gather_db<T, Q, G, RUMLX_EPI, (RUMLX_MAP != 0)>(
        x, rmap, reinterpret_cast<const device uint8_t*>(w), q, desc, y_col, y,
        N, K, Ws, sgid, lane);
  } else {
    rumlx_gqmm::gather_seg<
        T, Q, G, (RUMLX_ALIGN_N != 0), (RUMLX_ALIGN_K != 0), RUMLX_EPI, (RUMLX_MAP != 0)>(
        x, rmap, reinterpret_cast<const device uint8_t*>(w), q, desc, y_col, y,
        N, K, Ws, sgid, lane);
  }
}
