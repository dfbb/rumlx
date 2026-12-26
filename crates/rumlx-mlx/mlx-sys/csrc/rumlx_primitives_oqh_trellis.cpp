// Domain 3/4: oQh v1 Hadamard & oQh v2 FITQ 16x16 Trellis primitives.
#include "rumlx_primitives_common.h"

// ============================================================================
// oQh v1 & oQh v2 FITQ 16x16 Trellis Primitives
// ============================================================================

namespace rumlx {
namespace {

struct RumlxOqhQmvParamsHost {
  int32_t in_vec_size;
  int32_t out_vec_size;
  int32_t n_rows;
  int32_t _pad;
};

struct RumlxOqhActParamsHost {
  int32_t L;
  float lim;
};

struct RumlxOqhNormParamsHost {
  int32_t D;
  float eps;
};

struct RumlxTrellisDenseGemvParamsHost {
  int32_t N;
  int32_t K;
  int32_t KR;
  int32_t ROT;
  int32_t REM;
  int32_t NSPLIT;
  int32_t NBLK4;
  int32_t MI;
};

struct RumlxTrellisRotateParamsHost {
  int32_t M;
  int32_t mp;
  int32_t K;
  int32_t ROT;
  int32_t XG;
  int32_t _pad;
};

struct RumlxTrellisGemmParamsHost {
  int32_t M;
  int32_t N;
  int32_t K;
  int32_t S;
  int32_t REM;
  int32_t XG;
  int32_t NBLK_M;
  int32_t NBLK_N;
  float centre;
  int32_t _pad;
};

struct RumlxTrellisExpandParamsHost {
  int32_t N;
  int32_t K;
  int32_t ROT;
  int32_t REM;
};

struct RumlxTrellisMoeDecodeParamsHost {
  int32_t M;
  int32_t N;
  int32_t K;
  int32_t KR;
  int32_t ROT;
  int32_t REM;
  int32_t NSPLIT;
  int32_t NE;
  int32_t TOPK;
  int32_t NSEL;
  int32_t HAS_SH;
  int32_t HAS_RES;
  int32_t NSPG;
  int32_t ACT_KIND;
  float ACT_P0;
  float ACT_P1;
  float centre;
  float centre_sh;
};

struct RumlxTrellisMoePlanParamsHost {
  uint32_t P;
  uint32_t TMAX;
  int32_t NE;
  int32_t BM;
};

struct RumlxTrellisMoeActRotParamsHost {
  int32_t P;
  int32_t K;
  int32_t ROT;
  int32_t NE;
  int32_t HAS_SH;
  int32_t ACT_KIND;
  float ACT_P0;
  float ACT_P1;
};

struct RumlxTrellisMoeGemmParamsHost {
  int32_t N;
  int32_t K;
  int32_t NE;
  int32_t TOPK1;
  int32_t HAS_SH;
  int32_t DN;
  int32_t REM;
  int32_t XG;
  float centre;
  float centre_sh;
};

struct RumlxTrellisMoeCombineParamsHost {
  int32_t M;
  int32_t N;
  int32_t TOPK1;
  int32_t HAS_RES;
};

inline bool oqh_valid_bits(int bits) {
  return bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8;
}

inline int oqh_in_width(const mlx::core::array& w, int bits) {
  return static_cast<int>(w.shape(-1)) * 32 / bits;
}

inline bool trellis_valid_code(int code_id) {
  return code_id >= 0 && code_id <= 6;
}

inline float trellis_centre_host(int code_id) {
  switch (code_id) {
    case 0:
    case 1:
    case 2:
      return 32347.0f / 256.0f;
    case 3:
      return 21.0f;
    case 4:
      return 28.5f;
    case 5:
      return 114.5f;
    case 6:
      return 112.5f;
    default:
      throw std::invalid_argument("[RumlxTrellis] invalid FITQ code_id");
  }
}

inline int trellis_rot_in_host(int k) {
  const int lsb = k & -k;
  return std::min(lsb, 4096);
}

inline int trellis_words_per_tile_host(int code_id) {
  switch (code_id) {
    case 0: return 16;
    case 1: return 20;
    case 2: return 24;
    case 3: return 28;
    case 4: return 32;
    case 5: return 40;
    case 6: return 48;
    default:
      throw std::invalid_argument("[RumlxTrellis] invalid FITQ code_id");
  }
}

inline bool trellis_valid_rot_in_host(int rot, int k) {
  return rot >= 128 && rot <= 4096 && (rot & (rot - 1)) == 0 && k > 0 && (k % rot) == 0;
}

inline int trellis_dense_gemm_splits(int k, int tiles) {
  if ((k % 512) != 0) {
    return 1;
  }
  const int chunks = k / 512;
  int best = 1;
  for (int sp = 1; sp <= chunks; ++sp) {
    if ((chunks % sp) != 0) {
      continue;
    }
    if ((k / sp) < 1024 && tiles * best >= 256) {
      break;
    }
    best = sp;
    if (tiles * sp >= 1024) {
      break;
    }
  }
  return best;
}

inline void trellis_zero_u32_buffer(
    MTL::ComputePipelineState* zero_kernel,
    mlx::core::metal::CommandEncoder& enc,
    mlx::core::array& buf,
    uint32_t count) {
  if (count == 0u) {
    return;
  }
  enc.set_compute_pipeline_state(zero_kernel);
  enc.set_output_array(buf, 0);
  enc.set_bytes(count, 1);
  const NS::UInteger tg = std::min<NS::UInteger>(256u, static_cast<NS::UInteger>(count));
  enc.dispatch_threads(MTL::Size(count, 1, 1), MTL::Size(tg, 1, 1));
}

// ----------------------------------------------------------------------------
// oQh v1 Primitive 1: Row-Scale QMV / Gather QMV (optional pair)
// ----------------------------------------------------------------------------

class RumlxOqhQmvPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxOqhQmvPrimitive(
      mlx::core::Stream stream,
      int bits,
      bool gather,
      bool shared_x,
      bool has_pair)
      : RumlxMetalPrimitive(stream),
        bits_(bits),
        gather_(gather),
        shared_x_(shared_x),
        has_pair_(has_pair) {}

  const char* name() const override {
    return gather_ ? "RumlxOqhGatherQmv" : "RumlxOqhQmv";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const auto& x = inputs[0];
    const auto& w = inputs[1];
    const int n = static_cast<int>(w.shape(-2));
    const int out_n = has_pair_ ? 2 * n : n;
    if (gather_) {
      const auto& indices = inputs[3];
      auto s = indices.shape();
      s.push_back(out_n);
      return {std::move(s)};
    }
    auto s = x.shape();
    s.back() = out_n;
    return {std::move(s)};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxOqhQmvPrimitive*>(&other);
    return o != nullptr && bits_ == o->bits_ && gather_ == o->gather_ &&
           shared_x_ == o->shared_x_ && has_pair_ == o->has_pair_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    auto& out = outputs[0];
    allocate_output(out);
    if (out.size() == 0) {
      return;
    }

    auto x = ensure_row_contiguous(inputs[0], enc);
    auto w = ensure_row_contiguous(inputs[1], enc);
    auto rscale = ensure_row_contiguous(inputs[2], enc);
    auto indices = gather_ ? ensure_row_contiguous(inputs[3], enc) : w;
    const size_t pair_base = gather_ ? 4 : 3;
    auto w_b = has_pair_ ? ensure_row_contiguous(inputs[pair_base], enc) : w;
    auto rscale_b = has_pair_ ? ensure_row_contiguous(inputs[pair_base + 1], enc) : rscale;

    const int K = oqh_in_width(w, bits_);
    const int N = static_cast<int>(w.shape(-2));
    const int rows = static_cast<int>(x.size() / static_cast<size_t>(K));
    const int R = (gather_ || rows == 1) ? 1 : (rows <= 4 ? 4 : 8);

    const char* dt_tag = metal_dtype_tag(x.dtype());
    const std::string base_name = std::string("rumlx_oqh_qmv_") + dt_tag;
    const int32_t bits_fc = bits_;
    const bool gather_fc = gather_;
    const bool shared_x_fc = shared_x_;
    const bool pair_fc = has_pair_;
    const int32_t r_fc = R;
    const std::string hash_name = base_name + "_b" + std::to_string(bits_fc) +
                                  "_g" + std::to_string(gather_fc ? 1 : 0) +
                                  "_s" + std::to_string(shared_x_fc ? 1 : 0) +
                                  "_p" + std::to_string(pair_fc ? 1 : 0) +
                                  "_r" + std::to_string(r_fc);
    mlx::core::metal::MTLFCList fcs = {
        {&bits_fc, MTL::DataTypeInt, 0},
        {&gather_fc, MTL::DataTypeBool, 1},
        {&shared_x_fc, MTL::DataTypeBool, 2},
        {&pair_fc, MTL::DataTypeBool, 3},
        {&r_fc, MTL::DataTypeInt, 4},
    };
    auto* kernel = get_kernel_fc("rumlx_mlx_base", base_name, hash_name, fcs);

    RumlxOqhQmvParamsHost p{};
    p.in_vec_size = K;
    p.out_vec_size = N;
    p.n_rows = rows;
    p._pad = 0;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(w, 0);
    enc.set_input_array(rscale, 1);
    enc.set_input_array(x, 2);
    enc.set_output_array(out, 3);
    enc.set_input_array(w_b, 4);
    enc.set_input_array(rscale_b, 5);
    enc.set_input_array(indices, 6);
    enc.set_bytes(p, 7);

    const int out_rows = has_pair_ ? 2 * N : N;
    const NS::UInteger gy = static_cast<NS::UInteger>((out_rows + 7) / 8);
    MTL::Size grid_dims = gather_
        ? MTL::Size(1, gy, static_cast<NS::UInteger>(indices.size()))
        : MTL::Size(static_cast<NS::UInteger>((rows + R - 1) / R), gy, 1);
    enc.dispatch_threadgroups(grid_dims, MTL::Size(32, 2, 1));
  }

 private:
  int bits_;
  bool gather_;
  bool shared_x_;
  bool has_pair_;
};

// ----------------------------------------------------------------------------
// oQh v1 Primitive 2: Row RMSNorm + 256-wide Block FWHT
// ----------------------------------------------------------------------------

class RumlxOqhRmsNormHadPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxOqhRmsNormHadPrimitive(mlx::core::Stream stream, float eps)
      : RumlxMetalPrimitive(stream), eps_(eps) {}

  const char* name() const override {
    return "RumlxOqhRmsNormHad";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[0].shape(), inputs[0].shape()};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxOqhRmsNormHadPrimitive*>(&other);
    return o != nullptr && eps_ == o->eps_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    auto& out_rot = outputs[0];
    auto& out_plain = outputs[1];
    allocate_output(out_rot);
    allocate_output(out_plain);
    if (out_rot.size() == 0) {
      return;
    }

    auto x = ensure_row_contiguous(inputs[0], enc);
    auto w = ensure_row_contiguous(inputs[1], enc);
    auto sg = ensure_row_contiguous(inputs[2], enc);
    const int D = static_cast<int>(x.shape(-1));
    const int rows = static_cast<int>(x.size() / static_cast<size_t>(D));

    const std::string kname = std::string("rumlx_oqh_norm_") + metal_dtype_tag(x.dtype());
    auto* kernel = get_kernel("rumlx_mlx_base", kname);

    RumlxOqhNormParamsHost p{};
    p.D = D;
    p.eps = eps_;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_input_array(w, 1);
    enc.set_input_array(sg, 2);
    enc.set_output_array(out_rot, 3);
    enc.set_output_array(out_plain, 4);
    enc.set_bytes(p, 5);
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(rows), 1, 1),
        MTL::Size(static_cast<NS::UInteger>(D / 8), 1, 1));
  }

 private:
  float eps_;
};

// ----------------------------------------------------------------------------
// oQh v1 Primitive 3: Producer Activation / Pure Rotate + Block FWHT
// ----------------------------------------------------------------------------

class RumlxOqhActHadPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxOqhActHadPrimitive(
      mlx::core::Stream stream,
      int block,
      int mode,
      bool split,
      float limit)
      : RumlxMetalPrimitive(stream),
        block_(block),
        mode_(mode),
        split_(split),
        limit_(limit) {}

  const char* name() const override {
    return "RumlxOqhActHad";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto s = inputs[0].shape();
    if (split_) {
      s.back() /= 2;
    }
    return {std::move(s)};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxOqhActHadPrimitive*>(&other);
    return o != nullptr && block_ == o->block_ && mode_ == o->mode_ &&
           split_ == o->split_ && limit_ == o->limit_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    auto& out = outputs[0];
    allocate_output(out);
    if (out.size() == 0) {
      return;
    }

    auto a = ensure_row_contiguous(inputs[0], enc);
    auto b = (mode_ == 3 || split_) ? a : ensure_row_contiguous(inputs[1], enc);
    auto sg = ensure_row_contiguous(inputs[2], enc);
    const int L = static_cast<int>(out.shape(-1));

    const std::string base_name = std::string("rumlx_oqh_act_") + metal_dtype_tag(out.dtype());
    const int32_t blk_fc = block_;
    const int32_t mode_fc = mode_;
    const bool split_fc = split_;
    const std::string hash_name = base_name + "_k" + std::to_string(blk_fc) +
                                  "_m" + std::to_string(mode_fc) +
                                  "_s" + std::to_string(split_fc ? 1 : 0);
    mlx::core::metal::MTLFCList fcs = {
        {&blk_fc, MTL::DataTypeInt, 5},
        {&mode_fc, MTL::DataTypeInt, 6},
        {&split_fc, MTL::DataTypeBool, 7},
    };
    auto* kernel = get_kernel_fc("rumlx_mlx_base", base_name, hash_name, fcs);

    RumlxOqhActParamsHost p{};
    p.L = L;
    p.lim = limit_;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(a, 0);
    enc.set_input_array(b, 1);
    enc.set_input_array(sg, 2);
    enc.set_output_array(out, 3);
    enc.set_bytes(p, 4);
    const NS::UInteger tgs = static_cast<NS::UInteger>(out.size() / static_cast<size_t>(block_));
    enc.dispatch_threadgroups(
        MTL::Size(tgs, 1, 1),
        MTL::Size(static_cast<NS::UInteger>(block_ / 4), 1, 1));
  }

 private:
  int block_;
  int mode_;
  bool split_;
  float limit_;
};

// ----------------------------------------------------------------------------
// oQh v1 Primitive 4: Per-Head 128 Gated RMSNorm (SiLU / Sigmoid) + Block FWHT
// ----------------------------------------------------------------------------

class RumlxOqhGnormHadPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxOqhGnormHadPrimitive(
      mlx::core::Stream stream,
      float eps,
      int block,
      int gate_act)
      : RumlxMetalPrimitive(stream),
        eps_(eps),
        block_(block),
        gate_act_(gate_act) {}

  const char* name() const override {
    return "RumlxOqhGnormHad";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[0].shape(), inputs[0].shape()};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxOqhGnormHadPrimitive*>(&other);
    return o != nullptr && eps_ == o->eps_ && block_ == o->block_ &&
           gate_act_ == o->gate_act_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    auto& out_rot = outputs[0];
    auto& out_plain = outputs[1];
    allocate_output(out_rot);
    allocate_output(out_plain);
    if (out_rot.size() == 0) {
      return;
    }

    auto x = ensure_row_contiguous(inputs[0], enc);
    auto z = ensure_row_contiguous(inputs[1], enc);
    auto w = ensure_row_contiguous(inputs[2], enc);
    auto sg = ensure_row_contiguous(inputs[3], enc);
    const int Ls = static_cast<int>(sg.size());

    const char* tin_tag = metal_float_dtype_tag(x.dtype());
    const char* tout_tag = metal_dtype_tag(z.dtype());
    const std::string base_name =
        std::string("rumlx_oqh_gnorm_") + tin_tag + "_" + tout_tag;
    const int32_t blk_fc = block_;
    const int32_t act_fc = gate_act_;
    const std::string hash_name = base_name + "_k" + std::to_string(blk_fc) +
                                  "_a" + std::to_string(act_fc);
    mlx::core::metal::MTLFCList fcs = {
        {&blk_fc, MTL::DataTypeInt, 5},
        {&act_fc, MTL::DataTypeInt, 8},
    };
    auto* kernel = get_kernel_fc("rumlx_mlx_base", base_name, hash_name, fcs);

    RumlxOqhNormParamsHost p{};
    p.D = Ls;
    p.eps = eps_;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_input_array(z, 1);
    enc.set_input_array(w, 2);
    enc.set_input_array(sg, 3);
    enc.set_output_array(out_rot, 4);
    enc.set_output_array(out_plain, 5);
    enc.set_bytes(p, 6);
    const NS::UInteger tgs =
        static_cast<NS::UInteger>(out_rot.size() / static_cast<size_t>(block_));
    enc.dispatch_threadgroups(
        MTL::Size(tgs, 1, 1),
        MTL::Size(static_cast<NS::UInteger>(block_ / 4), 1, 1));
  }

 private:
  float eps_;
  int block_;
  int gate_act_;
};

// ----------------------------------------------------------------------------
// oQh v2 Trellis Primitive 1: Dense Decode GEMV (M in 1..=4)
// ----------------------------------------------------------------------------

class RumlxTrellisDenseGemvPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxTrellisDenseGemvPrimitive(
      mlx::core::Stream stream,
      int code_id,
      int n_out,
      int k_in,
      int rot_in)
      : RumlxMetalPrimitive(stream),
        code_id_(code_id),
        n_out_(n_out),
        k_in_(k_in),
        rot_in_(rot_in) {}

  const char* name() const override {
    return "RumlxTrellisDenseGemv";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto s = inputs[1].shape();
    s.back() = n_out_;
    return {std::move(s)};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxTrellisDenseGemvPrimitive*>(&other);
    return o != nullptr && code_id_ == o->code_id_ && n_out_ == o->n_out_ &&
           k_in_ == o->k_in_ && rot_in_ == o->rot_in_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    auto& out = outputs[0];
    allocate_output(out);
    if (out.size() == 0) {
      return;
    }

    auto words = ensure_row_contiguous_aligned16(inputs[0], enc);
    auto x = ensure_row_contiguous_aligned16(inputs[1], enc);
    auto isign = ensure_row_contiguous(inputs[2], enc);
    auto osign = ensure_row_contiguous(inputs[3], enc);
    auto rs = ensure_row_contiguous(inputs[4], enc);

    const int rows = static_cast<int>(x.size() / static_cast<size_t>(k_in_));
    if (rows < 1 || rows > 4) {
      throw std::invalid_argument("[RumlxTrellisDenseGemv] requires 1 <= M <= 4");
    }
    const int kr = (k_in_ % 512 != 0)
        ? k_in_
        : std::min(k_in_ >= 8192 ? 2048 : 1024, rot_in_);
    const int nblk = n_out_ / 128;
    const int nsplit = k_in_ / kr;
    const int nblk4 = ((nblk + 3) / 4) * 4;
    const int mi = (kr + 511) / 512;
    const int rem = (k_in_ / 16) % 32;

    const int scratch_floats =
        (nsplit > 1) ? (nblk4 + nblk * nsplit * rows * 128) : 4;
    mlx::core::array scratch(
        mlx::core::Shape{scratch_floats}, mlx::core::float32, nullptr, {});
    scratch.set_data(mlx::core::allocator::malloc(scratch.nbytes()));
    enc.add_temporary(scratch);

    if (nsplit > 1) {
      auto* zero_k = get_kernel("rumlx_mlx_base", "rumlx_trellis_zero_u32");
      trellis_zero_u32_buffer(zero_k, enc, scratch, static_cast<uint32_t>(nblk4));
    }

    const int32_t code_fc = code_id_;
    const int32_t mt_fc = rows;
    const std::string hash_name =
        "rumlx_trellis_dense_gemv_c" + std::to_string(code_fc) + "_m" + std::to_string(mt_fc);
    mlx::core::metal::MTLFCList fcs = {
        {&code_fc, MTL::DataTypeInt, 0},
        {&mt_fc, MTL::DataTypeInt, 2},
    };
    auto* kernel = get_kernel_fc(
        "rumlx_mlx_base", "rumlx_trellis_dense_gemv", hash_name, fcs);

    RumlxTrellisDenseGemvParamsHost p{};
    p.N = n_out_;
    p.K = k_in_;
    p.KR = kr;
    p.ROT = rot_in_;
    p.REM = rem;
    p.NSPLIT = nsplit;
    p.NBLK4 = nblk4;
    p.MI = mi;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(words, 0);
    enc.set_input_array(x, 1);
    enc.set_input_array(isign, 2);
    enc.set_input_array(osign, 3);
    enc.set_input_array(rs, 4);
    enc.set_output_array(out, 5);
    enc.set_output_array(scratch, 6);
    enc.set_bytes(p, 7);
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(nblk * nsplit), 1, 1),
        MTL::Size(256, 1, 1));
  }

 private:
  int code_id_;
  int n_out_;
  int k_in_;
  int rot_in_;
};

// ----------------------------------------------------------------------------
// oQh v2 Trellis Primitive 2: Input Rotate for Prefill GEMM
// ----------------------------------------------------------------------------

class RumlxTrellisRotatePrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxTrellisRotatePrimitive(mlx::core::Stream stream, int rot_in, int pad_m)
      : RumlxMetalPrimitive(stream), rot_in_(rot_in), pad_m_(pad_m) {}

  const char* name() const override {
    return "RumlxTrellisRotate";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int k = inputs[0].shape(1);
    const int xg = std::min(rot_in_, 512);
    return {
        mlx::core::Shape{pad_m_, k},
        mlx::core::Shape{pad_m_, k / xg},
    };
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxTrellisRotatePrimitive*>(&other);
    return o != nullptr && rot_in_ == o->rot_in_ && pad_m_ == o->pad_m_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    auto& out_xr = outputs[0];
    auto& out_xsum = outputs[1];
    allocate_output(out_xr);
    allocate_output(out_xsum);
    if (pad_m_ == 0) {
      return;
    }

    auto x = ensure_row_contiguous_aligned16(inputs[0], enc);
    auto isign = ensure_row_contiguous(inputs[1], enc);
    const int m = x.shape(0);
    const int k = x.shape(1);
    const int xg = std::min(rot_in_, 512);

    auto* kernel = get_kernel("rumlx_mlx_base", "rumlx_trellis_rotate");

    RumlxTrellisRotateParamsHost p{};
    p.M = m;
    p.mp = pad_m_;
    p.K = k;
    p.ROT = rot_in_;
    p.XG = xg;
    p._pad = 0;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_input_array(isign, 1);
    enc.set_output_array(out_xr, 2);
    enc.set_output_array(out_xsum, 3);
    enc.set_bytes(p, 4);
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(pad_m_), static_cast<NS::UInteger>(k / rot_in_), 1),
        MTL::Size(static_cast<NS::UInteger>(rot_in_ / 16), 1, 1));
  }

 private:
  int rot_in_;
  int pad_m_;
};

// ----------------------------------------------------------------------------
// oQh v2 Trellis Primitive 3: Dense Prefill GEMM (NAX M5+ or Metal 3.2 SIMD)
// ----------------------------------------------------------------------------

class RumlxTrellisDenseGemmPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxTrellisDenseGemmPrimitive(
      mlx::core::Stream stream,
      int code_id,
      int m_rows,
      int n_out,
      int k_in,
      int rot_in,
      bool use_nax)
      : RumlxMetalPrimitive(stream),
        code_id_(code_id),
        m_rows_(m_rows),
        n_out_(n_out),
        k_in_(k_in),
        rot_in_(rot_in),
        use_nax_(use_nax) {}

  const char* name() const override {
    return use_nax_ ? "RumlxTrellisDenseGemmNax" : "RumlxTrellisDenseGemmSimd";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>&) override {
    return {mlx::core::Shape{m_rows_, n_out_}};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxTrellisDenseGemmPrimitive*>(&other);
    return o != nullptr && code_id_ == o->code_id_ && m_rows_ == o->m_rows_ &&
           n_out_ == o->n_out_ && k_in_ == o->k_in_ && rot_in_ == o->rot_in_ &&
           use_nax_ == o->use_nax_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    auto& out = outputs[0];
    allocate_output(out);
    if (m_rows_ == 0 || n_out_ == 0) {
      return;
    }

    auto words = ensure_row_contiguous_aligned16(inputs[0], enc);
    auto xr = ensure_row_contiguous_aligned16(inputs[1], enc);
    auto xsum = ensure_row_contiguous(inputs[2], enc);
    auto rs = ensure_row_contiguous(inputs[3], enc);
    auto osign = ensure_row_contiguous(inputs[4], enc);

    const int bm = use_nax_ ? ((m_rows_ <= 16) ? 16 : 32) : 32;
    const int nblk_m = (m_rows_ + bm - 1) / bm;
    const int nblk_n = n_out_ / 128;
    if (xr.shape(0) < nblk_m * bm) {
      throw std::invalid_argument(
          "[RumlxTrellisDenseGemm] rotated input xr has fewer padded rows than required");
    }
    const int tiles = nblk_m * nblk_n;
    const int s = trellis_dense_gemm_splits(k_in_, tiles);
    const int ct_words = ((tiles + 3) / 4) * 4;
    const int scratch_floats =
        (s > 1) ? (ct_words + tiles * s * bm * 128) : 4;

    mlx::core::array scratch(
        mlx::core::Shape{scratch_floats}, mlx::core::float32, nullptr, {});
    scratch.set_data(mlx::core::allocator::malloc(scratch.nbytes()));
    enc.add_temporary(scratch);

    if (s > 1) {
      auto* zero_k = get_kernel("rumlx_mlx_base", "rumlx_trellis_zero_u32");
      trellis_zero_u32_buffer(zero_k, enc, scratch, static_cast<uint32_t>(ct_words));
    }

    MTL::ComputePipelineState* kernel = nullptr;
    if (use_nax_) {
      std::ostringstream defs;
      defs << "#define RUMLX_TRELLIS_CODE " << code_id_ << "\n"
           << "#define RUMLX_TRELLIS_SHARED_CODE " << code_id_ << "\n"
           << "#define RUMLX_TRELLIS_BM " << bm << "\n";
      kernel = get_trellis_nax_jit_kernel(
          metal_device().mtl_device(), defs.str(), "rumlx_trellis_dense_gemm_nax");
    } else {
      const int32_t code_fc = code_id_;
      const std::string hash_name =
          "rumlx_trellis_dense_gemm_simd_c" + std::to_string(code_fc);
      mlx::core::metal::MTLFCList fcs = {
          {&code_fc, MTL::DataTypeInt, 0},
      };
      kernel = get_kernel_fc(
          "rumlx_mlx_base", "rumlx_trellis_dense_gemm_simd", hash_name, fcs);
    }

    RumlxTrellisGemmParamsHost p{};
    p.M = m_rows_;
    p.N = n_out_;
    p.K = k_in_;
    p.S = s;
    p.REM = (k_in_ / 16) % 32;
    p.XG = std::min(rot_in_, 512);
    p.NBLK_M = nblk_m;
    p.NBLK_N = nblk_n;
    p.centre = trellis_centre_host(code_id_);
    p._pad = 0;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(words, 0);
    enc.set_input_array(xr, 1);
    enc.set_input_array(xsum, 2);
    enc.set_input_array(rs, 3);
    enc.set_input_array(osign, 4);
    enc.set_output_array(out, 5);
    enc.set_output_array(scratch, 6);
    enc.set_bytes(p, 7);
    enc.dispatch_threadgroups(
        MTL::Size(
            static_cast<NS::UInteger>(nblk_n),
            static_cast<NS::UInteger>(nblk_m),
            static_cast<NS::UInteger>(s)),
        MTL::Size(128, 1, 1));
  }

 private:
  int code_id_;
  int m_rows_;
  int n_out_;
  int k_in_;
  int rot_in_;
  bool use_nax_;
};

// ----------------------------------------------------------------------------
// oQh v2 Trellis Primitive 4: Dense Dequant (Expand + Unrotate -> [N, K] BF16)
// ----------------------------------------------------------------------------

class RumlxTrellisDequantPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxTrellisDequantPrimitive(
      mlx::core::Stream stream,
      int code_id,
      int n_out,
      int k_in,
      int rot_in)
      : RumlxMetalPrimitive(stream),
        code_id_(code_id),
        n_out_(n_out),
        k_in_(k_in),
        rot_in_(rot_in) {}

  const char* name() const override {
    return "RumlxTrellisDequant";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>&) override {
    return {mlx::core::Shape{n_out_, k_in_}};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxTrellisDequantPrimitive*>(&other);
    return o != nullptr && code_id_ == o->code_id_ && n_out_ == o->n_out_ &&
           k_in_ == o->k_in_ && rot_in_ == o->rot_in_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    auto& out = outputs[0];
    allocate_output(out);
    if (n_out_ == 0 || k_in_ == 0) {
      return;
    }

    auto words = ensure_row_contiguous_aligned16(inputs[0], enc);
    auto rs = ensure_row_contiguous(inputs[1], enc);
    auto isign = ensure_row_contiguous(inputs[2], enc);
    auto osign = ensure_row_contiguous(inputs[3], enc);

    mlx::core::array tmp(
        mlx::core::Shape{n_out_, k_in_}, mlx::core::float16, nullptr, {});
    tmp.set_data(mlx::core::allocator::malloc(tmp.nbytes()));
    enc.add_temporary(tmp);

    const int32_t code_fc = code_id_;
    const std::string exp_hash = "rumlx_trellis_expand_c" + std::to_string(code_fc);
    mlx::core::metal::MTLFCList fcs = {
        {&code_fc, MTL::DataTypeInt, 0},
    };
    auto* exp_k = get_kernel_fc("rumlx_mlx_base", "rumlx_trellis_expand", exp_hash, fcs);
    auto* unrot_k = get_kernel("rumlx_mlx_base", "rumlx_trellis_unrotate");

    RumlxTrellisExpandParamsHost p{};
    p.N = n_out_;
    p.K = k_in_;
    p.ROT = rot_in_;
    p.REM = (k_in_ / 16) % 32;

    enc.set_compute_pipeline_state(exp_k);
    enc.set_input_array(words, 0);
    enc.set_input_array(rs, 1);
    enc.set_input_array(osign, 2);
    enc.set_output_array(tmp, 3);
    enc.set_bytes(p, 4);
    enc.dispatch_threadgroups(
        MTL::Size(1, static_cast<NS::UInteger>(n_out_ / 128), static_cast<NS::UInteger>(k_in_ / 64)),
        MTL::Size(128, 1, 1));

    enc.set_compute_pipeline_state(unrot_k);
    enc.set_input_array(tmp, 0);
    enc.set_input_array(isign, 1);
    enc.set_output_array(out, 2);
    enc.set_bytes(p, 3);
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(n_out_), static_cast<NS::UInteger>(k_in_ / rot_in_), 1),
        MTL::Size(static_cast<NS::UInteger>(rot_in_ / 16), 1, 1));
  }

 private:
  int code_id_;
  int n_out_;
  int k_in_;
  int rot_in_;
};

// ----------------------------------------------------------------------------
// oQh v2 Trellis Primitive 5: MoE Decode Gate+Up (M <= 64)
// ----------------------------------------------------------------------------

class RumlxTrellisMoeDecodeGuPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxTrellisMoeDecodeGuPrimitive(
      mlx::core::Stream stream,
      int code_id,
      int shared_code_id,
      int hidden,
      int inter,
      int num_experts,
      int top_k,
      bool has_shared)
      : RumlxMetalPrimitive(stream),
        code_id_(code_id),
        shared_code_id_(shared_code_id),
        hidden_(hidden),
        inter_(inter),
        num_experts_(num_experts),
        top_k_(top_k),
        has_shared_(has_shared) {}

  const char* name() const override {
    return "RumlxTrellisMoeDecodeGu";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int m = static_cast<int>(inputs[5].size() / static_cast<size_t>(hidden_));
    const int rot_gu = trellis_rot_in_host(hidden_);
    const int kr = (hidden_ % 512 != 0) ? hidden_ : std::min(1024, rot_gu);
    const int nsplit = hidden_ / kr;
    const int nsel = top_k_ + (has_shared_ ? 1 : 0);
    const int total = m * nsel * nsplit * (2 * inter_) + (has_shared_ ? m : 0);
    return {mlx::core::Shape{total}};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxTrellisMoeDecodeGuPrimitive*>(&other);
    return o != nullptr && code_id_ == o->code_id_ &&
           shared_code_id_ == o->shared_code_id_ && hidden_ == o->hidden_ &&
           inter_ == o->inter_ && num_experts_ == o->num_experts_ &&
           top_k_ == o->top_k_ && has_shared_ == o->has_shared_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    auto& out = outputs[0];
    allocate_output(out);
    const int m = static_cast<int>(inputs[5].size() / static_cast<size_t>(hidden_));
    if (m == 0) {
      return;
    }

    // NEVER copy the 1-expert view `w_view1`!
    const auto& w_view1 = inputs[0];
    if (!w_view1.flags().row_contiguous) {
      throw std::invalid_argument("[RumlxTrellisMoeDecodeGu] w_view1 must be row_contiguous");
    }
    auto rs = ensure_row_contiguous(inputs[1], enc);
    auto os = ensure_row_contiguous(inputs[2], enc);
    const auto& wsh = has_shared_ ? ensure_row_contiguous_aligned16(inputs[3], enc) : w_view1;
    auto isg = ensure_row_contiguous(inputs[4], enc);
    auto x = ensure_row_contiguous_aligned16(inputs[5], enc);
    auto inds = ensure_row_contiguous(inputs[6], enc);
    auto gw = ensure_row_contiguous(inputs[7], enc);

    const int rot_gu = trellis_rot_in_host(hidden_);
    const int kr = (hidden_ % 512 != 0) ? hidden_ : std::min(1024, rot_gu);
    const int nsplit = hidden_ / kr;
    const int nsel = top_k_ + (has_shared_ ? 1 : 0);
    const int n_out = 2 * inter_;

    const int32_t code_fc = code_id_;
    const int32_t sh_fc = shared_code_id_;
    const std::string hash_name = "rumlx_trellis_moe_decode_gu_c" +
                                  std::to_string(code_fc) + "_s" + std::to_string(sh_fc);
    mlx::core::metal::MTLFCList fcs = {
        {&code_fc, MTL::DataTypeInt, 0},
        {&sh_fc, MTL::DataTypeInt, 1},
    };
    auto* kernel = get_kernel_fc(
        "rumlx_mlx_base", "rumlx_trellis_moe_decode_gu", hash_name, fcs);

    RumlxTrellisMoeDecodeParamsHost p{};
    p.M = m;
    p.N = n_out;
    p.K = hidden_;
    p.KR = kr;
    p.ROT = rot_gu;
    p.REM = (hidden_ / 16) % 32;
    p.NSPLIT = nsplit;
    p.NE = num_experts_;
    p.TOPK = top_k_;
    p.NSEL = nsel;
    p.HAS_SH = has_shared_ ? 1 : 0;
    p.HAS_RES = 0;
    p.NSPG = nsplit;
    p.ACT_KIND = 0;
    p.ACT_P0 = 0.0f;
    p.ACT_P1 = 0.0f;
    p.centre = trellis_centre_host(code_id_);
    p.centre_sh = trellis_centre_host(shared_code_id_);

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(w_view1, 0);
    enc.set_input_array(rs, 1);
    enc.set_input_array(os, 2);
    enc.set_input_array(wsh, 3);
    enc.set_input_array(isg, 4);
    enc.set_input_array(x, 5);
    enc.set_input_array(inds, 6);
    enc.set_input_array(gw, 7);
    enc.set_output_array(out, 8);
    enc.set_bytes(p, 9);

    const int lead = has_shared_ ? m : 0;
    const int n_tgs = lead + m * nsel * (n_out / 128) * nsplit;
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(n_tgs), 1, 1),
        MTL::Size(256, 1, 1));
  }

 private:
  int code_id_;
  int shared_code_id_;
  int hidden_;
  int inter_;
  int num_experts_;
  int top_k_;
  bool has_shared_;
};

// ----------------------------------------------------------------------------
// oQh v2 Trellis Primitive 6: MoE Decode Down (slots / parts / atomic sum)
// ----------------------------------------------------------------------------

class RumlxTrellisMoeDecodeDnPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxTrellisMoeDecodeDnPrimitive(
      mlx::core::Stream stream,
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
      int out_dtype)
      : RumlxMetalPrimitive(stream),
        code_id_(code_id),
        shared_code_id_(shared_code_id),
        hidden_(hidden),
        inter_(inter),
        num_experts_(num_experts),
        top_k_(top_k),
        has_shared_(has_shared),
        has_residual_(has_residual),
        sum_slots_(sum_slots),
        act_kind_(act_kind),
        act_p0_(act_p0),
        act_p1_(act_p1),
        out_dtype_(out_dtype) {}

  const char* name() const override {
    return "RumlxTrellisMoeDecodeDn";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int m = static_cast<int>(inputs[6].size() / static_cast<size_t>(top_k_));
    const int rot_dn = trellis_rot_in_host(inter_);
    const int kr_dn = (inter_ % 512 != 0) ? inter_ : std::min(2048, rot_dn);
    const int nsplit = inter_ / kr_dn;
    const int nsel = top_k_ + (has_shared_ ? 1 : 0);
    if (sum_slots_) {
      return {mlx::core::Shape{m, hidden_}};
    }
    return {mlx::core::Shape{m, nsel * nsplit, hidden_}};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxTrellisMoeDecodeDnPrimitive*>(&other);
    return o != nullptr && code_id_ == o->code_id_ &&
           shared_code_id_ == o->shared_code_id_ && hidden_ == o->hidden_ &&
           inter_ == o->inter_ && num_experts_ == o->num_experts_ &&
           top_k_ == o->top_k_ && has_shared_ == o->has_shared_ &&
           has_residual_ == o->has_residual_ && sum_slots_ == o->sum_slots_ &&
           act_kind_ == o->act_kind_ && act_p0_ == o->act_p0_ &&
           act_p1_ == o->act_p1_ && out_dtype_ == o->out_dtype_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    auto& out = outputs[0];
    allocate_output(out);
    const int m = static_cast<int>(inputs[6].size() / static_cast<size_t>(top_k_));
    if (m == 0) {
      return;
    }

    // NEVER copy 1-expert view `w_view1`!
    const auto& w_view1 = inputs[0];
    if (!w_view1.flags().row_contiguous) {
      throw std::invalid_argument("[RumlxTrellisMoeDecodeDn] w_view1 must be row_contiguous");
    }
    auto rs = ensure_row_contiguous(inputs[1], enc);
    auto os = ensure_row_contiguous(inputs[2], enc);
    auto isx = ensure_row_contiguous(inputs[3], enc);
    const auto& wsh = has_shared_ ? ensure_row_contiguous_aligned16(inputs[4], enc) : w_view1;
    auto parts = ensure_row_contiguous(inputs[5], enc);
    auto inds = ensure_row_contiguous(inputs[6], enc);
    auto scores = ensure_row_contiguous(inputs[7], enc);
    auto residual = has_residual_ ? ensure_row_contiguous(inputs[8], enc) : scores;

    const int rot_gu = trellis_rot_in_host(hidden_);
    const int kr_gu = (hidden_ % 512 != 0) ? hidden_ : std::min(1024, rot_gu);
    const int nspg = hidden_ / kr_gu;
    const int rot_dn = trellis_rot_in_host(inter_);
    const int kr_dn = (inter_ % 512 != 0) ? inter_ : std::min(2048, rot_dn);
    const int nsplit = inter_ / kr_dn;
    const int nsel = top_k_ + (has_shared_ ? 1 : 0);
    const int nblk = hidden_ / 128;

    const int dn_mode = sum_slots_ ? 2 : ((nsplit == 1) ? 0 : 1);
    const int ct_words = ((m * nblk + 3) & ~3);
    const int scratch_floats =
        (dn_mode == 2) ? (ct_words + m * nsel * nsplit * hidden_) : 4;
    mlx::core::array scratch(
        mlx::core::Shape{scratch_floats}, mlx::core::float32, nullptr, {});
    scratch.set_data(mlx::core::allocator::malloc(scratch.nbytes()));
    enc.add_temporary(scratch);

    if (dn_mode == 2) {
      auto* zero_k = get_kernel("rumlx_mlx_base", "rumlx_trellis_zero_u32");
      trellis_zero_u32_buffer(zero_k, enc, scratch, static_cast<uint32_t>(ct_words));
    }

    const int32_t code_fc = code_id_;
    const int32_t sh_fc = shared_code_id_;
    const int32_t mode_fc = dn_mode;
    const int32_t odt_fc = out_dtype_;
    const std::string hash_name =
        "rumlx_trellis_moe_decode_dn_c" + std::to_string(code_fc) +
        "_s" + std::to_string(sh_fc) + "_m" + std::to_string(mode_fc) +
        "_o" + std::to_string(odt_fc);
    mlx::core::metal::MTLFCList fcs = {
        {&code_fc, MTL::DataTypeInt, 0},
        {&sh_fc, MTL::DataTypeInt, 1},
        {&mode_fc, MTL::DataTypeInt, 3},
        {&odt_fc, MTL::DataTypeInt, 4},
    };
    auto* kernel = get_kernel_fc(
        "rumlx_mlx_base", "rumlx_trellis_moe_decode_dn", hash_name, fcs);

    RumlxTrellisMoeDecodeParamsHost p{};
    p.M = m;
    p.N = hidden_;
    p.K = inter_;
    p.KR = kr_dn;
    p.ROT = rot_dn;
    p.REM = (inter_ / 16) % 32;
    p.NSPLIT = nsplit;
    p.NE = num_experts_;
    p.TOPK = top_k_;
    p.NSEL = nsel;
    p.HAS_SH = has_shared_ ? 1 : 0;
    p.HAS_RES = has_residual_ ? 1 : 0;
    p.NSPG = nspg;
    p.ACT_KIND = act_kind_;
    p.ACT_P0 = act_p0_;
    p.ACT_P1 = act_p1_;
    p.centre = trellis_centre_host(code_id_);
    p.centre_sh = trellis_centre_host(shared_code_id_);

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(w_view1, 0);
    enc.set_input_array(rs, 1);
    enc.set_input_array(os, 2);
    enc.set_input_array(isx, 3);
    enc.set_input_array(wsh, 4);
    enc.set_input_array(parts, 5);
    enc.set_input_array(inds, 6);
    enc.set_input_array(scores, 7);
    enc.set_input_array(residual, 8);
    enc.set_output_array(out, 9);
    enc.set_output_array(scratch, 10);
    enc.set_bytes(p, 11);

    const int n_tgs = m * nsel * nblk * nsplit;
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(n_tgs), 1, 1),
        MTL::Size(256, 1, 1));
  }

 private:
  int code_id_;
  int shared_code_id_;
  int hidden_;
  int inter_;
  int num_experts_;
  int top_k_;
  bool has_shared_;
  bool has_residual_;
  bool sum_slots_;
  int act_kind_;
  float act_p0_;
  float act_p1_;
  int out_dtype_;
};

// ----------------------------------------------------------------------------
// oQh v2 Trellis Primitive 7: MoE Prefill Tile Plan
// ----------------------------------------------------------------------------

class RumlxTrellisMoePlanPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxTrellisMoePlanPrimitive(
      mlx::core::Stream stream,
      int num_experts,
      int bm,
      int p_rows,
      int tmax)
      : RumlxMetalPrimitive(stream),
        num_experts_(num_experts),
        bm_(bm),
        p_rows_(p_rows),
        tmax_(tmax) {}

  const char* name() const override {
    return "RumlxTrellisMoePlan";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>&) override {
    return {
        mlx::core::Shape{tmax_, 4},
        mlx::core::Shape{p_rows_},
    };
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxTrellisMoePlanPrimitive*>(&other);
    return o != nullptr && num_experts_ == o->num_experts_ && bm_ == o->bm_ &&
           p_rows_ == o->p_rows_ && tmax_ == o->tmax_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    auto& out_tiles = outputs[0];
    auto& out_inv = outputs[1];
    allocate_output(out_tiles);
    allocate_output(out_inv);
    if (p_rows_ == 0 || tmax_ == 0) {
      return;
    }

    auto order = ensure_row_contiguous(inputs[0], enc);
    auto flat = ensure_row_contiguous(inputs[1], enc);
    auto* kernel = get_kernel("rumlx_mlx_base", "rumlx_trellis_moe_plan");

    RumlxTrellisMoePlanParamsHost p{};
    p.P = static_cast<uint32_t>(p_rows_);
    p.TMAX = static_cast<uint32_t>(tmax_);
    p.NE = num_experts_;
    p.BM = bm_;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(order, 0);
    enc.set_input_array(flat, 1);
    enc.set_output_array(out_tiles, 2);
    enc.set_output_array(out_inv, 3);
    enc.set_bytes(p, 4);
    enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(1024, 1, 1));
  }

 private:
  int num_experts_;
  int bm_;
  int p_rows_;
  int tmax_;
};

// ----------------------------------------------------------------------------
// oQh v2 Trellis Primitive 8: MoE Prefill Act + Rotate
// ----------------------------------------------------------------------------

class RumlxTrellisMoeActRotatePrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxTrellisMoeActRotatePrimitive(
      mlx::core::Stream stream,
      int p_rows,
      int inter,
      int rot_dn,
      int num_experts,
      bool has_shared,
      int act_kind,
      float act_p0,
      float act_p1)
      : RumlxMetalPrimitive(stream),
        p_rows_(p_rows),
        inter_(inter),
        rot_dn_(rot_dn),
        num_experts_(num_experts),
        has_shared_(has_shared),
        act_kind_(act_kind),
        act_p0_(act_p0),
        act_p1_(act_p1) {}

  const char* name() const override {
    return "RumlxTrellisMoeActRotate";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>&) override {
    const int xg = std::min(rot_dn_, 512);
    return {
        mlx::core::Shape{p_rows_, inter_},
        mlx::core::Shape{p_rows_, inter_ / xg},
    };
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxTrellisMoeActRotatePrimitive*>(&other);
    return o != nullptr && p_rows_ == o->p_rows_ && inter_ == o->inter_ &&
           rot_dn_ == o->rot_dn_ && num_experts_ == o->num_experts_ &&
           has_shared_ == o->has_shared_ && act_kind_ == o->act_kind_ &&
           act_p0_ == o->act_p0_ && act_p1_ == o->act_p1_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    auto& out_hr = outputs[0];
    auto& out_hs = outputs[1];
    allocate_output(out_hr);
    allocate_output(out_hs);
    if (p_rows_ == 0) {
      return;
    }

    auto gu = ensure_row_contiguous_aligned16(inputs[0], enc);
    auto order = ensure_row_contiguous(inputs[1], enc);
    auto flat = ensure_row_contiguous(inputs[2], enc);
    auto isx = ensure_row_contiguous(inputs[3], enc);
    auto* kernel = get_kernel("rumlx_mlx_base", "rumlx_trellis_moe_act_rotate");

    RumlxTrellisMoeActRotParamsHost p{};
    p.P = p_rows_;
    p.K = inter_;
    p.ROT = rot_dn_;
    p.NE = num_experts_;
    p.HAS_SH = has_shared_ ? 1 : 0;
    p.ACT_KIND = act_kind_;
    p.ACT_P0 = act_p0_;
    p.ACT_P1 = act_p1_;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(gu, 0);
    enc.set_input_array(order, 1);
    enc.set_input_array(flat, 2);
    enc.set_input_array(isx, 3);
    enc.set_output_array(out_hr, 4);
    enc.set_output_array(out_hs, 5);
    enc.set_bytes(p, 6);
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(p_rows_), static_cast<NS::UInteger>(inter_ / rot_dn_), 1),
        MTL::Size(static_cast<NS::UInteger>(rot_dn_ / 16), 1, 1));
  }

 private:
  int p_rows_;
  int inter_;
  int rot_dn_;
  int num_experts_;
  bool has_shared_;
  int act_kind_;
  float act_p0_;
  float act_p1_;
};

// ----------------------------------------------------------------------------
// oQh v2 Trellis Primitive 9: MoE Prefill Gather GEMM (NAX M5+ or Metal 3.2 SIMD)
// ----------------------------------------------------------------------------

class RumlxTrellisMoeGemmPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxTrellisMoeGemmPrimitive(
      mlx::core::Stream stream,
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
      bool use_nax)
      : RumlxMetalPrimitive(stream),
        code_id_(code_id),
        shared_code_id_(shared_code_id),
        n_out_(n_out),
        k_in_(k_in),
        rot_in_(rot_in),
        num_experts_(num_experts),
        topk1_(topk1),
        has_shared_(has_shared),
        is_down_(is_down),
        bm_(bm),
        p_rows_(p_rows),
        use_nax_(use_nax) {}

  const char* name() const override {
    return use_nax_ ? "RumlxTrellisMoeGemmNax" : "RumlxTrellisMoeGemmSimd";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>&) override {
    return {mlx::core::Shape{p_rows_, n_out_}};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxTrellisMoeGemmPrimitive*>(&other);
    return o != nullptr && code_id_ == o->code_id_ &&
           shared_code_id_ == o->shared_code_id_ && n_out_ == o->n_out_ &&
           k_in_ == o->k_in_ && rot_in_ == o->rot_in_ &&
           num_experts_ == o->num_experts_ && topk1_ == o->topk1_ &&
           has_shared_ == o->has_shared_ && is_down_ == o->is_down_ &&
           bm_ == o->bm_ && p_rows_ == o->p_rows_ && use_nax_ == o->use_nax_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    auto& out = outputs[0];
    allocate_output(out);
    if (p_rows_ == 0 || n_out_ == 0) {
      return;
    }

    // NEVER copy 1-expert view `w_view1`!
    const auto& w_view1 = inputs[0];
    if (!w_view1.flags().row_contiguous) {
      throw std::invalid_argument("[RumlxTrellisMoeGemm] w_view1 must be row_contiguous");
    }
    const auto& wsh = has_shared_ ? ensure_row_contiguous_aligned16(inputs[1], enc) : w_view1;
    auto x = ensure_row_contiguous_aligned16(inputs[2], enc);
    auto xsum = ensure_row_contiguous(inputs[3], enc);
    auto rs = ensure_row_contiguous(inputs[4], enc);
    auto rssh = ensure_row_contiguous(inputs[5], enc);
    auto os = ensure_row_contiguous(inputs[6], enc);
    auto ossh = ensure_row_contiguous(inputs[7], enc);
    auto tiles = ensure_row_contiguous(inputs[8], enc);
    auto order = ensure_row_contiguous(inputs[9], enc);
    auto scores = ensure_row_contiguous(inputs[10], enc);
    auto sgl = ensure_row_contiguous(inputs[11], enc);

    const int tmax = static_cast<int>(tiles.size() / 4);
    if (tmax == 0) {
      return;
    }

    MTL::ComputePipelineState* kernel = nullptr;
    if (use_nax_) {
      if (bm_ != 16 && bm_ != 32) {
        throw std::invalid_argument("[RumlxTrellisMoeGemmNax] bm must be 16 or 32");
      }
      std::ostringstream defs;
      defs << "#define RUMLX_TRELLIS_CODE " << code_id_ << "\n"
           << "#define RUMLX_TRELLIS_SHARED_CODE " << shared_code_id_ << "\n"
           << "#define RUMLX_TRELLIS_BM " << bm_ << "\n";
      kernel = get_trellis_nax_jit_kernel(
          metal_device().mtl_device(), defs.str(), "rumlx_trellis_moe_gemm_nax");
    } else {
      if (bm_ != 16) {
        throw std::invalid_argument("[RumlxTrellisMoeGemmSimd] bm must be 16");
      }
      const int32_t code_fc = code_id_;
      const int32_t sh_fc = shared_code_id_;
      const std::string hash_name =
          "rumlx_trellis_moe_gemm_simd_c" + std::to_string(code_fc) +
          "_s" + std::to_string(sh_fc);
      mlx::core::metal::MTLFCList fcs = {
          {&code_fc, MTL::DataTypeInt, 0},
          {&sh_fc, MTL::DataTypeInt, 1},
      };
      kernel = get_kernel_fc(
          "rumlx_mlx_base", "rumlx_trellis_moe_gemm_simd", hash_name, fcs);
    }

    RumlxTrellisMoeGemmParamsHost p{};
    p.N = n_out_;
    p.K = k_in_;
    p.NE = num_experts_;
    p.TOPK1 = topk1_;
    p.HAS_SH = has_shared_ ? 1 : 0;
    p.DN = is_down_ ? 1 : 0;
    p.REM = (k_in_ / 16) % 32;
    p.XG = std::min(rot_in_, 512);
    p.centre = trellis_centre_host(code_id_);
    p.centre_sh = trellis_centre_host(shared_code_id_);

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(w_view1, 0);
    enc.set_input_array(wsh, 1);
    enc.set_input_array(x, 2);
    enc.set_input_array(xsum, 3);
    enc.set_input_array(rs, 4);
    enc.set_input_array(rssh, 5);
    enc.set_input_array(os, 6);
    enc.set_input_array(ossh, 7);
    enc.set_input_array(tiles, 8);
    enc.set_input_array(order, 9);
    enc.set_input_array(scores, 10);
    enc.set_input_array(sgl, 11);
    enc.set_output_array(out, 12);
    enc.set_bytes(p, 13);
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(n_out_ / 128), static_cast<NS::UInteger>(tmax), 1),
        MTL::Size(128, 1, 1));
  }

 private:
  int code_id_;
  int shared_code_id_;
  int n_out_;
  int k_in_;
  int rot_in_;
  int num_experts_;
  int topk1_;
  bool has_shared_;
  bool is_down_;
  int bm_;
  int p_rows_;
  bool use_nax_;
};

// ----------------------------------------------------------------------------
// oQh v2 Trellis Primitive 10: MoE Prefill Combine
// ----------------------------------------------------------------------------

class RumlxTrellisMoeCombinePrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxTrellisMoeCombinePrimitive(
      mlx::core::Stream stream,
      int m_rows,
      int hidden,
      int topk1,
      bool has_residual,
      int out_dtype)
      : RumlxMetalPrimitive(stream),
        m_rows_(m_rows),
        hidden_(hidden),
        topk1_(topk1),
        has_residual_(has_residual),
        out_dtype_(out_dtype) {}

  const char* name() const override {
    return "RumlxTrellisMoeCombine";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>&) override {
    return {mlx::core::Shape{m_rows_, hidden_}};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxTrellisMoeCombinePrimitive*>(&other);
    return o != nullptr && m_rows_ == o->m_rows_ && hidden_ == o->hidden_ &&
           topk1_ == o->topk1_ && has_residual_ == o->has_residual_ &&
           out_dtype_ == o->out_dtype_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    auto& out = outputs[0];
    allocate_output(out);
    if (m_rows_ == 0 || hidden_ == 0) {
      return;
    }

    auto residual = has_residual_ ? ensure_row_contiguous(inputs[0], enc) : inputs[1];
    auto contrib = ensure_row_contiguous(inputs[1], enc);
    auto inv = ensure_row_contiguous(inputs[2], enc);

    const int32_t odt_fc = out_dtype_;
    const std::string hash_name =
        "rumlx_trellis_moe_combine_o" + std::to_string(odt_fc);
    mlx::core::metal::MTLFCList fcs = {
        {&odt_fc, MTL::DataTypeInt, 4},
    };
    auto* kernel = get_kernel_fc(
        "rumlx_mlx_base", "rumlx_trellis_moe_combine", hash_name, fcs);

    RumlxTrellisMoeCombineParamsHost p{};
    p.M = m_rows_;
    p.N = hidden_;
    p.TOPK1 = topk1_;
    p.HAS_RES = has_residual_ ? 1 : 0;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(residual, 0);
    enc.set_input_array(contrib, 1);
    enc.set_input_array(inv, 2);
    enc.set_output_array(out, 3);
    enc.set_bytes(p, 4);

    const NS::UInteger total4 =
        static_cast<NS::UInteger>((static_cast<size_t>(m_rows_) * static_cast<size_t>(hidden_)) / 4u);
    const NS::UInteger tg = std::min<NS::UInteger>(256u, total4);
    enc.dispatch_threads(MTL::Size(total4, 1, 1), MTL::Size(tg, 1, 1));
  }

 private:
  int m_rows_;
  int hidden_;
  int topk1_;
  bool has_residual_;
  int out_dtype_;
};

} // namespace
} // namespace rumlx



extern "C" int rumlx_prim_oqh_qmv(
    mlx_array* res,
    const mlx_array x,
    const mlx_array w,
    const mlx_array rscale,
    const mlx_array w_b,
    const mlx_array rscale_b,
    int bits,
    bool has_pair,
    const mlx_stream s) {
  try {
    if (!res) {
      throw std::invalid_argument("[rumlx_prim_oqh_qmv] null output handle");
    }
    if (!rumlx::oqh_valid_bits(bits)) {
      throw std::invalid_argument("[rumlx_prim_oqh_qmv] bits must be in {2,3,4,5,6,8}");
    }
    const auto& ax = mlx_array_get_(x);
    const auto& aw = mlx_array_get_(w);
    const auto& ar = mlx_array_get_(rscale);
    (void)rumlx::metal_dtype_tag(ax.dtype());
    if (aw.ndim() != 2 || aw.dtype() != mlx::core::uint32 || ar.dtype() != ax.dtype()) {
      throw std::invalid_argument("[rumlx_prim_oqh_qmv] invalid w or rscale shape/dtype");
    }
    const int k = rumlx::oqh_in_width(aw, bits);
    const int n = aw.shape(0);
    if (k <= 0 || (k % 16) != 0 || n <= 0) {
      throw std::invalid_argument(
          "[rumlx_prim_oqh_qmv] requires k > 0 (divisible by 16) and n > 0");
    }
    if (has_pair && (n % 4) != 0) {
      throw std::invalid_argument(
          "[rumlx_prim_oqh_qmv] paired mode requires n divisible by 4");
    }
    if (ax.ndim() < 1 || ax.shape(-1) != k || ar.shape(0) != n) {
      throw std::invalid_argument("[rumlx_prim_oqh_qmv] dimension mismatch");
    }
    std::vector<mlx::core::array> in = {ax, aw, ar};
    if (has_pair) {
      const auto& awb = mlx_array_get_(w_b);
      const auto& arb = mlx_array_get_(rscale_b);
      if (awb.shape() != aw.shape() || arb.shape() != ar.shape() ||
          awb.dtype() != mlx::core::uint32 || arb.dtype() != ax.dtype()) {
        throw std::invalid_argument("[rumlx_prim_oqh_qmv] pair weight/rscale mismatch");
      }
      in.push_back(awb);
      in.push_back(arb);
    }
    auto out_shape = ax.shape();
    out_shape.back() = has_pair ? (2 * n) : n;
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxOqhQmvPrimitive>(
        stream, bits, false, false, has_pair);
    auto outputs = mlx::core::array::make_arrays({std::move(out_shape)}, {ax.dtype()}, prim, in);
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_oqh_qmv: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_oqh_gather_qmv(
    mlx_array* res,
    const mlx_array x,
    const mlx_array w,
    const mlx_array rscale,
    const mlx_array indices,
    const mlx_array w_b,
    const mlx_array rscale_b,
    int bits,
    bool has_pair,
    const mlx_stream s) {
  try {
    if (!res) {
      throw std::invalid_argument("[rumlx_prim_oqh_gather_qmv] null output handle");
    }
    if (!rumlx::oqh_valid_bits(bits)) {
      throw std::invalid_argument("[rumlx_prim_oqh_gather_qmv] bits must be in {2,3,4,5,6,8}");
    }
    const auto& ax = mlx_array_get_(x);
    const auto& aw = mlx_array_get_(w);
    const auto& ar = mlx_array_get_(rscale);
    const auto& aidx = mlx_array_get_(indices);
    (void)rumlx::metal_dtype_tag(ax.dtype());
    if (aw.ndim() != 3 || aw.dtype() != mlx::core::uint32 || ar.dtype() != ax.dtype() ||
        aidx.dtype() != mlx::core::uint32) {
      throw std::invalid_argument("[rumlx_prim_oqh_gather_qmv] invalid input rank or dtype");
    }
    const int k = rumlx::oqh_in_width(aw, bits);
    const int n = aw.shape(1);
    if (k <= 0 || (k % 16) != 0 || n <= 0) {
      throw std::invalid_argument(
          "[rumlx_prim_oqh_gather_qmv] requires k > 0 (divisible by 16) and n > 0");
    }
    if (has_pair && (n % 4) != 0) {
      throw std::invalid_argument(
          "[rumlx_prim_oqh_gather_qmv] paired mode requires n divisible by 4");
    }
    if (ax.ndim() < 1 || ax.shape(-1) != k) {
      throw std::invalid_argument("[rumlx_prim_oqh_gather_qmv] x dimension mismatch");
    }
    const size_t x_rows = ax.size() / static_cast<size_t>(k);
    const size_t n_idx = aidx.size();
    if (x_rows != 1u && x_rows != n_idx) {
      throw std::invalid_argument("[rumlx_prim_oqh_gather_qmv] x rows must be 1 or indices.size()");
    }
    const bool shared_x = (x_rows == 1u);
    std::vector<mlx::core::array> in = {ax, aw, ar, aidx};
    if (has_pair) {
      const auto& awb = mlx_array_get_(w_b);
      const auto& arb = mlx_array_get_(rscale_b);
      if (awb.shape() != aw.shape() || arb.shape() != ar.shape() ||
          awb.dtype() != mlx::core::uint32 || arb.dtype() != ax.dtype()) {
        throw std::invalid_argument("[rumlx_prim_oqh_gather_qmv] pair weight/rscale mismatch");
      }
      in.push_back(awb);
      in.push_back(arb);
    }
    auto out_shape = aidx.shape();
    out_shape.push_back(has_pair ? (2 * n) : n);
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxOqhQmvPrimitive>(
        stream, bits, true, shared_x, has_pair);
    auto outputs = mlx::core::array::make_arrays({std::move(out_shape)}, {ax.dtype()}, prim, in);
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_oqh_gather_qmv: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_oqh_rmsnorm_had(
    mlx_array* out_rot,
    mlx_array* out_plain,
    const mlx_array x,
    const mlx_array weight,
    const mlx_array signs,
    float eps,
    const mlx_stream s) {
  try {
    if (!out_rot || !out_plain) {
      throw std::invalid_argument("[rumlx_prim_oqh_rmsnorm_had] null output handle");
    }
    const auto& ax = mlx_array_get_(x);
    const auto& aw = mlx_array_get_(weight);
    const auto& asg = mlx_array_get_(signs);
    (void)rumlx::metal_dtype_tag(ax.dtype());
    if (ax.ndim() < 1 || aw.dtype() != ax.dtype() || asg.dtype() != ax.dtype()) {
      throw std::invalid_argument("[rumlx_prim_oqh_rmsnorm_had] invalid rank or dtype");
    }
    const int D = ax.shape(-1);
    if (D <= 0 || (D % 256) != 0 || D > 8192 ||
        static_cast<int>(aw.size()) != D || static_cast<int>(asg.size()) != D) {
      throw std::invalid_argument(
          "[rumlx_prim_oqh_rmsnorm_had] requires D % 256 == 0, D <= 8192, matching weight & signs");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxOqhRmsNormHadPrimitive>(stream, eps);
    auto outputs = mlx::core::array::make_arrays(
        {ax.shape(), ax.shape()}, {ax.dtype(), ax.dtype()}, prim, {ax, aw, asg});
    mlx_array_set_(*out_rot, std::move(outputs[0]));
    mlx_array_set_(*out_plain, std::move(outputs[1]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_oqh_rmsnorm_had: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_oqh_act_had(
    mlx_array* res,
    const mlx_array a,
    const mlx_array b,
    const mlx_array signs,
    int block,
    int mode,
    bool split,
    float limit,
    const mlx_stream s) {
  try {
    if (!res) {
      throw std::invalid_argument("[rumlx_prim_oqh_act_had] null output handle");
    }
    if (block != 128 && block != 256) {
      throw std::invalid_argument("[rumlx_prim_oqh_act_had] block must be 128 or 256");
    }
    if (mode != 0 && mode != 2 && mode != 3) {
      throw std::invalid_argument("[rumlx_prim_oqh_act_had] mode must be 0, 2, or 3");
    }
    const auto& aa = mlx_array_get_(a);
    const auto& ab = mlx_array_get_(b);
    const auto& asg = mlx_array_get_(signs);
    (void)rumlx::metal_dtype_tag(aa.dtype());
    if (aa.ndim() < 1 || asg.dtype() != aa.dtype()) {
      throw std::invalid_argument("[rumlx_prim_oqh_act_had] invalid rank or dtype");
    }
    auto out_shape = aa.shape();
    if (split) {
      if ((out_shape.back() % 2) != 0) {
        throw std::invalid_argument("[rumlx_prim_oqh_act_had] split input last dim must be even");
      }
      out_shape.back() /= 2;
    } else if (mode != 3 && (ab.shape() != aa.shape() || ab.dtype() != aa.dtype())) {
      throw std::invalid_argument("[rumlx_prim_oqh_act_had] pair input b shape/dtype mismatch");
    }
    const int L = out_shape.back();
    if (L <= 0 || (L % block) != 0 || static_cast<int>(asg.size()) != L) {
      throw std::invalid_argument("[rumlx_prim_oqh_act_had] L must be divisible by block and match signs");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxOqhActHadPrimitive>(stream, block, mode, split, limit);
    auto outputs = mlx::core::array::make_arrays(
        {std::move(out_shape)}, {aa.dtype()}, prim, {aa, (mode == 3 || split) ? aa : ab, asg});
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_oqh_act_had: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_oqh_gnorm_had(
    mlx_array* out_rot,
    mlx_array* out_plain,
    const mlx_array x,
    const mlx_array z,
    const mlx_array weight,
    const mlx_array signs,
    float eps,
    int block,
    int gate_act,
    const mlx_stream s) {
  try {
    if (!out_rot || !out_plain) {
      throw std::invalid_argument("[rumlx_prim_oqh_gnorm_had] null output handle");
    }
    if (block != 128 && block != 256) {
      throw std::invalid_argument("[rumlx_prim_oqh_gnorm_had] block must be 128 or 256");
    }
    if (gate_act != 0 && gate_act != 1) {
      throw std::invalid_argument("[rumlx_prim_oqh_gnorm_had] gate_act must be 0 (SiLU) or 1 (Sigmoid)");
    }
    const auto& ax = mlx_array_get_(x);
    const auto& az = mlx_array_get_(z);
    const auto& aw = mlx_array_get_(weight);
    const auto& asg = mlx_array_get_(signs);
    (void)rumlx::metal_float_dtype_tag(ax.dtype());
    (void)rumlx::metal_dtype_tag(az.dtype());
    if (ax.shape() != az.shape() || aw.dtype() != az.dtype() || asg.dtype() != az.dtype()) {
      throw std::invalid_argument("[rumlx_prim_oqh_gnorm_had] shape/dtype mismatch");
    }
    const int Ls = static_cast<int>(asg.size());
    if (static_cast<int>(aw.size()) != 128 || Ls <= 0 || (Ls % block) != 0 ||
        (ax.size() % static_cast<size_t>(Ls)) != 0u) {
      throw std::invalid_argument(
          "[rumlx_prim_oqh_gnorm_had] requires 128-dim weight and signs.size() % block == 0 dividing x.size()");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxOqhGnormHadPrimitive>(stream, eps, block, gate_act);
    auto outputs = mlx::core::array::make_arrays(
        {ax.shape(), ax.shape()}, {az.dtype(), az.dtype()}, prim, {ax, az, aw, asg});
    mlx_array_set_(*out_rot, std::move(outputs[0]));
    mlx_array_set_(*out_plain, std::move(outputs[1]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_oqh_gnorm_had: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_trellis_dense_gemv(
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
    const mlx_stream s) {
  try {
    if (!res) {
      throw std::invalid_argument("[rumlx_prim_trellis_dense_gemv] null output handle");
    }
    if (!rumlx::trellis_valid_code(code_id)) {
      throw std::invalid_argument("[rumlx_prim_trellis_dense_gemv] invalid code_id");
    }
    const auto& aw = mlx_array_get_(words);
    const auto& ax = mlx_array_get_(x);
    const auto& ais = mlx_array_get_(isign);
    const auto& aos = mlx_array_get_(osign);
    const auto& ars = mlx_array_get_(rs);
    if (ax.dtype() != mlx::core::bfloat16 || aw.dtype() != mlx::core::uint32 ||
        ais.dtype() != mlx::core::uint32 || aos.dtype() != mlx::core::uint32 ||
        ars.dtype() != mlx::core::float32) {
      throw std::invalid_argument("[rumlx_prim_trellis_dense_gemv] invalid input dtype");
    }
    if (n_out <= 0 || (n_out % 128) != 0 || k_in <= 0 || (k_in % 128) != 0 ||
        rot_in < 128 || rot_in > 4096 || (rot_in & (rot_in - 1)) != 0 || (k_in % rot_in) != 0 ||
        ((k_in % 512) == 0 && rot_in < 512) || ((k_in % 512) != 0 && k_in > 2560)) {
      throw std::invalid_argument("[rumlx_prim_trellis_dense_gemv] invalid N/K/rot_in");
    }
    auto out_shape = ax.shape();
    out_shape.back() = n_out;
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxTrellisDenseGemvPrimitive>(
        stream, code_id, n_out, k_in, rot_in);
    auto outputs = mlx::core::array::make_arrays(
        {std::move(out_shape)}, {mlx::core::bfloat16}, prim, {aw, ax, ais, aos, ars});
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_trellis_dense_gemv: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_trellis_rotate(
    mlx_array* out_xr,
    mlx_array* out_xsum,
    const mlx_array x,
    const mlx_array isign,
    int rot_in,
    int pad_m,
    const mlx_stream s) {
  try {
    if (!out_xr || !out_xsum) {
      throw std::invalid_argument("[rumlx_prim_trellis_rotate] null output handle");
    }
    const auto& ax = mlx_array_get_(x);
    const auto& ais = mlx_array_get_(isign);
    if (ax.ndim() != 2 || ax.dtype() != mlx::core::bfloat16 ||
        ais.dtype() != mlx::core::uint32) {
      throw std::invalid_argument("[rumlx_prim_trellis_rotate] expects 2D BF16 x and UInt32 isign");
    }
    const int k = ax.shape(1);
    if (k <= 0 || rot_in < 128 || rot_in > 4096 || (rot_in & (rot_in - 1)) != 0 ||
        (k % rot_in) != 0 || pad_m < ax.shape(0)) {
      throw std::invalid_argument("[rumlx_prim_trellis_rotate] invalid K/rot_in/pad_m");
    }
    const int xg = std::min(rot_in, 512);
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxTrellisRotatePrimitive>(stream, rot_in, pad_m);
    auto outputs = mlx::core::array::make_arrays(
        {mlx::core::Shape{pad_m, k}, mlx::core::Shape{pad_m, k / xg}},
        {mlx::core::float16, mlx::core::float32},
        prim,
        {ax, ais});
    mlx_array_set_(*out_xr, std::move(outputs[0]));
    mlx_array_set_(*out_xsum, std::move(outputs[1]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_trellis_rotate: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_trellis_dense_gemm(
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
    const mlx_stream s) {
  try {
    if (!res) {
      throw std::invalid_argument("[rumlx_prim_trellis_dense_gemm] null output handle");
    }
    if (!rumlx::trellis_valid_code(code_id)) {
      throw std::invalid_argument("[rumlx_prim_trellis_dense_gemm] invalid code_id");
    }
    const auto& aw = mlx_array_get_(words);
    const auto& axr = mlx_array_get_(xr);
    const auto& axs = mlx_array_get_(xsum);
    const auto& ars = mlx_array_get_(rs);
    const auto& aos = mlx_array_get_(osign);
    if (aw.dtype() != mlx::core::uint32 || axr.dtype() != mlx::core::float16 ||
        axs.dtype() != mlx::core::float32 || ars.dtype() != mlx::core::float32 ||
        aos.dtype() != mlx::core::uint32) {
      throw std::invalid_argument("[rumlx_prim_trellis_dense_gemm] invalid input dtype");
    }
    if (m_rows < 0 || n_out <= 0 || (n_out % 128) != 0 || k_in <= 0 || (k_in % 128) != 0 ||
        rot_in < 128 || rot_in > 4096 || (rot_in & (rot_in - 1)) != 0 || (k_in % rot_in) != 0) {
      throw std::invalid_argument("[rumlx_prim_trellis_dense_gemm] invalid M/N/K/rot_in");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxTrellisDenseGemmPrimitive>(
        stream, code_id, m_rows, n_out, k_in, rot_in, use_nax);
    auto outputs = mlx::core::array::make_arrays(
        {mlx::core::Shape{m_rows, n_out}},
        {mlx::core::bfloat16},
        prim,
        {aw, axr, axs, ars, aos});
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_trellis_dense_gemm: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_trellis_dequant(
    mlx_array* res,
    const mlx_array words,
    const mlx_array rs,
    const mlx_array isign,
    const mlx_array osign,
    int code_id,
    int n_out,
    int k_in,
    int rot_in,
    const mlx_stream s) {
  try {
    if (!res) {
      throw std::invalid_argument("[rumlx_prim_trellis_dequant] null output handle");
    }
    if (!rumlx::trellis_valid_code(code_id)) {
      throw std::invalid_argument("[rumlx_prim_trellis_dequant] invalid code_id");
    }
    const auto& aw = mlx_array_get_(words);
    const auto& ars = mlx_array_get_(rs);
    const auto& ais = mlx_array_get_(isign);
    const auto& aos = mlx_array_get_(osign);
    if (aw.dtype() != mlx::core::uint32 || ars.dtype() != mlx::core::float32 ||
        ais.dtype() != mlx::core::uint32 || aos.dtype() != mlx::core::uint32) {
      throw std::invalid_argument("[rumlx_prim_trellis_dequant] invalid input dtype");
    }
    if (n_out <= 0 || (n_out % 128) != 0 || k_in <= 0 || (k_in % 128) != 0 ||
        rot_in < 128 || rot_in > 4096 || (rot_in & (rot_in - 1)) != 0 || (k_in % rot_in) != 0) {
      throw std::invalid_argument("[rumlx_prim_trellis_dequant] invalid N/K/rot_in");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxTrellisDequantPrimitive>(
        stream, code_id, n_out, k_in, rot_in);
    auto outputs = mlx::core::array::make_arrays(
        {mlx::core::Shape{n_out, k_in}},
        {mlx::core::bfloat16},
        prim,
        {aw, ars, ais, aos});
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_trellis_dequant: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_trellis_moe_decode_gu(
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
    const mlx_stream s) {
  try {
    if (!res) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_decode_gu] null output handle");
    }
    if (!rumlx::trellis_valid_code(code_id) || !rumlx::trellis_valid_code(shared_code_id)) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_decode_gu] invalid code_id");
    }
    if (hidden <= 0 || (hidden % 128) != 0 || inter <= 0 || (inter % 128) != 0) {
      throw std::invalid_argument(
          "[rumlx_prim_trellis_moe_decode_gu] hidden and inter must be > 0 and divisible by 128");
    }
    if (num_experts <= 0 || num_experts >= 1024 || top_k <= 0) {
      throw std::invalid_argument(
          "[rumlx_prim_trellis_moe_decode_gu] requires 0 < num_experts < 1024 and top_k > 0");
    }
    const int rot_gu = rumlx::trellis_rot_in_host(hidden);
    const int kr = (hidden % 512 != 0) ? hidden : std::min(1024, rot_gu);
    if (kr <= 0 || kr > 4096 || (hidden % kr) != 0) {
      throw std::invalid_argument(
          "[rumlx_prim_trellis_moe_decode_gu] invalid hidden kr (must be <= 4096 and divide hidden)");
    }
    const auto& aw = mlx_array_get_(w_view1);
    const auto& ars = mlx_array_get_(rs);
    const auto& aos = mlx_array_get_(os);
    const auto& awsh = mlx_array_get_(wsh);
    const auto& aisg = mlx_array_get_(isg);
    const auto& ax = mlx_array_get_(x);
    const auto& ainds = mlx_array_get_(inds);
    const auto& agw = mlx_array_get_(gw);
    if (aw.dtype() != mlx::core::uint32 || ars.dtype() != mlx::core::float32 ||
        aos.dtype() != mlx::core::uint32 || aisg.dtype() != mlx::core::uint32 ||
        ax.dtype() != mlx::core::bfloat16 || ainds.dtype() != mlx::core::uint32 ||
        agw.dtype() != mlx::core::bfloat16 ||
        (has_shared && awsh.dtype() != mlx::core::uint32)) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_decode_gu] input dtype mismatch");
    }
    if (ax.size() % static_cast<size_t>(hidden) != 0u) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_decode_gu] x size not divisible by hidden");
    }
    const int m = static_cast<int>(ax.size() / static_cast<size_t>(hidden));
    const size_t ne_total = static_cast<size_t>(num_experts + (has_shared ? 1 : 0));
    const size_t w_one_elems = static_cast<size_t>(2 * inter) *
        (static_cast<size_t>(hidden) * static_cast<size_t>(rumlx::trellis_words_per_tile_host(code_id)) / 256u);
    if (aw.size() < w_one_elems ||
        ars.size() < ne_total * static_cast<size_t>(2 * inter) ||
        aos.size() < ne_total * static_cast<size_t>(2 * inter / 32) ||
        aisg.size() < static_cast<size_t>(hidden / 32) ||
        ainds.size() < static_cast<size_t>(m) * static_cast<size_t>(top_k)) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_decode_gu] input buffer too small");
    }
    if (has_shared) {
      const size_t wsh_elems = static_cast<size_t>(2 * inter) *
          (static_cast<size_t>(hidden) * static_cast<size_t>(rumlx::trellis_words_per_tile_host(shared_code_id)) / 256u);
      if (awsh.size() < wsh_elems || agw.size() < static_cast<size_t>(hidden)) {
        throw std::invalid_argument("[rumlx_prim_trellis_moe_decode_gu] shared buffer too small");
      }
    }
    const int nsplit = hidden / kr;
    const int nsel = top_k + (has_shared ? 1 : 0);
    const int total = m * nsel * nsplit * (2 * inter) + (has_shared ? m : 0);
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxTrellisMoeDecodeGuPrimitive>(
        stream, code_id, shared_code_id, hidden, inter, num_experts, top_k, has_shared);
    auto outputs = mlx::core::array::make_arrays(
        {mlx::core::Shape{total}},
        {mlx::core::float32},
        prim,
        {aw, ars, aos, awsh, aisg, ax, ainds, agw});
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_trellis_moe_decode_gu: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_trellis_moe_decode_dn(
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
    const mlx_stream s) {
  try {
    if (!res) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_decode_dn] null output handle");
    }
    if (!rumlx::trellis_valid_code(code_id) || !rumlx::trellis_valid_code(shared_code_id)) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_decode_dn] invalid code_id");
    }
    if (hidden <= 0 || (hidden % 128) != 0 || inter <= 0 || (inter % 128) != 0) {
      throw std::invalid_argument(
          "[rumlx_prim_trellis_moe_decode_dn] hidden and inter must be > 0 and divisible by 128");
    }
    if (num_experts <= 0 || num_experts >= 1024 || top_k <= 0) {
      throw std::invalid_argument(
          "[rumlx_prim_trellis_moe_decode_dn] requires 0 < num_experts < 1024 and top_k > 0");
    }
    const int rot_gu = rumlx::trellis_rot_in_host(hidden);
    const int kr_gu = (hidden % 512 != 0) ? hidden : std::min(1024, rot_gu);
    const int rot_dn = rumlx::trellis_rot_in_host(inter);
    const int kr_dn = (inter % 512 != 0) ? inter : std::min(2048, rot_dn);
    if (kr_gu <= 0 || kr_gu > 4096 || (hidden % kr_gu) != 0 ||
        kr_dn <= 0 || kr_dn > 4096 || (inter % kr_dn) != 0) {
      throw std::invalid_argument(
          "[rumlx_prim_trellis_moe_decode_dn] invalid kr_gu/kr_dn (must be <= 4096)");
    }
    const auto& aw = mlx_array_get_(w_view1);
    const auto& ars = mlx_array_get_(rs);
    const auto& aos = mlx_array_get_(os);
    const auto& aisx = mlx_array_get_(isx);
    const auto& awsh = mlx_array_get_(wsh);
    const auto& aparts = mlx_array_get_(parts);
    const auto& ainds = mlx_array_get_(inds);
    const auto& ascores = mlx_array_get_(scores);
    const auto& ares = mlx_array_get_(residual);

    if (aw.dtype() != mlx::core::uint32 || ars.dtype() != mlx::core::float32 ||
        aos.dtype() != mlx::core::uint32 || aisx.dtype() != mlx::core::uint32 ||
        aparts.dtype() != mlx::core::float32 || ainds.dtype() != mlx::core::uint32 ||
        ascores.dtype() != mlx::core::bfloat16 ||
        (has_shared && awsh.dtype() != mlx::core::uint32)) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_decode_dn] input dtype mismatch");
    }
    if (ainds.size() % static_cast<size_t>(top_k) != 0u) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_decode_dn] inds size not divisible by top_k");
    }
    const int m = static_cast<int>(ainds.size() / static_cast<size_t>(top_k));
    const int nspg = hidden / kr_gu;
    const int nsplit = inter / kr_dn;
    const int nsel = top_k + (has_shared ? 1 : 0);

    mlx::core::Shape out_shape;
    mlx::core::Dtype dt = mlx::core::bfloat16;
    if (sum_slots) {
      out_shape = mlx::core::Shape{m, hidden};
      dt = rumlx::gguf_embed_out_dtype(out_dtype, "[rumlx_prim_trellis_moe_decode_dn]");
    } else {
      out_shape = mlx::core::Shape{m, nsel * nsplit, hidden};
      dt = (nsplit == 1) ? mlx::core::bfloat16 : mlx::core::float32;
    }

    const size_t ne_total = static_cast<size_t>(num_experts + (has_shared ? 1 : 0));
    const size_t w_one_elems = static_cast<size_t>(hidden) *
        (static_cast<size_t>(inter) * static_cast<size_t>(rumlx::trellis_words_per_tile_host(code_id)) / 256u);
    const size_t min_parts = static_cast<size_t>(m) * static_cast<size_t>(nsel) *
        static_cast<size_t>(nspg) * static_cast<size_t>(2 * inter) +
        (has_shared ? static_cast<size_t>(m) : 0u);
    if (aw.size() < w_one_elems ||
        ars.size() < ne_total * static_cast<size_t>(hidden) ||
        aos.size() < ne_total * static_cast<size_t>(hidden / 32) ||
        aisx.size() < ne_total * static_cast<size_t>(inter / 32) ||
        aparts.size() < min_parts ||
        ascores.size() < static_cast<size_t>(m) * static_cast<size_t>(top_k)) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_decode_dn] input buffer too small");
    }
    if (has_shared) {
      const size_t wsh_elems = static_cast<size_t>(hidden) *
          (static_cast<size_t>(inter) * static_cast<size_t>(rumlx::trellis_words_per_tile_host(shared_code_id)) / 256u);
      if (awsh.size() < wsh_elems) {
        throw std::invalid_argument("[rumlx_prim_trellis_moe_decode_dn] shared wsh buffer too small");
      }
    }
    if (has_residual) {
      if (ares.dtype() != dt || ares.size() < static_cast<size_t>(m) * static_cast<size_t>(hidden)) {
        throw std::invalid_argument("[rumlx_prim_trellis_moe_decode_dn] residual dtype/size mismatch");
      }
    }

    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxTrellisMoeDecodeDnPrimitive>(
        stream, code_id, shared_code_id, hidden, inter, num_experts, top_k,
        has_shared, has_residual, sum_slots, act_kind, act_p0, act_p1, out_dtype);
    auto outputs = mlx::core::array::make_arrays(
        {std::move(out_shape)},
        {dt},
        prim,
        {aw, ars, aos, aisx, awsh, aparts, ainds, ascores, ares});
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_trellis_moe_decode_dn: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_trellis_moe_plan(
    mlx_array* out_tiles,
    mlx_array* out_inv,
    const mlx_array order,
    const mlx_array flat,
    int num_experts,
    int bm,
    int p_rows,
    int tmax,
    const mlx_stream s) {
  try {
    if (!out_tiles || !out_inv) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_plan] null output handle");
    }
    if (num_experts <= 0 || num_experts >= 1024) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_plan] requires 0 < num_experts < 1024");
    }
    if (bm != 16 && bm != 32) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_plan] bm must be 16 or 32");
    }
    if (p_rows < 0 || tmax < 0 || (p_rows > 0 && tmax <= 0)) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_plan] invalid p_rows or tmax");
    }
    const auto& aord = mlx_array_get_(order);
    const auto& aflat = mlx_array_get_(flat);
    if (aord.dtype() != mlx::core::uint32 || aflat.dtype() != mlx::core::uint32) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_plan] expects UInt32 order and flat");
    }
    if (aord.size() < static_cast<size_t>(p_rows) || aflat.size() < static_cast<size_t>(p_rows)) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_plan] order/flat buffer too small");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxTrellisMoePlanPrimitive>(
        stream, num_experts, bm, p_rows, tmax);
    auto outputs = mlx::core::array::make_arrays(
        {mlx::core::Shape{tmax, 4}, mlx::core::Shape{p_rows}},
        {mlx::core::uint32, mlx::core::uint32},
        prim,
        {aord, aflat});
    mlx_array_set_(*out_tiles, std::move(outputs[0]));
    mlx_array_set_(*out_inv, std::move(outputs[1]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_trellis_moe_plan: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_trellis_moe_act_rotate(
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
    const mlx_stream s) {
  try {
    if (!out_hr || !out_hs) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_act_rotate] null output handle");
    }
    if (p_rows < 0 || inter <= 0 || (inter % 128) != 0) {
      throw std::invalid_argument(
          "[rumlx_prim_trellis_moe_act_rotate] invalid p_rows or inter (must be > 0, % 128 == 0)");
    }
    if (!rumlx::trellis_valid_rot_in_host(rot_dn, inter)) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_act_rotate] invalid rot_dn");
    }
    if (num_experts <= 0 || num_experts >= 1024) {
      throw std::invalid_argument(
          "[rumlx_prim_trellis_moe_act_rotate] requires 0 < num_experts < 1024");
    }
    const auto& agu = mlx_array_get_(gu);
    const auto& aord = mlx_array_get_(order);
    const auto& aflat = mlx_array_get_(flat);
    const auto& aisx = mlx_array_get_(isx);
    if (agu.dtype() != mlx::core::bfloat16 || aord.dtype() != mlx::core::uint32 ||
        aflat.dtype() != mlx::core::uint32 || aisx.dtype() != mlx::core::uint32) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_act_rotate] input dtype mismatch");
    }
    const size_t ne_total = static_cast<size_t>(num_experts + (has_shared ? 1 : 0));
    if (agu.size() < static_cast<size_t>(p_rows) * static_cast<size_t>(2 * inter) ||
        aord.size() < static_cast<size_t>(p_rows) ||
        aflat.size() < static_cast<size_t>(p_rows) ||
        aisx.size() < ne_total * static_cast<size_t>(inter / 32)) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_act_rotate] input buffer too small");
    }
    const int xg = std::min(rot_dn, 512);
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxTrellisMoeActRotatePrimitive>(
        stream, p_rows, inter, rot_dn, num_experts, has_shared, act_kind, act_p0, act_p1);
    auto outputs = mlx::core::array::make_arrays(
        {mlx::core::Shape{p_rows, inter}, mlx::core::Shape{p_rows, inter / xg}},
        {mlx::core::float16, mlx::core::float32},
        prim,
        {agu, aord, aflat, aisx});
    mlx_array_set_(*out_hr, std::move(outputs[0]));
    mlx_array_set_(*out_hs, std::move(outputs[1]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_trellis_moe_act_rotate: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_trellis_moe_gemm(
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
    const mlx_stream s) {
  try {
    if (!res) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_gemm] null output handle");
    }
    if (!rumlx::trellis_valid_code(code_id) || !rumlx::trellis_valid_code(shared_code_id)) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_gemm] invalid code_id");
    }
    if (n_out <= 0 || (n_out % 128) != 0 || k_in <= 0 || (k_in % 128) != 0) {
      throw std::invalid_argument(
          "[rumlx_prim_trellis_moe_gemm] n_out and k_in must be > 0 and divisible by 128");
    }
    if (!rumlx::trellis_valid_rot_in_host(rot_in, k_in)) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_gemm] invalid rot_in");
    }
    if (num_experts <= 0 || num_experts >= 1024 || topk1 <= 0 || p_rows < 0) {
      throw std::invalid_argument(
          "[rumlx_prim_trellis_moe_gemm] requires 0 < num_experts < 1024, topk1 > 0, p_rows >= 0");
    }
    if (bm != 16 && !(use_nax && bm == 32)) {
      throw std::invalid_argument(
          "[rumlx_prim_trellis_moe_gemm] bm must be 16 (or 32 for NAX)");
    }
    if ((p_rows % topk1) != 0) {
      throw std::invalid_argument(
          "[rumlx_prim_trellis_moe_gemm] p_rows must be divisible by topk1");
    }
    const auto& aw = mlx_array_get_(w_view1);
    const auto& awsh = mlx_array_get_(wsh);
    const auto& ax = mlx_array_get_(x);
    const auto& axsum = mlx_array_get_(xsum);
    const auto& ars = mlx_array_get_(rs);
    const auto& arssh = mlx_array_get_(rssh);
    const auto& aos = mlx_array_get_(os);
    const auto& aossh = mlx_array_get_(ossh);
    const auto& atiles = mlx_array_get_(tiles);
    const auto& aord = mlx_array_get_(order);
    const auto& ascores = mlx_array_get_(scores);
    const auto& asgl = mlx_array_get_(sgl);
    if (aw.dtype() != mlx::core::uint32 || ax.dtype() != mlx::core::float16 ||
        axsum.dtype() != mlx::core::float32 || ars.dtype() != mlx::core::float32 ||
        aos.dtype() != mlx::core::uint32 || atiles.dtype() != mlx::core::uint32 ||
        aord.dtype() != mlx::core::uint32 || ascores.dtype() != mlx::core::bfloat16 ||
        asgl.dtype() != mlx::core::float32 ||
        (has_shared && (awsh.dtype() != mlx::core::uint32 ||
                        arssh.dtype() != mlx::core::float32 ||
                        aossh.dtype() != mlx::core::uint32))) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_gemm] input dtype mismatch");
    }
    const size_t w_one_elems = static_cast<size_t>(n_out) *
        (static_cast<size_t>(k_in) * static_cast<size_t>(rumlx::trellis_words_per_tile_host(code_id)) / 256u);
    const int m_rows = p_rows / topk1;
    const size_t x_rows = static_cast<size_t>(is_down ? p_rows : m_rows);
    const int xg = std::min(rot_in, 512);
    if (aw.size() < w_one_elems ||
        ars.size() < static_cast<size_t>(num_experts) * static_cast<size_t>(n_out) ||
        aos.size() < static_cast<size_t>(num_experts) * static_cast<size_t>(n_out / 32) ||
        ax.size() < x_rows * static_cast<size_t>(k_in) ||
        axsum.size() < x_rows * static_cast<size_t>(k_in / xg) ||
        (atiles.size() % 4u) != 0u ||
        aord.size() < static_cast<size_t>(p_rows)) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_gemm] input buffer too small");
    }
    if (has_shared) {
      const size_t wsh_elems = static_cast<size_t>(n_out) *
          (static_cast<size_t>(k_in) * static_cast<size_t>(rumlx::trellis_words_per_tile_host(shared_code_id)) / 256u);
      if (awsh.size() < wsh_elems || arssh.size() < static_cast<size_t>(n_out) ||
          aossh.size() < static_cast<size_t>(n_out / 32) ||
          (is_down && asgl.size() < static_cast<size_t>(m_rows))) {
        throw std::invalid_argument("[rumlx_prim_trellis_moe_gemm] shared buffer too small");
      }
    }
    if (is_down) {
      const int top_k = topk1 - (has_shared ? 1 : 0);
      if (top_k < 0 || ascores.size() < static_cast<size_t>(m_rows) * static_cast<size_t>(top_k)) {
        throw std::invalid_argument("[rumlx_prim_trellis_moe_gemm] scores buffer too small");
      }
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxTrellisMoeGemmPrimitive>(
        stream, code_id, shared_code_id, n_out, k_in, rot_in, num_experts,
        topk1, has_shared, is_down, bm, p_rows, use_nax);
    auto outputs = mlx::core::array::make_arrays(
        {mlx::core::Shape{p_rows, n_out}},
        {mlx::core::bfloat16},
        prim,
        {aw, awsh, ax, axsum, ars, arssh, aos, aossh, atiles, aord, ascores, asgl});
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_trellis_moe_gemm: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_trellis_moe_combine(
    mlx_array* res,
    const mlx_array residual,
    const mlx_array contrib,
    const mlx_array inv,
    int m_rows,
    int hidden,
    int topk1,
    bool has_residual,
    int out_dtype,
    const mlx_stream s) {
  try {
    if (!res) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_combine] null output handle");
    }
    if (m_rows < 0 || hidden <= 0 || (hidden % 128) != 0 || topk1 <= 0) {
      throw std::invalid_argument(
          "[rumlx_prim_trellis_moe_combine] invalid m_rows, hidden (% 128 == 0), or topk1");
    }
    auto dt = rumlx::gguf_embed_out_dtype(out_dtype, "[rumlx_prim_trellis_moe_combine]");
    const auto& ares = mlx_array_get_(residual);
    const auto& acontrib = mlx_array_get_(contrib);
    const auto& ainv = mlx_array_get_(inv);
    if (acontrib.dtype() != mlx::core::bfloat16 || ainv.dtype() != mlx::core::uint32) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_combine] contrib/inv dtype mismatch");
    }
    if (acontrib.size() < static_cast<size_t>(m_rows) * static_cast<size_t>(topk1) * static_cast<size_t>(hidden) ||
        ainv.size() < static_cast<size_t>(m_rows) * static_cast<size_t>(topk1)) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_combine] contrib/inv buffer too small");
    }
    if (has_residual &&
        (ares.dtype() != dt || ares.size() < static_cast<size_t>(m_rows) * static_cast<size_t>(hidden))) {
      throw std::invalid_argument("[rumlx_prim_trellis_moe_combine] residual dtype/size mismatch");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxTrellisMoeCombinePrimitive>(
        stream, m_rows, hidden, topk1, has_residual, out_dtype);
    auto outputs = mlx::core::array::make_arrays(
        {mlx::core::Shape{m_rows, hidden}},
        {dt},
        prim,
        {ares, acontrib, ainv});
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_trellis_moe_combine: unknown C++ exception");
    return 1;
  }
}

