// Domain 4/4: Model-specific Inkling-2-Mini & Gemma 4 primitives.
#include "rumlx_primitives_common.h"

// ============================================================================
// Inkling-2-Mini Baseline Metal 3.2 Primitives (`inkling2_kernels.metal`)
// ============================================================================

namespace rumlx {
namespace {

struct Inkling2ShortConvParamsHost {
  int32_t B;
  int32_t L;
  int32_t C;
  int32_t K;
  float scale;
  int32_t has_residual;
  int32_t _pad0;
  int32_t _pad1;
};

struct Inkling2DynamicConvParamsHost {
  int32_t B;
  int32_t L;
  int32_t C;
  int32_t K;
  int32_t H;
  float scale;
};

struct Inkling2QkvPostParamsHost {
  int32_t B;
  int32_t L;
  int32_t HQ;
  int32_t HKV;
  int32_t D;
  int32_t R;
  float qk_clip;
  float r_clip;
  int32_t has_tau;
  int32_t _pad0;
};

struct Inkling2BandedAttnParamsHost {
  int32_t B;
  int32_t HQ;
  int32_t HKV;
  int32_t L;
  int32_t S;
  int32_t D;
  int32_t R;
  int32_t window;
  float scale;
  int32_t blocks;
  int32_t gqa_tg;
  int32_t gqa_chunks;
  int64_t q_stride_b;
  int64_t q_stride_h;
  int64_t q_stride_l;
  int64_t k_stride_b;
  int64_t k_stride_h;
  int64_t k_stride_s;
  int64_t v_stride_b;
  int64_t v_stride_h;
  int64_t v_stride_s;
};

struct Inkling2RouteParamsHost {
  int32_t N;
  int32_t E;
  int32_t K;
  float route_scale;
};

struct Inkling2SituParamsHost {
  int32_t N_routes;
  int32_t I;
  float gcap;
  float ucap;
  float inv_denom;
  int32_t has_global_scale;
  int32_t is_interleaved;
  int32_t num_experts;
};

struct Inkling2AttnResParamsHost {
  int32_t rows;
  int32_t H;
  int32_t Q;
  int32_t num_blocks;
  int32_t nw;
  int32_t has_norm;
  int32_t want_f32;
  int32_t want_pn;
  float scale;
  float unit_eps;
  float norm_eps;
  int32_t skip_partial_norm;
};

struct Inkling2LoopDownParamsHost {
  int32_t rows;
  int32_t H;
  int32_t R;
  int32_t n;
  int32_t m0;
  int32_t xq_multi;
  float unit_eps;
  int32_t _pad0;
};

struct Inkling2LoopGatesParamsHost {
  int32_t rows;
  int32_t H;
  int32_t R;
  int32_t n;
};

struct Inkling2LoopOutParamsHost {
  int32_t rows;
  int32_t H;
  int32_t n;
  int32_t m0;
  int32_t xq_multi;
  int32_t nw;
  int32_t want_f32;
  float norm_eps;
};

struct Inkling2OutputGateParamsHost {
  int32_t B;
  int32_t HQ;
  int32_t L;
  int32_t D;
};

struct Inkling2RouterGemvParamsHost {
  int32_t N;
  int32_t E;
  int32_t H;
  int32_t _pad0;
};

struct Inkling2MoeShortConvParamsHost {
  int32_t B;
  int32_t L;
  int32_t C;
  int32_t K_conv;
  int32_t K_exp;
  int32_t has_gs;
  int32_t num_experts;
  float conv_scale;
  float inv_denom;
  int32_t _pad0;
};

struct Inkling2ExpertScanParamsHost {
  int32_t n_pairs;
  int32_t num_experts;
};

struct Inkling2FpExpertsParamsHost {
  int32_t K;
  int32_t N;
  int32_t E;
  int32_t lhs_div;
  int32_t n_pairs;
  int32_t has_gs;
  int32_t apply_scale_in_out;
  float gcap;
  float ucap;
  float inv_denom;
};

static mlx::core::Dtype inkling2_decode_float_dtype(int code, const char* ctx) {
  switch (code) {
    case 0: return mlx::core::bfloat16;
    case 1: return mlx::core::float16;
    case 2: return mlx::core::float32;
    default:
      throw std::invalid_argument(
          std::string(ctx) + " invalid out_dtype code=" + std::to_string(code));
  }
}

class RumlxInkling2ShortConvPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxInkling2ShortConvPrimitive(
      mlx::core::Stream stream,
      float scale,
      bool has_residual,
      bool out_f32)
      : RumlxMetalPrimitive(stream),
        scale_(scale),
        has_residual_(has_residual),
        out_f32_(out_f32) {}

  const char* name() const override {
    return "RumlxInkling2ShortConv";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int B = inputs[0].shape(0);
    const int L = inputs[0].shape(1);
    const int C = inputs[0].shape(2);
    const int K = inputs[1].shape(1);
    return {
        mlx::core::Shape{B, L, C},
        mlx::core::Shape{B, L + K - 1, C},
    };
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxInkling2ShortConvPrimitive*>(&other);
    return o != nullptr && scale_ == o->scale_ &&
        has_residual_ == o->has_residual_ && out_f32_ == o->out_f32_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    mlx::core::array x = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array w = ensure_row_contiguous(inputs[1], enc);
    mlx::core::array state = ensure_row_contiguous(inputs[2], enc);
    mlx::core::array residual = ensure_row_contiguous(inputs[3], enc);

    mlx::core::array& out = outputs[0];
    mlx::core::array& xp = outputs[1];
    allocate_output(out);
    allocate_output(xp);

    const int B = x.shape(0);
    const int L = x.shape(1);
    const int C = x.shape(2);
    const int K = w.shape(1);
    if (B == 0 || C == 0 || (L + K - 1) <= 0) {
      return;
    }

    const char* dt_tag = metal_float_dtype_tag(x.dtype());
    const bool need_f32out = out_f32_ && (x.dtype() != mlx::core::float32);
    const std::string kname = std::string("rumlx_inkling2_short_conv_") + dt_tag +
        (need_f32out ? "_f32out" : "");
    auto* kernel = get_kernel("rumlx_mlx_base", kname);

    Inkling2ShortConvParamsHost p{};
    p.B = B;
    p.L = L;
    p.C = C;
    p.K = K;
    p.scale = scale_;
    p.has_residual = has_residual_ ? 1 : 0;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_input_array(w, 1);
    enc.set_input_array(state, 2);
    enc.set_input_array(residual, 3);
    enc.set_output_array(out, 4);
    enc.set_output_array(xp, 5);
    enc.set_bytes(p, 6);

    const NS::UInteger tg_x = std::min<NS::UInteger>(256u, static_cast<NS::UInteger>(C));
    enc.dispatch_threads(
        MTL::Size(
            static_cast<NS::UInteger>(C),
            static_cast<NS::UInteger>(L + K - 1),
            static_cast<NS::UInteger>(B)),
        MTL::Size(tg_x, 1, 1));
  }

 private:
  float scale_;
  bool has_residual_;
  bool out_f32_;
};

class RumlxInkling2DynamicConvPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxInkling2DynamicConvPrimitive(
      mlx::core::Stream stream,
      int heads,
      float scale,
      bool out_f32)
      : RumlxMetalPrimitive(stream),
        heads_(heads),
        scale_(scale),
        out_f32_(out_f32) {}

  const char* name() const override {
    return "RumlxInkling2DynamicConv";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int B = inputs[0].shape(0);
    const int L = inputs[0].shape(1);
    const int C = inputs[0].shape(2);
    const int K = inputs[2].shape(0);
    return {
        mlx::core::Shape{B, L, C},
        mlx::core::Shape{B, L + K - 1, C},
    };
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxInkling2DynamicConvPrimitive*>(&other);
    return o != nullptr && heads_ == o->heads_ && scale_ == o->scale_ &&
        out_f32_ == o->out_f32_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    mlx::core::array x = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array dyn = ensure_row_contiguous(inputs[1], enc);
    mlx::core::array static_w = ensure_row_contiguous(inputs[2], enc);
    mlx::core::array state = ensure_row_contiguous(inputs[3], enc);

    mlx::core::array& out = outputs[0];
    mlx::core::array& xp = outputs[1];
    allocate_output(out);
    allocate_output(xp);

    const int B = x.shape(0);
    const int L = x.shape(1);
    const int C = x.shape(2);
    const int K = static_w.shape(0);
    if (B == 0 || C == 0 || (L + K - 1) <= 0) {
      return;
    }

    const char* dt_tag = metal_float_dtype_tag(x.dtype());
    const bool need_f32out = out_f32_ && (x.dtype() != mlx::core::float32);
    const std::string kname = std::string("rumlx_inkling2_dynamic_conv_") + dt_tag +
        (need_f32out ? "_f32out" : "");
    auto* kernel = get_kernel("rumlx_mlx_base", kname);

    Inkling2DynamicConvParamsHost p{};
    p.B = B;
    p.L = L;
    p.C = C;
    p.K = K;
    p.H = heads_;
    p.scale = scale_;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_input_array(dyn, 1);
    enc.set_input_array(static_w, 2);
    enc.set_input_array(state, 3);
    enc.set_output_array(out, 4);
    enc.set_output_array(xp, 5);
    enc.set_bytes(p, 6);

    const NS::UInteger tg_x = std::min<NS::UInteger>(256u, static_cast<NS::UInteger>(C));
    enc.dispatch_threads(
        MTL::Size(
            static_cast<NS::UInteger>(C),
            static_cast<NS::UInteger>(L + K - 1),
            static_cast<NS::UInteger>(B)),
        MTL::Size(tg_x, 1, 1));
  }

 private:
  int heads_;
  float scale_;
  bool out_f32_;
};

class RumlxInkling2QkvPostPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxInkling2QkvPostPrimitive(
      mlx::core::Stream stream,
      int n_heads,
      int n_kv_heads,
      float qk_clip,
      float r_clip,
      bool has_tau)
      : RumlxMetalPrimitive(stream),
        n_heads_(n_heads),
        n_kv_heads_(n_kv_heads),
        qk_clip_(qk_clip),
        r_clip_(r_clip),
        has_tau_(has_tau) {}

  const char* name() const override {
    return "RumlxInkling2QkvPost";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int B = inputs[0].shape(0);
    const int L = inputs[0].shape(1);
    const int D = inputs[0].shape(2) / n_heads_;
    const int R = inputs[3].shape(2) / n_heads_;
    return {
        mlx::core::Shape{B, L, n_heads_, D},
        mlx::core::Shape{B, L, n_kv_heads_, D},
        mlx::core::Shape{B, L, n_kv_heads_, D},
        mlx::core::Shape{B, L, n_heads_, R},
    };
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxInkling2QkvPostPrimitive*>(&other);
    return o != nullptr && n_heads_ == o->n_heads_ && n_kv_heads_ == o->n_kv_heads_ &&
        qk_clip_ == o->qk_clip_ && r_clip_ == o->r_clip_ && has_tau_ == o->has_tau_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    mlx::core::array q = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array k = ensure_row_contiguous(inputs[1], enc);
    mlx::core::array v = ensure_row_contiguous(inputs[2], enc);
    mlx::core::array r = ensure_row_contiguous(inputs[3], enc);
    mlx::core::array q_scale = ensure_row_contiguous(inputs[4], enc);
    mlx::core::array r_scale = ensure_row_contiguous(inputs[5], enc);
    mlx::core::array tau = ensure_row_contiguous(inputs[6], enc);

    for (auto& o : outputs) {
      allocate_output(o);
    }

    const int B = q.shape(0);
    const int L = q.shape(1);
    const int D = q.shape(2) / n_heads_;
    const int R = r.shape(2) / n_heads_;
    if (B == 0 || L == 0 || D == 0 || R == 0) {
      return;
    }

    const char* dt_tag = metal_float_dtype_tag(q.dtype());
    const std::string kname = std::string("rumlx_inkling2_qkv_post_") + dt_tag;
    auto* kernel = get_kernel("rumlx_mlx_base", kname);

    Inkling2QkvPostParamsHost p{};
    p.B = B;
    p.L = L;
    p.HQ = n_heads_;
    p.HKV = n_kv_heads_;
    p.D = D;
    p.R = R;
    p.qk_clip = qk_clip_;
    p.r_clip = r_clip_;
    p.has_tau = has_tau_ ? 1 : 0;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(q, 0);
    enc.set_input_array(k, 1);
    enc.set_input_array(v, 2);
    enc.set_input_array(r, 3);
    enc.set_input_array(q_scale, 4);
    enc.set_input_array(r_scale, 5);
    enc.set_input_array(tau, 6);
    enc.set_output_array(outputs[0], 7);
    enc.set_output_array(outputs[1], 8);
    enc.set_output_array(outputs[2], 9);
    enc.set_output_array(outputs[3], 10);
    enc.set_bytes(p, 11);

    const int tasks = n_heads_ + 2 * n_kv_heads_ + (n_heads_ + 31) / 32;
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(tasks), static_cast<NS::UInteger>(B * L), 1),
        MTL::Size(32, 1, 1));
  }

 private:
  int n_heads_;
  int n_kv_heads_;
  float qk_clip_;
  float r_clip_;
  bool has_tau_;
};

class RumlxInkling2BandedSinkAttnPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxInkling2BandedSinkAttnPrimitive(
      mlx::core::Stream stream,
      float scale,
      int window)
      : RumlxMetalPrimitive(stream), scale_(scale), window_(window) {}

  const char* name() const override {
    return "RumlxInkling2BandedSinkAttn";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[0].shape()};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxInkling2BandedSinkAttnPrimitive*>(&other);
    return o != nullptr && scale_ == o->scale_ && window_ == o->window_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    auto maybe_strided = [&](const mlx::core::array& a) -> mlx::core::array {
      if (a.ndim() == 4 && a.strides()[3] == 1 &&
          a.strides()[0] >= 0 && a.strides()[1] >= 0 && a.strides()[2] >= 0) {
        return a;
      }
      return ensure_row_contiguous(a, enc);
    };
    mlx::core::array q = maybe_strided(inputs[0]);
    mlx::core::array k = maybe_strided(inputs[1]);
    mlx::core::array v = maybe_strided(inputs[2]);
    mlx::core::array rel = ensure_row_contiguous(inputs[3], enc);
    mlx::core::array sink = ensure_row_contiguous(inputs[4], enc);

    mlx::core::array& out = outputs[0];
    allocate_output(out);

    const int B = q.shape(0);
    const int HQ = q.shape(1);
    const int L = q.shape(2);
    const int D = q.shape(3);
    const int HKV = k.shape(1);
    const int S = k.shape(2);
    const int R = rel.shape(3);
    if (B == 0 || HQ == 0 || L == 0 || D == 0) {
      return;
    }

    const char* dt_tag = metal_float_dtype_tag(q.dtype());
    constexpr int kBlocks = 16;
    const int gqa = HQ / HKV;
    const int gqa_tg = (gqa <= 8) ? gqa : 1;
    const int gqa_chunks = (gqa + gqa_tg - 1) / gqa_tg;

    mlx::core::array partials(
        mlx::core::Shape{B, HQ, L, kBlocks, D}, mlx::core::float32, nullptr, {});
    mlx::core::array maxs(
        mlx::core::Shape{B, HQ, L, kBlocks}, mlx::core::float32, nullptr, {});
    mlx::core::array sums(
        mlx::core::Shape{B, HQ, L, kBlocks}, mlx::core::float32, nullptr, {});
    partials.set_data(mlx::core::allocator::malloc(partials.nbytes()));
    maxs.set_data(mlx::core::allocator::malloc(maxs.nbytes()));
    sums.set_data(mlx::core::allocator::malloc(sums.nbytes()));
    enc.add_temporary(partials);
    enc.add_temporary(maxs);
    enc.add_temporary(sums);

    Inkling2BandedAttnParamsHost p{};
    p.B = B;
    p.HQ = HQ;
    p.HKV = HKV;
    p.L = L;
    p.S = S;
    p.D = D;
    p.R = R;
    p.window = window_;
    p.scale = scale_;
    p.blocks = kBlocks;
    p.gqa_tg = gqa_tg;
    p.gqa_chunks = gqa_chunks;
    p.q_stride_b = static_cast<int64_t>(q.strides()[0]);
    p.q_stride_h = static_cast<int64_t>(q.strides()[1]);
    p.q_stride_l = static_cast<int64_t>(q.strides()[2]);
    p.k_stride_b = static_cast<int64_t>(k.strides()[0]);
    p.k_stride_h = static_cast<int64_t>(k.strides()[1]);
    p.k_stride_s = static_cast<int64_t>(k.strides()[2]);
    p.v_stride_b = static_cast<int64_t>(v.strides()[0]);
    p.v_stride_h = static_cast<int64_t>(v.strides()[1]);
    p.v_stride_s = static_cast<int64_t>(v.strides()[2]);

    const bool use_shared =
        (L >= 2) && (window_ == 0 || S <= window_) && ((D % 32) == 0) && (D <= 128);
    const int rps = use_shared ? ((L == 2) ? 2 : 4) : 1;
    const int row_groups = (L + rps - 1) / rps;
    const std::string k1_name = use_shared
        ? (std::string("rumlx_inkling2_banded_sink_attn_p1_shared_r") + std::to_string(rps) + "_" + dt_tag)
        : (std::string("rumlx_inkling2_banded_sink_attn_p1_") + dt_tag);
    auto* k1 = get_kernel("rumlx_mlx_base", k1_name);
    enc.set_compute_pipeline_state(k1);
    enc.set_input_array(q, 0);
    enc.set_input_array(k, 1);
    enc.set_input_array(v, 2);
    enc.set_input_array(rel, 3);
    enc.set_input_array(sink, 4);
    enc.set_output_array(partials, 5);
    enc.set_output_array(maxs, 6);
    enc.set_output_array(sums, 7);
    enc.set_bytes(p, 8);
    enc.dispatch_threadgroups(
        MTL::Size(
            static_cast<NS::UInteger>(HKV * gqa_chunks),
            static_cast<NS::UInteger>(B),
            static_cast<NS::UInteger>(row_groups * kBlocks)),
        MTL::Size(32, static_cast<NS::UInteger>(gqa_tg), 1));

    enc.barrier();

    auto* k2 = get_kernel("rumlx_mlx_base", std::string("rumlx_inkling2_banded_sink_attn_p2_") + dt_tag);
    enc.set_compute_pipeline_state(k2);
    enc.set_input_array(partials, 0);
    enc.set_input_array(maxs, 1);
    enc.set_input_array(sums, 2);
    enc.set_output_array(out, 3);
    enc.set_bytes(p, 4);
    enc.dispatch_threadgroups(
        MTL::Size(
            static_cast<NS::UInteger>(HQ),
            static_cast<NS::UInteger>(L),
            static_cast<NS::UInteger>(B)),
        MTL::Size(32, 1, 1));
  }

 private:
  float scale_;
  int window_;
};

class RumlxInkling2RouteTopkPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxInkling2RouteTopkPrimitive(
      mlx::core::Stream stream,
      int top_k,
      float route_scale)
      : RumlxMetalPrimitive(stream), top_k_(top_k), route_scale_(route_scale) {}

  const char* name() const override {
    return "RumlxInkling2RouteTopk";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int N = inputs[0].shape(0);
    return {
        mlx::core::Shape{N, top_k_},
        mlx::core::Shape{N, top_k_},
    };
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxInkling2RouteTopkPrimitive*>(&other);
    return o != nullptr && top_k_ == o->top_k_ && route_scale_ == o->route_scale_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    mlx::core::array logits = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array bias = ensure_row_contiguous(inputs[1], enc);

    allocate_output(outputs[0]);
    allocate_output(outputs[1]);

    const int N = logits.shape(0);
    const int E = logits.shape(1);
    if (N == 0 || E == 0) {
      return;
    }

    auto* kernel = get_kernel("rumlx_mlx_base", "rumlx_inkling2_route_topk");
    Inkling2RouteParamsHost p{};
    p.N = N;
    p.E = E;
    p.K = top_k_;
    p.route_scale = route_scale_;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(logits, 0);
    enc.set_input_array(bias, 1);
    enc.set_output_array(outputs[0], 2);
    enc.set_output_array(outputs[1], 3);
    enc.set_bytes(p, 4);

    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(N), 1, 1),
        MTL::Size(32, 1, 1));
  }

 private:
  int top_k_;
  float route_scale_;
};

class RumlxInkling2SituInterleavedPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxInkling2SituInterleavedPrimitive(
      mlx::core::Stream stream,
      float gcap,
      float ucap,
      bool has_global_scale,
      bool is_interleaved)
      : RumlxMetalPrimitive(stream),
        gcap_(gcap),
        ucap_(ucap),
        has_global_scale_(has_global_scale),
        is_interleaved_(is_interleaved) {}

  const char* name() const override {
    return "RumlxInkling2SituInterleaved";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto sh = inputs[0].shape();
    sh.back() /= 2;
    return {sh};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxInkling2SituInterleavedPrimitive*>(&other);
    return o != nullptr && gcap_ == o->gcap_ && ucap_ == o->ucap_ &&
        has_global_scale_ == o->has_global_scale_ &&
        is_interleaved_ == o->is_interleaved_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    mlx::core::array w13 = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array gs = ensure_row_contiguous(inputs[1], enc);
    mlx::core::array inds = ensure_row_contiguous(inputs[2], enc);

    mlx::core::array& out = outputs[0];
    allocate_output(out);

    const int two_i = w13.shape(-1);
    const int I = two_i / 2;
    const int N_routes = (two_i > 0) ? static_cast<int>(w13.size() / static_cast<size_t>(two_i)) : 0;
    if (N_routes == 0 || I == 0) {
      return;
    }

    const char* dt_tag = metal_float_dtype_tag(w13.dtype());
    const std::string kname = std::string("rumlx_inkling2_situ_interleaved_") + dt_tag;
    auto* kernel = get_kernel("rumlx_mlx_base", kname);

    Inkling2SituParamsHost p{};
    p.N_routes = N_routes;
    p.I = I;
    p.gcap = gcap_;
    p.ucap = ucap_;
    p.inv_denom = 1.0f / (448.0f * 6.0f);
    p.has_global_scale = has_global_scale_ ? 1 : 0;
    p.is_interleaved = is_interleaved_ ? 1 : 0;
    p.num_experts = has_global_scale_ ? static_cast<int32_t>(gs.size()) : 0;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(w13, 0);
    enc.set_input_array(gs, 1);
    enc.set_input_array(inds, 2);
    enc.set_output_array(out, 3);
    enc.set_bytes(p, 4);

    const NS::UInteger tg_x = std::min<NS::UInteger>(256u, static_cast<NS::UInteger>(I));
    enc.dispatch_threads(
        MTL::Size(static_cast<NS::UInteger>(I), static_cast<NS::UInteger>(N_routes), 1),
        MTL::Size(tg_x, 1, 1));
  }

 private:
  float gcap_;
  float ucap_;
  bool has_global_scale_;
  bool is_interleaved_;
};

class RumlxInkling2AttnResFusedPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxInkling2AttnResFusedPrimitive(
      mlx::core::Stream stream,
      int num_blocks,
      float scale,
      float unit_eps,
      float norm_eps,
      bool has_norm,
      int out_dtype,
      bool want_f32,
      bool want_pn,
      bool skip_partial_norm)
      : RumlxMetalPrimitive(stream),
        num_blocks_(num_blocks),
        scale_(scale),
        unit_eps_(unit_eps),
        norm_eps_(norm_eps),
        has_norm_(has_norm),
        out_dtype_(out_dtype),
        want_f32_(want_f32),
        want_pn_(want_pn),
        skip_partial_norm_(skip_partial_norm) {}

  const char* name() const override {
    return "RumlxInkling2AttnResFused";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int B = inputs[0].shape(0);
    const int L = inputs[0].shape(1);
    const int H = inputs[0].shape(2);
    const int Q = inputs[1].shape(0);
    mlx::core::Shape out_sh = has_norm_
        ? mlx::core::Shape{Q, B, L, H}
        : mlx::core::Shape{B, L, Q, H};
    mlx::core::Shape f32_sh = (has_norm_ && want_f32_)
        ? mlx::core::Shape{Q, B, L, H}
        : mlx::core::Shape{1};
    mlx::core::Shape pn_sh = want_pn_
        ? mlx::core::Shape{B, L, H}
        : mlx::core::Shape{1};
    return {std::move(out_sh), std::move(f32_sh), std::move(pn_sh)};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxInkling2AttnResFusedPrimitive*>(&other);
    return o != nullptr && num_blocks_ == o->num_blocks_ && scale_ == o->scale_ &&
        unit_eps_ == o->unit_eps_ && norm_eps_ == o->norm_eps_ &&
        has_norm_ == o->has_norm_ && out_dtype_ == o->out_dtype_ &&
        want_f32_ == o->want_f32_ && want_pn_ == o->want_pn_ &&
        skip_partial_norm_ == o->skip_partial_norm_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    mlx::core::array partial = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array query = ensure_row_contiguous(inputs[1], enc);
    mlx::core::array norm_w = ensure_row_contiguous(inputs[2], enc);
    mlx::core::array b0 = ensure_row_contiguous(inputs[3], enc);
    mlx::core::array b1 = ensure_row_contiguous(inputs[4], enc);
    mlx::core::array b2 = ensure_row_contiguous(inputs[5], enc);
    mlx::core::array b3 = ensure_row_contiguous(inputs[6], enc);
    mlx::core::array b4 = ensure_row_contiguous(inputs[7], enc);
    mlx::core::array b5 = ensure_row_contiguous(inputs[8], enc);

    for (auto& o : outputs) {
      allocate_output(o);
    }

    const int B = partial.shape(0);
    const int L = partial.shape(1);
    const int H = partial.shape(2);
    const int Q = query.shape(0);
    const int rows = B * L;
    if (rows == 0 || H == 0 || Q == 0) {
      return;
    }

    const mlx::core::Dtype out_dt =
        inkling2_decode_float_dtype(out_dtype_, "[RumlxInkling2AttnResFused]");
    const std::string kname = std::string("rumlx_inkling2_attn_res_fused_") +
        metal_float_dtype_tag(partial.dtype()) + "_" + metal_float_dtype_tag(out_dt);
    auto* kernel = get_kernel("rumlx_mlx_base", kname);

    Inkling2AttnResParamsHost p{};
    p.rows = rows;
    p.H = H;
    p.Q = Q;
    p.num_blocks = num_blocks_;
    p.nw = has_norm_ ? norm_w.shape(0) : 0;
    p.has_norm = has_norm_ ? 1 : 0;
    p.want_f32 = (has_norm_ && want_f32_) ? 1 : 0;
    p.want_pn = want_pn_ ? 1 : 0;
    p.scale = scale_;
    p.unit_eps = unit_eps_;
    p.norm_eps = norm_eps_;
    p.skip_partial_norm = skip_partial_norm_ ? 1 : 0;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(partial, 0);
    enc.set_input_array(query, 1);
    enc.set_input_array(norm_w, 2);
    enc.set_input_array(b0, 3);
    enc.set_input_array(b1, 4);
    enc.set_input_array(b2, 5);
    enc.set_input_array(b3, 6);
    enc.set_input_array(b4, 7);
    enc.set_input_array(b5, 8);
    enc.set_output_array(outputs[0], 9);
    enc.set_output_array(outputs[1], 10);
    enc.set_output_array(outputs[2], 11);
    enc.set_bytes(p, 12);

    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(rows), 1, 1),
        MTL::Size(256, 1, 1));
  }

 private:
  int num_blocks_;
  float scale_;
  float unit_eps_;
  float norm_eps_;
  bool has_norm_;
  int out_dtype_;
  bool want_f32_;
  bool want_pn_;
  bool skip_partial_norm_;
};

class RumlxInkling2LoopMixPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxInkling2LoopMixPrimitive(
      mlx::core::Stream stream,
      int m0,
      int n_streams,
      float unit_eps,
      float norm_eps,
      int out_dtype,
      bool want_f32)
      : RumlxMetalPrimitive(stream),
        m0_(m0),
        n_streams_(n_streams),
        unit_eps_(unit_eps),
        norm_eps_(norm_eps),
        out_dtype_(out_dtype),
        want_f32_(want_f32) {}

  const char* name() const override {
    return "RumlxInkling2LoopMix";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int B = inputs[1].shape(0);
    const int L = inputs[1].shape(1);
    const int H = inputs[1].shape(3);
    mlx::core::Shape out_sh{n_streams_, B, L, H};
    mlx::core::Shape f32_sh = want_f32_
        ? mlx::core::Shape{n_streams_, B, L, H}
        : mlx::core::Shape{1};
    return {std::move(out_sh), std::move(f32_sh)};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxInkling2LoopMixPrimitive*>(&other);
    return o != nullptr && m0_ == o->m0_ && n_streams_ == o->n_streams_ &&
        unit_eps_ == o->unit_eps_ && norm_eps_ == o->norm_eps_ &&
        out_dtype_ == o->out_dtype_ && want_f32_ == o->want_f32_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    mlx::core::array mixed = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array messages = ensure_row_contiguous(inputs[1], enc);
    mlx::core::array down_t = ensure_row_contiguous(inputs[2], enc);
    mlx::core::array gf_t = ensure_row_contiguous(inputs[3], enc);
    mlx::core::array norm_w = ensure_row_contiguous(inputs[4], enc);

    allocate_output(outputs[0]);
    allocate_output(outputs[1]);

    const int B = messages.shape(0);
    const int L = messages.shape(1);
    const int H = messages.shape(3);
    const int R = down_t.shape(2);
    const int rows = B * L;
    if (rows == 0 || H == 0 || R == 0 || n_streams_ == 0) {
      return;
    }

    const int xq_multi = (mixed.ndim() == 4 && mixed.shape(2) == 3) ? 1 : 0;

    mlx::core::array low(
        mlx::core::Shape{n_streams_, rows, R}, mlx::core::float32, nullptr, {});
    low.set_data(mlx::core::allocator::malloc(low.nbytes()));
    enc.add_temporary(low);

    mlx::core::array gates(
        mlx::core::Shape{n_streams_, rows, 2 * H}, mlx::core::float32, nullptr, {});
    gates.set_data(mlx::core::allocator::malloc(gates.nbytes()));
    enc.add_temporary(gates);

    // Pass 1: unit-RMS + BF16 down projection -> low [n, rows, R]
    auto* k_down = get_kernel("rumlx_mlx_base", "rumlx_inkling2_loop_down_bf16");
    Inkling2LoopDownParamsHost pd{};
    pd.rows = rows;
    pd.H = H;
    pd.R = R;
    pd.n = n_streams_;
    pd.m0 = m0_;
    pd.xq_multi = xq_multi;
    pd.unit_eps = unit_eps_;
    pd._pad0 = 0;

    enc.set_compute_pipeline_state(k_down);
    enc.set_input_array(mixed, 0);
    enc.set_input_array(messages, 1);
    enc.set_input_array(down_t, 2);
    enc.set_output_array(low, 3);
    enc.set_bytes(pd, 4);
    enc.dispatch_threadgroups(
        MTL::Size(
            static_cast<NS::UInteger>(R),
            static_cast<NS::UInteger>(n_streams_),
            static_cast<NS::UInteger>(rows)),
        MTL::Size(128, 1, 1));

    enc.barrier();

    // Pass 2: low @ gf_t -> gates [n, rows, 2*H]
    auto* k_gates = get_kernel("rumlx_mlx_base", "rumlx_inkling2_loop_gates_bf16");
    Inkling2LoopGatesParamsHost pg{};
    pg.rows = rows;
    pg.H = H;
    pg.R = R;
    pg.n = n_streams_;

    enc.set_compute_pipeline_state(k_gates);
    enc.set_input_array(low, 0);
    enc.set_input_array(gf_t, 1);
    enc.set_output_array(gates, 2);
    enc.set_bytes(pg, 3);
    enc.dispatch_threadgroups(
        MTL::Size(
            static_cast<NS::UInteger>((H + 15) / 16),
            static_cast<NS::UInteger>(n_streams_),
            static_cast<NS::UInteger>(rows)),
        MTL::Size(128, 1, 1));

    enc.barrier();

    // Pass 3: tanh + mix + RMSNorm + cast -> out [n, B, L, H] (+ optional out_f32)
    const mlx::core::Dtype out_dt =
        inkling2_decode_float_dtype(out_dtype_, "[RumlxInkling2LoopMix]");
    const std::string kout_name =
        std::string("rumlx_inkling2_loop_out_") + metal_float_dtype_tag(out_dt);
    auto* k_out = get_kernel("rumlx_mlx_base", kout_name);

    Inkling2LoopOutParamsHost po{};
    po.rows = rows;
    po.H = H;
    po.n = n_streams_;
    po.m0 = m0_;
    po.xq_multi = xq_multi;
    po.nw = norm_w.shape(0);
    po.want_f32 = want_f32_ ? 1 : 0;
    po.norm_eps = norm_eps_;

    enc.set_compute_pipeline_state(k_out);
    enc.set_input_array(gates, 0);
    enc.set_input_array(mixed, 1);
    enc.set_input_array(messages, 2);
    enc.set_input_array(norm_w, 3);
    enc.set_output_array(outputs[0], 4);
    enc.set_output_array(outputs[1], 5);
    enc.set_bytes(po, 6);
    enc.dispatch_threadgroups(
        MTL::Size(
            static_cast<NS::UInteger>(rows),
            static_cast<NS::UInteger>(n_streams_),
            1),
        MTL::Size(256, 1, 1));
  }

 private:
  int m0_;
  int n_streams_;
  float unit_eps_;
  float norm_eps_;
  int out_dtype_;
  bool want_f32_;
};

class RumlxInkling2OutputGatePrimitive final : public RumlxMetalPrimitive {
 public:
  explicit RumlxInkling2OutputGatePrimitive(mlx::core::Stream stream)
      : RumlxMetalPrimitive(stream) {}

  const char* name() const override {
    return "RumlxInkling2OutputGate";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[1].shape()};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return dynamic_cast<const RumlxInkling2OutputGatePrimitive*>(&other) != nullptr;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    mlx::core::array attended = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array gate = ensure_row_contiguous(inputs[1], enc);
    allocate_output(outputs[0]);

    const int B = attended.shape(0);
    const int HQ = attended.shape(1);
    const int L = attended.shape(2);
    const int D = attended.shape(3);
    const int DQ = HQ * D;
    if (B == 0 || L == 0 || DQ == 0) {
      return;
    }

    const std::string kname =
        std::string("rumlx_inkling2_output_gate_") + metal_float_dtype_tag(attended.dtype());
    auto* kernel = get_kernel("rumlx_mlx_base", kname);

    Inkling2OutputGateParamsHost p{B, HQ, L, D};
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(attended, 0);
    enc.set_input_array(gate, 1);
    enc.set_output_array(outputs[0], 2);
    enc.set_bytes(p, 3);

    const NS::UInteger tg_x = std::min<NS::UInteger>(256u, static_cast<NS::UInteger>(DQ));
    enc.dispatch_threads(
        MTL::Size(
            static_cast<NS::UInteger>(DQ),
            static_cast<NS::UInteger>(L),
            static_cast<NS::UInteger>(B)),
        MTL::Size(tg_x, 1, 1));
  }
};

class RumlxInkling2RouterGemvPrimitive final : public RumlxMetalPrimitive {
 public:
  explicit RumlxInkling2RouterGemvPrimitive(mlx::core::Stream stream)
      : RumlxMetalPrimitive(stream) {}

  const char* name() const override {
    return "RumlxInkling2RouterGemv";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {mlx::core::Shape{inputs[0].shape(0), inputs[1].shape(0)}};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return dynamic_cast<const RumlxInkling2RouterGemvPrimitive*>(&other) != nullptr;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    mlx::core::array x = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array w = ensure_row_contiguous(inputs[1], enc);
    allocate_output(outputs[0]);

    const int N = x.shape(0);
    const int H = x.shape(1);
    const int E = w.shape(0);
    if (N == 0 || E == 0 || H == 0) {
      return;
    }

    auto* kernel = get_kernel("rumlx_mlx_base", "rumlx_inkling2_router_gemv");
    Inkling2RouterGemvParamsHost p{N, E, H, 0};
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_input_array(w, 1);
    enc.set_output_array(outputs[0], 2);
    enc.set_bytes(p, 3);

    enc.dispatch_threadgroups(
        MTL::Size(
            static_cast<NS::UInteger>((E + 3) / 4),
            static_cast<NS::UInteger>(N),
            1),
        MTL::Size(32, 4, 1));
  }
};

class RumlxInkling2MoeShortConvPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxInkling2MoeShortConvPrimitive(
      mlx::core::Stream stream,
      int B,
      int L,
      float conv_scale,
      bool has_gs)
      : RumlxMetalPrimitive(stream),
        B_(B),
        L_(L),
        conv_scale_(conv_scale),
        has_gs_(has_gs) {}

  const char* name() const override {
    return "RumlxInkling2MoeShortConv";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int C = inputs[4].shape(0);
    const int K_conv = inputs[4].shape(1);
    return {
        mlx::core::Shape{B_, L_, C},
        mlx::core::Shape{B_, L_ + K_conv - 1, C},
    };
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxInkling2MoeShortConvPrimitive*>(&other);
    return o != nullptr && B_ == o->B_ && L_ == o->L_ &&
        conv_scale_ == o->conv_scale_ && has_gs_ == o->has_gs_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    mlx::core::array z = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array weights = ensure_row_contiguous(inputs[1], enc);
    mlx::core::array gscale = ensure_row_contiguous(inputs[2], enc);
    mlx::core::array inds = ensure_row_contiguous(inputs[3], enc);
    mlx::core::array w = ensure_row_contiguous(inputs[4], enc);
    mlx::core::array state = ensure_row_contiguous(inputs[5], enc);
    mlx::core::array residual = ensure_row_contiguous(inputs[6], enc);

    allocate_output(outputs[0]);
    allocate_output(outputs[1]);

    const int K_exp = z.shape(1);
    const int C = w.shape(0);
    const int K_conv = w.shape(1);
    if (B_ == 0 || C == 0 || (L_ + K_conv - 1) <= 0) {
      return;
    }

    const std::string kname =
        std::string("rumlx_inkling2_moe_short_conv_") + metal_float_dtype_tag(z.dtype());
    auto* kernel = get_kernel("rumlx_mlx_base", kname);

    Inkling2MoeShortConvParamsHost p{};
    p.B = B_;
    p.L = L_;
    p.C = C;
    p.K_conv = K_conv;
    p.K_exp = K_exp;
    p.has_gs = has_gs_ ? 1 : 0;
    p.num_experts = has_gs_ ? static_cast<int32_t>(gscale.size()) : 0;
    p.conv_scale = conv_scale_;
    p.inv_denom = 1.0f / (448.0f * 6.0f);
    p._pad0 = 0;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(z, 0);
    enc.set_input_array(weights, 1);
    enc.set_input_array(gscale, 2);
    enc.set_input_array(inds, 3);
    enc.set_input_array(w, 4);
    enc.set_input_array(state, 5);
    enc.set_input_array(residual, 6);
    enc.set_output_array(outputs[0], 7);
    enc.set_output_array(outputs[1], 8);
    enc.set_bytes(p, 9);

    const NS::UInteger tg_x = std::min<NS::UInteger>(256u, static_cast<NS::UInteger>(C));
    enc.dispatch_threads(
        MTL::Size(
            static_cast<NS::UInteger>(C),
            static_cast<NS::UInteger>(L_ + K_conv - 1),
            static_cast<NS::UInteger>(B_)),
        MTL::Size(tg_x, 1, 1));
  }

 private:
  int B_;
  int L_;
  float conv_scale_;
  bool has_gs_;
};

class RumlxInkling2FpExpertsPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxInkling2FpExpertsPrimitive(
      mlx::core::Stream stream,
      int num_experts,
      int n_out,
      int k_in,
      int bits,
      int lhs_div,
      bool fused_situ,
      bool has_gs,
      bool apply_scale_in_out,
      float gcap,
      float ucap)
      : RumlxMetalPrimitive(stream),
        num_experts_(num_experts),
        n_out_(n_out),
        k_in_(k_in),
        bits_(bits),
        lhs_div_(lhs_div),
        fused_situ_(fused_situ),
        has_gs_(has_gs),
        apply_scale_in_out_(apply_scale_in_out),
        gcap_(gcap),
        ucap_(ucap) {}

  const char* name() const override {
    return "RumlxInkling2FpExperts";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int n_tok = inputs[4].shape(0);
    const int top_k = inputs[4].shape(1);
    const int out_cols = fused_situ_ ? (n_out_ / 2) : n_out_;
    return {mlx::core::Shape{n_tok, top_k, out_cols}};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxInkling2FpExpertsPrimitive*>(&other);
    return o != nullptr && num_experts_ == o->num_experts_ && n_out_ == o->n_out_ &&
        k_in_ == o->k_in_ && bits_ == o->bits_ && lhs_div_ == o->lhs_div_ &&
        fused_situ_ == o->fused_situ_ && has_gs_ == o->has_gs_ &&
        apply_scale_in_out_ == o->apply_scale_in_out_ && gcap_ == o->gcap_ &&
        ucap_ == o->ucap_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    mlx::core::array x = ensure_row_contiguous(inputs[0], enc);
    // CRITICAL 50 MiB Flush Guard: `w_view1` and `s_view1` are zero-copy 1-expert
    // views aliasing the full `[E, N, ...]` backing buffer at offset 0. Never copy!
    const auto& w_view = inputs[1];
    const auto& s_view = inputs[2];
    if (!w_view.flags().row_contiguous || !s_view.flags().row_contiguous) {
      throw std::invalid_argument(
          "[RumlxInkling2FpExperts] weight/scale 1-expert views must be row-contiguous");
    }
    const int gs = (bits_ == 4) ? 16 : 32;
    const size_t w_all_bytes = static_cast<size_t>(num_experts_) *
        static_cast<size_t>(n_out_) * (static_cast<size_t>(k_in_) * static_cast<size_t>(bits_) / 8u);
    const size_t s_all_bytes = static_cast<size_t>(num_experts_) *
        static_cast<size_t>(n_out_) * static_cast<size_t>(k_in_ / gs);
    auto check_backing = [](const mlx::core::array& arr, size_t need, const char* tag) {
      if (arr.offset() < 0) {
        throw std::invalid_argument(
            std::string("[RumlxInkling2FpExperts] negative offset for ") + tag);
      }
      const size_t off = static_cast<size_t>(arr.offset());
      const size_t bsz = arr.buffer_size();
      if (off > bsz || (bsz - off) < need) {
        throw std::invalid_argument(
            std::string("[RumlxInkling2FpExperts] backing buffer too small for ") + tag);
      }
    };
    check_backing(w_view, w_all_bytes, "w_view1");
    check_backing(s_view, s_all_bytes, "scales_view1");

    mlx::core::array gscale = ensure_row_contiguous(inputs[3], enc);
    mlx::core::array rhs = ensure_row_contiguous(inputs[4], enc);
    allocate_output(outputs[0]);

    const int n_tok = rhs.shape(0);
    const int top_k = rhs.shape(1);
    const int n_pairs = n_tok * top_k;
    if (n_pairs == 0 || n_out_ == 0 || k_in_ == 0) {
      return;
    }

    const bool sorted = (n_tok > 1) && (n_pairs <= 256) && (num_experts_ <= 512);
    const char* dt_tag = metal_dtype_tag(x.dtype());
    std::ostringstream kname;
    kname << "rumlx_inkling2_fp_experts_" << dt_tag << "_b" << bits_
          << "_s" << (fused_situ_ ? 1 : 0) << "_g" << (sorted ? 1 : 0);
    auto* mm_kernel = get_kernel("rumlx_mlx_base", kname.str());

    Inkling2FpExpertsParamsHost p{};
    p.K = k_in_;
    p.N = n_out_;
    p.E = num_experts_;
    p.lhs_div = lhs_div_;
    p.n_pairs = n_pairs;
    p.has_gs = has_gs_ ? 1 : 0;
    p.apply_scale_in_out = apply_scale_in_out_ ? 1 : 0;
    p.gcap = gcap_;
    p.ucap = ucap_;
    p.inv_denom = 1.0f / (448.0f * 6.0f);

    const NS::UInteger n_tiles = static_cast<NS::UInteger>((n_out_ + 7) / 8);

    if (sorted) {
      mlx::core::array order(
          mlx::core::Shape{n_pairs}, mlx::core::uint32, nullptr, {});
      order.set_data(mlx::core::allocator::malloc(order.nbytes()));
      enc.add_temporary(order);

      auto* sort_kernel = get_kernel("rumlx_mlx_base", "rumlx_inkling2_expert_sort");
      Inkling2ExpertScanParamsHost sp{n_pairs, num_experts_};
      enc.set_compute_pipeline_state(sort_kernel);
      enc.set_input_array(rhs, 0);
      enc.set_output_array(order, 1);
      enc.set_bytes(sp, 2);
      enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(128, 1, 1));

      enc.barrier();

      enc.set_compute_pipeline_state(mm_kernel);
      enc.set_input_array(x, 0);
      enc.set_input_array(w_view, 1);
      enc.set_input_array(s_view, 2);
      enc.set_input_array(gscale, 3);
      enc.set_input_array(rhs, 4);
      enc.set_input_array(order, 5);
      enc.set_output_array(outputs[0], 6);
      enc.set_bytes(p, 7);
      // Sorted pairs on y (fastest) and N-tile on z so shared-expert pairs hit L1/L2!
      enc.dispatch_threadgroups(
          MTL::Size(1, static_cast<NS::UInteger>(n_pairs), n_tiles),
          MTL::Size(32, 2, 1));
    } else {
      enc.set_compute_pipeline_state(mm_kernel);
      enc.set_input_array(x, 0);
      enc.set_input_array(w_view, 1);
      enc.set_input_array(s_view, 2);
      enc.set_input_array(gscale, 3);
      enc.set_input_array(rhs, 4);
      enc.set_input_array(rhs, 5);
      enc.set_output_array(outputs[0], 6);
      enc.set_bytes(p, 7);
      enc.dispatch_threadgroups(
          MTL::Size(1, n_tiles, static_cast<NS::UInteger>(n_pairs)),
          MTL::Size(32, 2, 1));
    }
  }

 private:
  int num_experts_;
  int n_out_;
  int k_in_;
  int bits_;
  int lhs_div_;
  bool fused_situ_;
  bool has_gs_;
  bool apply_scale_in_out_;
  float gcap_;
  float ucap_;
};

struct Gemma4MoeRouterParamsHost {
  int32_t rows;
  int32_t E;
  int32_t K;
  int32_t _pad0;
};

struct Gemma4MoeCombineParamsHost {
  int32_t rows;
  int32_t K;
  int32_t D;
  int32_t _pad0;
};

struct Gemma4SoftcapParamsHost {
  uint64_t n;
  float softcap;
  float inv_softcap;
};

struct Gemma4GegluParamsHost {
  uint64_t n;
};

class RumlxGemma4MoeRouterTopkPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxGemma4MoeRouterTopkPrimitive(mlx::core::Stream stream, int top_k)
      : RumlxMetalPrimitive(stream), top_k_(top_k) {}

  const char* name() const override {
    return "RumlxGemma4MoeRouterTopk";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto sh = inputs[0].shape();
    sh.back() = top_k_;
    return {sh, sh};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxGemma4MoeRouterTopkPrimitive*>(&other);
    return o != nullptr && top_k_ == o->top_k_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    mlx::core::array scores = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array expert_scale = ensure_row_contiguous(inputs[1], enc);

    allocate_output(outputs[0]);
    allocate_output(outputs[1]);

    const int E = scores.shape(-1);
    const int rows = (E > 0) ? static_cast<int>(scores.size() / static_cast<size_t>(E)) : 0;
    if (rows == 0 || E == 0) {
      return;
    }

    const char* dt_tag = metal_float_dtype_tag(scores.dtype());
    const std::string kname = std::string("rumlx_gemma4_moe_router_topk_") + dt_tag;
    auto* kernel = get_kernel("rumlx_mlx_base", kname);

    Gemma4MoeRouterParamsHost p{};
    p.rows = rows;
    p.E = E;
    p.K = top_k_;
    p._pad0 = 0;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(scores, 0);
    enc.set_input_array(expert_scale, 1);
    enc.set_output_array(outputs[0], 2);
    enc.set_output_array(outputs[1], 3);
    enc.set_bytes(p, 4);

    enc.dispatch_threadgroups(
        MTL::Size(1, static_cast<NS::UInteger>(rows), 1),
        MTL::Size(128, 1, 1));
  }

 private:
  int top_k_;
};

class RumlxGemma4MoeCombinePrimitive final : public RumlxMetalPrimitive {
 public:
  explicit RumlxGemma4MoeCombinePrimitive(mlx::core::Stream stream)
      : RumlxMetalPrimitive(stream) {}

  const char* name() const override {
    return "RumlxGemma4MoeCombine";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto sh = inputs[1].shape();
    sh.back() = inputs[0].shape(-1);
    return {sh};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return dynamic_cast<const RumlxGemma4MoeCombinePrimitive*>(&other) != nullptr;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    mlx::core::array routed = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array weights = ensure_row_contiguous(inputs[1], enc);

    allocate_output(outputs[0]);

    const int K = weights.shape(-1);
    const int D = routed.shape(-1);
    const int rows = (K > 0) ? static_cast<int>(weights.size() / static_cast<size_t>(K)) : 0;
    if (rows == 0 || K == 0 || D == 0) {
      return;
    }

    const char* dt_tag = metal_float_dtype_tag(routed.dtype());
    const std::string kname = std::string("rumlx_gemma4_moe_combine_") + dt_tag;
    auto* kernel = get_kernel("rumlx_mlx_base", kname);

    Gemma4MoeCombineParamsHost p{};
    p.rows = rows;
    p.K = K;
    p.D = D;
    p._pad0 = 0;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(routed, 0);
    enc.set_input_array(weights, 1);
    enc.set_output_array(outputs[0], 2);
    enc.set_bytes(p, 3);

    const NS::UInteger tg_x = std::min<NS::UInteger>(256u, static_cast<NS::UInteger>(D));
    enc.dispatch_threads(
        MTL::Size(static_cast<NS::UInteger>(D), static_cast<NS::UInteger>(rows), 1),
        MTL::Size(tg_x, 1, 1));
  }
};

class RumlxGemma4LogitSoftcapPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxGemma4LogitSoftcapPrimitive(mlx::core::Stream stream, float softcap)
      : RumlxMetalPrimitive(stream), softcap_(softcap) {}

  const char* name() const override {
    return "RumlxGemma4LogitSoftcap";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[0].shape()};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxGemma4LogitSoftcapPrimitive*>(&other);
    return o != nullptr && softcap_ == o->softcap_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    mlx::core::array x = ensure_row_contiguous(inputs[0], enc);

    allocate_output(outputs[0]);
    const uint64_t n = static_cast<uint64_t>(x.size());
    if (n == 0) {
      return;
    }

    const char* dt_tag = metal_float_dtype_tag(x.dtype());
    const std::string kname = std::string("rumlx_gemma4_logit_softcap_") + dt_tag;
    auto* kernel = get_kernel("rumlx_mlx_base", kname);

    Gemma4SoftcapParamsHost p{};
    p.n = n;
    p.softcap = softcap_;
    p.inv_softcap = 1.0f / softcap_;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_output_array(outputs[0], 1);
    enc.set_bytes(p, 2);

    const NS::UInteger tg_x = std::min<NS::UInteger>(256u, static_cast<NS::UInteger>(n));
    enc.dispatch_threads(
        MTL::Size(static_cast<NS::UInteger>(n), 1, 1),
        MTL::Size(tg_x, 1, 1));
  }

 private:
  float softcap_;
};

class RumlxGemma4GegluPrimitive final : public RumlxMetalPrimitive {
 public:
  explicit RumlxGemma4GegluPrimitive(mlx::core::Stream stream)
      : RumlxMetalPrimitive(stream) {}

  const char* name() const override {
    return "RumlxGemma4Geglu";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[0].shape()};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return dynamic_cast<const RumlxGemma4GegluPrimitive*>(&other) != nullptr;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    mlx::core::array gate = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array up = ensure_row_contiguous(inputs[1], enc);

    allocate_output(outputs[0]);
    const uint64_t n = static_cast<uint64_t>(gate.size());
    if (n == 0) {
      return;
    }

    const char* dt_tag = metal_float_dtype_tag(gate.dtype());
    const std::string kname = std::string("rumlx_gemma4_geglu_") + dt_tag;
    auto* kernel = get_kernel("rumlx_mlx_base", kname);

    Gemma4GegluParamsHost p{};
    p.n = n;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(gate, 0);
    enc.set_input_array(up, 1);
    enc.set_output_array(outputs[0], 2);
    enc.set_bytes(p, 3);

    const NS::UInteger tg_x = std::min<NS::UInteger>(256u, static_cast<NS::UInteger>(n));
    enc.dispatch_threads(
        MTL::Size(static_cast<NS::UInteger>(n), 1, 1),
        MTL::Size(tg_x, 1, 1));
  }
};

} // namespace
} // namespace rumlx

extern "C" int rumlx_prim_inkling2_short_conv(
    mlx_array* out,
    mlx_array* out_xp,
    const mlx_array x,
    const mlx_array w,
    const mlx_array state,
    const mlx_array residual,
    float scale,
    bool has_residual,
    bool out_f32,
    const mlx_stream s) {
  try {
    if (!out || !out_xp) {
      throw std::invalid_argument("[rumlx_prim_inkling2_short_conv] null output handle");
    }
    const auto& ax = mlx_array_get_(x);
    const auto& aw = mlx_array_get_(w);
    const auto& ast = mlx_array_get_(state);
    const auto& ares = mlx_array_get_(residual);
    (void)rumlx::metal_float_dtype_tag(ax.dtype());
    if (ax.ndim() != 3 || aw.ndim() != 2 || ast.ndim() != 3) {
      throw std::invalid_argument("[rumlx_prim_inkling2_short_conv] rank mismatch (expected 3D x/state, 2D w)");
    }
    const int B = ax.shape(0);
    const int L = ax.shape(1);
    const int C = ax.shape(2);
    const int K = aw.shape(1);
    if (aw.shape(0) != C || K < 1 || K > 8 || aw.dtype() != ax.dtype()) {
      throw std::invalid_argument("[rumlx_prim_inkling2_short_conv] weight shape/dtype mismatch");
    }
    if (ast.dtype() != mlx::core::float32 || ast.shape(0) != B || ast.shape(1) != (K - 1) || ast.shape(2) != C) {
      throw std::invalid_argument("[rumlx_prim_inkling2_short_conv] state shape/dtype mismatch");
    }
    if (has_residual &&
        (ares.dtype() != mlx::core::float32 || ares.ndim() != 3 ||
         ares.shape(0) != B || ares.shape(1) != L || ares.shape(2) != C)) {
      throw std::invalid_argument("[rumlx_prim_inkling2_short_conv] residual must be F32 [B,L,C]");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxInkling2ShortConvPrimitive>(
        stream, scale, has_residual, out_f32);
    auto out_dt = out_f32 ? mlx::core::float32 : ax.dtype();
    auto outputs = mlx::core::array::make_arrays(
        {mlx::core::Shape{B, L, C}, mlx::core::Shape{B, L + K - 1, C}},
        {out_dt, mlx::core::float32},
        prim,
        {ax, aw, ast, has_residual ? ares : ast});
    mlx_array_set_(*out, std::move(outputs[0]));
    mlx_array_set_(*out_xp, std::move(outputs[1]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_inkling2_short_conv: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_inkling2_dynamic_conv(
    mlx_array* out,
    mlx_array* out_xp,
    const mlx_array x,
    const mlx_array dyn,
    const mlx_array static_w,
    const mlx_array state,
    int heads,
    float scale,
    bool out_f32,
    const mlx_stream s) {
  try {
    if (!out || !out_xp) {
      throw std::invalid_argument("[rumlx_prim_inkling2_dynamic_conv] null output handle");
    }
    const auto& ax = mlx_array_get_(x);
    const auto& adyn = mlx_array_get_(dyn);
    const auto& asw = mlx_array_get_(static_w);
    const auto& ast = mlx_array_get_(state);
    (void)rumlx::metal_float_dtype_tag(ax.dtype());
    if (ax.ndim() != 3 || adyn.ndim() != 3 || asw.ndim() != 2 || ast.ndim() != 3) {
      throw std::invalid_argument("[rumlx_prim_inkling2_dynamic_conv] rank mismatch");
    }
    const int B = ax.shape(0);
    const int L = ax.shape(1);
    const int C = ax.shape(2);
    const int K = asw.shape(0);
    if (heads <= 0 || (C % heads) != 0 || K < 1 || K > 8 ||
        asw.shape(1) != C || asw.dtype() != ax.dtype() ||
        adyn.dtype() != ax.dtype() || adyn.shape(0) != B ||
        adyn.shape(1) != L || adyn.shape(2) != heads * K ||
        ast.dtype() != mlx::core::float32 || ast.shape(0) != B ||
        ast.shape(1) != (K - 1) || ast.shape(2) != C) {
      throw std::invalid_argument("[rumlx_prim_inkling2_dynamic_conv] input shape/dtype mismatch");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxInkling2DynamicConvPrimitive>(
        stream, heads, scale, out_f32);
    auto out_dt = out_f32 ? mlx::core::float32 : ax.dtype();
    auto outputs = mlx::core::array::make_arrays(
        {mlx::core::Shape{B, L, C}, mlx::core::Shape{B, L + K - 1, C}},
        {out_dt, mlx::core::float32},
        prim,
        {ax, adyn, asw, ast});
    mlx_array_set_(*out, std::move(outputs[0]));
    mlx_array_set_(*out_xp, std::move(outputs[1]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_inkling2_dynamic_conv: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_inkling2_qkv_post(
    mlx_array* out_q,
    mlx_array* out_k,
    mlx_array* out_v,
    mlx_array* out_r,
    const mlx_array q,
    const mlx_array k,
    const mlx_array v,
    const mlx_array r,
    const mlx_array q_scale,
    const mlx_array r_scale,
    const mlx_array tau,
    int n_heads,
    int n_kv_heads,
    float qk_clip,
    float r_clip,
    bool has_tau,
    const mlx_stream s) {
  try {
    if (!out_q || !out_k || !out_v || !out_r) {
      throw std::invalid_argument("[rumlx_prim_inkling2_qkv_post] null output handle");
    }
    const auto& aq = mlx_array_get_(q);
    const auto& ak = mlx_array_get_(k);
    const auto& av = mlx_array_get_(v);
    const auto& ar = mlx_array_get_(r);
    const auto& aqs = mlx_array_get_(q_scale);
    const auto& ars = mlx_array_get_(r_scale);
    const auto& atau = mlx_array_get_(tau);
    (void)rumlx::metal_float_dtype_tag(aq.dtype());
    if (aq.ndim() != 3 || ak.ndim() != 3 || av.ndim() != 3 || ar.ndim() != 3) {
      throw std::invalid_argument("[rumlx_prim_inkling2_qkv_post] q/k/v/r must be 3D");
    }
    const int B = aq.shape(0);
    const int L = aq.shape(1);
    if (n_heads <= 0 || n_kv_heads <= 0 ||
        (aq.shape(2) % n_heads) != 0 || (ar.shape(2) % n_heads) != 0) {
      throw std::invalid_argument("[rumlx_prim_inkling2_qkv_post] invalid head counts");
    }
    const int D = aq.shape(2) / n_heads;
    const int R = ar.shape(2) / n_heads;
    if (D <= 0 || D > 256 || R <= 0 || R > 64 ||
        ak.dtype() != aq.dtype() || ar.dtype() != aq.dtype() ||
        av.dtype() != mlx::core::float32 ||
        aqs.dtype() != aq.dtype() || ars.dtype() != aq.dtype() ||
        ak.shape(0) != B || ak.shape(1) != L || ak.shape(2) != n_kv_heads * D ||
        av.shape(0) != B || av.shape(1) != L || av.shape(2) != n_kv_heads * D ||
        ar.shape(0) != B || ar.shape(1) != L ||
        static_cast<int>(aqs.size()) != n_heads * D ||
        static_cast<int>(ars.size()) != n_heads * R) {
      throw std::invalid_argument("[rumlx_prim_inkling2_qkv_post] input shape/dtype mismatch");
    }
    if (has_tau && (atau.dtype() != mlx::core::float32 || static_cast<int>(atau.size()) != B * L)) {
      throw std::invalid_argument("[rumlx_prim_inkling2_qkv_post] tau must be F32 with B*L elements");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxInkling2QkvPostPrimitive>(
        stream, n_heads, n_kv_heads, qk_clip, r_clip, has_tau);
    auto dt = aq.dtype();
    auto outputs = mlx::core::array::make_arrays(
        {
            mlx::core::Shape{B, L, n_heads, D},
            mlx::core::Shape{B, L, n_kv_heads, D},
            mlx::core::Shape{B, L, n_kv_heads, D},
            mlx::core::Shape{B, L, n_heads, R},
        },
        {dt, dt, dt, dt},
        prim,
        {aq, ak, av, ar, aqs, ars, has_tau ? atau : av});
    mlx_array_set_(*out_q, std::move(outputs[0]));
    mlx_array_set_(*out_k, std::move(outputs[1]));
    mlx_array_set_(*out_v, std::move(outputs[2]));
    mlx_array_set_(*out_r, std::move(outputs[3]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_inkling2_qkv_post: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_inkling2_banded_sink_attn(
    mlx_array* out,
    const mlx_array q,
    const mlx_array k,
    const mlx_array v,
    const mlx_array rel,
    const mlx_array sink,
    float scale,
    int window,
    const mlx_stream s) {
  try {
    if (!out) {
      throw std::invalid_argument("[rumlx_prim_inkling2_banded_sink_attn] null output handle");
    }
    const auto& aq = mlx_array_get_(q);
    const auto& ak = mlx_array_get_(k);
    const auto& av = mlx_array_get_(v);
    const auto& arel = mlx_array_get_(rel);
    const auto& asink = mlx_array_get_(sink);
    (void)rumlx::metal_float_dtype_tag(aq.dtype());
    if (aq.ndim() != 4 || ak.ndim() != 4 || av.ndim() != 4 || arel.ndim() != 4 || asink.ndim() != 3) {
      throw std::invalid_argument("[rumlx_prim_inkling2_banded_sink_attn] rank mismatch");
    }
    const int B = aq.shape(0);
    const int HQ = aq.shape(1);
    const int L = aq.shape(2);
    const int D = aq.shape(3);
    const int HKV = ak.shape(1);
    const int S = ak.shape(2);
    if (HQ <= 0 || HKV <= 0 || (HQ % HKV) != 0 || D <= 0 || D > 256 || window < 0 ||
        ak.dtype() != aq.dtype() || av.dtype() != aq.dtype() ||
        arel.dtype() != aq.dtype() || asink.dtype() != aq.dtype() ||
        ak.shape(0) != B || ak.shape(3) != D ||
        av.shape(0) != B || av.shape(1) != HKV || av.shape(2) != S || av.shape(3) != D ||
        arel.shape(0) != B || arel.shape(1) != L || arel.shape(2) != HQ ||
        asink.shape(0) != B || asink.shape(1) != L || asink.shape(2) != HQ) {
      throw std::invalid_argument("[rumlx_prim_inkling2_banded_sink_attn] shape/dtype mismatch");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxInkling2BandedSinkAttnPrimitive>(
        stream, scale, window);
    auto outputs = mlx::core::array::make_arrays(
        {aq.shape()}, {aq.dtype()}, prim, {aq, ak, av, arel, asink});
    mlx_array_set_(*out, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_inkling2_banded_sink_attn: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_inkling2_route_topk(
    mlx_array* out_inds,
    mlx_array* out_weights,
    const mlx_array logits,
    const mlx_array bias,
    int top_k,
    float route_scale,
    const mlx_stream s) {
  try {
    if (!out_inds || !out_weights) {
      throw std::invalid_argument("[rumlx_prim_inkling2_route_topk] null output handle");
    }
    const auto& alog = mlx_array_get_(logits);
    const auto& abias = mlx_array_get_(bias);
    if (alog.ndim() != 2 || abias.ndim() != 1 ||
        alog.dtype() != mlx::core::float32 || abias.dtype() != mlx::core::float32) {
      throw std::invalid_argument("[rumlx_prim_inkling2_route_topk] expects F32 logits[N,E] and bias[E]");
    }
    const int N = alog.shape(0);
    const int E = alog.shape(1);
    if (E <= 0 || E > 512 || abias.shape(0) != E || top_k <= 0 || top_k > 16 || top_k > E) {
      throw std::invalid_argument("[rumlx_prim_inkling2_route_topk] invalid E/top_k bounds");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxInkling2RouteTopkPrimitive>(
        stream, top_k, route_scale);
    auto outputs = mlx::core::array::make_arrays(
        {mlx::core::Shape{N, top_k}, mlx::core::Shape{N, top_k}},
        {mlx::core::uint32, mlx::core::float32},
        prim,
        {alog, abias});
    mlx_array_set_(*out_inds, std::move(outputs[0]));
    mlx_array_set_(*out_weights, std::move(outputs[1]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_inkling2_route_topk: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_inkling2_situ_interleaved(
    mlx_array* out,
    const mlx_array w13_out,
    const mlx_array global_scale,
    const mlx_array expert_inds,
    float gcap,
    float ucap,
    bool has_global_scale,
    bool is_interleaved,
    const mlx_stream s) {
  try {
    if (!out) {
      throw std::invalid_argument("[rumlx_prim_inkling2_situ_interleaved] null output handle");
    }
    const auto& aw13 = mlx_array_get_(w13_out);
    const auto& ags = mlx_array_get_(global_scale);
    const auto& ainds = mlx_array_get_(expert_inds);
    (void)rumlx::metal_float_dtype_tag(aw13.dtype());
    if (aw13.ndim() < 1 || (aw13.shape(-1) % 2) != 0 || gcap <= 0.0f || ucap <= 0.0f) {
      throw std::invalid_argument("[rumlx_prim_inkling2_situ_interleaved] invalid w13_out or softcap");
    }
    const size_t two_i = static_cast<size_t>(aw13.shape(-1));
    const size_t n_routes = (two_i > 0u) ? (aw13.size() / two_i) : 0u;
    if (has_global_scale) {
      if (ags.dtype() != mlx::core::float32 || ainds.dtype() != mlx::core::uint32 ||
          ainds.size() != n_routes) {
        throw std::invalid_argument(
            "[rumlx_prim_inkling2_situ_interleaved] global_scale (F32) or expert_inds (U32) mismatch");
      }
    }
    auto out_sh = aw13.shape();
    out_sh.back() /= 2;
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxInkling2SituInterleavedPrimitive>(
        stream, gcap, ucap, has_global_scale, is_interleaved);
    auto outputs = mlx::core::array::make_arrays(
        {out_sh},
        {aw13.dtype()},
        prim,
        {aw13, has_global_scale ? ags : aw13, has_global_scale ? ainds : aw13});
    mlx_array_set_(*out, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_inkling2_situ_interleaved: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_inkling2_attn_res_fused(
    mlx_array* out,
    mlx_array* out_f32,
    mlx_array* out_pn,
    const mlx_array partial,
    const mlx_array query,
    const mlx_array norm_w,
    const mlx_array b0,
    const mlx_array b1,
    const mlx_array b2,
    const mlx_array b3,
    const mlx_array b4,
    const mlx_array b5,
    int num_blocks,
    float scale,
    float unit_eps,
    float norm_eps,
    bool has_norm,
    int out_dtype,
    bool want_f32,
    bool want_pn,
    bool skip_partial_norm,
    const mlx_stream s) {
  try {
    if (!out || !out_f32 || !out_pn) {
      throw std::invalid_argument("[rumlx_prim_inkling2_attn_res_fused] null output handle");
    }
    const auto& ap = mlx_array_get_(partial);
    const auto& aq = mlx_array_get_(query);
    const auto& anw = mlx_array_get_(norm_w);
    const mlx::core::array* blks[6] = {
        &mlx_array_get_(b0), &mlx_array_get_(b1), &mlx_array_get_(b2),
        &mlx_array_get_(b3), &mlx_array_get_(b4), &mlx_array_get_(b5),
    };
    (void)rumlx::metal_float_dtype_tag(ap.dtype());
    const auto out_dt = rumlx::inkling2_decode_float_dtype(
        out_dtype, "[rumlx_prim_inkling2_attn_res_fused]");
    if ((ap.dtype() == mlx::core::bfloat16 && out_dt == mlx::core::float16) ||
        (ap.dtype() == mlx::core::float16 && out_dt == mlx::core::bfloat16)) {
      throw std::invalid_argument(
          "[rumlx_prim_inkling2_attn_res_fused] bf16<->fp16 cross-cast not instantiated");
    }
    if (ap.ndim() != 3 || aq.ndim() != 2 || aq.dtype() != mlx::core::float32) {
      throw std::invalid_argument(
          "[rumlx_prim_inkling2_attn_res_fused] expects 3D partial and 2D F32 query");
    }
    const int B = ap.shape(0);
    const int L = ap.shape(1);
    const int H = ap.shape(2);
    const int Q = aq.shape(0);
    if (H <= 0 || H > 4096 || Q < 1 || Q > 4 || aq.shape(1) != H ||
        num_blocks < 0 || num_blocks > 6) {
      throw std::invalid_argument(
          "[rumlx_prim_inkling2_attn_res_fused] invalid H/Q/num_blocks bounds");
    }
    if (has_norm) {
      if (anw.ndim() != 2 || anw.dtype() != mlx::core::float32 ||
          anw.shape(1) != H || (anw.shape(0) != 1 && anw.shape(0) != Q)) {
        throw std::invalid_argument(
            "[rumlx_prim_inkling2_attn_res_fused] norm_w must be F32 [1|Q, H]");
      }
    }
    for (int i = 0; i < num_blocks; ++i) {
      const auto& bi = *blks[i];
      if (bi.ndim() != 3 || bi.dtype() != mlx::core::float32 ||
          bi.shape(0) != B || bi.shape(1) != L || bi.shape(2) != H) {
        throw std::invalid_argument(
            "[rumlx_prim_inkling2_attn_res_fused] block shape/dtype mismatch");
      }
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxInkling2AttnResFusedPrimitive>(
        stream, num_blocks, scale, unit_eps, norm_eps, has_norm, out_dtype,
        want_f32, want_pn, skip_partial_norm);
    mlx::core::Shape out_sh = has_norm
        ? mlx::core::Shape{Q, B, L, H}
        : mlx::core::Shape{B, L, Q, H};
    mlx::core::Shape f32_sh = (has_norm && want_f32)
        ? mlx::core::Shape{Q, B, L, H}
        : mlx::core::Shape{1};
    mlx::core::Shape pn_sh = want_pn
        ? mlx::core::Shape{B, L, H}
        : mlx::core::Shape{1};
    auto outputs = mlx::core::array::make_arrays(
        {std::move(out_sh), std::move(f32_sh), std::move(pn_sh)},
        {out_dt, mlx::core::float32, mlx::core::float32},
        prim,
        {
            ap, aq, has_norm ? anw : aq,
            (num_blocks > 0) ? *blks[0] : aq,
            (num_blocks > 1) ? *blks[1] : aq,
            (num_blocks > 2) ? *blks[2] : aq,
            (num_blocks > 3) ? *blks[3] : aq,
            (num_blocks > 4) ? *blks[4] : aq,
            (num_blocks > 5) ? *blks[5] : aq,
        });
    mlx_array_set_(*out, std::move(outputs[0]));
    mlx_array_set_(*out_f32, std::move(outputs[1]));
    mlx_array_set_(*out_pn, std::move(outputs[2]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_inkling2_attn_res_fused: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_inkling2_loop_mix(
    mlx_array* out,
    mlx_array* out_f32,
    const mlx_array mixed,
    const mlx_array messages,
    const mlx_array down_t_bf16,
    const mlx_array gf_t_bf16,
    const mlx_array norm_w,
    int m0,
    int n_streams,
    float unit_eps,
    float norm_eps,
    int out_dtype,
    bool want_f32,
    const mlx_stream s) {
  try {
    if (!out || !out_f32) {
      throw std::invalid_argument("[rumlx_prim_inkling2_loop_mix] null output handle");
    }
    const auto& amix = mlx_array_get_(mixed);
    const auto& amsg = mlx_array_get_(messages);
    const auto& ad = mlx_array_get_(down_t_bf16);
    const auto& agf = mlx_array_get_(gf_t_bf16);
    const auto& anw = mlx_array_get_(norm_w);
    const auto out_dt = rumlx::inkling2_decode_float_dtype(
        out_dtype, "[rumlx_prim_inkling2_loop_mix]");
    if (amsg.ndim() != 4 || amsg.dtype() != mlx::core::float32 || amsg.shape(2) != 4 ||
        amix.dtype() != mlx::core::float32 ||
        ad.ndim() != 4 || ad.dtype() != mlx::core::bfloat16 ||
        agf.ndim() != 4 || agf.dtype() != mlx::core::bfloat16 ||
        anw.ndim() != 2 || anw.dtype() != mlx::core::float32) {
      throw std::invalid_argument("[rumlx_prim_inkling2_loop_mix] input rank/dtype mismatch");
    }
    const int B = amsg.shape(0);
    const int L = amsg.shape(1);
    const int H = amsg.shape(3);
    const int R = ad.shape(2);
    if (H <= 0 || H > 4096 || (H % 4) != 0 || R <= 0 || (R % 2) != 0 ||
        n_streams < 1 || n_streams > 4 || m0 < 0 || (m0 + n_streams) > 4 ||
        ad.shape(0) != n_streams || ad.shape(1) != 2 || ad.shape(3) != H ||
        agf.shape(0) != n_streams || agf.shape(1) != H || agf.shape(2) != 2 || agf.shape(3) != R ||
        anw.shape(1) != H || (anw.shape(0) != 1 && anw.shape(0) != n_streams)) {
      throw std::invalid_argument("[rumlx_prim_inkling2_loop_mix] invalid dimensions");
    }
    const bool ok_mix3 = (amix.ndim() == 3 && amix.shape(0) == B && amix.shape(1) == L && amix.shape(2) == H);
    const bool ok_mix4 = (amix.ndim() == 4 && amix.shape(0) == B && amix.shape(1) == L &&
        (amix.shape(2) == 1 || amix.shape(2) == 3) && amix.shape(3) == H);
    if (!ok_mix3 && !ok_mix4) {
      throw std::invalid_argument("[rumlx_prim_inkling2_loop_mix] mixed shape mismatch");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxInkling2LoopMixPrimitive>(
        stream, m0, n_streams, unit_eps, norm_eps, out_dtype, want_f32);
    mlx::core::Shape out_sh{n_streams, B, L, H};
    mlx::core::Shape f32_sh = want_f32
        ? mlx::core::Shape{n_streams, B, L, H}
        : mlx::core::Shape{1};
    auto outputs = mlx::core::array::make_arrays(
        {std::move(out_sh), std::move(f32_sh)},
        {out_dt, mlx::core::float32},
        prim,
        {amix, amsg, ad, agf, anw});
    mlx_array_set_(*out, std::move(outputs[0]));
    mlx_array_set_(*out_f32, std::move(outputs[1]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_inkling2_loop_mix: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_inkling2_output_gate(
    mlx_array* out,
    const mlx_array attended,
    const mlx_array gate,
    const mlx_stream s) {
  try {
    if (!out) {
      throw std::invalid_argument("[rumlx_prim_inkling2_output_gate] null output handle");
    }
    const auto& aa = mlx_array_get_(attended);
    const auto& ag = mlx_array_get_(gate);
    (void)rumlx::metal_float_dtype_tag(aa.dtype());
    if (aa.ndim() != 4 || ag.ndim() != 3 || ag.dtype() != aa.dtype() ||
        ag.shape(0) != aa.shape(0) || ag.shape(1) != aa.shape(2) ||
        ag.shape(2) != aa.shape(1) * aa.shape(3)) {
      throw std::invalid_argument("[rumlx_prim_inkling2_output_gate] shape/dtype mismatch");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxInkling2OutputGatePrimitive>(stream);
    auto outputs = mlx::core::array::make_arrays({ag.shape()}, {aa.dtype()}, prim, {aa, ag});
    mlx_array_set_(*out, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_inkling2_output_gate: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_inkling2_router_gemv(
    mlx_array* out_logits,
    const mlx_array x,
    const mlx_array w,
    const mlx_stream s) {
  try {
    if (!out_logits) {
      throw std::invalid_argument("[rumlx_prim_inkling2_router_gemv] null output handle");
    }
    const auto& ax = mlx_array_get_(x);
    const auto& aw = mlx_array_get_(w);
    if (ax.ndim() != 2 || aw.ndim() != 2 ||
        ax.dtype() != mlx::core::float32 || aw.dtype() != mlx::core::float32 ||
        ax.shape(1) != aw.shape(1)) {
      throw std::invalid_argument(
          "[rumlx_prim_inkling2_router_gemv] expects F32 x[N,H] and w[E,H]");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxInkling2RouterGemvPrimitive>(stream);
    auto outputs = mlx::core::array::make_arrays(
        {mlx::core::Shape{ax.shape(0), aw.shape(0)}},
        {mlx::core::float32},
        prim,
        {ax, aw});
    mlx_array_set_(*out_logits, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_inkling2_router_gemv: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_inkling2_moe_short_conv(
    mlx_array* out,
    mlx_array* out_xp,
    const mlx_array z,
    const mlx_array weights,
    const mlx_array gscale,
    const mlx_array inds,
    const mlx_array w,
    const mlx_array state,
    const mlx_array residual,
    int B,
    int L,
    float conv_scale,
    bool has_gs,
    const mlx_stream s) {
  try {
    if (!out || !out_xp) {
      throw std::invalid_argument("[rumlx_prim_inkling2_moe_short_conv] null output handle");
    }
    const auto& az = mlx_array_get_(z);
    const auto& awt = mlx_array_get_(weights);
    const auto& ags = mlx_array_get_(gscale);
    const auto& ainds = mlx_array_get_(inds);
    const auto& aw = mlx_array_get_(w);
    const auto& ast = mlx_array_get_(state);
    const auto& ares = mlx_array_get_(residual);
    (void)rumlx::metal_float_dtype_tag(az.dtype());
    if (az.ndim() != 3 || awt.ndim() != 2 || aw.ndim() != 2 ||
        ast.ndim() != 3 || ares.ndim() != 3) {
      throw std::invalid_argument("[rumlx_prim_inkling2_moe_short_conv] rank mismatch");
    }
    const int n_tok = B * L;
    const int K_exp = az.shape(1);
    const int C = aw.shape(0);
    const int K_conv = aw.shape(1);
    if (B <= 0 || L < 0 || K_conv < 1 || K_conv > 8 ||
        az.shape(0) != n_tok || az.shape(2) != C ||
        awt.dtype() != mlx::core::float32 || awt.shape(0) != n_tok || awt.shape(1) != K_exp ||
        aw.dtype() != az.dtype() ||
        ast.dtype() != mlx::core::float32 || ast.shape(0) != B ||
        ast.shape(1) != (K_conv - 1) || ast.shape(2) != C ||
        ares.dtype() != mlx::core::float32 || ares.shape(0) != B ||
        ares.shape(1) != L || ares.shape(2) != C) {
      throw std::invalid_argument("[rumlx_prim_inkling2_moe_short_conv] shape/dtype mismatch");
    }
    if (has_gs && (ags.dtype() != mlx::core::float32 ||
                   ainds.dtype() != mlx::core::uint32 ||
                   static_cast<int>(ainds.size()) != n_tok * K_exp)) {
      throw std::invalid_argument(
          "[rumlx_prim_inkling2_moe_short_conv] gscale (F32) / inds (U32) mismatch");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxInkling2MoeShortConvPrimitive>(
        stream, B, L, conv_scale, has_gs);
    auto outputs = mlx::core::array::make_arrays(
        {mlx::core::Shape{B, L, C}, mlx::core::Shape{B, L + K_conv - 1, C}},
        {az.dtype(), mlx::core::float32},
        prim,
        {az, awt, has_gs ? ags : ast, has_gs ? ainds : ast, aw, ast, ares});
    mlx_array_set_(*out, std::move(outputs[0]));
    mlx_array_set_(*out_xp, std::move(outputs[1]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_inkling2_moe_short_conv: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_inkling2_fp_experts(
    mlx_array* out,
    const mlx_array x,
    const mlx_array w_view1,
    const mlx_array scales_view1,
    const mlx_array gscale,
    const mlx_array rhs,
    int num_experts,
    int n_out,
    int k_in,
    int bits,
    int lhs_div,
    bool fused_situ,
    bool has_gs,
    bool apply_scale_in_out,
    float gcap,
    float ucap,
    const mlx_stream s) {
  try {
    if (!out) {
      throw std::invalid_argument("[rumlx_prim_inkling2_fp_experts] null output handle");
    }
    const auto& ax = mlx_array_get_(x);
    const auto& aw = mlx_array_get_(w_view1);
    const auto& asc = mlx_array_get_(scales_view1);
    const auto& ags = mlx_array_get_(gscale);
    const auto& arhs = mlx_array_get_(rhs);
    (void)rumlx::metal_dtype_tag(ax.dtype());
    if ((bits != 4 && bits != 8) || num_experts <= 0 || n_out <= 0 || k_in <= 0 ||
        (n_out % 4) != 0 || (fused_situ && (n_out % 8) != 0) ||
        lhs_div <= 0 || arhs.ndim() != 2 || arhs.dtype() != mlx::core::uint32 ||
        asc.dtype() != mlx::core::uint8) {
      throw std::invalid_argument("[rumlx_prim_inkling2_fp_experts] invalid arguments");
    }
    const int gs = (bits == 4) ? 16 : 32;
    if ((k_in % gs) != 0 || (ax.ndim() < 2) || ax.shape(-1) != k_in) {
      throw std::invalid_argument("[rumlx_prim_inkling2_fp_experts] K/x shape mismatch");
    }
    if (has_gs && (ags.dtype() != mlx::core::float32 ||
                   static_cast<int>(ags.size()) < num_experts)) {
      throw std::invalid_argument("[rumlx_prim_inkling2_fp_experts] gscale must be F32[>=E]");
    }
    const int n_tok = arhs.shape(0);
    const int top_k = arhs.shape(1);
    const int out_cols = fused_situ ? (n_out / 2) : n_out;
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxInkling2FpExpertsPrimitive>(
        stream, num_experts, n_out, k_in, bits, lhs_div, fused_situ, has_gs,
        apply_scale_in_out, gcap, ucap);
    auto outputs = mlx::core::array::make_arrays(
        {mlx::core::Shape{n_tok, top_k, out_cols}},
        {ax.dtype()},
        prim,
        {ax, aw, asc, has_gs ? ags : arhs, arhs});
    mlx_array_set_(*out, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_inkling2_fp_experts: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_gemma4_moe_router_topk(
    mlx_array* out_inds,
    mlx_array* out_weights,
    const mlx_array scores,
    const mlx_array expert_scale,
    int top_k,
    const mlx_stream s) {
  try {
    if (!out_inds || !out_weights) {
      throw std::invalid_argument("[rumlx_prim_gemma4_moe_router_topk] null output handle");
    }
    const auto& ascores = mlx_array_get_(scores);
    const auto& ascale = mlx_array_get_(expert_scale);
    (void)rumlx::metal_float_dtype_tag(ascores.dtype());
    if (ascores.ndim() < 1 || ascale.ndim() != 1 || ascale.dtype() != ascores.dtype()) {
      throw std::invalid_argument(
          "[rumlx_prim_gemma4_moe_router_topk] scores (ndim>=1) and expert_scale (1D) dtype/rank mismatch");
    }
    const int E = ascores.shape(-1);
    if (E <= 0 || E > 1024 || ascale.shape(0) != E || top_k <= 0 || top_k > 8 || top_k > E) {
      throw std::invalid_argument(
          "[rumlx_prim_gemma4_moe_router_topk] invalid E (1..=1024) or top_k (1..=8, <=E) bounds");
    }
    auto out_sh = ascores.shape();
    out_sh.back() = top_k;
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxGemma4MoeRouterTopkPrimitive>(stream, top_k);
    auto outputs = mlx::core::array::make_arrays(
        {out_sh, out_sh},
        {mlx::core::uint32, ascores.dtype()},
        prim,
        {ascores, ascale});
    mlx_array_set_(*out_inds, std::move(outputs[0]));
    mlx_array_set_(*out_weights, std::move(outputs[1]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_gemma4_moe_router_topk: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_gemma4_moe_combine(
    mlx_array* out,
    const mlx_array routed,
    const mlx_array weights,
    const mlx_stream s) {
  try {
    if (!out) {
      throw std::invalid_argument("[rumlx_prim_gemma4_moe_combine] null output handle");
    }
    const auto& arouted = mlx_array_get_(routed);
    const auto& aweights = mlx_array_get_(weights);
    (void)rumlx::metal_float_dtype_tag(arouted.dtype());
    if (arouted.ndim() < 2 || aweights.ndim() != arouted.ndim() - 1 ||
        aweights.dtype() != arouted.dtype()) {
      throw std::invalid_argument(
          "[rumlx_prim_gemma4_moe_combine] routed (...,K,D) and weights (...,K) rank/dtype mismatch");
    }
    for (int i = 0; i < aweights.ndim(); ++i) {
      if (arouted.shape(i) != aweights.shape(i)) {
        throw std::invalid_argument(
            "[rumlx_prim_gemma4_moe_combine] leading shape mismatch between routed and weights");
      }
    }
    const int K = aweights.shape(-1);
    const int D = arouted.shape(-1);
    if (K <= 0 || D <= 0) {
      throw std::invalid_argument("[rumlx_prim_gemma4_moe_combine] invalid K or D");
    }
    auto out_sh = aweights.shape();
    out_sh.back() = D;
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxGemma4MoeCombinePrimitive>(stream);
    auto outputs = mlx::core::array::make_arrays(
        {out_sh}, {arouted.dtype()}, prim, {arouted, aweights});
    mlx_array_set_(*out, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_gemma4_moe_combine: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_gemma4_logit_softcap(
    mlx_array* out,
    const mlx_array x,
    float softcap,
    const mlx_stream s) {
  try {
    if (!out) {
      throw std::invalid_argument("[rumlx_prim_gemma4_logit_softcap] null output handle");
    }
    if (!std::isfinite(softcap) || softcap <= 0.0f) {
      throw std::invalid_argument("[rumlx_prim_gemma4_logit_softcap] softcap must be finite and > 0");
    }
    const auto& ax = mlx_array_get_(x);
    (void)rumlx::metal_float_dtype_tag(ax.dtype());
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxGemma4LogitSoftcapPrimitive>(stream, softcap);
    auto outputs = mlx::core::array::make_arrays({ax.shape()}, {ax.dtype()}, prim, {ax});
    mlx_array_set_(*out, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_gemma4_logit_softcap: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_gemma4_geglu(
    mlx_array* out,
    const mlx_array gate,
    const mlx_array up,
    const mlx_stream s) {
  try {
    if (!out) {
      throw std::invalid_argument("[rumlx_prim_gemma4_geglu] null output handle");
    }
    const auto& agate = mlx_array_get_(gate);
    const auto& aup = mlx_array_get_(up);
    (void)rumlx::metal_float_dtype_tag(agate.dtype());
    if (agate.dtype() != aup.dtype() || agate.shape() != aup.shape()) {
      throw std::invalid_argument("[rumlx_prim_gemma4_geglu] gate and up shape/dtype mismatch");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxGemma4GegluPrimitive>(stream);
    auto outputs = mlx::core::array::make_arrays({agate.shape()}, {agate.dtype()}, prim, {agate, aup});
    mlx_array_set_(*out, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_gemma4_geglu: unknown C++ exception");
    return 1;
  }
}
