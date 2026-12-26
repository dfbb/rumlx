#pragma once

#include "rumlx_primitives.h"

#include "mlx/allocator.h"
#include "mlx/array.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/c/error.h"
#include "mlx/c/private/mlx.h"
#include "mlx/primitives.h"
#include "mlx/stream.h"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>


namespace rumlx {

std::string resolve_metallib_dir(const std::string& lib_name);
MTL::ComputePipelineState* get_nax_jit_kernel(
    MTL::Device* device,
    const std::string& source_body,
    const std::string& defines_preamble,
    const std::string& kernel_name);
MTL::ComputePipelineState* get_trellis_nax_jit_kernel(
    MTL::Device* device,
    const std::string& defines_preamble,
    const std::string& kernel_name);

inline const char* metal_dtype_tag(mlx::core::Dtype dt) {
  if (dt == mlx::core::bfloat16) {
    return "bf16";
  }
  if (dt == mlx::core::float16) {
    return "fp16";
  }
  throw std::invalid_argument("[RumlxMetalPrimitive] expected bfloat16 or float16 dtype");
}

inline const char* metal_float_dtype_tag(mlx::core::Dtype dt) {
  if (dt == mlx::core::bfloat16) {
    return "bf16";
  }
  if (dt == mlx::core::float16) {
    return "fp16";
  }
  if (dt == mlx::core::float32) {
    return "f32";
  }
  throw std::invalid_argument(
      "[RumlxMetalPrimitive] expected bfloat16, float16, or float32 dtype");
}

inline const char* metal_dtype_cpp(mlx::core::Dtype dt) {
  if (dt == mlx::core::bfloat16) {
    return "bfloat";
  }
  if (dt == mlx::core::float16) {
    return "half";
  }
  throw std::invalid_argument("[RumlxMetalPrimitive] expected bfloat16 or float16 dtype");
}

inline int gs_to_shift(int group_size) {
  switch (group_size) {
    case 32:
      return 5;
    case 64:
      return 6;
    case 128:
      return 7;
    default:
      throw std::invalid_argument(
          "[RumlxMetalPrimitive] unsupported group_size (expected 32, 64, or 128)");
  }
}

inline bool is_valid_sg8_bits(int bits) {
  return bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8;
}

inline bool is_valid_nax_bits(int bits) {
  return bits == 4 || bits == 5 || bits == 6 || bits == 8;
}

inline mlx::core::Dtype gguf_embed_out_dtype(int out_dtype, const char* ctx) {
  switch (out_dtype) {
    case 0: return mlx::core::bfloat16;
    case 1: return mlx::core::float16;
    case 2: return mlx::core::float32;
    default:
      throw std::invalid_argument(std::string(ctx) + ": invalid out_dtype (expected 0=bf16, 1=fp16, 2=f32)");
  }
}

struct GdnFusedParamsHost {
  int32_t B;
  int32_t L;
  int32_t Hk;
  int32_t Hv;
  int32_t Dk;
  int32_t Dv;
  int32_t conv_dim;
  int32_t keep_steps;
  int32_t prev_P;
  float rms_norm_eps;
  uint32_t flags;
  uint32_t _pad;
};

struct QsaPrepParamsHost {
  int32_t B;
  int32_t S;
  int32_t Hq;
  int32_t Hkv;
  int32_t D;
  int32_t rotary_dim;
  float rms_norm_eps;
  uint32_t flags;
};

struct QsaVerifySdpaParamsHost {
  int32_t B;
  int32_t Hq;
  int32_t Hkv;
  int32_t S;
  int32_t D;
  int32_t kv_len;
  int32_t prefix_len;
  int32_t parts;
  float scale;
  uint32_t use_ancestors_mask;
  int64_t k_s0;
  int64_t k_s1;
  int64_t k_s2;
  int64_t v_s0;
  int64_t v_s1;
  int64_t v_s2;
};

struct PleHashParamsHost {
  int32_t B;
  int32_t L;
  int32_t ctx_len;
  int32_t ngram_size;
  int32_t heads_per_ngram;
  int32_t ngram_heads;
  int64_t ple_eos_token_id;
};

struct PleGatherParamsHost {
  int32_t total_entries;
  int32_t head_dim;
  int32_t num_shards;
  int32_t bits;
  int32_t group_size;
  int32_t packed_row_bytes;
  int32_t groups_per_row;
  uint32_t flags;
};

constexpr uint32_t kGdnFlagIsTree = 1u << 2;
constexpr uint32_t kGdnFlagDeferred = 1u << 3;
constexpr uint32_t kQsaPrepFlagHasGate = 1u << 0;
constexpr uint32_t kPleGatherFlagHasScale = 1u << 0;
constexpr uint32_t kPleGatherFlagHasBiases = 1u << 1;

// ============================================================================
// Shared Base Class: RumlxMetalPrimitive
// ============================================================================

class RumlxMetalPrimitive : public mlx::core::Primitive {
 public:
  explicit RumlxMetalPrimitive(mlx::core::Stream stream)
      : mlx::core::Primitive(stream) {}

  void eval_cpu(
      const std::vector<mlx::core::array>& /*inputs*/,
      std::vector<mlx::core::array>& /*outputs*/) override {
    throw std::runtime_error(
        std::string("[") + name() +
        "] CPU evaluation is not supported; run on MLX GPU stream");
  }

 protected:
  mlx::core::metal::Device& metal_device() {
    return mlx::core::metal::device(stream().device);
  }

  mlx::core::metal::CommandEncoder& command_encoder() {
    return mlx::core::metal::get_command_encoder(stream());
  }

  MTL::Library* get_library(const std::string& lib_name) {
    auto& d = metal_device();
    const std::string cache_dir = resolve_metallib_dir(lib_name);
    return d.get_library(lib_name, cache_dir);
  }

  MTL::ComputePipelineState* get_kernel(
      const std::string& lib_name,
      const std::string& kernel_name) {
    auto& d = metal_device();
    auto* lib = get_library(lib_name);
    return d.get_kernel(kernel_name, lib);
  }

  MTL::ComputePipelineState* get_kernel_fc(
      const std::string& lib_name,
      const std::string& base_name,
      const std::string& hash_name,
      const mlx::core::metal::MTLFCList& func_consts) {
    auto& d = metal_device();
    auto* lib = get_library(lib_name);
    return d.get_kernel(base_name, lib, hash_name, func_consts);
  }

  mlx::core::array ensure_row_contiguous(
      const mlx::core::array& x,
      mlx::core::metal::CommandEncoder& enc) {
    if (x.flags().row_contiguous) {
      return x;
    }
    mlx::core::array tmp(x.shape(), x.dtype(), nullptr, {});
    mlx::core::copy_gpu(x, tmp, mlx::core::CopyType::General, stream());
    enc.add_temporary(tmp);
    return tmp;
  }

  mlx::core::array ensure_row_contiguous_aligned16(
      const mlx::core::array& x,
      mlx::core::metal::CommandEncoder& enc) {
    if (x.flags().row_contiguous && (x.offset() >= 0) && ((x.offset() % 16) == 0)) {
      return x;
    }
    mlx::core::array tmp(x.shape(), x.dtype(), nullptr, {});
    mlx::core::copy_gpu(x, tmp, mlx::core::CopyType::General, stream());
    enc.add_temporary(tmp);
    return tmp;
  }

  static void allocate_output(mlx::core::array& out) {
    out.set_data(mlx::core::allocator::malloc(out.nbytes()));
  }
};


} // namespace rumlx
