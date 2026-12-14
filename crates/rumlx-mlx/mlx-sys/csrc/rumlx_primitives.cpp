// C++ `mlx::core::Primitive` bridge for rumlx custom Metal 3.2 & Metal 4.0 NAX
// kernels:
//   - Offline `rumlx_mlx_base.metallib` (Metal 3.2, macOS 15.0+, M1–M6):
//     `smoke`, `msg`, `sg8`, `vk_swiglu_sg8`, `vk_group_sg8`, `row_exact_qmv`,
//     `oq_a8_quantize`.
//   - Offline `rumlx_mlx_nax.metallib` (Metal 4.0 plural `execution_simdgroups`).
//   - Online JIT (`newLibraryWithSource:` + live `FragmentLayout` probe + hash cache):
//     singular `execution_simdgroup` NAX register kernels (`nax_skinny_qmm`,
//     `m5_gather_qmm_nax`, `oq_a8_nax`), strictly gated by `has_metal4_nax()`.
//
// Strictly uses MLX v0.32.5 Metal backend interfaces:
//   - `mlx::core::metal::get_command_encoder(stream())`
//   - `enc.add_temporary(tmp)`
//   - `d.get_library(name, cache_dir)`
//   - `d.get_kernel(kernel_name, lib)`
//   - `mlx::core::array::make_arrays(...)`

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

namespace {

// ============================================================================
// Offline Metallib Registry
// ============================================================================

std::mutex g_metallib_dirs_mtx;
std::string g_base_metallib_dir;
std::string g_nax_metallib_dir;

std::string resolve_metallib_dir(const std::string& lib_name) {
  std::lock_guard<std::mutex> lock(g_metallib_dirs_mtx);
  if (lib_name == "rumlx_mlx_base") {
    if (g_base_metallib_dir.empty()) {
      throw std::runtime_error(
          "[RumlxMetalPrimitive] rumlx_mlx_base metallib directory not registered; "
          "call ensure_all_metallibs_loaded() first");
    }
    return g_base_metallib_dir;
  }
  if (lib_name == "rumlx_mlx_nax") {
    if (g_nax_metallib_dir.empty()) {
      throw std::runtime_error(
          "[RumlxMetalPrimitive] rumlx_mlx_nax metallib directory not registered; "
          "call ensure_all_metallibs_loaded() first");
    }
    return g_nax_metallib_dir;
  }
  throw std::invalid_argument(
      "[RumlxMetalPrimitive] unknown metallib name: " + lib_name);
}

// ============================================================================
// Dynamic Metal 4 `mpp::tensor_ops` FragmentLayout Probe + Online JIT Cache
// ============================================================================

enum : uint32_t {
  RUMLX_FRAG_UNKNOWN = 0,
  RUMLX_FRAG_CONSECUTIVE = 1,
  RUMLX_FRAG_PAIRS = 2,
};

constexpr int kFragmentProbeValues = 4 * 3 * 32 * 33;

const char* const kFragmentProbeSource =
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "using namespace mpp::tensor_ops;\n"
    "template <typename T> void put(device int *out, ushort lane, thread T &tensor) {\n"
    "    device int *o = out + lane * 33;\n"
    "    o[0] = int(tensor.get_capacity());\n"
    "    for (ushort i = 0; i < 16 && i < tensor.get_capacity(); ++i) {\n"
    "        auto index = tensor.get_multidimensional_index(i);\n"
    "        o[1 + i * 2] = int(index[0]);\n"
    "        o[2 + i * 2] = int(index[1]);\n"
    "    }\n"
    "}\n"
    "template <bool TRANSPOSE, typename A, typename B, typename C>\n"
    "void probe(device int *out, ushort lane) {\n"
    "    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, TRANSPOSE, true,\n"
    "                                              matmul2d_descriptor::mode::multiply_accumulate);\n"
    "    matmul2d<desc, execution_simdgroup> op;\n"
    "    auto left = op.template get_left_input_cooperative_tensor<A, B, C>();\n"
    "    auto right = op.template get_right_input_cooperative_tensor<A, B, C>();\n"
    "    auto destination = op.template get_destination_cooperative_tensor<\n"
    "        remove_addrspace_t<decltype(left)>, remove_addrspace_t<decltype(right)>, C>();\n"
    "    put(out, lane, left);\n"
    "    put(out + 32 * 33, lane, right);\n"
    "    put(out + 64 * 33, lane, destination);\n"
    "}\n"
    "kernel void fragment_probe(device int *out [[buffer(0)]],\n"
    "                           ushort lane [[thread_index_in_simdgroup]]) {\n"
    "    probe<true, half, half, float>(out, lane);\n"
    "    probe<false, half, half, float>(out + 96 * 33, lane);\n"
    "    probe<true, int8_t, int8_t, int>(out + 192 * 33, lane);\n"
    "    probe<false, int8_t, int8_t, int>(out + 288 * 33, lane);\n"
    "}\n";

void fragment_expected_index(
    uint32_t layout,
    int role,
    int transposed,
    int lane,
    int i,
    int* out_x,
    int* out_y) {
  const int pairs = (layout == RUMLX_FRAG_PAIRS) ? 1 : 0;
  const int row = ((lane & 16) >> 2) | ((lane >> 1) & 3);
  const int column = pairs ? ((lane & 1) * 2 + ((lane >> 3) & 1) * 4)
                           : ((lane & 1) * 4 + ((lane >> 3) & 1) * 8);
  if (role == 0) {
    const int j = i & 3;
    *out_x = column + (pairs ? ((j & 1) + (j >> 1) * 8) : j);
    *out_y = row + (i >> 2) * 8;
    return;
  }
  const int f = pairs ? ((i >> 2) & 1) : (i >> 3);
  const int e = pairs ? (((i >> 3) << 2) | (i & 3)) : (i & 7);
  const int j = e & 3;
  const int ax = column + (pairs ? ((j & 1) + (j >> 1) * 8) : j);
  const int ay = row + (e >> 2) * 8;
  if (role == 1 && transposed) {
    if (pairs) {
      *out_x = ay;
      *out_y = ax + 16 * f;
    } else {
      *out_x = ax;
      *out_y = ay + 16 * f;
    }
    return;
  }
  *out_x = ax + 16 * f;
  *out_y = ay;
}

bool fragment_layout_matches(uint32_t layout, const int32_t* values) {
  for (int product = 0; product < 4; ++product) {
    const int transposed = (product % 2 == 0) ? 1 : 0;
    for (int role = 0; role < 3; ++role) {
      const int capacity = (role == 0) ? 8 : 16;
      for (int lane = 0; lane < 32; ++lane) {
        const int at = ((product * 3 + role) * 32 + lane) * 33;
        if (values[at] != capacity) {
          return false;
        }
        for (int i = 0; i < capacity; ++i) {
          int ex = 0, ey = 0;
          fragment_expected_index(layout, role, transposed, lane, i, &ex, &ey);
          if (values[at + 1 + i * 2] != ex || values[at + 2 + i * 2] != ey) {
            return false;
          }
        }
      }
    }
  }
  return true;
}

std::mutex g_nax_jit_mtx;
std::string g_nax_skinny_src;
std::string g_m5_gather_src;
std::string g_oq_a8_src;
std::string g_trellis_nax_src;

bool g_frag_probed = false;
uint64_t g_frag_registry_id = 0;
uint32_t g_frag_layout = RUMLX_FRAG_UNKNOWN;

struct JitLibraryEntry {
  NS::SharedPtr<MTL::Library> lib;
  std::unordered_map<std::string, NS::SharedPtr<MTL::ComputePipelineState>> psos;
};

std::unordered_map<uint64_t, JitLibraryEntry> g_jit_cache;

uint64_t fnv1a_64(const std::string& s, uint64_t seed = 14695981039346656037ULL) {
  uint64_t h = seed;
  for (unsigned char c : s) {
    h ^= static_cast<uint64_t>(c);
    h *= 1099511628211ULL;
  }
  return h;
}

uint32_t probe_fragment_layout_locked(MTL::Device* device) {
  if (device == nullptr) {
    return RUMLX_FRAG_UNKNOWN;
  }
  const uint64_t reg_id = device->registryID();
  if (g_frag_probed && g_frag_registry_id == reg_id) {
    return g_frag_layout;
  }

  uint32_t result = RUMLX_FRAG_UNKNOWN;
  if (__builtin_available(macOS 26.2, *)) {
    if (device->supportsFamily(MTL::GPUFamilyMetal4) &&
        device->supportsFamily(MTL::GPUFamilyApple10)) {
      auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
      auto opts = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
      opts->setLanguageVersion(MTL::LanguageVersion4_0);
      auto src_ns = NS::String::string(kFragmentProbeSource, NS::UTF8StringEncoding);
      NS::Error* err = nullptr;
      auto lib = NS::TransferPtr(device->newLibrary(src_ns, opts.get(), &err));
      if (lib) {
        auto fn_name = NS::String::string("fragment_probe", NS::UTF8StringEncoding);
        auto fn = NS::TransferPtr(lib->newFunction(fn_name));
        if (fn) {
          auto pso = NS::TransferPtr(device->newComputePipelineState(fn.get(), &err));
          if (pso) {
            const size_t nbytes =
                static_cast<size_t>(kFragmentProbeValues) * sizeof(int32_t);
            auto out = NS::TransferPtr(
                device->newBuffer(nbytes, MTL::ResourceStorageModeShared));
            auto q = NS::TransferPtr(device->newCommandQueue());
            if (out && q) {
              std::memset(out->contents(), 0, nbytes);
              auto* cb = q->commandBuffer();
              auto* enc = cb ? cb->computeCommandEncoder() : nullptr;
              if (enc) {
                enc->setComputePipelineState(pso.get());
                enc->setBuffer(out.get(), 0, 0);
                enc->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(32, 1, 1));
                enc->endEncoding();
                cb->commit();
                cb->waitUntilCompleted();
                if (cb->status() == MTL::CommandBufferStatusCompleted) {
                  const auto* vals =
                      reinterpret_cast<const int32_t*>(out->contents());
                  if (fragment_layout_matches(RUMLX_FRAG_CONSECUTIVE, vals)) {
                    result = RUMLX_FRAG_CONSECUTIVE;
                  } else if (fragment_layout_matches(RUMLX_FRAG_PAIRS, vals)) {
                    result = RUMLX_FRAG_PAIRS;
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  g_frag_probed = true;
  g_frag_registry_id = reg_id;
  g_frag_layout = result;
  return result;
}

MTL::ComputePipelineState* get_nax_jit_kernel(
    MTL::Device* device,
    const std::string& source_body,
    const std::string& defines_preamble,
    const std::string& kernel_name) {
  std::lock_guard<std::mutex> lock(g_nax_jit_mtx);
  if (source_body.empty()) {
    throw std::runtime_error(
        "[RumlxNaxJit] NAX JIT Metal sources not registered; "
        "call ensure_all_metallibs_loaded() on a Metal 4 NAX host");
  }
  const uint32_t layout = probe_fragment_layout_locked(device);
  if (layout != RUMLX_FRAG_CONSECUTIVE) {
    throw std::runtime_error(
        "[RumlxNaxJit] FragmentLayout probe did not detect M5/M6 Consecutive layout");
  }

  const uint64_t reg_id = device->registryID();
  std::string full_src;
  full_src.reserve(defines_preamble.size() + source_body.size() + 64);
  full_src += "#define RUMLX_FRAG_PAIRS 0\n";
  full_src += defines_preamble;
  full_src += source_body;

  const uint64_t key = fnv1a_64(full_src, reg_id ^ 0x9E3779B97F4A7C15ULL);
  auto it = g_jit_cache.find(key);
  if (it == g_jit_cache.end()) {
    if (__builtin_available(macOS 26.2, *)) {
      auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
      auto opts = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
      opts->setLanguageVersion(MTL::LanguageVersion4_0);
      opts->setMathMode(MTL::MathModeSafe);
      auto src_ns = NS::String::string(full_src.c_str(), NS::UTF8StringEncoding);
      NS::Error* err = nullptr;
      auto lib = NS::TransferPtr(device->newLibrary(src_ns, opts.get(), &err));
      if (!lib) {
        std::string msg = "unknown Metal compile error";
        if (err && err->localizedDescription()) {
          msg = err->localizedDescription()->utf8String();
        }
        throw std::runtime_error(
            "[RumlxNaxJit] newLibraryWithSource failed for " + kernel_name + ": " + msg);
      }
      JitLibraryEntry entry;
      entry.lib = std::move(lib);
      it = g_jit_cache.emplace(key, std::move(entry)).first;
    } else {
      throw std::runtime_error(
          "[RumlxNaxJit] Metal 4.0 NAX JIT requires macOS 26.2+");
    }
  }

  auto& psos = it->second.psos;
  auto pit = psos.find(kernel_name);
  if (pit != psos.end()) {
    return pit->second.get();
  }

  auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
  auto fn_ns = NS::String::string(kernel_name.c_str(), NS::UTF8StringEncoding);
  auto fn = NS::TransferPtr(it->second.lib->newFunction(fn_ns));
  if (!fn) {
    throw std::runtime_error(
        "[RumlxNaxJit] kernel function not found in JIT library: " + kernel_name);
  }
  NS::Error* err = nullptr;
  auto pso = NS::TransferPtr(device->newComputePipelineState(fn.get(), &err));
  if (!pso) {
    std::string msg = "unknown PSO error";
    if (err && err->localizedDescription()) {
      msg = err->localizedDescription()->utf8String();
    }
    throw std::runtime_error(
        "[RumlxNaxJit] newComputePipelineState failed for " + kernel_name + ": " + msg);
  }
  auto* raw_pso = pso.get();
  psos.emplace(kernel_name, std::move(pso));
  return raw_pso;
}

MTL::ComputePipelineState* get_trellis_nax_jit_kernel(
    MTL::Device* device,
    const std::string& defines_preamble,
    const std::string& kernel_name) {
  std::lock_guard<std::mutex> lock(g_nax_jit_mtx);
  if (g_trellis_nax_src.empty()) {
    throw std::runtime_error(
        "[RumlxTrellisNaxJit] trellis_nax.metal source not registered; "
        "call ensure_all_metallibs_loaded() on a Metal 4 NAX host");
  }
  if (device == nullptr) {
    throw std::runtime_error("[RumlxTrellisNaxJit] null Metal device");
  }

  const uint64_t reg_id = device->registryID();
  std::string full_src;
  full_src.reserve(defines_preamble.size() + g_trellis_nax_src.size() + 32);
  full_src += defines_preamble;
  full_src += g_trellis_nax_src;

  const uint64_t key = fnv1a_64(full_src, reg_id ^ 0x517CC1B727220A95ULL);
  auto it = g_jit_cache.find(key);
  if (it == g_jit_cache.end()) {
    if (__builtin_available(macOS 26.2, *)) {
      if (!device->supportsFamily(MTL::GPUFamilyMetal4) ||
          !device->supportsFamily(MTL::GPUFamilyApple10)) {
        throw std::runtime_error(
            "[RumlxTrellisNaxJit] device does not support Metal 4 / Apple10 NAX");
      }
      auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
      auto opts = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
      opts->setLanguageVersion(MTL::LanguageVersion4_0);
      opts->setMathMode(MTL::MathModeSafe);
      auto src_ns = NS::String::string(full_src.c_str(), NS::UTF8StringEncoding);
      NS::Error* err = nullptr;
      auto lib = NS::TransferPtr(device->newLibrary(src_ns, opts.get(), &err));
      if (!lib) {
        std::string msg = "unknown Metal compile error";
        if (err && err->localizedDescription()) {
          msg = err->localizedDescription()->utf8String();
        }
        throw std::runtime_error(
            "[RumlxTrellisNaxJit] newLibraryWithSource failed for " + kernel_name + ": " + msg);
      }
      JitLibraryEntry entry;
      entry.lib = std::move(lib);
      it = g_jit_cache.emplace(key, std::move(entry)).first;
    } else {
      throw std::runtime_error(
          "[RumlxTrellisNaxJit] Metal 4.0 NAX JIT requires macOS 26.2+");
    }
  }

  auto& psos = it->second.psos;
  auto pit = psos.find(kernel_name);
  if (pit != psos.end()) {
    return pit->second.get();
  }

  auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
  auto fn_ns = NS::String::string(kernel_name.c_str(), NS::UTF8StringEncoding);
  auto fn = NS::TransferPtr(it->second.lib->newFunction(fn_ns));
  if (!fn) {
    throw std::runtime_error(
        "[RumlxTrellisNaxJit] kernel function not found in JIT library: " + kernel_name);
  }
  NS::Error* err = nullptr;
  auto pso = NS::TransferPtr(device->newComputePipelineState(fn.get(), &err));
  if (!pso) {
    std::string msg = "unknown PSO error";
    if (err && err->localizedDescription()) {
      msg = err->localizedDescription()->utf8String();
    }
    throw std::runtime_error(
        "[RumlxTrellisNaxJit] newComputePipelineState failed for " + kernel_name + ": " + msg);
  }
  auto* raw_pso = pso.get();
  psos.emplace(kernel_name, std::move(pso));
  return raw_pso;
}

const char* metal_dtype_tag(mlx::core::Dtype dt) {
  if (dt == mlx::core::bfloat16) {
    return "bf16";
  }
  if (dt == mlx::core::float16) {
    return "fp16";
  }
  throw std::invalid_argument("[RumlxMetalPrimitive] expected bfloat16 or float16 dtype");
}

const char* metal_float_dtype_tag(mlx::core::Dtype dt) {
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

const char* metal_dtype_cpp(mlx::core::Dtype dt) {
  if (dt == mlx::core::bfloat16) {
    return "bfloat";
  }
  if (dt == mlx::core::float16) {
    return "half";
  }
  throw std::invalid_argument("[RumlxMetalPrimitive] expected bfloat16 or float16 dtype");
}

int gs_to_shift(int group_size) {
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

bool is_valid_sg8_bits(int bits) {
  return bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8;
}

bool is_valid_nax_bits(int bits) {
  return bits == 4 || bits == 5 || bits == 6 || bits == 8;
}

void validate_affine_qmm_inputs(
    const mlx::core::array& x,
    const mlx::core::array& w,
    const mlx::core::array& s,
    const mlx::core::array& b,
    int group_size,
    int bits,
    const char* ctx,
    int* out_m,
    int* out_n,
    int* out_k) {
  if (x.ndim() < 1) {
    throw std::invalid_argument(std::string(ctx) + ": x must have ndim >= 1 (0-D forbidden)");
  }
  if (w.ndim() != 2 || s.ndim() != 2 || b.ndim() != 2) {
    throw std::invalid_argument(std::string(ctx) + ": w, scales, biases must be 2-D");
  }
  (void)metal_dtype_tag(x.dtype());
  if (w.dtype() != mlx::core::uint32 || s.dtype() != x.dtype() || b.dtype() != x.dtype()) {
    throw std::invalid_argument(std::string(ctx) + ": invalid weight/scale/bias dtype");
  }
  (void)gs_to_shift(group_size);
  const int K = x.shape(-1);
  if (K <= 0 || (K % group_size) != 0) {
    throw std::invalid_argument(
        std::string(ctx) + ": K must be positive and divisible by group_size");
  }
  const int N = w.shape(0);
  if (N < 0) {
    throw std::invalid_argument(std::string(ctx) + ": N must be non-negative");
  }
  const int groups = K / group_size;
  const int packed_k = (K * bits) / 32;
  if (w.shape(1) != packed_k || s.shape(0) != N || b.shape(0) != N ||
      s.shape(1) != groups || b.shape(1) != groups) {
    throw std::invalid_argument(std::string(ctx) + ": weight/scale/bias shape mismatch");
  }
  const int M = static_cast<int>(x.size() / static_cast<size_t>(K));
  if (out_m) *out_m = M;
  if (out_n) *out_n = N;
  if (out_k) *out_k = K;
}

void validate_nax_skinny_inputs(
    const mlx::core::array& x,
    const mlx::core::array& w,
    const mlx::core::array& sc,
    const mlx::core::array& bi,
    int group_size,
    int bits,
    const char* ctx,
    int* out_m,
    int* out_n,
    int* out_k) {
  if (group_size != 64 && group_size != 128) {
    throw std::invalid_argument(
        std::string(ctx) + ": group_size must be 64 or 128");
  }
  if (!is_valid_nax_bits(bits)) {
    throw std::invalid_argument(
        std::string(ctx) + ": bits must be in {4, 5, 6, 8}");
  }
  int M = 0, N = 0, K = 0;
  validate_affine_qmm_inputs(x, w, sc, bi, group_size, bits, ctx, &M, &N, &K);
  if ((K % group_size) != 0 || (bits == 6 && (K % 64) != 0) || (K % 64) != 0) {
    throw std::invalid_argument(
        std::string(ctx) + ": K must be divisible by group_size and 64");
  }
  if (N <= 0 || (N % 32) != 0) {
    throw std::invalid_argument(
        std::string(ctx) + ": N must be a positive multiple of 32");
  }
  if (M > 48) {
    throw std::invalid_argument(
        std::string(ctx) + ": M must be <= 48");
  }
  if (out_m) *out_m = M;
  if (out_n) *out_n = N;
  if (out_k) *out_k = K;
}

void validate_oq_a8_nax_inputs(
    const mlx::core::array& qa,
    const mlx::core::array& sa,
    const mlx::core::array& ra,
    const mlx::core::array& w,
    const mlx::core::array& scales,
    const mlx::core::array& biases,
    int bits,
    int act_mode,
    const char* ctx,
    int* out_m,
    int* out_n,
    int* out_k) {
  if (qa.ndim() < 1) {
    throw std::invalid_argument(std::string(ctx) + ": qa must have ndim >= 1 (0-D forbidden)");
  }
  if (w.ndim() != 2 || scales.ndim() != 2 || biases.ndim() != 2) {
    throw std::invalid_argument(std::string(ctx) + ": w, scales, biases must be 2-D");
  }
  if (!is_valid_nax_bits(bits)) {
    throw std::invalid_argument(std::string(ctx) + ": bits must be in {4, 5, 6, 8}");
  }
  if (act_mode != 0 && act_mode != 1) {
    throw std::invalid_argument(std::string(ctx) + ": act_mode must be 0 or 1");
  }
  if (qa.dtype() != mlx::core::int8 || sa.dtype() != mlx::core::float32 ||
      ra.dtype() != mlx::core::int16 || w.dtype() != mlx::core::uint32 ||
      biases.dtype() != scales.dtype()) {
    throw std::invalid_argument(std::string(ctx) + ": input dtype mismatch");
  }
  (void)metal_dtype_tag(scales.dtype());
  const int K = qa.shape(-1);
  const int N = w.shape(0);
  if (K <= 0 || (K % 64) != 0) {
    throw std::invalid_argument(std::string(ctx) + ": K must be a positive multiple of 64");
  }
  if (N <= 0 || (N % 64) != 0) {
    throw std::invalid_argument(std::string(ctx) + ": N must be a positive multiple of 64");
  }
  const int groups = K / 64;
  if (w.shape(1) != (K * bits) / 32) {
    throw std::invalid_argument(std::string(ctx) + ": packed weight shape mismatch");
  }
  if (bits == 8) {
    if (scales.shape(0) != N || scales.shape(1) != groups ||
        biases.shape(0) != N || biases.shape(1) != groups) {
      throw std::invalid_argument(std::string(ctx) + ": AF8G64 scales/biases shape mismatch");
    }
  } else {
    if (scales.shape(0) != groups || scales.shape(1) != N ||
        biases.shape(0) != groups || biases.shape(1) != N) {
      throw std::invalid_argument(std::string(ctx) + ": transposed scales/biases shape mismatch");
    }
  }
  const int M = static_cast<int>(qa.size() / static_cast<size_t>(K));
  if (out_m) *out_m = M;
  if (out_n) *out_n = N;
  if (out_k) *out_k = K;
}

void validate_m5_gather_qmm_inputs(
    const mlx::core::array& x,
    const mlx::core::array& w_view,
    const mlx::core::array& s_view,
    const mlx::core::array& b_view,
    const mlx::core::array& indices,
    const mlx::core::array& rmap,
    int num_experts,
    int n_out,
    int k_in,
    int group_size,
    int bits,
    int epi,
    const char* ctx) {
  if (num_experts <= 0 || num_experts > 2048) {
    throw std::invalid_argument(std::string(ctx) + ": num_experts must be in 1..=2048");
  }
  if (!is_valid_nax_bits(bits)) {
    throw std::invalid_argument(std::string(ctx) + ": bits must be in {4, 5, 6, 8}");
  }
  (void)gs_to_shift(group_size);
  if (epi != 0 && epi != 1) {
    throw std::invalid_argument(std::string(ctx) + ": epi must be 0 or 1");
  }
  if (n_out <= 0 || (n_out % 32) != 0 || (epi != 0 && (n_out % 2) != 0)) {
    throw std::invalid_argument(std::string(ctx) + ": invalid n_out");
  }
  if (k_in <= 0 || (k_in % 32) != 0 || (k_in % group_size) != 0) {
    throw std::invalid_argument(std::string(ctx) + ": invalid k_in");
  }
  if (x.ndim() < 2 || w_view.ndim() < 2 || s_view.ndim() < 2 || b_view.ndim() < 2 ||
      indices.ndim() < 1 || rmap.ndim() < 1) {
    throw std::invalid_argument(std::string(ctx) + ": invalid input tensor ranks");
  }
  (void)metal_dtype_tag(x.dtype());
  if (w_view.dtype() != mlx::core::uint32 || s_view.dtype() != x.dtype() ||
      b_view.dtype() != x.dtype()) {
    throw std::invalid_argument(std::string(ctx) + ": input dtype mismatch");
  }
}

struct GroupSg8ParamsHost {
  int32_t M;
  int32_t K;
  int32_t GS;
  int32_t count;
  int32_t tile_end[4];
  int32_t n_out[4];
  int32_t bits[4];
};

struct RowExactParamsHost {
  int32_t M;
  int32_t K;
  int32_t GS;
  int32_t count;
  int32_t tile_end[4];
  int32_t n_out[4];
};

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

} // namespace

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

// ============================================================================
// 0. Smoke Add Primitive (Task 1)
// ============================================================================

class RumlxSmokeAddPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxSmokeAddPrimitive(mlx::core::Stream stream, bool use_nax)
      : RumlxMetalPrimitive(stream), use_nax_(use_nax) {}

  const char* name() const override {
    return "RumlxSmokeAdd";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[0].shape()};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxSmokeAddPrimitive*>(&other);
    return o != nullptr && use_nax_ == o->use_nax_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    mlx::core::array a = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array b = ensure_row_contiguous(inputs[1], enc);
    mlx::core::array& out = outputs[0];
    allocate_output(out);

    const size_t n = out.size();
    if (n == 0) {
      return;
    }
    if (n > static_cast<size_t>(UINT32_MAX)) {
      throw std::invalid_argument("[RumlxSmokeAdd] tensor size exceeds uint32_t");
    }

    const std::string lib_name = use_nax_ ? "rumlx_mlx_nax" : "rumlx_mlx_base";
    const std::string kernel_name =
        use_nax_ ? "rumlx_smoke_add_nax_f32" : "rumlx_smoke_add_f32";
    auto* kernel = get_kernel(lib_name, kernel_name);

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(a, 0);
    enc.set_input_array(b, 1);
    enc.set_output_array(out, 2);
    const uint32_t n_u32 = static_cast<uint32_t>(n);
    enc.set_bytes(n_u32, 3);

    const NS::UInteger max_tg = kernel->maxTotalThreadsPerThreadgroup();
    const NS::UInteger tg =
        std::min<NS::UInteger>(std::min<NS::UInteger>(max_tg, 256), n);
    enc.dispatch_threads(MTL::Size(n, 1, 1), MTL::Size(tg, 1, 1));
  }

 private:
  bool use_nax_;
};

// ============================================================================
// 1. Metal 3.2 `msg` Verify QMM Primitive
// ============================================================================

class RumlxVerifyMsgPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxVerifyMsgPrimitive(mlx::core::Stream stream, int group_size, int bits)
      : RumlxMetalPrimitive(stream), group_size_(group_size), bits_(bits) {}

  const char* name() const override {
    return "RumlxVerifyMsg";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto sh = inputs[0].shape();
    sh.back() = inputs[1].shape(0);
    return {std::move(sh)};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxVerifyMsgPrimitive*>(&other);
    return o != nullptr && group_size_ == o->group_size_ && bits_ == o->bits_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    if (!is_valid_nax_bits(bits_)) {
      throw std::invalid_argument("[RumlxVerifyMsg] bits must be in {4, 5, 6, 8}");
    }
    int M = 0, N = 0, K = 0;
    validate_affine_qmm_inputs(
        inputs[0], inputs[1], inputs[2], inputs[3], group_size_, bits_,
        "[RumlxVerifyMsg]", &M, &N, &K);
    if ((K % 8) != 0 || M > 16) {
      throw std::invalid_argument("[RumlxVerifyMsg] requires K % 8 == 0 and M <= 16");
    }

    auto& enc = command_encoder();
    auto x = ensure_row_contiguous(inputs[0], enc);
    auto w = ensure_row_contiguous(inputs[1], enc);
    auto s = ensure_row_contiguous(inputs[2], enc);
    auto b = ensure_row_contiguous(inputs[3], enc);
    auto& out = outputs[0];
    allocate_output(out);

    if (M == 0 || N == 0) {
      return;
    }
    const int gs_shift = gs_to_shift(group_size_);
    const int n_tgs = (N + 31) / 32;

    // 8-row tile loop: 1 launch for M in 1..=8, 2 zero-copy tiles for M in 9..=16.
    for (int row_off = 0; row_off < M; row_off += 8) {
      const int m_chunk = std::min(8, M - row_off);
      const int m_max = (m_chunk <= 4) ? 4 : 8;

      std::ostringstream kname;
      kname << "rumlx_vk_msg_" << metal_dtype_tag(x.dtype()) << "_q" << bits_
            << "_m" << m_max;
      auto* kernel = get_kernel("rumlx_mlx_base", kname.str());

      const int64_t x_off = static_cast<int64_t>(row_off) * static_cast<int64_t>(K) *
          static_cast<int64_t>(x.itemsize());
      const int64_t y_off = static_cast<int64_t>(row_off) * static_cast<int64_t>(N) *
          static_cast<int64_t>(out.itemsize());

      enc.set_compute_pipeline_state(kernel);
      enc.set_input_array(x, 0, x_off);
      enc.set_input_array(w, 1);
      enc.set_input_array(s, 2);
      enc.set_input_array(b, 3);
      enc.set_output_array(out, 4, y_off);
      enc.set_bytes(m_chunk, 5);
      enc.set_bytes(N, 6);
      enc.set_bytes(K, 7);
      enc.set_bytes(gs_shift, 8);

      enc.dispatch_threadgroups(MTL::Size(n_tgs, 1, 1), MTL::Size(256, 1, 1));
    }
  }

 private:
  int group_size_;
  int bits_;
};

// ============================================================================
// 2. Metal 3.2 `sg8` Register `128+q` Verify QMM Primitive
// ============================================================================

class RumlxVerifySg8Primitive final : public RumlxMetalPrimitive {
 public:
  RumlxVerifySg8Primitive(mlx::core::Stream stream, int group_size, int bits)
      : RumlxMetalPrimitive(stream), group_size_(group_size), bits_(bits) {}

  const char* name() const override {
    return "RumlxVerifySg8";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto sh = inputs[0].shape();
    sh.back() = inputs[1].shape(0);
    return {std::move(sh)};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxVerifySg8Primitive*>(&other);
    return o != nullptr && group_size_ == o->group_size_ && bits_ == o->bits_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    if (!is_valid_sg8_bits(bits_)) {
      throw std::invalid_argument("[RumlxVerifySg8] bits must be in {2, 3, 4, 5, 6, 8}");
    }
    int M = 0, N = 0, K = 0;
    validate_affine_qmm_inputs(
        inputs[0], inputs[1], inputs[2], inputs[3], group_size_, bits_,
        "[RumlxVerifySg8]", &M, &N, &K);
    if (M > 16) {
      throw std::invalid_argument("[RumlxVerifySg8] requires M <= 16");
    }

    auto& enc = command_encoder();
    auto x = ensure_row_contiguous(inputs[0], enc);
    auto w = ensure_row_contiguous(inputs[1], enc);
    auto s = ensure_row_contiguous(inputs[2], enc);
    auto b = ensure_row_contiguous(inputs[3], enc);
    auto& out = outputs[0];
    allocate_output(out);

    if (M == 0 || N == 0) {
      return;
    }

    const int nsg = (N >= 65536) ? 4 : 8;
    const int ct = (N >= 65536) ? 4 : 1;

    std::ostringstream kname;
    kname << "rumlx_vk_sg8_" << metal_dtype_tag(x.dtype()) << "_q" << bits_
          << "_nsg" << nsg << "_ct" << ct;
    auto* kernel = get_kernel("rumlx_mlx_base", kname.str());
    const int tiles = (N + 8 * ct - 1) / (8 * ct);

    for (int row_off = 0; row_off < M; row_off += 8) {
      const int m_chunk = std::min(8, M - row_off);
      const int64_t x_off = static_cast<int64_t>(row_off) * static_cast<int64_t>(K) *
          static_cast<int64_t>(x.itemsize());
      const int64_t y_off = static_cast<int64_t>(row_off) * static_cast<int64_t>(N) *
          static_cast<int64_t>(out.itemsize());

      enc.set_compute_pipeline_state(kernel);
      enc.set_input_array(x, 0, x_off);
      enc.set_input_array(w, 1);
      enc.set_input_array(s, 2);
      enc.set_input_array(b, 3);
      enc.set_output_array(out, 4, y_off);
      enc.set_bytes(m_chunk, 5);
      enc.set_bytes(N, 6);
      enc.set_bytes(K, 7);
      enc.set_bytes(group_size_, 8);

      enc.dispatch_threadgroups(
          MTL::Size(1, tiles, 1), MTL::Size(32 * nsg, 1, 1));
    }
  }

 private:
  int group_size_;
  int bits_;
};

// ============================================================================
// 3. Metal 3.2 `vk_swiglu_sg8` Fused SwiGLU Primitive
// ============================================================================

class RumlxVerifySwigluSg8Primitive final : public RumlxMetalPrimitive {
 public:
  RumlxVerifySwigluSg8Primitive(mlx::core::Stream stream, int group_size, int bits)
      : RumlxMetalPrimitive(stream), group_size_(group_size), bits_(bits) {}

  const char* name() const override {
    return "RumlxVerifySwigluSg8";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto sh = inputs[0].shape();
    sh.back() = inputs[1].shape(0);
    return {std::move(sh)};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxVerifySwigluSg8Primitive*>(&other);
    return o != nullptr && group_size_ == o->group_size_ && bits_ == o->bits_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    if (!is_valid_sg8_bits(bits_)) {
      throw std::invalid_argument("[RumlxVerifySwigluSg8] bits must be in {2, 3, 4, 5, 6, 8}");
    }
    int M = 0, N = 0, K = 0, Nu = 0;
    validate_affine_qmm_inputs(
        inputs[0], inputs[1], inputs[2], inputs[3], group_size_, bits_,
        "[RumlxVerifySwigluSg8]", &M, &N, &K);
    validate_affine_qmm_inputs(
        inputs[0], inputs[4], inputs[5], inputs[6], group_size_, bits_,
        "[RumlxVerifySwigluSg8]", nullptr, &Nu, nullptr);
    if (Nu != N || M > 16) {
      throw std::invalid_argument("[RumlxVerifySwigluSg8] gate/up N mismatch or M > 16");
    }

    auto& enc = command_encoder();
    auto x = ensure_row_contiguous(inputs[0], enc);
    auto wg = ensure_row_contiguous(inputs[1], enc);
    auto sg = ensure_row_contiguous(inputs[2], enc);
    auto bg = ensure_row_contiguous(inputs[3], enc);
    auto wu = ensure_row_contiguous(inputs[4], enc);
    auto su = ensure_row_contiguous(inputs[5], enc);
    auto bu = ensure_row_contiguous(inputs[6], enc);
    auto& out = outputs[0];
    allocate_output(out);

    if (M == 0 || N == 0) {
      return;
    }

    std::ostringstream kname;
    kname << "rumlx_vk_swiglu_sg8_" << metal_dtype_tag(x.dtype()) << "_q" << bits_;
    auto* kernel = get_kernel("rumlx_mlx_base", kname.str());
    const int tiles = (N + 7) / 8;

    for (int row_off = 0; row_off < M; row_off += 8) {
      const int m_chunk = std::min(8, M - row_off);
      const int64_t x_off = static_cast<int64_t>(row_off) * static_cast<int64_t>(K) *
          static_cast<int64_t>(x.itemsize());
      const int64_t y_off = static_cast<int64_t>(row_off) * static_cast<int64_t>(N) *
          static_cast<int64_t>(out.itemsize());

      enc.set_compute_pipeline_state(kernel);
      enc.set_input_array(x, 0, x_off);
      enc.set_input_array(wg, 1);
      enc.set_input_array(sg, 2);
      enc.set_input_array(bg, 3);
      enc.set_input_array(wu, 4);
      enc.set_input_array(su, 5);
      enc.set_input_array(bu, 6);
      enc.set_output_array(out, 7, y_off);
      enc.set_bytes(m_chunk, 8);
      enc.set_bytes(N, 9);
      enc.set_bytes(K, 10);
      enc.set_bytes(group_size_, 11);

      enc.dispatch_threadgroups(MTL::Size(1, tiles, 1), MTL::Size(256, 1, 1));
    }
  }

 private:
  int group_size_;
  int bits_;
};

// ============================================================================
// 4. Metal 3.2 `vk_group_sg8` Grouped Multi-Projection Primitive (2..=4 outputs)
// ============================================================================

class RumlxVerifyGroupSg8Primitive final : public RumlxMetalPrimitive {
 public:
  RumlxVerifyGroupSg8Primitive(
      mlx::core::Stream stream,
      int count,
      std::vector<int> bits,
      int group_size)
      : RumlxMetalPrimitive(stream),
        count_(count),
        bits_(std::move(bits)),
        group_size_(group_size) {}

  const char* name() const override {
    return "RumlxVerifyGroupSg8";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    std::vector<mlx::core::Shape> shapes;
    shapes.reserve(count_);
    for (int i = 0; i < count_; ++i) {
      auto sh = inputs[0].shape();
      sh.back() = inputs[1 + 3 * i].shape(0);
      shapes.push_back(std::move(sh));
    }
    return shapes;
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxVerifyGroupSg8Primitive*>(&other);
    return o != nullptr && count_ == o->count_ && group_size_ == o->group_size_ &&
        bits_ == o->bits_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    int M = 0, K = 0;
    for (int i = 0; i < count_; ++i) {
      if (!is_valid_sg8_bits(bits_[i])) {
        throw std::invalid_argument("[RumlxVerifyGroupSg8] bits must be in {2, 3, 4, 5, 6, 8}");
      }
      validate_affine_qmm_inputs(
          inputs[0], inputs[1 + 3 * i], inputs[2 + 3 * i], inputs[3 + 3 * i],
          group_size_, bits_[i], "[RumlxVerifyGroupSg8]", &M, nullptr, &K);
    }
    if (M > 16) {
      throw std::invalid_argument("[RumlxVerifyGroupSg8] requires M <= 16");
    }

    auto& enc = command_encoder();
    auto x = ensure_row_contiguous(inputs[0], enc);
    std::vector<mlx::core::array> ws, ss, bs;
    ws.reserve(count_);
    ss.reserve(count_);
    bs.reserve(count_);
    for (int i = 0; i < count_; ++i) {
      ws.push_back(ensure_row_contiguous(inputs[1 + 3 * i], enc));
      ss.push_back(ensure_row_contiguous(inputs[2 + 3 * i], enc));
      bs.push_back(ensure_row_contiguous(inputs[3 + 3 * i], enc));
      allocate_output(outputs[i]);
    }

    if (M == 0) {
      return;
    }

    GroupSg8ParamsHost params{};
    params.K = K;
    params.GS = group_size_;
    params.count = count_;
    int total_tiles = 0;
    for (int i = 0; i < 4; ++i) {
      if (i < count_) {
        const int ni = ws[i].shape(0);
        total_tiles += (ni + 7) / 8;
        params.tile_end[i] = total_tiles;
        params.n_out[i] = ni;
        params.bits[i] = bits_[i];
      } else {
        params.tile_end[i] = total_tiles;
        params.n_out[i] = 0;
        params.bits[i] = 4;
      }
    }
    if (total_tiles == 0) {
      return;
    }

    std::string kname =
        std::string("rumlx_vk_group_sg8_") + metal_dtype_tag(x.dtype());
    auto* kernel = get_kernel("rumlx_mlx_base", kname);

    for (int row_off = 0; row_off < M; row_off += 8) {
      params.M = std::min(8, M - row_off);
      const int64_t x_off = static_cast<int64_t>(row_off) * static_cast<int64_t>(K) *
          static_cast<int64_t>(x.itemsize());

      enc.set_compute_pipeline_state(kernel);
      enc.set_input_array(x, 0, x_off);
      for (int i = 0; i < 4; ++i) {
        const int src = (i < count_) ? i : 0;
        enc.set_input_array(ws[src], 1 + 3 * i);
        enc.set_input_array(ss[src], 2 + 3 * i);
        enc.set_input_array(bs[src], 3 + 3 * i);
      }
      for (int i = 0; i < 4; ++i) {
        if (i < count_) {
          const int64_t y_off = static_cast<int64_t>(row_off) *
              static_cast<int64_t>(params.n_out[i]) *
              static_cast<int64_t>(outputs[i].itemsize());
          enc.set_output_array(outputs[i], 13 + i, y_off);
        } else {
          // Unwritten slot: bind read-only `x` to avoid aliasing live output buffers.
          enc.set_input_array(x, 13 + i);
        }
      }
      enc.set_bytes(params, 17);
      enc.dispatch_threadgroups(MTL::Size(1, total_tiles, 1), MTL::Size(256, 1, 1));
    }
  }

 private:
  int count_;
  std::vector<int> bits_;
  int group_size_;
};

// ============================================================================
// 5. Metal 3.2 `row_exact_qmv` Primitive (1..=4 outputs, bit-exact M=1 qmv)
// ============================================================================

class RumlxRowExactQmvPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxRowExactQmvPrimitive(
      mlx::core::Stream stream,
      int count,
      int group_size,
      int bits,
      bool fast_layout)
      : RumlxMetalPrimitive(stream),
        count_(count),
        group_size_(group_size),
        bits_(bits),
        fast_layout_(fast_layout) {}

  const char* name() const override {
    return "RumlxRowExactQmv";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    std::vector<mlx::core::Shape> shapes;
    shapes.reserve(count_);
    for (int i = 0; i < count_; ++i) {
      auto sh = inputs[0].shape();
      sh.back() = inputs[1 + 3 * i].shape(0);
      shapes.push_back(std::move(sh));
    }
    return shapes;
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxRowExactQmvPrimitive*>(&other);
    return o != nullptr && count_ == o->count_ && group_size_ == o->group_size_ &&
        bits_ == o->bits_ && fast_layout_ == o->fast_layout_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    if (!is_valid_sg8_bits(bits_)) {
      throw std::invalid_argument("[RumlxRowExactQmv] bits must be in {2, 3, 4, 5, 6, 8}");
    }
    int M = 0, K = 0;
    for (int i = 0; i < count_; ++i) {
      validate_affine_qmm_inputs(
          inputs[0], inputs[1 + 3 * i], inputs[2 + 3 * i], inputs[3 + 3 * i],
          group_size_, bits_, "[RumlxRowExactQmv]", &M, nullptr, &K);
    }
    if ((K % 8) != 0) {
      throw std::invalid_argument("[RumlxRowExactQmv] K must be a multiple of 8");
    }

    auto& enc = command_encoder();
    auto x = ensure_row_contiguous(inputs[0], enc);
    std::vector<mlx::core::array> ws, ss, bs;
    ws.reserve(count_);
    ss.reserve(count_);
    bs.reserve(count_);
    for (int i = 0; i < count_; ++i) {
      ws.push_back(ensure_row_contiguous(inputs[1 + 3 * i], enc));
      ss.push_back(ensure_row_contiguous(inputs[2 + 3 * i], enc));
      bs.push_back(ensure_row_contiguous(inputs[3 + 3 * i], enc));
      allocate_output(outputs[i]);
    }

    if (M == 0) {
      return;
    }

    RowExactParamsHost params{};
    params.M = M;
    params.K = K;
    params.GS = group_size_;
    params.count = count_;
    int total_tiles = 0;
    for (int i = 0; i < 4; ++i) {
      if (i < count_) {
        const int ni = ws[i].shape(0);
        total_tiles += (ni + 7) / 8;
        params.tile_end[i] = total_tiles;
        params.n_out[i] = ni;
      } else {
        params.tile_end[i] = total_tiles;
        params.n_out[i] = 0;
      }
    }
    if (total_tiles == 0) {
      return;
    }

    const int pf = (bits_ == 3 || bits_ == 5) ? 8 : (bits_ == 6 ? 4 : (32 / bits_));
    const int ppt = (fast_layout_ && bits_ > 2) ? 2 : 1;
    const int vpt = pf * ppt;
    int rows_per_tg = 1;
    if (total_tiles >= 64 && M >= 2) {
      if (M >= 5 && bits_ == 8 && fast_layout_) {
        rows_per_tg = 8;
      } else if (M >= 3 && vpt <= 8) {
        rows_per_tg = 4;
      } else {
        rows_per_tg = 2;
      }
    }
    const int row_groups = (M + rows_per_tg - 1) / rows_per_tg;
    const int n_sg = (rows_per_tg == 8) ? 4 : 2;

    std::ostringstream kname;
    kname << "rumlx_row_exact_qmv_" << metal_dtype_tag(x.dtype()) << "_q"
          << bits_ << "_f" << (fast_layout_ ? 1 : 0) << "_r" << rows_per_tg;
    auto* kernel = get_kernel("rumlx_mlx_base", kname.str());

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    for (int i = 0; i < 4; ++i) {
      const int src = (i < count_) ? i : 0;
      enc.set_input_array(ws[src], 1 + 3 * i);
      enc.set_input_array(ss[src], 2 + 3 * i);
      enc.set_input_array(bs[src], 3 + 3 * i);
    }
    for (int i = 0; i < 4; ++i) {
      if (i < count_) {
        enc.set_output_array(outputs[i], 13 + i);
      } else {
        enc.set_input_array(x, 13 + i);
      }
    }
    enc.set_bytes(params, 17);
    enc.dispatch_threadgroups(MTL::Size(1, row_groups, total_tiles), MTL::Size(32, n_sg, 1));
  }

 private:
  int count_;
  int group_size_;
  int bits_;
  bool fast_layout_;
};

// ============================================================================
// 6. Metal 3.2 Stage-A INT8 Activation Quantizer (`oq_a8_quantize`)
// ============================================================================

class RumlxOqA8QuantizePrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxOqA8QuantizePrimitive(
      mlx::core::Stream stream,
      int act_mode,
      bool v8_permute)
      : RumlxMetalPrimitive(stream),
        act_mode_(act_mode),
        v8_permute_(v8_permute) {}

  const char* name() const override {
    return "RumlxOqA8Quantize";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const auto& x = inputs[0];
    const int K = x.shape(-1);
    const int M = static_cast<int>(x.size() / static_cast<size_t>(K));
    const int groups = K / 64;
    mlx::core::Shape qa_sh = x.shape();
    mlx::core::Shape sa_sh = (act_mode_ == 0)
        ? mlx::core::Shape{M}
        : mlx::core::Shape{groups, M};
    mlx::core::Shape ra_sh = mlx::core::Shape{groups, M};
    return {std::move(qa_sh), std::move(sa_sh), std::move(ra_sh)};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxOqA8QuantizePrimitive*>(&other);
    return o != nullptr && act_mode_ == o->act_mode_ &&
        v8_permute_ == o->v8_permute_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    if (inputs[0].ndim() < 1) {
      throw std::invalid_argument("[RumlxOqA8Quantize] x must have ndim >= 1 (0-D forbidden)");
    }
    if (act_mode_ != 0 && act_mode_ != 1) {
      throw std::invalid_argument("[RumlxOqA8Quantize] act_mode must be 0 or 1");
    }
    const int K = inputs[0].shape(-1);
    if (K <= 0 || (K % 64) != 0) {
      throw std::invalid_argument(
          "[RumlxOqA8Quantize] K must be a positive multiple of 64");
    }

    auto& enc = command_encoder();
    auto x = ensure_row_contiguous(inputs[0], enc);
    auto& qa = outputs[0];
    auto& sa = outputs[1];
    auto& ra = outputs[2];
    allocate_output(qa);
    allocate_output(sa);
    allocate_output(ra);

    const int M = static_cast<int>(x.size() / static_cast<size_t>(K));
    if (M == 0) {
      return;
    }

    std::ostringstream kname;
    kname << "rumlx_oq_a8_quantize_" << metal_dtype_tag(x.dtype()) << "_am"
          << act_mode_ << "_v8_" << (v8_permute_ ? 1 : 0);
    auto* kernel = get_kernel("rumlx_mlx_base", kname.str());

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_output_array(qa, 1);
    enc.set_output_array(sa, 2);
    enc.set_output_array(ra, 3);
    enc.set_bytes(M, 4);
    enc.set_bytes(K, 5);
    enc.dispatch_threadgroups(MTL::Size(M, 1, 1), MTL::Size(256, 1, 1));
  }

 private:
  int act_mode_;
  bool v8_permute_;
};

// ============================================================================
// 7. Metal 4.0 NAX JIT `nax_skinny_qmm` Primitive
// ============================================================================

class RumlxNaxSkinnyQmmPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxNaxSkinnyQmmPrimitive(mlx::core::Stream stream, int group_size, int bits)
      : RumlxMetalPrimitive(stream), group_size_(group_size), bits_(bits) {}

  const char* name() const override {
    return "RumlxNaxSkinnyQmm";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto sh = inputs[0].shape();
    sh.back() = inputs[1].shape(0);
    return {std::move(sh)};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxNaxSkinnyQmmPrimitive*>(&other);
    return o != nullptr && group_size_ == o->group_size_ && bits_ == o->bits_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    int M = 0, N = 0, K = 0;
    validate_nax_skinny_inputs(
        inputs[0], inputs[1], inputs[2], inputs[3], group_size_, bits_,
        "[RumlxNaxSkinnyQmm]", &M, &N, &K);

    auto& enc = command_encoder();
    auto x = ensure_row_contiguous(inputs[0], enc);
    auto w = ensure_row_contiguous(inputs[1], enc);
    auto sc = ensure_row_contiguous(inputs[2], enc);
    auto bi = ensure_row_contiguous(inputs[3], enc);
    auto& out = outputs[0];
    allocate_output(out);

    if (M == 0 || N == 0) {
      return;
    }

    const int rf = (M + 15) / 16;
    const int s_split = (N >= 65536) ? 4 : ((N <= 4096) ? 8 : 4);

    std::ostringstream defs;
    defs << "#define RUMLX_T " << metal_dtype_cpp(x.dtype()) << "\n"
         << "#define RUMLX_BITS " << bits_ << "\n"
         << "#define RUMLX_GS " << group_size_ << "\n"
         << "#define RUMLX_RF " << rf << "\n"
         << "#define RUMLX_S " << s_split << "\n";

    auto& d = metal_device();
    auto* kernel = get_nax_jit_kernel(
        d.mtl_device(), g_nax_skinny_src, defs.str(), "rumlx_nax_skinny_qmm");

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_input_array(w, 1);
    enc.set_input_array(sc, 2);
    enc.set_input_array(bi, 3);
    enc.set_output_array(out, 4);
    enc.set_bytes(M, 5);
    enc.set_bytes(N, 6);
    enc.set_bytes(K, 7);

    enc.dispatch_threadgroups(
        MTL::Size((N + 31) / 32, 1, 1), MTL::Size(32 * s_split, 1, 1));
  }

 private:
  int group_size_;
  int bits_;
};

// ============================================================================
// 8. Metal 4.0 NAX JIT `oq_a8_nax` INT8-Activation Prefill GEMM Primitive
// ============================================================================

class RumlxOqA8NaxQmmPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxOqA8NaxQmmPrimitive(mlx::core::Stream stream, int bits, int act_mode)
      : RumlxMetalPrimitive(stream), bits_(bits), act_mode_(act_mode) {}

  const char* name() const override {
    return "RumlxOqA8NaxQmm";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto sh = inputs[0].shape();
    sh.back() = inputs[3].shape(0);
    return {std::move(sh)};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxOqA8NaxQmmPrimitive*>(&other);
    return o != nullptr && bits_ == o->bits_ && act_mode_ == o->act_mode_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    int M = 0, N = 0, K = 0;
    validate_oq_a8_nax_inputs(
        inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5],
        bits_, act_mode_, "[RumlxOqA8NaxQmm]", &M, &N, &K);

    auto& enc = command_encoder();
    auto qa = ensure_row_contiguous(inputs[0], enc);
    auto sa = ensure_row_contiguous(inputs[1], enc);
    auto ra = ensure_row_contiguous(inputs[2], enc);
    auto w = ensure_row_contiguous(inputs[3], enc);
    auto scales = ensure_row_contiguous(inputs[4], enc);
    auto biases = ensure_row_contiguous(inputs[5], enc);
    auto& out = outputs[0];
    allocate_output(out);

    if (M == 0 || N == 0) {
      return;
    }

    int bm = 64, bn = 64, wm = 2, wn = 2;
    if (bits_ == 8) {
      if (M <= 1024) {
        bm = 64; bn = 64; wm = 2; wn = 2;
      } else {
        bm = 32; bn = 64; wm = 1; wn = 2;
      }
    } else if (bits_ == 4) {
      bm = 32; bn = 64; wm = 1; wn = 2;
    } else {
      bm = 64; bn = 64; wm = 2; wn = 2;
    }

    std::ostringstream defs;
    defs << "#define RUMLX_T " << metal_dtype_cpp(out.dtype()) << "\n"
         << "#define RUMLX_BITS " << bits_ << "\n"
         << "#define RUMLX_ACT_MODE " << act_mode_ << "\n"
         << "#define RUMLX_WM " << wm << "\n"
         << "#define RUMLX_WN " << wn << "\n";

    auto& d = metal_device();
    auto* kernel = get_nax_jit_kernel(
        d.mtl_device(), g_oq_a8_src, defs.str(), "rumlx_oq_a8_qmm_t_nax");

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(qa, 0);
    enc.set_input_array(sa, 1);
    enc.set_input_array(ra, 2);
    enc.set_input_array(w, 3);
    enc.set_input_array(scales, 4);
    enc.set_input_array(biases, 5);
    enc.set_output_array(out, 6);
    enc.set_bytes(K, 7);
    enc.set_bytes(N, 8);
    enc.set_bytes(M, 9);

    enc.dispatch_threadgroups(
        MTL::Size(N / bn, (M + bm - 1) / bm, 1), MTL::Size(32, wm, wn));
  }

 private:
  int bits_;
  int act_mode_;
};

// ============================================================================
// 9. Metal 4.0 NAX JIT `m5_gather_qmm_nax` Primitive (1-expert view binding!)
// ============================================================================

class RumlxM5GatherQmmNaxPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxM5GatherQmmNaxPrimitive(
      mlx::core::Stream stream,
      int num_experts,
      int n_out,
      int k_in,
      int group_size,
      int bits,
      int epi,
      bool use_row_map)
      : RumlxMetalPrimitive(stream),
        num_experts_(num_experts),
        n_out_(n_out),
        k_in_(k_in),
        group_size_(group_size),
        bits_(bits),
        epi_(epi),
        use_row_map_(use_row_map) {}

  const char* name() const override {
    return "RumlxM5GatherQmmNax";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int m_sorted = inputs[4].shape(0);
    const int out_cols = (epi_ != 0) ? (n_out_ / 2) : n_out_;
    return {mlx::core::Shape{m_sorted, 1, out_cols}};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxM5GatherQmmNaxPrimitive*>(&other);
    return o != nullptr && num_experts_ == o->num_experts_ &&
        n_out_ == o->n_out_ && k_in_ == o->k_in_ &&
        group_size_ == o->group_size_ && bits_ == o->bits_ &&
        epi_ == o->epi_ && use_row_map_ == o->use_row_map_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    validate_m5_gather_qmm_inputs(
        inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5],
        num_experts_, n_out_, k_in_, group_size_, bits_, epi_,
        "[RumlxM5GatherQmmNax]");

    auto& enc = command_encoder();
    auto x = ensure_row_contiguous(inputs[0], enc);
    // CRITICAL 50 MiB Flush Guard: `w_view`, `s_view`, `b_view` are zero-copy
    // 1-expert views (`data_size()` shrunk by 1/E, >= 8 elements) sharing the
    // full backing buffer at offset 0. Never copy them!
    const auto& w_view = inputs[1];
    const auto& s_view = inputs[2];
    const auto& b_view = inputs[3];
    if (!w_view.flags().row_contiguous || !s_view.flags().row_contiguous ||
        !b_view.flags().row_contiguous) {
      throw std::invalid_argument(
          "[RumlxM5GatherQmmNax] expert weight/scale/bias views must be row-contiguous");
    }
    const size_t w_all_bytes = static_cast<size_t>(num_experts_) *
        static_cast<size_t>(n_out_) *
        ((static_cast<size_t>(k_in_) * static_cast<size_t>(bits_)) / 8u);
    const size_t s_all_bytes = static_cast<size_t>(num_experts_) *
        static_cast<size_t>(n_out_) *
        static_cast<size_t>(k_in_ / group_size_) *
        s_view.itemsize();
    const size_t b_all_bytes = static_cast<size_t>(num_experts_) *
        static_cast<size_t>(n_out_) *
        static_cast<size_t>(k_in_ / group_size_) *
        b_view.itemsize();
    auto check_backing = [](const mlx::core::array& arr, size_t need, const char* tag) {
      if (arr.offset() < 0) {
        throw std::invalid_argument(
            std::string("[RumlxM5GatherQmmNax] negative buffer offset for ") + tag);
      }
      const size_t off = static_cast<size_t>(arr.offset());
      const size_t bsz = arr.buffer_size();
      if (off > bsz || (bsz - off) < need) {
        throw std::invalid_argument(
            std::string("[RumlxM5GatherQmmNax] 1-expert view backing buffer too small for ") + tag);
      }
    };
    check_backing(w_view, w_all_bytes, "w_view");
    check_backing(s_view, s_all_bytes, "scales_view");
    check_backing(b_view, b_all_bytes, "biases_view");

    auto indices = ensure_row_contiguous(inputs[4], enc);
    auto rmap = ensure_row_contiguous(inputs[5], enc);
    auto& out = outputs[0];
    allocate_output(out);

    const int m_sorted = indices.shape(0);
    if (m_sorted == 0) {
      return;
    }

    int sched = 0, bm = 64, bk = 64, gx = 0, pad = 0;
    if (k_in_ % 64 == 0 && n_out_ % 64 == 0) {
      const double per_expert =
          static_cast<double>(m_sorted) / static_cast<double>(std::max(1, num_experts_));
      if (per_expert < 36.0 || (k_in_ < 1024 && per_expert < 120.0)) {
        sched = 1; bm = 64; bk = 64; gx = 0; pad = 0;
      } else if (k_in_ < 1024) {
        sched = 0; bm = 96; bk = 128; gx = 32; pad = 0;
      } else if (per_expert < 48.0) {
        sched = 1; bm = 64; bk = 64; gx = 32; pad = 0;
      } else if (per_expert < 96.0) {
        sched = 1; bm = 96; bk = 64; gx = 32; pad = 0;
      } else {
        sched = 0; bm = 128; bk = 128; gx = 32; pad = 8192;
      }
    }

    const int align_n = (n_out_ % 64 == 0) ? 1 : 0;
    const int align_k = (k_in_ % bk == 0) ? 1 : 0;
    const uint32_t max_tiles = static_cast<uint32_t>(
        (m_sorted + bm - 1) / bm + std::min(num_experts_, m_sorted));

    std::ostringstream defs;
    defs << "#define RUMLX_T " << metal_dtype_cpp(x.dtype()) << "\n"
         << "#define RUMLX_BITS " << bits_ << "\n"
         << "#define RUMLX_GS " << group_size_ << "\n"
         << "#define RUMLX_BM " << bm << "\n"
         << "#define RUMLX_BK " << bk << "\n"
         << "#define RUMLX_SCHED " << sched << "\n"
         << "#define RUMLX_ALIGN_N " << align_n << "\n"
         << "#define RUMLX_ALIGN_K " << align_k << "\n"
         << "#define RUMLX_EPI " << epi_ << "\n"
         << "#define RUMLX_MAP " << (use_row_map_ ? 1 : 0) << "\n"
         << "#define RUMLX_GX " << gx << "\n"
         << "#define RUMLX_PAD " << pad << "\n";
    const std::string defs_str = defs.str();

    auto& d = metal_device();
    auto* scan_kernel = get_nax_jit_kernel(
        d.mtl_device(), g_m5_gather_src, defs_str, "rumlx_gqmm_tile_scan");
    auto* mm_kernel = get_nax_jit_kernel(
        d.mtl_device(), g_m5_gather_src, defs_str, "rumlx_m5_gather_qmm_nax");

    // Temporary GPU buffers for single-expert tile descriptors and tile count.
    mlx::core::array tiles(
        mlx::core::Shape{static_cast<int>(max_tiles * 4)},
        mlx::core::uint32,
        nullptr,
        {});
    tiles.set_data(mlx::core::allocator::malloc(tiles.nbytes()));
    enc.add_temporary(tiles);

    mlx::core::array tile_count(
        mlx::core::Shape{1}, mlx::core::uint32, nullptr, {});
    tile_count.set_data(mlx::core::allocator::malloc(tile_count.nbytes()));
    enc.add_temporary(tile_count);

    // Pass 1: 1-threadgroup tile scan
    enc.set_compute_pipeline_state(scan_kernel);
    enc.set_input_array(indices, 0);
    enc.set_output_array(tiles, 1);
    enc.set_output_array(tile_count, 2);
    enc.set_bytes(m_sorted, 3);
    enc.set_bytes(num_experts_, 4);
    enc.set_bytes(max_tiles, 5);
    enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));

    // Pass 2: Segmented / double-buffered single-expert NAX gather QMM
    enc.set_compute_pipeline_state(mm_kernel);
    enc.set_input_array(x, 0);
    enc.set_input_array(w_view, 1);
    enc.set_input_array(s_view, 2);
    enc.set_input_array(b_view, 3);
    enc.set_input_array(tiles, 4);
    enc.set_input_array(tile_count, 5);
    enc.set_input_array(rmap, 6);
    enc.set_output_array(out, 7);
    enc.set_bytes(n_out_, 8);
    enc.set_bytes(k_in_, 9);

    const uint32_t n_cols = static_cast<uint32_t>((n_out_ + 63) / 64);
    const uint32_t tg_x = (gx > 0) ? static_cast<uint32_t>(gx) : n_cols;
    const uint32_t tg_y = (gx > 0)
        ? (((max_tiles + static_cast<uint32_t>(gx) - 1u) / static_cast<uint32_t>(gx)) * n_cols)
        : max_tiles;
    enc.dispatch_threadgroups(
        MTL::Size(tg_x, tg_y, 1), MTL::Size(32, 2, bm / 32));
  }

 private:
  int num_experts_;
  int n_out_;
  int k_in_;
  int group_size_;
  int bits_;
  int epi_;
  bool use_row_map_;
};

} // namespace rumlx

// ============================================================================
// Extern "C" ABI Entry Points
// ============================================================================

extern "C" int rumlx_primitives_set_metallib_dirs(
    const char* base_dir,
    const char* nax_dir) {
  if (base_dir == nullptr || base_dir[0] == '\0') {
    mlx_error("rumlx_primitives_set_metallib_dirs: base_dir must be non-empty");
    return 1;
  }
  try {
    std::lock_guard<std::mutex> lock(rumlx::g_metallib_dirs_mtx);
    rumlx::g_base_metallib_dir = std::string(base_dir);
    rumlx::g_nax_metallib_dir =
        (nax_dir != nullptr && nax_dir[0] != '\0') ? std::string(nax_dir) : "";
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_primitives_set_metallib_dirs: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_primitives_preload_library(const char* lib_name) {
  if (lib_name == nullptr || lib_name[0] == '\0') {
    mlx_error("rumlx_primitives_preload_library: lib_name must be non-empty");
    return 1;
  }
  try {
    const std::string name(lib_name);
    const std::string cache_dir = rumlx::resolve_metallib_dir(name);
    auto& d = mlx::core::metal::device(mlx::core::Device::gpu);
    auto* lib = d.get_library(name, cache_dir);
    if (lib == nullptr) {
      mlx_error("rumlx_primitives_preload_library: get_library returned null");
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_primitives_preload_library: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_primitives_set_nax_jit_sources(
    const char* nax_skinny_src,
    size_t nax_skinny_len,
    const char* m5_gather_src,
    size_t m5_gather_len,
    const char* oq_a8_src,
    size_t oq_a8_len) {
  if (!nax_skinny_src || nax_skinny_len == 0 || !m5_gather_src ||
      m5_gather_len == 0 || !oq_a8_src || oq_a8_len == 0) {
    mlx_error("rumlx_primitives_set_nax_jit_sources: sources must be non-empty");
    return 1;
  }
  try {
    std::lock_guard<std::mutex> lock(rumlx::g_nax_jit_mtx);
    rumlx::g_nax_skinny_src.assign(nax_skinny_src, nax_skinny_len);
    rumlx::g_m5_gather_src.assign(m5_gather_src, m5_gather_len);
    rumlx::g_oq_a8_src.assign(oq_a8_src, oq_a8_len);
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_primitives_set_nax_jit_sources: unknown C++ exception");
    return 1;
  }
}

extern "C" uint32_t rumlx_primitives_probe_nax_fragment_layout(void) {
  try {
    auto& d = mlx::core::metal::device(mlx::core::Device::gpu);
    std::lock_guard<std::mutex> lock(rumlx::g_nax_jit_mtx);
    return rumlx::probe_fragment_layout_locked(d.mtl_device());
  } catch (...) {
    return rumlx::RUMLX_FRAG_UNKNOWN;
  }
}

extern "C" int rumlx_prim_smoke_add(
    mlx_array* res,
    const mlx_array a,
    const mlx_array b,
    bool use_nax,
    const mlx_stream s) {
  try {
    const auto& arr_a = mlx_array_get_(a);
    const auto& arr_b = mlx_array_get_(b);
    if (arr_a.shape() != arr_b.shape()) {
      throw std::invalid_argument("[rumlx_prim_smoke_add] input shapes must match");
    }
    if (arr_a.dtype() != mlx::core::float32 ||
        arr_b.dtype() != mlx::core::float32) {
      throw std::invalid_argument("[rumlx_prim_smoke_add] inputs must be float32");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxSmokeAddPrimitive>(stream, use_nax);
    auto outputs = mlx::core::array::make_arrays(
        {arr_a.shape()}, {mlx::core::float32}, prim, {arr_a, arr_b});
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_smoke_add: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_verify_msg(
    mlx_array* res,
    const mlx_array x,
    const mlx_array w,
    const mlx_array scales,
    const mlx_array biases,
    int group_size,
    int bits,
    const mlx_stream s) {
  try {
    const auto& ax = mlx_array_get_(x);
    const auto& aw = mlx_array_get_(w);
    const auto& as = mlx_array_get_(scales);
    const auto& ab = mlx_array_get_(biases);
    if (!rumlx::is_valid_nax_bits(bits)) {
      throw std::invalid_argument("[rumlx_prim_verify_msg] bits must be in {4, 5, 6, 8}");
    }
    int M = 0, N = 0, K = 0;
    rumlx::validate_affine_qmm_inputs(
        ax, aw, as, ab, group_size, bits, "[rumlx_prim_verify_msg]", &M, &N, &K);
    if ((K % 8) != 0 || M > 16) {
      throw std::invalid_argument("[rumlx_prim_verify_msg] requires K % 8 == 0 and M <= 16");
    }
    auto stream = mlx_stream_get_(s);
    auto out_sh = ax.shape();
    out_sh.back() = N;
    auto prim = std::make_shared<rumlx::RumlxVerifyMsgPrimitive>(
        stream, group_size, bits);
    auto outputs = mlx::core::array::make_arrays(
        {std::move(out_sh)}, {ax.dtype()}, prim, {ax, aw, as, ab});
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_verify_msg: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_verify_sg8(
    mlx_array* res,
    const mlx_array x,
    const mlx_array w,
    const mlx_array scales,
    const mlx_array biases,
    int group_size,
    int bits,
    const mlx_stream s) {
  try {
    const auto& ax = mlx_array_get_(x);
    const auto& aw = mlx_array_get_(w);
    const auto& as = mlx_array_get_(scales);
    const auto& ab = mlx_array_get_(biases);
    if (!rumlx::is_valid_sg8_bits(bits)) {
      throw std::invalid_argument("[rumlx_prim_verify_sg8] bits must be in {2, 3, 4, 5, 6, 8}");
    }
    int M = 0, N = 0, K = 0;
    rumlx::validate_affine_qmm_inputs(
        ax, aw, as, ab, group_size, bits, "[rumlx_prim_verify_sg8]", &M, &N, &K);
    if (M > 16) {
      throw std::invalid_argument("[rumlx_prim_verify_sg8] requires M <= 16");
    }
    auto stream = mlx_stream_get_(s);
    auto out_sh = ax.shape();
    out_sh.back() = N;
    auto prim = std::make_shared<rumlx::RumlxVerifySg8Primitive>(
        stream, group_size, bits);
    auto outputs = mlx::core::array::make_arrays(
        {std::move(out_sh)}, {ax.dtype()}, prim, {ax, aw, as, ab});
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_verify_sg8: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_verify_swiglu_sg8(
    mlx_array* res,
    const mlx_array x,
    const mlx_array wg,
    const mlx_array sg,
    const mlx_array bg,
    const mlx_array wu,
    const mlx_array su,
    const mlx_array bu,
    int group_size,
    int bits,
    const mlx_stream s) {
  try {
    const auto& ax = mlx_array_get_(x);
    const auto& awg = mlx_array_get_(wg);
    const auto& asg = mlx_array_get_(sg);
    const auto& abg = mlx_array_get_(bg);
    const auto& awu = mlx_array_get_(wu);
    const auto& asu = mlx_array_get_(su);
    const auto& abu = mlx_array_get_(bu);
    if (!rumlx::is_valid_sg8_bits(bits)) {
      throw std::invalid_argument(
          "[rumlx_prim_verify_swiglu_sg8] bits must be in {2, 3, 4, 5, 6, 8}");
    }
    int M = 0, N = 0, Nu = 0;
    rumlx::validate_affine_qmm_inputs(
        ax, awg, asg, abg, group_size, bits, "[rumlx_prim_verify_swiglu_sg8]", &M, &N, nullptr);
    rumlx::validate_affine_qmm_inputs(
        ax, awu, asu, abu, group_size, bits, "[rumlx_prim_verify_swiglu_sg8]", nullptr, &Nu, nullptr);
    if (Nu != N || M > 16) {
      throw std::invalid_argument(
          "[rumlx_prim_verify_swiglu_sg8] gate/up N mismatch or M > 16");
    }
    auto stream = mlx_stream_get_(s);
    auto out_sh = ax.shape();
    out_sh.back() = N;
    auto prim = std::make_shared<rumlx::RumlxVerifySwigluSg8Primitive>(
        stream, group_size, bits);
    auto outputs = mlx::core::array::make_arrays(
        {std::move(out_sh)},
        {ax.dtype()},
        prim,
        {ax, awg, asg, abg, awu, asu, abu});
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_verify_swiglu_sg8: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_verify_group_sg8(
    mlx_array* out_res,
    int count,
    const mlx_array x,
    const mlx_array* ws,
    const mlx_array* ss,
    const mlx_array* bs,
    const int* bits_arr,
    int group_size,
    const mlx_stream s) {
  try {
    if (count < 2 || count > 4 || !out_res || !ws || !ss || !bs || !bits_arr) {
      throw std::invalid_argument(
          "[rumlx_prim_verify_group_sg8] count must be in 2..=4");
    }
    const auto& ax = mlx_array_get_(x);
    auto stream = mlx_stream_get_(s);
    std::vector<mlx::core::array> inputs;
    inputs.reserve(1 + 3 * count);
    inputs.push_back(ax);
    std::vector<mlx::core::Shape> out_shapes;
    std::vector<mlx::core::Dtype> out_dtypes;
    std::vector<int> bits_vec;
    out_shapes.reserve(count);
    out_dtypes.reserve(count);
    bits_vec.reserve(count);
    for (int i = 0; i < count; ++i) {
      if (!rumlx::is_valid_sg8_bits(bits_arr[i])) {
        throw std::invalid_argument(
            "[rumlx_prim_verify_group_sg8] bits must be in {2, 3, 4, 5, 6, 8}");
      }
      const auto& wi = mlx_array_get_(ws[i]);
      const auto& si = mlx_array_get_(ss[i]);
      const auto& bi = mlx_array_get_(bs[i]);
      int M = 0, ni = 0;
      rumlx::validate_affine_qmm_inputs(
          ax, wi, si, bi, group_size, bits_arr[i], "[rumlx_prim_verify_group_sg8]", &M, &ni, nullptr);
      if (M > 16) {
        throw std::invalid_argument("[rumlx_prim_verify_group_sg8] requires M <= 16");
      }
      inputs.push_back(wi);
      inputs.push_back(si);
      inputs.push_back(bi);
      auto sh = ax.shape();
      sh.back() = ni;
      out_shapes.push_back(std::move(sh));
      out_dtypes.push_back(ax.dtype());
      bits_vec.push_back(bits_arr[i]);
    }
    auto prim = std::make_shared<rumlx::RumlxVerifyGroupSg8Primitive>(
        stream, count, std::move(bits_vec), group_size);
    auto outputs = mlx::core::array::make_arrays(
        std::move(out_shapes), std::move(out_dtypes), prim, std::move(inputs));
    for (int i = 0; i < count; ++i) {
      mlx_array_set_(out_res[i], std::move(outputs[i]));
    }
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_verify_group_sg8: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_row_exact_qmv(
    mlx_array* out_res,
    int count,
    const mlx_array x,
    const mlx_array* ws,
    const mlx_array* ss,
    const mlx_array* bs,
    int group_size,
    int bits,
    bool fast_layout,
    const mlx_stream s) {
  try {
    if (count < 1 || count > 4 || !out_res || !ws || !ss || !bs) {
      throw std::invalid_argument(
          "[rumlx_prim_row_exact_qmv] count must be in 1..=4");
    }
    if (!rumlx::is_valid_sg8_bits(bits)) {
      throw std::invalid_argument(
          "[rumlx_prim_row_exact_qmv] bits must be in {2, 3, 4, 5, 6, 8}");
    }
    const auto& ax = mlx_array_get_(x);
    auto stream = mlx_stream_get_(s);
    std::vector<mlx::core::array> inputs;
    inputs.reserve(1 + 3 * count);
    inputs.push_back(ax);
    std::vector<mlx::core::Shape> out_shapes;
    std::vector<mlx::core::Dtype> out_dtypes;
    out_shapes.reserve(count);
    out_dtypes.reserve(count);
    for (int i = 0; i < count; ++i) {
      const auto& wi = mlx_array_get_(ws[i]);
      const auto& si = mlx_array_get_(ss[i]);
      const auto& bi = mlx_array_get_(bs[i]);
      int ni = 0, K = 0;
      rumlx::validate_affine_qmm_inputs(
          ax, wi, si, bi, group_size, bits, "[rumlx_prim_row_exact_qmv]", nullptr, &ni, &K);
      if ((K % 8) != 0) {
        throw std::invalid_argument("[rumlx_prim_row_exact_qmv] K must be a multiple of 8");
      }
      inputs.push_back(wi);
      inputs.push_back(si);
      inputs.push_back(bi);
      auto sh = ax.shape();
      sh.back() = ni;
      out_shapes.push_back(std::move(sh));
      out_dtypes.push_back(ax.dtype());
    }
    auto prim = std::make_shared<rumlx::RumlxRowExactQmvPrimitive>(
        stream, count, group_size, bits, fast_layout);
    auto outputs = mlx::core::array::make_arrays(
        std::move(out_shapes), std::move(out_dtypes), prim, std::move(inputs));
    for (int i = 0; i < count; ++i) {
      mlx_array_set_(out_res[i], std::move(outputs[i]));
    }
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_row_exact_qmv: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_oq_a8_quantize(
    mlx_array* out_qa,
    mlx_array* out_sa,
    mlx_array* out_ra,
    const mlx_array x,
    int act_mode,
    bool v8_permute,
    const mlx_stream s) {
  try {
    const auto& ax = mlx_array_get_(x);
    if (ax.ndim() < 1) {
      throw std::invalid_argument(
          "[rumlx_prim_oq_a8_quantize] x must have ndim >= 1 (0-D forbidden)");
    }
    if (act_mode != 0 && act_mode != 1) {
      throw std::invalid_argument("[rumlx_prim_oq_a8_quantize] act_mode must be 0 or 1");
    }
    (void)rumlx::metal_dtype_tag(ax.dtype());
    const int K = ax.shape(-1);
    if (K <= 0 || K % 64 != 0) {
      throw std::invalid_argument(
          "[rumlx_prim_oq_a8_quantize] K must be a positive multiple of 64");
    }
    const int M = static_cast<int>(ax.size() / static_cast<size_t>(K));
    const int groups = K / 64;
    auto stream = mlx_stream_get_(s);
    mlx::core::Shape qa_sh = ax.shape();
    mlx::core::Shape sa_sh = (act_mode == 0)
        ? mlx::core::Shape{M}
        : mlx::core::Shape{groups, M};
    mlx::core::Shape ra_sh = mlx::core::Shape{groups, M};
    auto prim = std::make_shared<rumlx::RumlxOqA8QuantizePrimitive>(
        stream, act_mode, v8_permute);
    auto outputs = mlx::core::array::make_arrays(
        {std::move(qa_sh), std::move(sa_sh), std::move(ra_sh)},
        {mlx::core::int8, mlx::core::float32, mlx::core::int16},
        prim,
        {ax});
    mlx_array_set_(*out_qa, std::move(outputs[0]));
    mlx_array_set_(*out_sa, std::move(outputs[1]));
    mlx_array_set_(*out_ra, std::move(outputs[2]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_oq_a8_quantize: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_nax_skinny_qmm(
    mlx_array* res,
    const mlx_array x,
    const mlx_array w,
    const mlx_array scales,
    const mlx_array biases,
    int group_size,
    int bits,
    const mlx_stream s) {
  try {
    const auto& ax = mlx_array_get_(x);
    const auto& aw = mlx_array_get_(w);
    const auto& as = mlx_array_get_(scales);
    const auto& ab = mlx_array_get_(biases);
    int N = 0;
    rumlx::validate_nax_skinny_inputs(
        ax, aw, as, ab, group_size, bits, "[rumlx_prim_nax_skinny_qmm]",
        nullptr, &N, nullptr);
    auto stream = mlx_stream_get_(s);
    auto out_sh = ax.shape();
    out_sh.back() = N;
    auto prim = std::make_shared<rumlx::RumlxNaxSkinnyQmmPrimitive>(
        stream, group_size, bits);
    auto outputs = mlx::core::array::make_arrays(
        {std::move(out_sh)}, {ax.dtype()}, prim, {ax, aw, as, ab});
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_nax_skinny_qmm: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_oq_a8_nax_qmm(
    mlx_array* res,
    const mlx_array qa,
    const mlx_array sa,
    const mlx_array ra,
    const mlx_array w,
    const mlx_array scales,
    const mlx_array biases,
    int bits,
    int act_mode,
    const mlx_stream s) {
  try {
    const auto& aqa = mlx_array_get_(qa);
    const auto& asa = mlx_array_get_(sa);
    const auto& ara = mlx_array_get_(ra);
    const auto& aw = mlx_array_get_(w);
    const auto& asc = mlx_array_get_(scales);
    const auto& abi = mlx_array_get_(biases);
    int N = 0;
    rumlx::validate_oq_a8_nax_inputs(
        aqa, asa, ara, aw, asc, abi, bits, act_mode, "[rumlx_prim_oq_a8_nax_qmm]",
        nullptr, &N, nullptr);
    auto stream = mlx_stream_get_(s);
    auto out_sh = aqa.shape();
    out_sh.back() = N;
    auto prim = std::make_shared<rumlx::RumlxOqA8NaxQmmPrimitive>(
        stream, bits, act_mode);
    auto outputs = mlx::core::array::make_arrays(
        {std::move(out_sh)},
        {asc.dtype()},
        prim,
        {aqa, asa, ara, aw, asc, abi});
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_oq_a8_nax_qmm: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_m5_gather_qmm_nax(
    mlx_array* res,
    const mlx_array x,
    const mlx_array w_view,
    const mlx_array scales_view,
    const mlx_array biases_view,
    const mlx_array sorted_indices,
    const mlx_array row_map,
    int num_experts,
    int n_out,
    int k_in,
    int group_size,
    int bits,
    int epi,
    bool use_row_map,
    const mlx_stream s) {
  try {
    const auto& ax = mlx_array_get_(x);
    const auto& aw = mlx_array_get_(w_view);
    const auto& as = mlx_array_get_(scales_view);
    const auto& ab = mlx_array_get_(biases_view);
    const auto& aidx = mlx_array_get_(sorted_indices);
    const auto& armap = mlx_array_get_(row_map);
    rumlx::validate_m5_gather_qmm_inputs(
        ax, aw, as, ab, aidx, armap, num_experts, n_out, k_in, group_size, bits, epi,
        "[rumlx_prim_m5_gather_qmm_nax]");
    auto stream = mlx_stream_get_(s);
    const int m_sorted = aidx.shape(0);
    const int out_cols = (epi != 0) ? (n_out / 2) : n_out;
    auto prim = std::make_shared<rumlx::RumlxM5GatherQmmNaxPrimitive>(
        stream, num_experts, n_out, k_in, group_size, bits, epi, use_row_map);
    auto outputs = mlx::core::array::make_arrays(
        {mlx::core::Shape{m_sorted, 1, out_cols}},
        {ax.dtype()},
        prim,
        {ax, aw, as, ab, aidx, armap});
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_m5_gather_qmm_nax: unknown C++ exception");
    return 1;
  }
}

namespace rumlx {

namespace {

void validate_gdn_step_fused_inputs(
    const mlx::core::array& qkv,
    int num_k_heads,
    int num_v_heads,
    int key_head_dim,
    int value_head_dim,
    const char* ctx) {
  if (qkv.ndim() != 3) {
    throw std::invalid_argument(std::string(ctx) + ": qkv must be 3-D [B, L, conv_dim]");
  }
  if (num_k_heads <= 0 || num_v_heads <= 0 || (num_v_heads % num_k_heads) != 0) {
    throw std::invalid_argument(
        std::string(ctx) + ": requires Hk > 0, Hv > 0, and Hv % Hk == 0");
  }
  if (key_head_dim <= 0 || key_head_dim > 128 || (key_head_dim % 32) != 0 ||
      value_head_dim <= 0 || value_head_dim > 128 || (value_head_dim % 32) != 0) {
    throw std::invalid_argument(
        std::string(ctx) + ": requires Dk/Dv in {32, 64, 96, 128}");
  }
  (void)metal_float_dtype_tag(qkv.dtype());
  const int L = qkv.shape(1);
  if (L > 16) {
    throw std::invalid_argument(std::string(ctx) + ": L must be <= 16");
  }
  if (L > 8 && qkv.dtype() == mlx::core::float32) {
    throw std::invalid_argument(
        std::string(ctx) + ": L > 8 fused kernel supports bf16/fp16 (L <= 8 for f32)");
  }
  const int min_conv_dim = 2 * num_k_heads * key_head_dim + num_v_heads * value_head_dim;
  if (qkv.shape(2) < min_conv_dim) {
    throw std::invalid_argument(std::string(ctx) + ": conv_dim smaller than 2*Hk*Dk + Hv*Dv");
  }
}

void validate_qsa_prep_inputs(
    const mlx::core::array& q_proj,
    const mlx::core::array& k_proj,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int rotary_dim,
    const char* ctx) {
  if (q_proj.ndim() < 2 || k_proj.ndim() < 2) {
    throw std::invalid_argument(std::string(ctx) + ": q_proj/k_proj must have ndim >= 2");
  }
  if (n_heads <= 0 || n_kv_heads <= 0) {
    throw std::invalid_argument(std::string(ctx) + ": requires n_heads > 0 and n_kv_heads > 0");
  }
  if (head_dim <= 0 || head_dim > 512) {
    throw std::invalid_argument(std::string(ctx) + ": requires 1 <= head_dim <= 512");
  }
  if (rotary_dim < 0 || rotary_dim > head_dim || (rotary_dim % 2) != 0) {
    throw std::invalid_argument(std::string(ctx) + ": invalid rotary_dim");
  }
  (void)metal_float_dtype_tag(q_proj.dtype());
  if (k_proj.dtype() != q_proj.dtype()) {
    throw std::invalid_argument(std::string(ctx) + ": k_proj dtype must match q_proj");
  }
}

void validate_qsa_verify_sdpa_inputs(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array& v,
    int kv_len,
    const char* ctx) {
  if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4) {
    throw std::invalid_argument(std::string(ctx) + ": q, k, v must be 4-D [B, H, S/T, D]");
  }
  (void)metal_float_dtype_tag(q.dtype());
  if (k.dtype() != q.dtype() || v.dtype() != q.dtype()) {
    throw std::invalid_argument(std::string(ctx) + ": k/v dtype must match q");
  }
  const int B = q.shape(0);
  const int Hq = q.shape(1);
  const int D = q.shape(3);
  const int Hkv = k.shape(1);
  if (D < 32 || D > 256 || (D % 32) != 0) {
    throw std::invalid_argument(
        std::string(ctx) + ": requires 32 <= D <= 256 and D % 32 == 0");
  }
  if (Hkv <= 0 || Hq <= 0 || (Hq % Hkv) != 0) {
    throw std::invalid_argument(
        std::string(ctx) + ": requires Hkv > 0, Hq > 0, and Hq % Hkv == 0");
  }
  if (kv_len < 0 || kv_len > k.shape(2) || kv_len > v.shape(2)) {
    throw std::invalid_argument(
        std::string(ctx) + ": requires 0 <= kv_len <= min(k.shape(2), v.shape(2))");
  }
  if (k.shape(0) != B || v.shape(0) != B || v.shape(1) != Hkv ||
      k.shape(3) != D || v.shape(3) != D) {
    throw std::invalid_argument(std::string(ctx) + ": q/k/v shape mismatch");
  }
}

void validate_ple_params(
    const mlx::core::array& prev_history,
    const mlx::core::array& input_ids,
    int num_shards,
    int ngram_size,
    int heads_per_ngram,
    int head_dim,
    bool is_quantized,
    int bits,
    int group_size,
    const char* ctx) {
  if (num_shards <= 0) {
    throw std::invalid_argument(std::string(ctx) + ": num_shards must be > 0");
  }
  if (ngram_size < 2 || ngram_size > 8) {
    throw std::invalid_argument(std::string(ctx) + ": requires 2 <= ngram_size <= 8");
  }
  if (heads_per_ngram <= 0 || head_dim <= 0) {
    throw std::invalid_argument(std::string(ctx) + ": heads_per_ngram and head_dim must be > 0");
  }
  if (prev_history.ndim() != 2 || input_ids.ndim() != 2) {
    throw std::invalid_argument(std::string(ctx) + ": prev_history and input_ids must be 2-D");
  }
  if (input_ids.dtype() != mlx::core::int32 && input_ids.dtype() != mlx::core::int64) {
    throw std::invalid_argument(std::string(ctx) + ": input_ids must be int32 or int64");
  }
  if (is_quantized) {
    if (!is_valid_sg8_bits(bits)) {
      throw std::invalid_argument(std::string(ctx) + ": quantized bits must be in {2,3,4,5,6,8}");
    }
    (void)gs_to_shift(group_size);
  }
}

void validate_dflash_select_inputs(
    const mlx::core::array& cand,
    const mlx::core::array& unary,
    const mlx::core::array& proj,
    const mlx::core::array& anchors,
    const mlx::core::array& pcb,
    const mlx::core::array& scb,
    const mlx::core::array& row_params,
    const mlx::core::array& uniforms,
    const char* ctx) {
  if (cand.ndim() != 3 || unary.ndim() != 3 || proj.ndim() != 3 ||
      pcb.ndim() != 2 || scb.ndim() != 2 || anchors.ndim() < 1 ||
      row_params.ndim() < 2 || uniforms.ndim() < 1) {
    throw std::invalid_argument(std::string(ctx) + ": invalid input tensor ranks");
  }
  if (cand.shape(2) > 32) {
    throw std::invalid_argument(std::string(ctx) + ": supports at most C <= 32 candidates");
  }
  (void)metal_float_dtype_tag(proj.dtype());
  if (pcb.dtype() != proj.dtype() || scb.dtype() != proj.dtype()) {
    throw std::invalid_argument(std::string(ctx) + ": pcb/scb dtype must match proj");
  }
}

void validate_dflash_block_attn_inputs(
    const mlx::core::array& q,
    const mlx::core::array& rk,
    const mlx::core::array& rv,
    const mlx::core::array& pk,
    const mlx::core::array& pv,
    const mlx::core::array& mask,
    const char* ctx) {
  if (q.ndim() != 4 || rk.ndim() != 4 || rv.ndim() != 4 ||
      pk.ndim() != 4 || pv.ndim() != 4 || mask.ndim() < 1) {
    throw std::invalid_argument(std::string(ctx) + ": invalid input tensor ranks");
  }
  (void)metal_float_dtype_tag(q.dtype());
  if (rk.dtype() != q.dtype() || rv.dtype() != q.dtype() ||
      pk.dtype() != q.dtype() || pv.dtype() != q.dtype()) {
    throw std::invalid_argument(std::string(ctx) + ": rk/rv/pk/pv dtype must match q");
  }
  if (mask.dtype() != mlx::core::bool_ && mask.dtype() != mlx::core::uint8) {
    throw std::invalid_argument(std::string(ctx) + ": mask must be bool or uint8");
  }
  const int B_batch = q.shape(0);
  const int H = q.shape(1);
  const int B_blk = q.shape(2);
  const int D = q.shape(3);
  const int KV = pk.shape(1);
  const int C = rk.shape(2);
  if (D < 0 || D > 512) {
    throw std::invalid_argument(std::string(ctx) + ": head_dim D must be in 0..=512");
  }
  if (C < 0 || rv.shape(2) != C) {
    throw std::invalid_argument(std::string(ctx) + ": rk/rv ring capacity mismatch");
  }
  if (rk.shape(0) != B_batch || rv.shape(0) != B_batch ||
      pk.shape(0) != B_batch || pv.shape(0) != B_batch ||
      rk.shape(1) != KV || rv.shape(1) != KV || pv.shape(1) != KV ||
      pk.shape(2) != B_blk || pv.shape(2) != B_blk ||
      rk.shape(3) != D || rv.shape(3) != D || pk.shape(3) != D || pv.shape(3) != D) {
    throw std::invalid_argument(std::string(ctx) + ": q/rk/rv/pk/pv shape mismatch");
  }
  if (B_batch > 0 && H > 0 && B_blk > 0 && D > 0) {
    if (KV <= 0 || (H % KV) != 0) {
      throw std::invalid_argument(std::string(ctx) + ": requires KV > 0 and H % KV == 0");
    }
  }
  const size_t expected_mask_elems = static_cast<size_t>(B_batch) *
      static_cast<size_t>(B_blk) * static_cast<size_t>(C + B_blk);
  if (mask.size() != expected_mask_elems) {
    throw std::invalid_argument(
        std::string(ctx) + ": mask element count must equal B_batch * B_blk * (C + B_blk)");
  }
}

} // namespace

// ============================================================================
// 10. Metal 3.2 Single-Launch Fused GDN Step Primitive (Task 3)
// ============================================================================

class RumlxGdnStepFusedPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxGdnStepFusedPrimitive(
      mlx::core::Stream stream,
      int num_k_heads,
      int num_v_heads,
      int key_head_dim,
      int value_head_dim,
      int keep_steps,
      float rms_norm_eps,
      uint32_t flags)
      : RumlxMetalPrimitive(stream),
        num_k_heads_(num_k_heads),
        num_v_heads_(num_v_heads),
        key_head_dim_(key_head_dim),
        value_head_dim_(value_head_dim),
        keep_steps_(keep_steps),
        rms_norm_eps_(rms_norm_eps),
        flags_(flags) {}

  const char* name() const override {
    return "RumlxGdnStepFused";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int B = inputs[0].shape(0);
    const int L = inputs[0].shape(1);
    const int conv_dim = inputs[0].shape(2);
    const int val_dim = num_v_heads_ * value_head_dim_;
    std::vector<mlx::core::Shape> shapes = {
        mlx::core::Shape{B, L, val_dim},
        mlx::core::Shape{B, num_v_heads_, value_head_dim_, key_head_dim_},
        mlx::core::Shape{B, 3, conv_dim},
    };
    if ((flags_ & kGdnFlagDeferred) != 0u) {
      shapes.push_back(mlx::core::Shape{B, L, num_k_heads_, key_head_dim_});
      shapes.push_back(mlx::core::Shape{B, L, num_v_heads_, value_head_dim_});
      shapes.push_back(mlx::core::Shape{B, L, num_v_heads_});
      shapes.push_back(mlx::core::Shape{B, L, num_v_heads_});
    }
    return shapes;
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxGdnStepFusedPrimitive*>(&other);
    return o != nullptr && num_k_heads_ == o->num_k_heads_ &&
        num_v_heads_ == o->num_v_heads_ && key_head_dim_ == o->key_head_dim_ &&
        value_head_dim_ == o->value_head_dim_ && keep_steps_ == o->keep_steps_ &&
        rms_norm_eps_ == o->rms_norm_eps_ && flags_ == o->flags_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    validate_gdn_step_fused_inputs(
        inputs[0], num_k_heads_, num_v_heads_, key_head_dim_, value_head_dim_,
        "[RumlxGdnStepFused]");

    auto& enc = command_encoder();
    std::vector<mlx::core::array> ins;
    ins.reserve(inputs.size());
    for (const auto& arr : inputs) {
      ins.push_back(ensure_row_contiguous(arr, enc));
    }
    for (auto& out : outputs) {
      allocate_output(out);
    }

    const int B = ins[0].shape(0);
    const int L = ins[0].shape(1);
    const int conv_dim = ins[0].shape(2);
    if (B == 0 || L == 0) {
      return;
    }

    const mlx::core::Dtype in_dt = ins[0].dtype();
    const char* dt_tag = metal_float_dtype_tag(in_dt);
    const bool deferred = (flags_ & kGdnFlagDeferred) != 0u;
    const bool is_tree = (flags_ & kGdnFlagIsTree) != 0u;

    if (keep_steps_ > 0 &&
        (ins[12].dtype() != mlx::core::float32 || ins[13].dtype() != mlx::core::float32)) {
      throw std::invalid_argument(
          "[RumlxGdnStepFused] prev_k and prev_v must be float32 for bit-exact replay");
    }

    GdnFusedParamsHost params{};
    params.B = B;
    params.L = L;
    params.Hk = num_k_heads_;
    params.Hv = num_v_heads_;
    params.Dk = key_head_dim_;
    params.Dv = value_head_dim_;
    params.conv_dim = conv_dim;
    params.keep_steps = keep_steps_;
    params.prev_P = (keep_steps_ > 0 && ins[12].ndim() >= 2) ? ins[12].shape(1) : 1;
    params.rms_norm_eps = rms_norm_eps_;
    params.flags = flags_;
    params._pad = 0u;

    if (!is_tree) {
      // High-occupancy 3-stage linear pipeline inside a single encoder:
      //   1. `rumlx_gdn_lin_prep`: (Hv, L, B) TGs -> exact FP32 Q/K/V/decay/beta + conv_state_out
      //   2. `rumlx_gdn_lin_rec_f32`: (1, Dv/4, B*Hv) TGs x (32, 4, 1) -> 4096 simdgroups!
      //   3. `rumlx_gdn_lin_norm_gate`: (Hv, L, B) TGs -> 1-centered RmsNormGated + tiled_v_heads
      mlx::core::array q_f32(
          mlx::core::Shape{B, L, num_k_heads_, key_head_dim_},
          mlx::core::float32,
          nullptr,
          {});
      q_f32.set_data(mlx::core::allocator::malloc(q_f32.nbytes()));
      enc.add_temporary(q_f32);

      mlx::core::array y_f32(
          mlx::core::Shape{B, L, num_v_heads_, value_head_dim_},
          mlx::core::float32,
          nullptr,
          {});
      y_f32.set_data(mlx::core::allocator::malloc(y_f32.nbytes()));
      enc.add_temporary(y_f32);

      mlx::core::array k_tmp(
          deferred ? mlx::core::Shape{1}
                   : mlx::core::Shape{B, L, num_k_heads_, key_head_dim_},
          mlx::core::float32,
          nullptr,
          {});
      mlx::core::array v_tmp(
          deferred ? mlx::core::Shape{1}
                   : mlx::core::Shape{B, L, num_v_heads_, value_head_dim_},
          mlx::core::float32,
          nullptr,
          {});
      mlx::core::array dec_tmp(
          deferred ? mlx::core::Shape{1} : mlx::core::Shape{B, L, num_v_heads_},
          mlx::core::float32,
          nullptr,
          {});
      mlx::core::array bet_tmp(
          deferred ? mlx::core::Shape{1} : mlx::core::Shape{B, L, num_v_heads_},
          mlx::core::float32,
          nullptr,
          {});
      if (!deferred) {
        k_tmp.set_data(mlx::core::allocator::malloc(k_tmp.nbytes()));
        v_tmp.set_data(mlx::core::allocator::malloc(v_tmp.nbytes()));
        dec_tmp.set_data(mlx::core::allocator::malloc(dec_tmp.nbytes()));
        bet_tmp.set_data(mlx::core::allocator::malloc(bet_tmp.nbytes()));
        enc.add_temporary(k_tmp);
        enc.add_temporary(v_tmp);
        enc.add_temporary(dec_tmp);
        enc.add_temporary(bet_tmp);
      }

      mlx::core::array& k_buf = deferred ? outputs[3] : k_tmp;
      mlx::core::array& v_buf = deferred ? outputs[4] : v_tmp;
      mlx::core::array& dec_buf = deferred ? outputs[5] : dec_tmp;
      mlx::core::array& bet_buf = deferred ? outputs[6] : bet_tmp;

      auto* k_prep = get_kernel(
          "rumlx_mlx_base", std::string("rumlx_gdn_lin_prep_") + dt_tag);
      enc.set_compute_pipeline_state(k_prep);
      enc.set_input_array(ins[0], 0); // qkv
      enc.set_input_array(ins[2], 1); // a
      enc.set_input_array(ins[3], 2); // b
      enc.set_input_array(ins[4], 3); // conv_w
      enc.set_input_array(ins[5], 4); // conv_state_in
      enc.set_input_array(ins[6], 5); // a_scale
      enc.set_input_array(ins[7], 6); // dt_bias
      enc.set_output_array(outputs[2], 7); // conv_state_out
      enc.set_output_array(q_f32, 8);
      enc.set_output_array(k_buf, 9);
      enc.set_output_array(v_buf, 10);
      enc.set_output_array(dec_buf, 11);
      enc.set_output_array(bet_buf, 12);
      enc.set_bytes(params, 13);
      enc.dispatch_threadgroups(
          MTL::Size(static_cast<NS::UInteger>(num_v_heads_),
                    static_cast<NS::UInteger>(L),
                    static_cast<NS::UInteger>(B)),
          MTL::Size(32, 1, 1));

      enc.barrier();

      auto* k_rec = get_kernel("rumlx_mlx_base", "rumlx_gdn_lin_rec_f32");
      enc.set_compute_pipeline_state(k_rec);
      enc.set_input_array(ins[9], 0);  // state_in
      enc.set_input_array(ins[12], 1); // prev_k (f32)
      enc.set_input_array(ins[13], 2); // prev_v (f32)
      enc.set_input_array(ins[14], 3); // prev_decay (f32)
      enc.set_input_array(ins[15], 4); // prev_beta (f32)
      enc.set_input_array(q_f32, 5);
      enc.set_input_array(k_buf, 6);
      enc.set_input_array(v_buf, 7);
      enc.set_input_array(dec_buf, 8);
      enc.set_input_array(bet_buf, 9);
      enc.set_output_array(outputs[1], 10); // state_out
      enc.set_output_array(y_f32, 11);
      enc.set_bytes(params, 12);
      const int dv_per_tg = std::min(4, value_head_dim_);
      const int dv_groups = (value_head_dim_ + dv_per_tg - 1) / dv_per_tg;
      enc.dispatch_threadgroups(
          MTL::Size(1,
                    static_cast<NS::UInteger>(dv_groups),
                    static_cast<NS::UInteger>(B * num_v_heads_)),
          MTL::Size(32, static_cast<NS::UInteger>(dv_per_tg), 1));

      enc.barrier();

      auto* k_norm = get_kernel(
          "rumlx_mlx_base", std::string("rumlx_gdn_lin_norm_gate_") + dt_tag);
      enc.set_compute_pipeline_state(k_norm);
      enc.set_input_array(y_f32, 0);
      enc.set_input_array(ins[1], 1);  // z
      enc.set_input_array(ins[8], 2);  // norm_w
      enc.set_output_array(outputs[0], 3); // gated_out
      enc.set_bytes(params, 4);
      enc.dispatch_threadgroups(
          MTL::Size(static_cast<NS::UInteger>(num_v_heads_),
                    static_cast<NS::UInteger>(L),
                    static_cast<NS::UInteger>(B)),
          MTL::Size(32, 1, 1));
      return;
    }

    const bool use_l16 = (L > 8);
    const std::string kname = std::string("rumlx_gdn_step_fused_") +
        (use_l16 ? "l16_" : "l8_") + dt_tag;
    auto* kernel = get_kernel("rumlx_mlx_base", kname);

    enc.set_compute_pipeline_state(kernel);
    for (int i = 0; i < 16; ++i) {
      enc.set_input_array(ins[i], i);
    }
    enc.set_output_array(outputs[0], 16);
    enc.set_output_array(outputs[1], 17);
    enc.set_output_array(outputs[2], 18);

    if (deferred) {
      enc.set_output_array(outputs[3], 19);
      enc.set_output_array(outputs[4], 20);
      enc.set_output_array(outputs[5], 21);
      enc.set_output_array(outputs[6], 22);
    } else {
      mlx::core::array dummy_f(mlx::core::Shape{1}, mlx::core::float32, nullptr, {});
      dummy_f.set_data(mlx::core::allocator::malloc(dummy_f.nbytes()));
      enc.add_temporary(dummy_f);
      enc.set_output_array(dummy_f, 19);
      enc.set_output_array(dummy_f, 20);
      enc.set_output_array(dummy_f, 21);
      enc.set_output_array(dummy_f, 22);
    }
    enc.set_bytes(params, 23);

    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(num_v_heads_),
                  static_cast<NS::UInteger>(B),
                  1),
        MTL::Size(32, 8, 1));
  }

 private:
  int num_k_heads_;
  int num_v_heads_;
  int key_head_dim_;
  int value_head_dim_;
  int keep_steps_;
  float rms_norm_eps_;
  uint32_t flags_;
};

// ============================================================================
// 11. Metal 3.2 QSA Fused Prep Q/K RMSNorm + Gate Split + RoPE/M-RoPE (Task 3)
// ============================================================================

class RumlxQsaPrepQkMropePrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxQsaPrepQkMropePrimitive(
      mlx::core::Stream stream,
      int n_heads,
      int n_kv_heads,
      int head_dim,
      int rotary_dim,
      float rms_norm_eps,
      uint32_t flags)
      : RumlxMetalPrimitive(stream),
        n_heads_(n_heads),
        n_kv_heads_(n_kv_heads),
        head_dim_(head_dim),
        rotary_dim_(rotary_dim),
        rms_norm_eps_(rms_norm_eps),
        flags_(flags) {}

  const char* name() const override {
    return "RumlxQsaPrepQkMrope";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int B = inputs[0].shape(0);
    const int S = inputs[0].shape(1);
    const bool has_gate = (flags_ & kQsaPrepFlagHasGate) != 0u;
    return {
        mlx::core::Shape{B, n_heads_, S, head_dim_},
        mlx::core::Shape{B, n_kv_heads_, S, head_dim_},
        has_gate ? mlx::core::Shape{B, S, n_heads_ * head_dim_} : mlx::core::Shape{1},
    };
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxQsaPrepQkMropePrimitive*>(&other);
    return o != nullptr && n_heads_ == o->n_heads_ &&
        n_kv_heads_ == o->n_kv_heads_ && head_dim_ == o->head_dim_ &&
        rotary_dim_ == o->rotary_dim_ && rms_norm_eps_ == o->rms_norm_eps_ &&
        flags_ == o->flags_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    validate_qsa_prep_inputs(
        inputs[0], inputs[1], n_heads_, n_kv_heads_, head_dim_, rotary_dim_,
        "[RumlxQsaPrepQkMrope]");

    auto& enc = command_encoder();
    std::vector<mlx::core::array> ins;
    ins.reserve(inputs.size());
    for (const auto& arr : inputs) {
      ins.push_back(ensure_row_contiguous(arr, enc));
    }
    for (auto& out : outputs) {
      allocate_output(out);
    }

    const int B = ins[0].shape(0);
    const int S = ins[0].shape(1);
    if (B == 0 || S == 0) {
      return;
    }

    const char* dt_tag = metal_float_dtype_tag(ins[0].dtype());
    const std::string kname = std::string("rumlx_qsa_prep_qk_mrope_") + dt_tag;
    auto* kernel = get_kernel("rumlx_mlx_base", kname);

    QsaPrepParamsHost params{};
    params.B = B;
    params.S = S;
    params.Hq = n_heads_;
    params.Hkv = n_kv_heads_;
    params.D = head_dim_;
    params.rotary_dim = rotary_dim_;
    params.rms_norm_eps = rms_norm_eps_;
    params.flags = flags_;

    enc.set_compute_pipeline_state(kernel);
    for (int i = 0; i < 8; ++i) {
      enc.set_input_array(ins[i], i);
    }
    enc.set_output_array(outputs[0], 8);
    enc.set_output_array(outputs[1], 9);
    enc.set_output_array(outputs[2], 10);
    enc.set_bytes(params, 11);

    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(n_heads_ + n_kv_heads_),
                  static_cast<NS::UInteger>(S),
                  static_cast<NS::UInteger>(B)),
        MTL::Size(64, 1, 1));
  }

 private:
  int n_heads_;
  int n_kv_heads_;
  int head_dim_;
  int rotary_dim_;
  float rms_norm_eps_;
  uint32_t flags_;
};

// ============================================================================
// 12. Metal 3.2 Zero-Copy QSA Verify SDPA Primitive (Task 3)
// ============================================================================

class RumlxQsaVerifySdpaPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxQsaVerifySdpaPrimitive(
      mlx::core::Stream stream,
      int kv_len,
      float scale,
      bool use_ancestors_mask)
      : RumlxMetalPrimitive(stream),
        kv_len_(kv_len),
        scale_(scale),
        use_ancestors_mask_(use_ancestors_mask) {}

  const char* name() const override {
    return "RumlxQsaVerifySdpa";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[0].shape()};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxQsaVerifySdpaPrimitive*>(&other);
    return o != nullptr && kv_len_ == o->kv_len_ && scale_ == o->scale_ &&
        use_ancestors_mask_ == o->use_ancestors_mask_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    validate_qsa_verify_sdpa_inputs(
        inputs[0], inputs[1], inputs[2], kv_len_, "[RumlxQsaVerifySdpa]");
    if (inputs[1].strides()[0] < 0 || inputs[1].strides()[1] < 0 || inputs[1].strides()[2] < 0 ||
        inputs[2].strides()[0] < 0 || inputs[2].strides()[1] < 0 || inputs[2].strides()[2] < 0) {
      throw std::invalid_argument(
          "[RumlxQsaVerifySdpa] keys/values strides[0..2] must be non-negative");
    }

    auto& enc = command_encoder();
    mlx::core::array q = ensure_row_contiguous(inputs[0], enc);
    // Zero-copy on strided KV cache views as long as innermost head-dim stride == 1!
    mlx::core::array k =
        (inputs[1].ndim() == 4 && inputs[1].strides()[3] == 1)
        ? inputs[1]
        : ensure_row_contiguous(inputs[1], enc);
    mlx::core::array v =
        (inputs[2].ndim() == 4 && inputs[2].strides()[3] == 1)
        ? inputs[2]
        : ensure_row_contiguous(inputs[2], enc);
    mlx::core::array anc = ensure_row_contiguous(inputs[3], enc);
    mlx::core::array& out = outputs[0];
    allocate_output(out);

    const int B = q.shape(0);
    const int Hq = q.shape(1);
    const int S = q.shape(2);
    const int D = q.shape(3);
    const int Hkv = k.shape(1);
    if (B == 0 || S == 0 || kv_len_ <= 0) {
      return;
    }

    const char* dt_tag = metal_float_dtype_tag(q.dtype());
    QsaVerifySdpaParamsHost p{};
    p.B = B;
    p.Hq = Hq;
    p.Hkv = Hkv;
    p.S = S;
    p.D = D;
    p.kv_len = kv_len_;
    p.prefix_len = std::max(0, kv_len_ - S);
    p.parts = (kv_len_ <= 256) ? 1 : std::min(64, (kv_len_ + 63) / 64);
    p.scale = scale_;
    p.use_ancestors_mask = use_ancestors_mask_ ? 1u : 0u;
    p.k_s0 = k.strides()[0];
    p.k_s1 = k.strides()[1];
    p.k_s2 = k.strides()[2];
    p.v_s0 = v.strides()[0];
    p.v_s1 = v.strides()[1];
    p.v_s2 = v.strides()[2];

    if (p.parts == 1) {
      const std::string kname =
          std::string("rumlx_qsa_verify_sdpa_1pass_") + dt_tag;
      auto* kernel = get_kernel("rumlx_mlx_base", kname);
      enc.set_compute_pipeline_state(kernel);
      enc.set_input_array(q, 0);
      enc.set_input_array(k, 1);
      enc.set_input_array(v, 2);
      enc.set_input_array(anc, 3);
      enc.set_output_array(out, 4);
      enc.set_bytes(p, 5);
      enc.dispatch_threadgroups(
          MTL::Size(static_cast<NS::UInteger>(Hq),
                    static_cast<NS::UInteger>(S),
                    static_cast<NS::UInteger>(B)),
          MTL::Size(32, 4, 1));
    } else {
      mlx::core::array po(
          mlx::core::Shape{B, Hq, S, p.parts, D}, mlx::core::float32, nullptr, {});
      mlx::core::array ps(
          mlx::core::Shape{B, Hq, S, p.parts}, mlx::core::float32, nullptr, {});
      mlx::core::array pm(
          mlx::core::Shape{B, Hq, S, p.parts}, mlx::core::float32, nullptr, {});
      po.set_data(mlx::core::allocator::malloc(po.nbytes()));
      ps.set_data(mlx::core::allocator::malloc(ps.nbytes()));
      pm.set_data(mlx::core::allocator::malloc(pm.nbytes()));
      enc.add_temporary(po);
      enc.add_temporary(ps);
      enc.add_temporary(pm);

      auto* k1 = get_kernel(
          "rumlx_mlx_base", std::string("rumlx_qsa_verify_sdpa_pass1_") + dt_tag);
      enc.set_compute_pipeline_state(k1);
      enc.set_input_array(q, 0);
      enc.set_input_array(k, 1);
      enc.set_input_array(v, 2);
      enc.set_input_array(anc, 3);
      enc.set_output_array(po, 4);
      enc.set_output_array(ps, 5);
      enc.set_output_array(pm, 6);
      enc.set_bytes(p, 7);
      enc.dispatch_threadgroups(
          MTL::Size(static_cast<NS::UInteger>(Hq),
                    static_cast<NS::UInteger>(S * p.parts),
                    static_cast<NS::UInteger>(B)),
          MTL::Size(32, 1, 1));

      enc.barrier();

      auto* k2 = get_kernel(
          "rumlx_mlx_base", std::string("rumlx_qsa_verify_sdpa_pass2_") + dt_tag);
      enc.set_compute_pipeline_state(k2);
      enc.set_input_array(po, 0);
      enc.set_input_array(ps, 1);
      enc.set_input_array(pm, 2);
      enc.set_output_array(out, 3);
      enc.set_bytes(p, 4);
      enc.dispatch_threadgroups(
          MTL::Size(static_cast<NS::UInteger>(Hq),
                    static_cast<NS::UInteger>(S),
                    static_cast<NS::UInteger>(B)),
          MTL::Size(32, 1, 1));
    }
  }

 private:
  int kv_len_;
  float scale_;
  bool use_ancestors_mask_;
};

// ============================================================================
// 13. Metal 3.2 16-Head GPU Resident PLE Hash + Windowed Gather Primitive
// ============================================================================

class RumlxPleHashGather16HeadPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxPleHashGather16HeadPrimitive(
      mlx::core::Stream stream,
      std::vector<int64_t> shard_offsets,
      int num_shards,
      int ngram_size,
      int heads_per_ngram,
      int head_dim,
      int64_t ple_eos_token_id,
      bool is_quantized,
      int bits,
      int group_size,
      bool has_biases,
      bool has_weight_scale)
      : RumlxMetalPrimitive(stream),
        shard_offsets_(std::move(shard_offsets)),
        num_shards_(num_shards),
        ngram_size_(ngram_size),
        heads_per_ngram_(heads_per_ngram),
        head_dim_(head_dim),
        ple_eos_token_id_(ple_eos_token_id),
        is_quantized_(is_quantized),
        bits_(bits),
        group_size_(group_size),
        has_biases_(has_biases),
        has_weight_scale_(has_weight_scale) {}

  const char* name() const override {
    return "RumlxPleHashGather16Head";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int B = inputs[1].shape(0);
    const int L = inputs[1].shape(1);
    const int ctx_len = ngram_size_ - 1;
    const int H = ctx_len * heads_per_ngram_;
    return {
        mlx::core::Shape{B, L, H * head_dim_},
        mlx::core::Shape{B, L, H},
        mlx::core::Shape{B, ctx_len},
    };
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxPleHashGather16HeadPrimitive*>(&other);
    return o != nullptr && shard_offsets_ == o->shard_offsets_ &&
        num_shards_ == o->num_shards_ && ngram_size_ == o->ngram_size_ &&
        heads_per_ngram_ == o->heads_per_ngram_ && head_dim_ == o->head_dim_ &&
        ple_eos_token_id_ == o->ple_eos_token_id_ &&
        is_quantized_ == o->is_quantized_ && bits_ == o->bits_ &&
        group_size_ == o->group_size_ && has_biases_ == o->has_biases_ &&
        has_weight_scale_ == o->has_weight_scale_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    validate_ple_params(
        inputs[0], inputs[1], num_shards_, ngram_size_, heads_per_ngram_, head_dim_,
        is_quantized_, bits_, group_size_, "[RumlxPleHashGather16Head]");

    auto& enc = command_encoder();
    // inputs[0..6]: prev_history, input_ids, layer_mults, head_vocab_sizes, head_offsets, weight_scale
    // inputs[6..]: shard_weights[0..S], (if quantized: shard_scales[0..S], shard_biases[0..S])
    mlx::core::array prev_hist = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array input_ids = ensure_row_contiguous(inputs[1], enc);
    mlx::core::array mults = ensure_row_contiguous(inputs[2], enc);
    mlx::core::array sizes = ensure_row_contiguous(inputs[3], enc);
    mlx::core::array offsets = ensure_row_contiguous(inputs[4], enc);
    mlx::core::array w_scale = ensure_row_contiguous(inputs[5], enc);

    mlx::core::array& out_embeds = outputs[0];
    mlx::core::array& out_rows = outputs[1];
    mlx::core::array& out_next = outputs[2];
    allocate_output(out_embeds);
    allocate_output(out_rows);
    allocate_output(out_next);

    const int B = input_ids.shape(0);
    const int L = input_ids.shape(1);
    const int ctx_len = ngram_size_ - 1;
    const int H = ctx_len * heads_per_ngram_;
    if (B == 0 || L == 0) {
      return;
    }

    // 1. GPU 16-head N-gram hash + next_history update
    const bool ids_i32 = (input_ids.dtype() == mlx::core::int32);
    const std::string hash_kname =
        ids_i32 ? "rumlx_ple_gpu_hash_i32" : "rumlx_ple_gpu_hash_i64";
    auto* hash_kernel = get_kernel("rumlx_mlx_base", hash_kname);

    PleHashParamsHost hp{};
    hp.B = B;
    hp.L = L;
    hp.ctx_len = ctx_len;
    hp.ngram_size = ngram_size_;
    hp.heads_per_ngram = heads_per_ngram_;
    hp.ngram_heads = H;
    hp.ple_eos_token_id = ple_eos_token_id_;

    enc.set_compute_pipeline_state(hash_kernel);
    enc.set_input_array(prev_hist, 0);
    enc.set_input_array(input_ids, 1);
    enc.set_input_array(mults, 2);
    enc.set_input_array(sizes, 3);
    enc.set_input_array(offsets, 4);
    enc.set_output_array(out_rows, 5);
    enc.set_output_array(out_next, 6);
    enc.set_bytes(hp, 7);

    const NS::UInteger tg_x = std::min<NS::UInteger>(64, static_cast<NS::UInteger>(L));
    enc.dispatch_threads(
        MTL::Size(static_cast<NS::UInteger>(L), static_cast<NS::UInteger>(B), 1),
        MTL::Size(tg_x, 1, 1));

    enc.barrier();

    // 2. Windowed multi-shard gather & concat (<= 8 shards per dispatch, zero CPU sync)
    const char* dt_tag = metal_float_dtype_tag(out_embeds.dtype());
    const std::string gather_kname = std::string("rumlx_ple_gather_window_") +
        (is_quantized_ ? "quant_" : "dense_") + dt_tag;
    auto* gather_kernel = get_kernel("rumlx_mlx_base", gather_kname);

    const int total_entries = B * L * H;
    const uint32_t gflags = (has_weight_scale_ ? kPleGatherFlagHasScale : 0u) |
        (has_biases_ ? kPleGatherFlagHasBiases : 0u);

    for (int chunk_start = 0; chunk_start < num_shards_; chunk_start += 8) {
      const int k = std::min(8, num_shards_ - chunk_start);
      int64_t chunk_offs[9] = {0};
      for (int i = 0; i <= k; ++i) {
        chunk_offs[i] = shard_offsets_[static_cast<size_t>(chunk_start + i)];
      }

      PleGatherParamsHost gp{};
      gp.total_entries = total_entries;
      gp.head_dim = head_dim_;
      gp.num_shards = k;
      gp.bits = bits_;
      gp.group_size = group_size_;
      gp.packed_row_bytes = 0;
      gp.groups_per_row = 0;
      gp.flags = gflags;

      // CRITICAL: Materialize all non-contiguous window shard tensors BEFORE
      // binding `gather_kernel` PSO and buffers, because `ensure_row_contiguous`
      // invokes MLX `copy_gpu` on the shared CommandEncoder (which overwrites
      // the active PSO and buffer bindings!).
      std::vector<mlx::core::array> sw_arrs;
      std::vector<mlx::core::array> ssc_arrs;
      std::vector<mlx::core::array> sbi_arrs;
      sw_arrs.reserve(static_cast<size_t>(k));
      if (!is_quantized_) {
        for (int i = 0; i < k; ++i) {
          sw_arrs.push_back(ensure_row_contiguous(inputs[6 + chunk_start + i], enc));
        }
      } else {
        ssc_arrs.reserve(static_cast<size_t>(k));
        sbi_arrs.reserve(static_cast<size_t>(k));
        for (int i = 0; i < k; ++i) {
          const int sidx = chunk_start + i;
          sw_arrs.push_back(ensure_row_contiguous(inputs[6 + sidx], enc));
          ssc_arrs.push_back(ensure_row_contiguous(inputs[6 + num_shards_ + sidx], enc));
          if (has_biases_) {
            sbi_arrs.push_back(ensure_row_contiguous(inputs[6 + 2 * num_shards_ + sidx], enc));
          } else {
            sbi_arrs.push_back(ssc_arrs.back());
          }
        }
        gp.packed_row_bytes = sw_arrs[0].shape(1) * 4; // uint32 words -> bytes
        gp.groups_per_row = ssc_arrs[0].shape(1);
      }

      enc.set_compute_pipeline_state(gather_kernel);
      enc.set_input_array(out_rows, 0);
      enc.set_output_array(out_embeds, 1);
      enc.set_bytes(chunk_offs, 9, 2);
      enc.set_input_array(w_scale, 3);

      if (!is_quantized_) {
        for (int i = 0; i < 8; ++i) {
          enc.set_input_array(sw_arrs[static_cast<size_t>(i < k ? i : 0)], 4 + i);
        }
        enc.set_bytes(gp, 12);
      } else {
        for (int i = 0; i < 8; ++i) {
          const size_t slot = static_cast<size_t>(i < k ? i : 0);
          enc.set_input_array(sw_arrs[slot], 4 + i);
          enc.set_input_array(ssc_arrs[slot], 12 + i);
          enc.set_input_array(sbi_arrs[slot], 20 + i);
        }
        enc.set_bytes(gp, 28);
      }

      enc.dispatch_threadgroups(
          MTL::Size(static_cast<NS::UInteger>(total_entries), 1, 1),
          MTL::Size(64, 1, 1));
    }
  }

 private:
  std::vector<int64_t> shard_offsets_;
  int num_shards_;
  int ngram_size_;
  int heads_per_ngram_;
  int head_dim_;
  int64_t ple_eos_token_id_;
  bool is_quantized_;
  int bits_;
  int group_size_;
  bool has_biases_;
  bool has_weight_scale_;
};

// ============================================================================
// 14. Metal 3.2 Fused Single-Launch DFlash2 CandidateSelector (Task 4)
// ============================================================================

struct DFlashSelectParamsHost {
  int32_t B;
  int32_t P;
  int32_t C;
  int32_t R;
  int32_t V;
  int32_t _pad0;
};

class RumlxDFlashSelectPrimitive final : public RumlxMetalPrimitive {
 public:
  explicit RumlxDFlashSelectPrimitive(mlx::core::Stream stream)
      : RumlxMetalPrimitive(stream) {}

  const char* name() const override {
    return "RumlxDFlashSelect";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int B = inputs[0].shape(0);
    const int P = inputs[0].shape(1);
    const int C = inputs[0].shape(2);
    return {
        mlx::core::Shape{B, P},
        mlx::core::Shape{B, P, C},
        mlx::core::Shape{B, P},
    };
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return dynamic_cast<const RumlxDFlashSelectPrimitive*>(&other) != nullptr;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    validate_dflash_select_inputs(
        inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5],
        inputs[6], inputs[7], "[RumlxDFlashSelect]");

    auto& enc = command_encoder();
    std::vector<mlx::core::array> ins;
    ins.reserve(inputs.size());
    for (const auto& arr : inputs) {
      ins.push_back(ensure_row_contiguous(arr, enc));
    }
    for (auto& out : outputs) {
      allocate_output(out);
    }

    const int B = ins[0].shape(0);
    const int P = ins[0].shape(1);
    const int C = ins[0].shape(2);
    const int R = ins[2].shape(2);
    const int V = ins[4].shape(0);
    if (B == 0 || P == 0 || C == 0 || R == 0 || V == 0) {
      return;
    }
    if (C > 32) {
      throw std::invalid_argument(
          "RumlxDFlashSelect supports at most C <= 32 candidates");
    }

    const char* dt_tag = metal_float_dtype_tag(ins[2].dtype());
    const std::string kname = std::string("rumlx_dflash2_select_") + dt_tag;
    auto* kernel = get_kernel("rumlx_mlx_base", kname);

    DFlashSelectParamsHost params{};
    params.B = B;
    params.P = P;
    params.C = C;
    params.R = R;
    params.V = V;

    enc.set_compute_pipeline_state(kernel);
    for (int i = 0; i < 8; ++i) {
      enc.set_input_array(ins[i], i);
    }
    enc.set_output_array(outputs[0], 8);
    enc.set_output_array(outputs[1], 9);
    enc.set_output_array(outputs[2], 10);
    enc.set_bytes(params, 11);

    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(B), 1, 1),
        MTL::Size(32, 16, 1));
  }
};

// ============================================================================
// 15. Metal 3.2 Zero-Copy In-Place Ring-Cache DFlash2 Block Attention (Task 4)
// ============================================================================

struct DFlashBlockAttnParamsHost {
  int32_t B_batch;
  int32_t H;
  int32_t KV;
  int32_t B_blk;
  int32_t C;
  int32_t D;
  float scale;
  int32_t _pad0;
  int64_t rk_s0;
  int64_t rk_s1;
  int64_t rk_s2;
  int64_t rv_s0;
  int64_t rv_s1;
  int64_t rv_s2;
};

class RumlxDFlashBlockAttnPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxDFlashBlockAttnPrimitive(mlx::core::Stream stream, float scale)
      : RumlxMetalPrimitive(stream), scale_(scale) {}

  const char* name() const override {
    return "RumlxDFlashBlockAttn";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[0].shape()};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxDFlashBlockAttnPrimitive*>(&other);
    return o != nullptr && scale_ == o->scale_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    validate_dflash_block_attn_inputs(
        inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5],
        "[RumlxDFlashBlockAttn]");
    const int C = inputs[1].shape(2);
    if (C > 0) {
      if (inputs[1].strides()[0] < 0 || inputs[1].strides()[1] < 0 || inputs[1].strides()[2] < 0 ||
          inputs[2].strides()[0] < 0 || inputs[2].strides()[1] < 0 || inputs[2].strides()[2] < 0) {
        throw std::invalid_argument(
            "[RumlxDFlashBlockAttn] rk/rv strides[0..2] must be non-negative");
      }
    }

    auto& enc = command_encoder();
    mlx::core::array q = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array rk = (C > 0 && inputs[1].ndim() == 4 && inputs[1].strides()[3] == 1)
        ? inputs[1]
        : (C > 0 ? ensure_row_contiguous(inputs[1], enc)
                 : ensure_row_contiguous(inputs[3], enc));
    mlx::core::array rv = (C > 0 && inputs[2].ndim() == 4 && inputs[2].strides()[3] == 1)
        ? inputs[2]
        : (C > 0 ? ensure_row_contiguous(inputs[2], enc)
                 : ensure_row_contiguous(inputs[4], enc));
    mlx::core::array pk = ensure_row_contiguous(inputs[3], enc);
    mlx::core::array pv = ensure_row_contiguous(inputs[4], enc);
    mlx::core::array mask = ensure_row_contiguous(inputs[5], enc);

    mlx::core::array& out = outputs[0];
    allocate_output(out);

    const int B_batch = q.shape(0);
    const int H = q.shape(1);
    const int B_blk = q.shape(2);
    const int D = q.shape(3);
    const int KV = pk.shape(1);
    const size_t expected_mask_elems = static_cast<size_t>(B_batch) *
        static_cast<size_t>(B_blk) * static_cast<size_t>(C + B_blk);
    if (mask.data_size() != expected_mask_elems) {
      throw std::invalid_argument(
          "[RumlxDFlashBlockAttn] mask physical element count mismatch");
    }
    if (B_batch == 0 || H == 0 || B_blk == 0 || D == 0) {
      return;
    }

    const bool use_d256 = (D <= 256);
    const char* dt_tag = metal_float_dtype_tag(q.dtype());
    const std::string kname = std::string("rumlx_dflash_block_attention_") +
        (use_d256 ? "d256_" : "d512_") + dt_tag;
    auto* kernel = get_kernel("rumlx_mlx_base", kname);

    DFlashBlockAttnParamsHost p{};
    p.B_batch = B_batch;
    p.H = H;
    p.KV = KV;
    p.B_blk = B_blk;
    p.C = C;
    p.D = D;
    p.scale = scale_;
    p.rk_s0 = (C > 0) ? rk.strides()[0] : 0;
    p.rk_s1 = (C > 0) ? rk.strides()[1] : 0;
    p.rk_s2 = (C > 0) ? rk.strides()[2] : 0;
    p.rv_s0 = (C > 0) ? rv.strides()[0] : 0;
    p.rv_s1 = (C > 0) ? rv.strides()[1] : 0;
    p.rv_s2 = (C > 0) ? rv.strides()[2] : 0;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(q, 0);
    enc.set_input_array(rk, 1);
    enc.set_input_array(rv, 2);
    enc.set_input_array(pk, 3);
    enc.set_input_array(pv, 4);
    enc.set_input_array(mask, 5);
    enc.set_output_array(out, 6);
    enc.set_bytes(p, 7);

    const NS::UInteger stripes = use_d256 ? 16 : 8;
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(H),
                  static_cast<NS::UInteger>(B_blk),
                  static_cast<NS::UInteger>(B_batch)),
        MTL::Size(32, stripes, 1));
  }

 private:
  float scale_;
};

// ============================================================================
// 16. Metal 3.2 Exact Top-K Indices + Values Primitive (`rumlx_topk_indices`)
// ============================================================================

struct TopkIndicesParamsHost {
  int32_t R;
  int32_t V;
  int32_t K;
  int32_t chunks;
};

static void validate_topk_indices_inputs(
    const mlx::core::array& x,
    int k,
    const char* ctx) {
  if (x.ndim() < 1) {
    throw std::invalid_argument(std::string(ctx) + ": input must have ndim >= 1");
  }
  const auto dt = x.dtype();
  if (dt != mlx::core::bfloat16 && dt != mlx::core::float16 && dt != mlx::core::float32) {
    throw std::invalid_argument(
        std::string(ctx) + ": input dtype must be bfloat16, float16, or float32");
  }
  const int V = x.shape().back();
  if (V <= 0) {
    throw std::invalid_argument(std::string(ctx) + ": last dim V must be > 0");
  }
  if (k <= 0 || k > 64 || k > V) {
    throw std::invalid_argument(
        std::string(ctx) + ": k must satisfy 1 <= k <= min(64, V)");
  }
}

class RumlxTopkIndicesPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxTopkIndicesPrimitive(mlx::core::Stream stream, int k)
      : RumlxMetalPrimitive(stream), k_(k) {}

  const char* name() const override {
    return "RumlxTopkIndices";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto sh = inputs[0].shape();
    sh.back() = k_;
    return {sh, sh};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxTopkIndicesPrimitive*>(&other);
    return o != nullptr && k_ == o->k_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    validate_topk_indices_inputs(inputs[0], k_, "[RumlxTopkIndices]");
    auto& enc = command_encoder();
    mlx::core::array x = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array& out_idxs = outputs[0];
    mlx::core::array& out_vals = outputs[1];
    allocate_output(out_idxs);
    allocate_output(out_vals);

    const int V = x.shape().back();
    const size_t total_elems = x.size();
    if (total_elems == 0) {
      return;
    }
    const int R = static_cast<int>(total_elems / static_cast<size_t>(V));
    const char* dt_tag = metal_float_dtype_tag(x.dtype());
    auto* k1 = get_kernel("rumlx_mlx_base", std::string("rumlx_topk_stage1_") + dt_tag);

    int chunks = 1;
    if (V > 2048) {
      int target = std::max(4, std::min(64, (128 + R - 1) / R));
      const int max_by_v = std::max(1, (V + 255) / 256);
      const int max_by_k = std::max(1, 16384 / k_);
      chunks = std::max(1, std::min({target, max_by_v, max_by_k}));
    }

    TopkIndicesParamsHost p{};
    p.R = R;
    p.V = V;
    p.K = k_;
    p.chunks = chunks;

    if (chunks == 1) {
      enc.set_compute_pipeline_state(k1);
      enc.set_input_array(x, 0);
      enc.set_output_array(out_idxs, 1);
      enc.set_output_array(out_vals, 2);
      enc.set_bytes(p, 3);
      enc.dispatch_threadgroups(
          MTL::Size(1, static_cast<NS::UInteger>(R), 1),
          MTL::Size(32, 8, 1));
    } else {
      mlx::core::array tmp_idxs(
          mlx::core::Shape{R, chunks * k_}, mlx::core::int32, nullptr, {});
      mlx::core::array tmp_vals(
          mlx::core::Shape{R, chunks * k_}, mlx::core::float32, nullptr, {});
      tmp_idxs.set_data(mlx::core::allocator::malloc(tmp_idxs.nbytes()));
      tmp_vals.set_data(mlx::core::allocator::malloc(tmp_vals.nbytes()));
      enc.add_temporary(tmp_idxs);
      enc.add_temporary(tmp_vals);

      enc.set_compute_pipeline_state(k1);
      enc.set_input_array(x, 0);
      enc.set_output_array(tmp_idxs, 1);
      enc.set_output_array(tmp_vals, 2);
      enc.set_bytes(p, 3);
      enc.dispatch_threadgroups(
          MTL::Size(static_cast<NS::UInteger>(chunks),
                    static_cast<NS::UInteger>(R),
                    1),
          MTL::Size(32, 8, 1));

      enc.barrier();

      auto* k2 = get_kernel("rumlx_mlx_base", "rumlx_topk_stage2_f32");
      enc.set_compute_pipeline_state(k2);
      enc.set_input_array(tmp_idxs, 0);
      enc.set_input_array(tmp_vals, 1);
      enc.set_output_array(out_idxs, 2);
      enc.set_output_array(out_vals, 3);
      enc.set_bytes(p, 4);
      enc.dispatch_threadgroups(
          MTL::Size(static_cast<NS::UInteger>(R), 1, 1),
          MTL::Size(32, 8, 1));
    }
  }

 private:
  int k_;
};

// ============================================================================
// 17. Metal 3.2 GGUF -> MDGG0001 Three-Plane GPU Repacker (Phase 2 Task 5)
// ============================================================================

struct RumlxGgufFormatHost {
  uint32_t block_elements;
  uint32_t block_bytes;
  uint32_t plane0_bytes;
  uint32_t plane1_bytes;
  uint32_t meta_bytes;
  uint32_t meta_groups;
};

constexpr uint32_t kGgufFmtCount = 55u;
constexpr uint32_t kGgufTileRows = 64u;

constexpr RumlxGgufFormatHost kGgufFormatsHost[kGgufFmtCount] = {
    {256, 144, 16, 0, 16, 8},   // 0: Q4_K
    {256, 136, 16, 0, 8, 8},    // 1: IQ4_XS
    {32, 18, 16, 0, 2, 1},      // 2: IQ4_NL
    {256, 176, 16, 4, 16, 8},   // 3: Q5_K
    {256, 210, 16, 8, 20, 8},   // 4: Q6_K
    {256, 110, 8, 4, 16, 8},    // 5: Q3_K
    {32, 34, 32, 0, 2, 1},      // 6: Q8_0
    {256, 110, 16, 0, 2, 8},    // 7: IQ3_S
    {256, 84, 8, 0, 20, 8},     // 8: Q2_K
    {256, 98, 8, 4, 2, 8},      // 9: IQ3_XXS
    {256, 66, 8, 0, 2, 8},      // 10: IQ2_XXS
    {256, 74, 8, 1, 2, 8},      // 11: IQ2_XS
    {256, 82, 8, 2, 2, 8},      // 12: IQ2_S
    {256, 50, 4, 2, 2, 8},      // 13: IQ1_S
    {256, 56, 4, 2, 8, 8},      // 14: IQ1_M
    {32, 18, 16, 0, 2, 1},      // 15: Q4_0
    {32, 20, 16, 0, 4, 1},      // 16: Q4_1
    {32, 17, 16, 0, 1, 1},      // 17: MXFP4
    {128, 34, 8, 0, 2, 4},      // 18: PQ2_0
    {32, 12, 8, 0, 4, 1},       // 19: AF2G32
    {64, 20, 8, 0, 4, 2},       // 20: AF2G64
    {128, 36, 8, 0, 4, 4},      // 21: AF2G128
    {32, 16, 8, 4, 4, 1},       // 22: AF3G32
    {64, 28, 8, 4, 4, 2},       // 23: AF3G64
    {128, 52, 8, 4, 4, 4},      // 24: AF3G128
    {32, 20, 16, 0, 4, 1},      // 25: AF4G32
    {64, 36, 16, 0, 4, 2},      // 26: AF4G64
    {128, 68, 16, 0, 4, 4},     // 27: AF4G128
    {32, 24, 16, 4, 4, 1},      // 28: AF5G32
    {64, 44, 16, 4, 4, 2},      // 29: AF5G64
    {128, 84, 16, 4, 4, 4},     // 30: AF5G128
    {32, 28, 16, 8, 4, 1},      // 31: AF6G32
    {64, 52, 16, 8, 4, 2},      // 32: AF6G64
    {128, 100, 16, 8, 4, 4},    // 33: AF6G128
    {32, 36, 32, 0, 4, 1},      // 34: AF8G32
    {64, 68, 32, 0, 4, 2},      // 35: AF8G64
    {128, 132, 32, 0, 4, 4},    // 36: AF8G128
    {256, 148, 16, 0, 20, 8},   // 37: NVFP4
    {256, 260, 32, 0, 4, 8},    // 38: FP8
    {32, 22, 16, 4, 2, 1},      // 39: Q5_0
    {32, 24, 16, 4, 4, 1},      // 40: Q5_1
    {256, 512, 64, 0, 4, 8},    // 41: BF16
    {256, 512, 64, 0, 4, 8},    // 42: F16
    {64, 18, 8, 0, 2, 2},       // 43: Q2_0
    {64, 40, 16, 0, 8, 2},      // 44: NVFP4_64
    {32, 33, 32, 0, 1, 1},      // 45: MXFP8
    {64, 128, 64, 0, 4, 2},     // 46: BF16_64
    {64, 128, 64, 0, 4, 2},     // 47: F16_64
    {128, 132, 32, 0, 4, 4},    // 48: FP8_128
    {32, 20, 16, 0, 4, 1},      // 49: ZP4G32
    {64, 36, 16, 0, 4, 2},      // 50: ZP4G64
    {128, 68, 16, 0, 4, 4},     // 51: ZP4G128
    {32, 36, 32, 0, 4, 1},      // 52: ZP8G32
    {64, 68, 32, 0, 4, 2},      // 53: ZP8G64
    {128, 132, 32, 0, 4, 4},    // 54: ZP8G128
};

struct GgufRepackParamsHost {
  uint32_t rows;
  uint32_t input_size;
  uint32_t fmt;
  uint32_t src_row_bytes;
};
static_assert(sizeof(GgufRepackParamsHost) == 16, "GgufRepackParamsHost must be 16 bytes");

static uint32_t validate_gguf_repack_inputs(
    const mlx::core::array& src,
    uint32_t rows,
    uint32_t input_size,
    uint32_t fmt,
    const char* ctx) {
  if (fmt >= kGgufFmtCount) {
    throw std::invalid_argument(std::string(ctx) + ": unsupported GGUF format id");
  }
  if (src.ndim() != 2) {
    throw std::invalid_argument(std::string(ctx) + ": src must be 2-D uint8 [rows, src_row_bytes]");
  }
  if (src.dtype() != mlx::core::uint8) {
    throw std::invalid_argument(std::string(ctx) + ": src dtype must be uint8");
  }
  if (src.strides()[0] < 0 || src.strides()[1] < 0) {
    throw std::invalid_argument(std::string(ctx) + ": src strides must be non-negative");
  }
  if (rows == 0 || (rows % kGgufTileRows) != 0) {
    throw std::invalid_argument(std::string(ctx) + ": rows must be a positive multiple of 64");
  }
  const RumlxGgufFormatHost& f = kGgufFormatsHost[fmt];
  if (input_size == 0 || (input_size % 32u) != 0 || (input_size % f.block_elements) != 0) {
    throw std::invalid_argument(
        std::string(ctx) + ": input_size must be positive and divisible by 32 and block_elements");
  }
  const uint32_t groups = input_size / 32u;
  if ((groups % f.meta_groups) != 0) {
    throw std::invalid_argument(
        std::string(ctx) + ": input_size / 32 must be divisible by meta_groups");
  }
  const uint64_t expected_row_bytes_u64 =
      static_cast<uint64_t>(input_size / f.block_elements) * static_cast<uint64_t>(f.block_bytes);
  if (expected_row_bytes_u64 == 0 ||
      expected_row_bytes_u64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    throw std::invalid_argument(std::string(ctx) + ": src_row_bytes overflow");
  }
  const uint32_t expected_row_bytes = static_cast<uint32_t>(expected_row_bytes_u64);
  if (rows > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) ||
      static_cast<uint32_t>(src.shape(0)) != rows ||
      static_cast<uint32_t>(src.shape(1)) != expected_row_bytes) {
    throw std::invalid_argument(
        std::string(ctx) + ": src shape does not match [rows, expected_row_bytes]");
  }
  const uint64_t total_threads = static_cast<uint64_t>(rows) * static_cast<uint64_t>(groups);
  if (total_threads == 0 || total_threads > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    throw std::invalid_argument(std::string(ctx) + ": rows * (input_size / 32) overflows uint32");
  }
  const uint64_t p0_bytes = total_threads * static_cast<uint64_t>(f.plane0_bytes);
  const uint64_t p1_bytes = total_threads * static_cast<uint64_t>(f.plane1_bytes);
  const uint64_t meta_bytes =
      (total_threads / static_cast<uint64_t>(f.meta_groups)) * static_cast<uint64_t>(f.meta_bytes);
  const uint64_t max_buf = static_cast<uint64_t>(std::numeric_limits<size_t>::max() / 2);
  if (p0_bytes > max_buf || p1_bytes > max_buf || meta_bytes > max_buf) {
    throw std::invalid_argument(std::string(ctx) + ": output plane byte size overflow");
  }
  return expected_row_bytes;
}

static std::vector<mlx::core::Shape> gguf_repack_output_shapes(
    uint32_t rows,
    uint32_t input_size,
    uint32_t fmt) {
  const RumlxGgufFormatHost& f = kGgufFormatsHost[fmt];
  const int tiles = static_cast<int>(rows / kGgufTileRows);
  const int groups = static_cast<int>(input_size / 32u);
  const int meta_units = static_cast<int>((input_size / 32u) / f.meta_groups);
  mlx::core::Shape p0_shape{tiles, groups, static_cast<int>(kGgufTileRows), static_cast<int>(f.plane0_bytes)};
  mlx::core::Shape p1_shape = (f.plane1_bytes > 0u)
      ? mlx::core::Shape{tiles, groups, static_cast<int>(kGgufTileRows), static_cast<int>(f.plane1_bytes)}
      : mlx::core::Shape{1};
  mlx::core::Shape meta_shape{tiles, meta_units, static_cast<int>(kGgufTileRows), static_cast<int>(f.meta_bytes)};
  return {std::move(p0_shape), std::move(p1_shape), std::move(meta_shape)};
}

class RumlxGgufRepackPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxGgufRepackPrimitive(
      mlx::core::Stream stream,
      uint32_t rows,
      uint32_t input_size,
      uint32_t fmt,
      uint32_t src_row_bytes)
      : RumlxMetalPrimitive(stream),
        rows_(rows),
        input_size_(input_size),
        fmt_(fmt),
        src_row_bytes_(src_row_bytes) {}

  const char* name() const override {
    return "RumlxGgufRepack";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& /*inputs*/) override {
    return gguf_repack_output_shapes(rows_, input_size_, fmt_);
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxGgufRepackPrimitive*>(&other);
    return o != nullptr && rows_ == o->rows_ && input_size_ == o->input_size_ &&
           fmt_ == o->fmt_ && src_row_bytes_ == o->src_row_bytes_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    const uint32_t checked_row_bytes =
        validate_gguf_repack_inputs(inputs[0], rows_, input_size_, fmt_, "[RumlxGgufRepack]");
    if (checked_row_bytes != src_row_bytes_) {
      throw std::invalid_argument("[RumlxGgufRepack] src_row_bytes mismatch");
    }

    auto& enc = command_encoder();
    // Ensure 16-byte aligned row-contiguous `src` BEFORE binding PSO/buffers, because
    // Q4_K/Q5_K kernels perform 32-bit/128-bit word loads and copy_gpu overwrites PSO state.
    mlx::core::array src = inputs[0];
    if (!src.flags().row_contiguous || (src.offset() % 16 != 0)) {
      mlx::core::array tmp(src.shape(), src.dtype(), nullptr, {});
      mlx::core::copy_gpu(src, tmp, mlx::core::CopyType::General, stream());
      enc.add_temporary(tmp);
      src = std::move(tmp);
    }

    mlx::core::array& out_plane0 = outputs[0];
    mlx::core::array& out_plane1 = outputs[1];
    mlx::core::array& out_meta = outputs[2];
    allocate_output(out_plane0);
    allocate_output(out_plane1);
    allocate_output(out_meta);

    auto* kernel = get_kernel("rumlx_mlx_base", "rumlx_gguf_repack");

    GgufRepackParamsHost p{};
    p.rows = rows_;
    p.input_size = input_size_;
    p.fmt = fmt_;
    p.src_row_bytes = src_row_bytes_;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(src, 0);
    enc.set_output_array(out_plane0, 1);
    enc.set_output_array(out_plane1, 2);
    enc.set_output_array(out_meta, 3);
    enc.set_bytes(p, 4);

    const NS::UInteger total_threads =
        static_cast<NS::UInteger>(rows_) * static_cast<NS::UInteger>(input_size_ / 32u);
    const NS::UInteger tg = std::min<NS::UInteger>(256, total_threads);
    enc.dispatch_threads(MTL::Size(total_threads, 1, 1), MTL::Size(tg, 1, 1));
  }

 private:
  uint32_t rows_;
  uint32_t input_size_;
  uint32_t fmt_;
  uint32_t src_row_bytes_;
};

// ============================================================================
// 17. On-the-fly GGUF MDGG0001 Linear Compute Primitives (Task 6)
//     mode 0: gguf_column          (Metal 3.2 base, M=1..=2)
//     mode 1: gguf_sgmatrix        (Metal 3.2 base, universal M1-M6)
//     mode 2: gguf_staged_nax      (Metal 4.0 NAX plural execution_simdgroups<4>)
//     mode 3: gguf_staged_nax_int8 (Metal 4.0 NAX INT8 Prefill, STRICT whitelist)
// ============================================================================

struct RumlxGgufLinearParamsHost {
  uint32_t rows;
  uint32_t input_size;
  uint32_t output_size;
  uint32_t _pad;
};
static_assert(sizeof(RumlxGgufLinearParamsHost) == 16, "RumlxGgufLinearParamsHost must be 16 bytes");

struct RumlxMoeGgufScanParamsHost {
  uint32_t m_sorted;
  uint32_t num_experts;
  uint32_t tile_m;
  uint32_t max_tiles;
};
static_assert(sizeof(RumlxMoeGgufScanParamsHost) == 16, "RumlxMoeGgufScanParamsHost must be 16 bytes");

struct RumlxMoeGgufParamsHost {
  uint32_t m_sorted;
  uint32_t num_experts;
  uint32_t input_size;
  uint32_t output_size;
  uint64_t expert_stride_p0;
  uint64_t expert_stride_p1;
  uint64_t expert_stride_meta;
  uint32_t x_rows;
  uint32_t _pad;
};
static_assert(sizeof(RumlxMoeGgufParamsHost) == 48, "RumlxMoeGgufParamsHost must be 48 bytes");

struct RumlxGgufEmbedParamsHost {
  uint32_t rows;
  uint32_t vocab_size;
  uint32_t embed_dim;
  uint32_t row_bytes;
};
static_assert(sizeof(RumlxGgufEmbedParamsHost) == 16, "RumlxGgufEmbedParamsHost must be 16 bytes");

static bool is_gguf_int8_prefill_whitelisted(uint32_t fmt) {
  // Strictly Q8_0 (6), AF4G64 (26), AF5G64 (29), AF8G64 (35).
  return fmt == 6u || fmt == 26u || fmt == 29u || fmt == 35u;
}

static void check_non_negative_strides(const mlx::core::array& arr, const char* tag, const char* ctx) {
  for (auto st : arr.strides()) {
    if (st < 0) {
      throw std::invalid_argument(std::string(ctx) + ": negative stride in " + tag);
    }
  }
  if (arr.offset() < 0) {
    throw std::invalid_argument(std::string(ctx) + ": negative offset in " + tag);
  }
}

static uint32_t validate_gguf_linear_inputs(
    const mlx::core::array& x,
    const mlx::core::array& plane0,
    const mlx::core::array& plane1,
    const mlx::core::array& meta,
    const mlx::core::array& bias,
    uint32_t out_features,
    uint32_t in_features,
    uint32_t fmt,
    bool has_bias,
    int mode,
    const char* ctx) {
  if (fmt >= kGgufFmtCount) {
    throw std::invalid_argument(std::string(ctx) + ": unsupported GGUF format id");
  }
  if (mode < 0 || mode > 3) {
    throw std::invalid_argument(std::string(ctx) + ": invalid gguf linear mode (expected 0..3)");
  }
  if (mode == 3 && !is_gguf_int8_prefill_whitelisted(fmt)) {
    throw std::invalid_argument(
        std::string(ctx) +
        ": INT8 Prefill is strictly whitelisted for Q8_0/AF4G64/AF5G64/AF8G64 only");
  }
  if (x.ndim() < 1) {
    throw std::invalid_argument(std::string(ctx) + ": x must have ndim >= 1 (0-D forbidden)");
  }
  (void)metal_float_dtype_tag(x.dtype());
  check_non_negative_strides(x, "x", ctx);
  check_non_negative_strides(plane0, "plane0", ctx);
  check_non_negative_strides(plane1, "plane1", ctx);
  check_non_negative_strides(meta, "meta", ctx);

  if (out_features == 0 || (out_features % kGgufTileRows) != 0) {
    throw std::invalid_argument(
        std::string(ctx) + ": out_features must be a positive multiple of 64");
  }
  const RumlxGgufFormatHost& f = kGgufFormatsHost[fmt];
  if (in_features == 0 || (in_features % 32u) != 0 || (in_features % f.block_elements) != 0) {
    throw std::invalid_argument(
        std::string(ctx) + ": in_features must be positive and divisible by 32 and block_elements");
  }
  if (mode == 3 && (in_features % 64u) != 0) {
    throw std::invalid_argument(std::string(ctx) + ": INT8 Prefill requires in_features % 64 == 0");
  }
  const uint32_t groups = in_features / 32u;
  if ((groups % f.meta_groups) != 0) {
    throw std::invalid_argument(
        std::string(ctx) + ": in_features / 32 must be divisible by meta_groups");
  }
  if (x.shape(-1) != static_cast<int>(in_features)) {
    throw std::invalid_argument(std::string(ctx) + ": x.shape(-1) != in_features");
  }

  const uint64_t m_u64 = static_cast<uint64_t>(x.size()) / static_cast<uint64_t>(in_features);
  if (m_u64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    throw std::invalid_argument(std::string(ctx) + ": M overflows uint32");
  }
  const uint32_t M = static_cast<uint32_t>(m_u64);
  if (mode == 0 && M > 2u) {
    throw std::invalid_argument(std::string(ctx) + ": gguf_column only supports M <= 2");
  }

  const int tiles = static_cast<int>(out_features / kGgufTileRows);
  const int g_int = static_cast<int>(groups);
  const int mu_int = static_cast<int>(groups / f.meta_groups);
  if (plane0.ndim() != 4 || plane0.dtype() != mlx::core::uint8 ||
      plane0.shape(0) != tiles || plane0.shape(1) != g_int ||
      plane0.shape(2) != static_cast<int>(kGgufTileRows) ||
      plane0.shape(3) != static_cast<int>(f.plane0_bytes)) {
    throw std::invalid_argument(std::string(ctx) + ": plane0 shape/dtype mismatch");
  }
  if (f.plane1_bytes > 0u) {
    if (plane1.ndim() != 4 || plane1.dtype() != mlx::core::uint8 ||
        plane1.shape(0) != tiles || plane1.shape(1) != g_int ||
        plane1.shape(2) != static_cast<int>(kGgufTileRows) ||
        plane1.shape(3) != static_cast<int>(f.plane1_bytes)) {
      throw std::invalid_argument(std::string(ctx) + ": plane1 shape/dtype mismatch");
    }
  }
  if (meta.ndim() != 4 || meta.dtype() != mlx::core::uint8 ||
      meta.shape(0) != tiles || meta.shape(1) != mu_int ||
      meta.shape(2) != static_cast<int>(kGgufTileRows) ||
      meta.shape(3) != static_cast<int>(f.meta_bytes)) {
    throw std::invalid_argument(std::string(ctx) + ": meta shape/dtype mismatch");
  }
  if (has_bias) {
    check_non_negative_strides(bias, "bias", ctx);
    if (bias.ndim() != 1 || bias.dtype() != x.dtype() ||
        bias.shape(0) != static_cast<int>(out_features)) {
      throw std::invalid_argument(
          std::string(ctx) + ": bias must be 1-D [out_features] matching x.dtype()");
    }
  }
  return M;
}

class RumlxGgufLinearPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxGgufLinearPrimitive(
      mlx::core::Stream stream,
      uint32_t out_features,
      uint32_t in_features,
      uint32_t fmt,
      bool has_bias,
      int mode)
      : RumlxMetalPrimitive(stream),
        out_features_(out_features),
        in_features_(in_features),
        fmt_(fmt),
        has_bias_(has_bias),
        mode_(mode) {}

  const char* name() const override {
    return "RumlxGgufLinear";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto s = inputs[0].shape();
    s.back() = static_cast<int>(out_features_);
    return {std::move(s)};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxGgufLinearPrimitive*>(&other);
    return o != nullptr && out_features_ == o->out_features_ &&
           in_features_ == o->in_features_ && fmt_ == o->fmt_ &&
           has_bias_ == o->has_bias_ && mode_ == o->mode_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    const uint32_t M = validate_gguf_linear_inputs(
        inputs[0], inputs[1], inputs[2], inputs[3], inputs[4],
        out_features_, in_features_, fmt_, has_bias_, mode_, "[RumlxGgufLinear]");

    auto& enc = command_encoder();
    auto& out = outputs[0];
    allocate_output(out);
    if (M == 0u) {
      return;
    }

    // Prepare ALL contiguous / 16-byte aligned inputs BEFORE binding PSO!
    auto x = ensure_row_contiguous_aligned16(inputs[0], enc);
    auto p0 = ensure_row_contiguous_aligned16(inputs[1], enc);
    const RumlxGgufFormatHost& f = kGgufFormatsHost[fmt_];
    auto p1 = (f.plane1_bytes > 0u) ? ensure_row_contiguous_aligned16(inputs[2], enc) : p0;
    auto meta = ensure_row_contiguous_aligned16(inputs[3], enc);
    auto bias = has_bias_ ? ensure_row_contiguous(inputs[4], enc) : x;

    const char* dt_tag = metal_float_dtype_tag(x.dtype());
    const char* lib_name = (mode_ >= 2) ? "rumlx_mlx_nax" : "rumlx_mlx_base";
    std::string base_name;
    if (mode_ == 0) {
      base_name = std::string("rumlx_gguf_column_") + dt_tag;
    } else if (mode_ == 1) {
      base_name = std::string("rumlx_gguf_sgmatrix_") + dt_tag;
    } else if (mode_ == 2) {
      base_name = std::string(M < 32u ? "rumlx_gguf_staged_nax_m16_" : "rumlx_gguf_staged_nax_m32_") + dt_tag;
    } else {
      base_name = std::string("rumlx_gguf_staged_nax_int8_") + dt_tag;
    }

    const uint32_t fmt_val = fmt_;
    const bool bias_val = has_bias_;
    const std::string hash_name =
        base_name + "_f" + std::to_string(fmt_val) + (bias_val ? "_b1" : "_b0");
    mlx::core::metal::MTLFCList fcs = {
        {&fmt_val, MTL::DataTypeUInt, 0},
        {&bias_val, MTL::DataTypeBool, 1},
    };
    auto* kernel = get_kernel_fc(lib_name, base_name, hash_name, fcs);

    RumlxGgufLinearParamsHost p{};
    p.rows = M;
    p.input_size = in_features_;
    p.output_size = out_features_;
    p._pad = 0u;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_input_array(p0, 1);
    enc.set_input_array(p1, 2);
    enc.set_input_array(meta, 3);
    enc.set_input_array(bias, 4);
    enc.set_output_array(out, 5);
    enc.set_bytes(p, 6);

    if (mode_ == 0) {
      const NS::UInteger gx = static_cast<NS::UInteger>(out_features_ / 32u);
      enc.dispatch_threadgroups(MTL::Size(gx, 1, 1), MTL::Size(256, 1, 1));
    } else if (mode_ == 1) {
      const NS::UInteger gx = static_cast<NS::UInteger>(out_features_ / 64u);
      const NS::UInteger gy = static_cast<NS::UInteger>((M + 15u) / 16u);
      enc.dispatch_threadgroups(MTL::Size(gx, gy, 1), MTL::Size(128, 1, 1));
    } else if (mode_ == 2) {
      const uint32_t tm = (M < 32u) ? 16u : 32u;
      const NS::UInteger gx = static_cast<NS::UInteger>(out_features_ / 64u);
      const NS::UInteger gy = static_cast<NS::UInteger>((M + tm - 1u) / tm);
      enc.dispatch_threadgroups(MTL::Size(gx, gy, 1), MTL::Size(128, 1, 1));
    } else {
      const NS::UInteger gx = static_cast<NS::UInteger>(out_features_ / 64u);
      const NS::UInteger gy = static_cast<NS::UInteger>((M + 31u) / 32u);
      enc.dispatch_threadgroups(MTL::Size(gx, gy, 1), MTL::Size(128, 1, 1));
    }
  }

 private:
  uint32_t out_features_;
  uint32_t in_features_;
  uint32_t fmt_;
  bool has_bias_;
  int mode_;
};

// ============================================================================
// 18. On-the-fly GGUF MoE 16-Row Single-Expert Primitive (Task 6)
//     Zero-copy 1-expert views (`GgufOneExpertViews`) bypass 50 MiB Flush!
// ============================================================================

static void validate_moe_gguf_inputs(
    const mlx::core::array& x,
    const mlx::core::array& p0_view,
    const mlx::core::array& p1_view,
    const mlx::core::array& meta_view,
    const mlx::core::array& sorted_indices,
    const mlx::core::array& row_map,
    uint32_t num_experts,
    uint32_t out_features,
    uint32_t in_features,
    uint32_t fmt,
    uint64_t expert_stride_p0,
    uint64_t expert_stride_p1,
    uint64_t expert_stride_meta,
    bool use_row_map,
    const char* ctx,
    uint32_t* out_m_sorted,
    uint32_t* out_x_rows) {
  if (fmt >= kGgufFmtCount) {
    throw std::invalid_argument(std::string(ctx) + ": unsupported GGUF format id");
  }
  if (num_experts == 0u) {
    throw std::invalid_argument(std::string(ctx) + ": num_experts must be > 0");
  }
  if (out_features == 0u || (out_features % kGgufTileRows) != 0u) {
    throw std::invalid_argument(std::string(ctx) + ": out_features must be a positive multiple of 64");
  }
  const RumlxGgufFormatHost& f = kGgufFormatsHost[fmt];
  if (in_features == 0u || (in_features % 32u) != 0u || (in_features % f.block_elements) != 0u) {
    throw std::invalid_argument(
        std::string(ctx) + ": in_features must be positive and divisible by 32 and block_elements");
  }
  const uint32_t groups = in_features / 32u;
  if ((groups % f.meta_groups) != 0u) {
    throw std::invalid_argument(std::string(ctx) + ": in_features / 32 not divisible by meta_groups");
  }
  if (x.ndim() < 1) {
    throw std::invalid_argument(std::string(ctx) + ": x must have ndim >= 1");
  }
  (void)metal_float_dtype_tag(x.dtype());
  check_non_negative_strides(x, "x", ctx);
  if (x.shape(-1) != static_cast<int>(in_features)) {
    throw std::invalid_argument(std::string(ctx) + ": x.shape(-1) != in_features");
  }

  if (sorted_indices.ndim() != 1 || sorted_indices.dtype() != mlx::core::uint32) {
    throw std::invalid_argument(std::string(ctx) + ": sorted_indices must be 1-D uint32");
  }
  check_non_negative_strides(sorted_indices, "sorted_indices", ctx);
  const uint32_t m_sorted = static_cast<uint32_t>(sorted_indices.shape(0));
  const uint64_t x_rows_u64 = static_cast<uint64_t>(x.size()) / static_cast<uint64_t>(in_features);
  if (x_rows_u64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    throw std::invalid_argument(std::string(ctx) + ": x_rows overflows uint32");
  }
  const uint32_t x_rows = static_cast<uint32_t>(x_rows_u64);
  if (m_sorted > 0u && x_rows == 0u) {
    throw std::invalid_argument(std::string(ctx) + ": x_rows == 0 while m_sorted > 0");
  }
  if (use_row_map) {
    if (row_map.ndim() != 1 || row_map.dtype() != mlx::core::uint32 ||
        static_cast<uint32_t>(row_map.shape(0)) != m_sorted) {
      throw std::invalid_argument(std::string(ctx) + ": row_map must be 1-D uint32 [m_sorted]");
    }
    check_non_negative_strides(row_map, "row_map", ctx);
  } else if (m_sorted > x_rows) {
    throw std::invalid_argument(std::string(ctx) + ": m_sorted > x_rows without row_map");
  }

  const uint64_t exp_p0 = static_cast<uint64_t>(out_features) * static_cast<uint64_t>(groups) *
                          static_cast<uint64_t>(f.plane0_bytes);
  const uint64_t exp_p1 = static_cast<uint64_t>(out_features) * static_cast<uint64_t>(groups) *
                          static_cast<uint64_t>(f.plane1_bytes);
  const uint64_t exp_meta = static_cast<uint64_t>(out_features) *
                            static_cast<uint64_t>(groups / f.meta_groups) *
                            static_cast<uint64_t>(f.meta_bytes);
  if (expert_stride_p0 != exp_p0 || expert_stride_p1 != exp_p1 || expert_stride_meta != exp_meta) {
    throw std::invalid_argument(std::string(ctx) + ": expert stride mismatch");
  }

  auto check_view = [&](const mlx::core::array& v, uint64_t stride, const char* tag) {
    if (v.dtype() != mlx::core::uint8) {
      throw std::invalid_argument(std::string(ctx) + ": " + tag + " must be uint8");
    }
    if (!v.flags().row_contiguous) {
      throw std::invalid_argument(std::string(ctx) + ": " + tag + " must be row-contiguous");
    }
    check_non_negative_strides(v, tag, ctx);
    if ((v.offset() % 16) != 0) {
      throw std::invalid_argument(std::string(ctx) + ": " + tag + " offset must be 16-byte aligned");
    }
    if (stride > 0u && static_cast<uint64_t>(num_experts) >
                           (std::numeric_limits<uint64_t>::max() / stride)) {
      throw std::invalid_argument(std::string(ctx) + ": backing byte size overflow for " + tag);
    }
    const uint64_t need = static_cast<uint64_t>(num_experts) * stride;
    const size_t off = static_cast<size_t>(v.offset());
    const size_t bsz = v.buffer_size();
    if (off > bsz || static_cast<uint64_t>(bsz - off) < need) {
      throw std::invalid_argument(
          std::string(ctx) + ": 1-expert view backing buffer too small for " + tag);
    }
  };
  check_view(p0_view, expert_stride_p0, "p0_view");
  if (f.plane1_bytes > 0u) {
    check_view(p1_view, expert_stride_p1, "p1_view");
  }
  check_view(meta_view, expert_stride_meta, "meta_view");

  if (out_m_sorted) *out_m_sorted = m_sorted;
  if (out_x_rows) *out_x_rows = x_rows;
}

class RumlxMoeGgufPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxMoeGgufPrimitive(
      mlx::core::Stream stream,
      uint32_t num_experts,
      uint32_t out_features,
      uint32_t in_features,
      uint32_t fmt,
      uint64_t expert_stride_p0,
      uint64_t expert_stride_p1,
      uint64_t expert_stride_meta,
      bool use_row_map,
      bool use_nax)
      : RumlxMetalPrimitive(stream),
        num_experts_(num_experts),
        out_features_(out_features),
        in_features_(in_features),
        fmt_(fmt),
        expert_stride_p0_(expert_stride_p0),
        expert_stride_p1_(expert_stride_p1),
        expert_stride_meta_(expert_stride_meta),
        use_row_map_(use_row_map),
        use_nax_(use_nax) {}

  const char* name() const override {
    return use_nax_ ? "RumlxMoeGgufNax" : "RumlxMoeGgufBase";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int m_sorted = inputs[4].shape(0);
    return {mlx::core::Shape{m_sorted, 1, static_cast<int>(out_features_)}};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxMoeGgufPrimitive*>(&other);
    return o != nullptr && num_experts_ == o->num_experts_ &&
           out_features_ == o->out_features_ && in_features_ == o->in_features_ &&
           fmt_ == o->fmt_ && expert_stride_p0_ == o->expert_stride_p0_ &&
           expert_stride_p1_ == o->expert_stride_p1_ &&
           expert_stride_meta_ == o->expert_stride_meta_ &&
           use_row_map_ == o->use_row_map_ && use_nax_ == o->use_nax_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    uint32_t m_sorted = 0u, x_rows = 0u;
    validate_moe_gguf_inputs(
        inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5],
        num_experts_, out_features_, in_features_, fmt_,
        expert_stride_p0_, expert_stride_p1_, expert_stride_meta_,
        use_row_map_, "[RumlxMoeGguf]", &m_sorted, &x_rows);

    auto& enc = command_encoder();
    auto& out = outputs[0];
    allocate_output(out);
    if (m_sorted == 0u) {
      return;
    }

    // Prepare contiguous buffers BEFORE binding PSO. NEVER copy 1-expert views!
    auto x = ensure_row_contiguous_aligned16(inputs[0], enc);
    const auto& p0_view = inputs[1];
    const RumlxGgufFormatHost& f = kGgufFormatsHost[fmt_];
    const auto& p1_view = (f.plane1_bytes > 0u) ? inputs[2] : p0_view;
    const auto& meta_view = inputs[3];
    auto sorted_indices = ensure_row_contiguous(inputs[4], enc);
    auto row_map = use_row_map_ ? ensure_row_contiguous(inputs[5], enc) : sorted_indices;

    const uint32_t tile_m = 16u;
    const uint32_t max_tiles = m_sorted;

    // Allocate temporary GPU tile descriptor and tile_count buffers.
    mlx::core::array tiles(
        mlx::core::Shape{static_cast<int>(max_tiles * 4u)},
        mlx::core::uint32,
        nullptr,
        {});
    tiles.set_data(mlx::core::allocator::malloc(tiles.nbytes()));
    enc.add_temporary(tiles);

    mlx::core::array tile_count(
        mlx::core::Shape{1}, mlx::core::uint32, nullptr, {});
    tile_count.set_data(mlx::core::allocator::malloc(tile_count.nbytes()));
    enc.add_temporary(tile_count);

    // Pass 1: 16-row single-expert tile scan (`rumlx_mlx_base.metallib`)
    auto* scan_kernel = get_kernel("rumlx_mlx_base", "rumlx_moe_gguf_tile_scan");
    RumlxMoeGgufScanParamsHost sp{};
    sp.m_sorted = m_sorted;
    sp.num_experts = num_experts_;
    sp.tile_m = tile_m;
    sp.max_tiles = max_tiles;

    enc.set_compute_pipeline_state(scan_kernel);
    enc.set_input_array(sorted_indices, 0);
    enc.set_output_array(tiles, 1);
    enc.set_output_array(tile_count, 2);
    enc.set_bytes(sp, 3);
    enc.dispatch_threads(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));

    // Pass 2: Segmented MoE GGUF GEMM (`moe_gguf_nax` or `moe_gguf_base`)
    const char* dt_tag = metal_float_dtype_tag(x.dtype());
    const char* lib_name = use_nax_ ? "rumlx_mlx_nax" : "rumlx_mlx_base";
    const std::string base_name =
        std::string(use_nax_ ? "rumlx_moe_gguf_nax_" : "rumlx_moe_gguf_base_") + dt_tag;
    const uint32_t fmt_val = fmt_;
    const bool rmap_val = use_row_map_;
    const std::string hash_name =
        base_name + "_f" + std::to_string(fmt_val) + (rmap_val ? "_m1" : "_m0");
    mlx::core::metal::MTLFCList fcs = {
        {&fmt_val, MTL::DataTypeUInt, 0},
        {&rmap_val, MTL::DataTypeBool, 2},
    };
    auto* moe_kernel = get_kernel_fc(lib_name, base_name, hash_name, fcs);

    RumlxMoeGgufParamsHost mp{};
    mp.m_sorted = m_sorted;
    mp.num_experts = num_experts_;
    mp.input_size = in_features_;
    mp.output_size = out_features_;
    mp.expert_stride_p0 = expert_stride_p0_;
    mp.expert_stride_p1 = expert_stride_p1_;
    mp.expert_stride_meta = expert_stride_meta_;
    mp.x_rows = x_rows;
    mp._pad = 0u;

    enc.set_compute_pipeline_state(moe_kernel);
    enc.set_input_array(x, 0);
    enc.set_input_array(p0_view, 1);
    enc.set_input_array(p1_view, 2);
    enc.set_input_array(meta_view, 3);
    enc.set_input_array(tiles, 4);
    enc.set_input_array(tile_count, 5);
    enc.set_input_array(row_map, 6);
    enc.set_output_array(out, 7);
    enc.set_bytes(mp, 8);

    const NS::UInteger gx = static_cast<NS::UInteger>(out_features_ / 64u);
    const NS::UInteger gy = static_cast<NS::UInteger>(max_tiles);
    enc.dispatch_threadgroups(MTL::Size(gx, gy, 1), MTL::Size(128, 1, 1));
  }

 private:
  uint32_t num_experts_;
  uint32_t out_features_;
  uint32_t in_features_;
  uint32_t fmt_;
  uint64_t expert_stride_p0_;
  uint64_t expert_stride_p1_;
  uint64_t expert_stride_meta_;
  bool use_row_map_;
  bool use_nax_;
};

// ============================================================================
// 19. On-the-fly Native GGML Row Embedding Gather Primitive (Task 6)
// ============================================================================

static bool ggml_embed_type_layout(uint32_t ggml_type, uint32_t* out_be, uint32_t* out_bb) {
  uint32_t be = 0u, bb = 0u;
  switch (ggml_type) {
    case 0u:   be = 1u;   bb = 4u;   break; // F32
    case 1u:   be = 1u;   bb = 2u;   break; // F16
    case 30u:  be = 1u;   bb = 2u;   break; // BF16
    case 2u:   be = 32u;  bb = 18u;  break; // Q4_0
    case 3u:   be = 32u;  bb = 20u;  break; // Q4_1
    case 6u:   be = 32u;  bb = 22u;  break; // Q5_0
    case 7u:   be = 32u;  bb = 24u;  break; // Q5_1
    case 8u:   be = 32u;  bb = 34u;  break; // Q8_0
    case 10u:  be = 256u; bb = 84u;  break; // Q2_K
    case 11u:  be = 256u; bb = 110u; break; // Q3_K
    case 12u:  be = 256u; bb = 144u; break; // Q4_K
    case 13u:  be = 256u; bb = 176u; break; // Q5_K
    case 14u:  be = 256u; bb = 210u; break; // Q6_K
    case 16u:  be = 256u; bb = 66u;  break; // IQ2_XXS
    case 17u:  be = 256u; bb = 74u;  break; // IQ2_XS
    case 18u:  be = 256u; bb = 98u;  break; // IQ3_XXS
    case 19u:  be = 256u; bb = 50u;  break; // IQ1_S
    case 20u:  be = 32u;  bb = 18u;  break; // IQ4_NL
    case 21u:  be = 256u; bb = 110u; break; // IQ3_S
    case 22u:  be = 256u; bb = 82u;  break; // IQ2_S
    case 23u:  be = 256u; bb = 136u; break; // IQ4_XS
    case 29u:  be = 256u; bb = 56u;  break; // IQ1_M
    case 39u:  be = 32u;  bb = 17u;  break; // MXFP4
    case 40u:  be = 64u;  bb = 36u;  break; // NVFP4 (native llama.cpp block_nvfp4)
    case 42u:  be = 64u;  bb = 18u;  break; // Q2_0
    case 142u: be = 128u; bb = 34u;  break; // PQ2_0
    default: return false;
  }
  if (out_be) *out_be = be;
  if (out_bb) *out_bb = bb;
  return true;
}

static mlx::core::Dtype gguf_embed_out_dtype(int out_dtype, const char* ctx) {
  switch (out_dtype) {
    case 0: return mlx::core::bfloat16;
    case 1: return mlx::core::float16;
    case 2: return mlx::core::float32;
    default:
      throw std::invalid_argument(std::string(ctx) + ": invalid out_dtype (expected 0=bf16, 1=fp16, 2=f32)");
  }
}

static uint32_t validate_gguf_embed_gather_inputs(
    const mlx::core::array& tokens,
    const mlx::core::array& raw_rows,
    uint32_t ggml_type,
    uint32_t vocab_size,
    uint32_t embed_dim,
    uint32_t row_bytes,
    int out_dtype,
    const char* ctx) {
  (void)gguf_embed_out_dtype(out_dtype, ctx);
  uint32_t be = 0u, bb = 0u;
  if (!ggml_embed_type_layout(ggml_type, &be, &bb)) {
    throw std::invalid_argument(std::string(ctx) + ": unsupported GGML embedding type");
  }
  if (tokens.ndim() < 1) {
    throw std::invalid_argument(std::string(ctx) + ": tokens must have ndim >= 1 (0-D forbidden)");
  }
  if (tokens.dtype() != mlx::core::uint32 && tokens.dtype() != mlx::core::int32) {
    throw std::invalid_argument(std::string(ctx) + ": tokens dtype must be int32 or uint32");
  }
  check_non_negative_strides(tokens, "tokens", ctx);
  check_non_negative_strides(raw_rows, "raw_rows", ctx);

  if (vocab_size == 0u || embed_dim == 0u || (embed_dim % be) != 0u) {
    throw std::invalid_argument(
        std::string(ctx) + ": vocab_size/embed_dim must be positive and divisible by block_elements");
  }
  const uint64_t expected_rb = static_cast<uint64_t>(embed_dim / be) * static_cast<uint64_t>(bb);
  if (expected_rb != static_cast<uint64_t>(row_bytes)) {
    throw std::invalid_argument(std::string(ctx) + ": row_bytes mismatch for ggml_type/embed_dim");
  }
  if (raw_rows.ndim() != 2 || raw_rows.dtype() != mlx::core::uint8 ||
      static_cast<uint32_t>(raw_rows.shape(0)) != vocab_size ||
      static_cast<uint32_t>(raw_rows.shape(1)) != row_bytes) {
    throw std::invalid_argument(std::string(ctx) + ": raw_rows must be 2-D uint8 [vocab_size, row_bytes]");
  }
  const uint64_t rows_u64 = static_cast<uint64_t>(tokens.size());
  if (rows_u64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
      (rows_u64 * static_cast<uint64_t>(embed_dim)) >
          static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    throw std::invalid_argument(std::string(ctx) + ": total gather elements overflow uint32");
  }
  return static_cast<uint32_t>(rows_u64);
}

class RumlxGgufEmbedGatherPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxGgufEmbedGatherPrimitive(
      mlx::core::Stream stream,
      uint32_t ggml_type,
      uint32_t vocab_size,
      uint32_t embed_dim,
      uint32_t row_bytes,
      int out_dtype)
      : RumlxMetalPrimitive(stream),
        ggml_type_(ggml_type),
        vocab_size_(vocab_size),
        embed_dim_(embed_dim),
        row_bytes_(row_bytes),
        out_dtype_(out_dtype) {}

  const char* name() const override {
    return "RumlxGgufEmbedGather";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto s = inputs[0].shape();
    s.push_back(static_cast<int>(embed_dim_));
    return {std::move(s)};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxGgufEmbedGatherPrimitive*>(&other);
    return o != nullptr && ggml_type_ == o->ggml_type_ &&
           vocab_size_ == o->vocab_size_ && embed_dim_ == o->embed_dim_ &&
           row_bytes_ == o->row_bytes_ && out_dtype_ == o->out_dtype_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    const uint32_t rows = validate_gguf_embed_gather_inputs(
        inputs[0], inputs[1], ggml_type_, vocab_size_, embed_dim_, row_bytes_, out_dtype_,
        "[RumlxGgufEmbedGather]");

    auto& enc = command_encoder();
    auto& out = outputs[0];
    allocate_output(out);
    if (rows == 0u) {
      return;
    }

    auto tokens = ensure_row_contiguous(inputs[0], enc);
    auto table = ensure_row_contiguous(inputs[1], enc);

    const char* dt_tag =
        metal_float_dtype_tag(gguf_embed_out_dtype(out_dtype_, "[RumlxGgufEmbedGather]"));
    const std::string base_name = std::string("rumlx_gguf_embed_gather_") + dt_tag;
    const uint32_t gt_val = ggml_type_;
    const std::string hash_name = base_name + "_gt" + std::to_string(gt_val);
    mlx::core::metal::MTLFCList fcs = {
        {&gt_val, MTL::DataTypeUInt, 3},
    };
    auto* kernel = get_kernel_fc("rumlx_mlx_base", base_name, hash_name, fcs);

    RumlxGgufEmbedParamsHost p{};
    p.rows = rows;
    p.vocab_size = vocab_size_;
    p.embed_dim = embed_dim_;
    p.row_bytes = row_bytes_;

    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(tokens, 0);
    enc.set_input_array(table, 1);
    enc.set_output_array(out, 2);
    enc.set_bytes(p, 3);

    const NS::UInteger total =
        static_cast<NS::UInteger>(rows) * static_cast<NS::UInteger>(embed_dim_);
    const NS::UInteger tg = std::min<NS::UInteger>(256, total);
    enc.dispatch_threads(MTL::Size(total, 1, 1), MTL::Size(tg, 1, 1));
  }

 private:
  uint32_t ggml_type_;
  uint32_t vocab_size_;
  uint32_t embed_dim_;
  uint32_t row_bytes_;
  int out_dtype_;
};

// ============================================================================
// Exact 4.5 bpw NVFP4 KV Cache Primitives (GQA8 & GQA12, rumlx_mlx_base)
// ============================================================================

struct Nvfp4WriteParamsHost {
  int32_t B;
  int32_t Hkv;
  int32_t S;
  int32_t D;
};

struct Nvfp4AttnParamsHost {
  int32_t B;
  int32_t Hkv;
  int32_t S;
  int32_t visible;
  int32_t k_cap;
  int32_t D;
  int32_t blocks;
  int32_t k_sel;
  int32_t q_idx_len;
  float scale;
  uint32_t flags;
  uint32_t _pad;
};

struct Nvfp4Pass2ParamsHost {
  int32_t B;
  int32_t Hq;
  int32_t S;
  int32_t D;
  int32_t blocks;
  int32_t _pad;
};

struct Nvfp4CommitParamsHost {
  int32_t B;
  int32_t Hkv;
  int32_t T_cap;
  int32_t base_offset;
  int32_t n_accepted;
  int32_t D;
};

struct Nvfp4DequantParamsHost {
  int32_t rows;
  int32_t D;
};

static constexpr uint32_t kNvfp4AttnFlagCausal = 1u << 0;
static constexpr uint32_t kNvfp4AttnFlagSparse = 1u << 1;
static constexpr uint32_t kNvfp4AttnFlagHasCounts = 1u << 2;
static constexpr uint32_t kNvfp4AttnFlagHasAncestors = 1u << 3;

static const char* nvfp4_gqa_tag(int gqa_ratio, const char* ctx) {
  if (gqa_ratio == 8) {
    return "gqa8";
  }
  if (gqa_ratio == 12) {
    return "gqa12";
  }
  throw std::invalid_argument(
      std::string(ctx) + " unsupported NVFP4 KV gqa_ratio=" + std::to_string(gqa_ratio) +
      " (expected 8 or 12)");
}

static void validate_nvfp4_write_inputs(
    const mlx::core::array& k_in,
    const mlx::core::array& v_in,
    int gqa_ratio,
    const char* ctx) {
  (void)nvfp4_gqa_tag(gqa_ratio, ctx);
  if (k_in.ndim() != 4 || v_in.ndim() != 4 || k_in.shape() != v_in.shape()) {
    throw std::invalid_argument(
        std::string(ctx) + " expects matching 4D [B, Hkv, S, D] k_in and v_in");
  }
  if (k_in.dtype() != v_in.dtype() ||
      (k_in.dtype() != mlx::core::bfloat16 &&
       k_in.dtype() != mlx::core::float16 &&
       k_in.dtype() != mlx::core::float32)) {
    throw std::invalid_argument(
        std::string(ctx) + " expects matching BF16/FP16/F32 k_in and v_in");
  }
  const int D = k_in.shape(3);
  if (D < 32 || (D % 32) != 0) {
    throw std::invalid_argument(
        std::string(ctx) + " requires head_dim >= 32 and divisible by 32");
  }
}

class RumlxNvfp4KvWritePrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxNvfp4KvWritePrimitive(mlx::core::Stream stream, int gqa_ratio)
      : RumlxMetalPrimitive(stream), gqa_ratio_(gqa_ratio) {}

  const char* name() const override {
    return "RumlxNvfp4KvWrite";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int B = inputs[0].shape(0);
    const int Hkv = inputs[0].shape(1);
    const int S = inputs[0].shape(2);
    const int D = inputs[0].shape(3);
    return {
        mlx::core::Shape{B, Hkv, S, D / 2},
        mlx::core::Shape{B, Hkv, S, D / 16},
        mlx::core::Shape{B, Hkv, S, D / 2},
        mlx::core::Shape{B, Hkv, S, D / 16},
    };
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxNvfp4KvWritePrimitive*>(&other);
    return o != nullptr && gqa_ratio_ == o->gqa_ratio_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    validate_nvfp4_write_inputs(inputs[0], inputs[1], gqa_ratio_, "[RumlxNvfp4KvWrite]");
    auto& enc = command_encoder();
    mlx::core::array k_in = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array v_in = ensure_row_contiguous(inputs[1], enc);
    for (int i = 0; i < 4; ++i) {
      allocate_output(outputs[i]);
    }
    const int B = k_in.shape(0);
    const int Hkv = k_in.shape(1);
    const int S = k_in.shape(2);
    const int D = k_in.shape(3);
    if (B == 0 || Hkv == 0 || S == 0) {
      return;
    }

    const char* dt_tag = metal_float_dtype_tag(k_in.dtype());
    const char* gqa_tag = nvfp4_gqa_tag(gqa_ratio_, "[RumlxNvfp4KvWrite]");
    const std::string kname =
        std::string("nvfp4_kv_write_") + gqa_tag + "_" + dt_tag;
    auto* kernel = get_kernel("rumlx_mlx_base", kname);

    Nvfp4WriteParamsHost p{B, Hkv, S, D};
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(k_in, 0);
    enc.set_input_array(v_in, 1);
    enc.set_output_array(outputs[0], 2);
    enc.set_output_array(outputs[1], 3);
    enc.set_output_array(outputs[2], 4);
    enc.set_output_array(outputs[3], 5);
    enc.set_bytes(p, 6);

    const NS::UInteger tg_x = static_cast<NS::UInteger>(std::min(D, 256));
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(S),
                  static_cast<NS::UInteger>(Hkv),
                  static_cast<NS::UInteger>(B)),
        MTL::Size(tg_x, 1, 1));
  }

 private:
  int gqa_ratio_;
};

static void validate_nvfp4_attend_inputs(
    const mlx::core::array& q,
    const mlx::core::array& kc,
    const mlx::core::array& ks,
    const mlx::core::array& vc,
    const mlx::core::array& vs,
    const mlx::core::array& tidx,
    const mlx::core::array& tcnt,
    const mlx::core::array& anc,
    int visible,
    int gqa_ratio,
    bool is_sparse,
    bool has_counts,
    bool has_ancestors,
    const char* ctx) {
  (void)nvfp4_gqa_tag(gqa_ratio, ctx);
  (void)metal_float_dtype_tag(q.dtype());
  if (q.ndim() != 4 || kc.ndim() != 4 || ks.ndim() != 4 || vc.ndim() != 4 || vs.ndim() != 4) {
    throw std::invalid_argument(std::string(ctx) + " expects 4D q and NVFP4 KV tensors");
  }
  const int B = q.shape(0);
  const int Hq = q.shape(1);
  const int S = q.shape(2);
  const int D = q.shape(3);
  const int Hkv = kc.shape(1);
  const int k_cap = kc.shape(2);
  if (Hkv <= 0 || Hq != Hkv * gqa_ratio) {
    throw std::invalid_argument(
        std::string(ctx) + " Hq/Hkv mismatch for NVFP4 gqa_ratio=" + std::to_string(gqa_ratio));
  }
  if (D != 64 && D != 128 && D != 256) {
    throw std::invalid_argument(
        std::string(ctx) + " requires head_dim D in {64, 128, 256}");
  }
  if (kc.dtype() != mlx::core::uint8 || ks.dtype() != mlx::core::uint8 ||
      vc.dtype() != mlx::core::uint8 || vs.dtype() != mlx::core::uint8) {
    throw std::invalid_argument(std::string(ctx) + " NVFP4 codes and scales must be uint8");
  }
  if (kc.shape(0) != B || vc.shape() != kc.shape() ||
      ks.shape(0) != B || ks.shape(1) != Hkv || ks.shape(2) != k_cap ||
      ks.shape(3) != D / 16 || kc.shape(3) != D / 2 || vs.shape() != ks.shape()) {
    throw std::invalid_argument(std::string(ctx) + " NVFP4 KV shape mismatch");
  }
  if (visible < 0 || visible > k_cap) {
    throw std::invalid_argument(std::string(ctx) + " visible out of [0, k_cap]");
  }
  if (is_sparse) {
    if (tidx.dtype() != mlx::core::int32) {
      throw std::invalid_argument(std::string(ctx) + " sparse token_indices must be int32");
    }
    int q_idx_len = 1;
    if (tidx.ndim() == 3) {
      if (tidx.shape(0) != B) {
        throw std::invalid_argument(std::string(ctx) + " 3D token_indices batch dim mismatch");
      }
      q_idx_len = tidx.shape(1);
    } else if (tidx.ndim() == 2) {
      if (B == 0) {
        if (tidx.shape(0) != 0) {
          throw std::invalid_argument(std::string(ctx) + " 2D token_indices mismatch for B=0");
        }
        q_idx_len = 0;
      } else {
        if (tidx.shape(0) % B != 0) {
          throw std::invalid_argument(
              std::string(ctx) + " 2D token_indices shape(0) must be divisible by B");
        }
        q_idx_len = tidx.shape(0) / B;
      }
    } else {
      throw std::invalid_argument(
          std::string(ctx) + " sparse token_indices must be 2D [B*S, k_sel] or 3D [B, S, k_sel]");
    }
    if (S > 0 && q_idx_len != 1 && q_idx_len != S) {
      throw std::invalid_argument(
          std::string(ctx) + " sparse token_indices query len must be 1 or S");
    }
    if (has_counts) {
      if (tcnt.dtype() != mlx::core::int32) {
        throw std::invalid_argument(std::string(ctx) + " sparse token_counts must be int32");
      }
      const size_t min_cnt = static_cast<size_t>(B) * static_cast<size_t>(q_idx_len);
      if (tcnt.size() < min_cnt) {
        throw std::invalid_argument(
            std::string(ctx) + " sparse token_counts has fewer elements than B * q_idx_len");
      }
    }
  }
  if (has_ancestors) {
    if (anc.dtype() != mlx::core::uint32) {
      throw std::invalid_argument(std::string(ctx) + " ancestors_mask must be uint32");
    }
    if (anc.size() < static_cast<size_t>(S)) {
      throw std::invalid_argument(std::string(ctx) + " ancestors_mask size < S");
    }
  }
}

static void validate_nvfp4_commit_inputs(
    const mlx::core::array& kc,
    const mlx::core::array& ks,
    const mlx::core::array& vc,
    const mlx::core::array& vs,
    const mlx::core::array& acc,
    int base_offset,
    int gqa_ratio,
    const char* ctx) {
  (void)nvfp4_gqa_tag(gqa_ratio, ctx);
  if (kc.ndim() != 4 || ks.ndim() != 4 || vc.ndim() != 4 || vs.ndim() != 4) {
    throw std::invalid_argument(std::string(ctx) + " expects 4D NVFP4 KV tensors");
  }
  if (kc.dtype() != mlx::core::uint8 || ks.dtype() != mlx::core::uint8 ||
      vc.dtype() != mlx::core::uint8 || vs.dtype() != mlx::core::uint8) {
    throw std::invalid_argument(std::string(ctx) + " NVFP4 codes and scales must be uint8");
  }
  if (vc.shape() != kc.shape() || vs.shape() != ks.shape() ||
      ks.shape(0) != kc.shape(0) || ks.shape(1) != kc.shape(1) || ks.shape(2) != kc.shape(2) ||
      kc.shape(3) != ks.shape(3) * 8) {
    throw std::invalid_argument(std::string(ctx) + " NVFP4 KV shape mismatch");
  }
  if (acc.dtype() != mlx::core::int32) {
    throw std::invalid_argument(std::string(ctx) + " accepted_rows must be int32");
  }
  const int t_cap = kc.shape(2);
  const int64_t n_acc = static_cast<int64_t>(acc.size());
  if (base_offset < 0 || base_offset > t_cap ||
      static_cast<int64_t>(base_offset) + n_acc > static_cast<int64_t>(t_cap)) {
    throw std::invalid_argument(
        std::string(ctx) + " base_offset + n_accepted exceeds T_cap");
  }
}

class RumlxNvfp4KvAttendPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxNvfp4KvAttendPrimitive(
      mlx::core::Stream stream,
      int visible,
      int gqa_ratio,
      float scale,
      bool causal,
      bool is_sparse,
      bool has_counts,
      bool has_ancestors)
      : RumlxMetalPrimitive(stream),
        visible_(visible),
        gqa_ratio_(gqa_ratio),
        scale_(scale),
        causal_(causal),
        is_sparse_(is_sparse),
        has_counts_(has_counts),
        has_ancestors_(has_ancestors) {}

  const char* name() const override {
    return "RumlxNvfp4KvAttend";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[0].shape()};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxNvfp4KvAttendPrimitive*>(&other);
    return o != nullptr && visible_ == o->visible_ && gqa_ratio_ == o->gqa_ratio_ &&
        scale_ == o->scale_ && causal_ == o->causal_ && is_sparse_ == o->is_sparse_ &&
        has_counts_ == o->has_counts_ && has_ancestors_ == o->has_ancestors_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    validate_nvfp4_attend_inputs(
        inputs[0], inputs[1], inputs[2], inputs[3], inputs[4],
        inputs[5], inputs[6], inputs[7],
        visible_, gqa_ratio_, is_sparse_, has_counts_, has_ancestors_,
        "[RumlxNvfp4KvAttend]");
    auto& enc = command_encoder();
    mlx::core::array q = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array kc = ensure_row_contiguous(inputs[1], enc);
    mlx::core::array ks = ensure_row_contiguous(inputs[2], enc);
    mlx::core::array vc = ensure_row_contiguous(inputs[3], enc);
    mlx::core::array vs = ensure_row_contiguous(inputs[4], enc);
    mlx::core::array tidx = ensure_row_contiguous(inputs[5], enc);
    mlx::core::array tcnt = ensure_row_contiguous(inputs[6], enc);
    mlx::core::array anc = ensure_row_contiguous(inputs[7], enc);
    mlx::core::array& out = outputs[0];
    allocate_output(out);

    const int B = q.shape(0);
    const int Hq = q.shape(1);
    const int S = q.shape(2);
    const int D = q.shape(3);
    const int Hkv = kc.shape(1);
    const int k_cap = kc.shape(2);
    if (B == 0 || S == 0 || Hkv == 0) {
      return;
    }

    const int k_sel = is_sparse_ ? tidx.shape(tidx.ndim() - 1) : 0;
    const int q_idx_len = !is_sparse_
        ? 1
        : ((tidx.ndim() >= 3) ? tidx.shape(1) : (tidx.shape(0) / B));
    const int work_len = is_sparse_ ? k_sel : visible_;
    const int blocks = (work_len <= 128) ? 1 : std::min(32, (work_len + 63) / 64);

    mlx::core::array partials(
        mlx::core::Shape{B, Hq, S, blocks, D}, mlx::core::float32, nullptr, {});
    mlx::core::array maxs(
        mlx::core::Shape{B, Hq, S, blocks}, mlx::core::float32, nullptr, {});
    mlx::core::array sums(
        mlx::core::Shape{B, Hq, S, blocks}, mlx::core::float32, nullptr, {});
    partials.set_data(mlx::core::allocator::malloc(partials.nbytes()));
    maxs.set_data(mlx::core::allocator::malloc(maxs.nbytes()));
    sums.set_data(mlx::core::allocator::malloc(sums.nbytes()));
    enc.add_temporary(partials);
    enc.add_temporary(maxs);
    enc.add_temporary(sums);

    const char* dt_tag = metal_float_dtype_tag(q.dtype());
    const char* gqa_tag = nvfp4_gqa_tag(gqa_ratio_, "[RumlxNvfp4KvAttend]");
    const std::string k1_name = std::string("nvfp4_kv_") +
        (is_sparse_ ? "sparse_sdpa_pass1_" : "sdpa_pass1_") + gqa_tag + "_" + dt_tag;
    auto* k1 = get_kernel("rumlx_mlx_base", k1_name);

    uint32_t flags = 0u;
    if (causal_) flags |= kNvfp4AttnFlagCausal;
    if (is_sparse_) flags |= kNvfp4AttnFlagSparse;
    if (has_counts_) flags |= kNvfp4AttnFlagHasCounts;
    if (has_ancestors_) flags |= kNvfp4AttnFlagHasAncestors;

    Nvfp4AttnParamsHost p1{};
    p1.B = B;
    p1.Hkv = Hkv;
    p1.S = S;
    p1.visible = visible_;
    p1.k_cap = k_cap;
    p1.D = D;
    p1.blocks = blocks;
    p1.k_sel = k_sel;
    p1.q_idx_len = q_idx_len;
    p1.scale = scale_;
    p1.flags = flags;

    const int gqa_tg = 4;
    const int gqa_chunks = (gqa_ratio_ + gqa_tg - 1) / gqa_tg;

    enc.set_compute_pipeline_state(k1);
    enc.set_input_array(q, 0);
    enc.set_input_array(kc, 1);
    enc.set_input_array(ks, 2);
    enc.set_input_array(vc, 3);
    enc.set_input_array(vs, 4);
    enc.set_input_array(tidx, 5);
    enc.set_input_array(tcnt, 6);
    enc.set_input_array(anc, 7);
    enc.set_output_array(partials, 8);
    enc.set_output_array(maxs, 9);
    enc.set_output_array(sums, 10);
    enc.set_bytes(p1, 11);

    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(Hkv * gqa_chunks),
                  static_cast<NS::UInteger>(B * S),
                  static_cast<NS::UInteger>(blocks)),
        MTL::Size(32, static_cast<NS::UInteger>(gqa_tg), 1));

    enc.barrier();

    const std::string k2_name = std::string("nvfp4_kv_sdpa_pass2_") + dt_tag;
    auto* k2 = get_kernel("rumlx_mlx_base", k2_name);
    Nvfp4Pass2ParamsHost p2{B, Hq, S, D, blocks, 0};
    enc.set_compute_pipeline_state(k2);
    enc.set_input_array(partials, 0);
    enc.set_input_array(maxs, 1);
    enc.set_input_array(sums, 2);
    enc.set_output_array(out, 3);
    enc.set_bytes(p2, 4);
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(Hq),
                  static_cast<NS::UInteger>(B * S),
                  1),
        MTL::Size(32, 1, 1));
  }

 private:
  int visible_;
  int gqa_ratio_;
  float scale_;
  bool causal_;
  bool is_sparse_;
  bool has_counts_;
  bool has_ancestors_;
};

class RumlxNvfp4KvCommitPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxNvfp4KvCommitPrimitive(mlx::core::Stream stream, int base_offset, int gqa_ratio)
      : RumlxMetalPrimitive(stream), base_offset_(base_offset), gqa_ratio_(gqa_ratio) {}

  const char* name() const override {
    return "RumlxNvfp4KvCommit";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {
        inputs[0].shape(),
        inputs[1].shape(),
        inputs[2].shape(),
        inputs[3].shape(),
    };
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxNvfp4KvCommitPrimitive*>(&other);
    return o != nullptr && base_offset_ == o->base_offset_ && gqa_ratio_ == o->gqa_ratio_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    validate_nvfp4_commit_inputs(
        inputs[0], inputs[1], inputs[2], inputs[3], inputs[4],
        base_offset_, gqa_ratio_, "[RumlxNvfp4KvCommit]");
    const char* gqa_tag = nvfp4_gqa_tag(gqa_ratio_, "[RumlxNvfp4KvCommit]");
    auto& enc = command_encoder();
    mlx::core::array kc = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array ks = ensure_row_contiguous(inputs[1], enc);
    mlx::core::array vc = ensure_row_contiguous(inputs[2], enc);
    mlx::core::array vs = ensure_row_contiguous(inputs[3], enc);
    mlx::core::array acc = ensure_row_contiguous(inputs[4], enc);
    for (int i = 0; i < 4; ++i) {
      allocate_output(outputs[i]);
    }
    const int B = kc.shape(0);
    const int Hkv = kc.shape(1);
    const int T_cap = kc.shape(2);
    const int D = kc.shape(3) * 2;
    const int n_accepted = static_cast<int>(acc.size());
    if (B == 0 || Hkv == 0 || T_cap == 0) {
      return;
    }

    const std::string kname = std::string("nvfp4_kv_commit_") + gqa_tag;
    auto* kernel = get_kernel("rumlx_mlx_base", kname);
    Nvfp4CommitParamsHost p{B, Hkv, T_cap, base_offset_, n_accepted, D};
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(kc, 0);
    enc.set_input_array(ks, 1);
    enc.set_input_array(vc, 2);
    enc.set_input_array(vs, 3);
    enc.set_input_array(acc, 4);
    enc.set_output_array(outputs[0], 5);
    enc.set_output_array(outputs[1], 6);
    enc.set_output_array(outputs[2], 7);
    enc.set_output_array(outputs[3], 8);
    enc.set_bytes(p, 9);

    enc.dispatch_threadgroups(
        MTL::Size(static_cast<NS::UInteger>(T_cap),
                  static_cast<NS::UInteger>(Hkv),
                  static_cast<NS::UInteger>(B)),
        MTL::Size(128, 1, 1));
  }

 private:
  int base_offset_;
  int gqa_ratio_;
};

class RumlxNvfp4KvDequantPrimitive final : public RumlxMetalPrimitive {
 public:
  RumlxNvfp4KvDequantPrimitive(mlx::core::Stream stream, int out_dtype)
      : RumlxMetalPrimitive(stream), out_dtype_(out_dtype) {}

  const char* name() const override {
    return "RumlxNvfp4KvDequant";
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto sh = inputs[0].shape();
    sh.back() = sh.back() * 2;
    return {sh};
  }

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const RumlxNvfp4KvDequantPrimitive*>(&other);
    return o != nullptr && out_dtype_ == o->out_dtype_;
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    auto& enc = command_encoder();
    mlx::core::array codes = ensure_row_contiguous(inputs[0], enc);
    mlx::core::array scales = ensure_row_contiguous(inputs[1], enc);
    mlx::core::array& out = outputs[0];
    allocate_output(out);
    const int D = codes.shape(codes.ndim() - 1) * 2;
    const int rows = static_cast<int>(codes.size() / static_cast<size_t>(codes.shape(codes.ndim() - 1)));
    if (rows == 0 || D == 0) {
      return;
    }
    const char* dt_tag = metal_float_dtype_tag(out.dtype());
    const std::string kname = std::string("nvfp4_kv_dequant_") + dt_tag;
    auto* kernel = get_kernel("rumlx_mlx_base", kname);
    Nvfp4DequantParamsHost p{rows, D};
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(codes, 0);
    enc.set_input_array(scales, 1);
    enc.set_output_array(out, 2);
    enc.set_bytes(p, 3);
    const NS::UInteger tg_x = std::min<NS::UInteger>(64, static_cast<NS::UInteger>(D));
    const NS::UInteger tg_y = std::min<NS::UInteger>(4, static_cast<NS::UInteger>(rows));
    enc.dispatch_threads(
        MTL::Size(static_cast<NS::UInteger>(D), static_cast<NS::UInteger>(rows), 1),
        MTL::Size(tg_x, tg_y, 1));
  }

 private:
  int out_dtype_;
};

} // namespace rumlx

extern "C" int rumlx_prim_gdn_step_fused(
    mlx_array* out_gated,
    mlx_array* out_state,
    mlx_array* out_conv_state,
    mlx_array* out_step_k,
    mlx_array* out_step_v,
    mlx_array* out_step_decay,
    mlx_array* out_step_beta,
    const mlx_array qkv,
    const mlx_array z,
    const mlx_array a,
    const mlx_array b,
    const mlx_array conv_w,
    const mlx_array conv_state_in,
    const mlx_array a_scale,
    const mlx_array dt_bias,
    const mlx_array norm_w,
    const mlx_array state_in,
    const mlx_array tree_parent,
    const mlx_array tree_ancestors,
    const mlx_array prev_k,
    const mlx_array prev_v,
    const mlx_array prev_decay,
    const mlx_array prev_beta,
    int num_k_heads,
    int num_v_heads,
    int key_head_dim,
    int value_head_dim,
    int keep_steps,
    float rms_norm_eps,
    uint32_t flags,
    const mlx_stream s) {
  try {
    const auto& aqkv = mlx_array_get_(qkv);
    const auto& az = mlx_array_get_(z);
    const auto& aa = mlx_array_get_(a);
    const auto& ab = mlx_array_get_(b);
    const auto& acw = mlx_array_get_(conv_w);
    const auto& acsi = mlx_array_get_(conv_state_in);
    const auto& aas = mlx_array_get_(a_scale);
    const auto& adt = mlx_array_get_(dt_bias);
    const auto& anw = mlx_array_get_(norm_w);
    const auto& ast = mlx_array_get_(state_in);
    const auto& atp = mlx_array_get_(tree_parent);
    const auto& ata = mlx_array_get_(tree_ancestors);
    const auto& apk = mlx_array_get_(prev_k);
    const auto& apv = mlx_array_get_(prev_v);
    const auto& apd = mlx_array_get_(prev_decay);
    const auto& apb = mlx_array_get_(prev_beta);
    rumlx::validate_gdn_step_fused_inputs(
        aqkv, num_k_heads, num_v_heads, key_head_dim, value_head_dim,
        "[rumlx_prim_gdn_step_fused]");
    auto stream = mlx_stream_get_(s);

    const int B = aqkv.shape(0);
    const int L = aqkv.shape(1);
    const int conv_dim = aqkv.shape(2);
    const int val_dim = num_v_heads * value_head_dim;
    const auto in_dt = aqkv.dtype();
    const bool deferred = (flags & rumlx::kGdnFlagDeferred) != 0u;

    auto prim = std::make_shared<rumlx::RumlxGdnStepFusedPrimitive>(
        stream,
        num_k_heads,
        num_v_heads,
        key_head_dim,
        value_head_dim,
        keep_steps,
        rms_norm_eps,
        flags);

    std::vector<mlx::core::Shape> out_shapes = {
        mlx::core::Shape{B, L, val_dim},
        mlx::core::Shape{B, num_v_heads, value_head_dim, key_head_dim},
        mlx::core::Shape{B, 3, conv_dim},
    };
    std::vector<mlx::core::Dtype> out_dtypes = {
        in_dt,
        mlx::core::float32,
        in_dt,
    };
    if (deferred) {
      out_shapes.push_back(mlx::core::Shape{B, L, num_k_heads, key_head_dim});
      out_shapes.push_back(mlx::core::Shape{B, L, num_v_heads, value_head_dim});
      out_shapes.push_back(mlx::core::Shape{B, L, num_v_heads});
      out_shapes.push_back(mlx::core::Shape{B, L, num_v_heads});
      // Always store deferred step_k/step_v in FP32 to prevent BF16 truncation drift across rollbacks.
      out_dtypes.push_back(mlx::core::float32);
      out_dtypes.push_back(mlx::core::float32);
      out_dtypes.push_back(mlx::core::float32);
      out_dtypes.push_back(mlx::core::float32);
    }

    auto outputs = mlx::core::array::make_arrays(
        std::move(out_shapes),
        std::move(out_dtypes),
        prim,
        {aqkv, az, aa, ab, acw, acsi, aas, adt, anw, ast, atp, ata, apk, apv, apd, apb});

    mlx_array_set_(*out_gated, std::move(outputs[0]));
    mlx_array_set_(*out_state, std::move(outputs[1]));
    mlx_array_set_(*out_conv_state, std::move(outputs[2]));
    if (deferred) {
      mlx_array_set_(*out_step_k, std::move(outputs[3]));
      mlx_array_set_(*out_step_v, std::move(outputs[4]));
      mlx_array_set_(*out_step_decay, std::move(outputs[5]));
      mlx_array_set_(*out_step_beta, std::move(outputs[6]));
    }
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_gdn_step_fused: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_qsa_prep_qk_mrope(
    mlx_array* out_q,
    mlx_array* out_k,
    mlx_array* out_gate,
    const mlx_array q_proj,
    const mlx_array k_proj,
    const mlx_array q_norm_w,
    const mlx_array k_norm_w,
    const mlx_array positions,
    const mlx_array inv_freq,
    const mlx_array cos_buf,
    const mlx_array sin_buf,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int rotary_dim,
    float rms_norm_eps,
    uint32_t flags,
    const mlx_stream s) {
  try {
    const auto& aqp = mlx_array_get_(q_proj);
    const auto& akp = mlx_array_get_(k_proj);
    const auto& aqn = mlx_array_get_(q_norm_w);
    const auto& akn = mlx_array_get_(k_norm_w);
    const auto& apos = mlx_array_get_(positions);
    const auto& aif = mlx_array_get_(inv_freq);
    const auto& acos = mlx_array_get_(cos_buf);
    const auto& asin = mlx_array_get_(sin_buf);
    rumlx::validate_qsa_prep_inputs(
        aqp, akp, n_heads, n_kv_heads, head_dim, rotary_dim,
        "[rumlx_prim_qsa_prep_qk_mrope]");
    auto stream = mlx_stream_get_(s);

    const int B = aqp.shape(0);
    const int S = aqp.shape(1);
    const auto dt = aqp.dtype();
    const bool has_gate = (flags & rumlx::kQsaPrepFlagHasGate) != 0u;

    auto prim = std::make_shared<rumlx::RumlxQsaPrepQkMropePrimitive>(
        stream, n_heads, n_kv_heads, head_dim, rotary_dim, rms_norm_eps, flags);
    auto outputs = mlx::core::array::make_arrays(
        {
            mlx::core::Shape{B, n_heads, S, head_dim},
            mlx::core::Shape{B, n_kv_heads, S, head_dim},
            has_gate ? mlx::core::Shape{B, S, n_heads * head_dim} : mlx::core::Shape{1},
        },
        {dt, dt, dt},
        prim,
        {aqp, akp, aqn, akn, apos, aif, acos, asin});

    mlx_array_set_(*out_q, std::move(outputs[0]));
    mlx_array_set_(*out_k, std::move(outputs[1]));
    mlx_array_set_(*out_gate, std::move(outputs[2]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_qsa_prep_qk_mrope: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_qsa_verify_sdpa(
    mlx_array* out,
    const mlx_array queries,
    const mlx_array keys,
    const mlx_array values,
    const mlx_array ancestors,
    int kv_len,
    float scale,
    bool use_ancestors_mask,
    const mlx_stream s) {
  try {
    const auto& aq = mlx_array_get_(queries);
    const auto& ak = mlx_array_get_(keys);
    const auto& av = mlx_array_get_(values);
    const auto& aanc = mlx_array_get_(ancestors);
    rumlx::validate_qsa_verify_sdpa_inputs(
        aq, ak, av, kv_len, "[rumlx_prim_qsa_verify_sdpa]");
    auto stream = mlx_stream_get_(s);

    auto prim = std::make_shared<rumlx::RumlxQsaVerifySdpaPrimitive>(
        stream, kv_len, scale, use_ancestors_mask);
    auto outputs = mlx::core::array::make_arrays(
        {aq.shape()}, {aq.dtype()}, prim, {aq, ak, av, aanc});

    mlx_array_set_(*out, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_qsa_verify_sdpa: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_ple_hash_gather_16head(
    mlx_array* out_embeddings,
    mlx_array* out_row_indices,
    mlx_array* out_next_history,
    const mlx_array prev_history,
    const mlx_array input_ids,
    const mlx_array layer_multipliers,
    const mlx_array head_vocab_sizes,
    const mlx_array head_offsets,
    const mlx_array weight_scale,
    const mlx_array* shard_weights,
    const mlx_array* shard_scales,
    const mlx_array* shard_biases,
    const int64_t* shard_offsets,
    int num_shards,
    int ngram_size,
    int heads_per_ngram,
    int head_dim,
    int64_t ple_eos_token_id,
    bool is_quantized,
    int bits,
    int group_size,
    bool has_biases,
    bool has_weight_scale,
    const mlx_stream s) {
  try {
    if (num_shards <= 0 || shard_weights == nullptr || shard_offsets == nullptr) {
      mlx_error("rumlx_prim_ple_hash_gather_16head: invalid shards/offsets");
      return 1;
    }
    const auto& aprev = mlx_array_get_(prev_history);
    const auto& aids = mlx_array_get_(input_ids);
    const auto& amults = mlx_array_get_(layer_multipliers);
    const auto& asizes = mlx_array_get_(head_vocab_sizes);
    const auto& aoffs = mlx_array_get_(head_offsets);
    const auto& awsc = mlx_array_get_(weight_scale);
    rumlx::validate_ple_params(
        aprev, aids, num_shards, ngram_size, heads_per_ngram, head_dim,
        is_quantized, bits, group_size, "[rumlx_prim_ple_hash_gather_16head]");
    auto stream = mlx_stream_get_(s);

    std::vector<mlx::core::array> all_inputs;
    all_inputs.reserve(static_cast<size_t>(6 + num_shards * (is_quantized ? 3 : 1)));
    all_inputs.push_back(aprev);
    all_inputs.push_back(aids);
    all_inputs.push_back(amults);
    all_inputs.push_back(asizes);
    all_inputs.push_back(aoffs);
    all_inputs.push_back(awsc);
    for (int i = 0; i < num_shards; ++i) {
      const auto& sw = mlx_array_get_(shard_weights[i]);
      if (sw.ndim() != 2) {
        throw std::invalid_argument(
            "[rumlx_prim_ple_hash_gather_16head] shard_weights must be 2-D");
      }
      all_inputs.push_back(sw);
    }
    mlx::core::Dtype out_dt = mlx_array_get_(shard_weights[0]).dtype();
    if (is_quantized) {
      if (shard_scales == nullptr) {
        throw std::invalid_argument(
            "[rumlx_prim_ple_hash_gather_16head] quantized shards require shard_scales");
      }
      if (has_biases && shard_biases == nullptr) {
        throw std::invalid_argument(
            "[rumlx_prim_ple_hash_gather_16head] has_biases=true requires shard_biases");
      }
      out_dt = mlx_array_get_(shard_scales[0]).dtype();
      for (int i = 0; i < num_shards; ++i) {
        const auto& ssc = mlx_array_get_(shard_scales[i]);
        if (ssc.ndim() != 2) {
          throw std::invalid_argument(
              "[rumlx_prim_ple_hash_gather_16head] shard_scales must be 2-D");
        }
        all_inputs.push_back(ssc);
      }
      for (int i = 0; i < num_shards; ++i) {
        if (has_biases || shard_biases != nullptr) {
          const auto& sbi = mlx_array_get_(shard_biases[i]);
          if (sbi.ndim() != 2) {
            throw std::invalid_argument(
                "[rumlx_prim_ple_hash_gather_16head] shard_biases must be 2-D");
          }
          all_inputs.push_back(sbi);
        } else {
          // Safe dummy alias when `!has_biases` and `shard_biases == nullptr`.
          all_inputs.push_back(mlx_array_get_(shard_scales[i]));
        }
      }
    }

    std::vector<int64_t> offs_vec(shard_offsets, shard_offsets + num_shards + 1);
    const int B = aids.shape(0);
    const int L = aids.shape(1);
    const int ctx_len = ngram_size - 1;
    const int H = ctx_len * heads_per_ngram;

    auto prim = std::make_shared<rumlx::RumlxPleHashGather16HeadPrimitive>(
        stream,
        std::move(offs_vec),
        num_shards,
        ngram_size,
        heads_per_ngram,
        head_dim,
        ple_eos_token_id,
        is_quantized,
        bits,
        group_size,
        has_biases,
        has_weight_scale);

    auto outputs = mlx::core::array::make_arrays(
        {
            mlx::core::Shape{B, L, H * head_dim},
            mlx::core::Shape{B, L, H},
            mlx::core::Shape{B, ctx_len},
        },
        {out_dt, mlx::core::int64, mlx::core::int64},
        prim,
        std::move(all_inputs));

    mlx_array_set_(*out_embeddings, std::move(outputs[0]));
    mlx_array_set_(*out_row_indices, std::move(outputs[1]));
    mlx_array_set_(*out_next_history, std::move(outputs[2]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_ple_hash_gather_16head: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_dflash2_select(
    mlx_array* out_tokens,
    mlx_array* out_logq,
    mlx_array* out_conf,
    const mlx_array cand,
    const mlx_array unary,
    const mlx_array proj,
    const mlx_array anchors,
    const mlx_array pcb,
    const mlx_array scb,
    const mlx_array row_params,
    const mlx_array uniforms,
    const mlx_stream s) {
  try {
    const auto& acand = mlx_array_get_(cand);
    const auto& aunary = mlx_array_get_(unary);
    const auto& aproj = mlx_array_get_(proj);
    const auto& aanch = mlx_array_get_(anchors);
    const auto& apcb = mlx_array_get_(pcb);
    const auto& ascb = mlx_array_get_(scb);
    const auto& aparams = mlx_array_get_(row_params);
    const auto& aunif = mlx_array_get_(uniforms);
    rumlx::validate_dflash_select_inputs(
        acand, aunary, aproj, aanch, apcb, ascb, aparams, aunif,
        "[rumlx_prim_dflash2_select]");
    auto stream = mlx_stream_get_(s);

    const int B = acand.shape(0);
    const int P = acand.shape(1);
    const int C = acand.shape(2);

    auto prim = std::make_shared<rumlx::RumlxDFlashSelectPrimitive>(stream);
    auto outputs = mlx::core::array::make_arrays(
        {
            mlx::core::Shape{B, P},
            mlx::core::Shape{B, P, C},
            mlx::core::Shape{B, P},
        },
        {mlx::core::int32, mlx::core::float32, mlx::core::float32},
        prim,
        {acand, aunary, aproj, aanch, apcb, ascb, aparams, aunif});

    mlx_array_set_(*out_tokens, std::move(outputs[0]));
    mlx_array_set_(*out_logq, std::move(outputs[1]));
    mlx_array_set_(*out_conf, std::move(outputs[2]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_dflash2_select: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_dflash_block_attention(
    mlx_array* out,
    const mlx_array q,
    const mlx_array rk,
    const mlx_array rv,
    const mlx_array pk,
    const mlx_array pv,
    const mlx_array mask,
    float scale,
    const mlx_stream s) {
  try {
    const auto& aq = mlx_array_get_(q);
    const auto& ark = mlx_array_get_(rk);
    const auto& arv = mlx_array_get_(rv);
    const auto& apk = mlx_array_get_(pk);
    const auto& apv = mlx_array_get_(pv);
    const auto& amask = mlx_array_get_(mask);
    rumlx::validate_dflash_block_attn_inputs(
        aq, ark, arv, apk, apv, amask, "[rumlx_prim_dflash_block_attention]");
    auto stream = mlx_stream_get_(s);

    auto prim = std::make_shared<rumlx::RumlxDFlashBlockAttnPrimitive>(stream, scale);
    auto outputs = mlx::core::array::make_arrays(
        {aq.shape()}, {aq.dtype()}, prim, {aq, ark, arv, apk, apv, amask});

    mlx_array_set_(*out, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_dflash_block_attention: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_topk_indices(
    mlx_array* out_indices,
    mlx_array* out_values,
    const mlx_array x,
    int k,
    const mlx_stream s) {
  try {
    const auto& ax = mlx_array_get_(x);
    rumlx::validate_topk_indices_inputs(ax, k, "[rumlx_prim_topk_indices]");
    auto stream = mlx_stream_get_(s);

    auto out_shape = ax.shape();
    out_shape.back() = k;

    auto prim = std::make_shared<rumlx::RumlxTopkIndicesPrimitive>(stream, k);
    auto outputs = mlx::core::array::make_arrays(
        {out_shape, out_shape},
        {mlx::core::int32, mlx::core::float32},
        prim,
        {ax});

    mlx_array_set_(*out_indices, std::move(outputs[0]));
    mlx_array_set_(*out_values, std::move(outputs[1]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_topk_indices: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_gguf_repack(
    mlx_array* out_plane0,
    mlx_array* out_plane1,
    mlx_array* out_meta,
    const mlx_array src,
    uint32_t rows,
    uint32_t input_size,
    uint32_t fmt,
    const mlx_stream s) {
  try {
    if (out_plane0 == nullptr || out_plane1 == nullptr || out_meta == nullptr) {
      throw std::invalid_argument("[rumlx_prim_gguf_repack] null output handle");
    }
    const auto& asrc = mlx_array_get_(src);
    const uint32_t src_row_bytes =
        rumlx::validate_gguf_repack_inputs(asrc, rows, input_size, fmt, "[rumlx_prim_gguf_repack]");
    auto stream = mlx_stream_get_(s);

    auto shapes = rumlx::gguf_repack_output_shapes(rows, input_size, fmt);
    auto prim = std::make_shared<rumlx::RumlxGgufRepackPrimitive>(
        stream, rows, input_size, fmt, src_row_bytes);
    auto outputs = mlx::core::array::make_arrays(
        std::move(shapes),
        {mlx::core::uint8, mlx::core::uint8, mlx::core::uint8},
        prim,
        {asrc});

    mlx_array_set_(*out_plane0, std::move(outputs[0]));
    mlx_array_set_(*out_plane1, std::move(outputs[1]));
    mlx_array_set_(*out_meta, std::move(outputs[2]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_gguf_repack: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_gguf_linear(
    mlx_array* res,
    const mlx_array x,
    const mlx_array plane0,
    const mlx_array plane1,
    const mlx_array meta,
    const mlx_array bias,
    uint32_t out_features,
    uint32_t in_features,
    uint32_t fmt,
    bool has_bias,
    int mode,
    const mlx_stream s) {
  try {
    if (res == nullptr) {
      throw std::invalid_argument("[rumlx_prim_gguf_linear] null output handle");
    }
    const auto& ax = mlx_array_get_(x);
    const auto& ap0 = mlx_array_get_(plane0);
    const auto& ap1 = mlx_array_get_(plane1);
    const auto& ameta = mlx_array_get_(meta);
    const auto& abias = mlx_array_get_(bias);
    (void)rumlx::validate_gguf_linear_inputs(
        ax, ap0, ap1, ameta, abias, out_features, in_features, fmt, has_bias, mode,
        "[rumlx_prim_gguf_linear]");
    auto stream = mlx_stream_get_(s);

    auto out_shape = ax.shape();
    out_shape.back() = static_cast<int>(out_features);
    auto prim = std::make_shared<rumlx::RumlxGgufLinearPrimitive>(
        stream, out_features, in_features, fmt, has_bias, mode);
    auto outputs = mlx::core::array::make_arrays(
        {std::move(out_shape)}, {ax.dtype()}, prim, {ax, ap0, ap1, ameta, abias});

    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_gguf_linear: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_moe_gguf(
    mlx_array* res,
    const mlx_array x,
    const mlx_array p0_view,
    const mlx_array p1_view,
    const mlx_array meta_view,
    const mlx_array sorted_indices,
    const mlx_array row_map,
    uint32_t num_experts,
    uint32_t out_features,
    uint32_t in_features,
    uint32_t fmt,
    uint64_t expert_stride_p0,
    uint64_t expert_stride_p1,
    uint64_t expert_stride_meta,
    bool use_row_map,
    bool use_nax,
    const mlx_stream s) {
  try {
    if (res == nullptr) {
      throw std::invalid_argument("[rumlx_prim_moe_gguf] null output handle");
    }
    const auto& ax = mlx_array_get_(x);
    const auto& ap0 = mlx_array_get_(p0_view);
    const auto& ap1 = mlx_array_get_(p1_view);
    const auto& ameta = mlx_array_get_(meta_view);
    const auto& aidx = mlx_array_get_(sorted_indices);
    const auto& armap = mlx_array_get_(row_map);
    uint32_t m_sorted = 0u;
    rumlx::validate_moe_gguf_inputs(
        ax, ap0, ap1, ameta, aidx, armap,
        num_experts, out_features, in_features, fmt,
        expert_stride_p0, expert_stride_p1, expert_stride_meta,
        use_row_map, "[rumlx_prim_moe_gguf]", &m_sorted, nullptr);
    auto stream = mlx_stream_get_(s);

    mlx::core::Shape out_shape{static_cast<int>(m_sorted), 1, static_cast<int>(out_features)};
    auto prim = std::make_shared<rumlx::RumlxMoeGgufPrimitive>(
        stream, num_experts, out_features, in_features, fmt,
        expert_stride_p0, expert_stride_p1, expert_stride_meta,
        use_row_map, use_nax);
    auto outputs = mlx::core::array::make_arrays(
        {std::move(out_shape)}, {ax.dtype()}, prim, {ax, ap0, ap1, ameta, aidx, armap});

    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_moe_gguf: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_gguf_embed_gather(
    mlx_array* res,
    const mlx_array tokens,
    const mlx_array raw_rows,
    uint32_t ggml_type,
    uint32_t vocab_size,
    uint32_t embed_dim,
    uint32_t row_bytes,
    int out_dtype,
    const mlx_stream s) {
  try {
    if (res == nullptr) {
      throw std::invalid_argument("[rumlx_prim_gguf_embed_gather] null output handle");
    }
    const auto& atok = mlx_array_get_(tokens);
    const auto& araw = mlx_array_get_(raw_rows);
    (void)rumlx::validate_gguf_embed_gather_inputs(
        atok, araw, ggml_type, vocab_size, embed_dim, row_bytes, out_dtype,
        "[rumlx_prim_gguf_embed_gather]");
    auto stream = mlx_stream_get_(s);

    auto out_shape = atok.shape();
    out_shape.push_back(static_cast<int>(embed_dim));
    auto dt = rumlx::gguf_embed_out_dtype(out_dtype, "[rumlx_prim_gguf_embed_gather]");
    auto prim = std::make_shared<rumlx::RumlxGgufEmbedGatherPrimitive>(
        stream, ggml_type, vocab_size, embed_dim, row_bytes, out_dtype);
    auto outputs = mlx::core::array::make_arrays(
        {std::move(out_shape)}, {dt}, prim, {atok, araw});

    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_gguf_embed_gather: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_nvfp4_kv_write(
    mlx_array* out_k_codes,
    mlx_array* out_k_scales,
    mlx_array* out_v_codes,
    mlx_array* out_v_scales,
    const mlx_array k_in,
    const mlx_array v_in,
    int gqa_ratio,
    const mlx_stream s) {
  try {
    if (!out_k_codes || !out_k_scales || !out_v_codes || !out_v_scales) {
      throw std::invalid_argument("[rumlx_prim_nvfp4_kv_write] null output handle");
    }
    const auto& ak = mlx_array_get_(k_in);
    const auto& av = mlx_array_get_(v_in);
    rumlx::validate_nvfp4_write_inputs(ak, av, gqa_ratio, "[rumlx_prim_nvfp4_kv_write]");
    auto stream = mlx_stream_get_(s);
    const int B = ak.shape(0);
    const int Hkv = ak.shape(1);
    const int S = ak.shape(2);
    const int D = ak.shape(3);
    auto prim = std::make_shared<rumlx::RumlxNvfp4KvWritePrimitive>(stream, gqa_ratio);
    auto outputs = mlx::core::array::make_arrays(
        {
            mlx::core::Shape{B, Hkv, S, D / 2},
            mlx::core::Shape{B, Hkv, S, D / 16},
            mlx::core::Shape{B, Hkv, S, D / 2},
            mlx::core::Shape{B, Hkv, S, D / 16},
        },
        {mlx::core::uint8, mlx::core::uint8, mlx::core::uint8, mlx::core::uint8},
        prim,
        {ak, av});
    mlx_array_set_(*out_k_codes, std::move(outputs[0]));
    mlx_array_set_(*out_k_scales, std::move(outputs[1]));
    mlx_array_set_(*out_v_codes, std::move(outputs[2]));
    mlx_array_set_(*out_v_scales, std::move(outputs[3]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_nvfp4_kv_write: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_nvfp4_kv_attend(
    mlx_array* res,
    const mlx_array queries,
    const mlx_array k_codes,
    const mlx_array k_scales,
    const mlx_array v_codes,
    const mlx_array v_scales,
    const mlx_array token_indices,
    const mlx_array token_counts,
    const mlx_array ancestors_mask,
    int visible,
    int gqa_ratio,
    float scale,
    bool causal,
    bool is_sparse,
    bool has_counts,
    bool has_ancestors,
    const mlx_stream s) {
  try {
    if (!res) {
      throw std::invalid_argument("[rumlx_prim_nvfp4_kv_attend] null output handle");
    }
    const auto& aq = mlx_array_get_(queries);
    const auto& akc = mlx_array_get_(k_codes);
    const auto& aks = mlx_array_get_(k_scales);
    const auto& avc = mlx_array_get_(v_codes);
    const auto& avs = mlx_array_get_(v_scales);
    const auto& atidx = mlx_array_get_(token_indices);
    const auto& atcnt = mlx_array_get_(token_counts);
    const auto& aanc = mlx_array_get_(ancestors_mask);
    rumlx::validate_nvfp4_attend_inputs(
        aq, akc, aks, avc, avs, atidx, atcnt, aanc,
        visible, gqa_ratio, is_sparse, has_counts, has_ancestors,
        "[rumlx_prim_nvfp4_kv_attend]");
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxNvfp4KvAttendPrimitive>(
        stream, visible, gqa_ratio, scale, causal, is_sparse, has_counts, has_ancestors);
    auto outputs = mlx::core::array::make_arrays(
        {aq.shape()},
        {aq.dtype()},
        prim,
        {aq, akc, aks, avc, avs, atidx, atcnt, aanc});
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_nvfp4_kv_attend: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_nvfp4_kv_commit(
    mlx_array* out_k_codes,
    mlx_array* out_k_scales,
    mlx_array* out_v_codes,
    mlx_array* out_v_scales,
    const mlx_array k_codes,
    const mlx_array k_scales,
    const mlx_array v_codes,
    const mlx_array v_scales,
    const mlx_array accepted_rows,
    int base_offset,
    int gqa_ratio,
    const mlx_stream s) {
  try {
    if (!out_k_codes || !out_k_scales || !out_v_codes || !out_v_scales) {
      throw std::invalid_argument("[rumlx_prim_nvfp4_kv_commit] null output handle");
    }
    const auto& akc = mlx_array_get_(k_codes);
    const auto& aks = mlx_array_get_(k_scales);
    const auto& avc = mlx_array_get_(v_codes);
    const auto& avs = mlx_array_get_(v_scales);
    const auto& aacc = mlx_array_get_(accepted_rows);
    rumlx::validate_nvfp4_commit_inputs(
        akc, aks, avc, avs, aacc, base_offset, gqa_ratio, "[rumlx_prim_nvfp4_kv_commit]");
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxNvfp4KvCommitPrimitive>(
        stream, base_offset, gqa_ratio);
    auto outputs = mlx::core::array::make_arrays(
        {akc.shape(), aks.shape(), avc.shape(), avs.shape()},
        {mlx::core::uint8, mlx::core::uint8, mlx::core::uint8, mlx::core::uint8},
        prim,
        {akc, aks, avc, avs, aacc});
    mlx_array_set_(*out_k_codes, std::move(outputs[0]));
    mlx_array_set_(*out_k_scales, std::move(outputs[1]));
    mlx_array_set_(*out_v_codes, std::move(outputs[2]));
    mlx_array_set_(*out_v_scales, std::move(outputs[3]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_nvfp4_kv_commit: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_prim_nvfp4_kv_dequant(
    mlx_array* res,
    const mlx_array codes,
    const mlx_array scales,
    int out_dtype,
    const mlx_stream s) {
  try {
    if (!res) {
      throw std::invalid_argument("[rumlx_prim_nvfp4_kv_dequant] null output handle");
    }
    const auto& ac = mlx_array_get_(codes);
    const auto& as = mlx_array_get_(scales);
    if (ac.ndim() < 1 || ac.ndim() != as.ndim() ||
        ac.dtype() != mlx::core::uint8 || as.dtype() != mlx::core::uint8) {
      throw std::invalid_argument("[rumlx_prim_nvfp4_kv_dequant] expects matching uint8 codes and scales");
    }
    auto dt = rumlx::gguf_embed_out_dtype(out_dtype, "[rumlx_prim_nvfp4_kv_dequant]");
    auto out_shape = ac.shape();
    out_shape.back() = out_shape.back() * 2;
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxNvfp4KvDequantPrimitive>(stream, out_dtype);
    auto outputs = mlx::core::array::make_arrays({std::move(out_shape)}, {dt}, prim, {ac, as});
    mlx_array_set_(*res, std::move(outputs[0]));
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_prim_nvfp4_kv_dequant: unknown C++ exception");
    return 1;
  }
}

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

// ============================================================================
// C API Entrypoints for Array ID, Trellis NAX JIT, oQh v1, and oQh v2 Trellis
// ============================================================================

extern "C" uint64_t rumlx_array_id(const mlx_array a) {
  try {
    return static_cast<uint64_t>(mlx_array_get_(a).id());
  } catch (...) {
    return 0u;
  }
}

extern "C" int rumlx_primitives_set_trellis_nax_jit_source(
    const char* trellis_nax_src,
    size_t trellis_nax_len) {
  if (!trellis_nax_src || trellis_nax_len == 0) {
    mlx_error("rumlx_primitives_set_trellis_nax_jit_source: source must be non-empty");
    return 1;
  }
  try {
    std::lock_guard<std::mutex> lock(rumlx::g_nax_jit_mtx);
    rumlx::g_trellis_nax_src.assign(trellis_nax_src, trellis_nax_len);
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_primitives_set_trellis_nax_jit_source: unknown C++ exception");
    return 1;
  }
}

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
