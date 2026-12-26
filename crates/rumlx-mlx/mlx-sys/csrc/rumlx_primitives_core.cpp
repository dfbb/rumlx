// Domain 1/4: Offline metallib registry, Metal 4 NAX JIT cache, and core quant/verify/NAX primitives.
#include "rumlx_primitives_common.h"

namespace rumlx {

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


namespace {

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


} // namespace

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
