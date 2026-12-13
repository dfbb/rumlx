// C++ `mlx::core::Primitive` bridge for rumlx custom Metal 3.2 & Metal 4.0 NAX
// kernels packaged in `rumlx_mlx_base.metallib` and `rumlx_mlx_nax.metallib`.
//
// Strictly uses MLX v0.32.5 public/Metal backend interfaces:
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

#include <algorithm>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace rumlx {

namespace {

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

} // namespace

/**
 * Shared base class for rumlx custom Metal primitives built on MLX v0.32.5.
 *
 * Subclasses override `eval_gpu`, `name`, `output_shapes`, and `is_equivalent`,
 * and construct outputs via `mlx::core::array::make_arrays(...)`.
 */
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

  static void allocate_output(mlx::core::array& out) {
    out.set_data(mlx::core::allocator::malloc(out.nbytes()));
  }
};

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

    const std::string lib_name =
        use_nax_ ? "rumlx_mlx_nax" : "rumlx_mlx_base";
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

} // namespace rumlx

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
      throw std::invalid_argument(
          "[rumlx_prim_smoke_add] input shapes must match");
    }
    if (arr_a.dtype() != mlx::core::float32 ||
        arr_b.dtype() != mlx::core::float32) {
      throw std::invalid_argument(
          "[rumlx_prim_smoke_add] inputs must have float32 dtype");
    }
    auto stream = mlx_stream_get_(s);
    auto prim = std::make_shared<rumlx::RumlxSmokeAddPrimitive>(stream, use_nax);
    auto outputs = mlx::core::array::make_arrays(
        {arr_a.shape()},
        {mlx::core::float32},
        prim,
        {arr_a, arr_b});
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
