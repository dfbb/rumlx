// Custom C ABI shim bridging MLX C++ metallib path injection, native MLX
// `is_nax_available()`, and an independent host Metal 4 NAX capability probe
// into `rumlx-mlx`.
//
// Upstream `mlx-c` does not expose `mlx::core::metal::set_metallib_path` or
// `mlx::core::metal::is_nax_available`, which are required for a standalone
// relocatable single-binary `rumlx` executable.

#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/c/error.h"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <cstddef>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>

namespace {
std::mutex g_metallib_path_mtx;
} // namespace

extern "C" int rumlx_mlx_set_metallib_path(const char* path) {
  if (path == nullptr || path[0] == '\0') {
    mlx_error("rumlx_mlx_set_metallib_path: path must be non-empty");
    return 1;
  }
  try {
    std::lock_guard<std::mutex> lock(g_metallib_path_mtx);
    std::string next_path(path);
    if (mlx::core::metal::get_metallib_path() == next_path) {
      return 0;
    }
    mlx::core::metal::set_metallib_path(next_path);
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    mlx_error("rumlx_mlx_set_metallib_path: unknown C++ exception");
    return 1;
  }
}

extern "C" int rumlx_mlx_get_metallib_path(char* buf, size_t buf_len) {
  if (buf == nullptr || buf_len == 0) {
    return 1;
  }
  try {
    std::lock_guard<std::mutex> lock(g_metallib_path_mtx);
    const std::string& p = mlx::core::metal::get_metallib_path();
    std::strncpy(buf, p.c_str(), buf_len - 1);
    buf[buf_len - 1] = '\0';
    return 0;
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  } catch (...) {
    return 1;
  }
}

extern "C" bool mlx_metal_is_nax_available(void) {
  try {
    return mlx::core::metal::is_nax_available();
  } catch (...) {
    return false;
  }
}

extern "C" bool rumlx_mlx_is_nax_available(void) {
  return mlx_metal_is_nax_available();
}

extern "C" bool rumlx_host_has_metal4_nax(void) {
  static bool cached = []() -> bool {
    try {
      if (__builtin_available(macOS 26.2, *)) {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto dev = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        if (!dev) {
          return false;
        }
        return dev->supportsFamily(MTL::GPUFamilyMetal4) &&
            dev->supportsFamily(MTL::GPUFamilyApple10);
      }
      return false;
    } catch (...) {
      return false;
    }
  }();
  return cached;
}
