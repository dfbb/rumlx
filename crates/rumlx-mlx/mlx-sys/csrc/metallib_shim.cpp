// Custom C ABI shim bridging MLX C++ metallib path injection and Metal 4 NAX
// capability inspection into `rumlx-mlx`.
//
// Upstream `mlx-c` does not expose `mlx::core::metal::set_metallib_path`, which
// is required for a standalone relocatable single-binary `rumlx` executable.

#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/c/error.h"

#include <cstddef>
#include <cstring>
#include <exception>
#include <string>

extern "C" int rumlx_mlx_set_metallib_path(const char* path) {
  if (path == nullptr || path[0] == '\0') {
    mlx_error("rumlx_mlx_set_metallib_path: path must be non-empty");
    return 1;
  }
  try {
    mlx::core::metal::set_metallib_path(std::string(path));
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

extern "C" bool rumlx_mlx_is_nax_available(void) {
  try {
    return mlx::core::metal::is_nax_available();
  } catch (...) {
    return false;
  }
}
