# Idempotent CMake patch script executed via FetchContent_Declare(mlx ... PATCH_COMMAND ...)
# before MLX's add_subdirectory() is evaluated.
#
# Decouples MLX v0.32.5's two NAX compile-time gates from CMAKE_OSX_DEPLOYMENT_TARGET=15.0:
#   1. Top-level CMakeLists.txt: keeps MLX_METAL_VERSION probed at CMAKE_OSX_DEPLOYMENT_TARGET
#      (320 on 15.0) for baseline offline mlx.metallib, and adds an independent Metal 4.0
#      compiler probe (`MLX_METAL4_VERSION`, 400 when macOS >= 26.2 SDK is installed).
#   2. mlx/backend/metal/CMakeLists.txt (JIT path) and
#      mlx/backend/metal/kernels/CMakeLists.txt (no-JIT path): gate NAX on
#      `(MLX_METAL_VERSION >= 400 OR MLX_METAL4_VERSION >= 400) AND MACOS_SDK_VERSION >= 26.2`,
#      while runtime dispatch remains safely guarded by `__builtin_available(macOS 26.2, *)`
#      and GPU generation checks in `mlx/backend/metal/device.cpp`.

if(NOT DEFINED MLX_SRC_DIR OR MLX_SRC_DIR STREQUAL "")
  set(MLX_SRC_DIR "${CMAKE_CURRENT_BINARY_DIR}")
endif()

function(rumlx_patch_file FILE_PATH OLD_TEXT NEW_TEXT LABEL)
  if(NOT EXISTS "${FILE_PATH}")
    message(FATAL_ERROR "[patch_mlx_nax] Missing expected MLX file: ${FILE_PATH}")
  endif()

  file(READ "${FILE_PATH}" CONTENT)
  string(FIND "${CONTENT}" "RUMLX_NAX_PATCH_APPLIED" MARKER_POS)
  if(NOT MARKER_POS EQUAL -1)
    message(STATUS "[patch_mlx_nax] Already applied to ${LABEL}")
    return()
  endif()

  string(FIND "${CONTENT}" "${OLD_TEXT}" OLD_POS)
  if(OLD_POS EQUAL -1)
    message(FATAL_ERROR "[patch_mlx_nax] Expected pattern not found in ${LABEL} (${FILE_PATH})")
  endif()

  string(REPLACE "${OLD_TEXT}" "${NEW_TEXT}" UPDATED "${CONTENT}")
  file(WRITE "${FILE_PATH}" "${UPDATED}")
  message(STATUS "[patch_mlx_nax] Patched ${LABEL}")
endfunction()

# 1. Top-level CMakeLists.txt: add independent Metal 4.0 probe (`MLX_METAL4_VERSION`)
set(TOP_OLD
[=[    # Get Metal version.
    set(XCRUN_FLAGS "-mmacosx-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET}")
    execute_process(
      COMMAND
        zsh "-c"
        "echo \"__METAL_VERSION__\" | xcrun -sdk macosx metal ${XCRUN_FLAGS} -E -x metal -P - | tail -1"
      OUTPUT_VARIABLE MLX_METAL_VERSION
      OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    message(STATUS "Metal version: ${MLX_METAL_VERSION}")
  else()
    set(MLX_METAL_VERSION 0)
  endif()]=])

set(TOP_NEW
[=[    # RUMLX_NAX_PATCH_APPLIED
    # Get Metal version for baseline offline kernels (kept at CMAKE_OSX_DEPLOYMENT_TARGET).
    set(XCRUN_FLAGS "-mmacosx-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET}")
    execute_process(
      COMMAND
        zsh "-c"
        "echo \"__METAL_VERSION__\" | xcrun -sdk macosx metal ${XCRUN_FLAGS} -E -x metal -P - | tail -1"
      OUTPUT_VARIABLE MLX_METAL_VERSION
      OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    message(STATUS "Metal version: ${MLX_METAL_VERSION}")

    # Independent Metal 4.0 compiler probe for NAX (decoupled from CMAKE_OSX_DEPLOYMENT_TARGET=15.0).
    execute_process(
      COMMAND
        zsh "-c"
        "echo \"__METAL_VERSION__\" | xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.2 -E -x metal -P - 2>/dev/null | tail -1"
      OUTPUT_VARIABLE MLX_METAL4_VERSION
      RESULT_VARIABLE MLX_METAL4_PROBE_RC
      OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT MLX_METAL4_PROBE_RC EQUAL 0 OR NOT MLX_METAL4_VERSION MATCHES "^[0-9]+$")
      set(MLX_METAL4_VERSION 0)
    endif()
    message(STATUS "Metal 4.0 NAX probe version: ${MLX_METAL4_VERSION}")
  else()
    set(MLX_METAL_VERSION 0)
    set(MLX_METAL4_VERSION 0)
  endif()]=])

rumlx_patch_file("${MLX_SRC_DIR}/CMakeLists.txt" "${TOP_OLD}" "${TOP_NEW}" "CMakeLists.txt")

# 2. mlx/backend/metal/CMakeLists.txt: decouple JIT NAX macro gate from deployment target
set(METAL_OLD
[=[  if(MLX_METAL_VERSION GREATER_EQUAL 400
     AND MACOS_SDK_VERSION VERSION_GREATER_EQUAL 26.2
     AND CMAKE_OSX_DEPLOYMENT_TARGET VERSION_GREATER_EQUAL 26.2)]=])

set(METAL_NEW
[=[  # RUMLX_NAX_PATCH_APPLIED
  if((MLX_METAL_VERSION GREATER_EQUAL 400
      OR MLX_METAL4_VERSION GREATER_EQUAL 400)
     AND MACOS_SDK_VERSION VERSION_GREATER_EQUAL 26.2)]=])

rumlx_patch_file(
  "${MLX_SRC_DIR}/mlx/backend/metal/CMakeLists.txt"
  "${METAL_OLD}"
  "${METAL_NEW}"
  "mlx/backend/metal/CMakeLists.txt")

# 3. mlx/backend/metal/kernels/CMakeLists.txt: decouple no-JIT NAX gate as well
set(KERNELS_OLD
[=[  if(MLX_METAL_VERSION GREATER_EQUAL 400
     AND MACOS_SDK_VERSION VERSION_GREATER_EQUAL 26.2
     AND CMAKE_OSX_DEPLOYMENT_TARGET VERSION_GREATER_EQUAL 26.2)

    build_kernel(steel/gemm/kernels/steel_gemm_fused_nax ${STEEL_NAX_HEADERS})
    build_kernel(steel/gemm/kernels/steel_gemm_gather_nax ${STEEL_NAX_HEADERS})
    build_kernel(steel/gemm/kernels/steel_gemm_splitk_nax ${STEEL_NAX_HEADERS})
    build_kernel(steel/gemm/kernels/steel_gemm_segmented_nax
                 ${STEEL_NAX_HEADERS})
    build_kernel(steel/gemm/kernels/steel_gemm_thin_nax ${STEEL_NAX_HEADERS})

    build_kernel(quantized_nax quantized_nax.h ${STEEL_NAX_HEADERS})
    build_kernel(gated_delta_update_nax gated_delta_update_nax.h
                 gated_delta_nax_ops.h ${STEEL_NAX_HEADERS})
    build_kernel(gated_delta_update_nax_vjp gated_delta_update_nax_vjp.h
                 gated_delta_nax_ops.h ${STEEL_NAX_HEADERS})
    build_kernel(fp_quantized_nax fp4.h fp8.h fp_quantized_nax.h
                 ${STEEL_NAX_HEADERS})

    build_kernel(steel/attn/kernels/steel_attention_nax
                 ${STEEL_NAX_ATTN_HEADERS})]=])

set(KERNELS_NEW
[=[  # RUMLX_NAX_PATCH_APPLIED
  if((MLX_METAL_VERSION GREATER_EQUAL 400
      OR MLX_METAL4_VERSION GREATER_EQUAL 400)
     AND MACOS_SDK_VERSION VERSION_GREATER_EQUAL 26.2)

    set(_RUMLX_SAVED_DEPLOY "${CMAKE_OSX_DEPLOYMENT_TARGET}")
    if(CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS 26.2)
      set(CMAKE_OSX_DEPLOYMENT_TARGET "26.2")
    endif()
    build_kernel(steel/gemm/kernels/steel_gemm_fused_nax ${STEEL_NAX_HEADERS})
    build_kernel(steel/gemm/kernels/steel_gemm_gather_nax ${STEEL_NAX_HEADERS})
    build_kernel(steel/gemm/kernels/steel_gemm_splitk_nax ${STEEL_NAX_HEADERS})
    build_kernel(steel/gemm/kernels/steel_gemm_segmented_nax
                 ${STEEL_NAX_HEADERS})
    build_kernel(steel/gemm/kernels/steel_gemm_thin_nax ${STEEL_NAX_HEADERS})

    build_kernel(quantized_nax quantized_nax.h ${STEEL_NAX_HEADERS})
    build_kernel(gated_delta_update_nax gated_delta_update_nax.h
                 gated_delta_nax_ops.h ${STEEL_NAX_HEADERS})
    build_kernel(gated_delta_update_nax_vjp gated_delta_update_nax_vjp.h
                 gated_delta_nax_ops.h ${STEEL_NAX_HEADERS})
    build_kernel(fp_quantized_nax fp4.h fp8.h fp_quantized_nax.h
                 ${STEEL_NAX_HEADERS})

    build_kernel(steel/attn/kernels/steel_attention_nax
                 ${STEEL_NAX_ATTN_HEADERS})
    set(CMAKE_OSX_DEPLOYMENT_TARGET "${_RUMLX_SAVED_DEPLOY}")]=])

rumlx_patch_file(
  "${MLX_SRC_DIR}/mlx/backend/metal/kernels/CMakeLists.txt"
  "${KERNELS_OLD}"
  "${KERNELS_NEW}"
  "mlx/backend/metal/kernels/CMakeLists.txt")
