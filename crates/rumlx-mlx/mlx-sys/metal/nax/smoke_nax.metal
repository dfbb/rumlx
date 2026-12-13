// Metal 4.0 NAX smoke kernels compiled into `rumlx_mlx_nax.metallib`
// with `-std=metal4.0 -mmacosx-version-min=26.2` (loaded only on M5/M6 macOS 26.2+).
//
// Strictly uses plural `execution_simdgroups<N>` for offline matmul2d kernels
// to avoid Xcode's offline `.air -> .metallib` singular `execution_simdgroup` bug.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

kernel void rumlx_smoke_add_nax_f32(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid < n) {
    out[gid] = a[gid] + b[gid];
  }
}

kernel void rumlx_smoke_matmul_nax_f16(
    device half* a [[buffer(0)]],
    device half* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant int& m [[buffer(3)]],
    constant int& n [[buffer(4)]],
    constant int& k [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr int TM = 32;
  constexpr int TN = 32;
  const int m0 = int(tgid.y) * TM;
  const int n0 = int(tgid.x) * TN;
  if (m0 >= m || n0 >= n) {
    return;
  }

  array<int, 2> a_str = {1, k};
  array<int, 2> b_str = {1, k};
  tensor<device half, dextents<int, 2>, tensor_inline> A(
      a, dextents<int, 2>(k, m), a_str);
  tensor<device half, dextents<int, 2>, tensor_inline> B(
      b, dextents<int, 2>(k, n), b_str);

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, static_cast<int>(dynamic_extent), false, true, true,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;

  auto tA = A.slice(0, m0);
  auto tB = B.slice(0, n0);
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(tA), decltype(tB), float>();
  op.run(tA, tB, acc);

  array<int, 2> c_str = {1, n};
  tensor<device float, dextents<int, 2>, tensor_inline> C(
      c, dextents<int, 2>(n, m), c_str);
  auto tC = C.slice(n0, m0);
  acc.store(tC);
}
