// Baseline Metal 3.2 smoke kernel compiled into `rumlx_mlx_base.metallib`
// with `-std=metal3.2 -mmacosx-version-min=15.0` (compatible with M1–M6).

#include <metal_stdlib>
using namespace metal;

kernel void rumlx_smoke_add_f32(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid < n) {
    out[gid] = a[gid] + b[gid];
  }
}
