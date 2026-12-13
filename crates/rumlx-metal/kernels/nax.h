// Metal 4 Neural Accelerator (NAX) register-fragment helpers for M5/M6 Apple Silicon GPUs.
// Compiled exclusively into `rumlx_nax.metallib` with `-std=metal4.0 -mmacosx-version-min=26.0`
// and loaded at runtime ONLY when `has_metal4_nax == true`.
#ifndef RUMLX_NAX_H
#define RUMLX_NAX_H

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

namespace rumlx_nax {

template <typename T>
using frag = vec<T, 8>;

// (column, row) of the first element this SIMD lane owns within a 16x16 NAX tile.
inline short2 coord() {
    const ushort lane = __metal_get_thread_index_in_simdgroup(ushort());
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    return short2{fn, fm};
}

template <typename T, typename U>
inline void load_rows(thread frag<T> &f, const device U *src, int ld, short2 sc, int rows) {
    src += sc.y * ld + sc.x;
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; i++) {
        const bool ok = sc.y + i * 8 < rows;
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++) {
            f[i * 4 + j] = ok ? static_cast<T>(src[i * 8 * ld + j]) : T(0);
        }
    }
}

template <typename T, typename U>
inline void load_tg(thread frag<T> &f, const threadgroup U *src, int ld, short2 sc) {
    src += sc.y * ld + sc.x;
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; i++) {
        const vec<U, 4> v = *(const threadgroup vec<U, 4> *)(src + i * 8 * ld);
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++) {
            f[i * 4 + j] = static_cast<T>(v[j]);
        }
    }
}

template <typename T, typename U>
inline void store_rows(const thread frag<T> &f, device U *dst, int ld, short2 sc, int rows) {
    dst += sc.y * ld + sc.x;
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; i++) {
        if (sc.y + i * 8 < rows) {
#pragma clang loop unroll(full)
            for (short j = 0; j < 4; j++) {
                dst[i * 8 * ld + j] = static_cast<U>(f[i * 4 + j]);
            }
        }
    }
}

// 16x32x16 SIMD-group NAX multiply-accumulate: [c0 c1] += a * [b0 b1].
template <typename CT, typename AT, typename BT, bool TA, bool TB>
inline void mma(thread frag<CT> &c0,
                thread frag<CT> &c1,
                const thread frag<AT> &a,
                const thread frag<BT> &b0,
                const thread frag<BT> &b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, TA, TB, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<AT, BT, CT>();
    auto cb = op.template get_right_input_cooperative_tensor<AT, BT, CT>();
    auto cc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ca)>,
        metal::remove_addrspace_t<decltype(cb)>,
        CT>();
#pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) {
        ca[i] = a[i];
        cb[i] = b0[i];
        cb[8 + i] = b1[i];
        cc[i] = c0[i];
        cc[8 + i] = c1[i];
    }
    op.run(ca, cb, cc);
#pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) {
        c0[i] = cc[i];
        c1[i] = cc[8 + i];
    }
}

} // namespace rumlx_nax

#endif // RUMLX_NAX_H
