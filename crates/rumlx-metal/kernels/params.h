#ifndef RUMLX_METAL_PARAMS_H
#define RUMLX_METAL_PARAMS_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
typedef uint uint32_t;
typedef int int32_t;
#else
#include <stdint.h>
#endif

// Parameter blocks shared verbatim across Rust (`#[repr(C)]`), Objective-C, and Metal shaders.
// Every struct consists exclusively of 32-bit scalar fields for identical layout.

struct RumlxGemmParams {
    int32_t M;
    int32_t N;
    int32_t K;
    int32_t a_stride;       // elements between rows of A
    int32_t w_stride;       // elements (i8/f16/bf16) or nibbles (i4) between rows of W
    int32_t c_stride;       // elements between rows of output C (or residual X)
    int32_t groups;         // K / group_size for grouped W4A8
    int32_t g_stride;       // elements between rows of gate table
    int32_t has_bias;       // 1 if bias[N] buffer is valid
    int32_t has_residual;   // 1 if C += v (or C += gate[rtype[m], n] * v when has_gate == 1)
    int32_t has_gate;       // 1 if residual add multiplies by gate[rtype[m] * g_stride + n]
    int32_t has_lora;       // 1 if LoRA low-rank accumulation is enabled
    int32_t lora_rank;      // R
    int32_t lora_t_stride;  // elements between rows of lora_t [M, R]
    int32_t lora_b_stride;  // elements between rows of lora_b [N, R]
    float lora_scale;       // scalar multiplier for LoRA term
};

struct RumlxHadamardQuantParams {
    uint32_t M;
    uint32_t K;             // must be a multiple of 256
    uint32_t in_stride;     // elements between rows of input (for mode=1, row holds 2*K elements)
    uint32_t out_stride;    // elements between rows of int8 output
    uint32_t seed;          // deterministic random sign seed (0 => all +1, non-zero => hash signs)
    uint32_t mode;          // 0: plain, 1: SwiGLU [val(K) | gate(K)], 2: RMSNorm + AdaLN mod
    uint32_t mod_stride;    // elements between rows of mod table ([2][K] = scale', shift)
    float eps;              // RMSNorm epsilon (used when mode == 2)
};

struct RumlxRmsNormParams {
    uint32_t M;
    uint32_t D;
    uint32_t x_stride;
    uint32_t out_stride;
    uint32_t has_weight;
    uint32_t has_mod;
    uint32_t mod_stride;
    float eps;
};

struct RumlxRopeParams {
    uint32_t M;             // tokens
    uint32_t H;             // heads
    uint32_t D;             // head_dim
    uint32_t rot_dim;       // rotated channels per head (<= D, even)
    uint32_t in_stride;     // elements between token rows (usually H * D)
    uint32_t out_stride;    // elements between token rows
    uint32_t qk_norm;       // 1 to apply per-head RMSNorm before RoPE
    float eps;
};

struct RumlxVsaParams {
    uint32_t tokens;
    uint32_t heads;
    uint32_t head_dim;
    uint32_t num_tiles;
    uint32_t prefix_tiles;
    uint32_t kept_video_tiles;
    uint32_t has_gate;
    float scale;
};

struct RumlxFlashAttnParams {
    uint32_t tokens;
    uint32_t heads;
    uint32_t head_dim;
    float scale;
};

struct RumlxGroupNormParams {
    uint32_t N;             // batch size
    uint32_t C;             // channels (multiple of groups)
    uint32_t spatial;       // H * W (or T * H * W)
    uint32_t groups;
    uint32_t silu;          // 1 to apply SiLU after affine transform
    uint32_t has_affine;    // 1 if gamma/beta buffers are valid
    float eps;
    uint32_t pad0;
};

struct RumlxConv2dParams {
    uint32_t N;
    uint32_t C_in;
    uint32_t H_in;
    uint32_t W_in;
    uint32_t C_out;
    uint32_t H_out;
    uint32_t W_out;
    uint32_t kh;
    uint32_t kw;
    uint32_t stride_h;
    uint32_t stride_w;
    uint32_t pad_h;
    uint32_t pad_w;
    uint32_t has_bias;
    uint32_t silu;
    uint32_t pad0;
};

struct RumlxConv3dParams {
    uint32_t N;
    uint32_t C_in;
    uint32_t T_in;
    uint32_t H_in;
    uint32_t W_in;
    uint32_t C_out;
    uint32_t T_out;
    uint32_t H_out;
    uint32_t W_out;
    uint32_t kt;
    uint32_t kh;
    uint32_t kw;
    uint32_t stride_t;
    uint32_t stride_h;
    uint32_t stride_w;
    uint32_t pad_t;
    uint32_t pad_h;
    uint32_t pad_w;
    uint32_t has_bias;
    uint32_t silu;
};

struct RumlxUpsampleParams {
    uint32_t N;
    uint32_t C;
    uint32_t H_in;
    uint32_t W_in;
    uint32_t scale_h;
    uint32_t scale_w;
    uint32_t pad0;
    uint32_t pad1;
};

struct RumlxElemParams {
    uint32_t count;
    uint32_t rows;
    uint32_t cols;
    uint32_t stride;
    float alpha;
    float beta;
    uint32_t pad0;
    uint32_t pad1;
};

#endif // RUMLX_METAL_PARAMS_H
