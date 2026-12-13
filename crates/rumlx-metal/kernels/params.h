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

// ============================================================================
// Wave A Extended Optimization Parameter Blocks
// ============================================================================

struct RumlxSplitKGemmParams {
    int32_t M;
    int32_t N;
    int32_t K;
    int32_t a_stride;
    int32_t w_stride;
    int32_t k_splits;
    int32_t k_per_split;
    int32_t pad0;
};

struct RumlxSplitKReduceParams {
    int32_t M;
    int32_t N;
    int32_t k_splits;
    int32_t c_stride;
    int32_t g_stride;
    int32_t has_bias;
    int32_t has_residual;
    int32_t has_gate;
    int32_t apply_scales;
    int32_t pad0;
    int32_t pad1;
    int32_t pad2;
};

struct RumlxQkvRopeFusedParams {
    int32_t M;              // tokens
    int32_t K;              // input dim
    int32_t heads;          // number of attention heads
    int32_t head_dim;       // D (64 or 128)
    int32_t rot_dim;        // rotated channels per head (<= D, even)
    int32_t has_bias;       // 1 if bias[N_total] is bound
    int32_t has_qk_norm;    // 1 if q_norm_w / k_norm_w are bound
    int32_t head_major;     // 1 => [H, M, D], 0 => [M, H, D]
    int32_t has_gate_out;   // 1 if 4th stream (gate_compress [M, gate_dim]) is fused in weight
    int32_t gate_dim;       // usually heads * head_dim when has_gate_out == 1
    float eps;
    int32_t pad0;
};

struct RumlxFc1SwigluParams {
    int32_t M;              // tokens
    int32_t N_half;         // FFN hidden dim (half of 2*N_half)
    int32_t K;              // input dim
    int32_t a_stride;
    int32_t w_stride;
    int32_t c_stride;
    int32_t has_bias;       // 1 if bias[2*N_half] is bound
    int32_t interleaved;    // 0 => [up(N_half) | gate(N_half)], 1 => 16-row interleaved [up16, gate16, ...]
    uint32_t hadamard_seed; // when quantizing rotated output: random sign seed (0 => all +1)
    int32_t apply_hadamard; // 1 => apply 256-pt WHT + track row_amax in fused quant path
    int32_t pad0;
    int32_t pad1;
};

// flags bitmask for RumlxGateResAdalnQuantParams:
//   bit 0 (1):  has_delta_res (h = residual + (has_gate ? gate[rt]*delta : delta))
//   bit 1 (2):  has_gate
//   bit 2 (4):  write_residual (store updated h back to out_residual)
//   bit 3 (8):  has_norm_w (multiply RMSNorm by norm_w[c])
//   bit 4 (16): has_adaln_mod (apply scale' * y + shift)
//   bit 5 (32): write_normed (also write modulated F32 activation for LoRA X@A)
//   bit 6 (64): has_signs_buf (use pre-computed float signs[K] buffer instead of hash)
//   bit 7 (128): mod_add_one (1 => scale = 1.0 + mod[c], 0 => mod[c] already folded 1+scale)
struct RumlxGateResAdalnQuantParams {
    uint32_t M;
    uint32_t K;             // multiple of 256
    uint32_t x_stride;
    uint32_t out_stride;
    uint32_t gate_stride;
    uint32_t mod_stride;
    uint32_t seed;          // hash seed if !(flags & 64) (0 => pre-folded / all +1)
    uint32_t flags;
    float eps;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct RumlxWeightQuantParams {
    uint32_t N;
    uint32_t K;             // multiple of 256
    uint32_t in_stride;
    uint32_t out_stride;
    uint32_t seed;
    uint32_t group_size;    // 0 (per-row) or 128 (grouped INT4)
    uint32_t pad0;
    uint32_t pad1;
};

struct RumlxAttnNaxParams {
    uint32_t tokens;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t causal;        // 1 for causal mask (k <= q)
    uint32_t head_major;    // 1 => [H, T, D], 0 => [T, H, D]
    uint32_t num_tiles;
    uint32_t has_gate;
    float scale;
    float scale_log2;
    uint32_t pad0;
    uint32_t pad1;
};

struct RumlxQkQuantParams {
    uint32_t tokens;
    uint32_t heads;
    uint32_t head_dim;      // 64 or 128
    uint32_t head_major;    // 1 => [H, T, D], 0 => [T, H, D]
    uint32_t apply_wht;     // 1 => apply orthonormal 128-pt / 64-pt WHT before INT8 quant
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct RumlxGatedResidualParams {
    uint32_t M;
    uint32_t D;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t g_stride;
    uint32_t has_gate;
    uint32_t has_rtype;     // 1 => gate indexed by rtype[m], 0 => single gate vector [D]
    float alpha;            // scalar multiplier when has_gate == 0
};

struct RumlxAudioSnakeParams {
    uint32_t batch;
    uint32_t length;
    uint32_t channels;
    uint32_t log_params;    // 1 => alpha=exp(a), inv_beta=1/(exp(b)+1e-9); 0 => direct alpha, inv_beta
};

struct RumlxAudioIm2ColParams {
    uint32_t total_elems;
    uint32_t batch;
    uint32_t length;
    uint32_t channels;
    uint32_t kernel_size;
    uint32_t dilation;
    uint32_t stride;
    uint32_t pad_left;
    uint32_t out_len;
    uint32_t row_offset;
    uint32_t pad0;
    uint32_t pad1;
};

struct RumlxAudioCol2ImParams {
    uint32_t total_elems;
    uint32_t batch;
    uint32_t in_len;
    uint32_t out_len;
    uint32_t channels;
    uint32_t kernel_size;
    uint32_t stride;
    uint32_t padding;
    uint32_t has_bias;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct RumlxLayerNormParams {
    uint32_t M;
    uint32_t D;
    uint32_t x_stride;
    uint32_t out_stride;
    uint32_t has_weight;
    uint32_t has_bias;
    uint32_t silu;
    float eps;
};

struct RumlxVitQkvSplitRopeParams {
    uint32_t M;             // tokens
    uint32_t H;             // heads
    uint32_t D;             // head_dim
    uint32_t rot_dim;       // rotated dims per head (<= D, even)
    uint32_t qk_norm;       // 1 to apply per-head RMSNorm on Q and K
    uint32_t has_bias;      // 1 if bias[3*H*D] is added during split
    uint32_t head_major;    // 1 => [H, M, D], 0 => [M, H, D]
    float eps;
};

struct RumlxVideoUnpatchParams {
    uint32_t total_elems;
    uint32_t tiles;
    uint32_t frames;
    uint32_t height;
    uint32_t width;
    uint32_t patch_frames;  // 4 for FastH3 VideoVAE
    uint32_t patch_h;       // 16
    uint32_t patch_w;       // 16
};

struct RumlxVideoBlendTileParams {
    uint32_t total_elems;
    uint32_t canvas_w;
    uint32_t canvas_h;
    uint32_t tile_h;
    uint32_t tile_w;
    uint32_t dst_y;
    uint32_t dst_x;
    uint32_t keep_h;
    uint32_t keep_w;
    uint32_t ov_top;
    uint32_t ov_left;
    uint32_t pad0;
};

struct RumlxVideoCrossfadeParams {
    uint32_t total_elems;
    uint32_t plane_hw;
    uint32_t src_frames;
    uint32_t dst_frames;
    uint32_t src_offset;
    uint32_t copy_frames;
    uint32_t has_tail;
    uint32_t tail_frames;
    uint32_t dst_offset;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct RumlxNv12Params {
    uint32_t width;
    uint32_t height;
    uint32_t frames;
    uint32_t frame_idx;
    uint32_t planar_rgb;    // 1 => [3, frames, H, W] f32 in [0,1]; 0 => [H, W, 3] packed
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

#endif // RUMLX_METAL_PARAMS_H
