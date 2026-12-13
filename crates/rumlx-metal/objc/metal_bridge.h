#ifndef RUMLX_METAL_BRIDGE_H
#define RUMLX_METAL_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Cooperative-tensor fragment layout probed at runtime on macOS 26+ Apple7+ GPUs.
// 0 = Unknown (mpp::tensor_ops unavailable), 1 = Consecutive (M5/M6 NAX), 2 = Pairs (M1-M4 macOS 26+).
typedef struct {
    char name[256];
    uint64_t recommended_max_working_set_size;
    uint64_t max_buffer_length;
    uint32_t architecture_gen;
    uint32_t has_metal4_nax;
    uint32_t fragment_layout;
} rumlx_metal_device_info;

typedef struct rumlx_metal_ctx rumlx_metal_ctx;
typedef struct rumlx_metal_stream rumlx_metal_stream;

typedef struct {
    void *buffer;           // Retained MTLBuffer handle, or NULL for inline setBytes
    const void *bytes;      // Pointer to inline constant data when buffer == NULL
    size_t offset_or_len;   // Byte offset into buffer, or byte length of inline bytes
    uint32_t index;         // Metal [[buffer(index)]] slot
} rumlx_metal_binding;

typedef void (*rumlx_metal_deallocator_fn)(void *user_data);
typedef void (*rumlx_metal_completed_fn)(void *user_data);

int rumlx_metal_probe(rumlx_metal_device_info *info, char *err_buf, size_t err_cap);

rumlx_metal_ctx *rumlx_metal_ctx_create(const uint8_t *base_lib,
                                        size_t base_len,
                                        const uint8_t *nax_lib,
                                        size_t nax_len,
                                        char *err_buf,
                                        size_t err_cap);

rumlx_metal_ctx *rumlx_metal_ctx_create_ex(const uint8_t *base_lib,
                                           size_t base_len,
                                           const uint8_t *nax_lib,
                                           size_t nax_len,
                                           const char *nax_reg_src,
                                           size_t nax_reg_src_len,
                                           char *err_buf,
                                           size_t err_cap);

void rumlx_metal_ctx_destroy(rumlx_metal_ctx *ctx);

void rumlx_metal_ctx_info(const rumlx_metal_ctx *ctx, rumlx_metal_device_info *out);

uint64_t rumlx_metal_ctx_current_allocated_bytes(const rumlx_metal_ctx *ctx);

int rumlx_metal_ctx_has_nax_library(const rumlx_metal_ctx *ctx);

// Returns unretained id<MTLDevice> pointer for crate-internal bridges (e.g., CVMetalTextureCache).
void *rumlx_metal_ctx_device_handle(const rumlx_metal_ctx *ctx);

void *rumlx_metal_buffer_alloc(rumlx_metal_ctx *ctx,
                               size_t bytes,
                               int private_storage,
                               char *err_buf,
                               size_t err_cap);

// Zero-copy wrapper over page-aligned host memory (e.g., read-only mmap).
// On success, Metal invokes `deallocator(user_data)` when the MTLBuffer is finally released.
// On failure (returns NULL), `deallocator` is NOT invoked.
void *rumlx_metal_buffer_wrap_nocopy(rumlx_metal_ctx *ctx,
                                     void *addr,
                                     size_t bytes,
                                     rumlx_metal_deallocator_fn deallocator,
                                     void *user_data,
                                     char *err_buf,
                                     size_t err_cap);

// Sets MTLPurgeableState: 0 = KeepCurrent, 1 = NonVolatile, 2 = Volatile, 3 = Empty.
// Returns the previous purgeable state (1 = NonVolatile, 2 = Volatile, 3 = Empty, 0 on null).
int rumlx_metal_buffer_set_purgeable(void *buf, int state);

void *rumlx_metal_buffer_contents(void *buf);
size_t rumlx_metal_buffer_length(void *buf);
void rumlx_metal_buffer_release(void *buf);

// Pre-resolves and caches a compute pipeline state handle (retained id<MTLComputePipelineState>).
void *rumlx_metal_pipeline_resolve(rumlx_metal_ctx *ctx,
                                   const char *kernel_name,
                                   int use_nax_lib,
                                   char *err_buf,
                                   size_t err_cap);

void rumlx_metal_pipeline_release(void *pso);

rumlx_metal_stream *rumlx_metal_stream_create(rumlx_metal_ctx *ctx,
                                              char *err_buf,
                                              size_t err_cap);

void rumlx_metal_stream_destroy(rumlx_metal_stream *stream);

int rumlx_metal_stream_commit(rumlx_metal_stream *stream, char *err_buf, size_t err_cap);

int rumlx_metal_stream_sync(rumlx_metal_stream *stream, char *err_buf, size_t err_cap);

// Attaches an asynchronous completion callback to the current command buffer (or immediately
// commits a fence if only previously committed command buffers are pending). If no work is
// pending at all, invokes `callback(user_data)` synchronously before returning 1.
int rumlx_metal_stream_add_completed_handler(rumlx_metal_stream *stream,
                                             rumlx_metal_completed_fn callback,
                                             void *user_data,
                                             int commit_now,
                                             char *err_buf,
                                             size_t err_cap);

int rumlx_metal_stream_dispatch(rumlx_metal_stream *stream,
                                const char *kernel_name,
                                int use_nax_lib,
                                const rumlx_metal_binding *bindings,
                                size_t num_bindings,
                                size_t tg_mem_bytes,
                                uint32_t tg_mem_index,
                                uint32_t grid_x,
                                uint32_t grid_y,
                                uint32_t grid_z,
                                uint32_t tpg_x,
                                uint32_t tpg_y,
                                uint32_t tpg_z,
                                int dispatch_threads,
                                char *err_buf,
                                size_t err_cap);

int rumlx_metal_stream_dispatch_pso(rumlx_metal_stream *stream,
                                    void *pso,
                                    const rumlx_metal_binding *bindings,
                                    size_t num_bindings,
                                    size_t tg_mem_bytes,
                                    uint32_t tg_mem_index,
                                    uint32_t grid_x,
                                    uint32_t grid_y,
                                    uint32_t grid_z,
                                    uint32_t tpg_x,
                                    uint32_t tpg_y,
                                    uint32_t tpg_z,
                                    int dispatch_threads,
                                    char *err_buf,
                                    size_t err_cap);

// Encodes C = alpha * op(A) * op(B) + beta * C using cached MPSMatrixMultiplication on the
// stream's active command buffer. dtype: 0 = Float16, 1 = Float32.
int rumlx_metal_stream_mps_gemm(rumlx_metal_stream *stream,
                                void *buf_a,
                                size_t off_a,
                                void *buf_b,
                                size_t off_b,
                                void *buf_c,
                                size_t off_c,
                                uint32_t M,
                                uint32_t N,
                                uint32_t K,
                                uint32_t lda,
                                uint32_t ldb,
                                uint32_t ldc,
                                int transpose_a,
                                int transpose_b,
                                double alpha,
                                double beta,
                                int dtype,
                                char *err_buf,
                                size_t err_cap);

// Extended cached MPSMatrixMultiplication supporting mixed input/output dtypes
// (e.g., dtype_in = 0 [Float16], dtype_out = 1 [Float32]).
int rumlx_metal_stream_mps_gemm_ex(rumlx_metal_stream *stream,
                                   void *buf_a,
                                   size_t off_a,
                                   void *buf_b,
                                   size_t off_b,
                                   void *buf_c,
                                   size_t off_c,
                                   uint32_t M,
                                   uint32_t N,
                                   uint32_t K,
                                   uint32_t lda,
                                   uint32_t ldb,
                                   uint32_t ldc,
                                   int transpose_a,
                                   int transpose_b,
                                   double alpha,
                                   double beta,
                                   int dtype_in,
                                   int dtype_out,
                                   char *err_buf,
                                   size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif // RUMLX_METAL_BRIDGE_H
