// Common interface for all 2D convolution implementations.
//
// Operation (see README): cross-correlation, zero padding, same-size output.
//   out[r][c] = sum_{ch,i,j} k[ch][i][j] * in[ch][r + i - R][c + j - R],  R = K / 2
// All arrays are row-major FP32. K must be odd.
//
// Multi-channel input uses CHW layout: `in` is C planes of H*W floats and `k`
// is C slices of K*K floats, one per input channel. The output is a single
// H*W plane; the channels are summed. Every implementation takes C (the CUDA
// variants through CudaConv::C).
#pragma once

#include <cstddef>  // std::size_t, used by convolve()

// Sums each output pixel over channel, then filter row, then filter column.
void conv2d_seq(const float* in, float* out, const float* k,
                int C, int H, int W, int K);

// OpenMP versions use OMP_NUM_THREADS / OMP_SCHEDULE (or omp_set_*) for
// their row-parallel loops with schedule(runtime). Like conv2d_seq, each
// sums every output pixel over channel, then filter row, then filter column.
void conv2d_omp(const float* in, float* out, const float* k,
                int C, int H, int W, int K);

// SIMD across output columns for each filter tap.
void conv2d_omp_simd(const float* in, float* out, const float* k,
                     int C, int H, int W, int K);

// SIMD across blocks of output columns, retaining block-local sums.
void conv2d_omp_blocked(const float* in, float* out, const float* k,
                        int C, int H, int W, int K);

// Tiles of 4 output rows x 16 columns, with the tile's running sums kept in
// registers across all channels and filter taps.
void conv2d_omp_tiled(const float* in, float* out, const float* k,
                      int C, int H, int W, int K);

//optimized version for the large size matrices
//image rectangle shape handled
//zero-padding,kernel square matrix with odd size
void convolve(
    const float *image,
    float *output,
    const float *mask,
    std::size_t height,
    std::size_t width,
    std::size_t m
);
// ---------------------------------------------------------------------------
// CUDA version (src/cuda/conv2d_cuda.cu). Every function below prints the error
// and exits if any CUDA call fails.

// Same interface as conv2d_seq: host pointers in and out, C input channels.
// Allocates device memory, copies in, runs with a 32x8 thread block, copies
// back, frees. One thread per output pixel, summing over all C channels.
void conv2d_cuda(const float* in, float* out, const float* k,
                 int C, int H, int W, int K);

// Lower-level pieces for benchmarking: allocation happens once, outside the
// timed loop, and each stage of a run is timed on the GPU with cudaEvents.
// d_in holds C*H*W floats, d_k C*K*K, and d_out H*W.
struct CudaConv {
    int C = 1, H = 0, W = 0, K = 0;
    float* d_in = nullptr;
    float* d_out = nullptr;
    float* d_k = nullptr;
    void* events[4] = {};  // cudaEvent_t, opaque so this header stays plain C++
};

struct CudaTimes {
    float h2d_ms = 0;     // input and filter copied host -> device
    float kernel_ms = 0;  // kernel only
    float d2h_ms = 0;     // output copied device -> host
};

void cuda_init();  // create the CUDA context now so later timings exclude it
int cuda_max_threads_per_block();
CudaConv cuda_conv_alloc(int C, int H, int W, int K);
void cuda_conv_free(CudaConv& c);
CudaTimes cuda_conv_run(const CudaConv& c, const float* in, float* out,
                        const float* k, int bx, int by);

// Check whether a block and its grid fit the GPU's launch limits.
bool cuda_block_supported(int H, int W, int bx, int by);

// Additional CUDA experiments (src/cuda/conv2d_cuda_variants.cu).
// Unlike the functions above, these throw std::exception on errors.
enum class CudaVariant {
    Tiled,           // `cuda_opt`: shared-memory image tile, global-memory filter
    Constant,        // one output per thread, constant-memory filter
    TiledConstant,   // shared-memory image tile, constant-memory filter
    MultiOutput,             // two outputs per thread, global-memory filter
    MultiOutputConstant,     // two outputs per thread, constant-memory filter
    MultiOutputTiled,         // two outputs per thread, shared-memory image
    MultiOutputTiledConstant // two outputs per thread, shared image and constant filter
};

// Uses the same reusable buffers, host pointers, and event timings as
// cuda_conv_run, including C input channels from cuda_conv_alloc.
// Constant-memory variants hold all C filter slices in constant memory and
// need C*K*K <= 4096 (odd K up to 63 for one channel); otherwise they throw
// std::invalid_argument.
CudaTimes cuda_conv_run_variant(const CudaConv& c, const float* in, float* out,
                                const float* k, int bx, int by,
                                CudaVariant variant);

// Pinned host memory and stream pipelining (src/cuda/conv2d_cuda_pipelined.cu).
// These change only how data moves between host and device; the kernels
// above are unchanged.
//
// cuda_host_pin page-locks an existing host buffer (cudaHostRegister) so
// copies DMA straight from it; it returns false, and the buffer stays
// pageable, if the range cannot be registered. Unpin only what it pinned.
bool cuda_host_pin(const void* p, std::size_t bytes);
void cuda_host_unpin(const void* p);
int cuda_async_engines();  // copy engines: 2 means both directions at once

// `cuda_pipelined`: the output is split into `strips` bands of rows; each
// band's input rows are copied, convolved (direct kernel, as in cuda) and
// copied back on three streams, so copies in both directions overlap with
// each other and with the kernels. Overlap needs pinned in/out buffers.
struct CudaPipe {
    static constexpr int kMaxStrips = 64;
    CudaConv buf;              // device buffers, as from cuda_conv_alloc
    int strips = 1;            // 1..min(H, kMaxStrips)
    void* streams[3] = {};     // cudaStream_t: input copies, kernels, output copies
    void* ev_in[kMaxStrips] = {};  // cudaEvent_t: strip's input is on the device
    void* ev_k[kMaxStrips] = {};   // cudaEvent_t: strip's kernel is done
};
int cuda_pipe_default_strips(int H);  // up to 8 strips of at least 64 rows
CudaPipe cuda_pipe_alloc(int C, int H, int W, int K, int strips);
void cuda_pipe_free(CudaPipe& p);
void cuda_pipe_run(const CudaPipe& p, const float* in, float* out,
                   const float* k, int bx, int by);
// One call: pin in/out, run with the default strips and a 32x8 block, unpin.
void conv2d_cuda_pipelined(const float* in, float* out, const float* k,
                           int C, int H, int W, int K);
