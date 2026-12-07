// Pinned host memory and stream pipelining for the CUDA convolution.
//
// The kernels in conv2d_cuda.cu and conv2d_cuda_variants.cu are left as they
// are; this file only changes how data moves between host and device, which
// is where most of a full call goes (the copies are ~94% of the single-channel
// GPU time at 2048^2).
//
// Pinning (cuda_pinned): cudaHostRegister page-locks the caller's buffers, so
// the DMA engine copies straight from them. With pageable memory the driver
// first copies each chunk into its own pinned staging buffer.
//
// Pipelining (cuda_pipelined): the output is split into bands ("strips") of
// rows and the work is spread over three streams:
//
//     up:    filter, input rows for strip 0, strip 1, strip 2, ...
//     comp:            kernel  strip 0,       strip 1, ...
//     down:                    output  strip 0,       strip 1, ...
//
// so strip s+1's input copy, strip s's kernel and strip s-1's output copy can
// run at the same time. GPUs with two copy engines copy in both directions
// at once (PCIe is full duplex), so the call can approach the longer of the
// two copies instead of their sum. Strip s needs input rows [r0-R, r1+R); the
// up stream copies, for each strip, only the rows no earlier strip has
// copied, so the input still crosses PCIe exactly once.
//
// The kernel is the direct kernel of conv2d_cuda.cu (one thread per output
// pixel, global-memory filter, channels then rows then columns) with a first
// row added, so cuda_pipelined differs from cuda only in the data movement.

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

#include "conv2d.h"

#define PIPE_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err_ = (call);                                         \
        if (err_ != cudaSuccess) {                                         \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n  in %s\n",     \
                         __FILE__, __LINE__, cudaGetErrorString(err_), #call); \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

namespace {

// Output rows [r0, r1) of the full image. Same arithmetic and summation order
// as conv2d_kernel; rows outside [r0, r1) are other strips' work.
__global__ void conv2d_rows_kernel(const float* in, float* out, const float* k,
                                   int C, int H, int W, int K, int r0, int r1)
{
    const int r = r0 + blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= r1 || c >= W) return;

    const int R = K / 2;
    const int i_lo = max(0, R - r);
    const int i_hi = min(K, H - r + R);
    const int j_lo = max(0, R - c);
    const int j_hi = min(K, W - c + R);
    const size_t plane = (size_t)H * W;
    const size_t slice = (size_t)K * K;

    float acc = 0.0f;
    for (int ch = 0; ch < C; ++ch) {
        const float* in_ch = in + ch * plane;
        const float* k_ch = k + ch * slice;
        for (int i = i_lo; i < i_hi; ++i) {
            const int y = r + i - R;
            for (int j = j_lo; j < j_hi; ++j)
                acc += k_ch[i * K + j] * in_ch[(size_t)y * W + (c + j - R)];
        }
    }
    out[(size_t)r * W + c] = acc;
}

// First output row of strip s: rows are split as evenly as possible.
int strip_start(int s, int strips, int H)
{
    return (int)((long long)s * H / strips);
}

}  // namespace

bool cuda_host_pin(const void* p, size_t bytes)
{
    if (!p || bytes == 0) return false;
    const cudaError_t err = cudaHostRegister(const_cast<void*>(p), bytes,
                                             cudaHostRegisterDefault);
    if (err == cudaSuccess) return true;
    // Small buffers can share a page with memory that is already registered.
    // The copies are still correct from pageable memory, just not pinned;
    // the caller decides whether that is worth reporting.
    (void)err;
    (void)cudaGetLastError();  // clear the error so later calls don't see it
    return false;
}

void cuda_host_unpin(const void* p)
{
    PIPE_CHECK(cudaHostUnregister(const_cast<void*>(p)));
}

int cuda_async_engines()
{
    int dev = 0, n = 0;
    PIPE_CHECK(cudaGetDevice(&dev));
    PIPE_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrAsyncEngineCount, dev));
    return n;
}

int cuda_pipe_default_strips(int H)
{
    // Enough strips to overlap, but each at least 64 rows so the per-strip
    // launch and copy overhead (a few microseconds each) stays small.
    return std::max(1, std::min(8, H / 64));
}

CudaPipe cuda_pipe_alloc(int C, int H, int W, int K, int strips)
{
    CudaPipe p;
    p.buf = cuda_conv_alloc(C, H, W, K);
    p.strips = std::max(1, std::min({strips, H, CudaPipe::kMaxStrips}));
    for (void*& s : p.streams) {
        cudaStream_t st;
        PIPE_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        s = st;
    }
    for (int i = 0; i < p.strips; ++i) {
        cudaEvent_t a, b;
        PIPE_CHECK(cudaEventCreateWithFlags(&a, cudaEventDisableTiming));
        PIPE_CHECK(cudaEventCreateWithFlags(&b, cudaEventDisableTiming));
        p.ev_in[i] = a;
        p.ev_k[i] = b;
    }
    return p;
}

void cuda_pipe_free(CudaPipe& p)
{
    for (int i = 0; i < p.strips; ++i) {
        if (p.ev_in[i]) PIPE_CHECK(cudaEventDestroy((cudaEvent_t)p.ev_in[i]));
        if (p.ev_k[i]) PIPE_CHECK(cudaEventDestroy((cudaEvent_t)p.ev_k[i]));
        p.ev_in[i] = p.ev_k[i] = nullptr;
    }
    for (void*& s : p.streams) {
        if (s) PIPE_CHECK(cudaStreamDestroy((cudaStream_t)s));
        s = nullptr;
    }
    cuda_conv_free(p.buf);
}

void cuda_pipe_run(const CudaPipe& p, const float* in, float* out,
                   const float* k, int bx, int by)
{
    const CudaConv& c = p.buf;
    const int R = c.K / 2;
    const size_t plane_bytes = (size_t)c.H * c.W * sizeof(float);
    const size_t row_bytes = (size_t)c.W * sizeof(float);
    cudaStream_t up = (cudaStream_t)p.streams[0];
    cudaStream_t comp = (cudaStream_t)p.streams[1];
    cudaStream_t down = (cudaStream_t)p.streams[2];

    PIPE_CHECK(cudaMemcpyAsync(c.d_k, k, (size_t)c.C * c.K * c.K * sizeof(float),
                               cudaMemcpyHostToDevice, up));

    int copied = 0;  // input rows [0, copied) are on the device (all channels)
    for (int s = 0; s < p.strips; ++s) {
        const int r0 = strip_start(s, p.strips, c.H);
        const int r1 = strip_start(s + 1, p.strips, c.H);
        const int need = std::min(c.H, r1 + R);  // last input row this strip reads, + 1

        if (need > copied) {
            // Rows [copied, need) of every channel: C blocks of (need - copied)
            // rows, one plane apart on both sides.
            PIPE_CHECK(cudaMemcpy2DAsync(c.d_in + (size_t)copied * c.W, plane_bytes,
                                         in + (size_t)copied * c.W, plane_bytes,
                                         (size_t)(need - copied) * row_bytes, c.C,
                                         cudaMemcpyHostToDevice, up));
            copied = need;
        }
        PIPE_CHECK(cudaEventRecord((cudaEvent_t)p.ev_in[s], up));

        PIPE_CHECK(cudaStreamWaitEvent(comp, (cudaEvent_t)p.ev_in[s], 0));
        const dim3 block(bx, by);
        const dim3 grid((c.W + bx - 1) / bx, (r1 - r0 + by - 1) / by);
        if (r1 > r0) {
            conv2d_rows_kernel<<<grid, block, 0, comp>>>(c.d_in, c.d_out, c.d_k,
                                                        c.C, c.H, c.W, c.K, r0, r1);
            PIPE_CHECK(cudaGetLastError());
        }
        PIPE_CHECK(cudaEventRecord((cudaEvent_t)p.ev_k[s], comp));

        PIPE_CHECK(cudaStreamWaitEvent(down, (cudaEvent_t)p.ev_k[s], 0));
        if (r1 > r0)
            PIPE_CHECK(cudaMemcpyAsync(out + (size_t)r0 * c.W, c.d_out + (size_t)r0 * c.W,
                                       (size_t)(r1 - r0) * row_bytes,
                                       cudaMemcpyDeviceToHost, down));
    }
    // The last output copy waits for the last kernel, which comes after every
    // kernel and every input copy, so this covers the whole call. It also
    // reports any fault from inside a kernel.
    PIPE_CHECK(cudaStreamSynchronize(down));
    PIPE_CHECK(cudaStreamSynchronize(comp));
    PIPE_CHECK(cudaStreamSynchronize(up));
}

void conv2d_cuda_pipelined(const float* in, float* out, const float* k,
                           int C, int H, int W, int K)
{
    const size_t plane = (size_t)H * W * sizeof(float);
    const bool pin_in = cuda_host_pin(in, (size_t)C * plane);
    const bool pin_out = cuda_host_pin(out, plane);
    CudaPipe p = cuda_pipe_alloc(C, H, W, K, cuda_pipe_default_strips(H));
    cuda_pipe_run(p, in, out, k, 32, 8);
    cuda_pipe_free(p);
    if (pin_out) cuda_host_unpin(out);
    if (pin_in) cuda_host_unpin(in);
}
