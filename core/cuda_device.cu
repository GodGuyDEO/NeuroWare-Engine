// CUDA device for NeuroWare — mirrors CpuDevice's kernels on the GPU (sm_75).
// Weights are dequantized to fp32 once (via the public dequant_element) and
// kept resident; all compute happens on-device. Numerics mirror the CPU scalar
// loops (double accumulation for dots/rmsnorm/softmax, float for elementwise)
// so the forward produces the same logits as the CPU build (which matches HF).
#include "engine.h"
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <cmath>
#include <cstring>
#include <vector>
#include <unordered_map>
#include <string>
#include <cstdio>

namespace nw {

// ---------------------------------------------------------------------------
// replicated quant layout helpers (same formulas as engine.cpp)
// ---------------------------------------------------------------------------
static uint32_t cb_block_elems(Type t) {
    switch (t) {
        case Type::Q4_0: case Type::Q4_1: case Type::Q5_0: case Type::Q5_1:
        case Type::Q8_0: case Type::Q8_1: return 32;
        case Type::Q2_K: case Type::Q3_K: case Type::Q4_K: case Type::Q5_K: case Type::Q6_K:
            return 256;
        default: return 1;
    }
}
static size_t cb_block_bytes(Type t) {
    switch (t) {
        case Type::F32: return 4; case Type::F16: return 2; case Type::BF16: return 2;
        case Type::Q4_0: return 18; case Type::Q4_1: return 20; case Type::Q5_0: return 22;
        case Type::Q5_1: return 24; case Type::Q8_0: return 34;
        case Type::Q2_K: return 84; case Type::Q3_K: return 110; case Type::Q4_K: return 144;
        case Type::Q5_K: return 176; case Type::Q6_K: return 210;
        default: return 0;
    }
}
static size_t native_row_bytes(Type t, int K) {
    if (cb_block_elems(t) == 1) return size_t(K) * cb_block_bytes(t);
    return size_t(K / cb_block_elems(t)) * cb_block_bytes(t);
}
static int cb_shader_mode(Type t) {
    switch (t) {
        case Type::F32: return 0; case Type::F16: return 1; case Type::Q4_0: return 2;
        case Type::Q5_0: return 3; case Type::Q8_0: return 4; case Type::Q4_K: return 5;
        case Type::Q5_K: return 6; case Type::Q6_K: return 7; case Type::Q4_1: return 8;
        case Type::Q5_1: return 9;
        default: return -1;
    }
}

// ---------------------------------------------------------------------------
// double block reduction (shared memory)
// ---------------------------------------------------------------------------
__device__ __forceinline__ double blockReduceSum(double val, double* shared) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffff, val, o);
    if (lane == 0) shared[wid] = val;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < nwarps) ? shared[threadIdx.x] : 0.0;
    if (wid == 0) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffff, val, o);
        if (lane == 0) shared[0] = val;   // broadcast slot
    }
    __syncthreads();
    return shared[0];                    // total on ALL threads
}

// block max reduction, broadcast to all threads (mirror of blockReduceSum)
__device__ __forceinline__ float blockReduceMax(float val, float* shared) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) val = fmaxf(val, __shfl_down_sync(0xffffffff, val, o));
    if (lane == 0) shared[wid] = val;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < nwarps) ? shared[threadIdx.x] : -INFINITY;
    if (wid == 0) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) val = fmaxf(val, __shfl_down_sync(0xffffffff, val, o));
        if (lane == 0) shared[0] = val;
    }
    __syncthreads();
    return shared[0];
}

// ---------------------------------------------------------------------------
// gemv: y[row0+n] = sum_k W[n,k] * x[k]   (double accum, mirror CpuDevice)
// one block per row
// ---------------------------------------------------------------------------
__global__ void gemv_kernel(const float* __restrict__ W, const float* __restrict__ x,
                           float* __restrict__ y, int row0, int rows, int K) {
    int n = blockIdx.x;
    if (n >= rows) return;
    const float* w = W + (size_t)(row0 + n) * K;
    double acc = 0.0;
    for (int k = threadIdx.x; k < K; k += blockDim.x) acc += (double)w[k] * (double)x[k];
    __shared__ double shared[32];
    acc = blockReduceSum(acc, shared);
    if (threadIdx.x == 0) y[row0 + n] = (float)acc;
}
__global__ void gemv_acc_kernel(const float* __restrict__ W, const float* __restrict__ x,
                               float* __restrict__ y, int row0, int rows, int K) {
    int n = blockIdx.x;
    if (n >= rows) return;
    const float* w = W + (size_t)(row0 + n) * K;
    double acc = 0.0;  // accumulate only W.x; residual added once below (mirror CpuDevice)
    for (int k = threadIdx.x; k < K; k += blockDim.x) acc += (double)w[k] * (double)x[k];
    __shared__ double shared[32];
    acc = blockReduceSum(acc, shared);
    if (threadIdx.x == 0) y[row0 + n] = y[row0 + n] + (float)acc;  // y += W.x (residual once)
}

// rmsnorm: y[i] = x[i]*w[i]*inv, inv = 1/sqrt(sum(x^2)/n + eps) (double ss)
__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                              float* __restrict__ y, int n, float eps) {
    double ss = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += (double)x[i] * (double)x[i];
    __shared__ double shared[32];
    ss = blockReduceSum(ss, shared);
    double inv = 1.0 / sqrt(ss / (double)n + (double)eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        y[i] = (float)((double)x[i] * (double)w[i] * inv);
}

// qk_norm (in place, per head): x[n_heads, head_dim], w[head_dim]
__global__ void qk_norm_kernel(float* __restrict__ x, const float* __restrict__ w,
                              int n_heads, int head_dim, float eps) {
    int h = blockIdx.x;
    float* v = x + (size_t)h * head_dim;
    double ss = 0.0;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) ss += (double)v[d] * (double)v[d];
    __shared__ double shared[32];
    ss = blockReduceSum(ss, shared);
    double inv = 1.0 / sqrt(ss / (double)head_dim + (double)eps);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
        v[d] = (float)((double)v[d] * inv * (double)w[d]);
}

// softmax (one row of n): float max, float exp, double sum, normalize
__global__ void softmax_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) mx = fmaxf(mx, x[i]);
    __shared__ float mshared[32];
    mx = blockReduceMax(mx, mshared);
    double s = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float e = __expf(x[i] - mx); y[i] = e; s += (double)e; }
    __shared__ double sshared[32];
    s = blockReduceSum(s, sshared);
    double inv = 1.0 / s;
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = (float)((double)y[i] * inv);
}

// silu (double math, mirror CpuDevice)
__global__ void silu_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        double t = (double)x[i];
        y[i] = (float)(t / (1.0 + exp(-t)));
    }
}

__global__ void add_kernel(const float* __restrict__ x, const float* __restrict__ y,
                          float* __restrict__ o, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) o[i] = x[i] + y[i];
}
__global__ void add_scaled_kernel(const float* __restrict__ x, float* __restrict__ y,
                                 float scale, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] += scale * x[i];
}
__global__ void mul_kernel(const float* __restrict__ x, const float* __restrict__ y,
                          float* __restrict__ o, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) o[i] = x[i] * y[i];
}

// fused silu(gate)*up, no aliasing (base default composes with aliased mul)
__global__ void silu_mul_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                               float* __restrict__ o, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        double t = (double)gate[i];
        double s = t / (1.0 + exp(-t));
        o[i] = (float)(s * (double)up[i]);
    }
}

// rope (in place), half-split, mirror CpuDevice (float math)
__global__ void rope_kernel(float* __restrict__ x, int n_heads, int head_dim,
                           int pos, float base) {
    int half = head_dim / 2;
    int h = blockIdx.x;
    float* xh = x + (size_t)h * head_dim;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float freq = 1.0f / powf(base, (float)(2 * i) / (float)head_dim);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = xh[i], x1 = xh[i + half];
        xh[i] = x0 * c - x1 * s;
        xh[i + half] = x0 * s + x1 * c;
    }
}

// attn_scores (single head): scores[j] = scale * dot(q, kc + j*head_dim)
__global__ void attn_scores_kernel(const float* __restrict__ q, const float* __restrict__ kc,
                                  float* __restrict__ scores, int head_dim, int n_kv, float scale) {
    int j = blockIdx.x;
    if (j >= n_kv) return;
    double acc = 0.0;
    const float* k = kc + (size_t)j * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) acc += (double)q[d] * (double)k[d];
    __shared__ double shared[32];
    acc = blockReduceSum(acc, shared);
    if (threadIdx.x == 0) scores[j] = (float)(acc * (double)scale);
}

// attn_vsum (single head): out[d] = sum_j probs[j] * vc[j*head_dim + d]
__global__ void attn_vsum_kernel(const float* __restrict__ probs, const float* __restrict__ vc,
                                float* __restrict__ out, int head_dim, int n_kv) {
    int d = blockIdx.x;
    if (d >= head_dim) return;
    double acc = 0.0;
    for (int j = threadIdx.x; j < n_kv; j += blockDim.x) acc += (double)probs[j] * (double)vc[(size_t)j * head_dim + d];
    __shared__ double shared[32];
    acc = blockReduceSum(acc, shared);
    if (threadIdx.x == 0) out[d] = (float)acc;
}

// attn_scores_mh (GQA): per head h, scores[h*n_kv + j] = scale*dot(q[h], kc[j*kv_stride + (h/hpk)*hd])
__global__ void attn_scores_mh_kernel(const float* __restrict__ q, const float* __restrict__ kc,
                                     float* __restrict__ scores, int n_head, int hpk,
                                     int head_dim, int n_kv, int kv_stride, float scale) {
    int h = blockIdx.y;
    int j = blockIdx.x;
    if (h >= n_head || j >= n_kv) return;
    const float* qh = q + (size_t)h * head_dim;
    int kbase = (h / hpk) * head_dim;
    const float* kj = kc + (size_t)j * kv_stride + kbase;
    double acc = 0.0;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) acc += (double)qh[d] * (double)kj[d];
    __shared__ double shared[32];
    acc = blockReduceSum(acc, shared);
    if (threadIdx.x == 0) scores[(size_t)h * n_kv + j] = (float)(acc * (double)scale);
}

// softmax_rows: per row
__global__ void softmax_rows_kernel(const float* __restrict__ x, float* __restrict__ y, int rows, int n) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * n;
    float* yr = y + (size_t)r * n;
    float mx = -3.402823466e38f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) mx = fmaxf(mx, xr[i]);
    __shared__ float mshared[32];
    mx = blockReduceMax(mx, mshared);
    double s = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float e = __expf(xr[i] - mx); yr[i] = e; s += (double)e; }
    __shared__ double sshared[32];
    s = blockReduceSum(s, sshared);
    double inv = 1.0 / s;
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = (float)((double)yr[i] * inv);
}

// attn_vsum_mh (GQA): per head h, out[h*hd + d] = sum_j probs[h*n_kv+j]*vc[j*kv_stride + (h/hpk)*hd + d]
__global__ void attn_vsum_mh_kernel(const float* __restrict__ probs, const float* __restrict__ vc,
                                   float* __restrict__ out, int n_head, int hpk,
                                   int head_dim, int n_kv, int kv_stride) {
    int h = blockIdx.y;
    int d = blockIdx.x;
    if (h >= n_head || d >= head_dim) return;
    const float* pr = probs + (size_t)h * n_kv;
    int vbase = (h / hpk) * head_dim;
    double acc = 0.0;
    for (int j = threadIdx.x; j < n_kv; j += blockDim.x)
        acc += (double)pr[j] * (double)vc[(size_t)j * kv_stride + vbase + d];
    __shared__ double shared[32];
    acc = blockReduceSum(acc, shared);
    if (threadIdx.x == 0) out[(size_t)h * head_dim + d] = (float)acc;
}

// ---------------------------------------------------------------------------
static constexpr int kBlock = 256;

class CudaDevice final : public Device {
    int dev_ = 0;                      // pinned GPU index
    cudaStream_t stream_ = nullptr;     // per-device stream (created in ctor)
    std::unordered_map<const uint8_t*, float*> gpu_w_;  // native -> device fp32 weights (N*K)

    static void check(cudaError_t e, const char* what) {
        if (e != cudaSuccess) { fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e)); }
    }
    // Pin this device before every launch/memcpy so the object is correct even
    // if another CudaDevice on a different GPU was used last.
    void bind() const { cudaSetDevice(dev_); }

public:
    explicit CudaDevice(int dev_index = 0) : dev_(dev_index) {
        cudaSetDevice(dev_);
        if (cudaStreamCreate(&stream_) != cudaSuccess) { fprintf(stderr, "cudaStreamCreate failed\n"); stream_ = nullptr; }
        cudaDeviceProp p; cudaGetDeviceProperties(&p, dev_);
        printf("[cuda] device %d: %s sm_%d%d, %d SMs, %.1f GiB\n", dev_, p.name, p.major, p.minor,
               p.multiProcessorCount, p.totalGlobalMem / (1024.0*1024.0*1024.0));
    }
    ~CudaDevice() override {
        bind();
        if (stream_) cudaStreamDestroy(stream_);
        for (auto& kv : gpu_w_) if (kv.second) cudaFree(kv.second);
        gpu_w_.clear();
    }
    std::string name() const override { return "CUDA(sm_75)"; }
    int device_index() const { return dev_; }
    void bind_device() { bind(); }

    std::unique_ptr<DeviceBuffer> alloc(size_t size) override {
        bind();
        auto b = std::make_unique<DeviceBuffer>();
        b->size = size;
        if (size > 0) { check(cudaMalloc(&b->cuda_buf, size), "alloc"); }
        return b;
    }
    void set(DeviceBuffer& b, const void* src, size_t off, size_t n) override {
        bind();
        if (n == 0) return;
        // blocking (CPU set was synchronous): keeps ordering obvious.
        check(cudaMemcpy((uint8_t*)b.cuda_buf + off, src, n, cudaMemcpyHostToDevice), "set H2D");
    }
    void get(const DeviceBuffer& b, void* dst, size_t off, size_t n) const override {
        bind();
        if (n == 0) return;
        // blocking: the caller reads the result immediately (final logits).
        check(cudaMemcpy(dst, (uint8_t*)b.cuda_buf + off, n, cudaMemcpyDeviceToHost), "get D2H");
    }
    // Make pending device work visible before the caller reads back.
    void sync() override {
        bind(); cudaStreamSynchronize(stream_); }

    std::unique_ptr<WeightMatrix> pack_weights(Type type, const uint8_t* src, int K, int N,
                                              std::string& err) override {
        bind();
        if (cb_shader_mode(type) < 0) { err = "unsupported weight type"; return nullptr; }
        auto w = std::make_unique<WeightMatrix>();
        w->type = type; w->K = K; w->N = N; w->native = src;
        w->row_words = 0;
        // dequantize to host fp32 (one pass), then upload to device
        const size_t row = native_row_bytes(type, K);
        std::vector<float> host(size_t(K) * N);
        for (int n = 0; n < N; ++n) {
            const uint8_t* r = src + size_t(n) * row;
            float* d = host.data() + size_t(n) * K;
            for (int k = 0; k < K; ++k) d[k] = dequant_element(r, k, type);
        }
        w->deq = std::move(host);
        float* dev_w = nullptr;
        if (size_t(K) * N > 0) {
            check(cudaMalloc(&dev_w, sizeof(float) * size_t(K) * N), "pack_weights alloc");
            check(cudaMemcpy(dev_w, w->deq.data(), sizeof(float) * size_t(K) * N, cudaMemcpyHostToDevice), "pack_weights upload");
        }
        gpu_w_[src] = dev_w;  // key by the GGUF tensor pointer
        return w;
    }

    float* gpu_w(const WeightMatrix& w) const {
        auto it = gpu_w_.find(w.native);
        return it == gpu_w_.end() ? nullptr : it->second;
    }

    void gemv(const WeightMatrix& w, int row0, int rows, const DeviceBuffer& x, DeviceBuffer& y) override {
        bind();
        float* W = gpu_w(w);
        if (!W) { fprintf(stderr, "cuda gemv: no gpu weight for native %p\n", w.native); return; }
        int grid = rows;
        gemv_kernel<<<grid, kBlock, 0, stream_>>>(W, (const float*)x.cuda_buf, (float*)y.cuda_buf, row0, rows, w.K);
        check(cudaGetLastError(), "gemv launch");
    }
    void gemv_acc(const WeightMatrix& w, int row0, int rows, const DeviceBuffer& x, DeviceBuffer& y) override {
        bind();
        float* W = gpu_w(w);
        if (!W) { fprintf(stderr, "cuda gemv_acc: no gpu weight\n"); return; }
        gemv_acc_kernel<<<rows, kBlock, 0, stream_>>>(W, (const float*)x.cuda_buf, (float*)y.cuda_buf, row0, rows, w.K);
        check(cudaGetLastError(), "gemv_acc launch");
    }

    void rmsnorm(const DeviceBuffer& x, const DeviceBuffer& w, DeviceBuffer& y, int n, float eps) override {
        bind();
        rmsnorm_kernel<<<1, kBlock, 0, stream_>>>((const float*)x.cuda_buf, (const float*)w.cuda_buf,
                                                  (float*)y.cuda_buf, n, eps);
        check(cudaGetLastError(), "rmsnorm launch");
    }
    void qk_norm(DeviceBuffer& x, const DeviceBuffer& w, int n_heads, int head_dim, float eps) override {
        bind();
        qk_norm_kernel<<<n_heads, kBlock, 0, stream_>>>((float*)x.cuda_buf, (const float*)w.cuda_buf,
                                                        n_heads, head_dim, eps);
        check(cudaGetLastError(), "qk_norm launch");
    }
    void softmax(const DeviceBuffer& x, DeviceBuffer& y, int n) override {
        bind();
        softmax_kernel<<<1, kBlock, 0, stream_>>>((const float*)x.cuda_buf, (float*)y.cuda_buf, n);
        check(cudaGetLastError(), "softmax launch");
    }
    void silu(const DeviceBuffer& x, DeviceBuffer& y, int n) override {
        bind();
        silu_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream_>>>((const float*)x.cuda_buf, (float*)y.cuda_buf, n);
        check(cudaGetLastError(), "silu launch");
    }
    void silu_mul(const DeviceBuffer& gate, const DeviceBuffer& up, DeviceBuffer& out, int n) override {
        bind();
        silu_mul_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream_>>>(
            (const float*)gate.cuda_buf, (const float*)up.cuda_buf, (float*)out.cuda_buf, n);
        check(cudaGetLastError(), "silu_mul launch");
    }
    void add(const DeviceBuffer& x, const DeviceBuffer& y, DeviceBuffer& out, int n) override {
        bind();
        add_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream_>>>((const float*)x.cuda_buf, (const float*)y.cuda_buf, (float*)out.cuda_buf, n);
        check(cudaGetLastError(), "add launch");
    }
    void add_scaled(const DeviceBuffer& x, DeviceBuffer& y, float scale, int n) override {
        bind();
        add_scaled_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream_>>>((const float*)x.cuda_buf, (float*)y.cuda_buf, scale, n);
        check(cudaGetLastError(), "add_scaled launch");
    }
    void mul(const DeviceBuffer& x, const DeviceBuffer& y, DeviceBuffer& out, int n) override {
        bind();
        mul_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream_>>>((const float*)x.cuda_buf, (const float*)y.cuda_buf, (float*)out.cuda_buf, n);
        check(cudaGetLastError(), "mul launch");
    }
    void rope(const DeviceBuffer& x, int n_heads, int head_dim, int pos, float base) override {
        bind();
        rope_kernel<<<n_heads, kBlock, 0, stream_>>>((float*)x.cuda_buf, n_heads, head_dim, pos, base);
        check(cudaGetLastError(), "rope launch");
    }
    void attn_scores(const DeviceBuffer& q, const DeviceBuffer& kc, DeviceBuffer& scores, int head_dim, int n_kv, float scale) override {
        bind();
        attn_scores_kernel<<<n_kv, kBlock, 0, stream_>>>((const float*)q.cuda_buf, (const float*)kc.cuda_buf, (float*)scores.cuda_buf, head_dim, n_kv, scale);
        check(cudaGetLastError(), "attn_scores launch");
    }
    void attn_vsum(const DeviceBuffer& probs, const DeviceBuffer& vc, DeviceBuffer& out, int head_dim, int n_kv) override {
        bind();
        attn_vsum_kernel<<<head_dim, kBlock, 0, stream_>>>((const float*)probs.cuda_buf, (const float*)vc.cuda_buf, (float*)out.cuda_buf, head_dim, n_kv);
        check(cudaGetLastError(), "attn_vsum launch");
    }
    void attn_scores_mh(const DeviceBuffer& q, const DeviceBuffer& kc, DeviceBuffer& scores, int n_head, int hpk,
                       int head_dim, int n_kv, int kv_stride, float scale) override {
        bind();
        dim3 grid(n_kv, n_head);
        attn_scores_mh_kernel<<<grid, kBlock, 0, stream_>>>((const float*)q.cuda_buf, (const float*)kc.cuda_buf, (float*)scores.cuda_buf,
                                                          n_head, hpk, head_dim, n_kv, kv_stride, scale);
        check(cudaGetLastError(), "attn_scores_mh launch");
    }
    void softmax_rows(const DeviceBuffer& x, DeviceBuffer& y, int rows, int n) override {
        bind();
        softmax_rows_kernel<<<rows, kBlock, 0, stream_>>>((const float*)x.cuda_buf, (float*)y.cuda_buf, rows, n);
        check(cudaGetLastError(), "softmax_rows launch");
    }
    void attn_vsum_mh(const DeviceBuffer& probs, const DeviceBuffer& vc, DeviceBuffer& out, int n_head, int hpk,
                     int head_dim, int n_kv, int kv_stride) override {
        bind();
        dim3 grid(head_dim, n_head);
        attn_vsum_mh_kernel<<<grid, kBlock, 0, stream_>>>((const float*)probs.cuda_buf, (const float*)vc.cuda_buf, (float*)out.cuda_buf,
                                                         n_head, hpk, head_dim, n_kv, kv_stride);
        check(cudaGetLastError(), "attn_vsum_mh launch");
    }
    void copy(const DeviceBuffer& dst, size_t doff,
              const DeviceBuffer& src, size_t soff, size_t n) override {
        bind();
        if (n == 0) return;
        check(cudaMemcpyAsync((uint8_t*)dst.cuda_buf + doff, (uint8_t*)src.cuda_buf + soff, n, cudaMemcpyDeviceToDevice, stream_), "copy D2D");
    }

    // All weights are uploaded resident in pack_weights; any range is resident.
    bool set_resident(WeightMatrix& w, int r0, int r1, std::string&) override {
        bind();
        w.resident_row0 = r0; w.resident_rows = r1 - r0;
        return true;
    }
    bool prepare_streaming(WeightMatrix&, std::string&) override {
        bind(); return true; }
};

std::unique_ptr<Device> make_cuda_device(int dev_index) { return std::make_unique<CudaDevice>(dev_index); }
int cuda_device_count() { int n = 0; cudaGetDeviceCount(&n); return n; }
std::string cuda_device_name(int dev_index) {
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, dev_index) != cudaSuccess) return "unknown";
    return std::string(p.name) + " sm_" + std::to_string(p.major) + std::to_string(p.minor);
}

}  // namespace nw