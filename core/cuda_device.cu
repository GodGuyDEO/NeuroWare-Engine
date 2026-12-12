// CUDA device for NeuroWare — mirrors CpuDevice's kernels on the GPU (sm_75).
// Weights are dequantized to fp32 once (via the public dequant_element) and
// kept resident; all compute happens on-device. Numerics mirror the CPU scalar
// loops (double accumulation for dots/rmsnorm/softmax, float for elementwise)
// so the forward produces the same logits as the CPU build (which matches HF).
#include "engine.h"
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstring>
#include <vector>
#include <unordered_map>
#include <string>
#include <cstdio>
#include <cstdlib>

static void nw_log_memcpy(const char * tag, size_t n, cudaMemcpyKind kind) {
    if (getenv("NW_MEMCPY_LOG"))
        fprintf(stderr, "NW_MEMCPY %-30s bytes=%zu kind=%d\n", tag, n, (int)kind);
}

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
        case Type::IQ4_NL:
            return 32;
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
        case Type::IQ4_NL: return 18;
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
        case Type::BF16: return 13;
        case Type::Q2_K: return 10;
        case Type::Q3_K: return 11;
        case Type::IQ4_NL: return 12;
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
// native-quant: device dequant + packed GEMV (weights stay in gguf packed
// format on-device; the dot dequantizes per-element in-kernel, so no fp32
// materialization — this is what lets a 4 GB card hold the model).
// Mirrors dequant_one() (engine.cpp) and gemv_kernel() exactly (double accum,
// blockReduceSum), so results match the fp32 path / CPU / HF.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fp16_to_fp32_dev(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ uint32_t le32_dev(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
__device__ __forceinline__ uint16_t le16_dev(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
__device__ __forceinline__ void scale_min_k4_dev(int j, const uint8_t* q, int* sc, int* mn) {
    if (j < 4) { *sc = q[j] & 63; *mn = q[j + 4] & 63; }
    else { *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
__device__ float dequant_one_dev(const uint8_t* base, int k, Type t) {
    switch (t) {
    case Type::F32: { float v; memcpy(&v, base + size_t(k) * 4, 4); return v; }
    case Type::F16: return fp16_to_fp32_dev((uint16_t)(base[size_t(k)*2] | (base[size_t(k)*2+1] << 8)));
    case Type::BF16: { uint32_t u = (uint32_t)(base[size_t(k)*2] | (base[size_t(k)*2+1] << 8)) << 16; float v; memcpy(&v, &u, 4); return v; }
    case Type::Q4_0: { const uint8_t* b = base + size_t(k/32)*18; float d = fp16_to_fp32_dev(le16_dev(b)); int e=k%32, j=e%16; uint8_t byte=b[2+j]; int q=(e<16)?int(byte&0xF):int(byte>>4); return d*float(q-8); }
    case Type::Q4_1: { const uint8_t* b = base + size_t(k/32)*20; float d=fp16_to_fp32_dev(le16_dev(b)); float m=fp16_to_fp32_dev(le16_dev(b+2)); int e=k%32,j=e%16; uint8_t byte=b[4+j]; int q=(e<16)?int(byte&0xF):int(byte>>4); return d*float(q)+m; }
    case Type::Q5_0: { const uint8_t* b=base+size_t(k/32)*22; float d=fp16_to_fp32_dev(le16_dev(b)); uint32_t qh=le32_dev(b+2); int e=k%32,j=e%16; uint8_t byte=b[6+j]; int q; if(e<16){uint32_t xh=((qh>>(j+0))<<4)&0x10u; q=int((byte&0x0F)|xh);} else {uint32_t xh=((qh>>(j+12))&0x10u); q=int((byte>>4)|xh);} return d*float(q-16); }
    case Type::Q5_1: { const uint8_t* b=base+size_t(k/32)*24; float d=fp16_to_fp32_dev(le16_dev(b)); float m=fp16_to_fp32_dev(le16_dev(b+2)); uint32_t qh=le32_dev(b+4); int e=k%32,j=e%16; uint8_t byte=b[8+j]; int q; if(e<16) q=int((byte&0x0F)|(((qh>>(j+0))<<4)&0x10u)); else q=int((byte>>4)|((qh>>(j+12))&0x10u)); return d*float(q)+m; }
    case Type::Q8_0: { const uint8_t* b=base+size_t(k/32)*34; float d=fp16_to_fp32_dev(le16_dev(b)); return d*float((int8_t)b[2+(k%32)]); }
    case Type::Q4_K: { const uint8_t* b=base+size_t(k/256)*144; float d=fp16_to_fp32_dev(le16_dev(b)); float mn=fp16_to_fp32_dev(le16_dev(b+2)); int e=k%256; int g=e/32, r=e%32; int sc,m; scale_min_k4_dev(g,b+4,&sc,&m); uint8_t byte=b[16+(g/2)*32+r]; int q=(g&1)?int(byte>>4):int(byte&0xF); return (d*float(sc))*float(q)-mn*float(m); }
    case Type::Q5_K: { const uint8_t* b=base+size_t(k/256)*176; float d=fp16_to_fp32_dev(le16_dev(b)); float mn=fp16_to_fp32_dev(le16_dev(b+2)); int e=k%256; int g=e/32,r=e%32; int sc,m; scale_min_k4_dev(g,b+4,&sc,&m); float d1=d*float(sc), m1=mn*float(m); uint32_t u1=1u<<(2*(g/2)); uint32_t u2=2u<<(2*(g/2)); uint8_t byte=b[48+(g/2)*32+r]; uint8_t qb=b[16+r]; int q; if((g&1)==0) q=int((byte&0xF)|((qb&u1)?16:0)); else q=int((byte>>4)|((qb&u2)?16:0)); return d1*float(q)-m1; }
    case Type::Q6_K: { const uint8_t* b=base+size_t(k/256)*210; float d=fp16_to_fp32_dev(le16_dev(b+208)); int e=k%256; int h=e/128,l=e%128; int q4=l/32,m=l%32; int qlb=h*64+(q4&1)*32+m; int qhb=h*32+m; int scb=h*8+q4*2+(m/16); uint8_t qlv=b[qlb]; uint8_t qhv=b[128+qhb]; int scv=(int)((int8_t)b[192+scb]); int q=int((qlv>>(4*(q4>>1)))&0xF) | int(((qhv>>(2*q4))&3)<<4); return d*float(scv)*float(q-32); }
    case Type::Q2_K: {                       // ggml dequantize_row_q2_K (d, dmin, scales[16], qs[64])
        const uint8_t* b = base + size_t(k / 256) * 84;
        // ggml block_q2_K: scales[16]@0, qs[64]@16, d/min fp16@80/82
        const uint8_t* sc = b + 0;
        const uint8_t* qs = b + 16;
        const float d  = fp16_to_fp32_dev(le16_dev(b + 80));
        const float mn = fp16_to_fp32_dev(le16_dev(b + 82));
        const int e = k % 256, ni = e / 128, rem = e % 128;
        const int j = rem / 32, half = (rem / 16) % 2, l = rem % 16;
        const int si = ni * 8 + j * 2 + half;
        const float dl = d * float(sc[si] & 0xF);
        const float ml = mn * float(sc[si] >> 4);
        const uint8_t qb = qs[ni * 32 + l + half * 16];
        const int q2 = int((qb >> (2 * j)) & 3);
        return dl * float(q2) - ml;
    }
    case Type::Q3_K: {                       // ggml dequantize_row_q3_K per-element (matches block loop)
        const uint8_t* b = base + size_t(k / 256) * 110;
        const float d = fp16_to_fp32_dev(le16_dev(b + 108));
        const uint8_t* qs = b + 32; const uint8_t* hm = b + 0;
        uint32_t aux[4] = {0,0,0,0};
        aux[0] = le32_dev(b + 96); aux[1] = le32_dev(b + 100); aux[2] = le32_dev(b + 104);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0]>>4)&0x0f0f0f0fu)|(((tmp>>4)&0x03030303u)<<4);
        aux[3] = ((aux[1]>>4)&0x0f0f0f0fu)|(((tmp>>6)&0x03030303u)<<4);
        aux[0] = (aux[0]&0x0f0f0f0fu)|(((tmp>>0)&0x03030303u)<<4);
        aux[1] = (aux[1]&0x0f0f0f0fu)|(((tmp>>2)&0x03030303u)<<4);
        const int8_t* sc = reinterpret_cast<const int8_t*>(aux);
        const int e = k % 256, ni = e / 128, rem = e % 128;
        const int j = rem / 32, half = (rem / 16) % 2, l = rem % 16;
        const int si = ni * 8 + j * 2 + half;
        const float dl = d * float(sc[si] - 32);
        const uint8_t qb = qs[ni * 32 + l + half * 16];
        const int q3 = int((qb >> (2 * j)) & 3);
        const int hbit = int((hm[l + half * 16] & (1 << (j + ni * 4))) ? 0 : 4);  // mask carried across ni halves
        return dl * (float(q3) - float(hbit));
    }
    case Type::IQ4_NL: {                     // ggml dequantize_row_iq4_nl (d fp16, qs[16], 32 elems/block)
        const uint8_t* b = base + size_t(k / 32) * 18;
        const float d = fp16_to_fp32_dev(le16_dev(b));
        const uint8_t* qs = b + 2;
        const int p = k % 32;
        const uint8_t byte = qs[p / 2];
        const int nib = (p & 1) ? int(byte >> 4) : int(byte & 0xF);
        static const int8_t kv[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        return d * float(kv[nib]);
    }
    default: return 0.0f;
    }
}
__global__ void gemv_packed_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                   float* __restrict__ y, int row0, int rows, int K,
                                   Type t, int row_bytes) {
    int n = blockIdx.x;
    if (n >= rows) return;
    const uint8_t* w = W + (size_t)(row0 + n) * row_bytes;
    double acc = 0.0;
    for (int k = threadIdx.x; k < K; k += blockDim.x) acc += (double)dequant_one_dev(w, k, t) * (double)x[k];
    __shared__ double shared[32];
    acc = blockReduceSum(acc, shared);
    if (threadIdx.x == 0) y[row0 + n] = (float)acc;
}
__global__ void gemv_acc_packed_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                       float* __restrict__ y, int row0, int rows, int K,
                                       Type t, int row_bytes) {
    int n = blockIdx.x;
    if (n >= rows) return;
    const uint8_t* w = W + (size_t)(row0 + n) * row_bytes;
    double acc = 0.0;
    for (int k = threadIdx.x; k < K; k += blockDim.x) acc += (double)dequant_one_dev(w, k, t) * (double)x[k];
    __shared__ double shared[32];
    acc = blockReduceSum(acc, shared);
    if (threadIdx.x == 0) y[row0 + n] = y[row0 + n] + (float)acc;
}

// ---------------------------------------------------------------------------
// Row-tiled packed GEMV: TILE output rows per block, x staged in shared memory,
// one warp per row. Removes the one-block-per-row scheduling tax (lm_head's
// 151936 rows). Q4_K/Q2_K only; NW_GEMV_TILE=0 or other types use the old
// one-row kernel. Double accumulation, same numerics as the original.
// ---------------------------------------------------------------------------
template <Type T>
__device__ __forceinline__ float dequant_tile(const uint8_t* base, int k) {
    if constexpr (T == Type::Q4_K) {
        const uint8_t* b = base + size_t(k / 256) * 144;
        float d = fp16_to_fp32_dev(le16_dev(b));
        float mn = fp16_to_fp32_dev(le16_dev(b + 2));
        int e = k % 256, g = e / 32, r = e % 32;
        int sc, m; scale_min_k4_dev(g, b + 4, &sc, &m);
        uint8_t byte = b[16 + (g / 2) * 32 + r];
        int q = (g & 1) ? int(byte >> 4) : int(byte & 0xF);
        return (d * float(sc)) * float(q) - mn * float(m);
    } else if constexpr (T == Type::Q2_K) {
        const uint8_t* b = base + size_t(k / 256) * 84;
        const uint8_t* sc = b;
        const uint8_t* qs = b + 16;
        const float d = fp16_to_fp32_dev(le16_dev(b + 80));
        const float mn = fp16_to_fp32_dev(le16_dev(b + 82));
        const int e = k % 256, ni = e / 128, rem = e % 128;
        const int j = rem / 32, half = (rem / 16) % 2, l = rem % 16;
        const int si = ni * 8 + j * 2 + half;
        const float dl = d * float(sc[si] & 0xF);
        const float ml = mn * float(sc[si] >> 4);
        const uint8_t qb = qs[ni * 32 + l + half * 16];
        const int q2 = int((qb >> (2 * j)) & 3);
        return dl * float(q2) - ml;
    } else if constexpr (T == Type::Q8_0) {
        const uint8_t* b = base + size_t(k / 32) * 34;
        float d = fp16_to_fp32_dev(le16_dev(b));
        return d * float((int8_t)b[2 + (k % 32)]);
    } else {
        return dequant_one_dev(base, k, T);
    }
}

// 256-thread block, TILE output rows per block. Each thread owns a strided K
// slice and accumulates TILE partial sums in registers (one x[k] load reused for
// all TILE rows), then a TILE-wide warp+block reduction. Block scheduling is
// amortized TILEx while per-row parallelism stays 256 threads.
template <int TILE, Type T>
__global__ void gemv_packed_tiled_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                        float* __restrict__ y, int row0, int rows, int K,
                                        int row_bytes) {
    __shared__ double warp[8][TILE];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    double acc[TILE];
    #pragma unroll
    for (int r = 0; r < TILE; r++) acc[r] = 0.0;
    for (int k = tid; k < K; k += 256) {
        const float xv = x[k];
        #pragma unroll
        for (int r = 0; r < TILE; r++) {
            const int row = blockIdx.x * TILE + r;
            if (row < rows)
                acc[r] += (double)dequant_tile<T>(W + (size_t)(row0 + row) * row_bytes, k) * (double)xv;
        }
    }
    #pragma unroll
    for (int r = 0; r < TILE; r++) {
        double v = acc[r];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) warp[wid][r] = v;
    }
    __syncthreads();
    if (tid < 32) {
        #pragma unroll
        for (int r = 0; r < TILE; r++) {
            double v = (tid < 8) ? warp[tid][r] : 0.0;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (tid == 0) {
                const int row = blockIdx.x * TILE + r;
                if (row < rows) y[row0 + row] = (float)v;
            }
        }
    }
}

template <int TILE, Type T>
__global__ void gemv_acc_packed_tiled_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                            float* __restrict__ y, int row0, int rows, int K,
                                            int row_bytes) {
    __shared__ double warp[8][TILE];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    double acc[TILE];
    #pragma unroll
    for (int r = 0; r < TILE; r++) acc[r] = 0.0;
    for (int k = tid; k < K; k += 256) {
        const float xv = x[k];
        #pragma unroll
        for (int r = 0; r < TILE; r++) {
            const int row = blockIdx.x * TILE + r;
            if (row < rows)
                acc[r] += (double)dequant_tile<T>(W + (size_t)(row0 + row) * row_bytes, k) * (double)xv;
        }
    }
    #pragma unroll
    for (int r = 0; r < TILE; r++) {
        double v = acc[r];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) warp[wid][r] = v;
    }
    __syncthreads();
    if (tid < 32) {
        #pragma unroll
        for (int r = 0; r < TILE; r++) {
            double v = (tid < 8) ? warp[tid][r] : 0.0;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (tid == 0) {
                const int row = blockIdx.x * TILE + r;
                if (row < rows) y[row0 + row] += (float)v;
            }
        }
    }
}

static int gemv_tile_rows() {
    const char* e = getenv("NW_GEMV_TILE");
    return e ? atoi(e) : 0;  // 0 (default) = old one-row kernel; 8/16 = tiled
}


// debug: dequantize one packed row on-device via dequant_one_dev (CPU comparison)
__global__ void dq_row_kernel(const uint8_t* __restrict__ packed, float* __restrict__ out, int K, Type t) {
    for (int k = threadIdx.x; k < K; k += blockDim.x) out[k] = dequant_one_dev(packed, k, t);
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

// Q5_0 specialized one-row GEMV: 256 threads, one row per block, same access
// pattern as the old one-row kernel (good weight locality) but with the Q5_0
// dequant inlined (no per-element runtime switch). 22-byte stride is unaligned,
// so component loads; qn is a byte load per lane.
template <bool ACC>
__global__ void gemv_packed_q50_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                      float* __restrict__ y, int row0, int rows, int K) {
    const int n = blockIdx.x;
    const uint8_t* w = W + (size_t)(row0 + n) * ((size_t)(K >> 5) * 22);
    double acc = 0.0;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const uint8_t* b = w + (size_t(k >> 5)) * 22;
        const float d = fp16_to_fp32_dev(le16_dev(b));
        const uint32_t qh = le32_dev(b + 2);
        const int e = k & 31, j = e & 15;
        const uint8_t byte = b[6 + j];
        int q;
        if (e < 16) { const uint32_t xh = ((qh >> j) << 4) & 0x10u; q = int((byte & 0xF) | xh); }
        else        { const uint32_t xh = ((qh >> (j + 12)) & 0x10u); q = int((byte >> 4) | xh); }
        acc += (double)d * (double)(q - 16) * (double)x[k];
    }
    __shared__ double shared[32];
    acc = blockReduceSum(acc, shared);
    if (threadIdx.x == 0) { if (ACC) y[row0 + n] += (float)acc; else y[row0 + n] = (float)acc; }
}

static bool q50_new() { const char* e = getenv("NW_GEMV_Q50"); return e && atoi(e) != 0; }

    
// Device-side greedy argmax over a vocab row: one block, grid-stride,
// (value,index) reduction keeping the lowest index on ties (matches the host
// sample_greedy strict-> first-max). Writes 4 bytes; no full logits D2H.
__global__ void argmax_kernel(const float* __restrict__ logits, int* __restrict__ out, int n) {
    float bv = -INFINITY; int bi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, o);
        int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sbv[32]; __shared__ int sbi[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { sbv[warp] = bv; sbi[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        int nwarp = blockDim.x >> 5;
        bv = (lane < nwarp) ? sbv[lane] : -INFINITY;
        bi = (lane < nwarp) ? sbi[lane] : 0;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, o);
            int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) *out = bi;
    }
}

class CudaDevice final : public Device {
    int dev_ = 0;                      // pinned GPU index
    cudaStream_t stream_ = nullptr;     // per-device stream (created in ctor)
    std::unordered_map<const uint8_t*, float*> gpu_w_;  // native -> device fp32 weights (N*K)
    std::unordered_map<const uint8_t*, uint8_t*> gpu_packed_;  // native -> device packed gguf bytes (native-quant)
    bool native_quant_ = false;                                  // use packed GEMV (no fp32 materialization)
    int* argmax_dev_ = nullptr;                     // 4-byte device slot for argmax result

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
        native_quant_ = getenv("NW_NATIVE_QUANT") == nullptr;  // packed by default; NW_NATIVE_QUANT opts into the fp32 path
        cudaDeviceProp p; cudaGetDeviceProperties(&p, dev_);
        printf("[cuda] device %d: %s sm_%d%d, %d SMs, %.1f GiB\n", dev_, p.name, p.major, p.minor,
               p.multiProcessorCount, p.totalGlobalMem / (1024.0*1024.0*1024.0));
    }
    int argmax_device(const DeviceBuffer & logits, int n_vocab) override {
        bind();
        if (!argmax_dev_) { check(cudaMalloc(&argmax_dev_, 4), "argmax buf"); }
        argmax_kernel<<<1, 1024, 0, stream_>>>((const float*)logits.cuda_buf, argmax_dev_, n_vocab);
        check(cudaGetLastError(), "argmax launch");
        int tok = -1;
        check(cudaMemcpy(&tok, argmax_dev_, 4, cudaMemcpyDeviceToHost), "argmax D2H");
        return tok;
    }
    ~CudaDevice() override {
        bind();
        if (stream_) cudaStreamDestroy(stream_);
        for (auto& kv : gpu_w_) if (kv.second) cudaFree(kv.second);
        gpu_w_.clear();
        for (auto& kv : gpu_packed_) if (kv.second) cudaFree(kv.second);
        gpu_packed_.clear();
        if (argmax_dev_) { cudaFree(argmax_dev_); argmax_dev_ = nullptr; }
    }
    std::string name() const override { return "CUDA(sm_75)"; }
    int device_index() const { return dev_; }
    void bind_device() { bind(); }
    void set_native_quant(bool v) { native_quant_ = v; }
    // native-quant debug: dequantize one packed row on-device via dequant_one_dev
    std::vector<float> dequant_row_packed(const uint8_t* packed, int K, Type t) {
        std::vector<float> out(K);
        if (K <= 0) return out;
        bind();
        size_t row = native_row_bytes(t, K);
        uint8_t* d_in = nullptr; float* d_out = nullptr;
        check(cudaMalloc(&d_in, row), "dq in"); check(cudaMalloc(&d_out, sizeof(float)*K), "dq out");
        nw_log_memcpy("dq H2D", row, cudaMemcpyHostToDevice);
        check(cudaMemcpy(d_in, packed, row, cudaMemcpyHostToDevice), "dq H2D");
        int threads=256, blocks=(K+threads-1)/threads;
        dq_row_kernel<<<blocks, threads, 0, stream_>>>(d_in, d_out, K, t);
        check(cudaGetLastError(), "dq launch");
        nw_log_memcpy("dq D2H", sizeof(float)*K, cudaMemcpyDeviceToHost);
        check(cudaMemcpy(out.data(), d_out, sizeof(float)*K, cudaMemcpyDeviceToHost), "dq D2H");
        cudaFree(d_in); cudaFree(d_out);
        return out;
    }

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
        nw_log_memcpy("set H2D", n, cudaMemcpyHostToDevice);
        check(cudaMemcpy((uint8_t*)b.cuda_buf + off, src, n, cudaMemcpyHostToDevice), "set H2D");
    }
    void get(const DeviceBuffer& b, void* dst, size_t off, size_t n) const override {
        bind();
        if (n == 0) return;
        // blocking: the caller reads the result immediately (final logits).
        nw_log_memcpy("get D2H", n, cudaMemcpyDeviceToHost);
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
        if (native_quant_) {
            // Keep the packed gguf bytes on-device; gemv dequantizes per-element
            // in-kernel (no fp32 materialization -> fits small cards, less memory).
            const size_t row = native_row_bytes(type, K);
            const size_t bytes = row * size_t(N);
            uint8_t* dev_p = nullptr;
            if (bytes > 0) {
                check(cudaMalloc(&dev_p, bytes), "pack_weights packed alloc");
                nw_log_memcpy("pack packed", bytes, cudaMemcpyHostToDevice);
                check(cudaMemcpy(dev_p, src, bytes, cudaMemcpyHostToDevice), "pack_weights packed upload");
            }
            gpu_packed_[src] = dev_p;
            return w;
        }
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
            nw_log_memcpy("pack fp32", sizeof(float) * size_t(K) * N, cudaMemcpyHostToDevice);
            check(cudaMemcpy(dev_w, w->deq.data(), sizeof(float) * size_t(K) * N, cudaMemcpyHostToDevice), "pack_weights upload");
        }
        gpu_w_[src] = dev_w;  // key by the GGUF tensor pointer
        return w;
    }

    float* gpu_w(const WeightMatrix& w) const {
        auto it = gpu_w_.find(w.native);
        return it == gpu_w_.end() ? nullptr : it->second;
    }


int launch_packed(const uint8_t* Wp, const WeightMatrix& w, const DeviceBuffer& x, DeviceBuffer& y,
                      int row0, int rows, bool acc) {
        if (w.type == Type::Q5_0 && (w.K % 32 == 0) && q50_new()) {
            const float* xp = (const float*)x.cuda_buf; float* yp = (float*)y.cuda_buf;
            if (acc) gemv_packed_q50_kernel<true><<<rows, 256, 0, stream_>>>(Wp, xp, yp, row0, rows, w.K);
            else     gemv_packed_q50_kernel<false><<<rows, 256, 0, stream_>>>(Wp, xp, yp, row0, rows, w.K);
            check(cudaGetLastError(), acc ? "gemv_q50 acc launch" : "gemv_q50 launch");
            return 0;
        }
        const int tile = gemv_tile_rows();
        const bool can_tile = tile > 0 && (w.type == Type::Q4_K || w.type == Type::Q2_K || w.type == Type::Q8_0)
                             && size_t(w.K) * sizeof(float) <= 48 * 1024;
        if (can_tile) {
            const int grid = (rows + tile - 1) / tile;
            const int rb = int(native_row_bytes(w.type, w.K));
            const float* xp = (const float*)x.cuda_buf;
            float* yp = (float*)y.cuda_buf;
            #define DISPATCH_TILE(TILE)                                                              \
                if (w.type == Type::Q4_K) {                                                          \
                    if (acc) gemv_acc_packed_tiled_kernel<TILE, Type::Q4_K><<<grid, 256, 0, stream_>>>(Wp, xp, yp, row0, rows, w.K, rb); \
                    else     gemv_packed_tiled_kernel<TILE, Type::Q4_K><<<grid, 256, 0, stream_>>>(Wp, xp, yp, row0, rows, w.K, rb); \
                } else {                                                                             \
                    if (acc) gemv_acc_packed_tiled_kernel<TILE, Type::Q2_K><<<grid, 256, 0, stream_>>>(Wp, xp, yp, row0, rows, w.K, rb); \
                    else     gemv_packed_tiled_kernel<TILE, Type::Q2_K><<<grid, 256, 0, stream_>>>(Wp, xp, yp, row0, rows, w.K, rb); \
                }
            if (tile == 8) { DISPATCH_TILE(8) } else { DISPATCH_TILE(16) }
            #undef DISPATCH_TILE
            check(cudaGetLastError(), acc ? "gemv_acc packed tiled launch" : "gemv packed tiled launch");
            return 0;
        }
        const int row_bytes = int(native_row_bytes(w.type, w.K));
        if (acc) {
            gemv_acc_packed_kernel<<<rows, kBlock, 0, stream_>>>(Wp, (const float*)x.cuda_buf, (float*)y.cuda_buf, row0, rows, w.K, w.type, row_bytes);
            check(cudaGetLastError(), "gemv_acc packed launch");
        } else {
            gemv_packed_kernel<<<rows, kBlock, 0, stream_>>>(Wp, (const float*)x.cuda_buf, (float*)y.cuda_buf, row0, rows, w.K, w.type, row_bytes);
            check(cudaGetLastError(), "gemv packed launch");
        }
        return 0;
    }

    int gemv(const WeightMatrix& w, int row0, int rows, const DeviceBuffer& x, DeviceBuffer& y) override {
        bind();
        if (native_quant_) {
            auto it = gpu_packed_.find(w.native);
            if (it != gpu_packed_.end()) return launch_packed(it->second, w, x, y, row0, rows, false);
        }
        float* W = gpu_w(w);
        if (!W) { fprintf(stderr, "cuda gemv: no gpu weight for native %p\n", w.native); return 1; }
        int grid = rows;
        gemv_kernel<<<grid, kBlock, 0, stream_>>>(W, (const float*)x.cuda_buf, (float*)y.cuda_buf, row0, rows, w.K);
        check(cudaGetLastError(), "gemv launch");
        return 0;
    }
    int gemv_acc(const WeightMatrix& w, int row0, int rows, const DeviceBuffer& x, DeviceBuffer& y) override {
        bind();
        if (native_quant_) {
            auto it = gpu_packed_.find(w.native);
            if (it != gpu_packed_.end()) return launch_packed(it->second, w, x, y, row0, rows, true);
        }
        float* W = gpu_w(w);
        if (!W) { fprintf(stderr, "cuda gemv_acc: no gpu weight\n"); return 1; }
        gemv_acc_kernel<<<rows, kBlock, 0, stream_>>>(W, (const float*)x.cuda_buf, (float*)y.cuda_buf, row0, rows, w.K);
        check(cudaGetLastError(), "gemv_acc launch");
        return 0;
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
        nw_log_memcpy("copy D2D", n, cudaMemcpyDeviceToDevice);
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

// debug helper: dequantize one packed row on-device via dequant_one_dev (CPU comparison)
std::vector<float> dev_dequant_row(int dev_index, const uint8_t* packed, int K, Type t) {
    CudaDevice dev(dev_index);
    return dev.dequant_row_packed(packed, K, t);
}

std::unique_ptr<Device> make_cuda_device(int dev_index) { return std::make_unique<CudaDevice>(dev_index); }
int cuda_device_count() { int n = 0; cudaGetDeviceCount(&n); return n; }
std::string cuda_device_name(int dev_index) {
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, dev_index) != cudaSuccess) return "unknown";
    return std::string(p.name) + " sm_" + std::to_string(p.major) + std::to_string(p.minor);
}

}  // namespace nw