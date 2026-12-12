// NeuroWare engine core — the part that is ours.
//
// This is deliberately independent of llama.cpp / ggml: NeuroWare loads a GGUF,
// keeps its own KV cache and runs its own forward pass. llama.cpp is used only
// as a reference when checking that the numbers are right.
//
// Two devices are provided here:
//   CpuDevice  — scalar reference; correct by construction, slow
//   GlDevice   — the GL compute-shader path (same kernels validated in the
//                backend prototype, but behind *our* interface, not ggml's)
//
// Device model: a weight matrix is *packed* once (Device::pack_weights), which
// for the GL device means repacking the GGUF quant blocks into a layout the
// compute shader can index without unaligned reads. Packing is a one-time cost
// per tensor; gemv then runs on every token.

#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace nw {

// ---------------------------------------------------------------------------
// GGUF types
// ---------------------------------------------------------------------------

// These are the GGUF **tensor type** ids, i.e. ggml's `enum ggml_type`
// (ggml/include/ggml.h, mirrored by gguf-py's GGMLQuantizationType) — not the
// `general.file_type` ids, which are a different table entirely.
enum class Type : uint32_t {
    Unknown = 0xFFFFFFFFu,
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    IQ4_NL  = 20,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    F64     = 28,
    BF16    = 30,
};

const char * type_name(Type t);
uint32_t     type_block_elems(Type t);   // weights per quant block
uint32_t     type_block_bytes(Type t);   // bytes per quant block
bool         type_is_quant(Type t);

uint16_t     fp32_to_fp16(float f);
float        fp16_to_fp32(uint16_t h);

// Dequantize element k (0..K-1) of one row of `base`, laid out as GGUF type t.
// Transcribed from ggml-quants.c; verified against it by core/ggml_ref.
float        dequant_element(const uint8_t * base, int k, Type t);
// native-quant debug: dequantize one packed row on-device via dequant_one_dev
std::vector<float> dev_dequant_row(int dev_index, const uint8_t * packed, int K, Type t);

// ---------------------------------------------------------------------------
// GGUF reader
// ---------------------------------------------------------------------------

struct TensorInfo {
    std::string name;
    Type        type = Type::Unknown;
    uint32_t    n_dims = 0;
    uint64_t    dims[8] = {};
    uint64_t    offset = 0;      // relative to the data section
    uint64_t    nbytes = 0;
};

struct Gguf {
    std::vector<uint8_t> raw;
    uint64_t data_base = 0;
    std::string arch;
    uint64_t block_count = 0;
    std::vector<TensorInfo> tensors;
    std::map<std::string, uint32_t> u32_meta;
    std::map<std::string, float> f32_meta;

    // Tokenizer block (may be absent - older files, non-text models).
    std::vector<std::string> tok_tokens;    // tokenizer.ggml.tokens
    std::vector<int> tok_types;             // tokenizer.ggml.token_type
    std::vector<std::string> tok_merges;    // tokenizer.ggml.merges ("A B" pairs)
    std::string tok_model = "gpt2";         // tokenizer.ggml.model
    std::string tok_pre;                    // tokenizer.ggml.pretokenizer ("qwen2", ...)

    bool load(const std::string & path, std::string & err);
    const TensorInfo * find(const std::string & name) const;
    const uint8_t * data(const TensorInfo & t) const { return raw.data() + data_base + t.offset; }
    bool meta_u32(const std::string & key, uint32_t * out) const;
    bool meta_f32(const std::string & key, float * out) const;
};

// ---------------------------------------------------------------------------
// Device abstraction — NeuroWare's own
// ---------------------------------------------------------------------------

struct DeviceBuffer {
    size_t size = 0;
    std::vector<uint8_t> host;   // CpuDevice
    uint32_t bo = 0;             // GlDevice
    void* cuda_buf = nullptr;    // CudaDevice (device pointer, bytes)
};

// A weight matrix in whatever form the device likes.
//   CPU: reads `native` (the GGUF bytes) directly, always.
//   GL:  `packed` holds a packed copy of rows [resident_row0, +resident_row0+resident_rows).
struct WeightMatrix {
    Type    type = Type::Unknown;
    int     K = 0;               // row length in elements (ggml ne0)
    int     N = 0;               // number of rows (ggml ne1)
    const uint8_t * native = nullptr;
    size_t  row_words = 0;       // packed uints per row
    bool    use_deq = false;     // per-matrix: host-dequant path (vs packed)
    // Cache state, not logical state: a GEMV may retile a matrix it only holds
    // a const reference to, when the requested rows exceed one texture.
    mutable int resident_row0 = 0;
    mutable int resident_rows = 0;   // 0 = nothing resident
    std::unique_ptr<DeviceBuffer> packed;
    // Host-side packed copy of *all* rows, when the engine intends to stream.
    // Repacking per token measured 0.6 GB/s and dominated the decode step;
    // repacking once and uploading from here runs at the link speed instead.
    std::vector<uint32_t> host_packed;
    // CPU scalar device: dequantized fp32 copy, built once in pack_weights.
    // The per-element dequant in the gemv loop measured ~400 Mops/s; this is
    // the same values in the same order, just amortized over the whole matrix.
    std::vector<float> deq;
};

// Fail-fast GEMV status. The engine returns non-zero and poisons the output on
// failure; the forward path should abort with layer/tensor context instead of
// running the rest of the layer on NaNs. `layer` is -1 for the lm_head.
inline bool gemv_ok(int rc, const char * tensor, int layer, std::string & err,
                    const char * kind = "gemv") {
    if (rc == 0) return true;
    err = std::string(kind) + " failed (rc=" + std::to_string(rc) +
          ") at layer " + std::to_string(layer) + " tensor " + tensor;
    return false;
}

struct Device {
    virtual ~Device() = default;
    virtual std::string name() const = 0;
    // What this device actually is, for a machine report.
    virtual std::string info() const { return name(); }
    virtual std::unique_ptr<DeviceBuffer> alloc(size_t size) = 0;
    virtual void set(DeviceBuffer & buf, const void * src, size_t off, size_t n) = 0;
    // Optional faster upload (mapped write). Default is the same as set().
    virtual void set_fast(DeviceBuffer & buf, const void * src, size_t off, size_t n) {
        set(buf, src, off, n);
    }
    virtual void get(const DeviceBuffer & buf, void * dst, size_t off, size_t n) const = 0;

    // Prepare a [K, N] weight matrix whose rows are GGUF-quantized.
    virtual std::unique_ptr<WeightMatrix> pack_weights(Type type, const uint8_t * src,
                                                       int K, int N, std::string & err) = 0;

    // Repack the whole matrix once on the host, for weights that will be
    // streamed in tiles. The CPU device needs nothing (it reads the GGUF bytes).
    virtual bool prepare_streaming(WeightMatrix & w, std::string & err);

    // Make rows [r0, r1) resident on the device. Called when the engine's
    // placement decision puts those rows on this device; for a device with no
    // meaningful residency (CPU) it is a no-op.
    virtual bool set_resident(WeightMatrix & w, int r0, int r1, std::string & err);

    // y[row0 + i] = W[row0 + i] . x, for i in [0, rows).
    // The rows must be resident (see set_resident).
    // Returns 0 on success; non-zero on failure, with the output rows poisoned
    // (NaN) so a caller that ignores the status cannot read zeros as results.
    virtual int gemv(const WeightMatrix & w, int row0, int rows,
                     const DeviceBuffer & x, DeviceBuffer & y) = 0;

    // Convenience: every row.
    int gemv_all(const WeightMatrix & w, const DeviceBuffer & x, DeviceBuffer & y) {
        return gemv(w, 0, w.N, x, y);
    }

    // Device-side greedy argmax over a vocab row: returns the token id, writing
    // only 4 bytes back (no full logits D2H). Default (non-CUDA) returns -1;
    // CudaDevice implements it with a block-reduction kernel.
    virtual int argmax_device(const DeviceBuffer & logits, int n_vocab) {
        (void)logits; (void)n_vocab; return -1;
    }

    // y[row0 + i] += W[row0 + i] . x. Same resident-row contract as gemv.
    // Folds a residual add into the projection: one dispatch instead of two,
    // which matters because decode is dispatch-bound (~10 us per GL call).
    // Same status/poisoning contract as gemv: on failure y is not accumulated
    // into, it is poisoned with NaN.
    virtual int gemv_acc(const WeightMatrix & w, int row0, int rows,
                         const DeviceBuffer & x, DeviceBuffer & y) = 0;

    // --- elementwise / rowwise ops, one vector of n floats at a time ---
    // These carry no quant formats, so their oracle is the CPU scalar loop.
    virtual void rmsnorm(const DeviceBuffer & x, const DeviceBuffer & w,
                         DeviceBuffer & y, int n, float eps) = 0;
    // Per-head RMSNorm (Qwen3 Q/K norm): x is [n_heads, head_dim], normalized
    // in place with one scale per head; w is head_dim floats shared by all heads.
    // The old host implementation read x and w back twice per layer, stalling
    // the GL pipeline; this keeps the whole op on the device.
    virtual void qk_norm(DeviceBuffer & x, const DeviceBuffer & w,
                         int n_heads, int head_dim, float eps) = 0;
    virtual void softmax(const DeviceBuffer & x, DeviceBuffer & y, int n) = 0;
    virtual void silu(const DeviceBuffer & x, DeviceBuffer & y, int n) = 0;

    // --- float elementwise, two inputs (residual add, MLP gate multiply) ---
    virtual void add(const DeviceBuffer & x, const DeviceBuffer & y,
                     DeviceBuffer & out, int n) = 0;
    // out/dst[i] += scale * x[i]. MoE routed accumulation used to pull every
    // expert's output back to the host for a scaled add; this keeps it on device.
    virtual void add_scaled(const DeviceBuffer & x, DeviceBuffer & y,
                            float scale, int n) = 0;
    virtual void mul(const DeviceBuffer & x, const DeviceBuffer & y,
                     DeviceBuffer & out, int n) = 0;
    // Fused MLP intermediate: out = silu(gate) * up, in one dispatch instead of
    // two. Needed because decode is dispatch-bound (~20 us per GL call), so call
    // count -- not kernel speed -- is what limits throughput.
    virtual void silu_mul(const DeviceBuffer & gate, const DeviceBuffer & up,
                          DeviceBuffer & out, int n) {
        silu(gate, out, n);
        mul(out, up, out, n);
    }

    // --- attention over a float KV cache (one query head) ---
    // scores[j] = scale * dot(q, k_cache + j*head_dim), j in [0, n_kv).
    virtual void attn_scores(const DeviceBuffer & q, const DeviceBuffer & k_cache,
                             DeviceBuffer & scores, int head_dim, int n_kv, float scale) = 0;
    // out[d] = sum_j probs[j] * v_cache[j*head_dim + d], d in [0, head_dim).
    virtual void attn_vsum(const DeviceBuffer & probs, const DeviceBuffer & v_cache,
                           DeviceBuffer & out, int head_dim, int n_kv) = 0;

    // --- device-resident attention over ALL heads in one dispatch ---
    // The per-head loop this replaces cost ~86% of a decode step: 14 heads x
    // 24 layers of tiny dispatches plus a host round trip per layer for RoPE.
    //
    // Rotate x[h*head_dim + i] against x[h*head_dim + i + head_dim/2], for every
    // head h, with freq = base^(-2i/head_dim) and angle = pos*freq (NEOX
    // convention: first half rotates against second half). In place.
    virtual void rope(const DeviceBuffer & x, int n_heads, int head_dim,
                      int pos, float base) = 0;
    // scores[h*n_kv + j] = scale * dot(q_h, K_{kv(h)}[j]) for every query head h,
    // where kv(h) = h / heads_per_kv. The cache is POSITION-major: position j
    // starts at j*kv_stride and holds all KV heads back to back, so head kv(h)
    // is at j*kv_stride + kv(h)*head_dim. Only the first n_kv positions are read.
    virtual void attn_scores_mh(const DeviceBuffer & q, const DeviceBuffer & kc,
                                DeviceBuffer & scores, int n_head, int heads_per_kv,
                                int head_dim, int n_kv, int kv_stride, float scale) = 0;
    // softmax over each of `rows` rows of length n.
    virtual void softmax_rows(const DeviceBuffer & x, DeviceBuffer & y,
                              int rows, int n) = 0;
    // out[h*head_dim + d] = sum_j probs[h*n_kv + j] * V_{kv(h)}[j*head_dim + d].
    virtual void attn_vsum_mh(const DeviceBuffer & probs, const DeviceBuffer & vc,
                              DeviceBuffer & out, int n_head, int heads_per_kv,
                              int head_dim, int n_kv, int kv_stride) = 0;
    // out[doff + i] = src[soff + i]. Device to device, no host round trip.
    virtual void copy(const DeviceBuffer & dst, size_t doff,
                      const DeviceBuffer & src, size_t soff, size_t n) = 0;

    // Whether this device can run the attention ops (texture path: not yet).
    virtual bool attention_available() const { return true; }
    // Absence is a result, never silent: true with `e` set if the last device op
    // failed. Cleared by every subsequent op.
    virtual bool failed(std::string & e) const { e.clear(); return false; }
    // Block until all queued work completes. Diagnostic/profiling only.
    virtual void sync() {}
    // GPU-timer instrumentation (diagnostic). Measures real device execution
    // between begin/end WITHOUT forcing a sync, unlike sync-per-section. Slot 0
    // is enough for a whole-step number. No-op where unsupported.
    virtual void timer_begin(int slot) { (void)slot; }
    virtual void timer_end(int slot) { (void)slot; }
    // Elapsed milliseconds per slot; valid after a sync. False = unsupported.
    virtual bool timer_read(std::vector<double> & ms) { ms.clear(); return false; }
};

std::unique_ptr<Device> make_cpu_device();
std::unique_ptr<Device> make_gl_device(std::string & err);
std::unique_ptr<Device> make_cuda_device(int dev_index = 0);
int cuda_device_count();
std::string cuda_device_name(int dev_index);

}  // namespace nw
