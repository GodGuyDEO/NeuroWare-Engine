// NeuroWare engine core — the part that is ours.
// See engine.h and docs/engine-status.md for the current handoff.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace nw {

// GGUF types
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
    I8      = 24,
    I16     = 25,
    I32     = 26,
    F64     = 28,
    BF16    = 30,
};

const char * type_name(Type t);

// GGUF quant block helpers (symbols also declared in engine.h)
uint32_t type_block_elems(Type t);
uint32_t type_block_bytes(Type t);

const char * type_name(Type t);
uint16_t     fp32_to_fp16(float f);
float        fp16_to_fp32(uint16_t h);

// Dequantize element k (0..K-1) of one row of `base`, laid out as GGUF type t.
float        dequant_element(const uint8_t * base, int k, Type t);

// GGUF reader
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

// Device abstraction — NeuroWare's own
struct DeviceBuffer {
    size_t size = 0;
    std::vector<uint8_t> host;   // CpuDevice
    uint32_t bo = 0;             // GlDevice
};

// A weight matrix in whatever form the device likes.
struct WeightMatrix {
    Type    type = Type::Unknown;
    int     K = 0;               // row length in elements (ggml ne0)
    int     N = 0;               // number of rows (ggml ne1)
    const uint8_t * native = nullptr;
    size_t  row_words = 0;       // packed uints per row
    // Cache state, not logical state: a GEMV may retile a matrix it only holds
    // a const reference to, when the requested rows exceed one texture.
    mutable int resident_row0 = 0;
    mutable int resident_rows = 0;   // 0 = nothing resident
    std::unique_ptr<DeviceBuffer> packed;
    // Host-side packed copy of *all* rows, when the engine intends to stream.
    // Repacking per token measured 0.6 GB/s and dominated the decode step;
    // repacking once and uploading from here runs at the link speed instead.
    std::vector<uint32_t> host_packed;
};

struct Device {
    virtual ~Device() = default;
    virtual std::string name() const = 0;
    virtual std::string info() const { return name(); }
    virtual std::unique_ptr<DeviceBuffer> alloc(size_t size) = 0;
    virtual void set(DeviceBuffer & b, const void * src, size_t off, size_t n) = 0;
    virtual void set_fast(DeviceBuffer & b, const void * src, size_t off, size_t n) {
        set(b, src, off, n);
    }
    virtual void get(const DeviceBuffer & b, void * dst, size_t off, size_t n) const = 0;

    virtual std::unique_ptr<WeightMatrix> pack_weights(Type type, const uint8_t * src,
                                                       int K, int N, std::string & err) = 0;

    virtual bool prepare_streaming(WeightMatrix & w, std::string & err);
    virtual bool set_resident(WeightMatrix & w, int r0, int r1, std::string & err);
    virtual void gemv(const WeightMatrix & w, int row0, int rows,
                      const DeviceBuffer & x, DeviceBuffer & y) = 0;
    void gemv_all(const WeightMatrix & w, const DeviceBuffer & x, DeviceBuffer & y) {
        gemv(w, 0, w.N, x, y);
    }
    virtual void gemv_acc(const WeightMatrix & w, int row0, int rows,
                          const DeviceBuffer & x, DeviceBuffer & y) = 0;

    virtual void rmsnorm(const DeviceBuffer & x, const DeviceBuffer & w,
                         DeviceBuffer & y, int n, float eps) = 0;
    virtual void qk_norm(DeviceBuffer & x, const DeviceBuffer & w,
                         int n_heads, int head_dim, float eps) = 0;
    virtual void softmax(const DeviceBuffer & x, DeviceBuffer & y, int n) = 0;
    virtual void silu(const DeviceBuffer & x, DeviceBuffer & y, int n) = 0;

    virtual void add(const DeviceBuffer & x, const DeviceBuffer & y,
                     DeviceBuffer & out, int n) = 0;
    virtual void add_scaled(const DeviceBuffer & x, DeviceBuffer & y,
                            float scale, int n) = 0;
    virtual void mul(const DeviceBuffer & x, const DeviceBuffer & y,
                     DeviceBuffer & out, int n) = 0;
    virtual void silu_mul(const DeviceBuffer & gate, const DeviceBuffer & up,
                          DeviceBuffer & out, int n) {
        silu(gate, out, n);
        mul(out, up, out, n);
    }

    // --- attention over a float KV cache (one query head) ---
    virtual void attn_scores(const DeviceBuffer & q, const DeviceBuffer & k_cache,
                             DeviceBuffer & scores, int head_dim, int n_kv, float scale) = 0;
    virtual void attn_vsum(const DeviceBuffer & probs, const DeviceBuffer & v_cache,
                           DeviceBuffer & out, int head_dim, int n_kv) = 0;

    // --- device-resident attention over ALL heads in one dispatch ---
    virtual void rope(const DeviceBuffer & x, int n_heads, int head_dim,
                      int pos, float base) = 0;
    virtual void attn_scores_mh(const DeviceBuffer & q, const DeviceBuffer & kc,
                                DeviceBuffer & scores, int n_head, int heads_per_kv,
                                int head_dim, int n_kv, int kv_stride, float scale) = 0;
    virtual void softmax_rows(const DeviceBuffer & x, DeviceBuffer & y,
                              int rows, int n) = 0;
    virtual void attn_vsum_mh(const DeviceBuffer & probs, const DeviceBuffer & vc,
                              DeviceBuffer & out, int n_head, int heads_per_kv,
                              int head_dim, int n_kv, int kv_stride) = 0;
    virtual void copy(const DeviceBuffer & dst, size_t doff,
                      const DeviceBuffer & src, size_t soff, size_t n) = 0;

    virtual bool attention_available() const { return true; }
    virtual bool failed(std::string & e) const { e.clear(); return false; }
    virtual void sync() {}
    virtual void timer_begin(int slot) { (void)slot; }
    virtual void timer_end(int slot) { (void)slot; }
    virtual bool timer_read(std::vector<double> & ms) { ms.clear(); return false; }
};

std::unique_ptr<Device> make_cpu_device();
std::unique_ptr<Device> make_gl_device(std::string & err);

// KV tier v1: a resident slab (k_slab/v_slab) plus a host archive (host_k/host_v).
// The reclaimer evicts the oldest slot to the host archive and shifts the window
// left; the write path is a single device copy per tensor, so nothing round-trips
// through the host except the evicted slot. `head_dim` is never stored here -- it
// is computed once in Forward::load as n_embd/n_head and overridden from the Q
// tensor, so the tier uses the per-layer kv_dim (n_kv_head * head_dim).
struct Layer {
    std::unique_ptr<DeviceBuffer> attn_norm, ffn_norm;
    std::unique_ptr<WeightMatrix> attn_q, attn_k, attn_v, attn_output;
    std::unique_ptr<WeightMatrix> ffn_gate, ffn_up, ffn_down;
    std::unique_ptr<DeviceBuffer> q_bias, k_bias, v_bias;
    std::unique_ptr<DeviceBuffer>  q_norm, k_norm;      // Qwen3 per-head QK RMSNorm [head_dim]
    std::unique_ptr<WeightMatrix> ffn_gate_inp;        // [n_embd x n_expert]
    std::unique_ptr<WeightMatrix> gate_exps;           // [n_embd x (n_ff_exp*n_expert)]
    std::unique_ptr<WeightMatrix> up_exps;             // [n_embd x (n_ff_exp*n_expert)]
    std::unique_ptr<WeightMatrix> down_exps;           // [n_ff_exp x (n_embd*n_expert)]
    std::unique_ptr<WeightMatrix> ffn_gate_shexp;      // shared expert
    std::unique_ptr<WeightMatrix> ffn_up_shexp;
    std::unique_ptr<WeightMatrix> ffn_down_shexp;
    std::unique_ptr<DeviceBuffer>  ffn_gate_inp_shexp; // F32 [n_embd]
    bool moe = false;                                  // routed experts present
    int resident_tokens = 0;           // window size in positions; 0 = disabled
    int base = 0;                      // oldest position in the slab
    int slot_used = 0;                 // valid slots in the slab
    int host_off = 0;                  // next slot in the host archive
    int evictions = 0;                 // reclaimer work counter
    int kv_dim = 0;                    // n_kv_head * head_dim
    std::unique_ptr<DeviceBuffer> k_slab, v_slab;   // resident window (position-major)
    std::unique_ptr<DeviceBuffer> host_k, host_v;
    Device *dev = nullptr;    // engine device (set by Forward::load)

    // kvt_valid() -- number of positions held in the resident slab.
    int kvt_valid() const { return slot_used; }
    // kvt_reset() -- forget the cache and reset the tier state.
    void kvt_reset() {
        base = 0;
        slot_used = 0;
        host_off = 0;
        evictions = 0;
        if (k_slab) std::fill(k_slab->host.begin(), k_slab->host.end(), 0);
        if (v_slab) std::fill(v_slab->host.begin(), v_slab->host.end(), 0);
        if (host_k) std::fill(host_k->host.begin(), host_k->host.end(), 0);
        if (host_v) std::fill(host_v->host.begin(), host_v->host.end(), 0);
    }
    // kvt_advance(k, v) -- append `pos` to the slab at slot `slot_used`
    // (slot_used == pos - base). If the window is full, reclaim the oldest slot
    // (evict to the host archive, shift the window left) before writing.
    void kvt_advance(const DeviceBuffer & k, const DeviceBuffer & v) {
        if (resident_tokens > 0 && slot_used >= resident_tokens) {
            kvt_reclaim();
        }
        const size_t doff = size_t(slot_used) * size_t(kv_dim) * 4;
        dev->copy(*k_slab, doff, k, 0, size_t(kv_dim) * 4);
        dev->copy(*v_slab, doff, v, 0, size_t(kv_dim) * 4);
        slot_used++;
    }
    // kvt_reclaim() -- evict the oldest slot 0 (position `base`) to the host
    // archive and shift the window left by one (base++, host_off++, slot_used--).
    // The slot 0 slot is then reused by the next append.  Uses dev.copy so the
    // archived slot lives on-device in both CPU (host) and GL (buffer) tiers.
    void kvt_reclaim() {
        if (slot_used == 0) { return; }
        const size_t kv_b = size_t(kv_dim) * 4;
        dev->copy(*host_k, size_t(host_off) * kv_b, *k_slab, 0, kv_b);
        dev->copy(*host_v, size_t(host_off) * kv_b, *v_slab, 0, kv_b);
        host_off++;
        base++;
        slot_used--;
        evictions++;
    }
};

struct Forward {
    Device & dev;
    const Gguf & gguf;
    int max_pos = 0;
    int n_embd = 0, n_head = 0, n_kv_head = 0, n_ffn = 0, n_layer = 0, head_dim = 0;
    float rope_base = 0.0f, rms_eps = 0.0f;
    std::vector<float> proj_x, proj_y;    // fixed unit-norm 2D projection of the residual stream
    int n_vocab = 0;
    bool qkv_bias = false;
    bool moe = false;
    int n_expert = 0, n_expert_used = 0;
    int n_ff_shexp = 0, n_ff_exp = 0;
    float expert_scale = 0.0f;
    std::unique_ptr<WeightMatrix> token_embd, output_w;

    // Telemetry sink (optional). `telemetry == nullptr` disables it; the stub
    // below is only a compile-time placeholder for the viz consumer.
    struct Trelemetry {
        void emit(int, int, int, const char *, float, float, float) const {}
    };
    Trelemetry *telemetry = nullptr;
    int viz_delay_us = 0;               // viz: optional per-frame sleep (microseconds)
    std::unique_ptr<DeviceBuffer> output_norm;
    bool tied_output_ = false;
    bool qk_norm_ = false;
    bool has_shared_expert_ = true;
    struct Scratch {
        std::unique_ptr<DeviceBuffer> xb, xnb, qb, kb, vb, attn_out;
        std::unique_ptr<DeviceBuffer> gate, up, gate_s, mlp_mid, down, moe_out;
        std::unique_ptr<DeviceBuffer> smh_b, pmh_b, logits_b;
        bool ok() const {
            return xb && xnb && qb && kb && vb && attn_out &&
                   gate && up && gate_s && mlp_mid && down && moe_out &&
                   smh_b && pmh_b && logits_b;
        }
    } scr;
    std::vector<Layer> layers;
    Forward(Device & d, const Gguf & g) : dev(d), gguf(g) {}
    bool load(int max_pos, std::string & err);
    bool forward(const std::vector<int> & tokens, std::vector<float> & logits, std::string & err);
    bool prefill(const std::vector<int> & prompt, std::vector<float> * logits, std::string & err);
    bool step(int token, std::vector<float> & logits, std::string & err);
    void reset();
    int position() const { return next_pos_; }
private:
    bool moe_block(const Layer & L, const DeviceBuffer & xnb, DeviceBuffer & out,
                   DeviceBuffer & router, DeviceBuffer & gate, DeviceBuffer & up,
                   DeviceBuffer & gate_s, DeviceBuffer & mid, DeviceBuffer & down,
                   std::string & err);
    std::vector<float> moe_lg_, moe_acc_, moe_tmp_, moe_xs_, moe_ws_, moe_gs_, moe_us_;
    std::unique_ptr<DeviceBuffer> moe_gb_, moe_ub_, moe_db_, moe_acc_tmp_;
    bool run_range(const std::vector<int> & tokens, int start_pos,
                   std::vector<float> * logits, std::string & err);
    int next_pos_ = 0;
    void qk_norm(DeviceBuffer & b, const DeviceBuffer & w, int heads, int dim, float eps);
};

}  // namespace nw
