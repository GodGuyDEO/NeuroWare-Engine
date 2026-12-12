// NeuroWare Phase-1 forward pass implementation. See forward.h.
#include "forward.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <map>
#include <string>
#include <thread>

namespace nw {

// Diagnostic per-op call counter. Enabled only by NW_OPCOUNT so the normal
// decode path pays one branch here and nothing in the device layer. Counts are
// reset per run_range and printed beside the whole-step profile; the point is
// to turn "about 500 calls/token" into an exact, attributable number before
// any kernel tuning (see neuroware-engine skill: reconcile gpu-whole with wall).
static std::map<std::string, unsigned long long> g_op_count;
static bool g_opcount_enabled = std::getenv("NW_OPCOUNT") != nullptr;
static void count_op(const char * name) {
    if (g_opcount_enabled) { ++g_op_count[name]; }
}
static void opcount_reset() { g_op_count.clear(); }
static void opcount_dump(const char * label) {
    if (!g_opcount_enabled) { return; }
    unsigned long long total = 0;
    for (const auto & e : g_op_count) { total += e.second; }
    fprintf(stderr, "NW_OPCOUNT %s total=%llu\n", label, total);
    for (const auto & e : g_op_count) {
        fprintf(stderr, "  %-28s %llu\n", e.first.c_str(), e.second);
    }
}

static size_t row_bytes(Type t, int K) {
    const uint32_t be = type_block_elems(t);
    return size_t(K / be) * type_block_bytes(t);
}

// A fully resident matrix can be GEMV'd at any absolute row without re-uploading
// a tile. Texture devices report only the window they actually hold, so this
// is also the correct guard there.
static bool fully_resident(const WeightMatrix & w) {
    return w.resident_row0 == 0 && w.resident_rows >= w.N;
}

// NEOX-style RoPE lives on the devices now (Device::rope); see engine.h for the
// exact convention both implementations follow.

bool Forward::load(int mp, std::string & err) {
    max_pos = mp;
    block_mode_ = std::getenv("NW_KV_BLOCKS") && std::atoi(std::getenv("NW_KV_BLOCKS")) != 0;
    block_size_ = std::getenv("NW_KV_BLOCK") ? std::atoi(std::getenv("NW_KV_BLOCK")) : 64;
    if (block_size_ <= 0) block_size_ = 64;
    const std::string a = gguf.arch;
    if (a == "lfm3" || gguf.find("blk.0.shortconv.conv.weight")) {
        return load_lfm3(mp, err);
    }
    uint32_t v = 0;
    if (!gguf.meta_u32(a + ".embedding_length", &v)) { err = "missing embedding_length"; return false; }
    n_embd = int(v);
    if (!gguf.meta_u32(a + ".attention.head_count", &v)) { err = "missing head_count"; return false; }
    n_head = int(v);
    if (!gguf.meta_u32(a + ".attention.head_count_kv", &v)) { v = uint32_t(n_head); }
    n_kv_head = int(v);
    if (!gguf.meta_u32(a + ".feed_forward_length", &v)) { err = "missing feed_forward_length"; return false; }
    n_ffn = int(v);
    n_layer = int(gguf.block_count);
    head_dim = n_embd / n_head;
    // Qwen3 keeps a 128-dim head in a 1024-dim model (16 heads -> 2048 q columns),
    // so embd/heads is WRONG. Derive it from the Q tensor, which is authoritative
    // for every dense llama/qwen-family model we support.
    const TensorInfo * tq0 = gguf.find("blk.0.attn_q.weight");
    if (tq0 && tq0->n_dims >= 2 && tq0->dims[1] > 0) {
        head_dim = int(tq0->dims[1]) / n_head;
    }
    // rope base defaults to 10000 when the GGUF omits rope.freq_base (a Llama 2
    // GGUF ships llama.rope.dimension_count but no freq_base). Leaving it 0 made
    // freq = 1/pow(0,..) = inf and every logit NaN. Also accept the "rope.theta"
    // key used by some GGUF writers.
    rope_base = 10000.0f;
    if (!gguf.meta_f32(a + ".rope.freq_base", &rope_base) || rope_base == 0.0f)
        gguf.meta_f32(a + ".rope.theta", &rope_base);
    if (rope_base == 0.0f) rope_base = 10000.0f;
    gguf.meta_f32(a + ".attention.layer_norm_rms_epsilon", &rms_eps);

    // Fixed unit-norm 2D projection of the residual stream (for the vector helix).
    // Deterministic LCG so the "direction" mapping is stable across runs/hosts.
    {
        proj_x.assign(size_t(n_embd), 0.0f);
        proj_y.assign(size_t(n_embd), 0.0f);
        uint32_t s = 0x9e3779b9u;
        auto rnd = [&]() { s = s * 1664525u + 1013904223u; return float(int32_t(s >> 8)) / 8388608.0f - 1.0f; };
        float sx = 0.0f, sy = 0.0f;
        for (int d = 0; d < n_embd; d++) { proj_x[size_t(d)] = rnd(); proj_y[size_t(d)] = rnd(); sx += proj_x[size_t(d)] * proj_x[size_t(d)]; sy += proj_y[size_t(d)] * proj_y[size_t(d)]; }
        sx = std::sqrt(sx); sy = std::sqrt(sy);
        for (int d = 0; d < n_embd; d++) { proj_x[size_t(d)] /= sx; proj_y[size_t(d)] /= sy; }
    }

    auto load_w = [&](const std::string & name) -> std::unique_ptr<WeightMatrix> {
        const TensorInfo * t = gguf.find(name);
        if (!t) { err = "missing tensor " + name; return nullptr; }
        auto w = dev.pack_weights(t->type, gguf.data(*t), int(t->dims[0]), int(t->dims[1]), err);
        if (!w) { return nullptr; }
        if (!dev.set_resident(*w, 0, w->N, err)) { return nullptr; }
        return w;
    };
    // A 3-D expert tensor flattened to 2-D: [d0, d1, d2] -> K=d0, N=d1*d2.
    // Valid because each expert occupies one contiguous slab in the file.
    auto load_w3 = [&](const std::string & name) -> std::unique_ptr<WeightMatrix> {
        const TensorInfo * t = gguf.find(name);
        if (!t) { err = "missing tensor " + name; return nullptr; }
        if (t->n_dims < 3) { err = name + " is not a 3-D expert tensor"; return nullptr; }
        const int K = int(t->dims[0]);
        const int N = int(t->dims[1]) * int(t->dims[2]);
        auto w = dev.pack_weights(t->type, gguf.data(*t), K, N, err);
        if (!w) { return nullptr; }
        if (!dev.set_resident(*w, 0, w->N, err)) { return nullptr; }
        return w;
    };
    auto load_vec = [&](const std::string & name) -> std::unique_ptr<DeviceBuffer> {
        const TensorInfo * t = gguf.find(name);
        if (!t) { err = "missing tensor " + name; return nullptr; }
        auto b = dev.alloc(size_t(t->dims[0]) * 4);
        if (!b) { err = "alloc " + name; return nullptr; }
        // norm/bias vectors are F32 in these models
        dev.set(*b, gguf.data(*t), 0, size_t(t->dims[0]) * 4);
        return b;
    };
    // Optional tensors must not leave a stale `err` behind when absent.
    auto maybe_w = [&](const std::string & name) -> std::unique_ptr<WeightMatrix> {
        return gguf.find(name) ? load_w(name) : nullptr;
    };
    auto maybe_vec = [&](const std::string & name) -> std::unique_ptr<DeviceBuffer> {
        return gguf.find(name) ? load_vec(name) : nullptr;
    };

    token_embd = load_w("token_embd.weight");
    if (!token_embd) { return false; }
    n_vocab = token_embd->N;
    output_w = gguf.find("output.weight") ? load_w("output.weight") : nullptr;
    tied_output_ = (output_w == nullptr);
    output_norm = load_vec("output_norm.weight");
    if (!output_norm) { return false; }

    qkv_bias = gguf.find("blk.0.attn_q.bias") != nullptr;
    qk_norm_ = gguf.find("blk.0.attn_q_norm.weight") != nullptr;
    moe = gguf.find("blk.0.ffn_gate_exps.weight") != nullptr;
    if (moe) {
        uint32_t ev = 0;
        if (gguf.meta_u32(a + ".expert_count", &ev)) { n_expert = int(ev); }
        if (gguf.meta_u32(a + ".expert_used_count", &ev)) { n_expert_used = int(ev); }
        if (gguf.meta_u32(a + ".feed_forward_length", &v)) { n_ff_shexp = int(v); }
        // Per-expert intermediate size: read from the expert tensor itself.
        const TensorInfo * te = gguf.find("blk.0.ffn_gate_exps.weight");
        if (te && te->n_dims >= 3) { n_ff_exp = int(te->dims[1]); }
        gguf.meta_f32(a + ".expert_weights_scale", &expert_scale);
        if (n_expert <= 0 || n_expert_used <= 0 || n_ff_exp <= 0) {
            err = "incomplete MoE metadata (experts=" + std::to_string(n_expert) +
                  " used=" + std::to_string(n_expert_used) +
                  " ffn=" + std::to_string(n_ff_exp) + ")";
            return false;
        }
        moe_gb_ = dev.alloc(size_t(n_expert) * size_t(n_ff_exp) * 4);
        moe_ub_ = dev.alloc(size_t(n_expert) * size_t(n_ff_exp) * 4);
        moe_db_ = dev.alloc(size_t(n_expert) * size_t(n_embd) * 4);
        moe_acc_tmp_ = dev.alloc(size_t(n_embd) * 4);
        if (!moe_gb_ || !moe_ub_ || !moe_db_ || !moe_acc_tmp_) { err = "MoE scratch alloc failed"; return false; }
    }
    layers.resize(size_t(n_layer));
    for (int i = 0; i < n_layer; i++) {
        const std::string p = "blk." + std::to_string(i) + ".";
        Layer & L = layers[size_t(i)];
        L.moe = moe;
        L.attn_norm = load_vec(p + "attn_norm.weight");
        L.ffn_norm = load_vec(p + "ffn_norm.weight");
        L.attn_q = load_w(p + "attn_q.weight");
        L.attn_k = load_w(p + "attn_k.weight");
        L.attn_v = load_w(p + "attn_v.weight");
        L.attn_output = load_w(p + "attn_output.weight");
        if (moe) {
            L.ffn_gate_inp = load_w(p + "ffn_gate_inp.weight");
            L.gate_exps = load_w3(p + "ffn_gate_exps.weight");
            L.up_exps = load_w3(p + "ffn_up_exps.weight");
            L.down_exps = load_w3(p + "ffn_down_exps.weight");
            if (!L.gate_exps || !L.up_exps || !L.down_exps) {
                err = "failed to load one or more expert tensors (last error: " + err + ")";
                return false;
            }
            // Few-expert models fit whole on a modern card. Pin all expert
            // tensors once at load so the decode loop never re-uploads a slice;
            // fine-grained 60-expert models stay tiled unless explicitly pinned.
            if (n_expert <= 8 || std::getenv("NW_MOE_PIN_ALL")) {
                if (!dev.set_resident(*L.gate_exps, 0, L.gate_exps->N, err) ||
                    !dev.set_resident(*L.up_exps,   0, L.up_exps->N,   err) ||
                    !dev.set_resident(*L.down_exps, 0, L.down_exps->N, err)) {
                    return false;
                }
            }
            L.ffn_gate_shexp = maybe_w(p + "ffn_gate_shexp.weight");
            L.ffn_up_shexp = maybe_w(p + "ffn_up_shexp.weight");
            L.ffn_down_shexp = maybe_w(p + "ffn_down_shexp.weight");
            L.ffn_gate_inp_shexp = maybe_vec(p + "ffn_gate_inp_shexp.weight");
            // qwen2moe has a shared expert; qwen3moe and OLMoE have routed
            // experts only. All four tensors must be present or absent together.
            const bool sh = L.ffn_gate_shexp && L.ffn_up_shexp &&
                            L.ffn_down_shexp && L.ffn_gate_inp_shexp;
            const bool sh_partial = (L.ffn_gate_shexp || L.ffn_up_shexp ||
                                     L.ffn_down_shexp || L.ffn_gate_inp_shexp) && !sh;
            if (sh_partial) {
                err = "incomplete shared-expert tensors in " + p;
                return false;
            }
            if (i == 0) { has_shared_expert_ = sh; }
            else if (sh != has_shared_expert_) {
                err = "inconsistent shared-expert tensors across layers";
                return false;
            }
        } else {
            L.ffn_gate = load_w(p + "ffn_gate.weight");
            L.ffn_up = load_w(p + "ffn_up.weight");
            L.ffn_down = load_w(p + "ffn_down.weight");
        }
        const bool ffn_ok = moe
            ? (L.ffn_gate_inp && L.gate_exps && L.up_exps && L.down_exps &&
               (has_shared_expert_ == (L.ffn_gate_shexp && L.ffn_up_shexp &&
                                       L.ffn_down_shexp && L.ffn_gate_inp_shexp)))
            : (L.ffn_gate && L.ffn_up && L.ffn_down);
        if (!L.attn_norm || !L.ffn_norm || !L.attn_q || !L.attn_k || !L.attn_v ||
            !L.attn_output || !ffn_ok) { return false; }
        if (qkv_bias) {
            L.q_bias = load_vec(p + "attn_q.bias");
            L.k_bias = load_vec(p + "attn_k.bias");
            L.v_bias = load_vec(p + "attn_v.bias");
            if (!L.q_bias || !L.k_bias || !L.v_bias) { return false; }
        }
        if (qk_norm_) {
            L.q_norm = load_vec(p + "attn_q_norm.weight");
            L.k_norm = load_vec(p + "attn_k_norm.weight");
            if (!L.q_norm || !L.k_norm) { err = "missing Q/K norm for layer " + std::to_string(i); return false; }
        }
        // KV tier: resident slab (window) + host archive. The reclaimer evicts
        // the oldest slot to the host archive and shifts the window left on the
        // device (dev.copy), so the only host round-trip per position is the
        // evicted slot -- no full-context round trip.
        // NW_KV_WINDOW=0 means full context (the whole ctx), not an empty slab.
        int win = std::getenv("NW_KV_WINDOW") ? std::atoi(std::getenv("NW_KV_WINDOW")) : 2048;
        if (win == 0) win = max_pos;
        L.resident_tokens = win;
        L.kv_dim = n_kv_head * head_dim;
        const size_t kv_b = size_t(L.kv_dim) * 4;
        const size_t win_b = size_t(L.resident_tokens) * kv_b;
        L.k_slab = dev.alloc(win_b);
        L.v_slab = dev.alloc(win_b);
        L.shift_k = dev.alloc(win_b);
        L.shift_v = dev.alloc(win_b);
        L.host_k = dev.alloc(size_t(max_pos) * kv_b);
        L.host_v = dev.alloc(size_t(max_pos) * kv_b);
        if (!L.k_slab || !L.v_slab || !L.shift_k || !L.shift_v || !L.host_k || !L.host_v) {
            err = "KV tier slab allocation failed";
            return false;
        }
        L.block_mode = block_mode_;
        L.block_size = block_size_;
        L.kvt_reset();
        L.dev = &dev;
    }

    // Per-token scratch, once per load. Sizes depend on max_pos, so a re-load with
    // a different context replaces them.
    scr.xb       = dev.alloc(size_t(n_embd) * 4);
    scr.xnb      = dev.alloc(size_t(n_embd) * 4);
    scr.qb       = dev.alloc(size_t(n_head) * size_t(head_dim) * 4);  // Q columns != n_embd on Qwen3
    scr.kb       = dev.alloc(size_t(n_kv_head) * size_t(head_dim) * 4);
    scr.vb       = dev.alloc(size_t(n_kv_head) * size_t(head_dim) * 4);
    scr.attn_out = dev.alloc(size_t(n_head) * size_t(head_dim) * 4);  // Q rows, not n_embd
    scr.gate     = dev.alloc(size_t(n_ffn) * 4);
    scr.up       = dev.alloc(size_t(n_ffn) * 4);
    scr.gate_s   = dev.alloc(size_t(n_ffn) * 4);
    scr.mlp_mid  = dev.alloc(size_t(n_ffn) * 4);
    scr.down     = dev.alloc(size_t(n_embd) * 4);
    scr.moe_out  = dev.alloc(size_t(n_embd) * 4);
    scr.smh_b    = dev.alloc(size_t(n_head) * size_t(max_pos) * 4);
    scr.pmh_b    = dev.alloc(size_t(n_head) * size_t(max_pos) * 4);
    scr.logits_b = dev.alloc(size_t(n_vocab) * 4);
    if (!scr.ok()) { err = "scratch alloc failed"; return false; }
    return true;
}

// LFM3 loader: hybrid shortconv (conv-only) and gated attention blocks.
// Layout notes: the GGUF linear tensors are [in, out] and the pack stores
// [out][in], so the usual load_w convention holds. The shortconv kernel is
// kept dequantized on the host (it is a causal depthwise conv1d, run per
// token against a (K-1)*hidden ring state) rather than as a device op.
bool Forward::load_lfm3(int mp, std::string & err) {
    max_pos = mp;
    lfm3 = true;
    const std::string a = "lfm3";
    uint32_t v = 0;
    if (!gguf.meta_u32(a + ".embedding_length", &v)) { err = "missing lfm3.embedding_length"; return false; }
    n_embd = int(v);
    if (!gguf.meta_u32(a + ".attention.head_count", &v)) { err = "missing lfm3.attention.head_count"; return false; }
    n_head = int(v);
    if (!gguf.meta_u32(a + ".feed_forward_length", &v)) { err = "missing lfm3.feed_forward_length"; return false; }
    n_ffn = int(v);
    n_layer = int(gguf.block_count);
    const TensorInfo * tq = gguf.find("blk.2.attn_q.weight");
    if (!tq) { err = "missing blk.2.attn_q.weight (LFM3 attention block)"; return false; }
    head_dim = int(tq->dims[1]) / n_head;
    const TensorInfo * tk = gguf.find("blk.2.attn_k.weight");
    if (tk) {
        n_kv_head = int(tk->dims[1]) / head_dim;
    } else {
        if (!gguf.meta_u32(a + ".attention.head_count_kv", &v)) { err = "missing head_count_kv"; return false; }
        n_kv_head = int(v);
    }
    if (!gguf.meta_f32(a + ".attention.layer_norm_rms_epsilon", &rms_eps)) rms_eps = 1e-5f;
    rope_base = 10000.0f;
    if (!gguf.meta_f32(a + ".rope.freq_base", &rope_base) || rope_base == 0.0f)
        gguf.meta_f32(a + ".rope.theta", &rope_base);
    if (rope_base == 0.0f) rope_base = 10000.0f;
    gguf.meta_f32(a + ".rope.freq_base_swa", &rope_base_swa);
    if (rope_base_swa == 0.0f) rope_base_swa = 10000.0f;

    auto load_w = [&](Device& d, const std::string & name) -> std::unique_ptr<WeightMatrix> {
        const TensorInfo * t = gguf.find(name);
        if (!t) { err = "missing tensor " + name; return nullptr; }
        auto w = d.pack_weights(t->type, gguf.data(*t), int(t->dims[0]), int(t->dims[1]), err);
        if (!w) return nullptr;
        if (!d.set_resident(*w, 0, w->N, err)) return nullptr;
        return w;
    };
    auto load_vec = [&](Device& d, const std::string & name) -> std::unique_ptr<DeviceBuffer> {
        const TensorInfo * t = gguf.find(name);
        if (!t) { err = "missing tensor " + name; return nullptr; }
        auto b = d.alloc(size_t(t->dims[0]) * 4);
        if (!b) { err = "alloc " + name; return nullptr; }
        d.set(*b, gguf.data(*t), 0, size_t(t->dims[0]) * 4);
        return b;
    };

    token_embd = load_w(dev, "token_embd.weight");
    if (!token_embd) return false;
    n_vocab = token_embd->N;
    output_w = gguf.find("output.weight") ? load_w(dev, "output.weight") : nullptr;
    tied_output_ = (output_w == nullptr);
    output_norm = load_vec(dev, "output_norm.weight");
    if (!output_norm) { err = "missing output_norm.weight"; return false; }
    embedding_norm = gguf.find("embedding_norm.weight") ? load_vec(dev, "embedding_norm.weight") : nullptr;

    layers.resize(size_t(n_layer));
    // Default every layer to the primary device (single-device / no setup_pipeline).
    // setup_pipeline(extras, layer_dev) BEFORE load supplies the real per-layer
    // placement; this keeps the single-device path on dev/scr with no handoff.
    if (layer_dev_.empty()) layer_dev_.assign(n_layer, 0);
    const int win_override = getenv("NW_LFM3_WINDOW") ? atoi(getenv("NW_LFM3_WINDOW")) : -1;
    for (int i = 0; i < n_layer; i++) {
        const std::string p = "blk." + std::to_string(i) + ".";
        Layer & L = layers[size_t(i)];
        Device& ld = *layer_device(i);   // the device this layer runs on
        L.attn_norm = load_vec(ld, p + "attn_norm.weight");
        L.ffn_norm = load_vec(ld, p + "ffn_norm.weight");
        L.post_attn_norm = load_vec(ld, p + "post_attention_norm.weight");
        L.post_ffn_norm = load_vec(ld, p + "post_ffw_norm.weight");
        L.ffn_gate = load_w(ld, p + "ffn_gate.weight");
        L.ffn_up = load_w(ld, p + "ffn_up.weight");
        L.ffn_down = load_w(ld, p + "ffn_down.weight");
        const bool is_conv = !gguf.find(p + "attn_q.weight") && gguf.find(p + "shortconv.conv.weight");
        if (is_conv) {
            L.layer_type = 0;
            L.conv_in_proj = load_w(ld, p + "shortconv.in_proj.weight");
            L.conv_out_proj = load_w(ld, p + "shortconv.out_proj.weight");
            const TensorInfo * tc = gguf.find(p + "shortconv.conv.weight");
            if (!tc) { err = "missing shortconv.conv.weight in " + p; return false; }
            // The GGUF stores the depthwise kernel as [K][hidden] (ne0=K, ne1=hidden),
            // i.e. hidden rows of K contiguous weights. Keep the host kernel as
            // [hidden][K] so channel h's kernel is contiguous, as the conv loop expects.
            const int K = int(tc->dims[0]);
            const int hidden = int(tc->dims[1]);
            if (hidden != n_embd) { err = "unexpected shortconv conv width in " + p; return false; }
            L.conv_k = K;
            L.conv_layout = 0;            // [hidden][K]
            const size_t rb = row_bytes(tc->type, K);
            L.conv_host.resize(size_t(hidden) * K);
            const uint8_t * base = gguf.data(*tc);
            for (int h = 0; h < hidden; h++) {
                const uint8_t * row = base + size_t(h) * rb;
                for (int j = 0; j < K; j++) L.conv_host[size_t(h) * K + j] = dequant_element(row, j, tc->type);
            }
            L.conv_state.assign(size_t(L.conv_k - 1) * n_embd, 0.0f);
            if (!L.conv_in_proj || !L.conv_out_proj) { err = "missing shortconv projections in " + p; return false; }
        } else {
            // LFM3's public config alternates conv, conv, full_attention, conv,
            // sliding_attention, ...: among attention blocks, full attention is
            // layer 2 mod 4 and sliding attention is 0 mod 4. If a variant ships
            // layer_types in metadata, read that instead of assuming this pattern.
            L.layer_type = (i % 4 == 2) ? 1 : 2;
            L.attn_q = load_w(ld, p + "attn_q.weight");
            L.attn_k = load_w(ld, p + "attn_k.weight");
            L.attn_v = load_w(ld, p + "attn_v.weight");
            L.attn_output = load_w(ld, p + "attn_output.weight");
            L.q_norm = load_vec(ld, p + "attn_q_norm.weight");
            L.k_norm = load_vec(ld, p + "attn_k_norm.weight");
            L.attn_gate = load_w(ld, p + "attn_gate.weight");
            if (!L.attn_q || !L.attn_k || !L.attn_v || !L.attn_output ||
                !L.q_norm || !L.k_norm || !L.attn_gate) { err = "missing attention tensors in " + p; return false; }
            L.rope_theta = (L.layer_type == 1) ? rope_base : rope_base_swa;
            L.rope_dim = head_dim;
        }
        if (!L.attn_norm || !L.ffn_norm || !L.post_attn_norm || !L.post_ffn_norm ||
            !L.ffn_gate || !L.ffn_up || !L.ffn_down) { err = "missing norms/FFN tensors in " + p; return false; }
        const int win = (win_override >= 0) ? win_override : ((L.layer_type == 2) ? 256 : 0);
        L.resident_tokens = win;
        L.kv_dim = n_kv_head * head_dim;
        const size_t kv_b = size_t(L.kv_dim) * 4;
        const int slab_len = (win > 0) ? win : max_pos;
        const size_t win_b = size_t(slab_len) * kv_b;
        L.k_slab = ld.alloc(win_b);
        L.v_slab = ld.alloc(win_b);
        L.shift_k = ld.alloc(win_b);
        L.shift_v = ld.alloc(win_b);
        L.host_k = ld.alloc(size_t(max_pos) * kv_b);
        L.host_v = ld.alloc(size_t(max_pos) * kv_b);
        if (!L.k_slab || !L.v_slab || !L.shift_k || !L.shift_v || !L.host_k || !L.host_v) {
            err = "KV tier slab allocation failed (lfm3)";
            return false;
        }
        L.block_mode = false;
        L.block_size = 0;
        L.kvt_reset();
        L.dev = &ld;
    }

    scr.xb = dev.alloc(size_t(n_embd) * 4);
    scr.xnb = dev.alloc(size_t(n_embd) * 4);
    scr.qb = dev.alloc(size_t(n_head) * size_t(head_dim) * 4);
    scr.kb = dev.alloc(size_t(n_kv_head) * size_t(head_dim) * 4);
    scr.vb = dev.alloc(size_t(n_kv_head) * size_t(head_dim) * 4);
    scr.attn_out = dev.alloc(size_t(n_head) * size_t(head_dim) * 4);
    scr.gate = dev.alloc(size_t(n_ffn) * 4);
    scr.up = dev.alloc(size_t(n_ffn) * 4);
    scr.gate_s = dev.alloc(size_t(n_ffn) * 4);
    scr.mlp_mid = dev.alloc(size_t(n_ffn) * 4);
    scr.down = dev.alloc(size_t(n_embd) * 4);
    scr.moe_out = dev.alloc(size_t(n_embd) * 4);
    scr.smh_b = dev.alloc(size_t(n_head) * size_t(max_pos) * 4);
    scr.pmh_b = dev.alloc(size_t(n_head) * size_t(max_pos) * 4);
    scr.logits_b = dev.alloc(size_t(n_vocab) * 4);
    scr.sub_norm = dev.alloc(size_t(n_embd) * 4);
    scr.gate_vec = dev.alloc(size_t(n_head) * 4);
    scr.cx = dev.alloc(size_t(3 * n_embd) * 4);
    scr.cy = dev.alloc(size_t(n_embd) * 4);
    if (!scr.ok() || !scr.sub_norm || !scr.gate_vec || !scr.cx || !scr.cy) {
        err = "scratch alloc failed (lfm3)";
        return false;
    }
    // Per-extra-device scratch for the pipeline (same sizes as the primary).
    extra_scr_.resize(extra_devs_.size());
    for (size_t i = 0; i < extra_devs_.size(); i++) {
        auto s = std::make_unique<Scratch>();
        Device& d = *extra_devs_[i];
        s->xb = d.alloc(size_t(n_embd) * 4);
        s->xnb = d.alloc(size_t(n_embd) * 4);
        s->qb = d.alloc(size_t(n_head) * size_t(head_dim) * 4);
        s->kb = d.alloc(size_t(n_kv_head) * size_t(head_dim) * 4);
        s->vb = d.alloc(size_t(n_kv_head) * size_t(head_dim) * 4);
        s->attn_out = d.alloc(size_t(n_head) * size_t(head_dim) * 4);
        s->gate = d.alloc(size_t(n_ffn) * 4);
        s->up = d.alloc(size_t(n_ffn) * 4);
        s->gate_s = d.alloc(size_t(n_ffn) * 4);
        s->mlp_mid = d.alloc(size_t(n_ffn) * 4);
        s->down = d.alloc(size_t(n_embd) * 4);
        s->moe_out = d.alloc(size_t(n_embd) * 4);
        s->smh_b = d.alloc(size_t(n_head) * size_t(max_pos) * 4);
        s->pmh_b = d.alloc(size_t(n_head) * size_t(max_pos) * 4);
        s->logits_b = d.alloc(size_t(n_vocab) * 4);
        s->sub_norm = d.alloc(size_t(n_embd) * 4);
        s->gate_vec = d.alloc(size_t(n_head) * 4);
        s->cx = d.alloc(size_t(3 * n_embd) * 4);
        s->cy = d.alloc(size_t(n_embd) * 4);
        if (!s->ok()) { err = "pipeline scratch alloc failed"; return false; }
        extra_scr_[i] = std::move(s);
    }
    return true;
}

void Forward::setup_pipeline(std::vector<std::unique_ptr<Device>> extras, const std::vector<int>& layer_dev) {
    extra_devs_ = std::move(extras);
    layer_dev_ = layer_dev;
    pipeline_ = !extra_devs_.empty();
}

bool Forward::moe_block(const Layer & L, const DeviceBuffer & xnb, DeviceBuffer & out,
                        DeviceBuffer & router, DeviceBuffer & gate, DeviceBuffer & up,
                        DeviceBuffer & gate_s, DeviceBuffer & mid, DeviceBuffer & down,
                        int li, std::string & err) {
    count_op("moe.router.gemv_all");
    if (!gemv_ok(dev.gemv_all(*L.ffn_gate_inp, xnb, router), "ffn_gate_inp", li, err)) return false;
    moe_lg_.resize(size_t(n_expert));
    count_op("moe.router.get");
    dev.get(router, moe_lg_.data(), 0, size_t(n_expert) * 4);

    // llama.cpp qwen2moe: softmax over ALL experts, then take the top-k of those
    // probabilities and use them directly (no renormalisation).
    float mx = moe_lg_[0];
    for (int i = 1; i < n_expert; i++) { mx = std::fmax(mx, moe_lg_[size_t(i)]); }
    double sum = 0.0;
    for (int i = 0; i < n_expert; i++) {
        moe_lg_[size_t(i)] = float(std::exp(double(moe_lg_[size_t(i)] - mx)));
        sum += moe_lg_[size_t(i)];
    }
    const double inv = sum > 0.0 ? 1.0 / sum : 0.0;
    for (int i = 0; i < n_expert; i++) { moe_lg_[size_t(i)] = float(double(moe_lg_[size_t(i)]) * inv); }

    std::vector<int> sel(n_expert);
    for (int i = 0; i < n_expert; i++) { sel[size_t(i)] = i; }
    std::partial_sort(sel.begin(), sel.begin() + n_expert_used, sel.end(),
                      [&](int a, int b) { return moe_lg_[size_t(a)] > moe_lg_[size_t(b)]; });

    // Accumulate on the device. The old path pulled every expert's gate/up/down
    // slice back to the host (3 syncs per selected expert) and did the scaled
    // sum in a scalar loop; that was the dominant MoE decode cost.
    moe_tmp_.assign(size_t(n_embd), 0.0f);
    count_op("moe.acc.zero");
    dev.set(out, moe_tmp_.data(), 0, size_t(n_embd) * 4);
    for (int k = 0; k < n_expert_used; k++) {
        const int e = sel[size_t(k)];
        float w = moe_lg_[size_t(e)];
        if (expert_scale != 0.0f && expert_scale != 1.0f) { w *= expert_scale; }
        const int r0 = e * n_ff_exp;
        if (!fully_resident(*L.gate_exps)) {
            count_op("moe.set_resident");
            if (!dev.set_resident(*L.gate_exps, r0, n_ff_exp, err)) { return false; }
        }
        if (!fully_resident(*L.up_exps)) {
            count_op("moe.set_resident");
            if (!dev.set_resident(*L.up_exps, r0, n_ff_exp, err)) { return false; }
        }
        count_op("moe.expert.gate.gemv");
        if (!gemv_ok(dev.gemv(*L.gate_exps, r0, n_ff_exp, xnb, *moe_gb_), "gate_exps", li, err)) return false;
        count_op("moe.expert.up.gemv");
        if (!gemv_ok(dev.gemv(*L.up_exps,   r0, n_ff_exp, xnb, *moe_ub_), "up_exps", li, err)) return false;
        // The slice landed at [r0, r0+n_ff_exp) of the big buffer. Copy it
        // device-to-device into the small gate/up scratch; no host round trip.
        count_op("moe.expert.copy");
        dev.copy(gate, 0, *moe_gb_, size_t(r0) * 4, size_t(n_ff_exp) * 4);
        count_op("moe.expert.copy");
        dev.copy(up, 0, *moe_ub_, size_t(r0) * 4, size_t(n_ff_exp) * 4);
        count_op("moe.silu_mul");
        dev.silu_mul(gate, up, mid, n_ff_exp);
        const int d0 = e * n_embd;
        if (!fully_resident(*L.down_exps)) {
            count_op("moe.set_resident");
            if (!dev.set_resident(*L.down_exps, d0, n_embd, err)) { return false; }
        }
        count_op("moe.expert.down.gemv");
        if (!gemv_ok(dev.gemv(*L.down_exps, d0, n_embd, mid, *moe_db_), "down_exps", li, err)) return false;
        count_op("moe.expert.copy");
        dev.copy(*moe_acc_tmp_, 0, *moe_db_, size_t(d0) * 4, size_t(n_embd) * 4);
        count_op("moe.add_scaled");
        dev.add_scaled(*moe_acc_tmp_, out, w, n_embd);
    }

    if (has_shared_expert_) {
    // Shared expert: per-token scalar gate SiLU(w.x)/(w.x), then added to the
    // routed sum before the caller applies the residual.
    moe_xs_.resize(size_t(n_embd));
    moe_ws_.resize(size_t(n_embd));
    count_op("moe.shared.get");
    dev.get(xnb, moe_xs_.data(), 0, size_t(n_embd) * 4);
    count_op("moe.shared.get");
    dev.get(*L.ffn_gate_inp_shexp, moe_ws_.data(), 0, size_t(n_embd) * 4);
    double dot = 0.0;
    for (int d = 0; d < n_embd; d++) { dot += double(moe_ws_[size_t(d)]) * double(moe_xs_[size_t(d)]); }
    double sgate = 1.0;
    if (std::fabs(dot) > 1e-30) { sgate = (dot / (1.0 + std::exp(-dot))) / dot; }

    count_op("moe.shared.gemv_all");
    if (!gemv_ok(dev.gemv_all(*L.ffn_gate_shexp, xnb, gate), "ffn_gate_shexp", li, err)) return false;
    count_op("moe.shared.gemv_all");
    if (!gemv_ok(dev.gemv_all(*L.ffn_up_shexp, xnb, up), "ffn_up_shexp", li, err)) return false;
    count_op("moe.silu_mul");
    dev.silu_mul(gate, up, mid, n_ff_shexp);
    count_op("moe.shared.gemv_all");
    if (!gemv_ok(dev.gemv_all(*L.ffn_down_shexp, mid, down), "ffn_down_shexp", li, err)) return false;
    count_op("moe.add_scaled");
    dev.add_scaled(down, out, float(sgate), n_embd);
    }

    return true;
}

void Forward::qk_norm(DeviceBuffer & b, const DeviceBuffer & w,
                      int heads, int dim, float eps) {
    // Qwen3 applies RMSNorm to EACH head of Q and K before RoPE. The op lives
    // on the device now (GL compute mode 7 / texture mode 4+7); the old host
    // loop cost two pipeline stalls per tensor per layer.
    count_op("qk_norm");
    dev.qk_norm(b, w, heads, dim, eps);
}

bool Forward::run_range(const std::vector<int> & tokens, int start_pos,
                        std::vector<float> * logits, std::string & err, bool record,
                        int* argmax_token) {
    if (tokens.empty()) { err = "empty token sequence"; return false; }
    if (start_pos < 0 || start_pos + int(tokens.size()) > max_pos) {
        err = "sequence runs past max_pos"; return false;
    }
    if (lfm3) return run_range_lfm3(tokens, start_pos, logits, err, record);
    if (record) tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    const int kv_dim = n_kv_head * head_dim;
    const int heads_per_kv = n_head / n_kv_head;
    const float scale = 1.0f / std::sqrt(float(head_dim));
    const size_t ne = size_t(n_embd), kd = size_t(kv_dim), hd = size_t(head_dim);

    // Optional per-op timing, NW_PROFILE=1. Off costs one branch per section: no
    // clock reads, no extra device traffic. Correctness-neutral either way.
    //
    // NW_PROFILE_SYNC=1 additionally calls Device::sync() (glFinish) after every
    // section, so each number is real GPU time rather than enqueue time. Without
    // it, queued work is charged to whichever section happens to read back last --
    // which is how the first post-attention profile blamed `logits` for ~85%.
    const bool prof = std::getenv("NW_PROFILE") != nullptr;
    const bool prof_sync = std::getenv("NW_PROFILE_SYNC") != nullptr;
    // NW_PROF_WHOLE brackets the whole position loop with a single query instead
    // of per-section queries (GL_TIME_ELAPSED cannot nest). Comparing its number
    // with the sum of the per-section queries shows how much of the step is GPU
    // idle between sections, i.e. CPU dispatch latency rather than execution.
    const bool prof_whole = std::getenv("NW_PROF_WHOLE") != nullptr;
    Device * prof_dev = nullptr;
    std::vector<std::string> slots;               // section name -> timer slot
    auto slot_of = [&](const char * k) {
        for (size_t i = 0; i < slots.size(); i++) { if (slots[i] == k) { return int(i); } }
        slots.emplace_back(k);
        return int(slots.size()) - 1;
    };
    std::vector<std::pair<const char *, double>> pacc;
    auto accum = [&](const char * k, std::chrono::steady_clock::time_point t0) {
        if (!prof) { return; }
        if (prof_dev && !prof_whole) { prof_dev->timer_end(slot_of(k)); }   // close query
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (auto & e : pacc) { if (!std::strcmp(e.first, k)) { e.second += dt; return; } }
        pacc.emplace_back(k, dt);
        if (prof_sync && prof_dev) { prof_dev->sync(); }   // drain the queue here
    };
    // tick(name) starts the wall clock AND the GPU query for that section.
    auto tick = [&](const char * k) {
        if (!prof) { return std::chrono::steady_clock::time_point{}; }
        if (g_opcount_enabled) { ++g_op_count[std::string("section:") + k]; }
        if (prof_dev && !prof_whole) { prof_dev->timer_begin(slot_of(k)); }
        return std::chrono::steady_clock::now();
    };
    if (prof) { prof_dev = &dev; }
    opcount_reset();

    // Working buffers are owned by the loaded model (see Scratch), so a step costs
    // no allocation and no driver round-trips here.
    if (!scr.ok()) { err = "scratch not allocated"; return false; }
    DeviceBuffer * xb = scr.xb.get();
    DeviceBuffer * xnb = scr.xnb.get();
    DeviceBuffer * qb = scr.qb.get();
    DeviceBuffer * kb = scr.kb.get();
    DeviceBuffer * vb = scr.vb.get();
    DeviceBuffer * attn_out = scr.attn_out.get();
    DeviceBuffer * gate = scr.gate.get();
    DeviceBuffer * up = scr.up.get();
    DeviceBuffer * gate_s = scr.gate_s.get();
    DeviceBuffer * mlp_mid = scr.mlp_mid.get();
    DeviceBuffer * down = scr.down.get();
    DeviceBuffer * moe_out = scr.moe_out.get();
    DeviceBuffer * smh_b = scr.smh_b.get();
    DeviceBuffer * pmh_b = scr.pmh_b.get();
    DeviceBuffer * logits_b = scr.logits_b.get();

    const size_t emb_row = row_bytes(token_embd->type, token_embd->K);

    // Telemetry: read the residual stream back and emit norm + 2D projection.
    // Only active when a sink is attached; otherwise this lambda is never called.
    std::vector<float> tele_host(ne);
    auto tele = [&](int p, int t, int li, const char * op, bool last) {
        if (!telemetry || !last) { return; }   // viz: only the newest position
        dev.get(*xb, tele_host.data(), 0, xb->size);
        float norm = 0.0f;
        for (int d = 0; d < n_embd; d++) { norm += tele_host[size_t(d)] * tele_host[size_t(d)]; }
        norm = std::sqrt(norm);
        float px = 0.0f, py = 0.0f;
        for (int d = 0; d < n_embd; d++) { px += proj_x[size_t(d)] * tele_host[size_t(d)]; py += proj_y[size_t(d)] * tele_host[size_t(d)]; }
        const float inv = norm > 1e-6f ? 1.0f / norm : 0.0f;
        telemetry->emit(p, t, li, op, norm, px * inv, py * inv);
        if (viz_delay_us > 0) { std::this_thread::sleep_for(std::chrono::microseconds(viz_delay_us)); }
    };

    const bool fdbg = std::getenv("NW_FWD_DEBUG") != nullptr;
    auto dbg = [&](int pos, int li, const char * stage, const DeviceBuffer * buf) {
        if (!fdbg) { return; }
        const size_t nn = std::min(size_t(n_embd), buf->size / 4);
        std::vector<float> v = std::vector<float>(nn);
        dev.get(*buf, v.data(), 0, buf->size);
        int bad = 0; float mn = 1e30f, mx = -1e30f;
        for (float f : v) { if (!std::isfinite(f)) { bad++; } mn = std::fmin(mn, f); mx = std::fmax(mx, f); }
        printf("[fwd] pos=%d li=%d %-8s nonfinite=%d min=%g max=%g v0=%g\n",
               pos, li, stage, bad, mn, mx, v[0]);
    };

    const int whole_slot = 1000;
    if (prof && prof_dev) { dev.timer_begin(whole_slot); }
    for (size_t i = 0; i < tokens.size(); i++) {
        const int pos = start_pos + int(i);
        const bool last = (i + 1 == tokens.size());
        const int tok = tokens[i];
        if (tok < 0 || tok >= n_vocab) { err = "token out of range"; return false; }
        if (block_mode_) {
            const int bstart = (pos / block_size_) * block_size_;
            const int bend = std::min(bstart + block_size_, max_pos);
            // Block capacity, not the remaining range: the last prefill block
            // keeps its full size so decode can continue filling it. The
            // unwritten tail is tracked by block_valid and is never attended.
            const int btotal = bend - bstart;
            for (auto & L : layers) {
                if (L.current_block_start != bstart) {
                    L.block_end();
                    if (L.block_begin(bstart, btotal) < 0) {
                        err = "block begin failed at position " + std::to_string(pos);
                        return false;
                    }
                }
            }
        }
        // embedding lookup: dequant row `tok` on the host into x
        {
            const auto _t = tick("embed");
            const uint8_t * row = token_embd->native + size_t(tok) * emb_row;
            std::vector<float> e(ne);
            for (int d = 0; d < n_embd; d++) { e[size_t(d)] = dequant_element(row, d, token_embd->type); }
            dev.set(*xb, e.data(), 0, xb->size);
            dbg(pos, -1, "embed", xb);
            accum("embed", _t);
        }
        for (int li = 0; li < n_layer; li++) {
            Layer & L = layers[size_t(li)];
            { const auto _t = tick("attn.norm");
            dev.rmsnorm(*xb, *L.attn_norm, *xnb, n_embd, rms_eps);
            dbg(pos, li, "norm", xnb);
            accum("attn.norm", _t); }
            { const auto _t = tick("qkv.gemv");
            if (!gemv_ok(dev.gemv_all(*L.attn_q, *xnb, *qb), "attn_q", li, err)) return false;
            if (!gemv_ok(dev.gemv_all(*L.attn_k, *xnb, *kb), "attn_k", li, err)) return false;
            if (!gemv_ok(dev.gemv_all(*L.attn_v, *xnb, *vb), "attn_v", li, err)) return false;
            dbg(pos, li, "qkv", qb);
            accum("qkv.gemv", _t); }
            { const auto _t = tick("rope+kv");
            if (qkv_bias) {
                dev.add(*qb, *L.q_bias, *qb, n_head * head_dim);
                dev.add(*kb, *L.k_bias, *kb, kv_dim);
                dev.add(*vb, *L.v_bias, *vb, kv_dim);
            }
            if (qk_norm_) {
                qk_norm(*qb, *L.q_norm, n_head, head_dim, rms_eps);
                qk_norm(*kb, *L.k_norm, n_kv_head, head_dim, rms_eps);
            }
            // RoPE and the KV write both happen on the device; q/k/v are never
            // read back to the host.
            dev.rope(*qb, n_head, head_dim, pos, rope_base);
            dev.rope(*kb, n_kv_head, head_dim, pos, rope_base);
            // Position-major cache: one position's worth of every KV head is a
            // single contiguous run, so the write is one device copy per tensor.
            // The reclaimer evicts the oldest slot to the host archive when the
            // window is full; the host never sees the resident window.
            L.kvt_advance(*kb, *vb);
            dbg(pos, li, "ropekv", kb);
            { std::string derr;
              if (dev.failed(derr)) { err = "rope+kv: " + derr; return false; } }
            accum("rope+kv", _t); }
            // The resident slab holds `slot_used` positions: [base, base+slot_used)
            // in order, so a kernel reading slots [0, slot_used) sees the same
            // position-major run the old full-context buffer did.
            // The resident slab holds the last `n_kv` positions. block_valid counts
            // written positions (block_written also counts the unwritten tail of
            // the block being filled), so it is the length the attention kernels
            // must read.
            const int n_kv = L.kvt_valid();
            { const auto _t = tick("attn.mh");
            dev.attn_scores_mh(*qb, *L.k_slab, *smh_b, n_head, heads_per_kv,
                               head_dim, n_kv, kv_dim, scale);
            dev.softmax_rows(*smh_b, *pmh_b, n_head, n_kv);
            dev.attn_vsum_mh(*pmh_b, *L.v_slab, *attn_out, n_head, heads_per_kv,
                             head_dim, n_kv, kv_dim);
            dbg(pos, li, "attnmh", attn_out);
            std::string derr;
            if (dev.failed(derr)) { err = "attention: " + derr; return false; }
            accum("attn.mh", _t); }
            { const auto _t = tick("attn.out");
            // residual folded into the projection: one dispatch instead of two
            if (!gemv_ok(dev.gemv_acc(*L.attn_output, 0, L.attn_output->N, *attn_out, *xb), "attn_output", li, err)) return false;
            dbg(pos, li, "attn", xb);
            accum("attn.out", _t); }
            tele(int(pos), tok, li, "attn", last);
            { const auto _t = tick("ffn.norm");
            dev.rmsnorm(*xb, *L.ffn_norm, *xnb, n_embd, rms_eps);
            accum("ffn.norm", _t); }
            { const auto _t = tick(L.moe ? "moe" : "mlp");
            if (L.moe) {
                if (!moe_block(L, *xnb, *moe_out, *logits_b, *gate, *up,
                               *gate_s, *mlp_mid, *down, li, err)) { return false; }
                dev.add(*xb, *moe_out, *xb, n_embd);        // residual
            } else {
                if (!gemv_ok(dev.gemv_all(*L.ffn_gate, *xnb, *gate), "ffn_gate", li, err)) return false;
                if (!gemv_ok(dev.gemv_all(*L.ffn_up, *xnb, *up), "ffn_up", li, err)) return false;
                dev.silu_mul(*gate, *up, *mlp_mid, n_ffn);   // one dispatch, was two
                if (!gemv_ok(dev.gemv_acc(*L.ffn_down, 0, L.ffn_down->N, *mlp_mid, *xb), "ffn_down", li, err)) return false;
            }
            tele(int(pos), tok, li, "ffn", last);
            dbg(pos, li, "ffn", xb);
            accum(L.moe ? "moe" : "mlp", _t); }
        }
    }
    if (logits || argmax_token) {
        { const auto _t = tick("logits.norm");
        dev.rmsnorm(*xb, *output_norm, *xnb, n_embd, rms_eps);
        accum("logits.norm", _t); }
        { const auto _t = tick("logits.gemv");
        if (!gemv_ok(dev.gemv_all(*(tied_output_ ? token_embd : output_w), *xnb, *logits_b), "lm_head", -1, err)) return false;
        accum("logits.gemv", _t); }
        { const auto _t = tick("logits.read");
        if (argmax_token) {
            *argmax_token = dev.argmax_device(*logits_b, n_vocab);   // device argmax, 4-byte D2H
        } else {
            logits->resize(size_t(n_vocab));
            dev.get(*logits_b, logits->data(), 0, logits_b->size);
        }
        accum("logits.read", _t); }
    }
    if (prof && prof_dev) { dev.timer_end(whole_slot); }
    if (prof) {
        double tot = 0.0;
        for (const auto & e : pacc) { tot += e.second; }
        std::vector<double> gpu;
        const bool have_gpu = dev.timer_read(gpu) && !gpu.empty();
        double whole = 0.0;
        if (have_gpu && size_t(whole_slot) < gpu.size()) { whole = gpu[size_t(whole_slot)]; }
        fprintf(stderr, "NW_PROFILE positions=%zu  wall-total=%.4f s   gpu-whole=%.4f ms\n",
                tokens.size(), tot, whole);
        for (const auto & e : pacc) {
            double g = 0.0;
            if (have_gpu) {
                const int s = slot_of(e.first);
                if (s >= 0 && s < int(gpu.size())) { g = gpu[size_t(s)]; }
            }
            // wall = enqueue+driver cost as seen by the CPU; gpu = real device time.
            fprintf(stderr, "  %-12s wall %8.4f s %5.1f%%   gpu %8.4f ms\n",
                    e.first, e.second, tot > 0 ? 100.0 * e.second / tot : 0.0, g);
        }
        fflush(stderr);
    }
    opcount_dump("run_range");
    return true;
}

// LFM3 forward: one token at a time (the shortconv recurrence is sequential),
// hybrid shortconv / gated-attention blocks, sandwich norms, per-layer RoPE.
bool Forward::run_range_lfm3(const std::vector<int> & tokens, int start_pos,
                             std::vector<float> * logits, std::string & err, bool record) {
    if (record) tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    const int kv_dim = n_kv_head * head_dim;
    const int heads_per_kv = n_head / n_kv_head;
    const float scale = 1.0f / std::sqrt(float(head_dim));
    const size_t ne = size_t(n_embd);
    // device 0 (primary) scratch for the embedding + final (globals live there).
    // Middle/last layers route to their own device via layer_device/layer_scratch
    // with a hidden-state handoff at shard boundaries.
    DeviceBuffer * xb0 = scr.xb.get();
    DeviceBuffer * xnb0 = scr.xnb.get();
    DeviceBuffer * logits_b0 = scr.logits_b.get();
    const size_t emb_row = row_bytes(token_embd->type, token_embd->K);
    std::vector<float> cxh(size_t(3) * n_embd);
    std::vector<float> cyh(ne);
    std::vector<float> aoh(size_t(n_head) * head_dim);
    std::vector<float> gvec(static_cast<size_t>(n_head));
    std::vector<float> bounce(ne);   // host staging for the hidden handoff
    std::vector<float> hid_all;
    const bool dump_hid = getenv("NW_DUMP_HID") != nullptr;
    auto dump_layer = [&](Device& d, DeviceBuffer& xbv) { if (dump_hid) { std::vector<float> hb(ne); d.get(xbv, hb.data(), 0, ne * 4); hid_all.insert(hid_all.end(), hb.begin(), hb.end()); } };
    static FILE *sf_ = nullptr;
    for (size_t i = 0; i < tokens.size(); i++) {
        const int pos = start_pos + int(i);
        const int tok = tokens[i];
        if (tok < 0 || tok >= n_vocab) { err = "token out of range"; return false; }
        // embed on device 0 (primary) into xb0/xnb0 (token_embd/embedding_norm are on device 0)
        {
            const uint8_t * row = token_embd->native + size_t(tok) * emb_row;
            std::vector<float> e(ne);
            for (int d = 0; d < n_embd; d++) e[size_t(d)] = dequant_element(row, d, token_embd->type);
            if (embedding_norm) {
                dev.set(*xnb0, e.data(), 0, xnb0->size);
                dev.rmsnorm(*xnb0, *embedding_norm, *xb0, n_embd, rms_eps);
            } else {
                dev.set(*xb0, e.data(), 0, xb0->size);
            }
            if (dump_hid && i == (int)tokens.size() - 1) {
                hid_all.insert(hid_all.end(), e.begin(), e.end());
            }
        }
        for (int li = 0; li < n_layer; li++) {
            Layer & L = layers[size_t(li)];
            Device& d = *layer_device(li);
            Scratch& s = layer_scratch(li);
            DeviceBuffer * xb = s.xb.get();
            DeviceBuffer * xnb = s.xnb.get();
            DeviceBuffer * qb = s.qb.get();
            DeviceBuffer * kb = s.kb.get();
            DeviceBuffer * vb = s.vb.get();
            DeviceBuffer * attn_out = s.attn_out.get();
            DeviceBuffer * gate = s.gate.get();
            DeviceBuffer * up = s.up.get();
            DeviceBuffer * mlp_mid = s.mlp_mid.get();
            DeviceBuffer * down = s.down.get();
            DeviceBuffer * smh_b = s.smh_b.get();
            DeviceBuffer * pmh_b = s.pmh_b.get();
            DeviceBuffer * sub_norm = s.sub_norm.get();
            DeviceBuffer * gate_vec = s.gate_vec.get();
            DeviceBuffer * cx = s.cx.get();
            DeviceBuffer * cy = s.cy.get();
            // hidden handoff across a shard boundary (prev layer's device xb -> this layer's device xb)
            if (li > 0 && layer_dev_[size_t(li)] != layer_dev_[size_t(li - 1)]) {
                layer_device(li - 1)->get(*layer_scratch(li - 1).xb, bounce.data(), 0, ne * 4);
                d.set(*xb, bounce.data(), 0, ne * 4);
            }
            if (L.layer_type == 0) {
                // shortconv: operator norm -> in_proj -> host causal conv over the
                // (K-1) ring state -> C*out -> out_proj -> post norm -> residual
                d.rmsnorm(*xb, *L.attn_norm, *xnb, n_embd, rms_eps);
                if (!gemv_ok(d.gemv_all(*L.conv_in_proj, *xnb, *cx), "conv_in_proj", li, err)) return false;
                d.get(*cx, cxh.data(), 0, cx->size);
                const int K = L.conv_k;
                const int hidden = n_embd;
                for (int h = 0; h < hidden; h++) {
                    const float b = cxh[size_t(h)];
                    const float c = cxh[size_t(hidden + h)];
                    const float x = cxh[size_t(2 * hidden + h)];
                    const float gated = b * x;
                    float acc = 0.0f;
                    float * st = &L.conv_state[size_t(h) * (K - 1)];
                    for (int j = 0; j < K; j++) {
                        const float xj = (j < K - 1) ? st[j] : gated;
                        const float wk = (L.conv_layout == 0)
                            ? L.conv_host[size_t(h) * K + j]
                            : L.conv_host[size_t(j) * hidden + h];
                        acc += wk * xj;
                    }
                    cyh[size_t(h)] = c * acc;
                    for (int j = 0; j < K - 2; j++) st[j] = st[j + 1];
                    st[K - 2] = gated;
                }
                d.set(*cy, cyh.data(), 0, cy->size);
                if (!gemv_ok(d.gemv_all(*L.conv_out_proj, *cy, *down), "conv_out_proj", li, err)) return false;
                d.rmsnorm(*down, *L.post_attn_norm, *sub_norm, n_embd, rms_eps);
                d.add(*xb, *sub_norm, *down, n_embd);
                d.copy(*xb, 0, *down, 0, n_embd * 4);
            } else {
                // gated attention: norm -> qkv -> QK norm -> per-layer RoPE -> KV
                // -> attention -> per-head sigmoid gate -> o_proj -> post norm -> residual
                d.rmsnorm(*xb, *L.attn_norm, *xnb, n_embd, rms_eps);
                if (!gemv_ok(d.gemv_all(*L.attn_q, *xnb, *qb), "attn_q", li, err)) return false;
                if (!gemv_ok(d.gemv_all(*L.attn_k, *xnb, *kb), "attn_k", li, err)) return false;
                if (!gemv_ok(d.gemv_all(*L.attn_v, *xnb, *vb), "attn_v", li, err)) return false;
                d.qk_norm(*qb, *L.q_norm, n_head, head_dim, rms_eps);
                d.qk_norm(*kb, *L.k_norm, n_kv_head, head_dim, rms_eps);
                d.rope(*qb, n_head, L.rope_dim, pos, L.rope_theta);
                d.rope(*kb, n_kv_head, L.rope_dim, pos, L.rope_theta);
                L.kvt_advance(*kb, *vb);
                const int n_kv = L.kvt_valid();
                d.attn_scores_mh(*qb, *L.k_slab, *smh_b, n_head, heads_per_kv, head_dim, n_kv, L.kv_dim, scale);
                d.softmax_rows(*smh_b, *pmh_b, n_head, n_kv);
                d.attn_vsum_mh(*pmh_b, *L.v_slab, *attn_out, n_head, heads_per_kv, head_dim, n_kv, L.kv_dim);
                // per-head sigmoid gate from the normed input, applied before o_proj
                if (!gemv_ok(d.gemv_all(*L.attn_gate, *xnb, *gate_vec), "attn_gate", li, err)) return false;
                d.get(*attn_out, aoh.data(), 0, attn_out->size);
                d.get(*gate_vec, gvec.data(), 0, gate_vec->size);
                for (int h = 0; h < n_head; h++) {
                    const float g = 1.0f / (1.0f + std::exp(-gvec[size_t(h)]));
                    for (int dd = 0; dd < head_dim; dd++) aoh[size_t(h) * head_dim + dd] *= g;
                }
                d.set(*attn_out, aoh.data(), 0, attn_out->size);
                if (!gemv_ok(d.gemv_all(*L.attn_output, *attn_out, *down), "attn_output", li, err)) return false;
                if (li == 2 && pos == (int)tokens.size() - 1 && getenv("NW_DUMP_ATTN")) {
                    std::vector<float> aoh2(n_head * head_dim), dn2(n_embd);
                    d.get(*attn_out, aoh2.data(), 0, aoh2.size()*4);
                    d.get(*down, dn2.data(), 0, dn2.size()*4);
                    FILE* fa = fopen("/tmp/engine_attn2.bin","wb");
                    fwrite(aoh2.data(), sizeof(float), aoh2.size(), fa);
                    fwrite(dn2.data(), sizeof(float), dn2.size(), fa);
                    fclose(fa);
                    int kvdim = n_kv_head * head_dim;
                    int nv = L.kvt_valid();
                    std::vector<float> qb2(n_head * head_dim), kb2(kvdim), vb2(kvdim);
                    d.get(*qb, qb2.data(), 0, qb2.size()*4);
                    d.get(*kb, kb2.data(), 0, kb2.size()*4);
                    d.get(*vb, vb2.data(), 0, vb2.size()*4);
                    std::vector<float> kc(nv*kvdim), vc(nv*kvdim);
                    d.get(*L.k_slab, kc.data(), 0, kc.size()*4);
                    d.get(*L.v_slab, vc.data(), 0, vc.size()*4);
                    FILE* fq = fopen("/tmp/engine_qkv.bin","wb");
                    fwrite(qb2.data(), sizeof(float), qb2.size(), fq);
                    fwrite(kb2.data(), sizeof(float), kb2.size(), fq);
                    fwrite(vb2.data(), sizeof(float), vb2.size(), fq);
                    fwrite(kc.data(), sizeof(float), kc.size(), fq);
                    fwrite(vc.data(), sizeof(float), vc.size(), fq);
                    fclose(fq);
                    fprintf(stderr, "[attn2] qb=%zu kb=%zu vb=%zu kc=%zu vc=%zu nv=%d\n",
                        qb2.size(), kb2.size(), vb2.size(), kc.size(), vc.size(), nv);
                }
                d.rmsnorm(*down, *L.post_attn_norm, *sub_norm, n_embd, rms_eps);
                d.add(*xb, *sub_norm, *down, n_embd); d.copy(*xb, 0, *down, 0, n_embd * 4);
            }
            // FFN (dense, both block types), post-FFN norm + residual
            d.rmsnorm(*xb, *L.ffn_norm, *xnb, n_embd, rms_eps);
            if (!gemv_ok(d.gemv_all(*L.ffn_gate, *xnb, *gate), "ffn_gate", li, err)) return false;
            if (!gemv_ok(d.gemv_all(*L.ffn_up, *xnb, *up), "ffn_up", li, err)) return false;
            d.silu_mul(*gate, *up, *mlp_mid, n_ffn);
            if (!gemv_ok(d.gemv_all(*L.ffn_down, *mlp_mid, *down), "ffn_down", li, err)) return false;
            d.rmsnorm(*down, *L.post_ffn_norm, *sub_norm, n_embd, rms_eps);
            d.add(*xb, *sub_norm, *down, n_embd); d.copy(*xb, 0, *down, 0, n_embd * 4);
            if (dump_hid && i == (int)tokens.size() - 1) dump_layer(d, *xb);
        }
        if (dump_hid) { const char *hp = getenv("NW_DUMP_HID_FILE") ? getenv("NW_DUMP_HID_FILE") : "/tmp/engine_hid.bin"; FILE *o = fopen(hp, "wb"); if (o) { fwrite(hid_all.data(), sizeof(float), hid_all.size(), o); fclose(o); } }
        if (i + 1 == tokens.size() && logits) {
            // final hidden = last layer's xb; copy it to the device-0 scratch before
            // the final norm + lm_head (xb0 still holds the normed embedding otherwise)
            const int last_li = n_layer - 1;
            DeviceBuffer * last_xb = layer_scratch(last_li).xb.get();
            if (layer_device(last_li) == &dev) {
                dev.copy(*xb0, 0, *last_xb, 0, ne * 4);
            } else {
                layer_device(last_li)->get(*last_xb, bounce.data(), 0, ne * 4);
                dev.set(*xb0, bounce.data(), 0, ne * 4);
            }
            dev.rmsnorm(*xb0, *output_norm, *xnb0, n_embd, rms_eps);
            const WeightMatrix & out_w = tied_output_ ? *token_embd : *output_w;
            if (!gemv_ok(dev.gemv_all(out_w, *xnb0, *logits_b0), "lm_head", -1, err)) return false;
            logits->resize(size_t(n_vocab));
            dev.get(*logits_b0, logits->data(), 0, logits_b0->size);
        }
    }
    return true;
}

// Batch path: unchanged behaviour, now expressed as one range from slot 0.
bool Forward::forward(const std::vector<int> & tokens,
                      std::vector<float> & logits, std::string & err) {
    reset();
    if (!run_range(tokens, 0, &logits, err)) return false;
    next_pos_ = int(tokens.size());
    return true;
}

bool Forward::prefill(const std::vector<int> & prompt,
                      std::vector<float> * logits, std::string & err) {
    if (!run_range(prompt, next_pos_, logits, err)) { return false; }
    next_pos_ += int(prompt.size());
    return true;
}

bool Forward::step(int token, std::vector<float> & logits, std::string & err) {
    if (!run_range({token}, next_pos_, &logits, err)) { return false; }
    next_pos_ += 1;
    return true;
}
bool Forward::prefill_argmax(const std::vector<int> & prompt, int & next, std::string & err) {
    if (!run_range(prompt, next_pos_, nullptr, err, true, &next)) { return false; }
    next_pos_ += int(prompt.size());
    return true;
}
bool Forward::step_argmax(int token, int & next, std::string & err) {
    if (!run_range({token}, next_pos_, nullptr, err, true, &next)) { return false; }
    next_pos_ += 1;
    return true;
}

void Forward::reset() {
    next_pos_ = 0;
    tokens_.clear();
    for (auto & L : layers) {
        L.kvt_reset();
        L.conv_reset();
    }
}

// Rebuild the block tier from the token history up to the block starting at
// `start`. The block becomes the newest, resident block and is pinned; the
// tokens after it are not re-run (the caller re-feeds them). The recompute is
// deterministic: it replays the same prefix through the same block tier, so the
// rebuilt block's K/V must match the original forward's.
bool Forward::recompute_block(int start, std::string & err) {
    if (!block_mode_) { err = "block mode not enabled"; return false; }
    if (start < 0 || start >= next_pos_) { err = "block start out of range"; return false; }
    const int target_end = std::min(start + block_size_, next_pos_);
    for (auto & L : layers) L.kvt_reset();
    for (auto & L : layers) L.conv_reset();
    next_pos_ = 0;
    std::vector<int> prefix(tokens_.begin(), tokens_.begin() + target_end);
    if (!run_range(prefix, 0, nullptr, err, false)) return false;
    for (auto & L : layers) {
        L.block_pin(start);
        L.block_recomputes++;
    }
    next_pos_ = target_end;
    return true;
}

// Rebuild only the block at `start` in place. The context before `start` and
// the tail after it are already resident; the target's K/V are overwritten in
// its slab slot and the tail is not re-run. Requires the target block to be
// resident (the manager ensures this); returns the target's last logits.
bool Forward::recompute_block_keep_tail(int start, std::vector<float> & logits, std::string & err) {
    if (!block_mode_) { err = "block mode not enabled"; return false; }
    if (start < 0 || start >= next_pos_) { err = "block start out of range"; return false; }
    const int end = next_pos_;
    const int target_end = std::min(start + block_size_, end);
    for (auto & L : layers) {
        if (!L.block_begin(start, target_end - start)) { err = "block_begin failed"; return false; }
    }
    std::vector<int> target(tokens_.begin() + start, tokens_.begin() + target_end);
    if (!run_range(target, start, &logits, err, false)) return false;
    for (auto & L : layers) L.block_end();
    // The tail after the target is still resident and its absolute positions
    // are unchanged: restore the prompt end rather than the target boundary.
    next_pos_ = end;
    return true;
}

}  // namespace nw
