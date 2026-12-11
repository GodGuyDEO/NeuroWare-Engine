// Qwen3.5 hybrid (GDN + gated attention) reference forward.
#include "qwen35.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace nw {
namespace {

constexpr float kL2Eps = 1e-6f;
constexpr float kRmsEps = 1e-6f;

inline size_t qwen_row_bytes(Type t, int K) {
    const uint32_t be = type_block_elems(t);
    return size_t(K / be) * type_block_bytes(t);
}

inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float siluf(float x) { return x / (1.0f + std::exp(-x)); }
inline float softplusf(float x) {
    if (x > 20.f) return x;
    return std::log1pf(std::exp(x));
}

// NEOX-style partial RoPE: rotate the first n_rot dims of each head,
// pairing i with i+n_rot/2 (the qwen35 iRoPE text path; the sections only
// matter for multi-modal position channels, which are all equal here).
void rope_partial(float * x, int n_head, int head_dim, int n_rot, int pos, float base) {
    for (int h = 0; h < n_head; ++h) {
        float * p = x + h * head_dim;
        for (int i = 0; i < n_rot / 2; ++i) {
            const float theta = std::pow(base, -2.0f * float(i) / float(n_rot));
            const float c = std::cos(float(pos) * theta);
            const float s = std::sin(float(pos) * theta);
            const float x0 = p[i];
            const float x1 = p[i + n_rot / 2];
            p[i] = x0 * c - x1 * s;
            p[i + n_rot / 2] = x0 * s + x1 * c;
        }
    }
}

void l2norm_128(float * x, int n) {
    // llama.cpp build_gdn_l2_norm: x / sqrt(sum(x^2) + eps) (L2, not RMS).
    float s = 0.f;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    const float r = 1.f / std::sqrt(s + kL2Eps);
    for (int i = 0; i < n; ++i) x[i] *= r;
}

void rmsnorm_host(const float * x, const float * w, float * y, int n) {
    float s = 0.f;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    const float r = 1.f / std::sqrt(s / float(n) + kRmsEps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * r * w[i];
}

} // namespace

bool Qwen35Forward::load_w(const std::string & name, std::unique_ptr<WeightMatrix> & out, std::string & err) {
    const TensorInfo * t = gguf_->find(name);
    if (!t) { err = "missing tensor " + name; return false; }
    auto w = dev_->pack_weights(t->type, gguf_->data(*t), int(t->dims[0]), int(t->dims[1]), err);
    if (!w) return false;
    if (!dev_->set_resident(*w, 0, w->N, err)) return false;
    out = std::move(w);
    return true;
}

bool Qwen35Forward::load_vec(const std::string & name, std::unique_ptr<DeviceBuffer> & out, std::string & err) {
    const TensorInfo * t = gguf_->find(name);
    if (!t) { err = "missing tensor " + name; return false; }
    auto b = dev_->alloc(size_t(t->dims[0]) * 4);
    if (!b) { err = "alloc " + name; return false; }
    dev_->set(*b, gguf_->data(*t), 0, size_t(t->dims[0]) * 4);
    out = std::move(b);
    return true;
}

bool Qwen35Forward::load_vec_host(const std::string & name, std::vector<float> & out, std::string & err) {
    const TensorInfo * t = gguf_->find(name);
    if (!t) { err = "missing tensor " + name; return false; }
    size_t n = 1;
    for (int i = 0; i < t->n_dims; ++i) n *= size_t(t->dims[i]);
    out.resize(n);
    std::memcpy(out.data(), gguf_->data(*t), n * 4);
    return true;
}

bool Qwen35Forward::load(const Gguf & gguf, Device & dev, int max_pos, std::string & err) {
    gguf_ = &gguf;
    dev_ = &dev;
    max_pos_ = max_pos;
    pos_ = 0;

    uint32_t v = 0;
    if (!gguf.meta_u32("qwen35.embedding_length", &v)) { err = "missing embedding_length"; return false; }
    n_embd_ = int(v);
    if (!gguf.meta_u32("qwen35.attention.head_count", &v)) { err = "missing head_count"; return false; }
    n_head_ = int(v);
    if (!gguf.meta_u32("qwen35.attention.head_count_kv", &v)) n_kv_head_ = n_head_;
    else n_kv_head_ = int(v);
    if (!gguf.meta_u32("qwen35.feed_forward_length", &v)) { err = "missing feed_forward_length"; return false; }
    n_ffn_ = int(v);
    n_layer_ = int(gguf.block_count);
    if (!gguf.meta_u32("qwen35.rope.dimension_count", &v)) { err = "missing rope dimension_count"; return false; }
    rope_n_rot_ = int(v);
    if (!gguf.meta_f32("qwen35.rope.freq_base", &rope_base_)) { err = "missing rope freq_base"; return false; }
    if (const char * r = std::getenv("NW_QWEN35_ROPE_NROT")) rope_n_rot_ = std::atoi(r);
    if (!gguf.meta_f32("qwen35.attention.layer_norm_rms_epsilon", &rms_eps_)) rms_eps_ = 1e-6f;

    // Attention head dim comes from the K projection (authoritative); the Q
    // tensor is fused q+gate and would double it.
    const TensorInfo * tk = gguf.find("blk.3.attn_k.weight");
    if (!tk) { err = "missing blk.3.attn_k.weight"; return false; }
    head_dim_ = int(tk->dims[1]) / n_kv_head_;
    kv_dim_ = n_kv_head_ * head_dim_;

    // GDN geometry. The 4B/9B share d_state=128, n_group=16, n_v_heads=32;
    // the conv tensor pins d_state once n_group is known.
    const TensorInfo * ta = gguf.find("blk.0.ssm_alpha.weight");
    const TensorInfo * to = gguf.find("blk.0.ssm_out.weight");
    const TensorInfo * tc = gguf.find("blk.0.ssm_conv1d.weight");
    if (!ta || !to || !tc) { err = "missing GDN tensors"; return false; }
    n_v_heads_ = int(ta->dims[1]);
    d_inner_ = int(to->dims[0]);
    head_v_dim_ = d_inner_ / n_v_heads_;
    conv_k_ = int(tc->dims[0]);
    const int conv_channels = int(tc->dims[1]);
    // d_state is pinned by the norm weight (one per state column); n_group
    // then follows from the conv channel count. Derive both instead of
    // hardcoding: the mapping below depends on n_group.
    const TensorInfo * tn = gguf.find("blk.0.ssm_norm.weight");
    d_state_ = tn ? int(tn->dims[0]) : 128;
    n_group_ = (conv_channels - d_inner_) / (2 * d_state_);
    if (d_state_ <= 0 || n_group_ <= 0 ||
        n_group_ * 2 * d_state_ + d_inner_ != conv_channels) {
        err = "bad GDN geometry: conv=" + std::to_string(conv_channels) +
              " inner=" + std::to_string(d_inner_);
        return false;
    }

    layers_.clear();
    layers_.resize(size_t(n_layer_));
    for (int i = 0; i < n_layer_; ++i) {
        Qwen35Layer & L = layers_[size_t(i)];
        const std::string p = "blk." + std::to_string(i) + ".";
        if (!load_vec(p + "attn_norm.weight", L.attn_norm, err)) return false;
        if (!load_vec(p + "post_attention_norm.weight", L.ffn_norm, err)) return false;

        const bool gdn = gguf.find(p + "attn_qkv.weight") && gguf.find(p + "ssm_a");
        L.gdn = gdn;
        if (gdn) {
            if (!load_w(p + "attn_qkv.weight", L.qkv, err)) return false;
            if (!load_w(p + "attn_gate.weight", L.gate, err)) return false;
            if (!load_w(p + "ssm_alpha.weight", L.ssm_alpha, err)) return false;
            if (!load_w(p + "ssm_beta.weight", L.ssm_beta, err)) return false;
            if (!load_w(p + "ssm_out.weight", L.ssm_out, err)) return false;
            if (!load_vec_host(p + "ssm_a", L.ssm_a, err)) return false;
            if (!load_vec_host(p + "ssm_dt.bias", L.ssm_dt, err)) return false;
            if (!load_vec_host(p + "ssm_norm.weight", L.ssm_norm_host, err)) return false;
            if (!load_vec_host(p + "ssm_conv1d.weight", L.conv_weight_host, err)) return false;
            if (!load_w(p + "ffn_gate.weight", L.ffn_gate, err)) return false;
            if (!load_w(p + "ffn_up.weight", L.ffn_up, err)) return false;
            if (!load_w(p + "ffn_down.weight", L.ffn_down, err)) return false;
            L.gdn_S.assign(size_t(d_state_) * d_state_ * n_v_heads_, 0.f);
            L.gdn_conv.assign(size_t(conv_k_ - 1) * size_t(d_inner_ + 2 * n_group_ * d_state_), 0.f);
        } else {
            if (!load_w(p + "attn_q.weight", L.attn_qg, err)) return false;
            if (!load_w(p + "attn_k.weight", L.attn_k, err)) return false;
            if (!load_w(p + "attn_v.weight", L.attn_v, err)) return false;
            if (!load_w(p + "attn_output.weight", L.attn_output, err)) return false;
            if (!load_vec(p + "attn_q_norm.weight", L.q_norm, err)) return false;
            if (!load_vec(p + "attn_k_norm.weight", L.k_norm, err)) return false;
            if (!load_w(p + "ffn_gate.weight", L.ffn_gate, err)) return false;
            if (!load_w(p + "ffn_up.weight", L.ffn_up, err)) return false;
            if (!load_w(p + "ffn_down.weight", L.ffn_down, err)) return false;
            L.k_slab = dev_->alloc(size_t(max_pos_) * kv_dim_ * 4);
            L.v_slab = dev_->alloc(size_t(max_pos_) * kv_dim_ * 4);
            if (!L.k_slab || !L.v_slab) { err = "KV slab alloc failed"; return false; }
        }
    }

    if (!load_w("token_embd.weight", token_embd_w_, err)) return false;
    n_vocab_ = token_embd_w_->N;
    if (gguf.find("output.weight")) {
        if (!load_w("output.weight", output_w_, err)) return false;
        tied_output_ = false;
    } else {
        tied_output_ = true;
    }
    if (!load_vec("output_norm.weight", output_norm_, err)) return false;

    // Scratch.
    xb_ = dev_->alloc(size_t(n_embd_) * 4);
    xnb_ = dev_->alloc(size_t(n_embd_) * 4);
    qg_ = dev_->alloc(size_t(2 * head_dim_) * n_head_ * 4);
    qb_ = dev_->alloc(size_t(head_dim_) * n_head_ * 4);
    gb_ = dev_->alloc(size_t(head_dim_) * n_head_ * 4);
    kb_ = dev_->alloc(size_t(head_dim_) * n_kv_head_ * 4);
    vb_ = dev_->alloc(size_t(head_dim_) * n_kv_head_ * 4);
    attn_out_ = dev_->alloc(size_t(head_dim_) * n_head_ * 4);
    gate_s_ = dev_->alloc(size_t(n_ffn_) * 4);
    up_ = dev_->alloc(size_t(n_ffn_) * 4);
    mlp_mid_ = dev_->alloc(size_t(n_ffn_) * 4);
    down_ = dev_->alloc(size_t(n_embd_) * 4);
    logits_b_ = dev_->alloc(size_t(n_vocab_) * 4);
    smh_ = dev_->alloc(size_t(n_head_) * max_pos_ * 4);
    pmh_ = dev_->alloc(size_t(n_head_) * max_pos_ * 4);
    gdn_qkv_ = dev_->alloc(size_t(d_inner_ + 2 * n_group_ * d_state_) * 4);
    gdn_z_ = dev_->alloc(size_t(n_v_heads_) * head_v_dim_ * 4);
    gdn_alpha_ = dev_->alloc(size_t(n_v_heads_) * 4);
    gdn_beta_ = dev_->alloc(size_t(n_v_heads_) * 4);
    gdn_out_dev_ = dev_->alloc(size_t(d_inner_) * 4);
    if (!xb_ || !xnb_ || !qg_ || !qb_ || !gb_ || !kb_ || !vb_ || !attn_out_ ||
        !gate_s_ || !up_ || !mlp_mid_ || !down_ || !logits_b_ || !smh_ || !pmh_ ||
        !gdn_qkv_ || !gdn_z_ || !gdn_alpha_ || !gdn_beta_ || !gdn_out_dev_) {
        err = "scratch alloc failed"; return false;
    }

    qg_host_.assign(size_t(2 * head_dim_) * n_head_, 0.f);
    qb_host_.assign(size_t(head_dim_) * n_head_, 0.f);
    gb_host_.assign(size_t(head_dim_) * n_head_, 0.f);
    kb_host_.assign(size_t(head_dim_) * n_kv_head_, 0.f);
    vb_host_.assign(size_t(head_dim_) * n_kv_head_, 0.f);
    attn_out_host_.assign(size_t(head_dim_) * n_head_, 0.f);
    gdn_qkv_host_.assign(size_t(d_inner_ + 2 * n_group_ * d_state_), 0.f);
    gdn_z_host_.assign(size_t(n_v_heads_) * head_v_dim_, 0.f);
    gdn_out_host_.assign(size_t(d_inner_), 0.f);
    const int conv_ch = d_inner_ + 2 * n_group_ * d_state_;
    conv_in_host_.assign(size_t(conv_k_) * conv_ch, 0.f);
    conv_out_host_.assign(size_t(conv_ch), 0.f);
    delta_host_.assign(size_t(d_state_), 0.f);
    outh_host_.assign(size_t(head_v_dim_), 0.f);
    return true;
}

bool Qwen35Forward::run_attn(const Qwen35Layer & L, int pos, int layer, std::string & err) {
    const int q_head = head_dim_ * n_head_;
    const int kv = kv_dim_;
    const float scale = 1.f / std::sqrt(float(head_dim_));

    dev_->rmsnorm(*xb_, *L.attn_norm, *xnb_, n_embd_, rms_eps_);
    if (!gemv_ok(dev_->gemv_all(*L.attn_qg, *xnb_, *qg_), "attn_qg", layer, err)) return false;
    if (!gemv_ok(dev_->gemv_all(*L.attn_k, *xnb_, *kb_), "attn_k", layer, err)) return false;
    if (!gemv_ok(dev_->gemv_all(*L.attn_v, *xnb_, *vb_), "attn_v", layer, err)) return false;

    // Split fused q+gate (head-major: [q_h|g_h] per head).
    dev_->get(*qg_, qg_host_.data(), 0, size_t(qg_host_.size()) * 4);
    const int qg_layout = std::getenv("NW_QWEN35_QG_LAYOUT") ? std::atoi(std::getenv("NW_QWEN35_QG_LAYOUT")) : 0;
    if (qg_layout == 1) {
        std::memcpy(qb_host_.data(), qg_host_.data(), size_t(qb_host_.size()) * 4);
        std::memcpy(gb_host_.data(), qg_host_.data() + qb_host_.size(), size_t(gb_host_.size()) * 4);
    } else {
        for (int h = 0; h < n_head_; ++h) {
            const float * src = qg_host_.data() + size_t(h) * 2 * head_dim_;
            float * q = qb_host_.data() + size_t(h) * head_dim_;
            float * g = gb_host_.data() + size_t(h) * head_dim_;
            std::memcpy(q, src, size_t(head_dim_) * 4);
            std::memcpy(g, src + head_dim_, size_t(head_dim_) * 4);
        }
    }
    dev_->set(*qb_, qb_host_.data(), 0, size_t(qb_host_.size()) * 4);
    dev_->set(*gb_, gb_host_.data(), 0, size_t(gb_host_.size()) * 4);

    dev_->qk_norm(*qb_, *L.q_norm, n_head_, head_dim_, rms_eps_);
    dev_->qk_norm(*kb_, *L.k_norm, n_kv_head_, head_dim_, rms_eps_);

    dev_->get(*qb_, qb_host_.data(), 0, size_t(qb_host_.size()) * 4);
    rope_partial(qb_host_.data(), n_head_, head_dim_, rope_n_rot_, pos, rope_base_);
    dev_->set(*qb_, qb_host_.data(), 0, size_t(qb_host_.size()) * 4);
    dev_->get(*kb_, kb_host_.data(), 0, size_t(kb_host_.size()) * 4);
    rope_partial(kb_host_.data(), n_kv_head_, head_dim_, rope_n_rot_, pos, rope_base_);
    dev_->set(*kb_, kb_host_.data(), 0, size_t(kb_host_.size()) * 4);

    dev_->copy(*L.k_slab, size_t(pos) * kv_dim_ * 4, *kb_, 0, size_t(kv_dim_) * 4);
    dev_->copy(*L.v_slab, size_t(pos) * kv_dim_ * 4, *vb_, 0, size_t(kv_dim_) * 4);

    const int n_kv = pos + 1;
    dev_->attn_scores_mh(*qb_, *L.k_slab, *smh_, n_head_, n_head_ / n_kv_head_,
                        head_dim_, n_kv, kv_dim_, scale);
    dev_->softmax_rows(*smh_, *pmh_, n_head_, n_kv);
    dev_->attn_vsum_mh(*pmh_, *L.v_slab, *attn_out_, n_head_, n_head_ / n_kv_head_,
                      head_dim_, n_kv, kv_dim_);

    // Sigmoid gate on the attention output.
    dev_->get(*attn_out_, attn_out_host_.data(), 0, size_t(attn_out_host_.size()) * 4);
    for (size_t i = 0; i < attn_out_host_.size(); ++i) {
        attn_out_host_[i] *= sigmoidf(gb_host_[i]);
    }
    dev_->set(*attn_out_, attn_out_host_.data(), 0, size_t(attn_out_host_.size()) * 4);

    if (!gemv_ok(dev_->gemv_acc(*L.attn_output, 0, n_embd_, *attn_out_, *xb_), "attn_output", layer, err)) return false;

    // FFN.
    dev_->rmsnorm(*xb_, *L.ffn_norm, *xnb_, n_embd_, rms_eps_);
    if (!gemv_ok(dev_->gemv_all(*L.ffn_gate, *xnb_, *gate_s_), "ffn_gate", layer, err)) return false;
    if (!gemv_ok(dev_->gemv_all(*L.ffn_up, *xnb_, *up_), "ffn_up", layer, err)) return false;
    dev_->silu_mul(*gate_s_, *up_, *mlp_mid_, n_ffn_);
    if (!gemv_ok(dev_->gemv_acc(*L.ffn_down, 0, n_embd_, *mlp_mid_, *xb_), "ffn_down", layer, err)) return false;

    std::string ferr;
    if (dev_->failed(ferr)) { err = "attn layer " + std::to_string(layer) + ": " + ferr; return false; }
    return true;
}

bool Qwen35Forward::run_gdn(Qwen35Layer & L, int pos, int layer, std::string & err) {
    (void)pos;
    const int C = d_inner_ + 2 * n_group_ * d_state_;       // 8192
    const int q_dim = n_group_ * d_state_;                   // 2048
    const int qk_dim = 2 * q_dim;                            // 4096
    const int v_dim = n_v_heads_ * head_v_dim_;               // 4096

    dev_->rmsnorm(*xb_, *L.attn_norm, *xnb_, n_embd_, rms_eps_);
    if (!gemv_ok(dev_->gemv_all(*L.qkv, *xnb_, *gdn_qkv_), "qkv", layer, err)) return false;
    if (!gemv_ok(dev_->gemv_all(*L.gate, *xnb_, *gdn_z_), "gate", layer, err)) return false;
    if (!gemv_ok(dev_->gemv_all(*L.ssm_alpha, *xnb_, *gdn_alpha_), "ssm_alpha", layer, err)) return false;
    if (!gemv_ok(dev_->gemv_all(*L.ssm_beta, *xnb_, *gdn_beta_), "ssm_beta", layer, err)) return false;

    dev_->get(*gdn_qkv_, gdn_qkv_host_.data(), 0, size_t(gdn_qkv_host_.size()) * 4);
    dev_->get(*gdn_z_, gdn_z_host_.data(), 0, size_t(gdn_z_host_.size()) * 4);
    if (std::getenv("NW_QWEN35_DUMP_GDN")) {
        std::fprintf(stderr, "ZOUT");
        for (int c = 0; c < std::min(16, d_inner_); ++c) std::fprintf(stderr, " %.6f", gdn_z_host_[c]);
        std::fprintf(stderr, "\n");
    }
    std::vector<float> alpha(n_v_heads_), beta(n_v_heads_);
    dev_->get(*gdn_alpha_, alpha.data(), 0, size_t(alpha.size()) * 4);
    dev_->get(*gdn_beta_, beta.data(), 0, size_t(beta.size()) * 4);
    for (int h = 0; h < n_v_heads_; ++h) beta[h] = sigmoidf(beta[h]);
    if (std::getenv("NW_QWEN35_DUMP_GDN")) {
        std::fprintf(stderr, "SCALARS");
        for (int h = 0; h < 3; ++h)
            std::fprintf(stderr, " | a%d=%.6f b%d=%.6f dt=%.6f sa=%.6f", h, alpha[h], h, beta[h], L.ssm_dt[h], L.ssm_a[h]);
        std::fprintf(stderr, "\n");
    }

    // Depthwise causal conv over the last conv_k qkv vectors, then SiLU.
    std::fill(conv_in_host_.begin(), conv_in_host_.end(), 0.f);
    for (int k = 0; k < conv_k_ - 1; ++k) {
        std::memcpy(&conv_in_host_[size_t(k) * C], &L.gdn_conv[size_t(k) * C],
                    size_t(C) * 4);
    }
    std::memcpy(&conv_in_host_[size_t(conv_k_ - 1) * C], gdn_qkv_host_.data(),
                size_t(C) * 4);
    for (int c = 0; c < C; ++c) {
        float acc = 0.f;
        for (int k = 0; k < conv_k_; ++k) {
            acc += L.conv_weight_host[size_t(k) * C + c] * conv_in_host_[size_t(k) * C + c];
        }
        conv_out_host_[c] = siluf(acc);
    }
    if (std::getenv("NW_QWEN35_DUMP_GDN")) {
        std::fprintf(stderr, "CONVOUT");
        for (int c = 0; c < std::min(16, C); ++c) std::fprintf(stderr, " %.6f", conv_out_host_[c]);
        std::fprintf(stderr, "\n");
    }
    for (int k = 0; k < conv_k_ - 2; ++k) {
        std::memcpy(&L.gdn_conv[size_t(k) * C], &conv_in_host_[size_t(k + 1) * C],
                    size_t(C) * 4);
    }
    std::memcpy(&L.gdn_conv[size_t(conv_k_ - 2) * C], &conv_in_host_[size_t(conv_k_ - 1) * C],
                size_t(C) * 4);

    // q = qkv[0,q_dim), k = qkv[q_dim,qk_dim), v = qkv[qk_dim,C).
    float * qc = conv_out_host_.data();
    float * kc = conv_out_host_.data() + q_dim;
    float * vc = conv_out_host_.data() + qk_dim;
    for (int h = 0; h < n_group_; ++h) l2norm_128(qc + size_t(h) * d_state_, d_state_);
    for (int h = 0; h < n_group_; ++h) l2norm_128(kc + size_t(h) * d_state_, d_state_);
    if (std::getenv("NW_QWEN35_DUMP_GDN")) {
        std::fprintf(stderr, "QNORM");
        for (int c = 0; c < d_state_; ++c) std::fprintf(stderr, " %.6f", qc[c]);
        std::fprintf(stderr, "\n");
        std::fprintf(stderr, "KNORM");
        for (int c = 0; c < d_state_; ++c) std::fprintf(stderr, " %.6f", kc[c]);
        std::fprintf(stderr, "\n");
        std::fprintf(stderr, "VAL");
        for (int c = 0; c < head_v_dim_; ++c) std::fprintf(stderr, " %.6f", vc[c]);
        std::fprintf(stderr, "\n");
    }

    const float inv_sqrt_d = 1.f / std::sqrt(float(d_state_));
    for (int h = 0; h < n_v_heads_; ++h) {
        const int gdn_groups = std::getenv("NW_QWEN35_GDN_GROUPS") ? std::atoi(std::getenv("NW_QWEN35_GDN_GROUPS")) : 0;
        // 0 (default) = strided h%16, the layout ggml/Qwen3.5 uses for the v-head
        // -> kv-group map; 1 = blocked h*16/32. Blocked was a regression (gives
        // token 166248 "egner" instead of keeping 11751 in the top).
        const int kh = gdn_groups == 0 ? h % n_group_ : h * n_group_ / n_v_heads_;
        const float * qh = qc + size_t(kh) * d_state_;
        const float * khv = kc + size_t(kh) * d_state_;
        const float * vh = vc + size_t(h) * head_v_dim_;
        const float * zh = gdn_z_host_.data() + size_t(h) * head_v_dim_;
        float * S = &L.gdn_S[size_t(h) * d_state_ * d_state_];

        const float g = softplusf(alpha[size_t(h)] + L.ssm_dt[size_t(h)]) * L.ssm_a[size_t(h)];
        const float sg = std::exp(g);
        for (int i = 0; i < d_state_; ++i) {
            for (int j = 0; j < d_state_; ++j) S[size_t(i) * d_state_ + j] *= sg;
        }
        for (int j = 0; j < head_v_dim_; ++j) {
            float sum = 0.f;
            for (int i = 0; i < d_state_; ++i) sum += S[size_t(i) * d_state_ + j] * khv[i];
            delta_host_[j] = (vh[j] - sum) * beta[size_t(h)];
        }
        for (int i = 0; i < d_state_; ++i) {
            const float ki = khv[i];
            for (int j = 0; j < head_v_dim_; ++j) S[size_t(i) * d_state_ + j] += ki * delta_host_[j];
        }
        for (int j = 0; j < head_v_dim_; ++j) {
            float sum = 0.f;
            for (int i = 0; i < d_state_; ++i) sum += S[size_t(i) * d_state_ + j] * qh[i];
            outh_host_[j] = sum * inv_sqrt_d;
        }
        if (h == 0 && std::getenv("NW_QWEN35_DUMP_GDN")) {
            std::fprintf(stderr, "CFG n_group=%d n_v=%d head_v=%d d_state=%d d_inner=%d C=%d q_dim=%d\n",
                         n_group_, n_v_heads_, head_v_dim_, d_state_, d_inner_,
                         d_inner_ + 2 * n_group_ * d_state_, n_group_ * d_state_);
        }
        if (h == 0 && std::getenv("NW_QWEN35_DUMP_GDN")) {
            std::fprintf(stderr, "S h0 |");
            for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) std::fprintf(stderr, " %.6f", S[size_t(i) * d_state_ + j]);
            std::fprintf(stderr, "\n");
        }
        if (std::getenv("NW_QWEN35_DUMP_GDN")) {
            std::fprintf(stderr, "OUTH p%d h%d", pos, h);
            for (int j = 0; j < head_v_dim_; ++j) std::fprintf(stderr, " %.6f", outh_host_[j]);
            std::fprintf(stderr, "\n");
        }
        rmsnorm_host(outh_host_.data(), L.ssm_norm_host.data(), outh_host_.data(), head_v_dim_);
        if (h == 0 && std::getenv("NW_QWEN35_DUMP_GDN")) {
            std::fprintf(stderr, "N2 ");
            for (int j = 0; j < head_v_dim_; ++j) std::fprintf(stderr, "%.6f ", outh_host_[j]);
            std::fprintf(stderr, "\n");
            std::fprintf(stderr, "Z0 ");
            for (int j = 0; j < head_v_dim_; ++j) std::fprintf(stderr, "%.6f ", zh[j]);
            std::fprintf(stderr, "\n");
        }
        for (int j = 0; j < head_v_dim_; ++j) {
            gdn_out_host_[size_t(h) * head_v_dim_ + j] = outh_host_[j] * siluf(zh[j]);
        }
    }

    dev_->set(*gdn_out_dev_, gdn_out_host_.data(), 0, size_t(gdn_out_host_.size()) * 4);
    if (std::getenv("NW_QWEN35_DUMP_GDN")) {
        std::fprintf(stderr, "GDNOUT p%d", pos);
        for (int j = 0; j < d_inner_; ++j) std::fprintf(stderr, " %.6f", gdn_out_host_[j]);
        std::fprintf(stderr, "\n");
    }
    if (!gemv_ok(dev_->gemv_acc(*L.ssm_out, 0, n_embd_, *gdn_out_dev_, *xb_), "ssm_out", layer, err)) return false;

    // FFN.
    dev_->rmsnorm(*xb_, *L.ffn_norm, *xnb_, n_embd_, rms_eps_);
    if (!gemv_ok(dev_->gemv_all(*L.ffn_gate, *xnb_, *gate_s_), "ffn_gate", layer, err)) return false;
    if (!gemv_ok(dev_->gemv_all(*L.ffn_up, *xnb_, *up_), "ffn_up", layer, err)) return false;
    dev_->silu_mul(*gate_s_, *up_, *mlp_mid_, n_ffn_);
    if (!gemv_ok(dev_->gemv_acc(*L.ffn_down, 0, n_embd_, *mlp_mid_, *xb_), "ffn_down", layer, err)) return false;

    std::string ferr;
    if (dev_->failed(ferr)) { err = "gdn layer " + std::to_string(layer) + ": " + ferr; return false; }
    return true;
}

bool Qwen35Forward::run_range(const std::vector<int> & tokens, int start_pos,
                             std::vector<float> * logits, std::string & err) {
    if (start_pos != pos_) { err = "position mismatch"; return false; }
    if (start_pos < 0 || start_pos + int(tokens.size()) > max_pos_) {
        err = "sequence runs past max_pos"; return false;
    }
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int pos = start_pos + int(i);
        const int tok = tokens[i];
        if (tok < 0 || tok >= n_vocab_) { err = "token out of range"; return false; }
        const int embed_layout = std::getenv("NW_QWEN35_EMBED_LAYOUT")
            ? std::atoi(std::getenv("NW_QWEN35_EMBED_LAYOUT")) : 0;
        std::vector<float> e; e.resize(n_embd_);
        if (embed_layout == 0) {
            const uint8_t * row = token_embd_w_->native +
                size_t(tok) * qwen_row_bytes(token_embd_w_->type, token_embd_w_->K);
            for (int d = 0; d < n_embd_; ++d) e[size_t(d)] = dequant_element(row, d, token_embd_w_->type);
        } else {
            // GGUF stores token_embd as (n_embd, n_vocab) row-major: token tok
            // is the column tok, i.e. element (d, tok) of each n_embd row.
            for (int d = 0; d < n_embd_; ++d) {
                e[size_t(d)] = dequant_element(
                    token_embd_w_->native + size_t(d) * qwen_row_bytes(token_embd_w_->type, token_embd_w_->N),
                    tok, token_embd_w_->type);
            }
        }
        dev_->set(*xb_, e.data(), 0, size_t(n_embd_) * 4);
        if (std::getenv("NW_QWEN35_DUMP_EMB") && tok == 760) {
            std::printf("EMB");
            for (int d = 0; d < 16; ++d) std::printf(" %.6f", e[size_t(d)]);
            std::printf("\n");
        }

        for (int li = 0; li < int(layers_.size()); li++) {
            Qwen35Layer & L = layers_[size_t(li)];
            if (L.gdn) {
                if (!run_gdn(L, pos, li, err)) return false;
            } else {
                if (!run_attn(L, pos, li, err)) return false;
            }
            if (std::getenv("NW_QWEN35_DUMP_H")) {
                std::vector<float> hb(n_embd_);
                dev_->get(*xb_, hb.data(), 0, size_t(n_embd_) * 4);
                std::printf("H %d", int(&L - layers_.data()));
                for (int d = 0; d < 16; ++d) std::printf(" %.6f", hb[size_t(d)]);
                std::printf("\n");
            }
        }
        if (logits && i + 1 == tokens.size()) {
            dev_->rmsnorm(*xb_, *output_norm_, *xnb_, n_embd_, rms_eps_);
            if (!gemv_ok(dev_->gemv_all(tied_output_ ? *token_embd_w_ : *output_w_, *xnb_, *logits_b_), "lm_head", -1, err)) return false;
            logits->resize(size_t(n_vocab_));
            dev_->get(*logits_b_, logits->data(), 0, size_t(n_vocab_) * 4);
        }
    }
    pos_ = start_pos + int(tokens.size());
    return true;
}

void Qwen35Forward::reset() {
    for (auto & L : layers_) {
        std::fill(L.gdn_S.begin(), L.gdn_S.end(), 0.f);
        std::fill(L.gdn_conv.begin(), L.gdn_conv.end(), 0.f);
    }
    pos_ = 0;
}

} // namespace nw