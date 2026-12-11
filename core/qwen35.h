// Qwen3.5 hybrid (GDN + gated attention) forward reference.
//
// This is a standalone, CPU-first reference forward for the Qwen3.5 GGUF arch.
// It mirrors llama.cpp's qwen35 block layout: 24 gated-delta-net (GDN) blocks
// and 8 full-attention blocks for the 9B/4B models, with fused q+gate in the
// attention Q projection and a depthwise conv + gated-delta recurrence in the
// GDN blocks. It uses the engine's Device/WeightMatrix primitives so the same
// math can be ported into Forward later, but it does not use the KV block tier
// yet (a plain per-layer KV slab).
#pragma once

#include "engine.h"

#include <memory>
#include <string>
#include <vector>

namespace nw {

struct Qwen35Layer {
    bool gdn = false;

    // norms (device)
    std::unique_ptr<DeviceBuffer> attn_norm;
    std::unique_ptr<DeviceBuffer> ffn_norm;

    // attention block
    std::unique_ptr<WeightMatrix> attn_qg;      // (n_embd, 2*head_dim*n_head), q+gate
    std::unique_ptr<WeightMatrix> attn_k;
    std::unique_ptr<WeightMatrix> attn_v;
    std::unique_ptr<WeightMatrix> attn_output;
    std::unique_ptr<DeviceBuffer> q_norm;
    std::unique_ptr<DeviceBuffer> k_norm;
    std::unique_ptr<WeightMatrix> ffn_gate;
    std::unique_ptr<WeightMatrix> ffn_up;
    std::unique_ptr<WeightMatrix> ffn_down;

    // GDN block
    std::unique_ptr<WeightMatrix> qkv;          // (n_embd, 8192) q,k,v
    std::unique_ptr<WeightMatrix> gate;         // (n_embd, 4096) z
    std::unique_ptr<WeightMatrix> ssm_alpha;    // (n_embd, n_v_heads)
    std::unique_ptr<WeightMatrix> ssm_beta;     // (n_embd, n_v_heads)
    std::unique_ptr<WeightMatrix> ssm_out;      // (d_inner, n_embd)
    std::unique_ptr<DeviceBuffer> ssm_norm;     // (head_v_dim)
    std::vector<float> ssm_a;                  // (n_v_heads)
    std::vector<float> ssm_dt;                 // (n_v_heads)
    std::vector<float> ssm_norm_host;          // (head_v_dim)
    std::vector<float> conv_weight_host;       // (conv_k, conv_channels)

    // per-sequence recurrent state (single stream)
    std::vector<float> gdn_S;                  // [d_state,d_state,n_v_heads], S[k,v,h]
    std::vector<float> gdn_conv;               // [(conv_k-1)*d_inner], last qkv, oldest first

    // attention KV slabs (position-major, k then v)
    std::unique_ptr<DeviceBuffer> k_slab;
    std::unique_ptr<DeviceBuffer> v_slab;
};

class Qwen35Forward {
public:
    bool load(const Gguf & gguf, Device & dev, int max_pos, std::string & err);
    bool run_range(const std::vector<int> & tokens, int start_pos,
                   std::vector<float> * logits, std::string & err);
    int position() const { return pos_; }
    void reset();

private:
    bool load_w(const std::string & name, std::unique_ptr<WeightMatrix> & out, std::string & err);
    bool load_vec(const std::string & name, std::unique_ptr<DeviceBuffer> & out, std::string & err);
    bool load_vec_host(const std::string & name, std::vector<float> & out, std::string & err);

    bool run_attn(const Qwen35Layer & L, int pos, int layer, std::string & err);
    bool run_gdn(Qwen35Layer & L, int pos, int layer, std::string & err);

    const Gguf * gguf_ = nullptr;
    Device * dev_ = nullptr;
    int max_pos_ = 0;
    int n_embd_ = 0, n_head_ = 0, n_kv_head_ = 0, n_ffn_ = 0, n_layer_ = 0;
    int head_dim_ = 0;      // 256
    int kv_dim_ = 0;        // n_kv_head * head_dim
    int rope_n_rot_ = 0;    // 64
    float rope_base_ = 0.f, rms_eps_ = 0.f;
    int n_v_heads_ = 0;     // 32
    int n_group_ = 0;       // 16
    int d_state_ = 0;       // 128
    int d_inner_ = 0;       // 4096
    int head_v_dim_ = 0;    // 128
    int conv_k_ = 0;        // 4
    int n_vocab_ = 0;

    std::vector<Qwen35Layer> layers_;
    std::unique_ptr<WeightMatrix> token_embd_w_;
    std::unique_ptr<WeightMatrix> output_w_;
    std::unique_ptr<DeviceBuffer> output_norm_;
    bool tied_output_ = true;

    // scratch (reused across tokens/layers)
    std::unique_ptr<DeviceBuffer> xb_, xnb_;
    std::unique_ptr<DeviceBuffer> qg_, qb_, gb_, kb_, vb_, attn_out_;
    std::unique_ptr<DeviceBuffer> gate_s_, up_, mlp_mid_, down_;
    std::unique_ptr<DeviceBuffer> logits_b_;
    std::unique_ptr<DeviceBuffer> smh_, pmh_;
    std::unique_ptr<DeviceBuffer> gdn_qkv_, gdn_z_, gdn_alpha_, gdn_beta_, gdn_out_dev_;
    std::vector<float> qg_host_, qb_host_, gb_host_, kb_host_, vb_host_;
    std::vector<float> gdn_out_host_, gdn_qkv_host_, gdn_z_host_;
    std::vector<float> attn_out_host_;
    std::vector<float> conv_in_host_, conv_out_host_;
    std::vector<float> delta_host_, outh_host_;

    int pos_ = 0;
};

} // namespace nw