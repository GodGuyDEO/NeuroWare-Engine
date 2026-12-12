// NeuroWare engine core — the part that is ours.
// See engine.h for the GGUF/Device types and docs/engine-status.md for the handoff.
#pragma once

#include "engine.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace nw {

// KV tier v1: a resident slab (k_slab/v_slab) plus a host archive (host_k/host_v).
// The reclaimer evicts the oldest slot to the host archive and shifts the window
// left; the write path is a single device copy per tensor, so nothing round-trips
// through the host except the evicted slot. `head_dim` is never stored here -- it
// is computed once in Forward::load as n_embd/n_head and overridden from the Q
// tensor, so the tier uses the per-layer kv_dim (n_kv_head * head_dim).
// A block-structured KV block: a token range and where its K/V currently lives.
// slab_offset >= 0 means the block's K/V is resident in the layer slab at that
// token offset; host_offset >= 0 means it is archived in the host buffers at
// that token offset. block_written is the allocated resident prefix;
// block_valid is the written prefix and is what attention reads.
struct KVTBlock {
    int start = 0;
    int end = 0;
    int tokens = 0;
    int slab_offset = 0;
    int host_offset = -1;   // -1 = resident
    bool pinned = false;
    bool resident() const { return host_offset < 0; }
};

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
    // --- LFM3 hybrid: shortconv blocks + gated attention blocks ---
    int layer_type = 0;          // 0 shortconv, 1 full attention, 2 sliding attention
    float rope_theta = 0.0f;     // per-layer RoPE theta (full vs sliding)
    int rope_dim = 0;            // per-layer rope length (partial for full attention)
    std::unique_ptr<DeviceBuffer> post_attn_norm, post_ffn_norm;  // sandwich norms
    std::unique_ptr<WeightMatrix> conv_in_proj, conv_out_proj, attn_gate;
    std::vector<float> conv_host;   // dequantized shortconv kernel, tensor layout
    std::vector<float> conv_state;  // (conv_k-1)*hidden, per-channel time
    int conv_k = 0;
    int conv_layout = 0;            // 0: [hidden][K], 1: [K][hidden]
    void conv_reset() { std::fill(conv_state.begin(), conv_state.end(), 0.0f); }
    bool moe = false;                                  // routed experts present
    int resident_tokens = 0;           // window size in positions; 0 = full ctx
    int base = 0;                      // oldest position in the slab (FIFO mode)
    int slot_used = 0;                 // valid slots in the slab (FIFO mode)
    int host_off = 0;                  // next slot in the host archive (FIFO mode)
    int evictions = 0;                 // reclaimer work counter
    int kv_dim = 0;                    // n_kv_head * head_dim
    std::unique_ptr<DeviceBuffer> k_slab, v_slab;   // resident window (position-major)
    std::unique_ptr<DeviceBuffer> host_k, host_v;
    Device *dev = nullptr;    // engine device (set by Forward::load)

    // --- block tier (block-structured KV) ---
    // The resident slab stays packed and in logical order: the valid tokens are
    // [0, block_written). Blocks are allocated at the tail, evicted to the host
    // archive, prefetched back, and shifted by block granularity to keep the
    // slab contiguous. The current block being written is the last in the order;
    // its unwritten future sits beyond block_written and is not attended to.
    bool block_mode = false;
    int block_size = 64;
    int block_written = 0;          // allocated tokens in the resident slab prefix
    int block_valid = 0;            // written tokens resident: the true attention length
    int current_block_start = -1;   // open/last block start
    int write_offset = 0;           // current block's slab offset
    int write_pos = 0;              // position within the current block
    int block_evicts = 0, block_prefetches = 0, block_pins = 0, block_recomputes = 0;
    std::map<int, KVTBlock> block_map;    // block start -> block (resident or archived)
    std::set<int> block_order;            // resident blocks in logical order
    std::unique_ptr<DeviceBuffer> shift_k, shift_v;  // scratch for block shifts

    // kvt_valid() -- number of positions held in the resident slab.
    int kvt_valid() const { return block_mode ? block_valid : slot_used; }
    // kvt_reset() -- forget the cache and reset the tier state.
    void kvt_reset() {
        base = 0;
        slot_used = 0;
        host_off = 0;
        evictions = 0;
        block_written = 0;
        block_valid = 0;
        current_block_start = -1;
        write_offset = 0;
        write_pos = 0;
        block_evicts = block_prefetches = block_pins = block_recomputes = 0;
        block_map.clear();
        block_order.clear();
        if (k_slab) std::fill(k_slab->host.begin(), k_slab->host.end(), 0);
        if (v_slab) std::fill(v_slab->host.begin(), v_slab->host.end(), 0);
        if (host_k) std::fill(host_k->host.begin(), host_k->host.end(), 0);
        if (host_v) std::fill(host_v->host.begin(), host_v->host.end(), 0);
    }
    // kvt_advance(k, v) -- append `pos` to the slab at slot `slot_used`
    // (slot_used == pos - base). If the window is full, reclaim the oldest slot
    // (evict to the host archive, shift the window left) before writing.
    void kvt_advance(const DeviceBuffer & k, const DeviceBuffer & v) {
        if (block_mode) {
            const size_t doff = size_t(write_offset + write_pos) * size_t(kv_dim) * 4;
            dev->copy(*k_slab, doff, k, 0, size_t(kv_dim) * 4);
            dev->copy(*v_slab, doff, v, 0, size_t(kv_dim) * 4);
            ++write_pos;
            ++block_valid;
            return;
        }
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
        // Shift the live window left by one so the slab prefix [0, slot_used)
        // stays the contiguous run the attention kernels read. Without it the
        // oldest slot is archived but the rest stay put, and the window becomes
        // a mix of old and new positions (real models degenerate).
        if (slot_used > 1) {
            const size_t len = size_t(slot_used - 1) * kv_b;
            dev->copy(*shift_k, 0, *k_slab, kv_b, len);
            dev->copy(*shift_v, 0, *v_slab, kv_b, len);
            dev->copy(*k_slab, 0, *shift_k, 0, len);
            dev->copy(*v_slab, 0, *shift_v, 0, len);
        }
        host_off++;
        base++;
        slot_used--;
        evictions++;
    }

    // --- block tier operations -------------------------------------------------
    // Shift every resident block with slab_offset >= at_offset by delta tokens,
    // using shift_k/shift_v as a non-overlapping scratch (the device copy is a
    // plain memcpy on CPU and a buffer copy on GL; neither is a memmove).
    // Offsets move; block_written/block_valid are the caller's business.
    void shift_blocks_after(int at_offset, int delta) {
        if (delta == 0) return;
        int first = -1, last_end = 0;
        for (const auto & kv : block_map) {
            const KVTBlock & b = kv.second;
            if (!b.resident()) continue;
            if (b.slab_offset >= at_offset) {
                if (first < 0) first = b.slab_offset;
                last_end = std::max(last_end, b.slab_offset + b.tokens);
            }
        }
        if (first < 0) return;
        const size_t kv_b = size_t(kv_dim) * 4;
        const size_t len = size_t(last_end - first) * kv_b;
        dev->copy(*shift_k, 0, *k_slab, size_t(first) * kv_b, len);
        dev->copy(*shift_v, 0, *v_slab, size_t(first) * kv_b, len);
        dev->copy(*k_slab, size_t(first + delta) * kv_b, *shift_k, 0, len);
        dev->copy(*v_slab, size_t(first + delta) * kv_b, *shift_v, 0, len);
        for (auto & kv : block_map) {
            KVTBlock & b = kv.second;
            if (b.resident() && b.slab_offset >= at_offset) b.slab_offset += delta;
        }
        if (current_block_start >= 0) {
            auto it = block_map.find(current_block_start);
            if (it != block_map.end() && it->second.resident() && it->second.slab_offset >= at_offset) {
                write_offset = it->second.slab_offset;
            }
        }
    }

    // Begin a block of `tokens` positions starting at `start`. Allocates at the
    // tail, evicting the oldest non-pinned block(s) if the window is full, or
    // prefetches the block if it is already archived. Returns the slab offset.
    int block_begin(int start, int tokens) {
        if (!block_mode) return -1;
        auto it = block_map.find(start);
        if (it != block_map.end()) {
            KVTBlock & b = it->second;
            if (b.host_offset >= 0 && !block_prefetch(start)) return -1;
            current_block_start = start;
            write_offset = b.slab_offset;
            write_pos = 0;
            return write_offset;
        }
        while (block_written + tokens > resident_tokens) {
            int victim = -1;
            for (int s : block_order) {
                auto & ob = block_map[s];
                if (!ob.pinned) { victim = s; break; }
            }
            if (victim < 0) return -1;
            if (!block_evict(victim)) return -1;
        }
        KVTBlock b;
        b.start = start;
        b.end = start + tokens;
        b.tokens = tokens;
        b.slab_offset = block_written;
        b.host_offset = -1;
        block_map[start] = b;
        block_order.insert(start);
        block_written += tokens;
        current_block_start = start;
        write_offset = b.slab_offset;
        write_pos = 0;
        return write_offset;
    }

    void block_end() {
        current_block_start = -1;
        write_offset = 0;
        write_pos = 0;
    }

    // Evict a resident block to the host archive. Refuses the open current
    // block (its unwritten future would be discarded); a fully written current
    // block may be evicted. Returns false if not resident.
    bool block_evict(int start) {
        auto it = block_map.find(start);
        if (it == block_map.end() || it->second.host_offset >= 0) return false;
        KVTBlock & b = it->second;
        if (current_block_start == start && write_pos < b.tokens) return false;
        const int old_off = b.slab_offset;
        const size_t kv_b = size_t(kv_dim) * 4;
        const size_t src = size_t(old_off) * kv_b;
        const size_t dst = size_t(host_off) * kv_b;
        dev->copy(*host_k, dst, *k_slab, src, size_t(b.tokens) * kv_b);
        dev->copy(*host_v, dst, *v_slab, src, size_t(b.tokens) * kv_b);
        b.host_offset = int(host_off);
        host_off += b.tokens;
        b.slab_offset = -1;
        block_order.erase(start);
        block_valid -= b.tokens;
        block_written -= b.tokens;
        shift_blocks_after(old_off + b.tokens, -b.tokens);
        block_evicts++;
        return true;
    }

    // Move an archived block back into the slab at its logical position,
    // shifting the blocks after it right. Evicts the oldest non-pinned block(s)
    // if the window is full. Returns false if the block is unknown or all
    // resident blocks are pinned and there is no room.
    bool block_prefetch(int start) {
        auto it = block_map.find(start);
        if (it == block_map.end()) return false;
        KVTBlock & b = it->second;
        if (b.host_offset < 0) return true;
        while (block_written + b.tokens > resident_tokens) {
            int victim = -1;
            for (int s : block_order) {
                auto & ob = block_map[s];
                if (!ob.pinned) { victim = s; break; }
            }
            if (victim < 0) return false;
            if (!block_evict(victim)) return false;
        }
        int at = 0;
        for (int s : block_order) {
            if (s < start) at += block_map[s].tokens;
            else break;
        }
        shift_blocks_after(at, b.tokens);
        const size_t kv_b = size_t(kv_dim) * 4;
        dev->copy(*k_slab, size_t(at) * kv_b, *host_k, size_t(b.host_offset) * kv_b, size_t(b.tokens) * kv_b);
        dev->copy(*v_slab, size_t(at) * kv_b, *host_v, size_t(b.host_offset) * kv_b, size_t(b.tokens) * kv_b);
        b.slab_offset = at;
        b.host_offset = -1;
        block_order.insert(start);
        block_written += b.tokens;
        block_valid += b.tokens;   // the block is resident and its KV is attended
        block_prefetches++;
        return true;
    }

    void block_pin(int start) {
        auto it = block_map.find(start);
        if (it != block_map.end() && !it->second.pinned) { it->second.pinned = true; block_pins++; }
    }
    void block_unpin(int start) {
        auto it = block_map.find(start);
        if (it != block_map.end() && it->second.pinned) it->second.pinned = false;
    }

    int block_resident() const { return int(block_order.size()); }
    int block_archived() const { return int(block_map.size()) - int(block_order.size()); }
    int block_evict_count() const { return block_evicts; }
    int block_prefetch_count() const { return block_prefetches; }
    int block_pin_count() const { return block_pins; }
    const std::set<int> & resident_order() const { return block_order; }
    // Per-block queries for an external manager (the RCE KV adapter). The
    // layers are kept in lockstep, so any layer answers; layer 0 is used.
    bool block_resident_at(int start) const {
        auto it = block_map.find(start);
        return it != block_map.end() && it->second.resident();
    }
    bool block_archived_at(int start) const {
        auto it = block_map.find(start);
        return it != block_map.end() && !it->second.resident();
    }
    int block_tokens_at(int start) const {
        auto it = block_map.find(start);
        return it != block_map.end() ? it->second.tokens : 0;
    }
    std::vector<int> block_starts() const {
        std::vector<int> v;
        v.reserve(block_map.size());
        for (const auto & kv : block_map) v.push_back(kv.first);
        return v;
    }
    long long block_archive_bytes() const { return static_cast<long long>(host_off) * static_cast<long long>(kv_dim) * 4; }
    long long block_resident_bytes() const { return static_cast<long long>(block_written) * static_cast<long long>(kv_dim) * 4; }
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
    bool lfm3 = false;                       // hybrid shortconv/gated-attention arch
    std::unique_ptr<DeviceBuffer> embedding_norm;
    float rope_base_swa = 0.0f;              // sliding-window rope theta
    bool has_shared_expert_ = true;
    struct Scratch {
        std::unique_ptr<DeviceBuffer> xb, xnb, qb, kb, vb, attn_out;
        std::unique_ptr<DeviceBuffer> gate, up, gate_s, mlp_mid, down, moe_out;
        std::unique_ptr<DeviceBuffer> smh_b, pmh_b, logits_b;
        std::unique_ptr<DeviceBuffer> sub_norm, gate_vec, cx, cy;  // LFM3 scratch
        bool ok() const {
            return xb && xnb && qb && kb && vb && attn_out &&
                   gate && up && gate_s && mlp_mid && down && moe_out &&
                   smh_b && pmh_b && logits_b;
        }
    } scr;
    std::vector<Layer> layers;
    // Multi-GPU pipeline: the primary device is `dev`/scratch `scr` (index 0);
    // extras in extra_devs_ (index 1..) each carry their own scratch. layer_dev_
    // maps each layer to a device index; the run routes each layer to its device
    // and hands the hidden state between devices at shard boundaries.
    std::vector<std::unique_ptr<Device>> extra_devs_;
    std::vector<int> layer_dev_;              // per-layer device index (0 = primary)
    std::vector<std::unique_ptr<Scratch>> extra_scr_;
    bool pipeline_ = false;
    Device* layer_device(int li) const {
        const int g = layer_dev_.empty() ? 0 : layer_dev_[size_t(li)];
        return g == 0 ? const_cast<Device*>(&dev) : extra_devs_[size_t(g - 1)].get();
    }
    Scratch& layer_scratch(int li) {
        const int g = layer_dev_.empty() ? 0 : layer_dev_[size_t(li)];
        return g == 0 ? scr : *extra_scr_[size_t(g - 1)];
    }
    Forward(Device & d, const Gguf & g) : dev(d), gguf(g) {}
    void setup_pipeline(std::vector<std::unique_ptr<Device>> extras, const std::vector<int>& layer_dev);
    bool load(int max_pos, std::string & err);
    bool forward(const std::vector<int> & tokens, std::vector<float> & logits, std::string & err);
    bool prefill(const std::vector<int> & prompt, std::vector<float> * logits, std::string & err);
    bool step(int token, std::vector<float> & logits, std::string & err);
    bool prefill_argmax(const std::vector<int> & prompt, int & next, std::string & err);
    bool step_argmax(int token, int & next, std::string & err);
    void reset();
    // Rebuild the KV tier from the token history up to the block starting at
    // `start` (the block becomes the newest, resident block and is pinned).
    // The tokens after the block are not re-run; the caller re-feeds them.
    bool recompute_block(int start, std::string & err);
    // Partial recompute: rebuild the block at `start` in place while keeping
    // the tail after it resident. The block's context before `start` must
    // already be resident; the tail is not re-run. The caller (the RCE manager)
    // uses this to recompute a recalled target without re-prefilling the hot.
    bool recompute_block_keep_tail(int start, std::vector<float> & logits, std::string & err);
    int position() const { return next_pos_; }
private:
    bool moe_block(const Layer & L, const DeviceBuffer & xnb, DeviceBuffer & out,
                   DeviceBuffer & router, DeviceBuffer & gate, DeviceBuffer & up,
                   DeviceBuffer & gate_s, DeviceBuffer & mid, DeviceBuffer & down,
                   int li, std::string & err);
    std::vector<float> moe_lg_, moe_acc_, moe_tmp_, moe_xs_, moe_ws_, moe_gs_, moe_us_;
    std::unique_ptr<DeviceBuffer> moe_gb_, moe_ub_, moe_db_, moe_acc_tmp_;
    bool run_range(const std::vector<int> & tokens, int start_pos,
                   std::vector<float> * logits, std::string & err, bool record = true,
                   int* argmax_token = nullptr);
    bool load_lfm3(int max_pos, std::string & err);
    bool run_range_lfm3(const std::vector<int> & tokens, int start_pos,
                        std::vector<float> * logits, std::string & err, bool record);
    int next_pos_ = 0;
    bool block_mode_ = false;
    int block_size_ = 64;
    std::vector<int> tokens_;
    void qk_norm(DeviceBuffer & b, const DeviceBuffer & w, int heads, int dim, float eps);
};

}  // namespace nw
