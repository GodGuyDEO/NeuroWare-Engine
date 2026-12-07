// test_forward_block.cpp -- Forward-level block-tier test, model-free.
//
// Builds a tiny in-memory Gguf (llama arch, 2 layers, F32), then checks:
//   1. the block tier produces the same logits as the FIFO tier,
//   2. recompute_block(0) + re-feed reproduces the original per-position logits.
//
// Build: g++ -std=c++17 -O2 -I core core/engine.cpp core/forward.cpp \
//         core/test_forward_block.cpp -o /tmp/nw-test-forward-block -ldl
#include "forward.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace nw;

static double max_rel(const std::vector<float> & a, const std::vector<float> & b) {
    double mag = 0.0;
    for (float v : b) { mag = std::fmax(mag, std::fabs(double(v))); }
    if (mag == 0.0) { mag = 1.0; }
    double mx = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; i++) {
        mx = std::fmax(mx, std::fabs(double(a[i]) - double(b[i])) / mag);
    }
    return mx;
}

static uint32_t g_rng = 12345;
static float rnd() {
    g_rng = g_rng * 1664525u + 1013904223u;
    return float(int32_t(g_rng >> 8)) / 8388608.0f * 0.05f - 0.025f;
}

static void add_tensor(Gguf & g, const std::string & name, const std::vector<float> & data,
                       uint32_t d0, uint32_t d1, uint32_t nd = 2) {
    TensorInfo t;
    t.name = name;
    t.type = Type::F32;
    t.n_dims = nd;
    t.dims[0] = d0;
    if (nd >= 2) { t.dims[1] = d1; }
    t.offset = g.raw.size();
    t.nbytes = data.size() * sizeof(float);
    g.raw.insert(g.raw.end(), data.begin(), data.end());
    g.tensors.push_back(t);
}

static Gguf make_model(int n_layer, int n_embd, int n_head, int n_kv_head, int head_dim,
                       int n_ffn, int n_vocab) {
    Gguf g;
    g.arch = "llama";
    g.block_count = uint64_t(n_layer);
    const std::string a = "llama";
    g.u32_meta[a + ".embedding_length"] = uint32_t(n_embd);
    g.u32_meta[a + ".attention.head_count"] = uint32_t(n_head);
    g.u32_meta[a + ".attention.head_count_kv"] = uint32_t(n_kv_head);
    g.u32_meta[a + ".feed_forward_length"] = uint32_t(n_ffn);
    g.f32_meta[a + ".rope.freq_base"] = 10000.0f;
    g.f32_meta[a + ".attention.layer_norm_rms_epsilon"] = 1e-5f;

    std::vector<float> tok(size_t(n_embd) * n_vocab);
    for (auto & v : tok) { v = rnd(); }
    add_tensor(g, "token_embd.weight", tok, n_embd, n_vocab);
    add_tensor(g, "output_norm.weight", std::vector<float>(n_embd, 1.0f), n_embd, 0, 1);
    for (int i = 0; i < n_layer; i++) {
        const std::string p = "blk." + std::to_string(i) + ".";
        add_tensor(g, p + "attn_norm.weight", std::vector<float>(n_embd, 1.0f), n_embd, 0, 1);
        add_tensor(g, p + "ffn_norm.weight", std::vector<float>(n_embd, 1.0f), n_embd, 0, 1);
        std::vector<float> q(size_t(n_embd) * n_head * head_dim);
        std::vector<float> k(size_t(n_embd) * n_kv_head * head_dim);
        std::vector<float> v(size_t(n_embd) * n_kv_head * head_dim);
        std::vector<float> o(size_t(n_embd) * n_embd);
        std::vector<float> gate(size_t(n_embd) * n_ffn);
        std::vector<float> up(size_t(n_embd) * n_ffn);
        std::vector<float> down(size_t(n_ffn) * n_embd);
        for (auto & x : q) { x = rnd(); }
        for (auto & x : k) { x = rnd(); }
        for (auto & x : v) { x = rnd(); }
        for (auto & x : o) { x = rnd(); }
        for (auto & x : gate) { x = rnd(); }
        for (auto & x : up) { x = rnd(); }
        for (auto & x : down) { x = rnd(); }
        add_tensor(g, p + "attn_q.weight", q, n_embd, n_head * head_dim);
        add_tensor(g, p + "attn_k.weight", k, n_embd, n_kv_head * head_dim);
        add_tensor(g, p + "attn_v.weight", v, n_embd, n_kv_head * head_dim);
        add_tensor(g, p + "attn_output.weight", o, n_embd, n_embd);
        add_tensor(g, p + "ffn_gate.weight", gate, n_embd, n_ffn);
        add_tensor(g, p + "ffn_up.weight", up, n_embd, n_ffn);
        add_tensor(g, p + "ffn_down.weight", down, n_ffn, n_embd);
    }
    return g;
}

static bool run_case(const Gguf & g, int seq_len, int block_size, bool do_recompute) {
    auto dev = nw::make_cpu_device();
    unsetenv("NW_KV_BLOCKS");   // FIFO reference tier

    std::vector<int> tokens(seq_len);
    for (int i = 0; i < seq_len; i++) { tokens[i] = (i * 37 + 11) % 256; }

    nw::Forward fifo(*dev, g);
    std::string err;
    if (!fifo.load(128, err)) { fprintf(stderr, "fifo load: %s\n", err.c_str()); return false; }

    // Short sequences: compare the whole prefill in one shot.
    if (seq_len <= 32) {
        std::vector<float> lf, lb;
        if (!fifo.forward(tokens, lf, err)) { fprintf(stderr, "fifo prefill: %s\n", err.c_str()); return false; }
        setenv("NW_KV_BLOCKS", "1", 1);
        setenv("NW_KV_BLOCK", std::to_string(block_size).c_str(), 1);
        nw::Forward blk(*dev, g);
        if (!blk.load(128, err)) { fprintf(stderr, "block load: %s\n", err.c_str()); return false; }
        if (!blk.forward(tokens, lb, err)) { fprintf(stderr, "block prefill: %s\n", err.c_str()); return false; }
        const double worst = max_rel(lf, lb);
        printf("block vs fifo logits max_rel=%.4g (seq=%d, block=%d)\n", worst, seq_len, block_size);
        return worst <= 1e-4;
    }

    if (!do_recompute) {
        // Window == block: recompute_block would pin the only block and leave
        // no room to continue, so compare full prefills instead.
        std::vector<float> lf, lb;
        if (!fifo.forward(tokens, lf, err)) { fprintf(stderr, "fifo prefill: %s\n", err.c_str()); return false; }
        setenv("NW_KV_BLOCKS", "1", 1);
        setenv("NW_KV_BLOCK", std::to_string(block_size).c_str(), 1);
        nw::Forward blk(*dev, g);
        if (!blk.load(128, err)) { fprintf(stderr, "block load: %s\n", err.c_str()); return false; }
        if (!blk.forward(tokens, lb, err)) { fprintf(stderr, "block prefill: %s\n", err.c_str()); return false; }
        const double worst = max_rel(lf, lb);
        printf("block vs fifo logits max_rel=%.4g (seq=%d, block=%d)\n", worst, seq_len, block_size);
        return worst <= 1e-4;
    }

    const int pre = 32;
    std::vector<int> head(tokens.begin(), tokens.begin() + pre);
    std::vector<float> logits;
    if (!fifo.forward(head, logits, err)) { fprintf(stderr, "fifo prefill: %s\n", err.c_str()); return false; }
    std::vector<std::vector<float>> orig(seq_len);
    for (int i = pre; i < seq_len; i++) {
        if (!fifo.step(tokens[i], logits, err)) { fprintf(stderr, "fifo step: %s\n", err.c_str()); return false; }
        orig[i] = logits;
    }

    // Block tier: prefill the full sequence, rebuild block 0, re-feed from the
    // rebuilt block, compare from there.
    setenv("NW_KV_BLOCKS", "1", 1);
    setenv("NW_KV_BLOCK", std::to_string(block_size).c_str(), 1);
    nw::Forward blk(*dev, g);
    if (!blk.load(128, err)) { fprintf(stderr, "block load: %s\n", err.c_str()); return false; }
    if (!blk.forward(tokens, logits, err)) { fprintf(stderr, "block prefill: %s\n", err.c_str()); return false; }

    const int target_end = std::min(block_size, seq_len);
    if (!blk.recompute_block(0, err)) {
        fprintf(stderr, "recompute_block: %s\n", err.c_str());
        return false;
    }
    std::vector<std::vector<float>> re(seq_len);
    for (int i = target_end; i < seq_len; i++) {
        if (!blk.step(tokens[i], logits, err)) { fprintf(stderr, "block step: %s\n", err.c_str()); return false; }
        re[i] = logits;
    }
    double worst = 0.0;
    for (int i = std::max(pre, target_end); i < seq_len; i++) {
        worst = std::fmax(worst, max_rel(re[i], orig[i]));
    }
    printf("block vs fifo logits max_rel=%.4g (seq=%d, block=%d)\n", worst, seq_len, block_size);
    if (worst > 1e-4) { fprintf(stderr, "MISMATCH block tier diverges from FIFO\n"); return false; }
    return true;
}

// The explicit evict/prefetch path must restore the block's KV exactly.
// block_prefetch used to add the block to block_written but not block_valid,
// so a prefetched block was resident but not attended to.
static bool test_explicit_prefetch_valid(const Gguf & g) {
    const int bs = 16;
    const int prefix_blocks = 3;
    const int prefix = prefix_blocks * bs;
    std::vector<int> tokens(64);
    for (int i = 0; i < 64; i++) tokens[i] = (i * 37 + 11) % 256;
    std::vector<int> head(tokens.begin(), tokens.begin() + prefix);
    const int next = tokens[prefix];

    std::string err;
    auto dev = nw::make_cpu_device();
    nw::Forward fifo(*dev, g);
    if (!fifo.load(128, err)) { fprintf(stderr, "fifo load: %s\n", err.c_str()); return false; }
    std::vector<float> lf, lf2;
    if (!fifo.forward(head, lf, err)) { fprintf(stderr, "fifo prefill: %s\n", err.c_str()); return false; }
    if (!fifo.step(next, lf2, err)) { fprintf(stderr, "fifo step: %s\n", err.c_str()); return false; }

    setenv("NW_KV_BLOCKS", "1", 1);
    setenv("NW_KV_BLOCK", std::to_string(bs).c_str(), 1);
    setenv("NW_KV_WINDOW", "0", 1);

    for (int victim = 0; victim < prefix_blocks; victim++) {
        nw::Forward blk2(*dev, g);
        if (!blk2.load(128, err)) { fprintf(stderr, "block2 load: %s\n", err.c_str()); return false; }
        std::vector<float> lb, lb2;
        if (!blk2.forward(head, lb, err)) { fprintf(stderr, "block2 prefill: %s\n", err.c_str()); return false; }
        const int start = victim * bs;
        for (auto &L : blk2.layers) {
            if (!L.block_evict(start) || !L.block_prefetch(start)) {
                fprintf(stderr, "evict/prefetch block %d failed\n", victim);
                return false;
            }
        }
        if (!blk2.step(next, lb2, err)) { fprintf(stderr, "block2 step: %s\n", err.c_str()); return false; }
        const double worst = max_rel(lf2, lb2);
        printf("explicit evict/prefetch block %d: max_rel=%.4g\n", victim, worst);
        if (worst > 1e-4) {
            fprintf(stderr, "MISMATCH evict/prefetch block %d diverges from FIFO\n", victim);
            return false;
        }
    }
    return true;
}

int main() {
    const Gguf g = make_model(2, 64, 4, 2, 16, 128, 256);
    bool ok = test_explicit_prefetch_valid(g);
    ok = run_case(g, 100, 32, true) && ok;
    ok = run_case(g, 70, 16, true) && ok;

    // Sliding window: forces block eviction/prefetch and the block_valid
    // bookkeeping that the full-window path never exercises. The window must
    // be a whole number of blocks: the slab is block-granular.
    setenv("NW_KV_WINDOW", "64", 1);
    ok = run_case(g, 100, 32, true) && ok;
    ok = run_case(g, 70, 16, true) && ok;
    unsetenv("NW_KV_WINDOW");

    // Sweep sizes/blocks/windows, including boundary lengths and eviction
    // boundaries. Window must be a whole number of blocks (the slab is
    // block-granular); window 0 means full context.
    const int seqs[] = {1, 3, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127};
    const int blocks[] = {1, 2, 4, 7, 8, 16, 32, 64};
    for (int bs : blocks) {
        for (int w : {0, bs, 2 * bs, 3 * bs, 4 * bs, 8 * bs, 16 * bs}) {
            if (w != 0 && w > 128) continue;
            setenv("NW_KV_WINDOW", std::to_string(w).c_str(), 1);
            setenv("NW_KV_BLOCK", std::to_string(bs).c_str(), 1);
            for (int s : seqs) {
                if (!run_case(g, s, bs, w == 0 || w > bs)) {
                    printf("FAILED seq=%d block=%d win=%d\n", s, bs, w);
                    return 1;
                }
            }
        }
    }
    unsetenv("NW_KV_WINDOW");
    unsetenv("NW_KV_BLOCK");

    if (ok) { printf("FORWARD BLOCK OK\n"); return 0; }
    printf("FORWARD BLOCK FAIL\n");
    return 1;
}