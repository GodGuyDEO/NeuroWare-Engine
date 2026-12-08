// test_partial_recompute.cpp -- feasibility spike for partial recompute.
//
// Prefills system + target + hot, records the target's and probe's logits,
// then rebuilds the target block in place with recompute_block_keep_tail()
// while leaving the hot tail resident. The probe step uses the rebuilt target
// plus the untouched hot; its logits must match the full re-prefill. If they
// do, the hot tail can be kept and the assembly recompute becomes a target
// recompute.
//
// A second case evicts the target to the archive with the tail resident and
// prefetches it back, which is the path the RCE block manager takes when it
// reclaims a block inside the live window.
//
// Build: g++ -std=c++17 -O2 -I core core/engine.cpp core/forward.cpp \
//         core/test_partial_recompute.cpp -o /tmp/nw-test-partial -ldl

#include "forward.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace nw;

static double max_rel(const std::vector<float> & a, const std::vector<float> & b) {
    double mag = 0.0;
    for (float v : b) mag = std::fmax(mag, std::fabs(double(v)));
    if (mag == 0.0) mag = 1.0;
    double mx = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; i++)
        mx = std::fmax(mx, std::fabs(double(a[i]) - double(b[i])) / mag);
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
    if (nd >= 2) t.dims[1] = d1;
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
    for (auto & v : tok) v = rnd();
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
        for (auto & x : q) x = rnd();
        for (auto & x : k) x = rnd();
        for (auto & x : v) x = rnd();
        for (auto & x : o) x = rnd();
        for (auto & x : gate) x = rnd();
        for (auto & x : up) x = rnd();
        for (auto & x : down) x = rnd();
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

static const int kSys = 32, kTarget = 16, kHot = 32, kBlock = 16;
static const int kTargetStart = kSys;             // 32, one whole block
static const int kProbe = 123;

static std::vector<int> make_tokens(int n) {
    std::vector<int> tokens(n);
    for (int i = 0; i < n; i++) tokens[i] = (i * 37 + 11) % 256;
    return tokens;
}

static bool check(const char * what, double v) {
    if (v > 1e-4) { fprintf(stderr, "MISMATCH %s (%.4g)\n", what, v); return false; }
    return true;
}

// Case 1: target and hot both resident. Rebuild the target in place.
static bool run_case(const Gguf & g) {
    auto dev = nw::make_cpu_device();
    setenv("NW_KV_BLOCKS", "1", 1);
    setenv("NW_KV_BLOCK", "16", 1);
    setenv("NW_KV_WINDOW", "0", 1);  // full context: target and hot both resident

    const int n = kSys + kTarget + kHot;
    const auto tokens = make_tokens(n);
    const std::vector<int> head(tokens.begin(), tokens.begin() + kSys + kTarget);
    const std::vector<int> hot_tokens(tokens.begin() + kSys + kTarget, tokens.end());

    std::string err;
    std::vector<float> target_logits, hot_logits, probe_logits;
    nw::Forward a(*dev, g);
    if (!a.load(128, err)) { fprintf(stderr, "load A: %s\n", err.c_str()); return false; }
    if (!a.prefill(head, &target_logits, err)) { fprintf(stderr, "A head: %s\n", err.c_str()); return false; }
    if (!a.prefill(hot_tokens, &hot_logits, err)) { fprintf(stderr, "A hot: %s\n", err.c_str()); return false; }
    if (!a.step(kProbe, probe_logits, err)) { fprintf(stderr, "A probe: %s\n", err.c_str()); return false; }

    nw::Forward b(*dev, g);
    if (!b.load(128, err)) { fprintf(stderr, "load B: %s\n", err.c_str()); return false; }
    std::vector<float> target_logits2, hot_logits2, probe_logits2;
    if (!b.prefill(head, &target_logits2, err)) { fprintf(stderr, "B head: %s\n", err.c_str()); return false; }
    if (!b.prefill(hot_tokens, &hot_logits2, err)) { fprintf(stderr, "B hot: %s\n", err.c_str()); return false; }
    if (!b.recompute_block_keep_tail(kTargetStart, target_logits2, err)) {
        fprintf(stderr, "B partial: %s\n", err.c_str());
        return false;
    }
    if (b.position() != n) {
        fprintf(stderr, "MISMATCH position after keep-tail recompute: %d != %d\n", b.position(), n);
        return false;
    }
    if (!b.step(kProbe, probe_logits2, err)) { fprintf(stderr, "B probe: %s\n", err.c_str()); return false; }

    const double wt = max_rel(target_logits2, target_logits);
    const double wh = max_rel(hot_logits2, hot_logits);  // untouched hot, must be 0
    const double wp = max_rel(probe_logits2, probe_logits);
    printf("resident case: target max_rel=%.4g hot max_rel=%.4g probe max_rel=%.4g\n", wt, wh, wp);
    return check("rebuilt target", wt) && check("hot changed", wh) && check("probe after partial recompute", wp);
}

// Case 2: evict the target to the archive with the hot tail resident, prefetch
// it back, then rebuild it in place. The slab has room, so prefetch shifts the
// tail without evicting the context before the target.
static bool run_case_evicted(const Gguf & g) {
    auto dev = nw::make_cpu_device();
    setenv("NW_KV_BLOCKS", "1", 1);
    setenv("NW_KV_BLOCK", "16", 1);
    setenv("NW_KV_WINDOW", "0", 1);

    const int n = kSys + kTarget + kHot;
    const auto tokens = make_tokens(n);
    const std::vector<int> head(tokens.begin(), tokens.begin() + kSys + kTarget);
    const std::vector<int> hot_tokens(tokens.begin() + kSys + kTarget, tokens.end());

    std::string err;
    std::vector<float> target_logits, hot_logits, probe_logits;
    nw::Forward a(*dev, g);
    if (!a.load(128, err)) { fprintf(stderr, "load A: %s\n", err.c_str()); return false; }
    if (!a.prefill(head, &target_logits, err)) { fprintf(stderr, "A head: %s\n", err.c_str()); return false; }
    if (!a.prefill(hot_tokens, &hot_logits, err)) { fprintf(stderr, "A hot: %s\n", err.c_str()); return false; }
    if (!a.step(kProbe, probe_logits, err)) { fprintf(stderr, "A probe: %s\n", err.c_str()); return false; }

    nw::Forward b(*dev, g);
    if (!b.load(128, err)) { fprintf(stderr, "load B: %s\n", err.c_str()); return false; }
    std::vector<float> target_logits2, hot_logits2, probe_logits2;
    if (!b.prefill(head, &target_logits2, err)) { fprintf(stderr, "B head: %s\n", err.c_str()); return false; }
    if (!b.prefill(hot_tokens, &hot_logits2, err)) { fprintf(stderr, "B hot: %s\n", err.c_str()); return false; }

    // Evict the target on every layer, leaving the hot tail resident.
    for (auto & L : b.layers) {
        if (!L.block_evict(kTargetStart)) { fprintf(stderr, "evict target failed\n"); return false; }
        if (!L.block_archived_at(kTargetStart)) { fprintf(stderr, "target not archived after evict\n"); return false; }
    }
    if (!b.layers[0].block_resident_at(kSys + kTarget)) {
        fprintf(stderr, "hot tail not resident before prefetch\n");
        return false;
    }

    // Prefetch the target back. With room in the slab this shifts the tail
    // right without evicting the context before the target.
    for (auto & L : b.layers) {
        if (!L.block_prefetch(kTargetStart)) { fprintf(stderr, "prefetch target failed\n"); return false; }
        if (!L.block_resident_at(kTargetStart)) { fprintf(stderr, "target not resident after prefetch\n"); return false; }
    }
    if (!b.recompute_block_keep_tail(kTargetStart, target_logits2, err)) {
        fprintf(stderr, "B partial evicted: %s\n", err.c_str());
        return false;
    }
    if (b.position() != n) {
        fprintf(stderr, "MISMATCH position after evicted keep-tail recompute: %d != %d\n", b.position(), n);
        return false;
    }
    if (!b.step(kProbe, probe_logits2, err)) { fprintf(stderr, "B probe evicted: %s\n", err.c_str()); return false; }

    const double wt = max_rel(target_logits2, target_logits);
    const double wh = max_rel(hot_logits2, hot_logits);
    const double wp = max_rel(probe_logits2, probe_logits);
    printf("evicted case: target max_rel=%.4g hot max_rel=%.4g probe max_rel=%.4g\n", wt, wh, wp);
    return check("rebuilt evicted target", wt) && check("hot changed (evicted)", wh) && check("probe after evicted partial recompute", wp);
}

int main() {
    const Gguf g = make_model(2, 64, 4, 2, 16, 128, 256);
    if (!run_case(g)) { printf("PARTIAL RECOMPUTE FAIL (resident)\n"); return 1; }
    if (!run_case_evicted(g)) { printf("PARTIAL RECOMPUTE FAIL (evicted)\n"); return 1; }
    printf("PARTIAL RECOMPUTE OK\n");
    return 0;
}