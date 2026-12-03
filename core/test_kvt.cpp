// test_kvt.cpp -- exercise the KV tier v1 reclaimer end-to-end: run a context
// longer than the resident window, then print the tier state (resident window,
// evicted slots, host archive) so the mechanism can be measured rather than
// assumed. Build: g++ -std=c++17 -O2 -I core core/engine.cpp core/forward.cpp
// core/test_kvt.cpp -o /tmp/nw-test-kvt -ldl
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <numeric>
#include <vector>
#include "forward.h"

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_kvt <model.gguf> [window]\n"); return 2; }
    if (argc >= 3) { setenv("NW_KV_WINDOW", argv[2], 1); } else { setenv("NW_KV_WINDOW", "64", 1); }
    nw::Gguf g;
    std::string err;
    if (!g.load(argv[1], err)) { fprintf(stderr, "gguf: %s\n", err.c_str()); return 2; }
    auto gl = nw::make_gl_device(err);
    if (!gl) { fprintf(stderr, "no GL device: %s\n", err.c_str()); return 2; }
    nw::Forward f(*gl, g);
    const int max_pos = 500;
    std::vector<int> tokens(max_pos);
    std::iota(tokens.begin(), tokens.end(), 0);
    std::vector<float> logits;
    if (!f.load(max_pos, err)) {
        fprintf(stderr, "load: %s\n", err.c_str()); return 2;
    }
    if (!f.forward(tokens, logits, err)) {
        fprintf(stderr, "forward: %s\n", err.c_str()); return 2;
    }
    const auto & L = f.layers[0];
    const size_t kv_b = size_t(L.kv_dim) * 4;
    printf("arch=%s layers=%llu\n", g.arch.c_str(), (unsigned long long)g.block_count);
    printf("resident_tokens=%d  slot_used=%d  base=%d  host_off=%d  evictions=%d  kv_dim=%d\n",
           L.resident_tokens, L.kvt_valid(), L.base, L.host_off, L.evictions, L.kv_dim);
    printf("slab_b=%.2f MiB  host_archive_b=%.2f MiB\n",
           (double)(size_t(L.resident_tokens) * kv_b) / 1048576.0,
           (double)(size_t(L.host_off) * kv_b) / 1048576.0);
    // the host archive must hold every evicted slot in position order.
    if (size_t(L.host_off) != size_t(L.evictions)) {
        fprintf(stderr, "MISMATCH host_off=%zu evictions=%d\n", L.host_off, L.evictions);
        return 1;
    }
    // window must stay full and contiguous.
    const long want = std::min((long)max_pos, (long)L.resident_tokens);
    if (L.kvt_valid() != want) {
        fprintf(stderr, "window size wrong: slot_used=%d want=%ld\n", L.kvt_valid(), want);
        return 1;
    }
    if (L.host_off < L.resident_tokens) {
        fprintf(stderr, "NO EVICTION: window %d <= resident_tokens %d (reclaimer never ran)\n",
                L.kvt_valid(), L.resident_tokens);
        return 1;
    }
    printf("KVT OK: window=%d positions, %d evicted to host archive (%.2f MiB)\n",
           L.kvt_valid(), L.evictions, (double)(L.host_off * kv_b) / 1048576.0);
    return 0;
}
