// LFM3 regression: shortconv.conv.weight is stored [K][hidden] in the GGUF
// (ne0=K, ne1=hidden) and the loader must build a [hidden][K] host kernel.
// A transposed kernel produces a different argmax (278 instead of 4741 on the
// Q4_K_M Paris prompt), so the expected argmax guards the layout.
//
// Usage: test_lfm3 <model.gguf> [expected_argmax]
//   expected_argmax is a sentinel for a specific quantization; pass a different
//   value or omit it to skip the sentinel (the CPU/GL agreement still runs).
#include "forward.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int argmax(const std::vector<float> & v) {
    int bi = 0;
    for (size_t i = 1; i < v.size(); i++) { if (v[i] > v[size_t(bi)]) { bi = int(i); } }
    return bi;
}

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

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_lfm3 <model.gguf> [expected_argmax]\n"); return 2; }
    nw::Gguf g;
    std::string err;
    if (!g.load(argv[1], err)) { fprintf(stderr, "gguf load: %s\n", err.c_str()); return 2; }
    printf("model arch=%s layers=%llu\n", g.arch.c_str(), (unsigned long long)g.block_count);

    // The canonical LFM3 prompt used for the conv-layout sentinel.
    const std::vector<int> tokens = {124894, 597, 5205, 302, 3980, 355};

    auto cpu = nw::make_cpu_device();
    nw::Forward fcpu(*cpu, g);
    if (!fcpu.load(64, err)) { fprintf(stderr, "cpu forward load: %s\n", err.c_str()); return 2; }
    std::vector<float> lc;
    if (!fcpu.forward(tokens, lc, err)) { fprintf(stderr, "cpu forward: %s\n", err.c_str()); return 2; }
    const int ac = argmax(lc);
    printf("CPU  argmax=%d logit=%.4f\n", ac, double(lc[size_t(ac)]));

    auto gl = nw::make_gl_device(err);
    if (!gl) {
        printf("GL unavailable (%s); CPU-only result stands\n", err.c_str());
    } else {
        nw::Forward fgl(*gl, g);
        if (!fgl.load(64, err)) { fprintf(stderr, "gl forward load: %s\n", err.c_str()); return 2; }
        std::vector<float> lg;
        if (!fgl.forward(tokens, lg, err)) { fprintf(stderr, "gl forward: %s\n", err.c_str()); return 2; }
        const int ag = argmax(lg);
        const double rel = max_rel(lg, lc);
        printf("GL   argmax=%d logit=%.4f  (%s)\n", ag, double(lg[size_t(ag)]), gl->info().c_str());
        printf("device agreement: max_rel=%.4g  argmax %s\n", rel, (ac == ag) ? "MATCH" : "DIFFER");
        if (rel >= 2e-2 || ac != ag) { printf("FAIL lfm3 (device disagreement)\n"); return 1; }
    }

    const int expect = (argc > 2) ? atoi(argv[2]) : -1;
    if (expect >= 0 && ac != expect) {
        printf("FAIL lfm3: expected argmax %d, got %d (conv layout regression?)\n", expect, ac);
        return 1;
    }
    printf("PASS lfm3\n");
    return 0;
}