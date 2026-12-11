// Phase-1 forward device-agreement: run the same tokens through CpuDevice and
// GlDevice and compare the final logits. Validates that the GL path composes the
// ops into a correct forward. For model-level correctness, compare the logits
// against a reference implementation (token ids are passed as argv[2..]).
#include "forward.h"

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <vector>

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
static int argmax(const std::vector<float> & v) {
    int bi = 0;
    for (size_t i = 1; i < v.size(); i++) { if (v[i] > v[size_t(bi)]) { bi = int(i); } }
    return bi;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_forward <model.gguf>\n"); return 2; }
    nw::Gguf g;
    std::string err;
    if (!g.load(argv[1], err)) { fprintf(stderr, "gguf load: %s\n", err.c_str()); return 2; }
    printf("model arch=%s layers=%llu\n", g.arch.c_str(), (unsigned long long)g.block_count);

    std::vector<int> tokens;
    if (argc > 2) {
        for (int i = 2; i < argc; i++) tokens.push_back(atoi(argv[i]));
    } else {
        tokens = {400, 1200, 9000};
    }
    if (tokens.empty()) { fprintf(stderr, "no tokens\n"); return 2; }

    auto cpu = nw::make_cpu_device();
    nw::Forward fcpu(*cpu, g);
    if (!fcpu.load(64, err)) { fprintf(stderr, "cpu forward load: %s\n", err.c_str()); return 2; }
    printf("heads=%d kv_heads=%d head_dim=%d ffn=%d vocab=%d rope_base=%g qkv_bias=%d\n",
           fcpu.n_head, fcpu.n_kv_head, fcpu.head_dim, fcpu.n_ffn, fcpu.n_vocab,
           double(fcpu.rope_base), int(fcpu.qkv_bias));
    std::vector<float> lc;
    if (!fcpu.forward(tokens, lc, err)) { fprintf(stderr, "cpu forward: %s\n", err.c_str()); return 2; }
    const int ac = argmax(lc);
    printf("CPU forward OK  argmax=%d logit=%.4f\n", ac, double(lc[size_t(ac)]));

    auto gl = nw::make_gl_device(err);
    if (!gl) {
        printf("GL unavailable (%s); CPU-only result stands\n", err.c_str());
        return 0;
    }
    nw::Forward fgl(*gl, g);
    if (!fgl.load(64, err)) { fprintf(stderr, "gl forward load: %s\n", err.c_str()); return 2; }
    std::vector<float> lg;
    if (!fgl.forward(tokens, lg, err)) { fprintf(stderr, "gl forward: %s\n", err.c_str()); return 2; }
    const int ag = argmax(lg);
    const double rel = max_rel(lg, lc);
    printf("GL  forward OK  argmax=%d logit=%.4f  (%s)\n", ag, double(lg[size_t(ag)]), gl->info().c_str());
    // dump logits for oracle comparison
    if (FILE * f = fopen("~/.hermes/cache/scratch/oracle/nw_gl.bin", "wb")) {
        fwrite(lg.data(), sizeof(float), lg.size(), f); fclose(f);
    }
    if (FILE * f = fopen("~/.hermes/cache/scratch/oracle/nw_cpu.bin", "wb")) {
        fwrite(lc.data(), sizeof(float), lc.size(), f); fclose(f);
    }
    printf("device agreement: max_rel=%.4g  argmax %s\n", rel, (ac == ag) ? "MATCH" : "DIFFER");
    // NaN/inf must not pass as agreement: both devices can be NaN and still
    // report max_rel=0 / argmax MATCH.
    const bool finite = std::all_of(lc.begin(), lc.end(), [](float v){ return std::isfinite(v); })
                    && std::all_of(lg.begin(), lg.end(), [](float v){ return std::isfinite(v); });
    if (!finite) printf("NON-FINITE logits (NaN/inf) — refusing ALL OK\n");
    const bool ok = finite && (rel < 2e-2) && (ac == ag);
    printf("%s\n", ok ? "ALL OK" : "MISMATCH");
    return ok ? 0 : 1;
}
