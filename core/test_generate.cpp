// Greedy decode: batch (re-run the whole prefix every step) vs incremental
// (prefill once, then one token per step). The bar is not just speed - the two
// paths must produce IDENTICAL tokens, because they are supposed to be the same
// math with less re-work.
#include "forward.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int argmax(const std::vector<float> & v) {
    int bi = 0;
    for (size_t i = 1; i < v.size(); i++) { if (v[i] > v[size_t(bi)]) { bi = int(i); } }
    return bi;
}

static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static std::vector<int> gen_batch(nw::Forward & f, const std::vector<int> & prompt,
                                  int n, double & sec, std::string & err) {
    std::vector<int> seq = prompt, out;
    const double t0 = now_s();
    for (int s = 0; s < n; s++) {
        std::vector<float> logits;
        if (!f.forward(seq, logits, err)) { fprintf(stderr, "batch: %s\n", err.c_str()); break; }
        const int nx = argmax(logits);
        out.push_back(nx);
        seq.push_back(nx);
    }
    sec = now_s() - t0;
    return out;
}

static std::vector<int> gen_incremental(nw::Forward & f, const std::vector<int> & prompt,
                                        int n, double & sec, std::string & err) {
    std::vector<int> out;
    f.reset();
    const double t0 = now_s();
    std::vector<float> logits;
    if (!f.prefill(prompt, &logits, err)) {
        fprintf(stderr, "prefill: %s\n", err.c_str());
        return out;
    }
    int nx = argmax(logits);
    out.push_back(nx);
    for (int s = 1; s < n; s++) {
        if (!f.step(nx, logits, err)) { fprintf(stderr, "step: %s\n", err.c_str()); break; }
        nx = argmax(logits);
        out.push_back(nx);
    }
    sec = now_s() - t0;
    return out;
}

static void show(const char * tag, const std::vector<int> & v) {
    printf("%s:", tag);
    for (int t : v) { printf(" %d", t); }
    printf("\n");
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_generate <model.gguf> [n_gen]\n"); return 2; }
    const int n_gen = (argc > 2) ? atoi(argv[2]) : 16;

    nw::Gguf g; std::string err;
    if (!g.load(argv[1], err)) { fprintf(stderr, "gguf: %s\n", err.c_str()); return 2; }
    auto gl = nw::make_gl_device(err);
    if (!gl) { fprintf(stderr, "GL unavailable: %s\n", err.c_str()); return 2; }
    nw::Forward f(*gl, g);
    if (!f.load(256, err)) { fprintf(stderr, "load: %s\n", err.c_str()); return 2; }

    const std::vector<int> prompt = {400, 1200, 9000};
    printf("NW_GL prompt:");
    for (int t : prompt) { printf(" %d", t); }
    printf("\n");

    double t_batch = 0.0, t_incr = 0.0;
    std::vector<int> a = gen_batch(f, prompt, n_gen, t_batch, err);
    std::vector<int> b = gen_incremental(f, prompt, n_gen, t_incr, err);

    show("NW_GL batch      ", a);
    show("NW_GL incremental", b);

    const bool same = (a == b);
    printf("tokens identical: %s\n", same ? "YES" : "NO");
    printf("batch       %6.2f s  -> %6.2f tok/s\n", t_batch, a.size() / t_batch);
    printf("incremental %6.2f s  -> %6.2f tok/s\n", t_incr, b.size() / t_incr);
    if (t_incr > 0.0) { printf("speedup %5.2fx\n", t_batch / t_incr); }
    if (!same || a.empty()) { printf("MISMATCH\n"); return 1; }
    printf("ALL OK\n");
    return 0;
}
