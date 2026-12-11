// CUDA backend validation: run the LFM3 forward on the CPU device and on the
// CUDA device for the same tokens and report cosine / maxdiff / top-1.
// usage: test_cuda_logits <model.gguf> <ctx> <tok> [tok...]
#include "forward.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <cmath>

static int cmp(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, da = 0, db = 0, md = 0;
    for (size_t i = 0; i < a.size(); i++) {
        num += (double)a[i] * b[i];
        da += (double)a[i] * a[i];
        db += (double)b[i] * b[i];
        double d = std::abs((double)a[i] - b[i]);
        if (d > md) md = d;
    }
    double cos = num / std::sqrt(da * db + 1e-300);
    int ta = (int)(std::max_element(a.begin(), a.end()) - a.begin());
    int tb = (int)(std::max_element(b.begin(), b.end()) - b.begin());
    fprintf(stderr, "N=%zu cos=%.10f maxdiff=%.3e top1 cpu=%d cuda=%d %s\n",
           a.size(), cos, md, ta, tb, ta == tb ? "MATCH" : "<<< DIFFER");
    return 0;   // lg dumped to stdout; suite compares vs llama (cpu-vs-cuda is stderr info)
}

int main(int argc, char* argv[]) {
    if (argc < 4) { fprintf(stderr, "usage: %s <model.gguf> <ctx> <tok> [tok...]\n", argv[0]); return 2; }
    nw::Gguf g;
    std::string err;
    if (!g.load(argv[1], err)) { fprintf(stderr, "gguf load: %s\n", err.c_str()); return 2; }
    int ctx = atoi(argv[2]);
    std::vector<int> tok;
    for (int i = 3; i < argc; i++) tok.push_back(atoi(argv[i]));

    auto cpu = nw::make_cpu_device();
    auto gpu = nw::make_cuda_device();
    nw::Forward fc(*cpu, g), fg(*gpu, g);
    if (!fc.load(ctx, err)) { fprintf(stderr, "cpu load: %s\n", err.c_str()); return 2; }
    if (!fg.load(ctx, err)) { fprintf(stderr, "cuda load: %s\n", err.c_str()); return 2; }
    std::vector<float> lc, lg;
    if (!fc.forward(tok, lc, err)) { fprintf(stderr, "cpu fwd: %s\n", err.c_str()); return 2; }
    if (!fg.forward(tok, lg, err)) { fprintf(stderr, "cuda fwd: %s\n", err.c_str()); return 2; }
    for (float v : lg) printf("%.9g\n", v);   // raw CUDA logits to stdout (suite compares to llama)
    return cmp(lc, lg);
}