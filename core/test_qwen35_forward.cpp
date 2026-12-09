// Qwen3.5 reference-forward smoke test: load a GGUF on the CPU device, run a
// prompt, greedily generate N tokens, print ids and text.
#include "qwen35.h"
#include "tokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>
#include <ctime>

static double now_sec() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return double(ts.tv_sec) + double(ts.tv_nsec) * 1e-9;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s model.gguf prompt ntok [maxpos]\n", argv[0]);
        return 2;
    }
    const std::string path = argv[1];
    const std::string prompt = argv[2];
    const int ntok = std::atoi(argv[3]);
    const int maxpos = argc > 4 ? std::atoi(argv[4]) : 2048;
    const double t_start = now_sec();

    std::string err;
    nw::Gguf gguf;
    if (!gguf.load(path, err)) { std::fprintf(stderr, "gguf: %s\n", err.c_str()); return 1; }
    const double t_gguf = now_sec();
    nw::Tokenizer tok;
    if (!tok.load(gguf, err)) { std::fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 1; }
    auto dev = nw::make_cpu_device();
    nw::Qwen35Forward f;
    if (!f.load(gguf, *dev, maxpos, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    const double t_load = now_sec();
    std::fprintf(stderr, "timing: gguf %.2fs load %.2fs\n", t_gguf - t_start, t_load - t_gguf);

    const std::vector<int> ids = [&] {
        if (const char * s = std::getenv("NW_QWEN35_IDS")) {
            std::vector<int> v;
            char * end = nullptr;
            const char * p = s;
            while (p && *p) {
                long x = std::strtol(p, &end, 10);
                if (end == p) break;
                v.push_back(int(x));
                p = end;
            }
            return v;
        }
        return tok.encode(prompt);
    }();
    std::fprintf(stderr, "prompt ids(%zu):", ids.size());
    for (int x : ids) std::fprintf(stderr, " %d", x);
    std::fprintf(stderr, "\n");
    const double t_run0 = now_sec();

    std::vector<float> logits;
    if (!f.run_range(ids, 0, &logits, err)) {
        std::fprintf(stderr, "run: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "timing: first run %.2fs (pos %d)\n", now_sec() - t_run0, f.position());
    std::vector<int> out = ids;
    int next = 0;
    float best = -1e30f;
    for (int i = 0; i < int(logits.size()); ++i) {
        if (logits[i] > best) { best = logits[i]; next = i; }
    }
    out.push_back(next);
    std::fprintf(stderr, "first next id %d\n", next);

    for (int t = 1; t < ntok; ++t) {
        const std::vector<int> one{next};
        if (!f.run_range(one, f.position(), &logits, err)) {
            std::fprintf(stderr, "run: %s\n", err.c_str());
            return 1;
        }
        best = -1e30f;
        next = 0;
        for (int i = 0; i < int(logits.size()); ++i) {
            if (logits[i] > best) { best = logits[i]; next = i; }
        }
        out.push_back(next);
    }

    std::printf("TOP20");
    std::vector<int> order(logits.size());
    for (int i = 0; i < int(logits.size()); ++i) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + std::min(20, int(order.size())), order.end(),
                     [&](int a, int b) { return logits[a] > logits[b]; });
    for (int k = 0; k < std::min(20, int(order.size())); ++k) {
        std::printf(" | %d:%.3f:%s", order[k], logits[order[k]], tok.decode({order[k]}).c_str());
    }
    if (const char * want = std::getenv("NW_QWEN35_LOGIT_TOKEN")) {
        const int w = std::atoi(want);
        std::printf("\nLOGIT %d %.4f", w, w >= 0 && w < int(logits.size()) ? logits[w] : -1e30f);
    }
    std::printf("\n");
    std::printf("IDS");
    for (int x : out) std::printf(" %d", x);
    std::printf("\nTEXT %s", tok.decode(out).c_str());
    std::printf("\n");
    return 0;
}