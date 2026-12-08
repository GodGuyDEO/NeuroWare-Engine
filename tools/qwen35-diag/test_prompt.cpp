// Prompt driver for the generic Forward: prints top-5 next-token ids for a prompt.
#include "forward.h"
#include "tokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>

int main(int argc, char ** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s model.gguf prompt [n_ctx]\n", argv[0]); return 2; }
    nw::Gguf g;
    std::string err;
    if (!g.load(argv[1], err)) { std::fprintf(stderr, "gguf: %s\n", err.c_str()); return 2; }
    nw::Tokenizer tok;
    if (!tok.load(g, err)) { std::fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 2; }
    auto ids = tok.encode(argv[2]);
    std::fprintf(stderr, "ids(%zu):", ids.size());
    for (int x : ids) std::fprintf(stderr, " %d", x);
    std::fprintf(stderr, "\n");

    auto dev = nw::make_cpu_device();
    nw::Forward f(*dev, g);
    if (!f.load(argc > 3 ? atoi(argv[3]) : 256, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    std::vector<float> logits;
    if (!f.forward(ids, logits, err)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }

    std::vector<int> order(logits.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = int(i);
    std::partial_sort(order.begin(), order.begin() + std::min<size_t>(5, order.size()), order.end(),
                     [&](int a, int b) { return logits[a] > logits[b]; });
    for (int k = 0; k < std::min<int>(5, int(order.size())); ++k) {
        std::printf("%d:%.3f:%s", order[k], logits[order[k]], tok.decode({order[k]}).c_str());
        std::printf(" | ");
    }
    std::printf("\n");
    return 0;
}