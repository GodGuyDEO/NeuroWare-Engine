// Dump dequantized weights of a GGUF to a raw float32 blob + manifest.
// Usage: dump_weights <model.gguf> <out.bin> <manifest.txt>
#include "engine.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static size_t row_bytes(nw::Type t, int K) {
    switch (t) {
        case nw::Type::F32: return size_t(K) * 4;
        case nw::Type::F16: case nw::Type::BF16: return size_t(K) * 2;
        case nw::Type::Q8_0: return size_t(K / 32) * 34;
        case nw::Type::Q4_0: return size_t(K / 32) * 18;
        case nw::Type::Q4_K: return size_t(K / 256) * 144;
        case nw::Type::Q5_K: return size_t(K / 256) * 176;
        case nw::Type::Q6_K: return size_t(K / 256) * 210;
        default: return 0;
    }
}

int main(int argc, char ** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s model.gguf out.bin manifest.txt\n", argv[0]); return 2; }
    nw::Gguf g;
    std::string err;
    if (!g.load(argv[1], err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    FILE * bin = fopen(argv[2], "wb");
    FILE * man = fopen(argv[3], "w");
    for (const auto & t : g.tensors) {
        if (t.n_dims < 1) continue;
        // the gdnonly control zeroes the attention sublayer; skip its weights
        if (t.name.find("attn_q.weight") != std::string::npos ||
            t.name.find("attn_k.weight") != std::string::npos ||
            t.name.find("attn_v.weight") != std::string::npos ||
            t.name.find("attn_output.weight") != std::string::npos) continue;
        const int K = int(t.dims[0]);
        const int N = (t.n_dims > 1) ? int(t.dims[1]) : 1;
        const size_t row = row_bytes(t.type, K);
        if (row == 0) continue;
        const uint8_t * base = g.data(t);
        std::vector<float> out(size_t(K) * N);
        #pragma omp parallel for schedule(static)
        for (int n = 0; n < N; ++n) {
            const uint8_t * r = base + size_t(n) * row;
            float * d = out.data() + size_t(n) * K;
            for (int k = 0; k < K; ++k) d[k] = nw::dequant_element(r, k, t.type);
        }
        const size_t off = ftell(bin);
        fwrite(out.data(), 4, out.size(), bin);
        fprintf(man, "%s\t%u\t%u\t%zu\n", t.name.c_str(), K, N, off);
    }
    fclose(bin);
    fclose(man);
    return 0;
}