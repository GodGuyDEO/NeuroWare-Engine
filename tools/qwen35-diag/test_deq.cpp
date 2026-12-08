// Print engine dequantized values for the first elements of a tensor.
#include "engine.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char ** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s model.gguf tensor [n]\n", argv[0]); return 2; }
    nw::Gguf g;
    std::string err;
    if (!g.load(argv[1], err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    const nw::TensorInfo * t = g.find(argv[2]);
    if (!t) { std::fprintf(stderr, "missing tensor\n"); return 1; }
    const int n = argc > 3 ? atoi(argv[3]) : 16;
    const uint8_t * base = g.data(*t);
    std::printf("type=%d K=%llu N=%llu nbytes=%llu\n", int(t->type),
                (unsigned long long)t->dims[0], (unsigned long long)t->dims[1],
                (unsigned long long)t->nbytes);
    for (int k = 0; k < n; ++k) {
        std::printf("%d:%.8g", k, nw::dequant_element(base, k, t->type));
        if (k == 0) {
            std::printf("   [bytes %02x %02x %02x %02x type=%d name=%s]",
                        base[0], base[1], base[2], base[3], int(t->type), nw::type_name(t->type));
        }
        std::printf("\n");
    }
    // raw block bytes for the first block
    std::printf("raw0:");
    for (int i = 0; i < 40; ++i) std::printf(" %02x", base[i]);
    std::printf("\n");
    return 0;
}