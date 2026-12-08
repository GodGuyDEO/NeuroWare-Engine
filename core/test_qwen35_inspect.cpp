// test_qwen35_inspect.cpp -- print the Qwen3.5 hybrid block map and the
// tensor shapes the engine would need per block type. Model-free parser
// check: proves Gguf::load reads qwen35 metadata and the GDN/attention
// tensor names without requiring a Forward (which still assumes the
// dense llama block layout).
//
// Build: g++ -std=c++17 -O2 -I core core/engine.cpp core/test_qwen35_inspect.cpp \
//          -o /tmp/nw-test-qwen35-inspect -ldl

#include "engine.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace nw;

static void dump_block(const Gguf & g, int i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    auto has = [&](const char * suffix) {
        return g.find(p + suffix) != nullptr;
    };
    const bool gdn = has("ssm_a");
    const bool attn = has("attn_q_norm.weight");
    printf("blk.%2d  %s\n", i, gdn ? "GDN" : (attn ? "ATTN" : "???"));
    if (gdn) {
        auto shape = [&](const char * name) {
            const TensorInfo * t = g.find(p + name);
            if (!t) { printf("    %-24s MISSING\n", name); return; }
            printf("    %-24s %ux%ux%u  type=%d\n", name, t->dims[0], t->dims[1], t->n_dims > 2 ? t->dims[2] : 0, int(t->type));
        };
        shape("attn_qkv.weight");
        shape("attn_gate.weight");
        shape("ssm_alpha.weight");
        shape("ssm_beta.weight");
        shape("ssm_conv1d.weight");
        shape("ssm_out.weight");
        shape("ssm_norm.weight");
        // vectors
        for (const char * v : {"ssm_a", "ssm_dt.bias"}) {
            const TensorInfo * t = g.find(p + v);
            if (t) printf("    %-24s ", v);
            if (!t) { printf("MISSING\n"); continue; }
            printf("dims=");
            for (uint64_t k = 0; k < t->n_dims; k++) printf("%llu ", (unsigned long long)t->dims[k]);
            printf("type=%d\n", int(t->type));
        }
    } else if (attn) {
        auto shape = [&](const char * name) {
            const TensorInfo * t = g.find(p + name);
            if (!t) { printf("    %-24s MISSING\n", name); return; }
            printf("    %-24s %ux%u  type=%d\n", name, t->dims[0], t->dims[1], int(t->type));
        };
        shape("attn_q.weight");
        shape("attn_k.weight");
        shape("attn_v.weight");
        shape("attn_output.weight");
        shape("attn_q_norm.weight");
        shape("attn_k_norm.weight");
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.gguf [max_blocks]\n", argv[0]); return 2; }
    Gguf g;
    std::string err;
    if (!g.load(argv[1], err)) { fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    printf("arch=%s blocks=%llu n_embd=%u n_head=%u n_kv=%u n_ff=%u rope_base=%g\n",
           g.arch.c_str(), (unsigned long long)g.block_count,
           [](const Gguf & h) { uint32_t v = 0; h.meta_u32("qwen35.embedding_length", &v); return v; }(g),
           [](const Gguf & h) { uint32_t v = 0; h.meta_u32("qwen35.attention.head_count", &v); return v; }(g),
           [](const Gguf & h) { uint32_t v = 0; h.meta_u32("qwen35.attention.head_count_kv", &v); return v; }(g),
           [](const Gguf & h) { uint32_t v = 0; h.meta_u32("qwen35.feed_forward_length", &v); return v; }(g),
           [](const Gguf & h) { float v = 0; h.meta_f32("qwen35.rope.freq_base", &v); return v; }(g));
    const int max_b = argc > 2 ? atoi(argv[2]) : int(g.block_count);
    int gdn = 0, attn = 0;
    for (uint64_t i = 0; i < g.block_count && i < (uint64_t)max_b; i++) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const bool is_gdn = g.find(p + "ssm_a") != nullptr;
        const bool is_attn = g.find(p + "attn_q_norm.weight") != nullptr;
        if (is_gdn) gdn++;
        if (is_attn) attn++;
        if (i < 4 || i + 4 >= int(g.block_count) || is_attn) dump_block(g, int(i));
    }
    printf("summary: %d gdn, %d attn (first %d blocks printed)\n", gdn, attn, max_b);
    return 0;
}