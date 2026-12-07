// Cross-check NeuroWare's dequantization against ggml's own.
//
//   ./ggml_ref <model.gguf> <tensor.name> [rows]
//
// Reads real quantized bytes out of the GGUF, dequantizes each row with
// ggml's dequantize_row_* (the reference implementation llama.cpp runs), and
// compares element-by-element with nw::dequant_element.
//
// This is the check that says our transcription of the quant formats is right;
// core/test_core then checks that the GL shader agrees with the CPU path.

#include "engine.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>

extern "C" {
#include "ggml.h"
#include "ggml-quants.h"
}

using namespace nw;

static void dq_q4_0(const void * b, float * y, int64_t k) { dequantize_row_q4_0((const block_q4_0 *) b, y, k); }
static void dq_q4_1(const void * b, float * y, int64_t k) { dequantize_row_q4_1((const block_q4_1 *) b, y, k); }
static void dq_q5_0(const void * b, float * y, int64_t k) { dequantize_row_q5_0((const block_q5_0 *) b, y, k); }
static void dq_q5_1(const void * b, float * y, int64_t k) { dequantize_row_q5_1((const block_q5_1 *) b, y, k); }
static void dq_q8_0(const void * b, float * y, int64_t k) { dequantize_row_q8_0((const block_q8_0 *) b, y, k); }
static void dq_q4_K(const void * b, float * y, int64_t k) { dequantize_row_q4_K((const block_q4_K *) b, y, k); }
static void dq_q5_K(const void * b, float * y, int64_t k) { dequantize_row_q5_K((const block_q5_K *) b, y, k); }
static void dq_q6_K(const void * b, float * y, int64_t k) { dequantize_row_q6_K((const block_q6_K *) b, y, k); }

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model.gguf> <tensor.name> [rows]\n", argv[0]);
        return 2;
    }
    Gguf g;
    std::string err;
    if (!g.load(argv[1], err)) { fprintf(stderr, "load: %s\n", err.c_str()); return 2; }
    const TensorInfo * t = g.find(argv[2]);
    if (!t) { fprintf(stderr, "no tensor named %s\n", argv[2]); return 2; }

    const int K = int(t->dims[0]);
    const int N = t->n_dims > 1 ? int(t->dims[1]) : 1;
    int rows = argc > 3 ? atoi(argv[3]) : 1;
    if (rows < 1) rows = 1;
    if (rows > N) rows = N;

    typedef void (*fn)(const void *, float *, int64_t);
    fn reference = nullptr;
    switch (t->type) {
        case Type::Q4_0: reference = dq_q4_0; break;
        case Type::Q4_1: reference = dq_q4_1; break;
        case Type::Q5_0: reference = dq_q5_0; break;
        case Type::Q5_1: reference = dq_q5_1; break;
        case Type::Q8_0: reference = dq_q8_0; break;
        case Type::Q4_K: reference = dq_q4_K; break;
        case Type::Q5_K: reference = dq_q5_K; break;
        case Type::Q6_K: reference = dq_q6_K; break;
        default: break;
    }
    printf("%s  type=%s K=%d N=%d rows=%d\n", t->name.c_str(), type_name(t->type), K, N, rows);
    if (!reference) { printf("  (no ggml reference for this type)\n"); return 0; }

    const size_t row_bytes = size_t(t->nbytes) / size_t(N);
    const uint8_t * data = g.data(*t);
    std::vector<float> ref;
    ref.resize(size_t(K));
    double worst_abs = 0.0, worst_rel = 0.0;
    int worst_k = -1;

    for (int r = 0; r < rows; r++) {
        const uint8_t * row = data + size_t(r) * row_bytes;
        reference(row, ref.data(), K);
        for (int k = 0; k < K; k++) {
            const float mine = dequant_element(row, k, t->type);
            const double d = std::fabs(double(ref[k]) - double(mine));
            const double rel = d / (std::fabs(double(ref[k])) + 1e-30);
            if (d > worst_abs) { worst_abs = d; worst_k = k; }
            if (rel > worst_rel) { worst_rel = rel; }
        }
    }
    printf("  max_abs %.6g (at k=%d)   max_rel %.6g   %s\n",
           worst_abs, worst_k, worst_rel,
           worst_abs == 0.0 ? "EXACT" : (worst_rel < 1e-6 ? "OK" : "MISMATCH"));
    return worst_abs == 0.0 ? 0 : 1;
}
