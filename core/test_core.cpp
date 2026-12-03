// Engine core test: GGUF reader + both devices.
//
//  1. write a GGUF fixture holding one weight tensor per quant type
//  2. read it back with nw::Gguf
//  3. pack + GEMV through the CPU device and the GL device
//  4. require the two to agree
//
// If a real model path is given as argv[1], its Q4_K / Q5_K / Q6_K tensors are
// packed and run through both devices too, so the K-quant kernels are exercised
// on real quantized data rather than only on generated blocks.
//
// The dequantization itself is checked against ggml by build_ref.sh; this file
// checks that the *shader* reproduces the CPU path.

#include "engine.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace nw;

static const int kK = 512;
static const int kN = 64;

// ---------------------------------------------------------------------------
// quantizers — simple but layout-correct; the point is valid blocks, not good
// compression. Dequantization correctness is checked against ggml elsewhere.
// ---------------------------------------------------------------------------

static void put_u32(std::vector<uint8_t> & v, uint32_t x) {
    v.insert(v.end(), reinterpret_cast<uint8_t *>(&x), reinterpret_cast<uint8_t *>(&x) + 4);
}
static void put_u64(std::vector<uint8_t> & v, uint64_t x) {
    v.insert(v.end(), reinterpret_cast<uint8_t *>(&x), reinterpret_cast<uint8_t *>(&x) + 8);
}
static void put_str(std::vector<uint8_t> & v, const std::string & s) {
    put_u64(v, uint64_t(s.size()));
    v.insert(v.end(), s.begin(), s.end());
}

static void put_f16(uint8_t * out, float f) {
    const uint16_t h = fp32_to_fp16(f);
    std::memcpy(out, &h, 2);
}

static void quant_f32(const float * x, uint8_t * out, int n) {
    std::memcpy(out, x, size_t(n) * 4);
}
static void quant_f16(const float * x, uint8_t * out, int n) {
    for (int i = 0; i < n; i++) { put_f16(out + 2 * i, x[i]); }
}
static int clampi(int v, int lo, int hi) { return std::max(lo, std::min(hi, v)); }

static void quant_q4_0(const float * x, uint8_t * out, int n) {   // n = 32
    float amax = 0.0f;
    for (int i = 0; i < n; i++) { amax = std::fmax(amax, std::fabs(x[i])); }
    const float d = amax / 7.0f > 0 ? amax / 7.0f : 1.0f;
    put_f16(out, d);
    for (int j = 0; j < 16; j++) {
        const int q0 = clampi(int(std::lround(x[j] / d)), -8, 7);
        const int q1 = clampi(int(std::lround(x[j + 16] / d)), -8, 7);
        out[2 + j] = uint8_t((q0 + 8) & 0xF) | uint8_t(((q1 + 8) & 0xF) << 4);
    }
}
static void quant_q4_1(const float * x, uint8_t * out, int n) {   // n = 32
    float mn = 1e30f, mx = -1e30f;
    for (int i = 0; i < n; i++) { mn = std::fmin(mn, x[i]); mx = std::fmax(mx, x[i]); }
    const float d = (mx - mn) / 15.0f > 0 ? (mx - mn) / 15.0f : 1.0f;
    put_f16(out, d);
    put_f16(out + 2, mn);
    for (int j = 0; j < 16; j++) {
        const int q0 = clampi(int(std::lround((x[j] - mn) / d)), 0, 15);
        const int q1 = clampi(int(std::lround((x[j + 16] - mn) / d)), 0, 15);
        out[4 + j] = uint8_t(q0 & 0xF) | uint8_t((q1 & 0xF) << 4);
    }
}
static void quant_q5_0(const float * x, uint8_t * out, int n) {   // n = 32
    float amax = 0.0f;
    for (int i = 0; i < n; i++) { amax = std::fmax(amax, std::fabs(x[i])); }
    const float d = amax / 15.0f > 0 ? amax / 15.0f : 1.0f;
    put_f16(out, d);
    uint32_t qh = 0;
    for (int j = 0; j < 16; j++) {
        const int q0 = clampi(int(std::lround(x[j] / d)), -16, 15);
        const int q1 = clampi(int(std::lround(x[j + 16] / d)), -16, 15);
        if (q0 & 16) { qh |= 1u << j; }
        if (q1 & 16) { qh |= 1u << (j + 12); }
        out[6 + j] = uint8_t((q0 + 16) & 0xF) | uint8_t(((q1 + 16) & 0xF) << 4);
    }
    std::memcpy(out + 2, &qh, 4);
}
static void quant_q5_1(const float * x, uint8_t * out, int n) {   // n = 32
    float mn = 1e30f, mx = -1e30f;
    for (int i = 0; i < n; i++) { mn = std::fmin(mn, x[i]); mx = std::fmax(mx, x[i]); }
    const float d = (mx - mn) / 31.0f > 0 ? (mx - mn) / 31.0f : 1.0f;
    put_f16(out, d);
    put_f16(out + 2, mn);
    uint32_t qh = 0;
    for (int j = 0; j < 16; j++) {
        const int q0 = clampi(int(std::lround((x[j] - mn) / d)), 0, 31);
        const int q1 = clampi(int(std::lround((x[j + 16] - mn) / d)), 0, 31);
        if (q0 & 16) { qh |= 1u << j; }
        if (q1 & 16) { qh |= 1u << (j + 12); }
        out[8 + j] = uint8_t(q0 & 0xF) | uint8_t((q1 & 0xF) << 4);
    }
    std::memcpy(out + 4, &qh, 4);
}
static void quant_q8_0(const float * x, uint8_t * out, int n) {   // n = 32
    float amax = 0.0f;
    for (int i = 0; i < n; i++) { amax = std::fmax(amax, std::fabs(x[i])); }
    const float d = amax / 127.0f > 0 ? amax / 127.0f : 1.0f;
    put_f16(out, d);
    for (int i = 0; i < n; i++) {
        out[2 + i] = uint8_t(clampi(int(std::lround(x[i] / d)), -127, 127));
    }
}

// Q4_K: 8 sub-blocks of 32. Layout per ggml quantize_row_q4_K_ref:
//   d (fp16), dmin (fp16), scales[12], qs[128]
//   qs byte B holds element B (low nibble) and element B+32 (high nibble),
//   where B = (g/2)*32 + r for sub-block g at offset r.
static void quant_q4_k(const float * x, uint8_t * out, int n) {   // n = 256
    float sc[8];
    for (int g = 0; g < 8; g++) {
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) { amax = std::fmax(amax, std::fabs(x[g * 32 + i])); }
        sc[g] = amax > 0 ? amax / 7.0f : 1.0f;
    }
    float dmax = 1e-12f;
    for (int g = 0; g < 8; g++) { dmax = std::fmax(dmax, sc[g]); }
    put_f16(out, dmax);
    put_f16(out + 2, 0.0f);            // dmin: these blocks are zero-centred

    int qsc[8];
    for (int g = 0; g < 8; g++) {
        qsc[g] = clampi(int(std::lround(sc[g] / dmax * 63.0f)), 0, 63);
    }
    uint8_t scales[12] = {};
    for (int g = 0; g < 4; g++) { scales[g] = uint8_t(qsc[g]); }
    for (int g = 4; g < 8; g++) {
        scales[g + 4] = uint8_t(qsc[g] & 0xF);
        scales[g - 4] |= uint8_t((qsc[g] >> 4) << 6);
    }
    std::memcpy(out + 4, scales, 12);

    uint8_t L[256];
    for (int g = 0; g < 8; g++) {
        const float d = sc[g];
        for (int r = 0; r < 32; r++) {
            L[g * 32 + r] = uint8_t(clampi(int(std::lround(x[g * 32 + r] / d)), -8, 7) + 8);
        }
    }
    for (int j = 0; j < 256; j += 64) {
        for (int l = 0; l < 32; l++) {
            out[16 + (j >> 6) * 32 + l] = uint8_t(L[j + l] & 0xF) | uint8_t((L[j + l + 32] & 0xF) << 4);
        }
    }
}

// Q5_K: 8 sub-blocks of 32, 6-bit scale/min packed per ggml get_scale_min_k4.
static void quant_q5_k(const float * x, uint8_t * out, int n) {   // n = 256
    float sc[8];
    for (int g = 0; g < 8; g++) {
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) { amax = std::fmax(amax, std::fabs(x[g * 32 + i])); }
        sc[g] = amax / 15.0f > 0 ? amax / 15.0f : 1.0f;
    }
    float dmax = 1e-12f;
    for (int g = 0; g < 8; g++) { dmax = std::fmax(dmax, sc[g]); }
    put_f16(out, dmax);
    put_f16(out + 2, 0.0f);            // dmin: these blocks are zero-centred

    int qsc[8];
    for (int g = 0; g < 8; g++) {
        qsc[g] = clampi(int(std::lround(sc[g] / dmax * 63.0f)), 0, 63);
    }
    uint8_t scales[12] = {};
    for (int g = 0; g < 4; g++) { scales[g] = uint8_t(qsc[g]); }
    for (int g = 4; g < 8; g++) {
        scales[g + 4] = uint8_t(qsc[g] & 0xF);
        scales[g - 4] |= uint8_t((qsc[g] >> 4) << 6);
    }
    std::memcpy(out + 4, scales, 12);

    for (int g = 0; g < 8; g++) {
        const float d = sc[g];
        const int hbit = 2 * (g / 2) + (g & 1);
        for (int r = 0; r < 32; r++) {
            const int q = clampi(int(std::lround(x[g * 32 + r] / d)), -16, 15) + 16;
            if (q & 16) { out[16 + r] |= uint8_t(1u << hbit); }
            if (r < 16) {
                const int q1 = clampi(int(std::lround(x[g * 32 + r + 16] / d)), -16, 15) + 16;
                out[48 + (g / 2) * 32 + r] = uint8_t(q & 0xF) | uint8_t((q1 & 0xF) << 4);
            }
        }
    }
}

// Q6_K: 16 sub-blocks of 16, each with its own 8-bit scale; 6-bit quants split
// into a low-nibble array and a 2-bit high array.
static void quant_q6_k(const float * x, uint8_t * out, int n) {   // n = 256
    float sc[16];
    for (int s = 0; s < 16; s++) {
        float amax = 0.0f;
        for (int i = 0; i < 16; i++) { amax = std::fmax(amax, std::fabs(x[s * 16 + i])); }
        sc[s] = amax / 31.0f > 0 ? amax / 31.0f : 1.0f;
    }
    float dmax = 1e-12f;
    for (int s = 0; s < 16; s++) { dmax = std::fmax(dmax, sc[s]); }
    put_f16(out + 208, dmax);
    for (int s = 0; s < 16; s++) {
        out[192 + s] = uint8_t(clampi(int(std::lround(sc[s] / dmax * 127.0f)), -127, 127));
    }
    for (int e = 0; e < 256; e++) {
        const int half = e >> 7, l = e & 127;
        const int q4 = l >> 5, m = l & 31;
        const int sub = half * 8 + q4 * 2 + (m >> 4);
        const int q = clampi(int(std::lround(x[e] / sc[sub])), -32, 31) + 32;
        const int qlb = half * 64 + (q4 & 1) * 32 + m;
        const int qhb = half * 32 + m;
        out[qlb] |= uint8_t((q & 0xF) << (4 * (q4 >> 1)));
        out[128 + qhb] |= uint8_t(((q >> 4) & 3) << (2 * q4));
    }
}

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

struct FixtureTensor {
    const char * name;
    Type type;
    uint32_t gguf_id;
    void (*quant)(const float *, uint8_t *, int);
    int block_elems;
};

static const FixtureTensor kFixture[] = {
    { "w_f32",  Type::F32,  0, quant_f32,  1 },
    { "w_f16",  Type::F16,  1, quant_f16,  1 },
    { "w_q4_0", Type::Q4_0, 2, quant_q4_0, 32 },
    { "w_q4_1", Type::Q4_1, 3, quant_q4_1, 32 },
    { "w_q5_0", Type::Q5_0, 6, quant_q5_0, 32 },
    { "w_q5_1", Type::Q5_1, 7, quant_q5_1, 32 },
    { "w_q8_0", Type::Q8_0, 8, quant_q8_0, 32 },
    { "w_q4_k", Type::Q4_K, 12, quant_q4_k, 256 },
    { "w_q5_k", Type::Q5_K, 13, quant_q5_k, 256 },
    { "w_q6_k", Type::Q6_K, 14, quant_q6_k, 256 },
};
static const size_t kFixtureCount = sizeof(kFixture) / sizeof(kFixture[0]);

static bool write_fixture(const std::string & path, std::vector<std::vector<uint8_t>> & blobs) {
    blobs.assign(kFixtureCount, {});
    std::vector<uint64_t> offsets(kFixtureCount, 0);
    uint64_t cursor = 0;
    const uint64_t align = 32;
    for (size_t i = 0; i < kFixtureCount; i++) {
        const FixtureTensor & ft = kFixture[i];
        const uint32_t be = ft.block_elems;
        const uint32_t bb = type_block_bytes(ft.type);
        const size_t row_bytes = (be == 1) ? size_t(kK) * bb : size_t(kK / be) * bb;
        const size_t total = row_bytes * kN;
        blobs[i].resize(total);
        for (int n = 0; n < kN; n++) {
            float x[kK];
            for (int k = 0; k < kK; k++) {
                x[k] = std::sin(float((n * kK + k) * 37 + i * 11) * 0.37f) * 2.0f;
            }
            uint8_t * dst = blobs[i].data() + size_t(n) * row_bytes;
            if (be == 1) {
                ft.quant(x, dst, kK);
            } else {
                for (int b = 0; b < kK / be; b++) { ft.quant(x + b * be, dst + size_t(b) * bb, be); }
            }
        }
        offsets[i] = cursor;
        cursor += (total + align - 1) / align * align;
    }

    std::vector<uint8_t> g;
    g.insert(g.end(), {'G', 'G', 'U', 'F'});
    put_u32(g, 3);
    put_u64(g, kFixtureCount);
    put_u64(g, 5);
    put_str(g, "general.architecture"); put_u32(g, 8); put_str(g, "llama");
    put_str(g, "llama.block_count");    put_u32(g, 4);  put_u32(g, 4);
    put_str(g, "llama.embedding_length"); put_u32(g, 4); put_u32(g, kK);
    put_str(g, "llama.attention.head_count"); put_u32(g, 4); put_u32(g, 8);
    put_str(g, "llama.context_length"); put_u32(g, 4); put_u32(g, 128);

    for (size_t i = 0; i < kFixtureCount; i++) {
        put_str(g, kFixture[i].name);
        put_u32(g, 2);
        put_u64(g, kK);
        put_u64(g, kN);
        put_u32(g, kFixture[i].gguf_id);
        put_u64(g, offsets[i]);
    }

    g.resize((g.size() + align - 1) / align * align, 0);
    for (size_t i = 0; i < kFixtureCount; i++) {
        const size_t target = size_t(offsets[i]);
        if (g.size() < target) { g.resize(target, 0); }
        g.insert(g.end(), blobs[i].begin(), blobs[i].end());
    }

    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { return false; }
    const bool ok = fwrite(g.data(), 1, g.size(), f) == g.size();
    fclose(f);
    return ok;
}

// ---------------------------------------------------------------------------
// run one weight matrix through a device
// ---------------------------------------------------------------------------

// Compare a device's y against the host reference; returns worst relative
// error, normalised by the largest reference magnitude. A per-element
// relative error lets a near-zero entry (dot-product cancellation) dominate:
// fp32 accumulation noise of a few e-6 on a ref of ~4e-4 reads as 1e-3 and
// fails a correct kernel. Same criterion as bench.cpp's post-timing check.
static double compare(const std::vector<float> & got, const std::vector<float> & ref) {
    double worst_abs = 0.0, scale = 0.0;
    for (size_t n = 0; n < ref.size(); n++) {
        const double d = std::fabs(double(ref[n]) - double(got[n]));
        worst_abs = std::fmax(worst_abs, d);
        scale = std::fmax(scale, std::fabs(double(ref[n])));
    }
    return worst_abs / (scale + 1e-9);
}

static bool run_case(Device & dev, const char * label, Type type, int K, int N,
                     const uint8_t * src) {
    std::string err;
    auto w = dev.pack_weights(type, src, K, N, err);
    if (!w) {
        printf("  %-12s %-6s pack failed: %s\n", label, type_name(type), err.c_str());
        return false;
    }
    auto xb = dev.alloc(size_t(K) * 4);
    auto yb = dev.alloc(size_t(N) * 4);
    if (!xb || !yb) { printf("  %-12s alloc failed\n", label); return false; }

    std::vector<float> x;
    x.resize(size_t(K));
    for (int k = 0; k < K; k++) { x[k] = std::sin(float(k) * 0.11f); }
    dev.set(*xb, x.data(), 0, xb->size);

    const size_t row = (type_block_elems(type) == 1)
                           ? size_t(K) * type_block_bytes(type)
                           : size_t(K / type_block_elems(type)) * type_block_bytes(type);
    std::vector<float> ref;
    ref.resize(size_t(N));
    for (int n = 0; n < N; n++) {
        const uint8_t * r = src + size_t(n) * row;
        double acc = 0.0;
        for (int k = 0; k < K; k++) { acc += double(dequant_element(r, k, type)) * x[k]; }
        ref[n] = float(acc);
    }

    std::vector<float> got;
    got.resize(size_t(N));
    bool ok = true;

    // resident: the whole matrix on the device at once
    if (!dev.set_resident(*w, 0, N, err)) {
        printf("  %-12s %-6s set_resident failed: %s\n", label, type_name(type), err.c_str());
        return false;
    }
    dev.gemv(*w, 0, N, *xb, *yb);
    dev.get(*yb, got.data(), 0, yb->size);
    double rel_res = compare(got, ref);
    if (std::getenv("NW_TEX_DEBUG")) {
        printf("    [dbg] ref[0..3] = %.6g %.6g %.6g %.6g\n", ref[0], ref[1], ref[2], ref[3]);
        printf("    [dbg] got[0..3] = %.6g %.6g %.6g %.6g\n", got[0], got[1], got[2], got[3]);
    }

    // tiled: the same matrix in row tiles, residency replaced as we go. This is
    // the path a model too large for device memory takes.
    const int tile = std::max(1, N / 4);
    for (int r0 = 0; r0 < N; r0 += tile) {
        const int r1 = std::min(N, r0 + tile);
        if (!dev.set_resident(*w, r0, r1, err)) {
            printf("  %-12s %-6s tile set_resident failed: %s\n", label, type_name(type), err.c_str());
            return false;
        }
        dev.gemv(*w, r0, r1 - r0, *xb, *yb);
    }
    dev.get(*yb, got.data(), 0, yb->size);
    double rel_tile = compare(got, ref);

    const bool pass = rel_res < 1e-3 && rel_tile < 1e-3;
    printf("  %-12s %-6s K=%-5d N=%-5d resident %.3g  tiled(%d) %.3g  %s\n",
           label, type_name(type), K, N, rel_res, tile, rel_tile,
           pass ? "OK" : "MISMATCH");
    return pass;
}

// The LUT path quantizes the activation to a signed nibble on the host, so its
// reference is the dot product against the *quantized* activation. The residual
// is then the table lookup and the accumulation, nothing else.
static bool run_lut_case(Device & dev, const char * label, Type type, int K, int N,
                         const uint8_t * src) {
    std::string err;
    auto w = dev.pack_weights(type, src, K, N, err);
    if (!w) { printf("  %-12s %-6s pack failed: %s\n", label, type_name(type), err.c_str()); return false; }
    auto xb = dev.alloc(size_t(K) * 4);
    auto yb = dev.alloc(size_t(N) * 4);
    const size_t kn = size_t(K);
    std::vector<float> x(kn);
    for (int k = 0; k < K; k++) { x[k] = std::sin(float(k) * 0.11f); }
    dev.set(*xb, x.data(), 0, xb->size);

    float mx = 0.0f;
    for (int k = 0; k < K; k++) { const float a = x[k] < 0 ? -x[k] : x[k]; if (a > mx) { mx = a; } }
    const float scale = (mx > 0.0f) ? (mx / 8.0f) : 1.0f;
    std::vector<float> xq(kn);
    for (int k = 0; k < K; k++) {
        float v = x[k] / scale;
        if (v > 7.0f) { v = 7.0f; } else if (v < -8.0f) { v = -8.0f; }
        const int a = int(v >= 0.0f ? v + 0.5f : v - 0.5f);
        xq[k] = float(a) * scale;
    }

    const size_t row = (type_block_elems(type) == 1)
                           ? size_t(K) * type_block_bytes(type)
                           : size_t(K / type_block_elems(type)) * type_block_bytes(type);
    const size_t nn = size_t(N);
    std::vector<float> ref(nn);
    for (int n = 0; n < N; n++) {
        const uint8_t * r = src + size_t(n) * row;
        double acc = 0.0;
        for (int k = 0; k < K; k++) { acc += double(dequant_element(r, k, type)) * xq[k]; }
        ref[n] = float(acc);
    }

    if (!dev.set_resident(*w, 0, N, err)) {
        printf("  %-12s %-6s set_resident failed: %s\n", label, type_name(type), err.c_str());
        return false;
    }
    dev.gemv(*w, 0, N, *xb, *yb);
    std::vector<float> got(nn);
    dev.get(*yb, got.data(), 0, yb->size);
    const double rel = compare(got, ref);
    const bool pass = rel < 1e-3;
    printf("  %-12s %-6s K=%-5d N=%-5d lut %.3g  %s\n",
           label, type_name(type), K, N, rel, pass ? "OK" : "MISMATCH");
    return pass;
}

// ---------------------------------------------------------------------------
// elementwise / rowwise ops
// ---------------------------------------------------------------------------

static bool run_op_case(Device & dev, const char * label, int n) {
    auto xb = dev.alloc(size_t(n) * 4);
    auto wb = dev.alloc(size_t(n) * 4);
    auto yb = dev.alloc(size_t(n) * 4);
    if (!xb || !wb || !yb) { printf("  %-12s op alloc failed\n", label); return false; }

    std::vector<float> x, w;
    x.resize(size_t(n));
    w.resize(size_t(n));
    for (int i = 0; i < n; i++) {
        x[i] = std::sin(float(i) * 0.71f) * 3.0f;
        w[i] = 1.0f + 0.01f * float(i);
    }
    dev.set(*xb, x.data(), 0, xb->size);
    dev.set(*wb, w.data(), 0, wb->size);

    std::vector<float> got, ref;
    got.resize(size_t(n));
    ref.resize(size_t(n));
    bool ok = true;

    // RMSNorm
    {
        double ss = 0.0;
        for (int i = 0; i < n; i++) { ss += double(x[i]) * double(x[i]); }
        const double inv = 1.0 / std::sqrt(ss / double(n) + 1e-5);
        for (int i = 0; i < n; i++) { ref[i] = float(double(x[i]) * double(w[i]) * inv); }
        dev.rmsnorm(*xb, *wb, *yb, n, 1e-5f);
        dev.get(*yb, got.data(), 0, yb->size);
        const double rel = compare(got, ref);
        ok &= rel < 1e-4;
        printf("  %-12s rmsnorm  n=%-5d max_rel %.3g  %s\n", label, n, rel, rel < 1e-4 ? "OK" : "MISMATCH");
    }
    // softmax
    {
        float mx = -INFINITY;
        for (int i = 0; i < n; i++) { mx = std::fmax(mx, x[i]); }
        double sum = 0.0;
        for (int i = 0; i < n; i++) { ref[i] = std::exp(x[i] - mx); sum += ref[i]; }
        for (int i = 0; i < n; i++) { ref[i] = float(double(ref[i]) / sum); }
        dev.softmax(*xb, *yb, n);
        dev.get(*yb, got.data(), 0, yb->size);
        const double rel = compare(got, ref);
        ok &= rel < 1e-4;
        printf("  %-12s softmax  n=%-5d max_rel %.3g  %s\n", label, n, rel, rel < 1e-4 ? "OK" : "MISMATCH");
    }
    // SiLU
    {
        for (int i = 0; i < n; i++) {
            const double t = x[i];
            ref[i] = float(t / (1.0 + std::exp(-t)));
        }
        dev.silu(*xb, *yb, n);
        dev.get(*yb, got.data(), 0, yb->size);
        const double rel = compare(got, ref);
        ok &= rel < 1e-4;
        printf("  %-12s silu     n=%-5d max_rel %.3g  %s\n", label, n, rel, rel < 1e-4 ? "OK" : "MISMATCH");
    }
    // add (residual): out = x + w
    {
        for (int i = 0; i < n; i++) { ref[i] = x[i] + w[i]; }
        dev.add(*xb, *wb, *yb, n);
        dev.get(*yb, got.data(), 0, yb->size);
        const double rel = compare(got, ref);
        ok &= rel < 1e-4;
        printf("  %-12s add      n=%-5d max_rel %.3g  %s\n", label, n, rel, rel < 1e-4 ? "OK" : "MISMATCH");
    }
    // mul (MLP gate): out = x * w
    {
        for (int i = 0; i < n; i++) { ref[i] = x[i] * w[i]; }
        dev.mul(*xb, *wb, *yb, n);
        dev.get(*yb, got.data(), 0, yb->size);
        const double rel = compare(got, ref);
        ok &= rel < 1e-4;
        printf("  %-12s mul      n=%-5d max_rel %.3g  %s\n", label, n, rel, rel < 1e-4 ? "OK" : "MISMATCH");
    }
    return ok;
}

// Attention over a float KV cache (Phase 1): scores = scale*Q.K^T, softmax,
// weighted V sum. Composes attn_scores + softmax + attn_vsum and compares against
// an independent double-precision host reference. A negative control perturbs the
// output to prove the criterion is not vacuously passing (green fixture != green kernel).
static bool run_attention_case(Device & dev, const char * label, int head_dim, int n_kv) {
    const float scale = 1.0f / std::sqrt(float(head_dim));
    const size_t hd = size_t(head_dim);   // named: avoid the vexing parse (see pitfalls)
    const size_t nk = size_t(n_kv);
    std::vector<float> q(hd);
    std::vector<float> kc(nk * head_dim), vc(nk * head_dim);
    for (int d = 0; d < head_dim; d++) { q[d] = std::sin(float(d) * 0.37f); }
    for (int j = 0; j < n_kv; j++) {
        for (int d = 0; d < head_dim; d++) {
            kc[size_t(j) * head_dim + d] = std::sin(float((j * head_dim + d) * 13 + 7) * 0.21f) * 1.5f;
            vc[size_t(j) * head_dim + d] = std::cos(float((j * head_dim + d) * 17 + 3) * 0.19f) * 1.5f;
        }
    }
    std::vector<float> scores_ref(nk), probs_ref(nk), out_ref(hd);
    {
        double mx = -1e30;
        for (int j = 0; j < n_kv; j++) {
            double acc = 0.0;
            for (int d = 0; d < head_dim; d++) { acc += double(q[d]) * double(kc[size_t(j) * head_dim + d]); }
            scores_ref[j] = float(acc * double(scale));
            mx = std::fmax(mx, double(scores_ref[j]));
        }
        double sum = 0.0;
        for (int j = 0; j < n_kv; j++) { probs_ref[j] = float(std::exp(double(scores_ref[j]) - mx)); sum += probs_ref[j]; }
        for (int j = 0; j < n_kv; j++) { probs_ref[j] = float(double(probs_ref[j]) / sum); }
        for (int d = 0; d < head_dim; d++) {
            double acc = 0.0;
            for (int j = 0; j < n_kv; j++) { acc += double(probs_ref[j]) * double(vc[size_t(j) * head_dim + d]); }
            out_ref[d] = float(acc);
        }
    }
    auto qb = dev.alloc(size_t(head_dim) * 4);
    auto kb = dev.alloc(size_t(n_kv) * head_dim * 4);
    auto vb = dev.alloc(size_t(n_kv) * head_dim * 4);
    auto sb = dev.alloc(size_t(n_kv) * 4);
    auto pb = dev.alloc(size_t(n_kv) * 4);
    auto ob = dev.alloc(size_t(head_dim) * 4);
    if (!qb || !kb || !vb || !sb || !pb || !ob) { printf("  %-12s attention alloc failed\n", label); return false; }
    dev.set(*qb, q.data(), 0, qb->size);
    dev.set(*kb, kc.data(), 0, kb->size);
    dev.set(*vb, vc.data(), 0, vb->size);

    bool ok = true;
    dev.attn_scores(*qb, *kb, *sb, head_dim, n_kv, scale);
    std::vector<float> got_s(nk);
    dev.get(*sb, got_s.data(), 0, sb->size);
    const double rel_s = compare(got_s, scores_ref);
    ok &= rel_s < 1e-3;

    dev.softmax(*sb, *pb, n_kv);
    dev.attn_vsum(*pb, *vb, *ob, head_dim, n_kv);
    std::vector<float> got_o(hd);
    dev.get(*ob, got_o.data(), 0, ob->size);
    const double rel_o = compare(got_o, out_ref);
    ok &= rel_o < 1e-3;

    // negative control: a 5%-of-scale perturbation must exceed the tolerance.
    double mag = 0.0;
    for (float v : out_ref) { mag = std::fmax(mag, std::fabs(double(v))); }
    std::vector<float> bad = got_o;
    bad[0] = float(double(bad[0]) + 0.05 * mag + 1e-3);
    const double rel_bad = compare(bad, out_ref);
    ok &= rel_bad > 1e-3;

    printf("  %-12s attn     hd=%-4d n_kv=%-4d scores %.3g  out %.3g  negctl %.3g  %s\n",
           label, head_dim, n_kv, rel_s, rel_o, rel_bad, ok ? "OK" : "MISMATCH");
    return ok;
}

int main(int argc, char ** argv) {
    const std::string fixture =
#ifdef _WIN32
        "nw_core_fixture.gguf";
#else
        "/tmp/nw_core_fixture.gguf";
#endif
    std::vector<std::vector<uint8_t>> blobs;
    if (!write_fixture(fixture, blobs)) {
        fprintf(stderr, "cannot write fixture\n");
        return 2;
    }

    Gguf g;
    std::string err;
    if (!g.load(fixture, err)) {
        fprintf(stderr, "reader failed: %s\n", err.c_str());
        return 2;
    }
    uint32_t bc = 0;
    g.meta_u32("llama.block_count", &bc);
    printf("fixture: arch=%s block_count=%u data_base=%llu tensors=%zu\n",
           g.arch.c_str(), bc, (unsigned long long)g.data_base, g.tensors.size());
    if (g.arch != "llama" || bc != 4 || g.tensors.size() != kFixtureCount) {
        printf("  reader: MISMATCH\n");
        return 1;
    }
    for (size_t i = 0; i < kFixtureCount; i++) {
        if (!g.find(kFixture[i].name)) { printf("  reader: missing %s\n", kFixture[i].name); return 1; }
    }
    printf("  reader: OK (%zu tensors)\n", g.tensors.size());

    bool ok = true;
    printf("devices:\n");
    auto cpu = make_cpu_device();
    for (size_t i = 0; i < kFixtureCount; i++) {
        ok &= run_case(*cpu, cpu->name().c_str(), kFixture[i].type, kK, kN, blobs[i].data());
    }

    std::string glerr;
    auto gl = make_gl_device(glerr);
    if (!gl) {
        printf("  GL device unavailable: %s\n", glerr.c_str());
        return ok ? 0 : 1;
    }
    // NW_GL_LUT=lut replaces the packed-weight GEMV with the LUT scheme, so the
    // packed cases are skipped: their reference is the exact activation, which
    // the LUT scheme deliberately does not use.
    const char * lutm = getenv("NW_GL_LUT");
    const bool lut_on = (lutm && std::strcmp(lutm, "lut") == 0);
    if (!lut_on) {
        for (size_t i = 0; i < kFixtureCount; i++) {
            ok &= run_case(*gl, gl->name().c_str(), kFixture[i].type, kK, kN, blobs[i].data());
        }
    }

    // rowwise ops, both devices, at a realistic hidden size
    printf("ops:\n");
    ok &= run_op_case(*cpu, cpu->name().c_str(), 896);
    ok &= run_op_case(*gl, gl->name().c_str(), 896);

    // attention over a float KV cache (Phase 1), both devices where available
    printf("attention:\n");
    ok &= run_attention_case(*cpu, cpu->name().c_str(), 64, 48);
    if (gl->attention_available()) {
        ok &= run_attention_case(*gl, gl->name().c_str(), 64, 48);
    } else {
        printf("  %-12s attn     skipped: not implemented on this device's path\n", gl->name().c_str());
    }

    // LUT path: judged against the quantized-activation reference, because that
    // is what the scheme actually computes.
    if (lut_on) {
        printf("lut (reference uses the quantized activation):\n");
        for (size_t i = 0; i < kFixtureCount; i++) {
            ok &= run_lut_case(*gl, gl->name().c_str(), kFixture[i].type, kK, kN, blobs[i].data());
        }
    }

    if (argc > 1) {
        Gguf real;
        std::string e2;
        if (!real.load(argv[1], e2)) {
            printf("real model %s: %s\n", argv[1], e2.c_str());
        } else {
            uint32_t real_bc = 0;
            real.meta_u32(real.arch + ".block_count", &real_bc);
            printf("real model %s: arch=%s block_count=%u tensors=%zu\n",
                   argv[1], real.arch.c_str(), real_bc, real.tensors.size());
            int ran = 0;
            for (const auto & t : real.tensors) {
                if (t.type != Type::Q4_K && t.type != Type::Q5_K && t.type != Type::Q6_K) { continue; }
                if (t.n_dims < 2) { continue; }
                const int K = int(t.dims[0]);
                const int N = int(t.dims[1]);
                if (N > 1024) { continue; }
                if (ran++ >= 2) { break; }         // a couple of real tensors is enough
                printf("  %s\n", t.name.c_str());
                ok &= run_case(*cpu, "  cpu", t.type, K, N, real.data(t));
                ok &= run_case(*gl,   "  gl",  t.type, K, N, real.data(t));
            }
        }
    }

    printf("%s\n", ok ? "ALL OK" : "FAILED");
    return ok ? 0 : 1;
}
