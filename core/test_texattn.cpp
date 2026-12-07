// Device-agreement test for the device-resident attention ops (the _mh family).
//
// The original run_attention_case() in test_core.cpp exercises only the
// single-head attn_scores/softmax/attn_vsum pair, which the texture path never
// implemented. Forward uses rope + attn_scores_mh + softmax_rows + attn_vsum_mh
// + copy instead. This test compares exactly those ops between CpuDevice and
// whichever GL device the host grants (NW_GL_FORCE=texture selects the pre-Pascal
// route). CPU is the oracle for these float ops.
//
//   g++ -std=c++17 -O2 -I core core/engine.cpp core/test_texattn.cpp -o nw-test-texattn -ldl

#include "engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace nw;

static bool compare(const std::vector<float> & got, const std::vector<float> & ref) {
    double worst = 0.0, mx = 0.0;
    for (size_t i = 0; i < ref.size(); i++) {
        worst = std::fmax(worst, std::fabs(double(got[i]) - double(ref[i])));
        mx = std::fmax(mx, std::fabs(double(ref[i])));
    }
    return mx > 0.0 ? (worst / mx < 1e-3) : (worst < 1e-6);
}

static void dump(const char * label, const std::vector<float> & v, int n = 4) {
    printf("    %s:", label);
    for (int i = 0; i < n && i < (int)v.size(); i++) { printf(" %.6g", v[i]); }
    printf("\n");
}

static std::vector<float> read(Device & d, const DeviceBuffer & b) {
    std::vector<float> v(b.size / 4);
    d.get(b, v.data(), 0, b.size);
    return v;
}

int main() {
    std::string err;
    auto cpu = make_cpu_device();
    auto gl = make_gl_device(err);
    if (!cpu || !gl) { printf("device init failed: %s\n", err.c_str()); return 2; }

    const int nh = 4, nkv_h = 2, hpk = nh / nkv_h, hd = 8;
    const int nkv = 6, kvs = nkv_h * hd;
    const size_t qn = size_t(nh * hd), kn = size_t(nkv * kvs);

    std::vector<float> q(qn), kc(kn), vc(kn), xs(qn);
    for (size_t i = 0; i < qn; i++) { q[i] = std::sin(float(i) * 0.31f); xs[i] = q[i]; }
    for (size_t i = 0; i < kn; i++) {
        kc[i] = std::sin(float(i * 7 + 1) * 0.23f);
        vc[i] = std::cos(float(i * 5 + 3) * 0.19f);
    }

    bool ok = true;
    struct Case {
        const char * name;
        bool (*run)(Device &, const std::vector<float> &, const std::vector<float> &,
                    const std::vector<float> &, int, int, int, int, int, int, float);
    };

    // One helper per op; each returns agreement between CPU and the device.
    auto rope_case = [&](Device & d) {
        auto b = d.alloc(qn * 4); d.set(*b, xs.data(), 0, b->size);
        d.rope(*b, nh, hd, 3, 10000.0f);
        return read(d, *b);
    };
    {
        auto a = rope_case(*cpu), b = rope_case(*gl);
        bool p = compare(b, a); ok &= p;
        printf("  rope            %s\n", p ? "OK" : "MISMATCH");
        if (!p) { dump("cpu", a); dump("gl ", b); }
    }

    auto scores_case = [&](Device & d) {
        auto qb = d.alloc(qn * 4), kb = d.alloc(kn * 4), sb = d.alloc(size_t(nh * nkv) * 4);
        d.set(*qb, q.data(), 0, qb->size); d.set(*kb, kc.data(), 0, kb->size);
        d.attn_scores_mh(*qb, *kb, *sb, nh, hpk, hd, nkv, kvs, 0.125f);
        return read(d, *sb);
    };
    std::vector<float> scores_ref;
    {
        auto a = scores_case(*cpu), b = scores_case(*gl);
        scores_ref = a;
        bool p = compare(b, a); ok &= p;
        printf("  attn_scores_mh  %s\n", p ? "OK" : "MISMATCH");
        if (!p) { dump("cpu", a); dump("gl ", b); }
    }

    auto sm_case = [&](Device & d) {
        auto xb = d.alloc(size_t(nh * nkv) * 4), yb = d.alloc(size_t(nh * nkv) * 4);
        d.set(*xb, scores_ref.data(), 0, xb->size);
        d.softmax_rows(*xb, *yb, nh, nkv);
        return read(d, *yb);
    };
    std::vector<float> probs_ref;
    {
        auto a = sm_case(*cpu), b = sm_case(*gl);
        probs_ref = a;
        bool p = compare(b, a); ok &= p;
        printf("  softmax_rows    %s\n", p ? "OK" : "MISMATCH");
        if (!p) { dump("cpu", a); dump("gl ", b); }
    }

    auto vsum_case = [&](Device & d) {
        auto pb = d.alloc(size_t(nh * nkv) * 4), vb = d.alloc(kn * 4), ob = d.alloc(qn * 4);
        d.set(*pb, probs_ref.data(), 0, pb->size); d.set(*vb, vc.data(), 0, vb->size);
        d.attn_vsum_mh(*pb, *vb, *ob, nh, hpk, hd, nkv, kvs);
        return read(d, *ob);
    };
    {
        auto a = vsum_case(*cpu), b = vsum_case(*gl);
        bool p = compare(b, a); ok &= p;
        printf("  attn_vsum_mh    %s\n", p ? "OK" : "MISMATCH");
        if (!p) { dump("cpu", a); dump("gl ", b); }
    }

    {
        auto a = cpu->alloc(qn * 4), b = gl->alloc(qn * 4);
        auto dst_a = cpu->alloc(qn * 4), dst_b = gl->alloc(qn * 4);
        cpu->set(*a, q.data(), 0, a->size); gl->set(*b, q.data(), 0, b->size);
        cpu->copy(*dst_a, 0, *a, 0, qn * 4); gl->copy(*dst_b, 0, *b, 0, qn * 4);
        bool p = compare(read(*cpu, *dst_a), read(*gl, *dst_b)); ok &= p;
        printf("  copy            %s\n", p ? "OK" : "MISMATCH");
    }

    // gemv_acc: forward folds both residual adds into the projections. The
    // texture route has no accumulate shader mode, so it computes into scratch
    // and adds -- a path no fixture test covered until this one.
    {
        const int K = 32, N = 8;
        std::vector<float> w(size_t(N * K));
        for (size_t i = 0; i < w.size(); i++) { w[i] = std::sin(float(i) * 0.17f); }
        std::vector<float> x = std::vector<float>(size_t(K));
        for (int i = 0; i < K; i++) { x[i] = std::cos(float(i) * 0.29f); }
        std::vector<float> y0 = std::vector<float>(size_t(N));
        for (int i = 0; i < N; i++) { y0[i] = 0.5f * float(i); }

        auto run_acc = [&](Device & d) {
            auto wc = d.pack_weights(Type::F32, reinterpret_cast<const uint8_t *>(w.data()), K, N, err);
            if (!wc) { printf("  gemv_acc pack failed: %s\n", err.c_str()); return std::vector<float>(); }
            std::string se;
            if (!d.set_resident(*wc, 0, N, se)) { printf("  gemv_acc resident failed: %s\n", se.c_str()); return std::vector<float>(); }
            auto xb = d.alloc(size_t(K) * 4), yb = d.alloc(size_t(N) * 4);
            d.set(*xb, x.data(), 0, xb->size); d.set(*yb, y0.data(), 0, yb->size);
            d.gemv_acc(*wc, 0, N, *xb, *yb);
            return read(d, *yb);
        };
        auto a = run_acc(*cpu), b = run_acc(*gl);
        bool p = !a.empty() && compare(b, a); ok &= p;
        printf("  gemv_acc        %s\n", p ? "OK" : "MISMATCH");
        if (!p) { dump("cpu", a); dump("gl ", b); }
    }

    // silu_mul: MLP intermediate, mode 5 of the two-input shader.
    {
        const int n = 64;
        std::vector<float> g = std::vector<float>(size_t(n)), u = std::vector<float>(size_t(n));
        for (int i = 0; i < n; i++) { g[i] = std::sin(float(i) * 0.13f); u[i] = std::cos(float(i) * 0.07f); }
        auto run_sm = [&](Device & d) {
            auto gb = d.alloc(size_t(n) * 4), ub = d.alloc(size_t(n) * 4), ob = d.alloc(size_t(n) * 4);
            d.set(*gb, g.data(), 0, gb->size); d.set(*ub, u.data(), 0, ub->size);
            d.silu_mul(*gb, *ub, *ob, n);
            return read(d, *ob);
        };
        auto a = run_sm(*cpu), b = run_sm(*gl);
        bool p = compare(b, a); ok &= p;
        printf("  silu_mul        %s\n", p ? "OK" : "MISMATCH");
        if (!p) { dump("cpu", a); dump("gl ", b); }
    }

    printf("%s\n", ok ? "ALL OK" : "FAILED");
    return ok ? 0 : 1;
}
