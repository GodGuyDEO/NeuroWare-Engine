// neurotop viz driver — runs a real greedy generation on a local GGUF and streams
// per-layer telemetry (activation norm + 2D projection) to a JSON snapshot that the
// neural web display polls. Paced (viz_delay_us) so the layer sweep is visible.
// llama.cpp is NOT involved; this is the NeuroWare engine's own forward pass.
#include "forward.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct FileTelemetry : nw::Telemetry {
    std::string path;
    int n_layer = 0;
    std::vector<float> norms, angles;
    int pos = 0, tok = 0, layer = 0;
    std::string op;
    std::string model;
    long emits = 0;
    FileTelemetry(std::string p, int nl) : path(std::move(p)), n_layer(nl), norms(size_t(nl), 0.0f), angles(size_t(nl), 0.0f) {}
    void emit(int p, int t, int li, const char * o, float norm, float px, float py) override {
        pos = p; tok = t; layer = li; op = o;
        if (li >= 0 && li < n_layer) { norms[size_t(li)] = norm; angles[size_t(li)] = std::atan2(py, px); }
        emits++;
        snapshot();
    }
    void snapshot() {
        std::ostringstream j;
        j << "{\"live\":true,\"model\":\"" << model << "\",\"pos\":" << pos << ",\"tok\":" << tok << ",\"layer\":" << layer
          << ",\"op\":\"" << op << "\",\"n_layer\":" << n_layer << ",\"emits\":" << emits << ",\"norms\":[";
        for (int i = 0; i < n_layer; i++) { if (i) { j << ","; } j << norms[size_t(i)]; }
        j << "],\"angles\":[";
        for (int i = 0; i < n_layer; i++) { if (i) { j << ","; } j << angles[size_t(i)]; }
        j << "]}";
        const std::string tmp = path + ".tmp";
        { std::ofstream f(tmp); f << j.str(); }
        std::rename(tmp.c_str(), path.c_str());
    }
};

static int argmax(const std::vector<float> & v) {
    int b = 0;
    for (size_t i = 1; i < v.size(); i++) { if (v[i] > v[size_t(b)]) { b = int(i); } }
    return b;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: neurotop_viz <model.gguf> [n_gen] [delay_us] [tele.json]\n"); return 2; }
    const int n_gen = argc > 2 ? atoi(argv[2]) : 24;
    const int delay = argc > 3 ? atoi(argv[3]) : 15000;
    const std::string tpath = argc > 4 ? argv[4] : "display/telemetry.json";
    nw::Gguf g; std::string err;
    if (!g.load(argv[1], err)) { fprintf(stderr, "gguf: %s\n", err.c_str()); return 2; }
    auto dev = nw::make_gl_device(err);
    if (!dev) { fprintf(stderr, "GL unavailable (%s); falling back to CPU\n", err.c_str()); dev = nw::make_cpu_device(); }
    fprintf(stderr, "device: %s\n", dev->info().c_str());
    nw::Forward f(*dev, g);
    if (!f.load(256, err)) { fprintf(stderr, "load: %s\n", err.c_str()); return 2; }
    FileTelemetry tele(tpath, f.n_layer);
    if (argc > 5) { tele.model = argv[5]; }
    else { std::string m = argv[1]; const size_t slash = m.find_last_of('/'); tele.model = (slash == std::string::npos) ? m : m.substr(slash + 1); }
    f.telemetry = &tele;
    f.viz_delay_us = delay;
    fprintf(stderr, "model=%s layers=%d embd=%d heads=%d/%d delay=%dus telemetry=%s\n",
            argv[1], f.n_layer, f.n_embd, f.n_head, f.n_kv_head, delay, tpath.c_str());
    std::vector<int> seq = {400, 1200, 9000};
    printf("prompt:"); for (int t : seq) { printf(" %d", t); } printf("\n");
    printf("generated:");
    const auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < n_gen; s++) {
        std::vector<float> logits;
        if (!f.forward(seq, logits, err)) { fprintf(stderr, "\nforward: %s\n", err.c_str()); return 2; }
        const int next = argmax(logits);
        printf(" %d", next); fflush(stdout);
        seq.push_back(next);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    printf("\n%d tokens in %.1fs (%.2f tok/s, paced for viz)\n", n_gen, sec, n_gen / sec);
    return 0;
}
