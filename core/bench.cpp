// Engine throughput: what is one token's worth of GEMV work worth?
//
//   ./nw-bench <model.gguf> [iterations]
//
// Packs and runs every weight tensor through both devices, then reports the
// whole-model totals. Summing the per-tensor GEMV times is the decode-step cost
// minus the norms/softmax/attention that do not exist yet, so the tokens/s
// figure is an upper bound for the engine as it stands.
//
// Note the CPU device is a scalar correctness reference, not a tuned baseline.
// The number to beat is whatever the machine's real runtime does (the README
// records llama.cpp on this box); beating our own scalar loop is necessary but
// not sufficient.

#include "engine.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// JSON string values must escape the characters that would otherwise end the
// string or form an invalid escape. Without this a Windows path such as
// E:\NeuroWare-dev\model.gguf writes `"E:\NeuroWare-dev\..."`, where \N is not a
// legal JSON escape and the whole report fails to parse. Linux got away with it
// only because the path was relative and used forward slashes.
static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out += c;      break;
        }
    }
    return out;
}

#ifdef _WIN32
// windows.h defines min/max as macros, which turns std::min/std::max into a
// syntax error on MSVC. Define NOMINMAX before the include so the std:: forms
// survive; mingw does not need this but ignores it.
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <unistd.h>
#endif

using namespace nw;

// ---------------------------------------------------------------------------
// machine identity. Two hosts with very different layouts are only comparable
// if the report says what it ran on.
// ---------------------------------------------------------------------------

static std::string host_name() {
#ifdef _WIN32
    char h[256] = {0};
    DWORD n = sizeof(h) - 1;
    if (!GetComputerNameA(h, &n)) { return "unknown"; }
    return std::string(h);
#else
    char h[256] = {0};
    if (gethostname(h, sizeof(h) - 1) != 0) { return "unknown"; }
    return std::string(h);
#endif
}

static std::string cpu_model() {
#ifdef _WIN32
    // No /proc on Windows; the processor name is in the registry.
    HKEY k = nullptr;
    if (RegOpenKeyExA(HKEY_LOCAL_MACHINE,
                      "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                      0, KEY_READ, &k) != ERROR_SUCCESS) { return "unknown"; }
    char buf[512] = {0};
    DWORD n = sizeof(buf) - 1;
    const LONG r = RegQueryValueExA(k, "ProcessorNameString", nullptr, nullptr,
                                    reinterpret_cast<LPBYTE>(buf), &n);
    RegCloseKey(k);
    if (r != ERROR_SUCCESS) { return "unknown"; }
    std::string s(buf);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) { s.pop_back(); }
    return s.empty() ? "unknown" : s;
#else
    FILE * f = fopen("/proc/cpuinfo", "r");
    if (!f) { return "unknown"; }
    char line[512];
    std::string out = "unknown";
    while (fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "model name", 10) == 0) {
            const char * c = std::strchr(line, ':');
            if (c) {
                out = c + 1;
                while (!out.empty() && (out.front() == ' ' || out.front() == '\t')) { out.erase(out.begin()); }
                while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) { out.pop_back(); }
            }
            break;
        }
    }
    fclose(f);
    return out;
#endif
}

static void print_machine() {
    printf("machine\n");
    printf("  host    %s\n", host_name().c_str());
    printf("  cpu     %s\n", cpu_model().c_str());
    printf("  kernel  ");
#ifdef _WIN32
    // No uname. GetVersion is manifest-gated, so read the version straight
    // from the registry: CurrentMajorVersionNumber / CurrentMinorVersionNumber
    // / CurrentBuildNumber (absent on older releases; fall back to GetVersion).
    HKEY k = nullptr;
    if (RegOpenKeyExA(HKEY_LOCAL_MACHINE, "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion",
                      0, KEY_READ, &k) == ERROR_SUCCESS) {
        DWORD maj = 0, min = 0, build = 0;
        DWORD sz = sizeof(DWORD);
        RegQueryValueExA(k, "CurrentMajorVersionNumber", nullptr, nullptr,
                         reinterpret_cast<LPBYTE>(&maj), &sz);
        sz = sizeof(DWORD);
        RegQueryValueExA(k, "CurrentMinorVersionNumber", nullptr, nullptr,
                         reinterpret_cast<LPBYTE>(&min), &sz);
        char b[64] = {0};
        sz = sizeof(b) - 1;
        RegQueryValueExA(k, "CurrentBuildNumber", nullptr, nullptr,
                         reinterpret_cast<LPBYTE>(b), &sz);
        RegCloseKey(k);
        build = b[0] ? (DWORD)atoi(b) : 0;
        if (maj || min) {
            printf("Windows %lu.%lu (build %lu)\n", (unsigned long)maj,
                   (unsigned long)min, (unsigned long)build);
        }
    }
    if (!k) {
        const DWORD v = GetVersion();
        printf("Windows %lu.%lu (build %lu)\n",
               (unsigned long)(v & 0xFF), (unsigned long)((v >> 8) & 0xFF),
               (unsigned long)((v >> 16) & 0xFFFFu));
    }
#else
    fflush(stdout);
    FILE * u = popen("uname -r", "r");
    if (u) {
        char b[256];
        if (fgets(b, sizeof(b), u)) { printf("%s", b); }
        pclose(u);
    } else { printf("\n"); }
#endif
}

static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <model.gguf> [iterations]\n", argv[0]); return 2; }
    const int iters = argc > 2 && argv[2][0] != '-' ? atoi(argv[2]) : 3;
    const char * save = nullptr;
    // --cpu: measure the CPU device only. Also the automatic fallback when the
    // GL device cannot initialise, so a headless/CPU-only host still gets a
    // throughput number instead of a refusal.
    bool cpu_only = false;
    for (int i = 2; i < argc; i++) {
        if (std::strcmp(argv[i], "--save") == 0 && i + 1 < argc) { save = argv[i + 1]; }
        if (std::strcmp(argv[i], "--cpu") == 0) { cpu_only = true; }
    }

    print_machine();

    Gguf g;
    std::string err;
    if (!g.load(argv[1], err)) { fprintf(stderr, "load: %s\n", err.c_str()); return 2; }
    printf("model %s  arch=%s  tensors=%zu\n", argv[1], g.arch.c_str(), g.tensors.size());

    auto cpu = make_cpu_device();
    std::string glerr;
    auto gl = make_gl_device(glerr);
    if (!gl) {
        printf("  device  GL unavailable: %s\n", glerr.c_str());
        printf("          continuing on the CPU device only\n");
        cpu_only = true;
    } else {
        printf("  device  %s\n", gl->info().c_str());
        if (cpu_only) { printf("          --cpu given: skipping the GL measurements\n"); }
    }

    // calibration: separate a plain host memcpy from a host->device upload of
    // the same size. This tells us whether the slow "pack" numbers above are
    // the repack or the link. Skipped on a CPU-only run.
    if (!cpu_only) {
        const size_t cal_mb = 128;
        const size_t bytes = cal_mb * 1024 * 1024;
        std::vector<uint8_t> src(bytes);
        for (size_t i = 0; i < bytes; i += 4096) { src[i] = uint8_t(i); }
        std::vector<uint8_t> dst(bytes);

        double best_cp = 1e30, best_up = 1e30, best_mp = 1e30;
        for (int i = 0; i < 3; i++) {
            double t0 = now_s();
            std::memcpy(dst.data(), src.data(), bytes);
            double t1 = now_s();
            if (t1 - t0 < best_cp) { best_cp = t1 - t0; }

            auto b = gl->alloc(bytes);
            t0 = now_s();
            gl->set(*b, src.data(), 0, bytes);
            t1 = now_s();
            if (t1 - t0 < best_up) { best_up = t1 - t0; }

            // mapped-write upload, and a streaming-usage buffer for comparison
            auto bs = gl->alloc(bytes);
            t0 = now_s();
            gl->set_fast(*bs, src.data(), 0, bytes);
            t1 = now_s();
            if (t1 - t0 < best_mp) { best_mp = t1 - t0; }
            (void)bs;
        }
        printf("calibration (%zu MB): host memcpy %.1f GB/s   subdata %.1f GB/s   mapped %.1f GB/s\n\n",
               cal_mb, double(bytes) / best_cp / 1e9,
               double(bytes) / best_up / 1e9, double(bytes) / best_mp / 1e9);
        // tiled back-to-back: upload, dispatch, upload the same buffer again
        {
            auto b = gl->alloc(64 * 1024 * 1024);
            auto x = gl->alloc(4 * 1024 * 1024);
            auto y = gl->alloc(4 * 1024 * 1024);
            double best = 1e30;
            for (int i = 0; i < 3; i++) {
                const double t0 = now_s();
                for (int t = 0; t < 8; t++) {
                    gl->set_fast(*b, src.data(), 0, 64 * 1024 * 1024);
                }
                const double t1 = now_s();
                if (t1 - t0 < best) { best = t1 - t0; }
            }
            printf("tiled upload, 8 x 64 MB back-to-back: %.1f GB/s\n\n",
                   double(8 * 64 * 1024 * 1024) / best / 1e9);
            (void)x; (void)y;
        }
    }

    // one shared input vector, sized to the widest row we will meet
    int maxK = 0;
    for (const auto & t : g.tensors) {
        if (t.n_dims >= 1) { maxK = std::max(maxK, int(t.dims[0])); }
    }
    std::vector<float> x; x.resize(size_t(maxK));
    for (int k = 0; k < maxK; k++) { x[k] = std::sin(float(k) * 0.11f); }

    if (cpu_only) {
        printf("\n%-26s %-6s %6s %6s %9s %8s %8s %8s %8s\n",
               "tensor", "type", "K", "N", "MB", "cpu_ms", "-", "-", "-");
    } else {
        printf("\n%-26s %-6s %6s %6s %9s %8s %8s %8s %8s\n",
               "tensor", "type", "K", "N", "MB", "cpu_ms", "res_ms", "str_ms", "str_GB/s");
    }
    double tot_cpu = 0.0, tot_gl = 0.0, tot_stream = 0.0, tot_bytes = 0.0;
    for (const auto & t : g.tensors) {
        if (t.n_dims < 2) { continue; }
        const int K = int(t.dims[0]);
        const int N = int(t.dims[1]);
        if (K > maxK) { continue; }
        const uint8_t * src = g.data(t);

        std::string e2;
        auto wc = cpu->pack_weights(t.type, src, K, N, e2);
        std::unique_ptr<WeightMatrix> wg;
        if (!cpu_only) { wg = gl->pack_weights(t.type, src, K, N, e2); }
        if (!wc || (!cpu_only && !wg)) {
            printf("%-26s pack failed (%s)\n", t.name.c_str(), e2.c_str());
            continue;
        }
        cpu->set_resident(*wc, 0, N, e2);
        if (!cpu_only && !gl->set_resident(*wg, 0, N, e2)) {
            printf("%-26s resident failed (%s)\n", t.name.c_str(), e2.c_str());
            continue;
        }
        // each device needs its own buffers: CpuDevice reads .host, GlDevice .bo
        auto xc = cpu->alloc(size_t(maxK) * 4);
        auto yc = cpu->alloc(size_t(N) * 4);
        cpu->set(*xc, x.data(), 0, xc->size);
        cpu->set(*yc, x.data(), 0, 0);
        std::unique_ptr<DeviceBuffer> xg, yg;
        if (!cpu_only) {
            xg = gl->alloc(size_t(maxK) * 4);
            yg = gl->alloc(size_t(N) * 4);
            gl->set(*xg, x.data(), 0, xg->size);
        }
        std::vector<float> scratch; scratch.resize(size_t(N));

        auto time_it = [&](Device & d, const WeightMatrix & w, bool use_gl) {
            DeviceBuffer & xb = use_gl ? *xg : *xc;
            DeviceBuffer & yb = use_gl ? *yg : *yc;
            double best = 1e30;
            for (int i = 0; i < iters; i++) {
                const double t0 = now_s();
                d.gemv(w, 0, N, xb, yb);
                if (use_gl) {
                    // the shader is async; read back to force completion
                    gl->get(yb, scratch.data(), 0, yb.size);
                }
                const double t1 = now_s();
                if (t1 - t0 < best) { best = t1 - t0; }
            }
            return best;
        };

        const double c = time_it(*cpu, *wc, false);
        const double l = cpu_only ? 0.0 : time_it(*gl, *wg, true);

        // Validate the *resident* result here, before the streaming loop below
        // overwrites the same output buffer -- checking afterwards would only
        // ever validate the streamed path and miss a broken resident one.
        if (!cpu_only) {
            gl->gemv(*wg, 0, N, *xg, *yg);
            const size_t nn = size_t(N);
            std::vector<float> rc(nn), rg(nn);
            cpu->get(*yc, rc.data(), 0, yc->size);
            gl->get(*yg, rg.data(), 0, yg->size);
            double worst = 0.0, scale = 0.0;
            for (int n = 0; n < N; n++) {
                const double d = rc[n] - rg[n];
                const double ad = d < 0 ? -d : d;
                if (ad > worst) { worst = ad; }
                const double a = rc[n] < 0 ? -double(rc[n]) : double(rc[n]);
                if (a > scale) { scale = a; }
            }
            const double rel = worst / (scale + 1e-9);
            if (rel > 1e-3) {
                printf("   ^ MISMATCH rel %.3g (worst %.6g, scale %.6g)\n",
                       rel, worst, scale);
            }
        }

        // streaming: repack once on the host, then per token upload tiles and
        // compute them. This is the cold-weight path for a model that does not
        // fit in device memory.
        double best_stream = 1e30;
        if (!cpu_only) {
            const double prep_s = [&]() {
                const double t0 = now_s();
                if (!gl->prepare_streaming(*wg, e2)) { return -1.0; }
                return now_s() - t0;
            }();
            const int tile_rows = std::max(1, N / 8);
            if (prep_s >= 0) {
                for (int i = 0; i < iters; i++) {
                    const double t0 = now_s();
                    for (int r0 = 0; r0 < N; r0 += tile_rows) {
                        const int r1 = std::min(N, r0 + tile_rows);
                        gl->set_resident(*wg, r0, r1, e2);
                        gl->gemv(*wg, r0, r1 - r0, *xg, *yg);
                    }
                    gl->get(*yg, scratch.data(), 0, yg->size);
                    const double t1 = now_s();
                    if (t1 - t0 < best_stream) { best_stream = t1 - t0; }
                }
            }
        }

        tot_cpu += c;
        tot_gl += l;
        tot_stream += best_stream;
        tot_bytes += double(t.nbytes);
        if (cpu_only) {
            printf("%-26s %-6s %6d %6d %9.1f %8.2f %8s %8s %8s\n",
                   t.name.c_str(), type_name(t.type), K, N, double(t.nbytes) / 1e6,
                   c * 1e3, "-", "-", "-");
        } else {
            printf("%-26s %-6s %6d %6d %9.1f %8.2f %8.2f %8.2f %8.1f\n",
                   t.name.c_str(), type_name(t.type), K, N, double(t.nbytes) / 1e6,
                   c * 1e3, l * 1e3, best_stream * 1e3,
                   best_stream > 0 ? double(t.nbytes) / best_stream / 1e9 : 0.0);
        }
    }

    printf("\nwhole model: %.1f MB of weights\n", tot_bytes / 1e6);
    printf("  cpu (resident, scalar ref) %.3f s/token -> %.2f t/s\n", tot_cpu, 1.0 / tot_cpu);
    if (cpu_only) {
        printf("  gl  not measured (CPU-only run)\n");
    } else {
        printf("  gl  resident               %.3f s/token -> %.2f t/s\n", tot_gl, 1.0 / tot_gl);
        printf("  gl  streamed               %.3f s/token -> %.2f t/s  (%.1f GB/s)\n",
               tot_stream, 1.0 / tot_stream, tot_bytes / tot_stream / 1e9);
    }
    printf("\nUpper bounds: norms, softmax, attention and sampling are not implemented.\n");

    if (save) {
        FILE * f = fopen(save, "w");
        if (!f) { fprintf(stderr, "cannot write %s\n", save); return 1; }
        fprintf(f, "{\n");
        fprintf(f, "  \"host\": \"%s\",\n", json_escape(host_name()).c_str());
        fprintf(f, "  \"cpu\": \"%s\",\n", json_escape(cpu_model()).c_str());
        if (cpu_only) {
            fprintf(f, "  \"device\": null,\n");
        } else {
            fprintf(f, "  \"device\": \"%s\",\n", json_escape(gl->info()).c_str());
        }
        fprintf(f, "  \"model\": \"%s\",\n", json_escape(argv[1]).c_str());
        fprintf(f, "  \"weights_mb\": %.1f,\n", tot_bytes / 1e6);
        fprintf(f, "  \"cpu_s_per_token\": %.6f,\n", tot_cpu);
        fprintf(f, "  \"cpu_tps_upper\": %.2f,\n", 1.0 / tot_cpu);
        if (cpu_only) {
            fprintf(f, "  \"gl_resident_s_per_token\": null,\n");
            fprintf(f, "  \"gl_streamed_s_per_token\": null,\n");
            fprintf(f, "  \"gl_resident_tps_upper\": null,\n");
            fprintf(f, "  \"gl_streamed_tps_upper\": null\n");
        } else {
            fprintf(f, "  \"gl_resident_s_per_token\": %.6f,\n", tot_gl);
            fprintf(f, "  \"gl_streamed_s_per_token\": %.6f,\n", tot_stream);
            fprintf(f, "  \"gl_resident_tps_upper\": %.2f,\n", 1.0 / tot_gl);
            fprintf(f, "  \"gl_streamed_tps_upper\": %.2f\n", 1.0 / tot_stream);
        }
        fprintf(f, "}\n");
        fclose(f);
        printf("wrote %s\n", save);
    }
    return 0;
}
