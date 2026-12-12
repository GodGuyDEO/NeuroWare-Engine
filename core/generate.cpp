// End-to-end text generation: prompt TEXT in, generated TEXT out.
//
//   nw-generate <model.gguf> "<prompt>" [--n 32] [--temp 0.8] [--top-k 40]
//              [--top-p 0.95] [--seed 1] [--ctx 2048] [--tokens]
//
// This is the whole stack wired together - tokenizer -> prefill -> incremental
// decode -> sampling -> detokenize - and the first binary that can be compared
// head-to-head with llama.cpp on an identical prompt.
#include "forward.h"
#include "tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static void usage() {
    fprintf(stderr,
            "usage: nw-generate <model.gguf> \"<prompt>\" [--n 32] [--temp 0.8] "
            "[--top-k 40] [--top-p 0.95] [--seed 1] [--ctx 2048] [--tokens] [--cpu]\n");
}

int main(int argc, char ** argv) {
    if (argc < 3) { usage(); return 2; }
    int n_gen = 32;
    nw::SampleOpts opts;
    long long seed = 0;
    int ctx = 0;                       // 0 => take it from the GGUF
    bool show_tokens = false;
    int topn = 0;                      // >0 => print the top-N logits at each step
    int force_cpu = false;
    int force_cuda = 0;
    std::vector<std::string> positional;
    for (int i = 1; i < argc; i++) {
        const char * a = argv[i];
        auto val = [&](const char * name) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", name); exit(2); }
            return argv[++i];
        };
        if (!strcmp(a, "--n")) { n_gen = atoi(val("--n")); }
        else if (!strcmp(a, "--temp")) { opts.temperature = float(atof(val("--temp"))); }
        else if (!strcmp(a, "--top-k")) { opts.top_k = atoi(val("--top-k")); }
        else if (!strcmp(a, "--top-p")) { opts.top_p = float(atof(val("--top-p"))); }
        else if (!strcmp(a, "--seed")) { seed = atoll(val("--seed")); }
        else if (!strcmp(a, "--ctx")) { ctx = atoi(val("--ctx")); }
        else if (!strcmp(a, "--topn")) { topn = atoi(val("--topn")); }
        else if (!strcmp(a, "--tokens")) { show_tokens = true; }
        else if (!strcmp(a, "--cpu")) { force_cpu = true; }
        else if (!strcmp(a, "--cuda")) { force_cuda = 1; }
        else if (a[0] == '-') { fprintf(stderr, "unknown flag %s\n", a); return 2; }
        else { positional.emplace_back(a); }
    }
    if (positional.size() != 2) { usage(); return 2; }
    const std::string model = positional[0];
    const std::string prompt = positional[1];
    if (n_gen <= 0) { fprintf(stderr, "--n must be > 0\n"); return 2; }

    nw::Gguf g; std::string err;
    if (!g.load(model, err)) { fprintf(stderr, "gguf: %s\n", err.c_str()); return 2; }
    if (ctx <= 0) {
        const std::string key = g.arch + ".context_length";
        ctx = g.u32_meta.count(key) ? int(g.u32_meta.at(key)) : 2048;
    }

    nw::Tokenizer tok;
    if (!tok.load(g, err)) { fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 2; }

    std::unique_ptr<nw::Device> dev;
    if (force_cpu) { dev = nw::make_cpu_device(); }
    else if (force_cuda) { dev = nw::make_cuda_device(0); if (!dev) { fprintf(stderr, "CUDA: %s\n", err.c_str()); return 2; } }
    else { dev = nw::make_gl_device(err); if (!dev) { fprintf(stderr, "GL: %s\n", err.c_str()); return 2; } }

    nw::Forward f(*dev, g);
    const double t_load0 = now_s();
    if (!f.load(ctx, err)) { fprintf(stderr, "load: %s\n", err.c_str()); return 2; }
    const double t_load = now_s() - t_load0;

    printf("device      : %s\n", dev->info().c_str());
    printf("arch        : %s  layers=%d embd=%d heads=%d/%d vocab=%d\n",
           g.arch.c_str(), f.n_layer, f.n_embd, f.n_head, f.n_kv_head, f.n_vocab);
    printf("pretokenizer: %s  weight load %.2f s  ctx=%d\n",
           tok.pretokenizer(), t_load, ctx);

    // ---- tokenize --------------------------------------------------------
    const double t_tok0 = now_s();
    std::vector<int> ids = tok.encode(prompt);
    const double t_tok = now_s() - t_tok0;
    if (ids.empty()) { fprintf(stderr, "prompt tokenized to nothing\n"); return 2; }
    const int eos = g.u32_meta.count("tokenizer.ggml.eos_token_id")
                        ? int(g.u32_meta.at("tokenizer.ggml.eos_token_id")) : -1;
    if (show_tokens) {
        printf("prompt ids  :");
        for (int t : ids) { printf(" %d", t); }
        printf("\n");
    }
    // Round-trip the content ids (the engine may prepend a BOS that is not part
    // of the prompt text); compare decode/re-encode, not the raw string.
    const int bos = g.u32_meta.count("tokenizer.ggml.bos_token_id")
                        ? int(g.u32_meta.at("tokenizer.ggml.bos_token_id")) : -1;
    std::vector<int> content = ids;
    if (!content.empty() && bos >= 0 && content.front() == bos) content.erase(content.begin());
    const std::string dec = tok.decode(content);
    const bool rt_ok = (dec == prompt) && (tok.encode(dec) == ids);
    printf("prompt      : %zu tokens  (%.1f ms, round-trip %s)\n",
           ids.size(), t_tok * 1e3, rt_ok ? "exact" : "LOSSY");

    // ---- prefill + decode loop ------------------------------------------
    const bool dev_am = force_cuda && (opts.temperature <= 0.0f) && (topn <= 0) &&
                        (std::getenv("NW_FORCE_HOST_SAMPLE") == nullptr);
    if (seed) { opts.rng_seed = uint64_t(seed); }
    std::vector<int> out;
    std::string text;
    double t_gen = 0.0, t_pre = 0.0;
    // Print the top-N of every step's logits, so a divergence from another
    // engine can be located by POSITION rather than guessed at.
    auto emit_top = [&](const std::vector<float> & lg, int step) {
        if (topn <= 0 || lg.empty()) { return; }
        std::vector<int> idx(lg.size());
        for (size_t i = 0; i < idx.size(); i++) { idx[i] = int(i); }
        std::partial_sort(idx.begin(), idx.begin() + std::min<int>(topn, int(idx.size())),
                          idx.end(), [&](int a, int b) { return lg[size_t(a)] > lg[size_t(b)]; });
        printf("top%d step %-3d:", topn, step);
        for (int k = 0; k < std::min<int>(topn, int(idx.size())); k++) {
            printf(" %d(%.3f)", idx[k], lg[size_t(idx[k])]);
        }
        printf("\n");
    };
    const double t_gen0 = now_s();
    // Wall-clock split of the decode loop, so the forward's own accounting can be
    // reconciled against what the user actually waits for.
    double t_step = 0.0, t_sample = 0.0;
    int step_no = 0;
    int nx = -1;
    if (dev_am) {
        // Greedy, no top-N: device-side argmax, 4-byte result, no 608 KB logits D2H.
        const double _p0 = now_s();
        if (!f.prefill_argmax(ids, nx, err)) { fprintf(stderr, "prefill: %s\n", err.c_str()); return 2; }
        t_pre = now_s() - _p0;
        out.push_back(nx);
        while (int(out.size()) < n_gen && nx != eos) {
            if (int(out.size()) >= n_gen) break;
            const double _s0 = now_s();
            int nx2;
            if (!f.step_argmax(nx, nx2, err)) { fprintf(stderr, "step: %s\n", err.c_str()); return 2; }
            const double _s1 = now_s();
            nx = nx2; out.push_back(nx);
            t_step += _s1 - _s0;
        }
    } else {
        std::vector<float> logits;
        const double _p0 = now_s();
        if (!f.prefill(ids, &logits, err)) { fprintf(stderr, "prefill: %s\n", err.c_str()); return 2; }
        t_pre = now_s() - _p0;
        nx = nw::sample(logits, opts);
        while (int(out.size()) < n_gen && nx != eos) {
            emit_top(logits, step_no++);
            out.push_back(nx);
            if (int(out.size()) >= n_gen) break;
            const double _s0 = now_s();
            if (!f.step(nx, logits, err)) { fprintf(stderr, "step: %s\n", err.c_str()); return 2; }
            const double _s1 = now_s();
            nx = nw::sample(logits, opts);
            const double _s2 = now_s();
            t_step += _s1 - _s0;
            t_sample += _s2 - _s1;
        }
    }
    t_gen = now_s() - t_gen0;
    text = tok.decode(out);

    // ---- report ----------------------------------------------------------
    printf("prefill     : %.2f s (%d tokens)\n", t_pre, int(ids.size()));
    printf("generated   : %zu tokens in %.2f s -> %.2f tok/s\n",
           out.size(), t_gen, out.empty() ? 0.0 : out.size() / t_gen);
    printf("total       : %.2f s end-to-end\n", t_load + t_tok + t_pre + t_gen);
    if (std::getenv("NW_PROFILE")) {
        printf("decode split: step %.4f s (%.1f%%)  sample %.4f s (%.1f%%)  over %zu tokens\n",
               t_step, 100.0 * t_step / t_gen, t_sample, 100.0 * t_sample / t_gen, out.size());
    }
    if (show_tokens) {
        printf("output ids  :");
        for (int t : out) { printf(" %d", t); }
        printf("\n");
    }
    printf("---\n%s\n---\n", text.c_str());
    return 0;
}
