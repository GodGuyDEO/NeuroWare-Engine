// Tokenizer correctness: every fixture below is a reference tokenization captured
// from the reference implementation on the same model. Matching all of them is
// the bar; round-trip and sampling checks guard the rest of the surface.
#include "tokenizer.h"
#include "test_tokenizer_data.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace nw;

static int failures = 0;
static void check(bool cond, const std::string & what) {
    if (!cond) { printf("FAIL %s\n", what.c_str()); failures++; }
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_tokenizer <model.gguf>\n"); return 2; }

    Gguf g; std::string err;
    if (!g.load(argv[1], err)) { printf("gguf load failed: %s\n", err.c_str()); return 2; }
    printf("arch=%s tokens=%zu merges=%zu pre=%s\n",
           g.arch.c_str(), g.tok_tokens.size(), g.tok_merges.size(),
           g.tok_pre.c_str());

    Tokenizer tok;
    if (!tok.load(g, err)) { printf("tokenizer load failed: %s\n", err.c_str()); return 2; }
    printf("vocab=%d pretokenizer=%s\n", tok.n_vocab(), tok.pretokenizer());

    // Diagnostic: print the ids for a text and exit.
    std::string text;
    for (int i = 2; i < argc; i++) {
        if (std::string(argv[i]) == "--text" && i + 1 < argc) { text = argv[++i]; }
    }
    if (!text.empty()) {
        const auto ids = tok.encode(text);
        printf("ids:");
        for (int id : ids) { printf(" %d", id); }
        printf("\ndecode: %s\n", tok.decode(ids).c_str());
        return 0;
    }

    check(tok.n_vocab() == int(g.tok_tokens.size()), "vocab size matches tokens array");
    check(std::string(tok.pretokenizer() ?: "") == "qwen2", "qwen2 pretokenizer selected");

    // --- oracle fixtures ---------------------------------------------------
    int exact = 0;
    for (int i = 0; i < N_FIXTURES; i++) {
        const Fixture & fx = FIXTURES[i];
        const std::string text(fx.text.begin(), fx.text.end());
        const std::vector<int> got = tok.encode(text);
        if (got == fx.ids) { exact++; continue; }
        printf("DIFF #%d\n  text: %s\n  got :", i,
               text.size() > 48 ? std::string(text, 0, 48).c_str() : text.c_str());
        for (int v : got) { printf(" %d", v); }
        printf("\n  want:");
        for (int v : fx.ids) { printf(" %d", v); }
        printf("\n");
    }
    printf("%d/%d fixtures match the reference tokenizer\n", exact, N_FIXTURES);
    check(exact == N_FIXTURES, "all fixtures must match");

    // --- round trip --------------------------------------------------------
    int rt = 0;
    for (int i = 0; i < N_FIXTURES; i++) {
        const Fixture & fx = FIXTURES[i];
        const std::string text(fx.text.begin(), fx.text.end());
        const std::string back = tok.decode(tok.encode(text));
        if (back != text) {
            printf("ROUNDTRIP #%d: %s -> %s\n", i,
                   text.size() > 48 ? std::string(text, 0, 48).c_str() : text.c_str(),
                   back.size() > 48 ? std::string(back, 0, 48).c_str() : back.c_str());
        } else { rt++; }
    }
    printf("round-trip: %d/%d\n", rt, N_FIXTURES);
    check(rt == N_FIXTURES, "decode(encode(x)) == x");

    // --- no unknown pieces -------------------------------------------------
    bool no_unknown = true;
    for (int i = 0; i < N_FIXTURES; i++) {
        const Fixture & fx = FIXTURES[i];
        for (int id : tok.encode(std::string(fx.text.begin(), fx.text.end()))) {
            if (id < 0 || id >= tok.n_vocab()) { no_unknown = false; }
        }
    }
    check(no_unknown, "no out-of-vocab / unknown piece ids");

    // --- sampling ----------------------------------------------------------
    const std::vector<float> logits = {0.1f, 3.0f, -1.0f, 2.5f, 0.0f};
    check(sample_greedy(logits) == 1, "greedy picks the argmax");
    check(sample(logits, {}) == 1, "temperature<=0 means greedy");
    SampleOpts o; o.temperature = 1.0f; o.top_k = 2; o.rng_seed = 12345;
    int s1 = sample(logits, o), s2 = sample(logits, o);
    check(s1 == s2, "same seed => same sample");
    check(s1 == 1 || s1 == 3, "top_k=2 restricts to the two largest logits");
    SampleOpts p; p.temperature = 1.0f; p.top_p = 0.0f;   // nucleus floor
    check(sample(logits, p) >= 0, "top_p never yields an invalid id");
    printf("sample(greedy)=%d top_k2(seeded)=%d\n", sample_greedy(logits), s1);

    // --- error path: a GGUF with no tokenizer block ------------------------
    Gguf empty;
    Tokenizer t2;
    std::string e2;
    check(!t2.load(empty, e2), "missing tokenizer block is reported, not silent");
    check(!e2.empty(), "the failure carries a reason");
    check(t2.encode("hello").empty(), "an unloaded tokenizer encodes nothing");
    printf("error path: %s\n", e2.c_str());

    if (failures) { printf("%d FAILURES\n", failures); return 1; }
    printf("ALL OK\n");
    return 0;
}
