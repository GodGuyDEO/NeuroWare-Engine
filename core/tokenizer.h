// GGUF-backed text tokenizer: byte-level BPE (GPT-2 family) with a Qwen2-style
// pretokenizer, so NeuroWare can take TEXT in and give text back without an
// external tokenizer.
//
// Merge ranks come from `tokenizer.ggml.merges` when present (that is what the
// reference implementation uses); token ORDER is only a fallback for files that
// omit the merges array. Both paths are validated against the reference
// tokenizer - see core/test_tokenizer.cpp.
#pragma once

#include "engine.h"

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace nw {

struct Tokenizer {
    std::vector<std::string> tokens;                     // id -> piece (byte-level space)
    std::vector<int> types;                              // GGUF token_type per id
    std::string pre;                                     // pretokenizer id ("qwen2", ...)
    bool ok = false;

    bool load(const Gguf & g, std::string & err);
    int n_vocab() const { return int(tokens.size()); }

    std::vector<int> encode(const std::string & text) const;
    std::string decode(const std::vector<int> & ids) const;

    // Which pretokenizer dialect was used; nullptr when none could be loaded.
    const char * pretokenizer() const { return ok ? pre.c_str() : nullptr; }

private:
    std::map<std::pair<std::string, std::string>, int> rank_;   // merge pair -> priority
    std::map<std::string, int> id_of_;                          // piece -> id
    bool spm_ = false;                                          // SentencePiece-style vocab
    bool add_bos_ = false;                                      // LFM2: prepend bos_token_id
    int bos_id_ = -1;
    bool ignore_merges_ = false;                                // LFM2: whole-word pieces skip merges
};

// ---- sampling -------------------------------------------------------------
// Greedy and temperature / top-k / top-p selection over a vocab logit row.
// Host-side, on the final logits, so it never touches a device buffer.

int sample_greedy(const std::vector<float> & logits);

struct SampleOpts {
    float temperature = 0.0f;   // <= 0 => greedy
    int top_k = 0;             // 0 => all
    float top_p = 1.0f;
    uint64_t rng_seed = 0;
};

int sample(const std::vector<float> & logits, const SampleOpts & opts);

}  // namespace nw
