// NeuroWare KV adapter shim — a C boundary over the real block tier.
//
// The Python RCE manager drives the engine's block KV through these calls. The
// block tier is a forward-only contiguous window: the slab covers the last
// NW_KV_WINDOW tokens, and the host archive holds everything older. Prefetching
// a block older than the window would evict the recent tail, so the adapter
// treats recall outside the live window as an assembly recompute (reset +
// prefill the target plus the recent blocks), not as a live-window prefetch.
//
// Build: core/build.sh --all  (produces /tmp/libnwkvshim.so)
#include "engine.h"
#include "forward.h"
#include "tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct NwKV {
    nw::Gguf gguf;
    nw::Tokenizer tok;
    std::unique_ptr<nw::Device> dev;
    std::unique_ptr<nw::Forward> f;
    std::vector<int> history;
    std::vector<float> last_logits;
    int block_size = 0;
    int window_tokens = 0;
    int max_pos = 0;
    int eos_id = -1;
    std::string err;
};

#define NWKV_HANDLE(handle) auto *h = static_cast<NwKV *>(handle)

extern "C" {

void *nwkv_open(const char *model_path, int max_pos, int block_size, int window_tokens,
                int block_mode, const char *backend) {
    auto *h = new NwKV();
    std::string err;
    uint32_t eos = 0;
    if (!h->gguf.load(model_path, err)) { h->err = err; goto fail; }
    if (!h->tok.load(h->gguf, err)) { h->err = err; goto fail; }
    if (backend && std::strcmp(backend, "gl") == 0) {
        h->dev = nw::make_gl_device(err);
        if (!h->dev) goto fail;
    } else {
        h->dev = nw::make_cpu_device();
    }
    // The engine reads these in Forward::load; set them before constructing it.
    setenv("NW_KV_BLOCKS", block_mode ? "1" : "0", 1);
    char bs[32], wt[32];
    std::snprintf(bs, sizeof bs, "%d", block_size);
    std::snprintf(wt, sizeof wt, "%d", window_tokens);
    setenv("NW_KV_BLOCK", bs, 1);
    setenv("NW_KV_WINDOW", wt, 1);
    h->block_size = block_size > 0 ? block_size : 64;
    h->window_tokens = window_tokens > 0 ? window_tokens : max_pos;
    h->max_pos = max_pos;
    h->f = std::make_unique<nw::Forward>(*h->dev, h->gguf);
    if (!h->f->load(max_pos, err)) { h->err = err; goto fail; }
    eos = 0;
    if (h->gguf.meta_u32("tokenizer.ggml.eos_token_id", &eos)) h->eos_id = int(eos);
    return h;
fail:
    std::string e = h->err;
    delete h;
    std::fprintf(stderr, "nwkv_open: %s\n", e.c_str());
    return nullptr;
}

void nwkv_close(void *handle) { delete static_cast<NwKV *>(handle); }

const char *nwkv_last_error(void *handle) {
    NWKV_HANDLE(handle);
    return h->err.c_str();
}

int nwkv_position(void *handle) {
    NWKV_HANDLE(handle);
    return h->f->position();
}

int nwkv_block_size(void *handle) {
    NWKV_HANDLE(handle);
    return h->block_size;
}

int nwkv_ensure_ids(void *handle, const int32_t *ids, int n) {
    NWKV_HANDLE(handle);
    if (n <= 0) return h->f->position();
    std::vector<int> v(ids, ids + n);
    std::vector<float> logits;
    std::string err;
    if (!h->f->prefill(v, &logits, err)) { h->err = err; return -1; }
    h->last_logits = std::move(logits);
    h->history.insert(h->history.end(), v.begin(), v.end());
    return h->f->position();
}

// Re-prefill an explicit token sequence from position 0. Used for assembly
// recompute: the adapter resets and calls this with the assembled context.
int nwkv_reset_ids(void *handle, const int32_t *ids, int n) {
    NWKV_HANDLE(handle);
    h->f->reset();
    h->history.clear();
    h->last_logits.clear();
    if (n <= 0) return 0;
    std::vector<int> v(ids, ids + n);
    std::vector<float> logits;
    std::string err;
    if (!h->f->prefill(v, &logits, err)) { h->err = err; return -1; }
    h->last_logits = std::move(logits);
    h->history.insert(h->history.end(), v.begin(), v.end());
    return h->f->position();
}

int nwkv_prefetch(void *handle, int start) {
    NWKV_HANDLE(handle);
    for (auto &L : h->f->layers)
        if (!L.block_prefetch(start)) { h->err = "block_prefetch failed"; return -1; }
    return 0;
}

int nwkv_evict(void *handle, int start) {
    NWKV_HANDLE(handle);
    for (auto &L : h->f->layers)
        if (!L.block_evict(start)) { h->err = "block_evict failed"; return -1; }
    return 0;
}

// Recompute the block at `start` in place, keeping the tail resident. The
// context before `start` must already be resident; the target is prefetched
// from its archive slot if needed, then rebuilt with the same context. The
// tail after `start` is not re-run. Used when the archive copy may be stale
// and the tail is resident: recompute the target, keep the tail.
int nwkv_recompute_keep_tail(void *handle, int start) {
    NWKV_HANDLE(handle);
    std::vector<float> logits;
    std::string err;
    if (!h->f->recompute_block_keep_tail(start, logits, err)) { h->err = err; return -1; }
    return 0;
}

// Replay the block starting at `start` from the token history and re-feed the
// tokens after it. Used for in-window recompute (the manager's recompute path);
// assembly recompute goes through nwkv_reset_ids instead.
int nwkv_recompute(void *handle, int start) {
    NWKV_HANDLE(handle);
    const int pos = h->f->position();
    if (start < 0 || start >= pos) { h->err = "recompute start out of range"; return -1; }
    std::vector<float> dummy;
    std::string err;
    if (!h->f->recompute_block(start, err)) { h->err = err; return -1; }
    const int target_end = std::min(start + h->block_size, pos);
    if (target_end < pos) {
        std::vector<int> tail(h->history.begin() + target_end, h->history.begin() + pos);
        std::vector<float> lg;
        if (!h->f->prefill(tail, nullptr, err)) { h->err = err; return -1; }
    }
    return h->f->position();
}

int nwkv_is_resident(void *handle, int start) {
    NWKV_HANDLE(handle);
    return h->f->layers[0].block_resident_at(start) ? 1 : 0;
}

int nwkv_is_archived(void *handle, int start) {
    NWKV_HANDLE(handle);
    return h->f->layers[0].block_archived_at(start) ? 1 : 0;
}

static int fill_starts(nw::Layer &L, bool resident, int *out, int max) {
    const auto starts = L.block_starts();
    int n = 0;
    for (int s : starts) {
        if (n >= max) break;
        if (L.block_resident_at(s) == resident) out[n++] = s;
    }
    return n;
}

int nwkv_resident_starts(void *handle, int *out, int max) {
    NWKV_HANDLE(handle);
    return fill_starts(h->f->layers[0], true, out, max);
}

int nwkv_archived_starts(void *handle, int *out, int max) {
    NWKV_HANDLE(handle);
    return fill_starts(h->f->layers[0], false, out, max);
}

int nwkv_block_tokens(void *handle, int start) {
    NWKV_HANDLE(handle);
    return h->f->layers[0].block_tokens_at(start);
}

// Last-position logits from the most recent prefill/step (the shim keeps them
// for the Python manager's correctness checks).
int nwkv_logits(void *handle, float *out, int max) {
    NWKV_HANDLE(handle);
    if (out == nullptr || max <= 0) return -1;
    const int n = int(h->last_logits.size());
    if (n == 0 || n > max) return -1;
    std::copy(h->last_logits.begin(), h->last_logits.end(), out);
    return n;
}

long long nwkv_resident_bytes(void *handle) {
    NWKV_HANDLE(handle);
    // block_resident_bytes is one tensor (K or V) of one layer; double for K+V.
    const long long one = h->f->layers[0].block_resident_bytes();
    return 2LL * h->f->n_layer * one;
}

long long nwkv_archive_bytes(void *handle) {
    NWKV_HANDLE(handle);
    const long long one = h->f->layers[0].block_archive_bytes();
    return 2LL * h->f->n_layer * one;
}

int nwkv_encode(void *handle, const char *text, int32_t *out, int max) {
    NWKV_HANDLE(handle);
    if (!out) return -1;
    auto ids = h->tok.encode(text);
    if (int(ids.size()) > max) return -1;
    for (size_t i = 0; i < ids.size(); i++) out[i] = ids[i];
    return int(ids.size());
}

int nwkv_decode(void *handle, const int32_t *ids, int n, char *out, int out_cap) {
    NWKV_HANDLE(handle);
    if (!out) return -1;
    std::vector<int> v(ids, ids + n);
    const std::string s = h->tok.decode(v);
    if (int(s.size()) >= out_cap) return -1;
    std::memcpy(out, s.data(), s.size() + 1);
    return int(s.size());
}

// Append `prompt` tokens to the live KV, then greedily generate n_out tokens.
// Stops at EOS. Returns the number generated, or -1.
int nwkv_generate(void *handle, const int32_t *prompt, int prompt_n, int n_out, int32_t *out) {
    NWKV_HANDLE(handle);
    std::vector<float> logits;
    std::string err;
    if (prompt_n > 0) {
        std::vector<int> p(prompt, prompt + prompt_n);
        if (!h->f->prefill(p, &logits, err)) { h->err = err; return -1; }
        h->history.insert(h->history.end(), p.begin(), p.end());
    }
    int produced = 0;
    for (int i = 0; i < n_out; i++) {
        int tok = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
        out[produced++] = tok;
        if (h->eos_id >= 0 && tok == h->eos_id) break;
        if (!h->f->step(tok, logits, err)) { h->err = err; return -1; }
        h->history.push_back(tok);
    }
    return produced;
}

}  // extern "C"