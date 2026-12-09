#include "tokenizer.h"
#include "unicode_tables.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace nw {

// --------------------------------------------------------------------------
// byte <-> unicode (GPT-2 byte level): printable ranges keep their code point,
// everything else is pushed up to 256+.
// --------------------------------------------------------------------------
namespace {

struct ByteMap {
    std::string u8[256];                        // byte -> utf8 of the mapped char
    std::map<std::string, unsigned char> back;  // mapped char -> byte
    ByteMap() {
        bool printable[256] = {false};
        for (int c = '!'; c <= '~'; c++) { printable[c] = true; }
        for (int c = 0xA1; c <= 0xAC; c++) { printable[c] = true; }
        for (int c = 0xAE; c <= 0xFF; c++) { printable[c] = true; }

        int next = 256;
        for (int b = 0; b < 256; b++) {
            uint32_t cp = printable[b] ? uint32_t(b) : uint32_t(next++);
            std::string s;
            if (cp < 0x80) {
                s += char(cp);
            } else if (cp < 0x800) {
                s += char(0xC0 | (cp >> 6));
                s += char(0x80 | (cp & 0x3F));
            } else {
                s += char(0xE0 | (cp >> 12));
                s += char(0x80 | ((cp >> 6) & 0x3F));
                s += char(0x80 | (cp & 0x3F));
            }
            u8[b] = s;
            if (!back.count(s)) { back[s] = (unsigned char)b; }
        }
    }
};

const ByteMap & byte_map() { static const ByteMap m; return m; }

// ---- unicode classification (generated range tables) ----------------------
bool in_ranges(const uint32_t * r, int n, uint32_t c) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (c < r[2 * size_t(mid)]) { hi = mid - 1; }
        else if (c > r[2 * size_t(mid) + 1]) { lo = mid + 1; }
        else { return true; }
    }
    return false;
}

inline bool is_letter(uint32_t c) {
    return c < 0x30000 && in_ranges(unicode_tab::R_LETTER, unicode_tab::R_LETTER_N, c);
}
inline bool is_number(uint32_t c) {
    return c < 0x30000 && in_ranges(unicode_tab::R_NUMBER, unicode_tab::R_NUMBER_N, c);
}
inline bool is_space_cpt(uint32_t c) {
    return c < 0x30000 && in_ranges(unicode_tab::R_WS, unicode_tab::R_WS_N, c);
}

std::string cpt_to_utf8(uint32_t c) {
    std::string s;
    if (c < 0x80) { s += char(c); }
    else if (c < 0x800) {
        s += char(0xC0 | (c >> 6)); s += char(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        s += char(0xE0 | (c >> 12));
        s += char(0x80 | ((c >> 6) & 0x3F));
        s += char(0x80 | (c & 0x3F));
    } else {
        s += char(0xF0 | (c >> 18));
        s += char(0x80 | ((c >> 12) & 0x3F));
        s += char(0x80 | ((c >> 6) & 0x3F));
        s += char(0x80 | (c & 0x3F));
    }
    return s;
}

// UTF-8 -> codepoints. Invalid sequences degrade to U+FFFD one byte at a time,
// matching the reference tokenizer (it never throws on bad input).
std::vector<uint32_t> utf8_cpts(const std::string & s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char)s[i];
        uint32_t cp = c;
        int len = 1;
        if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
        else if (c >= 0x80) { cp = 0xFFFD; len = 1; }

        bool good = (len == 1) ? true : (i + size_t(len) <= s.size());
        for (int k = 1; good && k < len; k++) {
            const unsigned char cc = (unsigned char)s[i + size_t(k)];
            if ((cc & 0xC0) != 0x80) { good = false; break; }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (!good) { cp = 0xFFFD; len = 1; }
        out.push_back(cp);
        i += size_t(len);
    }
    return out;
}

// ---- pretokenizer --------------------------------------------------------
// Port of llama.cpp's unicode_regex_split_custom_qwen2, which implements
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
//   <space>?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// The hand-written form is used deliberately: std::regex has no \p{L}.
std::vector<size_t> qwen2_split(const std::vector<uint32_t> & cpt, int num_max = 1) {
    std::vector<size_t> chunks;
    const size_t n = cpt.size();
    const uint32_t OOR = 0xFFFFFFFFu;                 // outside this chunk
    auto at = [&](size_t p) -> uint32_t { return p < n ? cpt[p] : OOR; };
    auto lf = [&](size_t p) { return is_letter(at(p)); };
    auto nm = [&](size_t p) { return is_number(at(p)); };
    auto ws = [&](size_t p) { return is_space_cpt(at(p)); };

    size_t prev_end = 0;
    auto add = [&](size_t end) { if (end > prev_end) { chunks.push_back(end - prev_end); } prev_end = end; };

    size_t pos = 0;
    while (pos < n) {
        const uint32_t c = at(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c == '\'' && pos + 1 < n) {
            const uint32_t nx = at(pos + 1) | 0x20u;   // ascii lowercase
            if (nx == 's' || nx == 't' || nx == 'm' || nx == 'd') { add(pos + 2); pos += 2; continue; }
            if (pos + 2 < n) {
                const uint32_t nn = at(pos + 2) | 0x20u;
                if ((nx == 'r' && nn == 'e') || (nx == 'v' && nn == 'e') || (nx == 'l' && nn == 'l')) {
                    add(pos + 3); pos += 3; continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?\p{L}+
        if (c != '\r' && c != '\n' && !nm(pos)) {
            if (lf(pos) || lf(pos + 1)) {
                pos++;
                while (lf(pos)) { pos++; }
                add(pos);
                continue;
            }
        }

        // \p{N}{1,num_max}: Qwen2 groups one digit; Llama-3/LFM2 group up to three.
        if (nm(pos)) {
            size_t e = pos;
            while (e < n && e - pos < size_t(num_max) && nm(e)) { e++; }
            add(e); pos = e; continue;
        }

        // <space>?[^\s\p{L}\p{N}]+[\r\n]*
        {
            const size_t q = (c == ' ') ? pos + 1 : pos;
            if (at(q) != OOR && !ws(q) && !lf(q) && !nm(q)) {
                pos = q;
                while (at(pos) != OOR && !ws(pos) && !lf(pos) && !nm(pos)) { pos++; }
                while (at(pos) == '\r' || at(pos) == '\n') { pos++; }
                add(pos);
                continue;
            }
        }

        // whitespace runs: \s*[\r\n]+ then \s+(?!\S) then \s+
        size_t num_ws = 0;
        size_t last_end_rn = 0;
        while (ws(pos + num_ws)) {
            if (at(pos + num_ws) == '\r' || at(pos + num_ws) == '\n') { last_end_rn = pos + num_ws + 1; }
            num_ws++;
        }
        if (last_end_rn > 0) { pos = last_end_rn; add(pos); continue; }
        if (num_ws > 1 && at(pos + num_ws) != OOR) { pos += num_ws - 1; add(pos); continue; }
        if (num_ws > 0) { pos += num_ws; add(pos); continue; }

        add(++pos);
    }
    return chunks;
}

// LLAMA3/LFM2 system regex: the llama.cpp Llama-3 pattern. It is the same
// GPT-2 family above, except \p{N}{1,3} groups digits 1..3.
std::vector<size_t> llama3_split(const std::vector<uint32_t> & cpt) {
    return qwen2_split(cpt, 3);
}

// Byte-level BPE over one pretokenized chunk, merging the lowest-ranked pair.
void bpe_chunk(const std::string & piece, const std::map<std::string, int> & id_of,
               const std::map<std::pair<std::string, std::string>, int> & rank,
               bool ignore_merges, std::vector<int> & out) {
    static const ByteMap & bm = byte_map();
    if (ignore_merges) {
        auto whole = id_of.find(piece);
        if (whole != id_of.end()) { out.push_back(whole->second); return; }
    }
    std::vector<std::string> parts;
    parts.reserve(piece.size());
    for (unsigned char b : piece) { parts.push_back(bm.u8[b]); }
    while (parts.size() > 1) {
        int best_rank = -1;
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < parts.size(); i++) {
            auto rt = rank.find({parts[i], parts[i + 1]});
            if (rt == rank.end()) { continue; }
            if (best_rank < 0 || rt->second < best_rank) { best_rank = rt->second; best_i = i; }
        }
        if (best_rank < 0) { break; }
        parts[best_i] += parts[best_i + 1];
        parts.erase(parts.begin() + ptrdiff_t(best_i) + 1);
    }
    for (const std::string & p : parts) {
        auto it = id_of.find(p);
        out.push_back(it == id_of.end() ? -1 : it->second);
    }
}

}  // namespace

bool Tokenizer::load(const Gguf & g, std::string & err) {
    tokens = g.tok_tokens;
    types = g.tok_types;
    pre = g.tok_pre;
    if (tokens.empty()) { err = "GGUF carries no tokenizer.ggml.tokens"; ok = false; return false; }
    if (pre.empty()) { err = "GGUF carries no tokenizer.ggml.pre"; ok = false; return false; }
    // LFM2 uses the Llama-3 pretokenizer, with merges disabled for whole-word
    // pieces and a BOS token prepended (llama.cpp maps "lfm2" to LLAMA3 with
    // ignore_merges/add_bos set).
    ignore_merges_ = (pre == "lfm2");
    add_bos_ = (pre == "lfm2");
    if (add_bos_) {
        uint32_t bos = 0;
        bos_id_ = g.meta_u32("tokenizer.ggml.bos_token_id", &bos) ? int(bos) : -1;
    }
    // These llama.cpp pretokenizers all use the GPT-2 Unicode-regex family
    // implemented by qwen2_split: qwen2/qwen35 (Qwen), smollm (SmolLM2), and
    // the generic `default` (llama-class BPE). lfm2 uses the Llama-3 pattern.
    if (pre != "qwen2" && pre != "qwen35" && pre != "smollm" && pre != "default" && pre != "lfm2") {
        err = "unsupported pretokenizer '" + pre + "' (implemented: qwen2, qwen35, smollm, default, lfm2)";
        ok = false;
        return false;
    }

    id_of_.clear();
    for (int i = 0; i < int(tokens.size()); i++) { id_of_[tokens[size_t(i)]] = i; }

    rank_.clear();
    if (!g.tok_merges.empty()) {
        for (int i = 0; i < int(g.tok_merges.size()); i++) {
            const std::string & w = g.tok_merges[size_t(i)];
            const size_t sp = w.find(' ');
            if (sp == std::string::npos || sp == 0) { continue; }
            rank_[{w.substr(0, sp), w.substr(sp + 1)}] = i;
        }
    } else {
        // Fallback when a GGUF omits merges: token order stands in for priority.
        for (int i = 0; i < int(tokens.size()); i++) {
            const std::string & t = tokens[size_t(i)];
            if (t.size() == 2) { rank_[{t.substr(0, 1), t.substr(1, 1)}] = i; }
        }
    }
    ok = true;
    // SentencePiece vocabularies (llama/Tiny-Moe) use <0xNN> byte pieces and a
    // U+2581 lower-one-eight mark for spaces, not GPT-2's mapped byte chars.
    spm_ = id_of_.count("<0x00>") != 0 && id_of_.count("\xE2\x96\x81") != 0;
    return true;
}

std::vector<int> Tokenizer::encode(const std::string & text) const {
    std::vector<int> out;
    if (!ok) { return out; }
    if (spm_) {
        // SentencePiece normalisation: collapse whitespace to a single U+2581
        // mark and prepend one (the "dummy prefix"). Longest-match over the
        // vocabulary, with <0xNN> fallback for unseen bytes, keeps every id in
        // range even for a tiny 4096-piece vocab.
        const std::string mark = "\xE2\x96\x81";
        std::string norm;
        bool prev_space = false;
        for (unsigned char c : text) {
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                if (!prev_space && !norm.empty()) { norm += mark; }
                prev_space = true;
            } else {
                norm.push_back(char(c));
                prev_space = false;
            }
        }
        if (norm.compare(0, mark.size(), mark) != 0) { norm = mark + norm; }
        size_t i = 0;
        while (i < norm.size()) {
            int best = -1;
            size_t best_len = 0;
            const size_t lim = std::min<size_t>(64, norm.size() - i);
            for (size_t l = 1; l <= lim; ++l) {
                auto it = id_of_.find(norm.substr(i, l));
                if (it != id_of_.end()) { best = it->second; best_len = l; }
            }
            if (best >= 0) {
                out.push_back(best);
                i += best_len;
            } else {
                char buf[16];
                std::snprintf(buf, sizeof(buf), "<0x%02X>", static_cast<unsigned char>(norm[i]));
                auto it = id_of_.find(buf);
                out.push_back(it == id_of_.end() ? -1 : it->second);
                ++i;
            }
        }
        return out;
    }
    const std::vector<uint32_t> cpt = utf8_cpts(text);
    const auto chunks = (pre == "lfm2") ? llama3_split(cpt) : qwen2_split(cpt);
    size_t start = 0;
    for (const size_t sz : chunks) {
        std::string piece;
        for (size_t k = start; k < start + sz && k < cpt.size(); k++) { piece += cpt_to_utf8(cpt[k]); }
        bpe_chunk(piece, id_of_, rank_, ignore_merges_, out);
        start += sz;
    }
    if (add_bos_ && bos_id_ >= 0) { out.insert(out.begin(), bos_id_); }
    return out;
}

std::string Tokenizer::decode(const std::vector<int> & ids) const {
    if (spm_) {
        const std::string mark = "\xE2\x96\x81";
        std::string raw;
        for (const int id : ids) {
            if (id < 0 || id >= int(tokens.size())) { continue; }
            std::string piece = tokens[size_t(id)];
            if (piece.size() == 6 && piece.compare(0, 3, "<0x") == 0 && piece[5] == '>') {
                unsigned int b = 0;
                if (std::sscanf(piece.c_str() + 3, "%2X", &b) == 1) { raw.push_back(char(b)); }
                continue;
            }
            size_t p = 0;
            while ((p = piece.find(mark, p)) != std::string::npos) {
                raw.append(piece, 0, p);
                raw.push_back(' ');
                piece.erase(0, p + mark.size());
                p = 0;
            }
            raw += piece;
        }
        if (!raw.empty() && raw[0] == ' ') { raw.erase(0, 1); }
        return raw;
    }
    static const ByteMap & bm = byte_map();
    std::string raw;
    raw.reserve(ids.size() * 3);
    for (const int id : ids) {
        if (id < 0 || id >= int(tokens.size())) { continue; }
        // walk the piece as UTF-8: one mapped CHARACTER at a time, not one byte
        const std::string & piece = tokens[size_t(id)];
        size_t i = 0;
        while (i < piece.size()) {
            unsigned char c = (unsigned char)piece[i];
            size_t n = 1;
            if ((c & 0xE0) == 0xC0) { n = 2; }
            else if ((c & 0xF0) == 0xE0) { n = 3; }
            else if ((c & 0xF8) == 0xF0) { n = 4; }
            if (i + n > piece.size()) { n = 1; }
            const auto it = bm.back.find(piece.substr(i, n));
            if (it != bm.back.end()) { raw += char(it->second); }
            i += n;
        }
    }
    return raw;
}

// --------------------------------------------------------------------------
// sampling
// --------------------------------------------------------------------------
int sample_greedy(const std::vector<float> & logits) {
    int bi = 0;
    for (size_t i = 1; i < logits.size(); i++) { if (logits[i] > logits[bi]) { bi = int(i); } }
    return bi;
}

int sample(const std::vector<float> & logits, const SampleOpts & opts) {
    if (logits.empty()) { return -1; }
    if (opts.temperature <= 0.0f) { return sample_greedy(logits); }

    std::vector<float> p(logits.size());
    float mx = logits[0];
    for (const float v : logits) { mx = std::fmax(mx, v); }
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); i++) {
        p[i] = float(std::exp(double(logits[i] - mx) / opts.temperature));
        sum += p[i];
    }
    for (float & v : p) { v = float(v / sum); }

    std::vector<int> idx(logits.size());
    for (size_t i = 0; i < idx.size(); i++) { idx[i] = int(i); }
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return p[a] > p[b]; });

    if (opts.top_k > 0 && opts.top_k < int(idx.size())) { idx.resize(size_t(opts.top_k)); }
    if (opts.top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < idx.size(); keep++) {
            cum += p[size_t(idx[keep])];
            if (cum >= opts.top_p) { keep++; break; }
        }
        idx.resize(keep ? keep : 1);
    }

    uint64_t rng = opts.rng_seed ? opts.rng_seed : 0x9E3779B97F4A7C15ull;
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    const double r = double(rng >> 11) * (1.0 / 9007199254740992.0);

    double acc = 0.0;
    for (size_t i = 0; i < idx.size(); i++) {
        acc += p[size_t(idx[i])];
        if (r <= acc) { return idx[i]; }
    }
    return idx.back();
}

}  // namespace nw
