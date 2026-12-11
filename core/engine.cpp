// NeuroWare engine core: GGUF reader + the two devices. See engine.h.
//
// The quant layouts and dequantization semantics in dequant_one() and in the
// compute shader are transcribed from ggml's ggml-common.h / ggml-quants.c so
// that this engine reads a GGUF natively and produces the same numbers llama.cpp
// would — without linking any of it.

#include "engine.h"

// No GL headers required at compile time. Every GL type and constant used is
// declared here and every entry point is resolved at run time, so the engine
// builds on a machine with no GL development package and reports a clean
// "unavailable" at run time instead of failing to compile.
//
// Two run-time loaders, selected by the platform:
//   Linux   dlopen("libGL.so.1") + EGL, and the context is created with
//           EGL surfaceless (no window, no pbuffer)
//   Windows LoadLibraryA("opengl32.dll") + WGL, and the context is created on
//           a hidden helper window
// Everything below the loader is identical on both.
typedef unsigned int   GLenum;
typedef unsigned int   GLuint;
typedef unsigned char  GLboolean;
typedef unsigned int   GLbitfield;
typedef int            GLsizei;
typedef ptrdiff_t      GLintptr;
typedef ptrdiff_t      GLsizeiptr;
typedef int            GLint;
typedef float          GLfloat;

#define GL_COMPUTE_SHADER           0x91B9
#define GL_SHADER_STORAGE_BUFFER    0x90D2
#define GL_SHADER_STORAGE_BARRIER_BIT 0x00002000
#define GL_COMPILE_STATUS           0x8B81
#define GL_LINK_STATUS              0x8B82
#define GL_MAJOR_VERSION            0x821B
#define GL_MINOR_VERSION            0x821C
#define GL_VENDOR                   0x1F00
#define GL_RENDERER                 0x1F01
#define GL_VERSION                  0x1F02
#define GL_MAP_READ_BIT             0x0001
#define GL_MAP_WRITE_BIT            0x0002
#define GL_MAP_INVALIDATE_RANGE_BIT 0x0004
#define GL_MAP_UNSYNCHRONIZED_BIT   0x0020
#define GL_STREAM_DRAW              0x88E0
#define GL_STATIC_DRAW              0x88E4
// timer queries (profiling only)
#define GL_TIME_ELAPSED             0x88BF
#define GL_QUERY_RESULT             0x8866

// --- texture / FBO / draw state, used by the texture path (GL 3.3) ----------
// The compute path needs none of these; they are resolved only when the
// texture path is taken, so a 4.6 host never pays for them.
#define GL_TEXTURE_2D               0x0DE1
#define GL_TEXTURE_MIN_FILTER       0x2801
#define GL_TEXTURE_MAG_FILTER       0x2800
#define GL_TEXTURE_WRAP_S           0x2802
#define GL_TEXTURE_WRAP_T           0x2803
#define GL_NEAREST                  0x2600
#define GL_CLAMP_TO_EDGE            0x812F
#define GL_TEXTURE0                 0x84C0
#define GL_RGBA32UI                 0x8D70
#define GL_RGBA_INTEGER             0x8D99
#define GL_MAX_COMPUTE_WORK_GROUP_COUNT 0x91BE
#define GL_R32UI                    0x8236
#define GL_RED_INTEGER              0x8D94
#define GL_RGBA32F                  0x8814
#define GL_R32F                     0x822E
#define GL_RGBA                     0x1908
#define GL_RED                      0x1903
#define GL_UNSIGNED_INT             0x1405
#define GL_FLOAT                    0x1406
#define GL_ARRAY_BUFFER             0x8892
#define GL_VERTEX_SHADER            0x8B31
#define GL_FRAGMENT_SHADER          0x8B30
#define GL_FRAMEBUFFER              0x8D40
#define GL_COLOR_ATTACHMENT0        0x8CE0
#define GL_FRAMEBUFFER_COMPLETE     0x8CD5
#define GL_COLOR_BUFFER_BIT         0x00004000
#define GL_TRIANGLES                0x0004
#define GL_PIXEL_PACK_BUFFER        0x88EB
#define GL_PIXEL_UNPACK_BUFFER      0x88EC
#define GL_TEXTURE_BINDING_2D       0x8069
// Texture formats the attention kernels need on the 3.3 path (no GL headers here).
#define GL_RG                      0x8227
#define GL_RG32F                   0x8230
#define GL_FRAMEBUFFER_BINDING      0x8CA6
#define GL_PIXEL_PACK_BUFFER_BINDING  0x88ED
#define GL_PIXEL_UNPACK_BUFFER_BINDING 0x88EF
#define GL_MAX_TEXTURE_SIZE         0x0D33
#define GL_BLEND                    0x0BE2

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <map>
#include <stdexcept>

namespace nw {

// ---------------------------------------------------------------------------
// type table
// ---------------------------------------------------------------------------

const char * type_name(Type t) {
    switch (t) {
        case Type::F32:  return "F32";
        case Type::F16:  return "F16";
        case Type::BF16: return "BF16";
        case Type::Q4_0: return "Q4_0";
        case Type::Q4_1: return "Q4_1";
        case Type::Q5_0: return "Q5_0";
        case Type::Q5_1: return "Q5_1";
        case Type::Q8_0: return "Q8_0";
        case Type::Q8_1: return "Q8_1";
        case Type::Q2_K: return "Q2_K";
        case Type::Q3_K: return "Q3_K";
        case Type::Q4_K: return "Q4_K";
        case Type::Q5_K: return "Q5_K";
        case Type::Q6_K: return "Q6_K";
        case Type::IQ4_NL: return "IQ4_NL";
        default:         return "UNKNOWN";
    }
}

uint32_t type_block_elems(Type t) {
    switch (t) {
        case Type::Q4_0: case Type::Q4_1: case Type::Q5_0: case Type::Q5_1:
        case Type::Q8_0: case Type::Q8_1:
            return 32;
        case Type::Q2_K: case Type::Q3_K: case Type::Q4_K: case Type::Q5_K: case Type::Q6_K:
            return 256;
        case Type::IQ4_NL:
            return 32;
        default:
            return 1;
    }
}

uint32_t type_block_bytes(Type t) {
    switch (t) {
        case Type::F32:  return 4;
        case Type::F16:  return 2;
        case Type::BF16: return 2;
        case Type::Q4_0: return 18;
        case Type::Q4_1: return 20;
        case Type::Q5_0: return 22;
        case Type::Q5_1: return 24;
        case Type::Q8_0: return 34;
        case Type::Q2_K: return 84;
        case Type::Q3_K: return 110;
        case Type::Q4_K: return 144;
        case Type::Q5_K: return 176;
        case Type::Q6_K: return 210;
        case Type::IQ4_NL: return 18;
        default:         return 0;
    }
}

bool type_is_quant(Type t) {
    return type_block_bytes(t) != 0 && type_block_elems(t) > 1;
}

static Type type_from_id(uint32_t id) {
    // These ids follow gguf-py's GGMLQuantizationType enum (Q5_0=6, Q5_1=7,
    // Q8_0=8, Q8_1=9, Q2_K=10 ... Q6_K=14), not the older ggml.h ordering
    // (Q5_0=4, Q2_K=6, Q4_K=8, Q6_K=10). The LFM3 Q4_K_M files carry 12/14
    // for Q4_K/Q6_K; keep this table in sync with gguf-py.
    switch (id) {
        case 0:  return Type::F32;
        case 1:  return Type::F16;
        case 2:  return Type::Q4_0;
        case 3:  return Type::Q4_1;
        case 6:  return Type::Q5_0;
        case 7:  return Type::Q5_1;
        case 8:  return Type::Q8_0;
        case 9:  return Type::Q8_1;
        case 10: return Type::Q2_K;
        case 11: return Type::Q3_K;
        case 12: return Type::Q4_K;
        case 13: return Type::Q5_K;
        case 14: return Type::Q6_K;
        case 20: return Type::IQ4_NL;
        case 24: return Type::I8;
        case 25: return Type::I16;
        case 26: return Type::I32;
        case 28: return Type::F64;
        case 30: return Type::BF16;
        default: return Type::Unknown;
    }
}

static uint64_t tensor_nbytes(Type t, const uint64_t * dims, uint32_t n_dims) {
    uint64_t n = 1;
    for (uint32_t i = 0; i < n_dims; i++) {
        n *= dims[i];
    }
    if (type_is_quant(t)) {
        const uint64_t elems = type_block_elems(t);
        const uint64_t bytes = type_block_bytes(t);
        return (n / elems) * bytes;
    }
    const uint32_t b = type_block_bytes(t);
    return b ? n * b : 0;
}

// ---------------------------------------------------------------------------
// GGUF reader
// ---------------------------------------------------------------------------

namespace {

struct Reader {
    const uint8_t * p = nullptr;
    const uint8_t * end = nullptr;
    bool wide = false;

    explicit Reader(const std::vector<uint8_t> & raw) : p(raw.data()), end(raw.data() + raw.size()) {}

    bool avail(size_t n) const { return size_t(end - p) >= n; }

    uint64_t length() {
        if (wide) {
            uint64_t v = 0;
            if (!avail(8)) { throw std::runtime_error("truncated"); }
            std::memcpy(&v, p, 8); p += 8; return v;
        }
        uint32_t v = 0;
        if (!avail(4)) { throw std::runtime_error("truncated"); }
        std::memcpy(&v, p, 4); p += 4; return v;
    }
    uint32_t u32() { uint32_t v = 0; if (!avail(4)) { throw std::runtime_error("truncated"); } std::memcpy(&v, p, 4); p += 4; return v; }
    uint64_t u64() { return length(); }
    std::string str() {
        const uint64_t n = length();
        if (!avail(size_t(n))) { throw std::runtime_error("truncated string"); }
        std::string s(reinterpret_cast<const char *>(p), size_t(n));
        p += size_t(n);
        return s;
    }
    void skip(size_t n) { if (!avail(n)) { throw std::runtime_error("truncated"); } p += n; }
};

}  // namespace

bool Gguf::load(const std::string & path, std::string & err) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 24) { fclose(f); err = "file too small to be a GGUF"; return false; }
    raw.resize(size_t(sz));
    if (fread(raw.data(), 1, size_t(sz), f) != size_t(sz)) {
        fclose(f); err = "short read"; return false;
    }
    fclose(f);

    try {
        Reader r(raw);
        if (r.avail(4) && std::memcmp(r.p, "GGUF", 4) == 0) {
            r.skip(4);
        } else {
            err = "not a GGUF file (bad magic)";
            return false;
        }
        const uint32_t version = r.u32();
        r.wide = version >= 2;
        const uint64_t tensor_count = r.length();
        const uint64_t kv_count = r.length();

        std::map<std::string, std::string> strings;
        std::map<std::string, uint32_t> u32s;
        std::map<std::string, float> f32s;
        uint64_t alignment = 32;

        for (uint64_t i = 0; i < kv_count; i++) {
            const std::string key = r.str();
            const uint32_t kind = r.u32();
            switch (kind) {
                case 0: { r.skip(1); break; }              // U8
                case 1: { r.skip(1); break; }              // U8
                case 2: { r.skip(2); break; }              // I8
                case 3: { r.skip(2); break; }              // U16
                case 4: {                                // U32
                    uint32_t v = 0; std::memcpy(&v, r.p, 4); r.skip(4);
                    u32s[key] = v;
                    if (key == "general.alignment") { alignment = v; }
                    break;
                }
                case 5: { r.skip(4); break; }              // I32
                case 6: {                                // F32
                    float v = 0; std::memcpy(&v, r.p, 4); r.skip(4);
                    f32s[key] = v;
                    break;
                }
                case 7: { r.skip(1); break; }              // BOOL
                case 8: strings[key] = r.str(); break;     // STRING
                case 9: {                                // ARRAY
                    const uint32_t elem_kind = r.u32();
                    const uint64_t count = r.length();
                    const bool tok_arr = key.rfind("tokenizer.ggml.", 0) == 0;
                    if (tok_arr && elem_kind == 8 &&
                        (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges")) {
                        auto & dst = (key == "tokenizer.ggml.tokens") ? tok_tokens : tok_merges;
                        dst.reserve(size_t(count));
                        for (uint64_t k = 0; k < count; k++) { dst.push_back(r.str()); }
                    } else if (tok_arr && elem_kind == 5 && key == "tokenizer.ggml.token_type") {
                        tok_types.reserve(size_t(count));
                        for (uint64_t k = 0; k < count; k++) {
                            int32_t v = 0; std::memcpy(&v, r.p, 4); r.skip(4);
                            tok_types.push_back(int(v));
                        }
                    } else {
                        size_t elem = 4;
                        if (elem_kind == 8) { elem = 0; }
                        else if (elem_kind == 0 || elem_kind == 5 || elem_kind == 6) { elem = 4; }
                        else if (elem_kind == 1 || elem_kind == 7) { elem = 1; }
                        else if (elem_kind == 2 || elem_kind == 3) { elem = 2; }
                        else if (elem_kind == 4) { elem = 4; }
                        else if (elem_kind == 10) { elem = 8; }
                        else if (elem_kind == 11) { elem = 8; }
                        if (elem_kind == 8) {
                            for (uint64_t k = 0; k < count; k++) { (void)r.str(); }
                        } else {
                            r.skip(size_t(count) * elem);
                        }
                    }
                    break;
                }
                case 10: { r.skip(8); break; }             // U64
                case 11: { r.skip(8); break; }             // I64
                case 12: { r.skip(8); break; }             // F64
                default:
                    throw std::runtime_error("unknown GGUF value type " + std::to_string(kind));
            }
        }

        tensors.clear();
        tensors.reserve(size_t(tensor_count));
        for (uint64_t i = 0; i < tensor_count; i++) {
            TensorInfo t;
            t.name = r.str();
            t.n_dims = r.u32();
            if (t.n_dims > 8) { throw std::runtime_error("tensor with too many dims"); }
            for (uint32_t d = 0; d < t.n_dims; d++) { t.dims[d] = r.u64(); }
            const uint32_t tid = r.u32();
            t.type = type_from_id(tid);
            t.offset = r.u64();
            t.nbytes = tensor_nbytes(t.type, t.dims, t.n_dims);
            tensors.push_back(std::move(t));
        }

        const size_t pos = size_t(r.p - raw.data());
        data_base = (pos + alignment - 1) / alignment * alignment;

        tok_model = strings.count("tokenizer.ggml.model") ? strings["tokenizer.ggml.model"] : "";
        tok_pre   = strings.count("tokenizer.ggml.pre")   ? strings["tokenizer.ggml.pre"]   : "";

        auto it = strings.find("general.architecture");
        arch = it != strings.end() ? it->second : "";
        u32_meta = u32s;
        f32_meta = f32s;

        if (!arch.empty()) {
            auto bc = u32s.find(arch + ".block_count");
            if (bc != u32s.end()) { block_count = bc->second; }
        }
        return true;
    } catch (const std::exception & e) {
        err = std::string("GGUF parse error: ") + e.what();
        return false;
    }
}

const TensorInfo * Gguf::find(const std::string & name) const {
    for (const auto & t : tensors) {
        if (t.name == name) { return &t; }
    }
    return nullptr;
}

bool Gguf::meta_u32(const std::string & key, uint32_t * out) const {
    auto it = u32_meta.find(key);
    if (it == u32_meta.end()) {
        return false;
    }
    *out = it->second;
    return true;
}

bool Gguf::meta_f32(const std::string & key, float * out) const {
    auto it = f32_meta.find(key);
    if (it == f32_meta.end()) {
        return false;
    }
    *out = it->second;
    return true;
}

// ---------------------------------------------------------------------------
// fp16 — ggml's scalar reference
// ---------------------------------------------------------------------------

float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = uint32_t(h >> 15);
    const uint32_t exp  = uint32_t((h >> 10) & 0x1F);
    const uint32_t mant = uint32_t(h & 0x3FF);
    if (exp == 0) {
        if (mant == 0) { return sign ? -0.0f : 0.0f; }
        return (sign ? -1.0f : 1.0f) * (float(mant) * std::pow(2.0f, -24.0f));
    }
    if (exp == 31) { return mant ? NAN : (sign ? -INFINITY : INFINITY); }
    const uint32_t bits = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
    float v = 0.0f;
    std::memcpy(&v, &bits, 4);
    return v;
}

uint16_t fp32_to_fp16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        return uint16_t(sign);            // flush to zero
    }
    if (exp >= 31) {
        return uint16_t(sign | 0x7C00u);  // inf
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

// ---------------------------------------------------------------------------
// dequantization — transcribed from ggml-quants.c
// ---------------------------------------------------------------------------

namespace {

uint16_t le16(const uint8_t * p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
uint32_t le32(const uint8_t * p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

size_t native_row_bytes(Type t, int K) {
    if (type_block_elems(t) == 1) { return size_t(K) * type_block_bytes(t); }
    return size_t(K / type_block_elems(t)) * type_block_bytes(t);
}

// shader mode id, or -1 if the type has no kernel
int shader_mode(Type t) {
    // NW_GL_MODE forces one mode for every type, for bisecting a single kernel.
    if (const char * f = getenv("NW_GL_MODE")) {
        const int m = atoi(f);
        if (m > 0) { return m; }
    }
    switch (t) {
        case Type::F32:  return 0;
        case Type::F16:  return 1;
        case Type::Q4_0: return 2;
        case Type::Q5_0: return 3;
        case Type::Q8_0: return 4;
        case Type::Q4_K: return 5;
        case Type::Q5_K: return 6;
        case Type::Q6_K: return 7;
        case Type::Q4_1: return 8;
        case Type::Q5_1: return 9;
        case Type::BF16: return 13;
        case Type::Q2_K: return 10;
        case Type::Q3_K: return 11;
        case Type::IQ4_NL: return 12;
        default:         return -1;
    }
}

// uints per row in the shader layout
size_t packed_row_words(Type t, int K) {
    switch (t) {
        case Type::F32:  return size_t(K);
        case Type::F16:  return size_t(K / 2);
        case Type::Q4_0: return size_t(K / 32) * 5;
        case Type::Q5_0: return size_t(K / 32) * 6;
        case Type::Q8_0: return size_t(K / 32) * 9;
        case Type::Q4_K: return size_t(K / 256) * 36;
        case Type::Q5_K: return size_t(K / 256) * 44;
        case Type::Q6_K: return size_t(K / 256) * 53;
        case Type::Q2_K: return size_t(K / 256) * 21;
        case Type::Q3_K: return size_t(K / 256) * 28;   // 110 B block + 2 B pad
        case Type::Q4_1: return size_t(K / 32) * 6;
        case Type::Q5_1: return size_t(K / 32) * 7;
        default:         return 0;
    }
}

// ggml get_scale_min_k4, verbatim
void scale_min_k4(int j, const uint8_t * q, int * sc, int * mn) {
    if (j < 4) {
        *sc = q[j] & 63;
        *mn = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *mn = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

// element k (0..K-1) of one row of `base`, which holds one row of type t
float dequant_one(const uint8_t * base, int k, Type t) {
    switch (t) {
    case Type::F32: {
        float v = 0.0f;
        std::memcpy(&v, base + size_t(k) * 4, 4);
        return v;
    }
    case Type::F16:
        return fp16_to_fp32(le16(base + size_t(k) * 2));
    case Type::BF16: {
        const uint32_t u = uint32_t(le16(base + size_t(k) * 2)) << 16;
        float v = 0.0f;
        std::memcpy(&v, &u, 4);
        return v;
    }
    case Type::Q4_0: {                       // ggml dequantize_row_q4_0
        const uint8_t * b = base + size_t(k / 32) * 18;
        const float d = fp16_to_fp32(le16(b));
        const int e = k % 32, j = e % 16;
        const uint8_t byte = b[2 + j];
        const int q = (e < 16) ? int(byte & 0xF) : int(byte >> 4);
        return d * float(q - 8);
    }
    case Type::Q4_1: {                       // ggml dequantize_row_q4_1
        const uint8_t * b = base + size_t(k / 32) * 20;
        const float d = fp16_to_fp32(le16(b));
        const float m = fp16_to_fp32(le16(b + 2));
        const int e = k % 32, j = e % 16;
        const uint8_t byte = b[4 + j];
        const int q = (e < 16) ? int(byte & 0xF) : int(byte >> 4);
        return d * float(q) + m;
    }
    case Type::Q5_0: {                       // ggml dequantize_row_q5_0
        const uint8_t * b = base + size_t(k / 32) * 22;
        const float d = fp16_to_fp32(le16(b));
        const uint32_t qh = le32(b + 2);
        const int e = k % 32, j = e % 16;
        const uint8_t byte = b[6 + j];
        int q;
        if (e < 16) {
            const uint32_t xh = ((qh >> (j + 0)) << 4) & 0x10u;
            q = int((byte & 0x0F) | xh);
        } else {
            const uint32_t xh = ((qh >> (j + 12)) & 0x10u);
            q = int((byte >> 4) | xh);
        }
        return d * float(q - 16);
    }
    case Type::Q5_1: {                       // ggml dequantize_row_q5_1
        const uint8_t * b = base + size_t(k / 32) * 24;
        const float d = fp16_to_fp32(le16(b));
        const float m = fp16_to_fp32(le16(b + 2));
        const uint32_t qh = le32(b + 4);
        const int e = k % 32, j = e % 16;
        const uint8_t byte = b[8 + j];
        int q;
        if (e < 16) {
            q = int((byte & 0x0F) | (((qh >> (j + 0)) << 4) & 0x10u));
        } else {
            q = int((byte >> 4) | ((qh >> (j + 12)) & 0x10u));
        }
        return d * float(q) + m;
    }
    case Type::Q8_0: {                       // ggml dequantize_row_q8_0
        const uint8_t * b = base + size_t(k / 32) * 34;
        const float d = fp16_to_fp32(le16(b));
        return d * float(int(int8_t(b[2 + (k % 32)])));
    }
    case Type::Q4_K: {                       // ggml dequantize_row_q4_K
        const uint8_t * b = base + size_t(k / 256) * 144;
        const float d   = fp16_to_fp32(le16(b));
        const float mn  = fp16_to_fp32(le16(b + 2));
        const int e = k % 256;
        const int g = e / 32, r = e % 32;
        int sc, m;
        scale_min_k4(g, b + 4, &sc, &m);
        const uint8_t byte = b[16 + (g / 2) * 32 + r];
        const int q = (g & 1) ? int(byte >> 4) : int(byte & 0xF);
        return (d * float(sc)) * float(q) - mn * float(m);
    }
    case Type::Q5_K: {                       // ggml dequantize_row_q5_K
        const uint8_t * b = base + size_t(k / 256) * 176;
        const float d   = fp16_to_fp32(le16(b));
        const float mn  = fp16_to_fp32(le16(b + 2));
        const int e = k % 256;
        const int g = e / 32, r = e % 32;
        int sc, m;
        scale_min_k4(g, b + 4, &sc, &m);
        const float d1 = d * float(sc), m1 = mn * float(m);
        const uint32_t u1 = 1u << (2 * (g / 2));
        const uint32_t u2 = 2u << (2 * (g / 2));
        const uint8_t byte = b[48 + (g / 2) * 32 + r];
        const uint8_t qb = b[16 + r];
        int q;
        if ((g & 1) == 0) {
            q = int((byte & 0xF) | ((qb & u1) ? 16 : 0));
        } else {
            q = int((byte >> 4) | ((qb & u2) ? 16 : 0));
        }
        return d1 * float(q) - m1;
    }
    case Type::Q6_K: {                       // ggml dequantize_row_q6_K
        const uint8_t * b = base + size_t(k / 256) * 210;
        const float d = fp16_to_fp32(le16(b + 208));
        const int e = k % 256;
        const int h = e / 128, l = e % 128;
        const int q4 = l / 32, m = l % 32;
        const int qlb = h * 64 + (q4 & 1) * 32 + m;
        const int qhb = h * 32 + m;
        const int scb = h * 8 + q4 * 2 + (m / 16);
        const uint8_t qlv = b[qlb];
        const uint8_t qhv = b[128 + qhb];
        const int scv = int(int8_t(b[192 + scb]));
        const int q = int((qlv >> (4 * (q4 >> 1))) & 0xF) |
                     int(((qhv >> (2 * q4)) & 3) << 4);
        return d * float(scv) * float(q - 32);
    }
    case Type::Q2_K: {                       // ggml dequantize_row_q2_K (d, dmin, scales[16], qs[64])
        const uint8_t * b = base + size_t(k / 256) * 84;
        // ggml block_q2_K: scales[16]@0, qs[64]@16, d/min fp16@80/82 (dm last)
        const uint8_t * sc = b + 0;           // scales[16] (uint8)
        const uint8_t * qs = b + 16;          // qs[64]
        const float d  = fp16_to_fp32(le16(b + 80));
        const float mn = fp16_to_fp32(le16(b + 82));
        const int e = k % 256, ni = e / 128, rem = e % 128;
        const int j = rem / 32, half = (rem / 16) % 2, l = rem % 16;
        const int si = ni * 8 + j * 2 + half;
        const float dl = d * float(sc[si] & 0xF);
        const float ml = mn * float(sc[si] >> 4);
        const uint8_t qb = qs[ni * 32 + l + half * 16];
        const int q2 = int((qb >> (2 * j)) & 3);
        return dl * float(q2) - ml;
    }
    case Type::Q3_K: {                       // ggml dequantize_row_q3_K per-element (matches block loop)
        const uint8_t * b = base + size_t(k / 256) * 110;
        const float d = fp16_to_fp32(le16(b + 108));
        const uint8_t * qs = b + 32, * hm = b + 0, * sc12 = b + 96;
        uint32_t aux[4] = {0,0,0,0};
        aux[0] = uint32_t(sc12[0])|(uint32_t(sc12[1])<<8)|(uint32_t(sc12[2])<<16)|(uint32_t(sc12[3])<<24);
        aux[1] = uint32_t(sc12[4])|(uint32_t(sc12[5])<<8)|(uint32_t(sc12[6])<<16)|(uint32_t(sc12[7])<<24);
        aux[2] = uint32_t(sc12[8])|(uint32_t(sc12[9])<<8)|(uint32_t(sc12[10])<<16)|(uint32_t(sc12[11])<<24);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0]>>4)&0x0f0f0f0fu)|(((tmp>>4)&0x03030303u)<<4);
        aux[3] = ((aux[1]>>4)&0x0f0f0f0fu)|(((tmp>>6)&0x03030303u)<<4);
        aux[0] = (aux[0]&0x0f0f0f0fu)|(((tmp>>0)&0x03030303u)<<4);
        aux[1] = (aux[1]&0x0f0f0f0fu)|(((tmp>>2)&0x03030303u)<<4);
        const int8_t* sc = reinterpret_cast<const int8_t*>(aux);
        const int e = k % 256, ni = e / 128, rem = e % 128;
        const int j = rem / 32, half = (rem / 16) % 2, l = rem % 16;
        const int si = ni * 8 + j * 2 + half;
        const float dl = d * float(sc[si] - 32);
        const uint8_t qb = qs[ni * 32 + l + half * 16];
        const int q3 = int((qb >> (2 * j)) & 3);
        const int hbit = int((hm[l + half * 16] & (1 << (j + ni * 4))) ? 0 : 4);  // mask carried across ni halves
        return dl * (float(q3) - float(hbit));
    }
    case Type::IQ4_NL: {                     // ggml dequantize_row_iq4_nl (d fp16, qs[16], 32 elems/block)
        const uint8_t * b = base + size_t(k / 32) * 18;
        const float d = fp16_to_fp32(le16(b + 0));
        const uint8_t * qs = b + 2;
        const int p = k % 32;
        const uint8_t byte = qs[p / 2];
        const int nib = (p & 1) ? int(byte >> 4) : int(byte & 0xF);
        static const int8_t kv[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        return d * float(kv[nib]);
    }
    default:
        return 0.0f;
    }
}

}  // namespace

float dequant_element(const uint8_t * base, int k, Type t) {
    return dequant_one(base, k, t);
}

// ---------------------------------------------------------------------------
// CPU device — scalar reference, correct by construction
// ---------------------------------------------------------------------------

namespace {

struct CpuDevice final : Device {
    std::string name() const override { return "CPU(scalar)"; }

    std::unique_ptr<DeviceBuffer> alloc(size_t size) override {
        auto b = std::make_unique<DeviceBuffer>();
        b->size = size;
        b->host.assign(size, 0);
        return b;
    }
    void set(DeviceBuffer & b, const void * src, size_t off, size_t n) override {
        std::memcpy(b.host.data() + off, src, n);
    }
    void get(const DeviceBuffer & b, void * dst, size_t off, size_t n) const override {
        std::memcpy(dst, b.host.data() + off, n);
    }

    std::unique_ptr<WeightMatrix> pack_weights(Type type, const uint8_t * src,
                                               int K, int N, std::string & err) override {
        if (shader_mode(type) < 0) { err = "unsupported weight type"; return nullptr; }
        auto w = std::make_unique<WeightMatrix>();
        w->type = type;
        w->K = K;
        w->N = N;
        w->native = src;               // the CPU reads the GGUF bytes directly
        w->row_words = packed_row_words(type, K);
        const size_t row = native_row_bytes(type, K);
        w->deq.resize(size_t(K) * N);
        #pragma omp parallel for schedule(static)
        for (int n = 0; n < N; ++n) {
            const uint8_t * r = src + size_t(n) * row;
            float * d = w->deq.data() + size_t(n) * K;
            for (int k = 0; k < K; ++k) d[k] = dequant_one(r, k, type);
        }
        return w;
    }

    int gemv(const WeightMatrix & w, int row0, int rows,
             const DeviceBuffer & x, DeviceBuffer & y) override {
        const uint8_t * ap = w.native;
        const float * xp = reinterpret_cast<const float *>(x.host.data());
        float * yp = reinterpret_cast<float *>(y.host.data());
        const size_t row = native_row_bytes(w.type, w.K);
        if (!w.deq.empty()) {
            const float * wp = w.deq.data();
            #pragma omp parallel for schedule(static)
            for (int n = 0; n < rows; ++n) {
                const float * r = wp + size_t(row0 + n) * w.K;
                double acc = 0.0;
                for (int k = 0; k < w.K; ++k) acc += double(r[k]) * double(xp[k]);
                yp[row0 + n] = float(acc);
            }
            return 0;
        }
        for (int n = 0; n < rows; n++) {
            const uint8_t * r = ap + size_t(row0 + n) * row;
            double acc = 0.0;
            for (int k = 0; k < w.K; k++) {
                acc += double(dequant_one(r, k, w.type)) * xp[k];
            }
            yp[row0 + n] = float(acc);
        }
        return 0;
    }

    // y += w.x — folds the residual add into the projection so a layer needs one
    // dispatch instead of two. Decode is dispatch-bound (~10 us per GL call), so
    // this is worth more than any kernel tweak.
    int gemv_acc(const WeightMatrix & w, int row0, int rows,
                 const DeviceBuffer & x, DeviceBuffer & y) override {
        const uint8_t * ap = w.native;
        const float * xp = reinterpret_cast<const float *>(x.host.data());
        float * yp = reinterpret_cast<float *>(y.host.data());
        const size_t row = native_row_bytes(w.type, w.K);
        if (!w.deq.empty()) {
            const float * wp = w.deq.data();
            #pragma omp parallel for schedule(static)
            for (int n = 0; n < rows; ++n) {
                const float * r = wp + size_t(row0 + n) * w.K;
                double acc = double(yp[row0 + n]);
                for (int k = 0; k < w.K; ++k) acc += double(r[k]) * double(xp[k]);
                yp[row0 + n] = float(acc);
            }
            return 0;
        }
        for (int n = 0; n < rows; n++) {
            const uint8_t * r = ap + size_t(row0 + n) * row;
            double acc = double(yp[row0 + n]);
            for (int k = 0; k < w.K; k++) {
                acc += double(dequant_one(r, k, w.type)) * xp[k];
            }
            yp[row0 + n] = float(acc);
        }
        return 0;
    }

    void rmsnorm(const DeviceBuffer & x, const DeviceBuffer & w,
                 DeviceBuffer & y, int n, float eps) override {
        const float * xp = reinterpret_cast<const float *>(x.host.data());
        const float * wp = reinterpret_cast<const float *>(w.host.data());
        float * yp = reinterpret_cast<float *>(y.host.data());
        double ss = 0.0;
        for (int i = 0; i < n; i++) { ss += double(xp[i]) * double(xp[i]); }
        const double inv = 1.0 / std::sqrt(ss / double(n) + double(eps));
        for (int i = 0; i < n; i++) { yp[i] = float(double(xp[i]) * double(wp[i]) * inv); }
    }

    void qk_norm(DeviceBuffer & x, const DeviceBuffer & w,
                 int n_heads, int head_dim, float eps) override {
        float * xp = reinterpret_cast<float *>(x.host.data());
        const float * wp = reinterpret_cast<const float *>(w.host.data());
        for (int h = 0; h < n_heads; h++) {
            float * v = xp + size_t(h) * size_t(head_dim);
            double ss = 0.0;
            for (int d = 0; d < head_dim; d++) { ss += double(v[d]) * double(v[d]); }
            const double inv = 1.0 / std::sqrt(ss / double(head_dim) + double(eps));
            for (int d = 0; d < head_dim; d++) { v[d] = float(double(v[d]) * inv * double(wp[d])); }
        }
    }

    void softmax(const DeviceBuffer & x, DeviceBuffer & y, int n) override {
        const float * xp = reinterpret_cast<const float *>(x.host.data());
        float * yp = reinterpret_cast<float *>(y.host.data());
        float mx = -INFINITY;
        for (int i = 0; i < n; i++) { mx = std::fmax(mx, xp[i]); }
        double sum = 0.0;
        for (int i = 0; i < n; i++) { yp[i] = std::exp(xp[i] - mx); sum += yp[i]; }
        const double inv = 1.0 / sum;
        for (int i = 0; i < n; i++) { yp[i] = float(double(yp[i]) * inv); }
    }

    void silu(const DeviceBuffer & x, DeviceBuffer & y, int n) override {
        const float * xp = reinterpret_cast<const float *>(x.host.data());
        float * yp = reinterpret_cast<float *>(y.host.data());
        for (int i = 0; i < n; i++) {
            const double t = xp[i];
            yp[i] = float(t / (1.0 + std::exp(-t)));
        }
    }

    void add(const DeviceBuffer & x, const DeviceBuffer & y,
             DeviceBuffer & out, int n) override {
        const float * xp = reinterpret_cast<const float *>(x.host.data());
        const float * yp = reinterpret_cast<const float *>(y.host.data());
        float * op = reinterpret_cast<float *>(out.host.data());
        for (int i = 0; i < n; i++) { op[i] = xp[i] + yp[i]; }
    }
    void add_scaled(const DeviceBuffer & x, DeviceBuffer & y,
                    float scale, int n) override {
        const float * xp = reinterpret_cast<const float *>(x.host.data());
        float * yp = reinterpret_cast<float *>(y.host.data());
        for (int i = 0; i < n; i++) { yp[i] += scale * xp[i]; }
    }
    void mul(const DeviceBuffer & x, const DeviceBuffer & y,
             DeviceBuffer & out, int n) override {
        const float * xp = reinterpret_cast<const float *>(x.host.data());
        const float * yp = reinterpret_cast<const float *>(y.host.data());
        float * op = reinterpret_cast<float *>(out.host.data());
        for (int i = 0; i < n; i++) { op[i] = xp[i] * yp[i]; }
    }
    void attn_scores(const DeviceBuffer & q, const DeviceBuffer & k_cache,
                     DeviceBuffer & scores, int head_dim, int n_kv, float scale) override {
        const float * qp = reinterpret_cast<const float *>(q.host.data());
        const float * kp = reinterpret_cast<const float *>(k_cache.host.data());
        float * sp = reinterpret_cast<float *>(scores.host.data());
        for (int j = 0; j < n_kv; j++) {
            double acc = 0.0;
            for (int d = 0; d < head_dim; d++) { acc += double(qp[d]) * double(kp[j * head_dim + d]); }
            sp[j] = float(acc * double(scale));
        }
    }
    void attn_vsum(const DeviceBuffer & probs, const DeviceBuffer & v_cache,
                   DeviceBuffer & out, int head_dim, int n_kv) override {
        const float * pp = reinterpret_cast<const float *>(probs.host.data());
        const float * vp = reinterpret_cast<const float *>(v_cache.host.data());
        float * op = reinterpret_cast<float *>(out.host.data());
        for (int d = 0; d < head_dim; d++) {
            double acc = 0.0;
            for (int j = 0; j < n_kv; j++) { acc += double(pp[j]) * double(vp[j * head_dim + d]); }
            op[d] = float(acc);
        }
    }
    // -- device-resident attention over all heads --
    void rope(const DeviceBuffer & x, int n_heads, int head_dim,
              int pos, float base) override {
        // In place: RoPE is given a mutable buffer by the caller, but the op
        // signature shares the const-by-default convention of the other ops.
        float * p = reinterpret_cast<float *>(const_cast<uint8_t *>(x.host.data()));
        const int half = head_dim / 2;
        for (int h = 0; h < n_heads; h++) {
            float * xh = p + size_t(h) * head_dim;
            for (int i = 0; i < half; i++) {
                const float freq = 1.0f / std::pow(base, float(2 * i) / float(head_dim));
                const float ang = float(pos) * freq;
                const float c = std::cos(ang), s = std::sin(ang);
                const float x0 = xh[i], x1 = xh[i + half];
                xh[i] = x0 * c - x1 * s;
                xh[i + half] = x0 * s + x1 * c;
            }
        }
    }
    void attn_scores_mh(const DeviceBuffer & q, const DeviceBuffer & kc,
                        DeviceBuffer & scores, int n_head, int heads_per_kv,
                        int head_dim, int n_kv, int kv_stride, float scale) override {
        const float * qp = reinterpret_cast<const float *>(q.host.data());
        const float * kp = reinterpret_cast<const float *>(kc.host.data());
        float * sp = reinterpret_cast<float *>(scores.host.data());
        for (int h = 0; h < n_head; h++) {
            const float * qh = qp + size_t(h) * head_dim;
            const int kbase = (h / heads_per_kv) * head_dim;
            float * sh = sp + size_t(h) * n_kv;
            for (int j = 0; j < n_kv; j++) {
                const float * kj = kp + size_t(j) * kv_stride + kbase;
                double acc = 0.0;
                for (int d = 0; d < head_dim; d++) { acc += double(qh[d]) * double(kj[d]); }
                sh[j] = float(acc * double(scale));
            }
        }
    }
    void softmax_rows(const DeviceBuffer & x, DeviceBuffer & y, int rows, int n) override {
        const float * xp = reinterpret_cast<const float *>(x.host.data());
        float * yp = reinterpret_cast<float *>(y.host.data());
        for (int r = 0; r < rows; r++) {
            const float * xr = xp + size_t(r) * n;
            float * yr = yp + size_t(r) * n;
            float mx = -3.402823466e38f;
            for (int i = 0; i < n; i++) { mx = std::max(mx, xr[i]); }
            double s = 0.0;
            for (int i = 0; i < n; i++) { s += double(std::exp(xr[i] - mx)); }
            const double inv = 1.0 / s;
            for (int i = 0; i < n; i++) { yr[i] = float(double(std::exp(xr[i] - mx)) * inv); }
        }
    }
    void attn_vsum_mh(const DeviceBuffer & probs, const DeviceBuffer & vc,
                      DeviceBuffer & out, int n_head, int heads_per_kv,
                      int head_dim, int n_kv, int kv_stride) override {
        const float * pp = reinterpret_cast<const float *>(probs.host.data());
        const float * vp = reinterpret_cast<const float *>(vc.host.data());
        float * op = reinterpret_cast<float *>(out.host.data());
        for (int h = 0; h < n_head; h++) {
            const float * pr = pp + size_t(h) * n_kv;
            const int vbase = (h / heads_per_kv) * head_dim;
            float * oh = op + size_t(h) * head_dim;
            for (int d = 0; d < head_dim; d++) {
                double acc = 0.0;
                for (int j = 0; j < n_kv; j++) {
                    acc += double(pr[j]) * double(vp[size_t(j) * kv_stride + vbase + d]);
                }
                oh[d] = float(acc);
            }
        }
    }
    void copy(const DeviceBuffer & dst, size_t doff,
              const DeviceBuffer & src, size_t soff, size_t n) override {
        std::memcpy(reinterpret_cast<uint8_t *>(const_cast<uint8_t *>(dst.host.data())) + doff,
                    reinterpret_cast<const uint8_t *>(src.host.data()) + soff, n);
    }
};

}  // namespace

std::unique_ptr<Device> make_cpu_device() {
    return std::make_unique<CpuDevice>();
}

// Residency is a no-op on devices that hold nothing (the CPU reads the GGUF
// bytes where they already are).
bool Device::set_resident(WeightMatrix &, int, int, std::string &) {
    return true;
}

bool Device::prepare_streaming(WeightMatrix &, std::string &) {
    return true;
}

// ---------------------------------------------------------------------------
// GL device — the shader path, behind our own interface
// ---------------------------------------------------------------------------

namespace {

// -- runtime loading, and context creation (see backend/shader_backend.cpp) --
// The GL entry points are resolved at run time on both platforms. What differs
// is the library and the context creation:
//   Linux   libEGL.so.1 / libGL.so.1, EGL surfaceless context
//   Windows opengl32.dll, WGL on a hidden helper window
#ifdef _WIN32

typedef void   * NWGLContext;     // HGLRC
typedef void   * NWGLDisplay;     // unused; WGL needs no display handle
#define NW_GL_NO_CONTEXT   ((NWGLContext) 0)

#define WGL_CONTEXT_MAJOR_VERSION_ARB  0x2091
#define WGL_CONTEXT_MINOR_VERSION_ARB  0x2092
#define WGL_CONTEXT_PROFILE_MASK_ARB   0x9126
#define WGL_CONTEXT_CORE_PROFILE_BIT_ARB 0x00000001

typedef NWGLContext (*WglCreateContextAttribsARBProc)(void *, NWGLContext, const int *);
typedef int          (*WglChoosePixelFormatARBProc)(void *, const int *, const float *, unsigned, int *, unsigned *);
typedef const char * (*WglGetExtensionsStringEXTProc)(void);
typedef const char * (*WglGetExtensionsStringARBProc)(void *, void *);

#else  // !_WIN32

typedef void * EGLDisplay;
typedef void * EGLContext;
typedef void * EGLSurface;
typedef void * EGLConfig;
typedef int    EGLint;
typedef unsigned int EGLBoolean;
typedef unsigned int EGLenum;

#define NW_GL_NO_CONTEXT   ((EGLContext) 0)

#define NW_EGL_DEFAULT_DISPLAY   ((void *) 0)
#define NW_EGL_NO_DISPLAY        ((EGLDisplay) 0)
#define NW_EGL_NO_SURFACE        ((EGLSurface) 0)
#define NW_EGL_PBUFFER_BIT       0x0001
#define NW_EGL_OPENGL_BIT        0x0008
#define NW_EGL_NONE              0x3038
#define NW_EGL_OPENGL_API        0x30A2
#define NW_EGL_PLATFORM_DEVICE_EXT 0x313F
#define NW_EGL_SURFACE_TYPE      0x3033
#define NW_EGL_RENDERABLE_TYPE   0x3040
#define NW_EGL_CTX_MAJOR         0x3098
#define NW_EGL_CTX_MINOR         0x30FB
#define NW_EGL_CTX_PROFILE_MASK  0x30FD
#define NW_EGL_CORE_PROFILE_BIT  0x00000001

#endif  // _WIN32

struct GlLib {
    int device_index = -1;          // EGL device this context is on (-1 = default display)
#ifdef _WIN32
    HMODULE gl = nullptr;                 // opengl32.dll
    NWGLContext context = NW_GL_NO_CONTEXT;
    void * win_dc = nullptr;              // DC of the hidden helper window
    void * win_hwnd = nullptr;
    WglCreateContextAttribsARBProc wglCreateContextAttribsARB = nullptr;
    const char * (*wglGetProcAddress_)(const char *) = nullptr;
    void (*wglDeleteContext)(NWGLContext) = nullptr;
    int  (*wglMakeCurrent)(void *, NWGLContext) = nullptr;
    NWGLContext (*wglCreateContext)(void *) = nullptr;
    void (*wglGetLastError)(void) = nullptr;
#else
    void * egl = nullptr;
    void * gl = nullptr;
    EGLDisplay display = NW_EGL_NO_DISPLAY;
    EGLContext context = NW_GL_NO_CONTEXT;
    EGLDisplay (*eglGetDisplay)(void *) = nullptr;
    EGLBoolean (*eglInitialize)(EGLDisplay, EGLint *, EGLint *) = nullptr;
    EGLBoolean (*eglBindAPI)(EGLenum) = nullptr;
    EGLBoolean (*eglChooseConfig)(EGLDisplay, const EGLint *, EGLConfig *, EGLint, EGLint *) = nullptr;
    EGLContext (*eglCreateContext)(EGLDisplay, EGLConfig, EGLContext, const EGLint *) = nullptr;
    EGLBoolean (*eglMakeCurrent)(EGLDisplay, EGLSurface, EGLSurface, EGLContext) = nullptr;
    EGLBoolean (*eglDestroyContext)(EGLDisplay, EGLContext) = nullptr;
    EGLBoolean (*eglTerminate)(EGLDisplay) = nullptr;
    EGLBoolean (*eglQueryDevicesEXT)(EGLint, void *, EGLint *) = nullptr;
    EGLDisplay (*eglGetPlatformDisplayEXT)(EGLenum, void *, const EGLint *) = nullptr;
    void *     (*eglGetProcAddress)(const char *) = nullptr;
#endif

    void     (*glGenBuffers)(GLsizei, GLuint *) = nullptr;
    void     (*glBindBuffer)(GLenum, GLuint) = nullptr;
    void     (*glBufferData)(GLenum, GLsizeiptr, const void *, GLenum) = nullptr;
    void     (*glBufferSubData)(GLenum, GLintptr, GLsizeiptr, const void *) = nullptr;
    void *   (*glMapBufferRange)(GLenum, GLintptr, GLsizeiptr, GLbitfield) = nullptr;
    GLboolean(*glUnmapBuffer)(GLenum) = nullptr;
    void     (*glDeleteBuffers)(GLsizei, const GLuint *) = nullptr;
    GLenum   (*glGetError)(void) = nullptr;
    void     (*glGetIntegerv)(GLenum, GLint *) = nullptr;
    void     (*glGetIntegeri_v)(GLenum, GLuint, GLint *) = nullptr;
    const char * (*glGetString)(GLenum) = nullptr;
    GLuint   (*glCreateShader)(GLenum) = nullptr;
    void     (*glShaderSource)(GLuint, GLsizei, const char * const *, const GLint *) = nullptr;
    void     (*glCompileShader)(GLuint) = nullptr;
    void     (*glGetShaderiv)(GLuint, GLenum, GLint *) = nullptr;
    void     (*glGetShaderInfoLog)(GLuint, GLsizei, GLsizei *, char *) = nullptr;
    void     (*glDeleteShader)(GLuint) = nullptr;
    GLuint   (*glCreateProgram)(void) = nullptr;
    void     (*glAttachShader)(GLuint, GLuint) = nullptr;
    void     (*glLinkProgram)(GLuint) = nullptr;
    void     (*glGetProgramiv)(GLuint, GLenum, GLint *) = nullptr;
    void     (*glGetProgramInfoLog)(GLuint, GLsizei, GLsizei *, char *) = nullptr;
    void     (*glUseProgram)(GLuint) = nullptr;
    GLint    (*glGetUniformLocation)(GLuint, const char *) = nullptr;
    void     (*glUniform1i)(GLint, GLint) = nullptr;
    void     (*glUniform1f)(GLint, GLfloat) = nullptr;
    void     (*glBindBufferBase)(GLenum, GLuint, GLuint) = nullptr;
    void     (*glDispatchCompute)(GLuint, GLuint, GLuint) = nullptr;
    void     (*glMemoryBarrier)(GLbitfield) = nullptr;
    void     (*glFinish)(void) = nullptr;   // profiling only: a true device sync
    // GPU timer queries (GL_TIME_ELAPSED) — profiling only, optional
    void     (*glGenQueries)(GLsizei, GLuint *) = nullptr;
    void     (*glDeleteQueries)(GLsizei, const GLuint *) = nullptr;
    void     (*glBeginQuery)(GLenum, GLuint) = nullptr;
    void     (*glEndQuery)(GLenum) = nullptr;
    // GLuint64 is not defined here (no GL headers are included), so spell it out.
    void     (*glGetQueryObjectui64v)(GLuint, GLenum, unsigned long long *) = nullptr;

    // texture path (GL 3.3; no SSBO, no compute shader)
    void     (*glGenTextures)(GLsizei, GLuint *) = nullptr;
    void     (*glDeleteTextures)(GLsizei, const GLuint *) = nullptr;
    void     (*glBindTexture)(GLenum, GLuint) = nullptr;
    void     (*glActiveTexture)(GLenum) = nullptr;
    void     (*glTexParameteri)(GLenum, GLenum, GLint) = nullptr;
    void     (*glTexImage2D)(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *) = nullptr;
    void     (*glGenFramebuffers)(GLsizei, GLuint *) = nullptr;
    void     (*glDeleteFramebuffers)(GLsizei, const GLuint *) = nullptr;
    void     (*glBindFramebuffer)(GLenum, GLuint) = nullptr;
    void     (*glFramebufferTexture2D)(GLenum, GLenum, GLenum, GLuint, GLint) = nullptr;
    GLenum   (*glCheckFramebufferStatus)(GLenum) = nullptr;
    void     (*glGenVertexArrays)(GLsizei, GLuint *) = nullptr;
    void     (*glBindVertexArray)(GLuint) = nullptr;
    void     (*glEnableVertexAttribArray)(GLuint) = nullptr;
    void     (*glVertexAttribPointer)(GLuint, GLint, GLenum, GLboolean, GLsizei, const void *) = nullptr;
    void     (*glViewport)(GLint, GLint, GLsizei, GLsizei) = nullptr;
    void     (*glClearColor)(GLfloat, GLfloat, GLfloat, GLfloat) = nullptr;
    void     (*glClear)(GLbitfield) = nullptr;
    void     (*glDrawArrays)(GLenum, GLint, GLsizei) = nullptr;
    void     (*glReadPixels)(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *) = nullptr;
    void     (*glDisable)(GLenum) = nullptr;
    // Buffer-to-buffer copy. GL 3.1+, so available in the 3.3 context the texture
    // path runs on; a KV cache write is then a copy with no host round trip.
    void     (*glCopyBufferSubData)(GLenum, GLenum, GLintptr, GLintptr, GLsizeiptr) = nullptr;

    // Resolve every GL entry point. The GLSL source below is identical on both
    // platforms; only this table's source differs.
    //   Windows: opengl32.dll exports only OpenGL 1.1. Everything above that
    //            (compute shaders, SSBOs, glMapBufferRange) is obtained from
    //            the *current context* through wglGetProcAddress, so the
    //            context must exist before this runs.
    //   Linux:   the entry points are exported directly by libGL.
    // Entry points both paths need. A failure here is fatal for either.
    // Resolve through the current context: dlsym when libGL exports the symbol,
    // otherwise the context's own loader (eglGetProcAddress / wglGetProcAddress).
    // GL 3.x entry points are not guaranteed to be exported by libGL on older
    // drivers, and that is exactly the failure class that keeps a 3.3-only card
    // from starting.
    void *gl_proc(const char *name) {
#ifdef _WIN32
        if (wglGetProcAddress_) {
            void *p = reinterpret_cast<void *>(wglGetProcAddress_(name));
            if (p) { return p; }
        }
        return reinterpret_cast<void *>(GetProcAddress(gl, name));
#else
        if (getenv("NW_GL_EGL_PROC")) {
            // Diagnostic: force the context loader for every symbol, bypassing
            // libGL exports. Use it to tell "libGL does not export this GL 3.x
            // entry point" from "the driver does not implement it".
            if (eglGetProcAddress) { return eglGetProcAddress(name); }
            return nullptr;
        }
        void *p = dlsym(gl, name);
        if (p) { return p; }
        if (eglGetProcAddress) { return eglGetProcAddress(name); }
        return nullptr;
#endif
    }

    bool load_base_symbols() {
#define SB(dst, sym) do { \
        dst = reinterpret_cast<decltype(dst)>(gl_proc(sym)); \
        if (!dst) { return false; } \
    } while (0)
        SB(glGetError, "glGetError");
        SB(glGetIntegerv, "glGetIntegerv");
        SB(glGetString, "glGetString");
        SB(glGenBuffers, "glGenBuffers");
        SB(glBindBuffer, "glBindBuffer");
        SB(glBufferData, "glBufferData");
        SB(glBufferSubData, "glBufferSubData");
        SB(glMapBufferRange, "glMapBufferRange");
        SB(glUnmapBuffer, "glUnmapBuffer");
        SB(glDeleteBuffers, "glDeleteBuffers");
        SB(glCreateShader, "glCreateShader");
        SB(glShaderSource, "glShaderSource");
        SB(glCompileShader, "glCompileShader");
        SB(glGetShaderiv, "glGetShaderiv");
        SB(glGetShaderInfoLog, "glGetShaderInfoLog");
        SB(glDeleteShader, "glDeleteShader");
        SB(glCreateProgram, "glCreateProgram");
        SB(glAttachShader, "glAttachShader");
        SB(glLinkProgram, "glLinkProgram");
        SB(glGetProgramiv, "glGetProgramiv");
        SB(glGetProgramInfoLog, "glGetProgramInfoLog");
        SB(glUseProgram, "glUseProgram");
        SB(glGetUniformLocation, "glGetUniformLocation");
        SB(glUniform1i, "glUniform1i");
        SB(glUniform1f, "glUniform1f");
#undef SB
        return true;
    }

    // Compute path only: SSBO dispatch and its barrier are GL 4.2/4.3.
    bool load_compute_symbols() {
#define SC(dst, sym) do { dst = reinterpret_cast<decltype(dst)>(gl_proc(sym)); if (!dst) { return false; } } while (0)
        SC(glBindBufferBase, "glBindBufferBase");
        SC(glDispatchCompute, "glDispatchCompute");
        SC(glGetIntegeri_v, "glGetIntegeri_v");
        SC(glMemoryBarrier, "glMemoryBarrier");
        // Optional: used only by the NW_PROFILE_SYNC diagnostic. Absence is not
        // fatal, so it is resolved separately rather than through SC.
#ifdef _WIN32
        { const char * _p = wglGetProcAddress_("glFinish");
          glFinish = reinterpret_cast<decltype(glFinish)>(const_cast<char *>(_p)); }
#else
        glFinish = reinterpret_cast<void (*)(void)>(dlsym(gl, "glFinish"));
#endif
        // Timer queries are optional (profiling); resolve without failing.
#ifdef _WIN32
#define SCO(mem, sym) mem = reinterpret_cast<decltype(mem)>( \
        const_cast<char *>(wglGetProcAddress_(sym)))
#else
#define SCO(mem, sym) mem = reinterpret_cast<decltype(mem)>(dlsym(gl, sym))
#endif
        SCO(glGenQueries, "glGenQueries");
        SCO(glDeleteQueries, "glDeleteQueries");
        SCO(glBeginQuery, "glBeginQuery");
        SCO(glEndQuery, "glEndQuery");
        SCO(glGetQueryObjectui64v, "glGetQueryObjectui64v");
#undef SCO
#undef SC
        return true;
    }

    // Texture path only: textures, FBOs and the fixed-function draw path. All
    // of it is GL 3.0 or older, so a 3.3 context has all of it.
    bool load_texture_symbols() {
#define ST(dst, sym) do { dst = reinterpret_cast<decltype(dst)>(gl_proc(sym)); if (!dst) { return false; } } while (0)
        ST(glGenTextures, "glGenTextures");
        ST(glDeleteTextures, "glDeleteTextures");
        ST(glBindTexture, "glBindTexture");
        ST(glActiveTexture, "glActiveTexture");
        ST(glTexParameteri, "glTexParameteri");
        ST(glTexImage2D, "glTexImage2D");
        ST(glGenFramebuffers, "glGenFramebuffers");
        ST(glDeleteFramebuffers, "glDeleteFramebuffers");
        ST(glBindFramebuffer, "glBindFramebuffer");
        ST(glFramebufferTexture2D, "glFramebufferTexture2D");
        ST(glCheckFramebufferStatus, "glCheckFramebufferStatus");
        ST(glGenVertexArrays, "glGenVertexArrays");
        ST(glBindVertexArray, "glBindVertexArray");
        ST(glEnableVertexAttribArray, "glEnableVertexAttribArray");
        ST(glVertexAttribPointer, "glVertexAttribPointer");
        ST(glViewport, "glViewport");
        ST(glClearColor, "glClearColor");
        ST(glClear, "glClear");
        ST(glDrawArrays, "glDrawArrays");
        ST(glReadPixels, "glReadPixels");
        ST(glDisable, "glDisable");
        ST(glCopyBufferSubData, "glCopyBufferSubData");
#undef ST
        return true;
    }

#ifdef _WIN32
    // --- Windows: opengl32.dll + WGL on a hidden helper window ---
    bool load(std::string & err, int want_major, int want_minor) {
        gl = LoadLibraryA("opengl32.dll");
        if (!gl) { err = "LoadLibrary(opengl32.dll) failed"; return false; }

        wglCreateContext  = reinterpret_cast<decltype(wglCreateContext)>(GetProcAddress(gl, "wglCreateContext"));
        wglMakeCurrent    = reinterpret_cast<decltype(wglMakeCurrent)>(GetProcAddress(gl, "wglMakeCurrent"));
        wglDeleteContext  = reinterpret_cast<decltype(wglDeleteContext)>(GetProcAddress(gl, "wglDeleteContext"));
        if (!wglCreateContext || !wglMakeCurrent || !wglDeleteContext) {
            err = "opengl32.dll has no WGL entry points";
            return false;
        }

        // A WGL context needs a window and a DC. This engine is a command-line
        // program with no window, so make a throwaway invisible one.
        WNDCLASSA wc = {};
        wc.lpfnWndProc = DefWindowProcA;
        wc.hInstance = GetModuleHandleA(nullptr);
        wc.lpszClassName = "nw-gl-hidden";
        if (!RegisterClassA(&wc)) {
            err = "RegisterClassA failed: " + std::to_string(GetLastError());
            return false;
        }
        HWND hwnd = CreateWindowExA(0, wc.lpszClassName, "nw-gl", 0, 0, 0, 1, 1,
                                    nullptr, nullptr, wc.hInstance, nullptr);
        if (!hwnd) {
            err = "CreateWindowExA failed: " + std::to_string(GetLastError());
            return false;
        }
        win_hwnd = hwnd;
        HDC dc = GetDC(hwnd);
        if (!dc) {
            err = "GetDC failed: " + std::to_string(GetLastError());
            return false;
        }
        win_dc = dc;

        // 32-bit colour, draw to window, support OpenGL. wglChoosePixelFormatARB
        // would let us ask for a specific profile; the compatibility pixel
        // format is enough, and the ARB path is used for the context itself.
        PIXELFORMATDESCRIPTOR pfd = {};
        pfd.nSize = sizeof(pfd);
        pfd.nVersion = 1;
        pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
        pfd.iPixelType = PFD_TYPE_RGBA;
        pfd.cColorBits = 32;
        const int pf = ChoosePixelFormat(dc, &pfd);
        if (pf == 0 || !SetPixelFormat(dc, pf, &pfd)) {
            err = "SetPixelFormat failed: " + std::to_string(GetLastError());
            return false;
        }

        // A throwaway 1.0 context is required to reach the ARB entry points.
        NWGLContext old = wglCreateContext(dc);
        if (!old) {
            err = "wglCreateContext(1.0) failed: " + std::to_string(GetLastError());
            return false;
        }
        if (!wglMakeCurrent(dc, old)) {
            err = "wglMakeCurrent(1.0) failed: " + std::to_string(GetLastError());
            return false;
        }
        wglGetProcAddress_ = reinterpret_cast<decltype(wglGetProcAddress_)>(
            reinterpret_cast<void *>(GetProcAddress(gl, "wglGetProcAddress")));
        if (!wglGetProcAddress_) {
            err = "opengl32.dll has no wglGetProcAddress";
            return false;
        }
        wglCreateContextAttribsARB = reinterpret_cast<WglCreateContextAttribsARBProc>(
            const_cast<char *>(wglGetProcAddress_("wglCreateContextAttribsARB")));
        if (!wglCreateContextAttribsARB) {
            err = "no wglCreateContextAttribsARB (WGL_ARB_create_context missing)";
            wglMakeCurrent(dc, NW_GL_NO_CONTEXT);
            wglDeleteContext(old);
            return false;
        }

        const int attribs[] = {
            WGL_CONTEXT_MAJOR_VERSION_ARB, want_major,
            WGL_CONTEXT_MINOR_VERSION_ARB, want_minor,
            WGL_CONTEXT_PROFILE_MASK_ARB,  WGL_CONTEXT_CORE_PROFILE_BIT_ARB,
            0
        };
        context = wglCreateContextAttribsARB(dc, NW_GL_NO_CONTEXT, attribs);
        if (!context) {
            err = "wglCreateContextAttribsARB(4.6 core) failed: " + std::to_string(GetLastError());
            wglMakeCurrent(dc, NW_GL_NO_CONTEXT);
            wglDeleteContext(old);
            return false;
        }
        if (!wglMakeCurrent(dc, context)) {
            err = "wglMakeCurrent(4.6) failed: " + std::to_string(GetLastError());
            wglDeleteContext(context);
            context = NW_GL_NO_CONTEXT;
            wglDeleteContext(old);
            return false;
        }
        wglDeleteContext(old);
        // Now the modern entry points exist, on this context.
        if (!load_base_symbols()) { err = "missing GL 4.3+ entry points"; return false; }
        return true;
    }
#else
    // --- Linux: libEGL + libGL, surfaceless EGL context ---
    bool load(std::string & err, int want_major, int want_minor, bool allow_software = true) {
        egl = dlopen("libEGL.so.1", RTLD_NOW | RTLD_GLOBAL);
        if (!egl) egl = dlopen("libEGL.so", RTLD_NOW | RTLD_GLOBAL);
        gl = dlopen("libGL.so.1", RTLD_NOW | RTLD_GLOBAL);
        if (!gl) gl = dlopen("libGL.so", RTLD_NOW | RTLD_GLOBAL);
        if (!egl || !gl) { err = "dlopen libEGL/libGL failed"; return false; }
#define S(lib, dst, sym) do { dst = reinterpret_cast<decltype(dst)>(dlsym(lib, sym)); if (!dst) { err = std::string("missing ") + sym; return false; } } while (0)
        S(egl, eglGetDisplay, "eglGetDisplay");
        S(egl, eglInitialize, "eglInitialize");
        S(egl, eglBindAPI, "eglBindAPI");
        S(egl, eglChooseConfig, "eglChooseConfig");
        S(egl, eglCreateContext, "eglCreateContext");
        S(egl, eglMakeCurrent, "eglMakeCurrent");
        S(egl, eglGetProcAddress, "eglGetProcAddress");
        S(egl, eglDestroyContext, "eglDestroyContext");
        S(egl, eglTerminate, "eglTerminate");
#undef S
        // EGL extension entry points are not exported symbols; they come from
        // eglGetProcAddress. Absent on old drivers.
        if (eglGetProcAddress) {
            eglQueryDevicesEXT = reinterpret_cast<decltype(eglQueryDevicesEXT)>(
                eglGetProcAddress("eglQueryDevicesEXT"));
            eglGetPlatformDisplayEXT = reinterpret_cast<decltype(eglGetPlatformDisplayEXT)>(
                eglGetProcAddress("eglGetPlatformDisplayEXT"));
        }

        // Which EGL device the caller asked for. NW_GL_DEVICE is an index into the
        // list eglQueryDevicesEXT returns, so it is stable for a given driver but
        // NOT across driver or hardware changes. Unset (-1) keeps the old
        // "first one that works" behaviour.
        const char * sel_s = getenv("NW_GL_DEVICE");
        const int sel_dev = (sel_s && *sel_s) ? atoi(sel_s) : -1;

        // 1. The default display, which is what a normal X11/Wayland host wants.
        //    Skipped when a specific device was requested: the default belongs to
        //    whichever GPU owns the display, which need not be the requested one.
        std::string edef;
        EGLDisplay dpy = (sel_dev >= 0) ? NW_EGL_NO_DISPLAY
                                        : eglGetDisplay(NW_EGL_DEFAULT_DISPLAY);
        if (dpy != NW_EGL_NO_DISPLAY) {
            std::string e1;
            const bool ok = try_display(dpy, want_major, want_minor, e1);
            edef = e1;
            if (ok) {
                if (allow_software || !software_renderer()) { return true; }
                release_context();
            }
        }

        // 2. Explicit devices. On a hybrid host the default display belongs to
        //    the integrated GPU, so a discrete card below the requested version
        //    is otherwise unreachable. Prefer real silicon over a software
        //    rasteriser and keep the first software one as a fallback.
        if (!eglQueryDevicesEXT || !eglGetPlatformDisplayEXT) {
            err = edef.empty() ? std::string("eglGetDisplay failed") : edef;
            return false;
        }
        EGLint nd = 0;
        eglQueryDevicesEXT(0, nullptr, &nd);
        if (nd <= 0) { err = edef.empty() ? std::string("no EGL devices") : edef; return false; }
        std::vector<void *> devs(size_t(nd), nullptr);
        eglQueryDevicesEXT(nd, devs.data(), &nd);
        int fallback = -1;
        for (int i = 0; i < nd; i++) {
            if (sel_dev >= 0 && i != sel_dev) { continue; }
            EGLDisplay dd = eglGetPlatformDisplayEXT(NW_EGL_PLATFORM_DEVICE_EXT, devs[size_t(i)], nullptr);
            std::string e2;
            if (!try_display(dd, want_major, want_minor, e2)) { continue; }
            const bool sw = software_renderer();
            if (sw) {
                if (fallback < 0) { fallback = i; }
                if (!allow_software) { release_context(); continue; }
                device_index = i;
                return true;
            }
            device_index = i;
            return true;
        }
        // Reached only when no *hardware* device granted the version and
        // software was not allowed. Say so, so the caller can run its software
        // pass rather than silently taking a CPU rasteriser.
        err = "no hardware EGL device granted GL " + std::to_string(want_major) + "." +
              std::to_string(want_minor) +
              (sel_dev >= 0 ? " (NW_GL_DEVICE=" + std::to_string(sel_dev) + ")" : "") +
              (edef.empty() ? "" : " (default display: " + edef + ")");
        return false;
    }

    // Is the current context's renderer a software rasteriser? Deciding this
    // by name is heuristic, but it is what separates "the GPU" from "a CPU
    // pretending to be one" on a hybrid host.
    bool software_renderer() const {
        if (!glGetString) { return false; }
        const char * r = glGetString(GL_RENDERER);
        if (!r) { return false; }
        const std::string s = r;
        return s.find("llvmpipe") != std::string::npos ||
               s.find("softpipe") != std::string::npos ||
               s.find("swrast")  != std::string::npos ||
               s.find("Software") != std::string::npos ||
               s.find("software") != std::string::npos;
    }

    // Bring up a core context on one display. On success `display`/`context`
    // hold it; on failure the display is terminated and nothing is left current.
    bool try_display(EGLDisplay dpy, int want_major, int want_minor, std::string & err) {
        if (dpy == NW_EGL_NO_DISPLAY) { err = "null display"; return false; }
        EGLint emaj = 0, emin = 0;
        if (!eglInitialize(dpy, &emaj, &emin)) { err = "eglInitialize failed"; return false; }
        EGLContext ctx = NW_GL_NO_CONTEXT;
        auto fail = [&](const std::string & m) -> bool {
            if (ctx != NW_GL_NO_CONTEXT && eglDestroyContext) { eglDestroyContext(dpy, ctx); }
            if (eglMakeCurrent) { eglMakeCurrent(dpy, NW_EGL_NO_SURFACE, NW_EGL_NO_SURFACE, NW_GL_NO_CONTEXT); }
            if (eglTerminate) { eglTerminate(dpy); }
            err = m;
            return false;
        };
        if (!eglBindAPI(NW_EGL_OPENGL_API)) { return fail("eglBindAPI(OPENGL) failed"); }
        // eglChooseConfig reports success even when it matched nothing, so the
        // config count is the real test; without a config the context is null
        // and every GL call silently returns zero.
        const EGLint cfg_attribs[] = { NW_EGL_SURFACE_TYPE, NW_EGL_PBUFFER_BIT,
                                       NW_EGL_RENDERABLE_TYPE, NW_EGL_OPENGL_BIT, NW_EGL_NONE };
        EGLConfig config = nullptr;
        EGLint n_configs = 0;
        eglChooseConfig(dpy, cfg_attribs, &config, 1, &n_configs);
        if (n_configs < 1 || !config) { return fail("no EGL config for desktop OpenGL"); }
        const EGLint ctx_attribs[] = { NW_EGL_CTX_MAJOR, want_major, NW_EGL_CTX_MINOR, want_minor,
                                       NW_EGL_CTX_PROFILE_MASK, NW_EGL_CORE_PROFILE_BIT, NW_EGL_NONE };
        ctx = eglCreateContext(dpy, config, NW_GL_NO_CONTEXT, ctx_attribs);
        if (ctx == NW_GL_NO_CONTEXT) {
            return fail("eglCreateContext(" + std::to_string(want_major) + "." +
                        std::to_string(want_minor) + " core) failed");
        }
        if (!eglMakeCurrent(dpy, NW_EGL_NO_SURFACE, NW_EGL_NO_SURFACE, ctx)) {
            return fail("eglMakeCurrent failed");
        }
        if (!load_base_symbols()) { return fail("missing GL 3.3+ entry points"); }
        display = dpy;
        context = ctx;
        return true;
    }

    // Destroy the current context and terminate its display, keeping the
    // resolved entry points so another display can be tried.
    void release_context() {
        if (display != NW_EGL_NO_DISPLAY) {
            if (eglMakeCurrent) { eglMakeCurrent(display, NW_EGL_NO_SURFACE, NW_EGL_NO_SURFACE, NW_GL_NO_CONTEXT); }
            if (context != NW_GL_NO_CONTEXT && eglDestroyContext) { eglDestroyContext(display, context); }
            if (eglTerminate) { eglTerminate(display); }
        }
        display = NW_EGL_NO_DISPLAY;
        context = NW_GL_NO_CONTEXT;
    }
#endif

    // Drop the context and every resolved pointer, so load() can be tried again
    // at a different GL version. Safe to call when nothing was loaded.
    void unload() {
#ifdef _WIN32
        if (win_dc && win_hwnd) { ReleaseDC((HWND)win_hwnd, (HDC)win_dc); }
        if (win_hwnd) { DestroyWindow((HWND)win_hwnd); }
#else
        if (display != NW_EGL_NO_DISPLAY) {
            if (eglMakeCurrent) { eglMakeCurrent(display, NW_EGL_NO_SURFACE, NW_EGL_NO_SURFACE, NW_GL_NO_CONTEXT); }
            if (context != NW_GL_NO_CONTEXT && eglDestroyContext) { eglDestroyContext(display, context); }
            if (eglTerminate) { eglTerminate(display); }
        }
#endif
        std::memset(this, 0, sizeof(*this));
    }
};

// One workgroup per output row; 256 lanes stride over the row and reduce
// through shared memory. `mode` selects the weight layout:
//   0 F32   : native, 1 uint per element
//   1 F16   : native, 2 halves per uint
//   2 Q4_0  : [fp32 d][4 nibble uints]          per 32
//   3 Q5_0  : [fp32 d][uint qh][4 nibble uints] per 32
//   4 Q8_0  : [fp32 d][8 int8 uints]            per 32
//   5 Q4_K  : native [fp16 d|fp16 dmin][12 scales][128 qs]        per 256
//   6 Q5_K  : native [fp16 d|fp16 dmin][12 scales][32 qh][128 qs] per 256
//   7 Q6_K  : repacked [fp32 d][16 scales][128 ql][64 qh]          per 256
//   8 Q4_1  : [fp32 d][fp32 m][4 nibble uints]                     per 32
//   9 Q5_1  : [fp32 d][fp32 m][uint qh][4 nibble uints]            per 32
static const char * k_gemv_cs = R"GLSL(
#version 430
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer W { uint w[]; };
layout(std430, binding = 1) readonly buffer X { float x[]; };
layout(std430, binding = 2) buffer O { float o[]; };   // read-write: gemv_acc reads the row
uniform int K;
uniform int N;
uniform int mode;
uniform int ngrp;      // 32-element groups per row == K/32
uniform int row0;      // first output row this dispatch covers
uniform int wrow0;     // first weight row of the resident window this launch reads
uniform int accum;     // 1 => add into the existing y row instead of overwriting
uniform int rows;      // rows in this dispatch (last batch may be short)
uniform int rows_per_wg; // rows each workgroup computes sequentially
shared float part[256];

float h2f(uint h) {
    uint s = (h >> 15) & 1u;
    uint e = (h >> 10) & 0x1Fu;
    uint m = h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) { return uintBitsToFloat(s << 31); }
        return (s == 1u ? -1.0 : 1.0) * (float(m) * 5.9604644775390625e-8);
    }
    if (e == 31u) { return uintBitsToFloat((s << 31) | 0x7F800000u | (m << 13)); }
    return uintBitsToFloat((s << 31) | ((e + 112u) << 23) | (m << 13));
}

uint byte_of(uint w, int i) { return (w >> (8*i)) & 0xFFu; }

// ggml get_scale_min_k4; s0/s1/s2 are the three uints holding the 12 scale bytes
void scale_min_k4(int j, uint s0, uint s1, uint s2, out int sc, out int mn) {
    if (j < 4) {
        sc = int(byte_of(s0, j)) & 63;
        mn = int(byte_of(s1, j)) & 63;
    } else {
        sc = int(byte_of(s2, j - 4) & 0xFu) | ((int(byte_of(s0, j - 4)) >> 6) << 4);
        mn = int(byte_of(s2, j - 4) >> 4)       | ((int(byte_of(s1, j - 4)) >> 6) << 4);
    }
}

void main() {
    int lane = int(gl_LocalInvocationID.x);
    // One workgroup handles several rows sequentially. The single-row version
    // launched 3072 workgroups per Q4_K expert GEMV; on Pascal the workgroup
    // overhead dominated the tiny reduction. Math per row is unchanged.
    for (int rr = 0; rr < rows_per_wg; rr++) {
    int n    = int(gl_WorkGroupID.x) * rows_per_wg + rr;
    if (n >= rows) { break; }
    uint wrow = uint(n) + wrow0;   // resident-window row, not global row
    // Only lane 0 seeds the accumulator: the reduction sums every lane's part,
    // so seeding all of them would add the residual 256 times.
    float acc = (accum != 0 && lane == 0) ? o[row0 + uint(n)] : 0.0;

    if (mode == 0) {
        for (int k = lane; k < K; k += 256)
            acc += uintBitsToFloat(w[uint(n)*K + k]) * x[k];
    } else if (mode == 1) {
        for (int g = lane; g < ngrp; g += 256) {
            uint base = uint((wrow*ngrp + g) * 16);
            for (int k = 0; k < 32; k++) {
                uint u = w[base + (k >> 1)];
                uint hb = ((k & 1) == 0) ? (u & 0xFFFFu) : (u >> 16);
                acc += h2f(hb) * x[g*32 + k];
            }
        }
    } else if (mode == 2) {
        for (int g = lane; g < ngrp; g += 256) {
            uint base = uint((wrow*ngrp + g) * 5);
            float d = uintBitsToFloat(w[base]);
            for (int k = 0; k < 32; k++) {
                int j = k & 15;
                uint qv = w[base + 1 + (j >> 2)];
                int bv = int((qv >> (8*(j & 3))) & 0xFFu);
                int q = ((k < 16) ? (bv & 0xF) : (bv >> 4)) - 8;
                acc += d * float(q) * x[g*32 + k];
            }
        }
    } else if (mode == 3) {
        for (int g = lane; g < ngrp; g += 256) {
            uint base = uint((wrow*ngrp + g) * 6);
            float d = uintBitsToFloat(w[base]);
            uint qh = w[base + 1];
            for (int k = 0; k < 32; k++) {
                int j = k & 15;
                uint qv = w[base + 2 + (j >> 2)];
                int bv = int((qv >> (8*(j & 3))) & 0xFFu);
                int q = (k < 16) ? (bv & 0xF) : (bv >> 4);
                // ggml: xh_0 = ((qh >> j) << 4) & 0x10, xh_1 = (qh >> (j+12)) & 0x10
                uint bit = (k < 16) ? (((qh >> j) << 4) & 0x10u) : ((qh >> (j + 12)) & 0x10u);
                acc += d * float((q | int(bit)) - 16) * x[g*32 + k];
            }
        }
    } else if (mode == 4) {
        for (int g = lane; g < ngrp; g += 256) {
            uint base = uint((wrow*ngrp + g) * 9);
            float d = uintBitsToFloat(w[base]);
            for (int k = 0; k < 32; k++) {
                uint qv = w[base + 1 + (k >> 2)];
                int q = int((qv >> (8*(k & 3))) & 0xFFu);
                if (q > 127) { q -= 256; }
                acc += d * float(q) * x[g*32 + k];
            }
        }
    } else if (mode == 5 || mode == 6) {
        // Q4_K / Q5_K native super-blocks
        int nsb = ngrp >> 3;                       // super-blocks per row
        for (int gs = lane; gs < ngrp; gs += 256) {
            int sb = gs >> 3;
            int g  = gs & 7;
            bool is5 = (mode == 6);
            uint words = is5 ? 44u : 36u;
            // qs starts right after d/dmin + the 12 scale bytes (byte 16) in
            // Q4_K, but Q5_K inserts its 32 qh bytes there, so qs is at byte
            // 48. This offset used to be hardcoded to Q5_K's, which made Q4_K
            // read the wrong 128 bytes.
            uint qs_word = is5 ? 12u : 4u;
            uint base = uint((wrow*nsb + sb) * words);
            uint dm = w[base];
            float d  = h2f(dm & 0xFFFFu);
            float mn = h2f(dm >> 16);
            int sc, m;
            scale_min_k4(g, w[base+1], w[base+2], w[base+3], sc, m);
            float d1 = d * float(sc);
            float m1 = mn * float(m);
            uint u1 = 1u << (2*(g >> 1));
            uint u2 = 2u << (2*(g >> 1));
            for (int k = 0; k < 32; k++) {
                int qsw = (g >> 1)*32 + k;         // index into the 128-byte qs
                uint qv = w[base + qs_word + (qsw >> 2)];
                int bv = int((qv >> (8*(qsw & 3))) & 0xFFu);
                int q = ((g & 1) == 0) ? (bv & 0xF) : (bv >> 4);
                if (is5) {
                    uint qhv = w[base + 4 + (k >> 2)];
                    int qb = int((qhv >> (8*(k & 3))) & 0xFFu);
                    uint bit = ((g & 1) == 0) ? ((qb & u1) != 0u ? 16 : 0)
                                              : ((qb & u2) != 0u ? 16 : 0);
                    q |= int(bit);
                }
                acc += (d1 * float(q) - m1) * x[gs*32 + k];
            }
        }
    } else if (mode == 7) {
        // Q6_K repacked super-blocks
        int nsb = ngrp >> 3;
        for (int gs = lane; gs < ngrp; gs += 256) {
            int sb = gs >> 3;
            uint base = uint((wrow*nsb + sb) * 53);
            float d = uintBitsToFloat(w[base]);
            for (int k = 0; k < 32; k++) {
                int e  = gs*32 + k;            // element index within the row
                int el = e & 255;              // ... and within its super-block
                int h  = el >> 7;
                int l  = el & 127;
                int q4 = l >> 5;
                int m  = l & 31;
                int qlb = h*64 + (q4 & 1)*32 + m;
                int qhb = h*32 + m;
                int scb = h*8 + q4*2 + (m >> 4);
                uint qlv = w[base + 5  + (qlb >> 2)];
                int  qv = int((qlv >> (8*(qlb & 3))) & 0xFFu);
                uint qhv = w[base + 37 + (qhb >> 2)];
                int  qhbv = int((qhv >> (8*(qhb & 3))) & 0xFFu);
                uint scv = w[base + 1  + (scb >> 2)];
                int  scbv = int((scv >> (8*(scb & 3))) & 0xFFu);
                if (scbv > 127) { scbv -= 256; }
                int q = ((qv >> (4*(q4 >> 1))) & 0xF) | (((qhbv >> (2*q4)) & 3) << 4);
                acc += d * float(scbv) * float(q - 32) * x[e];
            }
        }
    } else if (mode == 8) {
        // Q4_1: [fp32 d][fp32 m][4 nibble uints] per 32
        for (int g = lane; g < ngrp; g += 256) {
            uint base = uint((wrow*ngrp + g) * 6);
            float d = uintBitsToFloat(w[base]);
            float m = uintBitsToFloat(w[base + 1]);
            for (int k = 0; k < 32; k++) {
                int j = k & 15;
                uint qv = w[base + 2 + (j >> 2)];
                int bv = int((qv >> (8*(j & 3))) & 0xFFu);
                int q = (k < 16) ? (bv & 0xF) : (bv >> 4);
                acc += (d * float(q) + m) * x[g*32 + k];
            }
        }
    } else if (mode == 9) {
        // Q5_1: [fp32 d][fp32 m][uint qh][4 nibble uints] per 32
        for (int g = lane; g < ngrp; g += 256) {
            uint base = uint((wrow*ngrp + g) * 7);
            float d = uintBitsToFloat(w[base]);
            float m = uintBitsToFloat(w[base + 1]);
            uint qh = w[base + 2];
            for (int k = 0; k < 32; k++) {
                int j = k & 15;
                uint qv = w[base + 3 + (j >> 2)];
                int bv = int((qv >> (8*(j & 3))) & 0xFFu);
                int q = (k < 16) ? (bv & 0xF) : (bv >> 4);
                uint bit = (k < 16) ? (((qh >> j) << 4) & 0x10u) : ((qh >> (j + 12)) & 0x10u);
                acc += (d * float(q | int(bit)) + m) * x[g*32 + k];
            }
        }
    } else if (mode == 10) {
        // Q2_K, 21 uints per 256-element block (84 B, no pad): scales[16]@0,
        // qs[64]@16, fp16 d@80, fp16 mn@82.
        int nsb = ngrp >> 3;
        for (int gs = lane; gs < ngrp; gs += 256) {
            int sb = gs >> 3;
            int g  = gs & 7;
            uint base = uint((wrow*nsb + sb) * 21u);
            float d  = h2f(w[base + 20] & 0xFFFFu);
            float mn = h2f(w[base + 20] >> 16);
            int ni = g >> 2;
            int j  = g & 3;
            for (int k = 0; k < 32; k++) {
                int e = gs*32 + k;
                int half = (k >= 16) ? 1 : 0;
                int l  = k & 15;
                int si = ni*8 + j*2 + half;
                int sc = int((w[base + (si >> 2)] >> (8*(si & 3))) & 0xFFu);
                int qb_off = ni*32 + l + half*16;
                uint qv = w[base + 4 + (qb_off >> 2)];
                int qb = int((qv >> (8*(qb_off & 3))) & 0xFFu);
                int q2 = (qb >> (2*j)) & 3;
                acc += d * float(sc & 0xF) * float(q2) - mn * float(sc >> 4);
            }
        }
    } else if (mode == 11) {
        // Q3_K, 28 uints per 256-element block (110 B ggml block + 2 B pad).
        // Byte layout is native: hm[16]@0, qs[64]@32, sc12[12]@96, fp16 d@108.
        int nsb = ngrp >> 3;
        for (int gs = lane; gs < ngrp; gs += 256) {
            int sb = gs >> 3;
            int g  = gs & 7;
            uint base = uint((wrow*nsb + sb) * 28u);
            uint a0 = w[base + 24], a1 = w[base + 25], a2 = w[base + 26];
            uint tmp = a2;
            uint b0 = (a0 & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
            uint b1 = (a1 & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
            uint b2 = ((a0 >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
            uint b3 = ((a1 >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
            float d = h2f(w[base + 27] & 0xFFFFu);
            int ni = g >> 2;
            int j  = g & 3;
            for (int k = 0; k < 32; k++) {
                int e = gs*32 + k;
                int half = (k >= 16) ? 1 : 0;
                int l  = k & 15;
                int si = ni*8 + j*2 + half;
                uint scw = (si >= 12) ? b3 : (si >= 8) ? b2 : (si >= 4) ? b1 : b0;
                int sc = int((scw >> ((si & 3)*8)) & 0xFFu);
                if (sc > 127) { sc -= 256; }
                int qb_off = ni*32 + l + half*16;
                uint qv = w[base + 8 + (qb_off >> 2)];
                int qb = int((qv >> (8*(qb_off & 3))) & 0xFFu);
                int q2 = (qb >> (2*j)) & 3;
                int hm_off = l + half*16;
                uint hmv = w[base + (hm_off >> 2)];
                int hb = int((hmv >> (8*(hm_off & 3))) & 0xFFu);
                int hbit = ((hb & (1 << (j + ni*4))) != 0) ? 0 : 4;
                acc += d * float(sc - 32) * float(q2 - hbit) * x[e];
            }
        }
    }

    part[lane] = acc;
    barrier();
    memoryBarrierShared();
    for (int s = 128; s > 0; s >>= 1) {
        if (lane < s) { part[lane] += part[lane + s]; }
        barrier();
        memoryBarrierShared();
    }
    if (lane == 0) { o[row0 + n] = part[0]; }
    }  // rows_per_wg
}
)GLSL";

// Rowwise ops: one workgroup per call, 256 lanes over the vector.
//   mode 0  RMSNorm   y[i] = x[i] * w[i] * rsqrt(mean(x^2) + eps)
//   mode 1  softmax   y = exp(x - max) / sum(exp(x - max))
//   mode 2  SiLU      y = x * sigmoid(x)
static const char * k_row_cs = R"GLSL(
#version 430
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer X { float x[]; };
layout(std430, binding = 1) readonly buffer W { float w[]; };
layout(std430, binding = 2) writeonly buffer O { float o[]; };
uniform int n;
uniform int mode;
uniform float eps;
uniform int qk_hd;        // head dimension for mode 7 (per-head QK RMSNorm)
shared float part[256];       // max reduction
shared float part_sum[256];   // sum reduction (separate: see below)

float sum_reduce(float v) {
    part_sum[int(gl_LocalInvocationID.x)] = v;
    barrier();
    memoryBarrierShared();
    for (int s = 128; s > 0; s >>= 1) {
        if (int(gl_LocalInvocationID.x) < s) { part_sum[int(gl_LocalInvocationID.x)] += part_sum[int(gl_LocalInvocationID.x) + s]; }
        barrier();
        memoryBarrierShared();
    }
    return part_sum[0];
}

// One value per lane into shared, then read lane 0's copy. The barrier is not
// optional: without it a lane can read part[0] before lane 0's write is visible.
float read_lane0(float v) {
    if (int(gl_LocalInvocationID.x) == 0) { part[0] = v; }
    barrier();
    memoryBarrierShared();
    const float r = part[0];
    barrier();
    memoryBarrierShared();
    return r;
}

void main() {
    int lane = int(gl_LocalInvocationID.x);
    if (mode == 0) {
        float ss = 0.0;
        for (int i = lane; i < n; i += 256) { ss += x[i] * x[i]; }
        const float total = sum_reduce(ss);
        const float inv = inversesqrt(total / float(n) + eps);
        for (int i = lane; i < n; i += 256) { o[i] = x[i] * w[i] * inv; }
    } else if (mode == 1) {
        float mx = -3.402823466e38;
        for (int i = lane; i < n; i += 256) { mx = max(mx, x[i]); }
        part[lane] = mx;
        barrier();
        memoryBarrierShared();
        for (int s = 128; s > 0; s >>= 1) {
            if (lane < s) { part[lane] = max(part[lane], part[lane + s]); }
            barrier();
            memoryBarrierShared();
        }
        // Read the reduced maximum through a barrier: part[0] is written by
        // lane 0 only, and every lane needs the value.
        mx = read_lane0(part[0]);
        float s = 0.0;
        for (int i = lane; i < n; i += 256) { s += exp(x[i] - mx); }
        const float total = sum_reduce(s);
        const float inv = 1.0 / total;
        for (int i = lane; i < n; i += 256) { o[i] = exp(x[i] - mx) * inv; }
    } else if (mode == 2) {
        for (int i = lane; i < n; i += 256) {
            const float t = x[i];
            o[i] = t / (1.0 + exp(-t));
        }
    } else if (mode == 3) {
        for (int i = lane; i < n; i += 256) { o[i] = x[i] + w[i]; }
    } else if (mode == 4) {
        for (int i = lane; i < n; i += 256) { o[i] = x[i] * w[i]; }
    } else if (mode == 5) {
        // fused SiLU(gate) * up -- one dispatch where there used to be two
        for (int i = lane; i < n; i += 256) {
            const float t = x[i];
            o[i] = (t / (1.0 + exp(-t))) * w[i];
        }
    } else if (mode == 6) {
        // MoE accumulation: w holds the running sum, eps carries the expert weight.
        for (int i = lane; i < n; i += 256) { o[i] = w[i] + eps * x[i]; }
    } else if (mode == 7) {
        // Per-head RMSNorm: one workgroup per head, 256 lanes over head_dim.
        // w is head_dim floats shared by every head (Qwen3 Q/K norm). In-place
        // x/o is safe: all reads precede the reduction's barriers.
        int base = int(gl_WorkGroupID.x) * qk_hd;
        float ss = 0.0;
        for (int i = lane; i < qk_hd; i += 256) { float v = x[base + i]; ss += v * v; }
        const float total = sum_reduce(ss);
        const float inv = inversesqrt(total / float(qk_hd) + eps);
        for (int i = lane; i < qk_hd; i += 256) { o[base + i] = x[base + i] * w[i] * inv; }
    }
}
)GLSL";

// Attention over a float KV cache. Mode 0: one workgroup per KV position j,
// scores[j] = scale * dot(q, K_j) (a head_dim reduction). Mode 1: one workgroup,
// each lane accumulates out[d] = sum_j probs[j] * V_j[d] over the cache. Only one
// reduction is live per mode, so a single shared array is safe here (the
// two-reduction race that bit the row shader does not apply).
static const char * k_attn_cs = R"GLSL(
#version 430
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer A { float a[]; };    // q (mode0) or probs (mode1)
layout(std430, binding = 1) readonly buffer KV { float kv[]; };  // K or V cache [n_kv*head_dim]
layout(std430, binding = 2) writeonly buffer O { float o[]; };
uniform int head_dim;
uniform int n_kv;
uniform int mode;
uniform int j0;
uniform float scale;
shared float red[256];
float sum_reduce(float v) {
    red[int(gl_LocalInvocationID.x)] = v;
    barrier();
    memoryBarrierShared();
    for (int s = 128; s > 0; s >>= 1) {
        if (int(gl_LocalInvocationID.x) < s) { red[int(gl_LocalInvocationID.x)] += red[int(gl_LocalInvocationID.x) + s]; }
        barrier();
        memoryBarrierShared();
    }
    return red[0];
}
void main() {
    int lane = int(gl_LocalInvocationID.x);
    if (mode == 0) {
        int j = j0 + int(gl_WorkGroupID.x);
        if (j >= n_kv) { return; }
        float acc = 0.0;
        for (int d = lane; d < head_dim; d += 256) { acc += a[d] * kv[j * head_dim + d]; }
        const float s = sum_reduce(acc);
        if (lane == 0) { o[j] = s * scale; }
    } else {
        for (int d = lane; d < head_dim; d += 256) {
            float acc = 0.0;
            for (int j = 0; j < n_kv; j++) { acc += a[j] * kv[j * head_dim + d]; }
            o[d] = acc;
        }
    }
}
)GLSL";

// Multi-head attention, device-resident. One program, five modes; the point is
// that a whole layer's attention is now THREE dispatches instead of 14 heads x
// (3 uploads + 3 dispatches + 1 readback), and no q/k/v ever leaves the device.
//
//   mode 0 rope          grid = n_head            in place on a and o
//   mode 1 scores mh     grid = n_head * rn      scores[h*n_kv + j]
//   mode 2 softmax rows  grid = rows
//   mode 3 vsum mh       grid = n_head
//   mode 4 copy          grid = ceil(n/256)      o[row0+i] = b[n3+i]
static const char * k_mh_cs = R"GLSL(
#version 430
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer A { float a[]; };
layout(std430, binding = 1) readonly buffer B { float b[]; };
layout(std430, binding = 2) writeonly buffer O { float o[]; };
uniform int mode;
uniform int n;       // head_dim (0,1,3) | count (4)
uniform int n2;      // n_kv (1,2,3)
uniform int n3;      // pos (0) | j tile size (1) | src offset (4)
uniform int n4;      // kv_stride: floats per position (all KV heads) (1,3)
uniform int row0;    // j tile base (1) | dst offset (4)
uniform int hpkv;    // heads_per_kv (1,3)
uniform float param; // rope base (0) | score scale (1)
shared float part[256];

float sum_reduce(float v) {
    part[int(gl_LocalInvocationID.x)] = v;
    barrier();
    memoryBarrierShared();
    for (int s = 128; s > 0; s >>= 1) {
        if (int(gl_LocalInvocationID.x) < s) { part[int(gl_LocalInvocationID.x)] += part[int(gl_LocalInvocationID.x) + s]; }
        barrier();
        memoryBarrierShared();
    }
    return part[0];
}
float read_lane0(float v) {
    if (int(gl_LocalInvocationID.x) == 0) { part[0] = v; }
    barrier();
    memoryBarrierShared();
    const float r = part[0];
    barrier();
    memoryBarrierShared();
    return r;
}
void main() {
    int lane = int(gl_LocalInvocationID.x);
    if (mode == 0) {
        const int h = int(gl_WorkGroupID.x);
        const int base = h * n;
        for (int i = lane; i < n / 2; i += 256) {
            const float freq = 1.0 / pow(param, float(2 * i) / float(n));
            const float ang = float(n3) * freq;
            const float c = cos(ang), s = sin(ang);
            const float x0 = a[base + i], x1 = a[base + i + n / 2];
            o[base + i]         = x0 * c - x1 * s;
            o[base + i + n / 2] = x0 * s + x1 * c;
        }
    } else if (mode == 1) {
        const int rn = n3;
        const int h = int(gl_WorkGroupID.x) / rn;
        const int j = row0 + int(gl_WorkGroupID.x) % rn;
        if (j >= n2) { return; }
        const int qb = h * n;
        const int kb = j * n4 + (h / hpkv) * n;
        float acc = 0.0;
        for (int d = lane; d < n; d += 256) { acc += a[qb + d] * b[kb + d]; }
        const float s = sum_reduce(acc);
        if (lane == 0) { o[h * n2 + j] = s * param; }
    } else if (mode == 2) {
        const int rb = int(gl_WorkGroupID.x) * n2;
        float mx = -3.402823466e38;
        for (int i = lane; i < n2; i += 256) { mx = max(mx, a[rb + i]); }
        part[lane] = mx;
        barrier();
        memoryBarrierShared();
        for (int s = 128; s > 0; s >>= 1) {
            if (lane < s) { part[lane] = max(part[lane], part[lane + s]); }
            barrier();
            memoryBarrierShared();
        }
        mx = read_lane0(part[0]);
        float sm = 0.0;
        for (int i = lane; i < n2; i += 256) { sm += exp(a[rb + i] - mx); }
        const float total = sum_reduce(sm);
        const float inv = 1.0 / total;
        for (int i = lane; i < n2; i += 256) { o[rb + i] = exp(a[rb + i] - mx) * inv; }
    } else if (mode == 3) {
        const int h = int(gl_WorkGroupID.x);
        const int pb = h * n2;
        const int vb = (h / hpkv) * n;
        for (int d = lane; d < n; d += 256) {
            float acc = 0.0;
            for (int j = 0; j < n2; j++) { acc += a[pb + j] * b[j * n4 + vb + d]; }
            o[h * n + d] = acc;
        }
    } else if (mode == 4) {
        const int k = int(gl_GlobalInvocationID.x);
        if (k < n) { o[row0 + k] = b[n3 + k]; }
    }
}
)GLSL";

// ---------------------------------------------------------------------------
// Texture path (GL 3.3: no compute shader, no SSBO, no image load/store).
//
// The weights live in an RGBA32UI texture, one texel per four packed uints, so
// a texelFetch returns four weights' worth of bits at once. x lives in an R32F
// texture. Output is rendered into an R32F texture and read back into the
// device buffer through a pixel-pack buffer.
//
// One fragment per output row; the row index is gl_FragCoord.x. Everything the
// compute shader did with a shared-memory reduction, this does with a serial
// loop -- which is the point: the loop is memory-bound, not reduction-bound.
// ---------------------------------------------------------------------------

static const char * k_tex_vs = R"GLSL(
#version 330
layout(location = 0) in vec2 in_pos;
void main() { gl_Position = vec4(in_pos, 0.0, 1.0); }
)GLSL";

static const char * k_tex_gemv_fs = R"GLSL(
#version 330
precision highp float;
precision highp int;

uniform highp usampler2D wtex;   // packed weights, RGBA32UI [texw x rows]
uniform highp sampler2D  xtex;   // x vector, R32F [K x 1]
uniform int K;
uniform int mode;
uniform int ngrp;                // K / 32

out vec4 o;

float h2f(uint h) {
    uint s = (h >> 15) & 1u;
    uint e = (h >> 10) & 0x1Fu;
    uint m = h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) { return uintBitsToFloat(s << 31); }
        return (s == 1u ? -1.0 : 1.0) * (float(m) * 5.9604644775390625e-8);
    }
    if (e == 31u) { return uintBitsToFloat((s << 31) | 0x7F800000u | (m << 13)); }
    return uintBitsToFloat((s << 31) | ((e + 112u) << 23) | (m << 13));
}

uint byte_of(uint x, int i) { return (x >> (8*i)) & 0xFFu; }

// Byte j of a packed word using floating point only. The integer divide by a
// power of two is exact, so `v - hi*2^24` is the low 24 bits as an exact fp32
// and the bytes come out of floor/mod arithmetic. NVA3's GLSL 3.30 backend
// miscompiles the shift-and-mask form of this; this form has no shift and no
// mask in it at all.
float byte_f(uint v, int j) {
    const float inv256 = 1.0 / 256.0;
    uint hi = v / 16777216u;                    // bits 24..31
    float f = float(v - hi * 16777216u);        // bits 0..23, exact
    if (j == 0) { return f - 256.0 * floor(f * inv256); }
    f = floor(f * inv256);
    if (j == 1) { return f - 256.0 * floor(f * inv256); }
    f = floor(f * inv256);
    if (j == 2) { return f - 256.0 * floor(f * inv256); }
    return float(hi);
}

// Nibble (0..15) of a byte held as a float, again with no bit operations.
float nib_lo(float b) { return b - 16.0 * floor(b * (1.0 / 16.0)); }
float nib_hi(float b) { return floor(b * (1.0 / 16.0)); }

// Bit s of an integer held exactly as a float (so v < 2^24).
float bit_f(float v, int s) { return mod(floor(v / exp2(float(s))), 2.0); }

// The two 16-bit halves of a 32-bit word, each exact as a float.
float lo16_f(uint v) { return float(v - (v / 65536u) * 65536u); }
float hi16_f(uint v) { return float(v / 65536u); }

// Bit s (0..31) of a packed word.
float bit_w(uint v, int s) {
    if (s < 16) { return bit_f(lo16_f(v), s); }
    return bit_f(hi16_f(v), s - 16);
}

// Q4_K/Q5_K scale-and-min, in floating point like the rest of the extraction.
void scale_min_k4_f(int j, uint s0, uint s1, uint s2, out float sc, out float mn) {
    if (j < 4) {
        sc = mod(byte_f(s0, j), 64.0);
        mn = mod(byte_f(s1, j), 64.0);
    } else {
        int i = j - 4;
        float b0 = byte_f(s0, i), b1 = byte_f(s1, i), b2 = byte_f(s2, i);
        sc = mod(b2, 16.0) + 16.0 * mod(floor(b0 / 64.0), 4.0);
        mn = floor(b2 / 16.0) + 16.0 * mod(floor(b1 / 64.0), 4.0);
    }
}

// word i of row `row`; the texture is four words per texel.
uint word_at(int row, int i) {
    uvec4 v = texelFetch(wtex, ivec2(i >> 2, row), 0);
    int c = i & 3;
    if (c == 0) { return v.x; }
    if (c == 1) { return v.y; }
    if (c == 2) { return v.z; }
    return v.w;
}

float x_at(int k) { return texelFetch(xtex, ivec2(k, 0), 0).r; }

void main() {
    int n = int(gl_FragCoord.x);
    float acc = 0.0;

    // DIAGNOSTIC (NW_TEX_WORD): emit the first packed word of the row so the
    // upload/sample path can be checked independently of the arithmetic.
    if (mode == 99) { o = vec4(uintBitsToFloat(word_at(n, 0)), 0.0, 0.0, 1.0); return; }
    // DIAGNOSTIC (NW_TEX_FRAG): emit the fragment index so the viewport/mapping can
    // be checked independently of the texture contents.
    if (mode == 98) { o = vec4(float(n), float(word_at(n, 0)), 0.0, 1.0); return; }

    if (mode == 0) {
        for (int k = 0; k < K; k++)
            acc += uintBitsToFloat(word_at(n, k)) * x_at(k);
    } else if (mode == 1) {
        for (int g = 0; g < ngrp; g++) {
            int base = g*16;
            for (int k = 0; k < 32; k++) {
                uint u = word_at(n, base + (k >> 1));
                uint hb = ((k & 1) == 0) ? (u & 0xFFFFu) : (u >> 16);
                acc += h2f(hb) * x_at(g*32 + k);
            }
        }
    } else if (mode == 2) {
        for (int g = 0; g < ngrp; g++) {
            int base = g*5;
            float d = uintBitsToFloat(word_at(n, base));
            for (int k = 0; k < 32; k++) {
                int j = k % 16;
                uint qv = word_at(n, base + 1 + (j / 4));
                float bv = byte_f(qv, j % 4);
                float q = ((k < 16) ? nib_lo(bv) : nib_hi(bv)) - 8.0;
                acc += d * q * x_at(g*32 + k);
            }
        }
    } else if (mode == 3) {
        for (int g = 0; g < ngrp; g++) {
            int base = g*6;
            float d = uintBitsToFloat(word_at(n, base));
            uint qh = word_at(n, base + 1);
            for (int k = 0; k < 32; k++) {
                int j = k % 16;
                uint qv = word_at(n, base + 2 + (j / 4));
                float bv = byte_f(qv, j % 4);
                float q = (k < 16) ? nib_lo(bv) : nib_hi(bv);
                float bit = 16.0 * ((k < 16) ? bit_w(qh, j) : bit_w(qh, j + 16));
                acc += d * (q + bit - 16.0) * x_at(g*32 + k);
            }
        }
    } else if (mode == 4) {
        for (int g = 0; g < ngrp; g++) {
            int base = g*9;
            float d = uintBitsToFloat(word_at(n, base));
            for (int k = 0; k < 32; k++) {
                uint qv = word_at(n, base + 1 + (k / 4));
                float q = byte_f(qv, k % 4);
                if (q > 127.0) { q -= 256.0; }
                acc += d * q * x_at(g*32 + k);
            }
        }
    } else if (mode == 5 || mode == 6) {
        bool is5 = (mode == 6);
        int words = is5 ? 44 : 36;
        int qs_word = is5 ? 12 : 4;
        for (int gs = 0; gs < ngrp; gs++) {
            int sb = gs / 8;
            int g  = gs % 8;
            int base = sb*words;
            uint dm = word_at(n, base);
            float d  = h2f(uint(lo16_f(dm)));
            float mn = h2f(uint(hi16_f(dm)));
            float sc, m;
            scale_min_k4_f(g, word_at(n, base+1), word_at(n, base+2), word_at(n, base+3), sc, m);
            float d1 = d * sc;
            float m1 = mn * m;
            int hlf = g / 2;
            int sbit = 2*hlf + (g % 2);
            for (int k = 0; k < 32; k++) {
                int qsw = hlf*32 + k;
                uint qv = word_at(n, base + qs_word + (qsw / 4));
                float bv = byte_f(qv, qsw % 4);
                float q = ((g % 2) == 0) ? nib_lo(bv) : nib_hi(bv);
                if (is5) {
                    uint qhv = word_at(n, base + 4 + (k / 4));
                    float qb = byte_f(qhv, k % 4);
                    q += 16.0 * bit_f(qb, sbit);
                }
                acc += (d1 * q - m1) * x_at(gs*32 + k);
            }
        }
    } else if (mode == 7) {
        for (int gs = 0; gs < ngrp; gs++) {
            int sb = gs / 8;
            int base = sb*53;
            float d = uintBitsToFloat(word_at(n, base));
            for (int k = 0; k < 32; k++) {
                int e  = gs*32 + k;
                int el = e % 256;
                int h  = el / 128;
                int l  = el % 128;
                int q4 = l / 32;
                int m  = l % 32;
                int qlb = h*64 + (q4 % 2)*32 + m;
                int qhb = h*32 + m;
                int scb = h*8 + q4*2 + (m / 16);
                uint qlv = word_at(n, base + 5  + (qlb / 4));
                float qv = byte_f(qlv, qlb % 4);
                uint qhv = word_at(n, base + 37 + (qhb / 4));
                float qhbv = byte_f(qhv, qhb % 4);
                uint scv = word_at(n, base + 1  + (scb / 4));
                float scbv = byte_f(scv, scb % 4);
                if (scbv > 127.0) { scbv -= 256.0; }
                float nlo = (q4 < 2) ? nib_lo(qv) : nib_hi(qv);
                float twob = mod(floor(qhbv / exp2(float(2*q4))), 4.0);
                float q = nlo + 16.0 * twob - 32.0;
                acc += d * scbv * q * x_at(e);
            }
        }
    } else if (mode == 8) {
        for (int g = 0; g < ngrp; g++) {
            int base = g*6;
            float d = uintBitsToFloat(word_at(n, base));
            float m = uintBitsToFloat(word_at(n, base + 1));
            for (int k = 0; k < 32; k++) {
                int j = k % 16;
                uint qv = word_at(n, base + 2 + (j / 4));
                float bv = byte_f(qv, j % 4);
                float q = (k < 16) ? nib_lo(bv) : nib_hi(bv);
                acc += (d * q + m) * x_at(g*32 + k);
            }
        }
    } else if (mode == 9) {
        for (int g = 0; g < ngrp; g++) {
            int base = g*7;
            float d = uintBitsToFloat(word_at(n, base));
            float m = uintBitsToFloat(word_at(n, base + 1));
            uint qh = word_at(n, base + 2);
            for (int k = 0; k < 32; k++) {
                int j = k % 16;
                uint qv = word_at(n, base + 3 + (j / 4));
                float bv = byte_f(qv, j % 4);
                float q = (k < 16) ? nib_lo(bv) : nib_hi(bv);
                float bit = 16.0 * ((k < 16) ? bit_w(qh, j) : bit_w(qh, j + 16));
                acc += (d * (q + bit) + m) * x_at(g*32 + k);
            }
        }
    } else if (mode == 10) {
        // Q2_K, 21 uints per 256-element block (84 B, no pad): scales[16]@0,
        // qs[64]@16, fp16 d@80, fp16 mn@82.
        int nsb = ngrp >> 3;
        for (int gs = 0; gs < ngrp; gs++) {
            int sb = gs >> 3;
            int g  = gs & 7;
            int base = sb * 21;
            float d  = h2f(word_at(n, base + 20) & 0xFFFFu);
            float mn = h2f(word_at(n, base + 20) >> 16);
            int ni = g >> 2;
            int j  = g & 3;
            for (int k = 0; k < 32; k++) {
                int e = gs*32 + k;
                int half = (k >= 16) ? 1 : 0;
                int l  = k & 15;
                int si = ni*8 + j*2 + half;
                int sc = int((word_at(n, base + (si >> 2)) >> (8*(si & 3))) & 0xFFu);
                int qb_off = ni*32 + l + half*16;
                uint qv = word_at(n, base + 4 + (qb_off >> 2));
                int qb = int((qv >> (8*(qb_off & 3))) & 0xFFu);
                int q2 = (qb >> (2*j)) & 3;
                acc += (d * float(sc & 0xF) * float(q2) - mn * float(sc >> 4)) * x_at(e);
            }
        }
    } else if (mode == 11) {
        // Q3_K, 28 uints per 256-element block (110 B ggml block + 2 B pad),
        // same byte layout as the compute kernel: hm[16]@0, qs[64]@32,
        // sc12[12]@96, fp16 d@108.
        int nsb = ngrp >> 3;
        for (int gs = 0; gs < ngrp; gs++) {
            int sb = gs >> 3;
            int g  = gs & 7;
            int base = sb * 28;
            uint a0 = word_at(n, base + 24), a1 = word_at(n, base + 25), a2 = word_at(n, base + 26);
            uint tmp = a2;
            uint b0 = (a0 & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
            uint b1 = (a1 & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
            uint b2 = ((a0 >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
            uint b3 = ((a1 >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
            float d = h2f(word_at(n, base + 27) & 0xFFFFu);
            int ni = g >> 2;
            int j  = g & 3;
            for (int k = 0; k < 32; k++) {
                int e = gs*32 + k;
                int half = (k >= 16) ? 1 : 0;
                int l  = k & 15;
                int si = ni*8 + j*2 + half;
                uint scw = (si >= 12) ? b3 : (si >= 8) ? b2 : (si >= 4) ? b1 : b0;
                int sc = int((scw >> ((si & 3)*8)) & 0xFFu);
                if (sc > 127) { sc -= 256; }
                int qb_off = ni*32 + l + half*16;
                uint qv = word_at(n, base + 8 + (qb_off >> 2));
                int qb = int((qv >> (8*(qb_off & 3))) & 0xFFu);
                int q2 = (qb >> (2*j)) & 3;
                int hm_off = l + half*16;
                uint hmv = word_at(n, base + (hm_off >> 2));
                int hb = int((hmv >> (8*(hm_off & 3))) & 0xFFu);
                int hbit = ((hb & (1 << (j + ni*4))) != 0) ? 0 : 4;
                acc += d * float(sc - 32) * float(q2 - hbit) * x_at(e);
            }
        }
    }

    o = vec4(acc, 0.0, 0.0, 1.0);
}
)GLSL";

// LUT path. The dequantization is done on the host and the shader only fetches
// and accumulates -- no shifts, no masks, no bit extraction. Two modes:
//   10  wtex is [K x rows] of dequantized floats; acc += w[k] * x[k]
//   11  wtex is [K*16 x rows]; the activation is quantized to a nibble on the
//       host and atex holds it, so acc += lut[k*16 + a[k]]. This is the T-MAC
//       scheme from BitNet (microsoft/BitNet, include/bitnet-lut-kernels.h):
//       the multiply is replaced by a 16-entry table lookup.
static const char * k_tex_lut_fs = R"GLSL(
#version 330
precision highp float;
precision highp int;

uniform highp sampler2D  wtex;   // R32F
uniform highp sampler2D  xtex;   // R32F x[k]
uniform highp usampler2D atex;   // R32UI a[k], mode 11 only
uniform int K;
uniform int mode;

out vec4 o;

void main() {
    int n = int(gl_FragCoord.x);
    float acc = 0.0;
    if (mode == 10) {
        for (int k = 0; k < K; k++)
            acc += texelFetch(wtex, ivec2(k, n), 0).r * texelFetch(xtex, ivec2(k, 0), 0).r;
    } else {
        for (int k = 0; k < K; k++) {
            uint a = texelFetch(atex, ivec2(k, 0), 0).r;
            acc += texelFetch(wtex, ivec2(k*16 + int(a), n), 0).r;
        }
    }
    o = vec4(acc, 0.0, 0.0, 1.0);
}
)GLSL";

// One fragment reduces a whole vector into the 1x1 scalar texture:
//   mode 0 -> .z = 1/sqrt(mean(x^2) + eps)          (RMSNorm)
//   mode 1 -> .x = max(x)                           (softmax, pass 1)
//   mode 2 -> .y = sum(exp(x - maxv))               (softmax, pass 2)
static const char * k_tex_reduce_fs = R"GLSL(
#version 330
precision highp float;
uniform highp sampler2D xtex;
uniform int n;
uniform int mode;
uniform float eps;
uniform float maxv;
uniform int hd;          // head dimension for mode 4 (per-head QK RMSNorm)
out vec4 o;
void main() {
    if (mode == 0) {
        float ss = 0.0;
        for (int i = 0; i < n; i++) {
            float v = texelFetch(xtex, ivec2(i, 0), 0).r;
            ss += v * v;
        }
        o = vec4(0.0, 0.0, inversesqrt(ss / float(n) + eps), 1.0);
    } else if (mode == 1) {
        float mx = -3.402823466e38;
        for (int i = 0; i < n; i++) { mx = max(mx, texelFetch(xtex, ivec2(i, 0), 0).r); }
        o = vec4(mx, 0.0, 0.0, 1.0);
    } else if (mode == 3) {
        // streaming softmax: one pass keeps (max, sum(exp(x - max))) together,
        // so no second reduction and no host round-trip are needed.
        float m = -3.402823466e38;
        float s = 0.0;
        for (int i = 0; i < n; i++) {
            float v = texelFetch(xtex, ivec2(i, 0), 0).r;
            float nm = max(m, v);
            s = s * exp(m - nm) + exp(v - nm);
            m = nm;
        }
        o = vec4(m, s, 0.0, 1.0);
    } else if (mode == 4) {
        // One fragment per head: inverse RMS into .z, indexed by head id.
        int base = int(gl_FragCoord.x) * hd;
        float ss = 0.0;
        for (int i = 0; i < hd; i++) {
            float v = texelFetch(xtex, ivec2(base + i, 0), 0).r;
            ss += v * v;
        }
        o = vec4(0.0, 0.0, inversesqrt(ss / float(hd) + eps), 1.0);
    } else {
        float s = 0.0;
        for (int i = 0; i < n; i++) { s += exp(texelFetch(xtex, ivec2(i, 0), 0).r - maxv); }
        o = vec4(0.0, s, 0.0, 1.0);
    }
}
)GLSL";

// One fragment per element:
//   mode 0 -> y = x * w * rstd          (RMSNorm; rstd in scalar.z)
//   mode 1 -> y = exp(x - max) / sum    (softmax; max/sum in scalar.x/.y)
//   mode 2 -> y = x * sigmoid(x)        (SiLU)
static const char * k_tex_elem_fs = R"GLSL(
#version 330
precision highp float;
uniform highp sampler2D xtex;
uniform highp sampler2D wtex;
uniform highp sampler2D stex;   // 1x1: .x max, .y sum, .z rstd
uniform int n;
uniform int mode;
uniform float eps;
uniform int hd;          // head dimension for mode 7 (per-head QK RMSNorm)
out vec4 o;
void main() {
    int i = int(gl_FragCoord.x);
    float xv = texelFetch(xtex, ivec2(i, 0), 0).r;
    float r;
    if (mode == 0) {
        r = xv * texelFetch(wtex, ivec2(i, 0), 0).r * texelFetch(stex, ivec2(0, 0), 0).z;
    } else if (mode == 1) {
        vec4 s = texelFetch(stex, ivec2(0, 0), 0);
        r = exp(xv - s.x) / s.y;
    } else if (mode == 3) {      // add
        r = xv + texelFetch(wtex, ivec2(i, 0), 0).r;
    } else if (mode == 4) {      // mul
        r = xv * texelFetch(wtex, ivec2(i, 0), 0).r;
    } else if (mode == 5) {      // fused SiLU * multiply
        float g = xv / (1.0 + exp(-xv));
        r = g * texelFetch(wtex, ivec2(i, 0), 0).r;
    } else if (mode == 6) {      // MoE scaled accumulation
        r = texelFetch(wtex, ivec2(i, 0), 0).r + eps * xv;
    } else if (mode == 7) {
        // Per-head QK RMSNorm: shared head_dim weight, per-head inverse RMS.
        r = xv * texelFetch(wtex, ivec2(i % hd, 0), 0).r *
            texelFetch(stex, ivec2(i / hd, 0), 0).z;
    } else {
        r = xv / (1.0 + exp(-xv));
    }
    o = vec4(r, 0.0, 0.0, 1.0);
}
)GLSL";

static const char * k_tex_rope_fs = R"GLSL(
#version 330
precision highp float;
uniform highp sampler2D xtex;
uniform int n;        // total floats = n_heads * head_dim
uniform int head_dim;
uniform int pos;
uniform float base;
out vec4 o;
void main() {
    int j = int(gl_FragCoord.x);
    if (j >= n) { o = vec4(0.0, 0.0, 0.0, 1.0); return; }
    // `half` is a reserved word in GLSL ES/Mesa 3.30 -- NVA3 refuses to compile
    // the shader with it. Same name change as the compute kernel's host twin.
    int half_dim = head_dim / 2;
    int h = j / head_dim;
    int i = j - h * head_dim;
    int lo = h * head_dim + (i < half_dim ? i : i - half_dim);
    int hi = lo + half_dim;
    // Same formula and evaluation order as the compute kernel (k_mh_cs mode 0):
    // freq = 1/pow(base, 2i/hd), rotate (lo, hi).
    float freq = 1.0 / pow(base, float(2 * (lo - h * head_dim)) / float(head_dim));
    float ang = float(pos) * freq;
    float c = cos(ang), s = sin(ang);
    float x0 = texelFetch(xtex, ivec2(lo, 0), 0).r;
    float x1 = texelFetch(xtex, ivec2(hi, 0), 0).r;
    float r = (i < half_dim) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    o = vec4(r, 0.0, 0.0, 1.0);
}
)GLSL";

// --- texture-path attention -------------------------------------------------
// A KV cache is uploaded as a 2D R32F texture: width = kv_stride (one position's
// worth of every KV head, back to back), height = n_kv (positions). Row j of the
// texture therefore starts at float offset j*kv_stride, which is exactly the
// position-major layout the compute path uses.

// scores[h*n_kv + j] = scale * dot(q_h, K_{kv(h)}[j])   for every query head h
static const char * k_tex_scores_fs = R"GLSL(
#version 330
precision highp float;
uniform highp sampler2D qtex;   // 1 x (n_head*hd)
uniform highp sampler2D ktex;  // width kv_stride, height n_kv
uniform int total;             // n_head * n_kv fragments
uniform int n_kv;
uniform int hd;
uniform int hpkv;
uniform int kv_stride;
uniform float scale;
out vec4 o;
void main() {
    int idx = int(gl_FragCoord.x);
    if (idx >= total) { o = vec4(0.0, 0.0, 0.0, 1.0); return; }
    int h = idx / n_kv;
    int j = idx - h * n_kv;
    int kvh = h / hpkv;
    float acc = 0.0;
    for (int d = 0; d < hd; d++) {
        float qv = texelFetch(qtex, ivec2(h * hd + d, 0), 0).r;
        float kv = texelFetch(ktex, ivec2(kvh * hd + d, j), 0).r;
        acc += qv * kv;
    }
    o = vec4(acc * scale, 0.0, 0.0, 1.0);
}
)GLSL";

// softmax over each of `rows` rows of length n, in two passes:
//   mode 0  one fragment per row -> (max, sum) in an RG32F texture
//   mode 1  one fragment per element -> exp(x - max)/sum
static const char * k_tex_softmax_rows_fs = R"GLSL(
#version 330
precision highp float;
uniform highp sampler2D xtex;   // width n, height rows
uniform highp sampler2D stex;   // width rows, height 1, rg = (max, sum)
uniform int total;             // rows * n (mode 1)
uniform int rows;
uniform int n;
uniform int mode;
out vec4 o;
void main() {
    if (mode == 0) {
        int r = int(gl_FragCoord.x);
        if (r >= rows) { o = vec4(0.0, 0.0, 0.0, 1.0); return; }
        float mx = texelFetch(xtex, ivec2(0, r), 0).r;
        for (int j = 1; j < n; j++) { mx = max(mx, texelFetch(xtex, ivec2(j, r), 0).r); }
        float sm = 0.0;
        for (int j = 0; j < n; j++) { sm += exp(texelFetch(xtex, ivec2(j, r), 0).r - mx); }
        o = vec4(mx, sm, 0.0, 1.0);
    } else {
        int idx = int(gl_FragCoord.x);
        if (idx >= total) { o = vec4(0.0, 0.0, 0.0, 1.0); return; }
        int r = idx / n;
        int j = idx - r * n;
        vec2 st = texelFetch(stex, ivec2(r, 0), 0).rg;
        float v = texelFetch(xtex, ivec2(j, r), 0).r;
        o = vec4(exp(v - st.x) / st.y, 0.0, 0.0, 1.0);
    }
}
)GLSL";

// out[h*hd + d] = sum_j probs[h*n_kv + j] * V_{kv(h)}[j*hd + d]
static const char * k_tex_vsum_fs = R"GLSL(
#version 330
precision highp float;
uniform highp sampler2D ptex;   // 1 x (n_head*n_kv)
uniform highp sampler2D vtex;   // width kv_stride, height n_kv
uniform int total;             // n_head * hd fragments
uniform int n_kv;
uniform int hd;
uniform int hpkv;
uniform int kv_stride;
out vec4 o;
void main() {
    int idx = int(gl_FragCoord.x);
    if (idx >= total) { o = vec4(0.0, 0.0, 0.0, 1.0); return; }
    int h = idx / hd;
    int d = idx - h * hd;
    int kvh = h / hpkv;
    float acc = 0.0;
    for (int j = 0; j < n_kv; j++) {
        float pv = texelFetch(ptex, ivec2(h * n_kv + j, 0), 0).r;
        float vv = texelFetch(vtex, ivec2(kvh * hd + d, j), 0).r;
        acc += pv * vv;
    }
    o = vec4(acc, 0.0, 0.0, 1.0);
}
)GLSL";

// GGUF quant rows [r0, r1) -> shader uint layout, packed contiguously.
// See the shader's mode comments.
void repack_rows(Type t, const uint8_t * src, uint32_t * out, int K, int r0, int r1) {
    const int ngrp = K / 32;
    const size_t row_words = packed_row_words(t, K);
    for (int n = r0; n < r1; n++) {
        const uint8_t * row = src + size_t(n) * native_row_bytes(t, K);
        uint32_t * orow = out + size_t(n - r0) * row_words;
        switch (t) {
        case Type::F32:
            std::memcpy(orow, row, size_t(K) * 4);
            break;
        case Type::F16: {
            const uint16_t * h = reinterpret_cast<const uint16_t *>(row);
            for (int i = 0; i < K / 2; i++) {
                orow[i] = uint32_t(h[2*i]) | (uint32_t(h[2*i + 1]) << 16);
            }
            break;
        }
        case Type::Q4_0:
            for (int g = 0; g < ngrp; g++) {
                const uint8_t * b = row + size_t(g) * 18;
                const float d = fp16_to_fp32(le16(b));
                uint32_t db = 0;
                std::memcpy(&db, &d, 4);
                uint32_t * o = orow + size_t(g) * 5;
                o[0] = db;
                for (int j = 0; j < 4; j++) {
                    uint32_t w = 0;
                    for (int k = 0; k < 4; k++) { w |= uint32_t(b[2 + j*4 + k]) << (8*k); }
                    o[1 + j] = w;
                }
            }
            break;
        case Type::Q5_0:
            for (int g = 0; g < ngrp; g++) {
                const uint8_t * b = row + size_t(g) * 22;
                const float d = fp16_to_fp32(le16(b));
                uint32_t db = 0;
                std::memcpy(&db, &d, 4);
                uint32_t * o = orow + size_t(g) * 6;
                o[0] = db;
                o[1] = le32(b + 2);
                for (int j = 0; j < 4; j++) {
                    uint32_t w = 0;
                    for (int k = 0; k < 4; k++) { w |= uint32_t(b[6 + j*4 + k]) << (8*k); }
                    o[2 + j] = w;
                }
            }
            break;
        case Type::Q8_0:
            for (int g = 0; g < ngrp; g++) {
                const uint8_t * b = row + size_t(g) * 34;
                const float d = fp16_to_fp32(le16(b));
                uint32_t db = 0;
                std::memcpy(&db, &d, 4);
                uint32_t * o = orow + size_t(g) * 9;
                o[0] = db;
                for (int j = 0; j < 8; j++) {
                    uint32_t w = 0;
                    for (int k = 0; k < 4; k++) { w |= uint32_t(b[2 + j*4 + k]) << (8*k); }
                    o[1 + j] = w;
                }
            }
            break;
        case Type::Q4_1:
            for (int g = 0; g < ngrp; g++) {
                const uint8_t * b = row + size_t(g) * 20;
                const float d = fp16_to_fp32(le16(b));
                const float m = fp16_to_fp32(le16(b + 2));
                uint32_t db = 0, mb = 0;
                std::memcpy(&db, &d, 4);
                std::memcpy(&mb, &m, 4);
                uint32_t * o = orow + size_t(g) * 6;
                o[0] = db;
                o[1] = mb;
                for (int j = 0; j < 4; j++) {
                    uint32_t w = 0;
                    for (int k = 0; k < 4; k++) { w |= uint32_t(b[4 + j*4 + k]) << (8*k); }
                    o[2 + j] = w;
                }
            }
            break;
        case Type::Q5_1:
            for (int g = 0; g < ngrp; g++) {
                const uint8_t * b = row + size_t(g) * 24;
                const float d = fp16_to_fp32(le16(b));
                const float m = fp16_to_fp32(le16(b + 2));
                uint32_t db = 0, mb = 0;
                std::memcpy(&db, &d, 4);
                std::memcpy(&mb, &m, 4);
                uint32_t * o = orow + size_t(g) * 7;
                o[0] = db;
                o[1] = mb;
                o[2] = le32(b + 4);
                for (int j = 0; j < 4; j++) {
                    uint32_t w = 0;
                    for (int k = 0; k < 4; k++) { w |= uint32_t(b[8 + j*4 + k]) << (8*k); }
                    o[3 + j] = w;
                }
            }
            break;
        case Type::Q4_K:
            std::memcpy(orow, row, size_t(K / 256) * 144);
            break;
        case Type::Q5_K:
            std::memcpy(orow, row, size_t(K / 256) * 176);
            break;
        case Type::Q6_K:
            for (int s = 0; s < K / 256; s++) {
                const uint8_t * b = row + size_t(s) * 210;
                const float d = fp16_to_fp32(le16(b + 208));
                uint32_t db = 0;
                std::memcpy(&db, &d, 4);
                uint32_t * o = orow + size_t(s) * 53;
                o[0] = db;
                std::memcpy(o + 1,  b + 192, 16);   // scales
                std::memcpy(o + 5,  b + 0,   128);  // ql
                std::memcpy(o + 37, b + 128, 64);   // qh
            }
            break;
        case Type::Q2_K:
            // 21 uints/block (84B) == packed_row_words(Q2_K); raw block copy, like Q4_K/Q5_K
            std::memcpy(orow, row, size_t(K / 256) * 84);
            break;
        case Type::Q3_K: {
            // 28 uints/block (112B) == packed_row_words(Q3_K): the 110B ggml
            // block (hm@0, qs@32, sc12@96, fp16 d@108) plus 2 pad bytes.
            for (int s = 0; s < K / 256; s++) {
                const uint8_t * b = row + size_t(s) * 110;
                uint32_t * o = orow + size_t(s) * 28;
                std::memset(o, 0, 28 * sizeof(uint32_t));
                std::memcpy(o, b, 110);
            }
            break;
        }
        default:
            break;
        }
    }
}

struct GlDevice final : Device {
    GlLib gl;
    GLuint prog = 0;
    GLint loc_k = -1, loc_n = -1, loc_mode = -1, loc_ngrp = -1, loc_row0 = -1, loc_wrow0 = -1;
    GLint loc_accum = -1;
    GLint loc_rows = -1, loc_rpw = -1;
    int gemv_rpw_ = 1;   // NW_GEMV_RPW diagnostic: 4/8 measured slower on Turing+Pascal
    int   max_cg_ = 0;            // GL_MAX_COMPUTE_WORK_GROUP_COUNT[0]
    GLuint row_prog = 0;
    GLint rloc_n = -1, rloc_mode = -1, rloc_eps = -1, rloc_qk_hd = -1;
    GLuint attn_prog = 0;
    GLint aloc_head_dim = -1, aloc_n_kv = -1, aloc_mode = -1, aloc_j0 = -1, aloc_scale = -1;
    GLuint mh_prog = 0;
    GLint mloc_mode = -1, mloc_n = -1, mloc_n2 = -1, mloc_n3 = -1, mloc_n4 = -1,
          mloc_row0 = -1, mloc_hpkv = -1, mloc_param = -1;

    // Which route this device takes. `Compute` is the verified SSBO path;
    // `Texture` is the GL 3.3 fallback for silicon with no compute shader --
    // the GT 335M class, where the card cannot run the shader path at all.
    enum class Path { Compute, Texture };
    Path path = Path::Compute;

    // --- texture-path state ---
    GLuint vao_ = 0, vbo_ = 0, fbo_ = 0;
    GLuint prog_gemv = 0, prog_reduce = 0, prog_elem = 0;
    GLuint fs_gemv_ = 0;
    GLint tloc_k = -1, tloc_mode = -1, tloc_ngrp = -1;
    GLint t_rloc_n = -1, t_rloc_rmode = -1, t_rloc_eps = -1, t_rloc_hd = -1;
    GLint eloc_n = -1, eloc_emode = -1, eloc_eps = -1, eloc_hd = -1;
    GLuint tex_w_ = 0;   int tex_w_w_ = 0, tex_w_h_ = 0;    // RGBA32UI weights
    GLuint tex_x_ = 0;   int tex_x_w_ = 0, tex_x_h_ = 0;    // R32F x vector
    GLuint tex_wf_ = 0;  int tex_wf_w_ = 0, tex_wf_h_ = 0;  // R32F rmsnorm weight
    GLuint tex_out_ = 0; int tex_out_w_ = 0, tex_out_h_ = 0; // R32F output row
    GLuint tex_scalar_ = 0; int tex_scalar_w_ = 0, tex_scalar_h_ = 0;  // RGBA32F 1x1
    GLuint tex_qk_rstd_ = 0; int tex_qk_rstd_w_ = 0, tex_qk_rstd_h_ = 0; // RGBA32F, one inverse-RMS per head
    GLint max_tex_ = 0;

    // LUT path (NW_GL_LUT=deq|lut). Mode 10 dequantizes the weights on the host
    // into an R32F texture; mode 11 goes further and replaces the multiply with
    // a 16-entry activation-indexed table, BitNet's T-MAC scheme. Neither shader
    // contains a shift or a mask, which is the point: it isolates whether the
    // quant kernels' bit extraction is what the GT 335M driver miscompiles.
    int lut_mode_ = 0;               // 0 off, 10 deq, 11 lut
    // The texture kernel has no accumulate mode. gemv_acc computes into this
    // persistent scratch and adds into y. One buffer for the device lifetime --
    // a fresh one per token is the GL-object leak the scratch hoisting fixed.
    std::unique_ptr<DeviceBuffer> acc_tmp_;
    GLuint prog_lut_ = 0;
    GLint lloc_k_ = -1, lloc_mode_ = -1;
    GLuint prog_rope = 0;
    GLint rploc_n = -1, rploc_hd = -1, rploc_pos = -1, rploc_base = -1;
    GLuint prog_scores = 0;
    GLint sc_loc_total = -1, sc_loc_nkv = -1, sc_loc_hd = -1, sc_loc_hpkv = -1,
          sc_loc_kvs = -1, sc_loc_scale = -1;
    GLuint prog_smrows = 0;
    GLint sm_loc_total = -1, sm_loc_rows = -1, sm_loc_n = -1, sm_loc_mode = -1;
    GLuint prog_vsum = 0;
    GLint vs_loc_total = -1, vs_loc_nkv = -1, vs_loc_hd = -1, vs_loc_hpkv = -1,
          vs_loc_kvs = -1;
    GLuint tex_kv_ = 0;   int tex_kv_w_ = 0, tex_kv_h_ = 0;      // R32F, width kv_stride
    GLuint tex_stats_ = 0; int tex_stats_w_ = 0, tex_stats_h_ = 0;  // RG32F, width rows
    GLuint tex_lut_ = 0;  int tex_lut_w_ = 0, tex_lut_h_ = 0;   // R32F
    GLuint tex_a_ = 0;    int tex_a_w_ = 0, tex_a_h_ = 0;       // R32UI
    float lut_scale_ = 1.0f;         // activation scale used for the last LUT

    bool init(std::string & err) {
        // Version ladder: the compute path needs GL 4.3, the texture path 3.3.
        static const int kVer[3][2] = { {4,6}, {4,3}, {3,3} };
        const char * forced = getenv("NW_GL_FORCE");
        const bool force_tex = forced && std::strcmp(forced, "texture") == 0;
        const bool force_cs  = forced && std::strcmp(forced, "compute") == 0;

        // LUT experiment: NW_GL_LUT=deq (host dequantizes) or =lut (T-MAC).
        if (const char * lm = getenv("NW_GL_LUT")) {
            if (std::strcmp(lm, "deq") == 0) { lut_mode_ = 10; }
            else if (std::strcmp(lm, "lut") == 0) { lut_mode_ = 11; }
        }

        // Ask for the best a real GPU will grant first, then the best anything
        // will grant. A hybrid host's default display belongs to the integrated
        // GPU, so the hardware pass is what makes a sub-4.3 discrete card
        // reachable at all. A plain 4.6 host behaves exactly as before.
        std::string last;
        int gmaj = 0, gmin = 0;
        bool ok = false;
        for (int pass = 0; pass < 2 && !ok; ++pass) {
            const bool software_ok = (pass == 1);
            for (int i = 0; i < 3; ++i) {
                if (force_tex && kVer[i][0] != 3) { continue; }
                if (force_cs  && kVer[i][0] == 3) { continue; }
                std::string e;
                if (gl.load(e, kVer[i][0], kVer[i][1], software_ok)) {
                    gl.glGetIntegerv(GL_MAJOR_VERSION, &gmaj);
                    gl.glGetIntegerv(GL_MINOR_VERSION, &gmin);
                    ok = true;
                    break;
                }
                gl.unload();
                last = e;
            }
        }
        if (!ok) { err = "no GL context (" + last + ")"; return false; }
        if (force_cs && !(gmaj > 4 || (gmaj == 4 && gmin >= 3))) {
            err = "NW_GL_FORCE=compute but no GL 4.3+ context (" + last + ")";
            return false;
        }

        const bool have_cs = (gmaj > 4 || (gmaj == 4 && gmin >= 3));
        // Mesa's nouveau driver miscompiles the legacy-quant compute kernels
        // (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0) on Kepler: generation produces garbage
        // while F32/F16 and the K-quants are fine. The texture path is correct
        // on the same card, so prefer it for nouveau NVIDIA renderers. This is
        // a capability guard, not a speed decision; NW_GL_FORCE=compute still
        // overrides it for diagnosis.
        bool mesa_nvidia = false;
        if (!force_cs && gl.glGetString) {
            const char * vend = gl.glGetString(0x1F00);  // GL_VENDOR
            const char * rend = gl.glGetString(0x1F01);  // GL_RENDERER
            if (vend && rend && std::strstr(vend, "Mesa") && rend[0] == 'N' && rend[1] == 'V') {
                mesa_nvidia = true;
            }
        }
        if (have_cs && !force_tex && !mesa_nvidia) {
            if (init_compute(err)) { path = Path::Compute; return true; }
            last = err;
            gl.unload();
        }
        // Texture path: the only route on silicon without compute shaders, and
        // the fallback when a 4.3+ context cannot build the compute shaders.
        // Ask for a hardware 3.3 context first: the default display on a
        // hybrid or headless box is often llvmpipe, and allowing software
        // here would silently replace the hardware context the ladder just
        // proved with a CPU rasteriser. Only fall back to software when no
        // hardware device grants 3.3 at all.
        if (!gl.load(err, 3, 3, false)) {
            const std::string hard = err;
            if (!gl.load(err, 3, 3, true)) {
                err = "no GL 3.3 context (hardware: " + hard + "; software: " + err + ")";
                gl.unload();
                return false;
            }
        }
        if (!init_texture(err)) { gl.unload(); return false; }
        path = Path::Texture;
        return true;
    }

    // ------------------------------------------------------------------
    // compute path (unchanged behaviour)
    // ------------------------------------------------------------------
    bool init_compute(std::string & err) {
        if (!gl.load_compute_symbols()) { err = "missing GL 4.3+ entry points"; return false; }
        if (const char * e = std::getenv("NW_GEMV_RPW")) { gemv_rpw_ = std::atoi(e); }
        GLuint cs = gl.glCreateShader(GL_COMPUTE_SHADER);
        gl.glShaderSource(cs, 1, &k_gemv_cs, nullptr);
        gl.glCompileShader(cs);
        GLint ok = 0;
        gl.glGetShaderiv(cs, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[4096];
            gl.glGetShaderInfoLog(cs, sizeof(log), nullptr, log);
            err = std::string("compute shader compile failed:\n") + log;
            return false;
        }
        prog = gl.glCreateProgram();
        gl.glAttachShader(prog, cs);
        gl.glDeleteShader(cs);
        gl.glLinkProgram(prog);
        gl.glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[4096];
            gl.glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
            err = std::string("program link failed:\n") + log;
            return false;
        }
        loc_k    = gl.glGetUniformLocation(prog, "K");
        loc_n    = gl.glGetUniformLocation(prog, "N");
        loc_mode = gl.glGetUniformLocation(prog, "mode");
        loc_ngrp = gl.glGetUniformLocation(prog, "ngrp");
        loc_row0 = gl.glGetUniformLocation(prog, "row0");
        loc_wrow0 = gl.glGetUniformLocation(prog, "wrow0");
        loc_accum = gl.glGetUniformLocation(prog, "accum");
        loc_rows  = gl.glGetUniformLocation(prog, "rows");
        loc_rpw   = gl.glGetUniformLocation(prog, "rows_per_wg");
        if (gl.glGetIntegeri_v) {
            gl.glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT, 0, &max_cg_);
        }

        // rowwise op program
        cs = gl.glCreateShader(GL_COMPUTE_SHADER);
        gl.glShaderSource(cs, 1, &k_row_cs, nullptr);
        gl.glCompileShader(cs);
        gl.glGetShaderiv(cs, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[4096];
            gl.glGetShaderInfoLog(cs, sizeof(log), nullptr, log);
            err = std::string("row shader compile failed:\n") + log;
            return false;
        }
        row_prog = gl.glCreateProgram();
        gl.glAttachShader(row_prog, cs);
        gl.glDeleteShader(cs);
        gl.glLinkProgram(row_prog);
        gl.glGetProgramiv(row_prog, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[4096];
            gl.glGetProgramInfoLog(row_prog, sizeof(log), nullptr, log);
            err = std::string("row program link failed:\n") + log;
            return false;
        }
        rloc_n    = gl.glGetUniformLocation(row_prog, "n");
        rloc_mode = gl.glGetUniformLocation(row_prog, "mode");
        rloc_eps  = gl.glGetUniformLocation(row_prog, "eps");
        rloc_qk_hd = gl.glGetUniformLocation(row_prog, "qk_hd");

        // attention program (float KV cache)
        cs = gl.glCreateShader(GL_COMPUTE_SHADER);
        gl.glShaderSource(cs, 1, &k_attn_cs, nullptr);
        gl.glCompileShader(cs);
        gl.glGetShaderiv(cs, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[4096];
            gl.glGetShaderInfoLog(cs, sizeof(log), nullptr, log);
            err = std::string("attention shader compile failed:\n") + log;
            return false;
        }
        attn_prog = gl.glCreateProgram();
        gl.glAttachShader(attn_prog, cs);
        gl.glDeleteShader(cs);
        gl.glLinkProgram(attn_prog);
        gl.glGetProgramiv(attn_prog, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[4096];
            gl.glGetProgramInfoLog(attn_prog, sizeof(log), nullptr, log);
            err = std::string("attention program link failed:\n") + log;
            return false;
        }
        aloc_head_dim = gl.glGetUniformLocation(attn_prog, "head_dim");
        aloc_n_kv     = gl.glGetUniformLocation(attn_prog, "n_kv");
        aloc_mode     = gl.glGetUniformLocation(attn_prog, "mode");
        aloc_j0       = gl.glGetUniformLocation(attn_prog, "j0");
        aloc_scale    = gl.glGetUniformLocation(attn_prog, "scale");

        // multi-head attention program (device-resident KV cache)
        cs = gl.glCreateShader(GL_COMPUTE_SHADER);
        gl.glShaderSource(cs, 1, &k_mh_cs, nullptr);
        gl.glCompileShader(cs);
        gl.glGetShaderiv(cs, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[4096];
            gl.glGetShaderInfoLog(cs, sizeof(log), nullptr, log);
            err = std::string("multi-head shader compile failed:\n") + log;
            return false;
        }
        mh_prog = gl.glCreateProgram();
        gl.glAttachShader(mh_prog, cs);
        gl.glDeleteShader(cs);
        gl.glLinkProgram(mh_prog);
        gl.glGetProgramiv(mh_prog, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[4096];
            gl.glGetProgramInfoLog(mh_prog, sizeof(log), nullptr, log);
            err = std::string("multi-head program link failed:\n") + log;
            return false;
        }
        mloc_mode  = gl.glGetUniformLocation(mh_prog, "mode");
        mloc_n     = gl.glGetUniformLocation(mh_prog, "n");
        mloc_n2    = gl.glGetUniformLocation(mh_prog, "n2");
        mloc_n3    = gl.glGetUniformLocation(mh_prog, "n3");
        mloc_n4    = gl.glGetUniformLocation(mh_prog, "n4");
        mloc_row0  = gl.glGetUniformLocation(mh_prog, "row0");
        mloc_hpkv  = gl.glGetUniformLocation(mh_prog, "hpkv");
        mloc_param = gl.glGetUniformLocation(mh_prog, "param");
        return true;
    }

    // ------------------------------------------------------------------
    // texture path
    // ------------------------------------------------------------------
    bool init_texture(std::string & err) {
        if (!gl.load_texture_symbols()) { err = "missing GL 3.3 texture entry points"; return false; }
        gl.glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_tex_);
        if (max_tex_ < 16) { err = "GL_MAX_TEXTURE_SIZE is implausibly small"; return false; }

        gl.glGenVertexArrays(1, &vao_);
        gl.glBindVertexArray(vao_);
        gl.glGenBuffers(1, &vbo_);
        gl.glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        const GLfloat tri[6] = { -1.0f, -1.0f, 3.0f, -1.0f, -1.0f, 3.0f };
        gl.glBufferData(GL_ARRAY_BUFFER, sizeof(tri), tri, GL_STATIC_DRAW);
        gl.glEnableVertexAttribArray(0);
        gl.glVertexAttribPointer(0, 2, GL_FLOAT, 0, 0, nullptr);

        prog_gemv = make_prog(k_tex_vs, k_tex_gemv_fs, err, &fs_gemv_);
        if (!prog_gemv) { return false; }
        tloc_k    = gl.glGetUniformLocation(prog_gemv, "K");
        tloc_mode = gl.glGetUniformLocation(prog_gemv, "mode");
        tloc_ngrp = gl.glGetUniformLocation(prog_gemv, "ngrp");
        gl.glUseProgram(prog_gemv);
        gl.glUniform1i(gl.glGetUniformLocation(prog_gemv, "wtex"), 0);
        gl.glUniform1i(gl.glGetUniformLocation(prog_gemv, "xtex"), 1);

        prog_reduce = make_prog(k_tex_vs, k_tex_reduce_fs, err);
        if (!prog_reduce) { return false; }
        t_rloc_n     = gl.glGetUniformLocation(prog_reduce, "n");
        t_rloc_rmode = gl.glGetUniformLocation(prog_reduce, "mode");
        t_rloc_eps   = gl.glGetUniformLocation(prog_reduce, "eps");
        t_rloc_hd    = gl.glGetUniformLocation(prog_reduce, "hd");
        gl.glUseProgram(prog_reduce);
        gl.glUniform1i(gl.glGetUniformLocation(prog_reduce, "xtex"), 0);

        prog_elem = make_prog(k_tex_vs, k_tex_elem_fs, err);
        if (!prog_elem) { return false; }
        eloc_n     = gl.glGetUniformLocation(prog_elem, "n");
        eloc_emode = gl.glGetUniformLocation(prog_elem, "mode");
        eloc_eps   = gl.glGetUniformLocation(prog_elem, "eps");
        eloc_hd    = gl.glGetUniformLocation(prog_elem, "hd");
        gl.glUseProgram(prog_elem);
        gl.glUniform1i(gl.glGetUniformLocation(prog_elem, "xtex"), 0);
        gl.glUniform1i(gl.glGetUniformLocation(prog_elem, "wtex"), 1);
        gl.glUniform1i(gl.glGetUniformLocation(prog_elem, "stex"), 2);

        prog_lut_ = make_prog(k_tex_vs, k_tex_lut_fs, err);
        if (!prog_lut_) { return false; }
        lloc_k_    = gl.glGetUniformLocation(prog_lut_, "K");
        lloc_mode_ = gl.glGetUniformLocation(prog_lut_, "mode");
        gl.glUseProgram(prog_lut_);
        gl.glUniform1i(gl.glGetUniformLocation(prog_lut_, "wtex"), 0);
        gl.glUniform1i(gl.glGetUniformLocation(prog_lut_, "xtex"), 1);
        gl.glUniform1i(gl.glGetUniformLocation(prog_lut_, "atex"), 2);

        prog_rope = make_prog(k_tex_vs, k_tex_rope_fs, err);
        if (!prog_rope) { return false; }
        rploc_n    = gl.glGetUniformLocation(prog_rope, "n");
        rploc_hd   = gl.glGetUniformLocation(prog_rope, "head_dim");
        rploc_pos  = gl.glGetUniformLocation(prog_rope, "pos");
        rploc_base = gl.glGetUniformLocation(prog_rope, "base");
        gl.glUseProgram(prog_rope);
        gl.glUniform1i(gl.glGetUniformLocation(prog_rope, "xtex"), 0);

        prog_scores = make_prog(k_tex_vs, k_tex_scores_fs, err);
        if (!prog_scores) { return false; }
        sc_loc_total = gl.glGetUniformLocation(prog_scores, "total");
        sc_loc_nkv   = gl.glGetUniformLocation(prog_scores, "n_kv");
        sc_loc_hd    = gl.glGetUniformLocation(prog_scores, "hd");
        sc_loc_hpkv  = gl.glGetUniformLocation(prog_scores, "hpkv");
        sc_loc_kvs   = gl.glGetUniformLocation(prog_scores, "kv_stride");
        sc_loc_scale = gl.glGetUniformLocation(prog_scores, "scale");
        gl.glUseProgram(prog_scores);
        gl.glUniform1i(gl.glGetUniformLocation(prog_scores, "qtex"), 0);
        gl.glUniform1i(gl.glGetUniformLocation(prog_scores, "ktex"), 1);

        prog_smrows = make_prog(k_tex_vs, k_tex_softmax_rows_fs, err);
        if (!prog_smrows) { return false; }
        sm_loc_total = gl.glGetUniformLocation(prog_smrows, "total");
        sm_loc_rows  = gl.glGetUniformLocation(prog_smrows, "rows");
        sm_loc_n     = gl.glGetUniformLocation(prog_smrows, "n");
        sm_loc_mode  = gl.glGetUniformLocation(prog_smrows, "mode");
        gl.glUseProgram(prog_smrows);
        gl.glUniform1i(gl.glGetUniformLocation(prog_smrows, "xtex"), 0);
        gl.glUniform1i(gl.glGetUniformLocation(prog_smrows, "stex"), 1);

        prog_vsum = make_prog(k_tex_vs, k_tex_vsum_fs, err);
        if (!prog_vsum) { return false; }
        vs_loc_total = gl.glGetUniformLocation(prog_vsum, "total");
        vs_loc_nkv   = gl.glGetUniformLocation(prog_vsum, "n_kv");
        vs_loc_hd    = gl.glGetUniformLocation(prog_vsum, "hd");
        vs_loc_hpkv  = gl.glGetUniformLocation(prog_vsum, "hpkv");
        vs_loc_kvs   = gl.glGetUniformLocation(prog_vsum, "kv_stride");
        gl.glUseProgram(prog_vsum);
        gl.glUniform1i(gl.glGetUniformLocation(prog_vsum, "ptex"), 0);
        gl.glUniform1i(gl.glGetUniformLocation(prog_vsum, "vtex"), 1);
        gl.glUseProgram(0);

        gl.glGenFramebuffers(1, &fbo_);
        if (gl.glGetError) { GLenum e = gl.glGetError(); if (e) { fprintf(stderr, "[nw] after GenFramebuffers GL 0x%X\n", e); } }
        if (!fbo_) { err = "glGenFramebuffers failed"; return false; }
        if (!ensure_tex(tex_scalar_, tex_scalar_w_, tex_scalar_h_, 1, 1,
                        GL_RGBA32F, GL_RGBA, GL_FLOAT, err)) { return false; }
        if (gl.glGetError) { GLenum e = gl.glGetError(); if (e) { fprintf(stderr, "[nw] end init_texture GL 0x%X\n", e); } }
        return true;
    }

    GLuint make_prog(const char * vs, const char * fs, std::string & err, GLuint * fs_out = nullptr) {
        GLuint v = gl.glCreateShader(GL_VERTEX_SHADER);
        gl.glShaderSource(v, 1, &vs, nullptr);
        gl.glCompileShader(v);
        GLint ok = 0;
        gl.glGetShaderiv(v, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[4096];
            gl.glGetShaderInfoLog(v, sizeof(log), nullptr, log);
            err = std::string("vertex shader compile failed:\n") + log;
            return 0;
        }
        GLuint f = gl.glCreateShader(GL_FRAGMENT_SHADER);
        gl.glShaderSource(f, 1, &fs, nullptr);
        gl.glCompileShader(f);
        gl.glGetShaderiv(f, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[4096];
            gl.glGetShaderInfoLog(f, sizeof(log), nullptr, log);
            err = std::string("fragment shader compile failed:\n") + log;
            return 0;
        }
        GLuint p = gl.glCreateProgram();
        gl.glAttachShader(p, v);
        gl.glAttachShader(p, f);
        gl.glDeleteShader(v);
        if (fs_out) { *fs_out = f; } else { gl.glDeleteShader(f); }
        gl.glLinkProgram(p);
        gl.glGetProgramiv(p, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[4096];
            gl.glGetProgramInfoLog(p, sizeof(log), nullptr, log);
            err = std::string("program link failed:\n") + log;
            return 0;
        }
        if (fs_out) { *fs_out = f; }
        return p;
    }

    // Allocate a texture at least w x h, reusing it when it already fits.
    bool ensure_tex(GLuint & tex, int & tw, int & th, int w, int h,
                    GLenum internal, GLenum fmt, GLenum type, std::string & err) {
        if (tex && tw >= w && th >= h) { return true; }
        if (tex) { gl.glDeleteTextures(1, &tex); tex = 0; }
        GLuint t = 0;
        gl.glGenTextures(1, &t);
        if (!t) { err = "glGenTextures failed"; return false; }
        gl.glBindTexture(GL_TEXTURE_2D, t);
        gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        gl.glTexImage2D(GL_TEXTURE_2D, 0, internal, w, h, 0, fmt, type, nullptr);
        if (gl.glGetError) {
            const GLenum e = gl.glGetError();
            if (e != 0) {
                gl.glDeleteTextures(1, &t);
                err = "texture allocation failed (" + std::to_string(w) + "x" +
                      std::to_string(h) + ") GL 0x" + std::to_string(e);
                return false;
            }
        }
        tex = t; tw = w; th = h;
        return true;
    }

    // Copy a float device buffer into a 1-D R32F texture through a PBO.
    bool upload_f32(GLuint & tex, int & tw, int & th, const DeviceBuffer & b, int n,
                    std::string & err) {
        // Same stale-error guard: only this upload's errors should fail it.
        for (int i = 0; i < 64; i++) { if (gl.glGetError() == 0) break; }
        if (!ensure_tex(tex, tw, th, n, 1, GL_R32F, GL_RED, GL_FLOAT, err)) { return false; }
        gl.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, b.bo);
        gl.glBindTexture(GL_TEXTURE_2D, tex);
        gl.glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, n, 1, 0, GL_RED, GL_FLOAT, nullptr);
        gl.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
        if (gl.glGetError) { GLenum e = gl.glGetError(); if (e != 0) { err = "float texture upload GL 0x" + std::to_string(e); return false; } }
        return true;
    }

    // Upload `n` floats from the START of a buffer into a w x h R32F texture.
    // Row j of the texture is then float range [j*w, j*w+w) of the buffer.
    bool upload_f32_2d(GLuint & tex, int & tw, int & th, const DeviceBuffer & b,
                       int w, int h, std::string & err) {
        if (!ensure_tex(tex, tw, th, w, h, GL_R32F, GL_RED, GL_FLOAT, err)) { return false; }
        gl.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, b.bo);
        gl.glBindTexture(GL_TEXTURE_2D, tex);
        gl.glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, w, h, 0, GL_RED, GL_FLOAT, nullptr);
        gl.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
        if (gl.glGetError) { GLenum e = gl.glGetError(); if (e != 0) { err = "2d texture upload GL 0x" + std::to_string(e); return false; } }
        return true;
    }

    // Draw the fullscreen triangle over a rows x 1 viewport into out_tex.
    void draw_rows(GLuint out_tex, int rows) {
        gl.glBindVertexArray(vao_);
        gl.glBindFramebuffer(GL_FRAMEBUFFER, fbo_);
        gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, out_tex, 0);
        gl.glViewport(0, 0, rows, 1);
        gl.glDisable(GL_BLEND);
        gl.glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        gl.glClear(GL_COLOR_BUFFER_BIT);
        gl.glDrawArrays(GL_TRIANGLES, 0, 3);
    }

    // Copy rows floats out of the bound framebuffer into y, at row offset row0.
    void readback(const DeviceBuffer & y, int rows, int row0) {
        gl.glBindFramebuffer(GL_FRAMEBUFFER, fbo_);
        gl.glBindBuffer(GL_PIXEL_PACK_BUFFER, y.bo);
        gl.glReadPixels(0, 0, rows, 1, GL_RED, GL_FLOAT,
                        reinterpret_cast<void *>(size_t(row0) * 4));
        gl.glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    }

    // Packed words per row in the texture: four words per texel, rounded up.
    size_t tex_stride(const WeightMatrix & w) const {
        return ((w.row_words + 3) / 4) * 4;
    }

    bool tex_set_resident(const WeightMatrix & w, int r0, int r1, std::string & err) {
            if (r1 <= r0) { w.resident_rows = 0; return true; }
            // Drain any error left by earlier calls so the check below reflects
            // only this upload. A stale GL error used to misreport a successful
            // upload as "weight texture upload failed".
            for (int i = 0; i < 64; i++) { if (gl.glGetError() == 0) break; }
            if (w.use_deq) {
                // Host-dequantized weights: R32F dequant texture the gemv_deq path reads.
                if (!tex_set_deq(w, r0, r1, err)) return false;
                w.resident_row0 = r0;
                w.resident_rows = int(r1 - r0);
                return true;
            }
        const size_t rows = size_t(r1 - r0);
        const size_t texw = (w.row_words + 3) / 4;
        const size_t stride = texw * 4;
        if (texw > size_t(max_tex_) || rows > size_t(max_tex_)) {
            err = "weight texture " + std::to_string(texw) + "x" + std::to_string(rows) +
                  " exceeds GL_MAX_TEXTURE_SIZE " + std::to_string(max_tex_);
            return false;
        }
        const uint32_t * src = nullptr;
        std::vector<uint32_t> tmp;
        if (!w.host_packed.empty()) {
            src = w.host_packed.data() + size_t(r0) * stride;
        } else {
            tmp.assign(stride * rows, 0);
            std::vector<uint32_t> one(w.row_words);
            for (int n = r0; n < r1; n++) {
                repack_rows(w.type, w.native, one.data(), w.K, n, n + 1);
                std::memcpy(tmp.data() + size_t(n - r0) * stride, one.data(), w.row_words * 4);
            }
            src = tmp.data();
        }
        if (!ensure_tex(tex_w_, tex_w_w_, tex_w_h_, int(texw), int(rows),
                        GL_RGBA32UI, GL_RGBA_INTEGER, GL_UNSIGNED_INT, err)) { return false; }
        gl.glBindTexture(GL_TEXTURE_2D, tex_w_);
        gl.glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32UI, GLsizei(texw), GLsizei(rows), 0,
                        GL_RGBA_INTEGER, GL_UNSIGNED_INT, src);
        if (gl.glGetError() != 0) { err = "weight texture upload failed"; return false; }
        if (std::getenv("NW_TEX_DEBUG")) {
            printf("    [tex] %s K=%d row_words=%zu texw=%zu rows=%zu stride=%zu host_packed=%zu\n",
                   type_name(w.type), w.K, w.row_words, texw, rows, stride, w.host_packed.size());
            printf("    [tex] src[0..3] = %u %u %u %u\n", src[0], src[1], src[2], src[3]);
            // Read the texture back through the FBO to see what the GPU actually
            // stored, as opposed to what we handed it.
            uint32_t back[4] = {0, 0, 0, 0};
            gl.glBindFramebuffer(GL_FRAMEBUFFER, fbo_);
            gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex_w_, 0);
            gl.glReadPixels(0, 0, 1, 1, GL_RGBA_INTEGER, GL_UNSIGNED_INT, back);
            printf("    [tex] gpu[0..3] = %u %u %u %u  (err 0x%x)\n",
                   back[0], back[1], back[2], back[3],
                   gl.glGetError ? gl.glGetError() : 0);
            gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex_out_, 0);
        }
        w.resident_row0 = r0;
        w.resident_rows = int(rows);
        return true;
    }

    // Host-dequantized weights: [K x rows] R32F. No shift or mask is left in
    // the shader, so a wrong answer here cannot be a bit-extraction bug.
    bool tex_set_deq(const WeightMatrix & w, int r0, int r1, std::string & err) {
        const int rows = r1 - r0;
        if (rows <= 0) { return true; }
        if (w.K > max_tex_) {
            err = "dequantized texture width " + std::to_string(w.K) +
                  " exceeds GL_MAX_TEXTURE_SIZE " + std::to_string(max_tex_);
            return false;
        }
        const size_t rowbytes = native_row_bytes(w.type, w.K);
        std::vector<float> tmp(size_t(w.K) * size_t(rows));
        for (int n = r0; n < r1; n++) {
            const uint8_t * r = w.native + size_t(n) * rowbytes;
            float * orow = tmp.data() + size_t(n - r0) * w.K;
            for (int k = 0; k < w.K; k++) { orow[k] = dequant_element(r, k, w.type); }
        }
        if (!ensure_tex(tex_lut_, tex_lut_w_, tex_lut_h_, w.K, rows,
                        GL_R32F, GL_RED, GL_FLOAT, err)) { return false; }
        gl.glBindTexture(GL_TEXTURE_2D, tex_lut_);
        gl.glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, w.K, rows, 0, GL_RED, GL_FLOAT, tmp.data());
        if (gl.glGetError() != 0) { err = "dequantized weight upload failed"; return false; }
        return true;
    }

    void gemv_deq(const WeightMatrix & w, int row0, int rows,
                  const DeviceBuffer & x, DeviceBuffer & y, std::string & err) {
        if (!upload_f32(tex_x_, tex_x_w_, tex_x_h_, x, w.K, err)) { return; }
        if (!ensure_tex(tex_out_, tex_out_w_, tex_out_h_, rows, 1,
                        GL_R32F, GL_RED, GL_FLOAT, err)) { return; }
        gl.glActiveTexture(GL_TEXTURE0);
        gl.glBindTexture(GL_TEXTURE_2D, tex_lut_);
        gl.glActiveTexture(GL_TEXTURE0 + 1);
        gl.glBindTexture(GL_TEXTURE_2D, tex_x_);
        gl.glUseProgram(prog_lut_);
        gl.glUniform1i(lloc_k_, w.K);
        gl.glUniform1i(lloc_mode_, 10);
        draw_rows(tex_out_, rows);
        readback(y, rows, row0);
    }

    // T-MAC: the activation is quantized to a signed nibble on the host and the
    // weight row is expanded into a 16-entry table, so the dot product is a
    // fetch and an add. lut_scale_ is published for the caller's reference.
    void gemv_lut(const WeightMatrix & w, int row0, int rows,
                  const DeviceBuffer & x, DeviceBuffer & y, std::string & err) {
        const int K = w.K;
        if (K * 16 > max_tex_) {
            err = "LUT width " + std::to_string(K * 16) + " exceeds GL_MAX_TEXTURE_SIZE " +
                  std::to_string(max_tex_);
            return;
        }
        const size_t kn = size_t(K);
        std::vector<float> hx(kn);
        get(x, hx.data(), 0, kn * 4);
        float mx = 0.0f;
        for (int k = 0; k < K; k++) { const float a = hx[k] < 0 ? -hx[k] : hx[k]; if (a > mx) { mx = a; } }
        const float scale = (mx > 0.0f) ? (mx / 8.0f) : 1.0f;
        lut_scale_ = scale;

        std::vector<uint32_t> ha(kn);
        for (int k = 0; k < K; k++) {
            float v = hx[k] / scale;
            if (v > 7.0f) { v = 7.0f; } else if (v < -8.0f) { v = -8.0f; }
            const int a = int(v >= 0.0f ? v + 0.5f : v - 0.5f);
            ha[k] = uint32_t(a + 8);
        }

        const size_t rowbytes = native_row_bytes(w.type, w.K);
        std::vector<float> tmp(size_t(K) * 16 * size_t(rows));
        for (int n = 0; n < rows; n++) {
            const uint8_t * r = w.native + size_t(row0 + n) * rowbytes;
            float * orow = tmp.data() + size_t(n) * K * 16;
            for (int k = 0; k < K; k++) {
                const float wd = dequant_element(r, k, w.type);
                float * e = orow + size_t(k) * 16;
                for (int v = 0; v < 16; v++) { e[v] = wd * ((float(v) - 8.0f) * scale); }
            }
        }

        if (!ensure_tex(tex_lut_, tex_lut_w_, tex_lut_h_, K * 16, rows,
                        GL_R32F, GL_RED, GL_FLOAT, err)) { return; }
        gl.glBindTexture(GL_TEXTURE_2D, tex_lut_);
        gl.glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, K * 16, rows, 0, GL_RED, GL_FLOAT, tmp.data());
        if (gl.glGetError() != 0) { err = "LUT texture upload failed"; return; }

        if (!ensure_tex(tex_a_, tex_a_w_, tex_a_h_, K, 1,
                        GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, err)) { return; }
        gl.glBindTexture(GL_TEXTURE_2D, tex_a_);
        gl.glTexImage2D(GL_TEXTURE_2D, 0, GL_R32UI, K, 1, 0, GL_RED_INTEGER,
                        GL_UNSIGNED_INT, ha.data());
        if (gl.glGetError() != 0) { err = "activation texture upload failed"; return; }

        if (!ensure_tex(tex_out_, tex_out_w_, tex_out_h_, rows, 1,
                        GL_R32F, GL_RED, GL_FLOAT, err)) { return; }
        gl.glActiveTexture(GL_TEXTURE0);
        gl.glBindTexture(GL_TEXTURE_2D, tex_lut_);
        gl.glActiveTexture(GL_TEXTURE0 + 1);
        gl.glBindTexture(GL_TEXTURE_2D, tex_x_);
        gl.glActiveTexture(GL_TEXTURE0 + 2);
        gl.glBindTexture(GL_TEXTURE_2D, tex_a_);
        gl.glUseProgram(prog_lut_);
        gl.glUniform1i(lloc_k_, K);
        gl.glUniform1i(lloc_mode_, 11);
        draw_rows(tex_out_, rows);
        readback(y, rows, row0);
    }

    void gemv_texture(const WeightMatrix & w, int row0, int rows,
                      const DeviceBuffer & x, DeviceBuffer & y, std::string & err) {
        if (rows <= 0) { return; }

        // A resident set is one texture and a texture cannot be taller than
        // GL_MAX_TEXTURE_SIZE, so a matrix with more rows than that -- an
        // embedding over a 128000-row vocabulary, say -- used to be refused
        // outright. Tile it instead, re-uploading the resident window as we go.
        const int tile_rows = (max_tex_ > 0) ? max_tex_ : 8192;
        if (rows > tile_rows) {
            for (int r = 0; r < rows; r += tile_rows) {
                const int rn = std::min(tile_rows, rows - r);
                gemv_texture(w, row0 + r, rn, x, y, err);
            }
            return;
        }

        // The texture path has ONE resident weight texture, not one per matrix.
        // Forward::load() marks every weight resident, so without re-uploading
        // here each GEMV reads whatever matrix happened to be loaded last --
        // the dense q/k/v projections were all using the final weight. Upload
        // the exact window we are about to read; the GGUF bytes stay in w.native.
        if (!tex_set_resident(w, row0, row0 + rows, err)) return;
        // tex_set_resident also refreshes the LUT/dequant texture for the
        // experimental NW_GL_LUT modes -- they need the same per-GEMV refresh.
        if (w.use_deq) { gemv_deq(w, row0, rows, x, y, err); return; }
        if (lut_mode_ == 11) { gemv_lut(w, row0, rows, x, y, err); return; }
        if (w.resident_rows <= 0) { return; }
        if (!upload_f32(tex_x_, tex_x_w_, tex_x_h_, x, w.K, err)) { return; }
        if (!ensure_tex(tex_out_, tex_out_w_, tex_out_h_, rows, 1, GL_R32F, GL_RED, GL_FLOAT, err)) { return; }
        gl.glActiveTexture(GL_TEXTURE0);
        gl.glBindTexture(GL_TEXTURE_2D, tex_w_);
        gl.glActiveTexture(GL_TEXTURE0 + 1);
        gl.glBindTexture(GL_TEXTURE_2D, tex_x_);
        gl.glUseProgram(prog_gemv);
        gl.glUniform1i(tloc_k, w.K);
        const char * _dbgmode = std::getenv("NW_TEX_WORD");
        if (!_dbgmode) { _dbgmode = std::getenv("NW_TEX_FRAG"); }
        gl.glUniform1i(tloc_mode, _dbgmode ? (std::strcmp(_dbgmode, "frag") ? 99 : 98)
                                           : shader_mode(w.type));
        if (std::getenv("NW_TEX_DEBUG")) {
            printf("    [gemv] K=%d mode=%d loc(k=%d mode=%d ngrp=%d wtex?) max_tex=%d rows=%d row0=%d\n",
                   w.K, _dbgmode ? 99 : shader_mode(w.type), tloc_k, tloc_mode, tloc_ngrp,
                   max_tex_, rows, row0);
        }
        gl.glUniform1i(tloc_ngrp, w.K / 32);
        if (std::getenv("NW_FS_DUMP")) {
            GLint cur = 0; gl.glGetIntegerv(0x8B8D /*GL_CURRENT_PROGRAM*/, &cur);
            const char * fssrc = k_tex_gemv_fs;
            int deq = (std::strstr(fssrc, "word_at") != nullptr) + (std::strstr(fssrc, "h2f") != nullptr)
                    + (std::strstr(fssrc, "base + 20") != nullptr);
            int simple = (std::strstr(fssrc, "texelFetch(wtex, ivec2(k, n)") != nullptr)
                      + (std::strstr(fssrc, "texelFetch(wtex,k,n)") != nullptr);
            int m10 = 0;
            { const char * p = fssrc; while ((p = std::strstr(p, "mode == 10")) != nullptr) { m10++; p += 9; } }
            printf("  [fsdump] GL_CURRENT_PROGRAM=%d prog_gemv=%d %s  (bound-to-gemv=%d)\n",
                   cur, prog_gemv, cur == prog_gemv ? "GEVMV" : "NOT-GEMV", cur == prog_gemv);
            printf("  [fsdump] linked FS (k_tex_gemv_fs) dequant_markers=%d simple_dot_markers=%d mode==10_blocks=%d\n",
                   deq, simple, m10);
            // capture draw-time inputs: tex_w_ (packed RGBA32UI) and tex_x_ (R32F)
            {
                int tw_ = tex_w_w_, th_ = tex_w_h_;
                size_t nw_ = (size_t)tw_ * 4;  // RGBA32UI = 4 uint32 per pixel
                std::vector<uint32_t> twb(nw_ * (size_t)th_);
                gl.glBindFramebuffer(GL_FRAMEBUFFER, fbo_);
                gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex_w_, 0);
                gl.glReadPixels(0, 0, tw_, th_, GL_RGBA_INTEGER, GL_UNSIGNED_INT, twb.data());
                const char * tf = getenv("NW_FS_DUMP_FILE");
                if (tf) { std::string p = std::string(tf) + ".texw"; FILE * f = fopen(p.c_str(), "wb"); if (f) { fwrite(twb.data(), 4, twb.size(), f); fclose(f); } }
                int nx_ = tex_x_w_, nxh_ = tex_x_h_;
                std::vector<float> txb((size_t)nx_ * nxh_);
                gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex_x_, 0);
                gl.glReadPixels(0, 0, nx_, nxh_, GL_RED, GL_FLOAT, txb.data());
                if (tf) { std::string p = std::string(tf) + ".texx"; FILE * f = fopen(p.c_str(), "wb"); if (f) { fwrite(txb.data(), 4, txb.size(), f); fclose(f); } }
                printf("  [fsdump] tex_w_ %dx%d RGBA32UI first8 = %u %u %u %u | %u %u %u %u\n",
                       tw_, th_, twb[0],twb[1],twb[2],twb[3],twb[4],twb[5],twb[6],twb[7]);
                printf("  [fsdump] tex_x_ %dx%d R32F first8 = %.6g %.6g %.6g %.6g | %.6g %.6g %.6g %.6g\n",
                       nx_, nxh_, txb[0],txb[1],txb[2],txb[3],txb[4],txb[5],txb[6],txb[7]);
                gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex_out_, 0);
            }
            if (getenv("NW_FS_DUMP_FILE")) {
                FILE * f = fopen(getenv("NW_FS_DUMP_FILE"), "w");
                if (f) { fwrite(fssrc, 1, strlen(fssrc), f); fclose(f); }
                printf("  [fsdump] FS source -> %s\n", getenv("NW_FS_DUMP_FILE"));
            }
        }
        draw_rows(tex_out_, rows);
        readback(y, rows, row0);
    }

    // Rowwise ops through textures. rmsnorm and softmax need a 1x1 reduction
    // first; silu is a single elementwise pass.
    void row_op_texture(int mode, const DeviceBuffer & x, const DeviceBuffer & w,
                        DeviceBuffer & y, int n, float eps, std::string & err) {
        if (!upload_f32(tex_x_, tex_x_w_, tex_x_h_, x, n, err)) { return; }
        if (!ensure_tex(tex_out_, tex_out_w_, tex_out_h_, n, 1, GL_R32F, GL_RED, GL_FLOAT, err)) { return; }

        if (mode == 2) {                                   // SiLU
            gl.glActiveTexture(GL_TEXTURE0);
            gl.glBindTexture(GL_TEXTURE_2D, tex_x_);
            gl.glUseProgram(prog_elem);
            gl.glUniform1i(eloc_n, n);
            gl.glUniform1i(eloc_emode, 2);
            draw_rows(tex_out_, n);
            readback(y, n, 0);
            return;
        }

        // reduction into the 1x1 scalar texture
        gl.glActiveTexture(GL_TEXTURE0);
        gl.glBindTexture(GL_TEXTURE_2D, tex_x_);
        gl.glUseProgram(prog_reduce);
        gl.glUniform1i(t_rloc_n, n);
        gl.glUniform1i(t_rloc_rmode, mode == 0 ? 0 : 3);    // 0 rstd, 3 streaming softmax
        gl.glUniform1f(t_rloc_eps, eps);
        draw_rows(tex_scalar_, 1);

        // elementwise pass. Upload the rmsnorm weight *before* binding the
        // units: upload_f32 binds its target on whatever unit is active, so
        // doing it afterwards would leave the weight on the scalar's unit.
        if (mode == 0) {
            if (!upload_f32(tex_wf_, tex_wf_w_, tex_wf_h_, w, n, err)) { return; }
        }
        gl.glActiveTexture(GL_TEXTURE0);
        gl.glBindTexture(GL_TEXTURE_2D, tex_x_);
        gl.glActiveTexture(GL_TEXTURE0 + 1);
        gl.glBindTexture(GL_TEXTURE_2D, mode == 0 ? tex_wf_ : tex_x_);
        gl.glActiveTexture(GL_TEXTURE0 + 2);
        gl.glBindTexture(GL_TEXTURE_2D, tex_scalar_);
        gl.glUseProgram(prog_elem);
        gl.glUniform1i(eloc_n, n);
        gl.glUniform1i(eloc_emode, mode == 0 ? 0 : 1);
        draw_rows(tex_out_, n);
        readback(y, n, 0);
    }

    // Per-head QK RMSNorm on GL 3.3. Reduce one inverse-RMS per head into a
    // small texture, then one elementwise pass indexes that head and the shared
    // head_dim weight. No host readback, unlike the old Forward::qk_norm.
    void qk_norm_texture(DeviceBuffer & x, const DeviceBuffer & w,
                         int n_heads, int head_dim, float eps, std::string & err) {
        const int n = n_heads * head_dim;
        if (!upload_f32(tex_x_, tex_x_w_, tex_x_h_, x, n, err)) { return; }
        if (!ensure_tex(tex_out_, tex_out_w_, tex_out_h_, n, 1, GL_R32F, GL_RED, GL_FLOAT, err)) { return; }
        if (!ensure_tex(tex_qk_rstd_, tex_qk_rstd_w_, tex_qk_rstd_h_, n_heads, 1,
                        GL_RGBA32F, GL_RGBA, GL_FLOAT, err)) { return; }
        gl.glActiveTexture(GL_TEXTURE0);
        gl.glBindTexture(GL_TEXTURE_2D, tex_x_);
        gl.glUseProgram(prog_reduce);
        gl.glUniform1i(t_rloc_n, n);
        gl.glUniform1i(t_rloc_rmode, 4);
        gl.glUniform1f(t_rloc_eps, eps);
        gl.glUniform1i(t_rloc_hd, head_dim);
        draw_rows(tex_qk_rstd_, n_heads);

        if (!upload_f32(tex_wf_, tex_wf_w_, tex_wf_h_, w, head_dim, err)) { return; }
        gl.glActiveTexture(GL_TEXTURE0);
        gl.glBindTexture(GL_TEXTURE_2D, tex_x_);
        gl.glActiveTexture(GL_TEXTURE0 + 1);
        gl.glBindTexture(GL_TEXTURE_2D, tex_wf_);
        gl.glActiveTexture(GL_TEXTURE0 + 2);
        gl.glBindTexture(GL_TEXTURE_2D, tex_qk_rstd_);
        gl.glUseProgram(prog_elem);
        gl.glUniform1i(eloc_n, n);
        gl.glUniform1i(eloc_emode, 7);
        gl.glUniform1i(eloc_hd, head_dim);
        draw_rows(tex_out_, n);
        readback(x, n, 0);
    }

    // Two-input elementwise op, no reduction pass: y = f(x, w). Modes 3/4/5 of
    // k_tex_elem_fs (add / mul / fused SiLU*mul).
    void elem2_texture(int mode, const DeviceBuffer & x, const DeviceBuffer & w,
                       DeviceBuffer & y, int n, float eps, std::string & err) {
        gl.glActiveTexture(GL_TEXTURE0);
        if (!upload_f32(tex_x_, tex_x_w_, tex_x_h_, x, n, err)) { return; }
        if (!upload_f32(tex_wf_, tex_wf_w_, tex_wf_h_, w, n, err)) { return; }
        if (!ensure_tex(tex_out_, tex_out_w_, tex_out_h_, n, 1, GL_R32F, GL_RED, GL_FLOAT, err)) { return; }
        gl.glActiveTexture(GL_TEXTURE0);
        gl.glBindTexture(GL_TEXTURE_2D, tex_x_);
        gl.glActiveTexture(GL_TEXTURE0 + 1);
        gl.glBindTexture(GL_TEXTURE_2D, tex_wf_);
        gl.glActiveTexture(GL_TEXTURE0 + 2);
        gl.glBindTexture(GL_TEXTURE_2D, tex_scalar_);
        gl.glUseProgram(prog_elem);
        gl.glUniform1i(eloc_n, n);
        gl.glUniform1i(eloc_emode, mode);
        gl.glUniform1f(eloc_eps, eps);
        draw_rows(tex_out_, n);
        readback(y, n, 0);
    }

    ~GlDevice() override {
        // Every DeviceBuffer handed out by alloc() is a live GL object. Nothing
        // else owns them, so without this they survive for the whole session --
        // one leaked buffer object per allocation. Free them here, where the
        // context is still alive.
        if (!owned_.empty() && gl.glDeleteBuffers) {
            gl.glDeleteBuffers(GLsizei(owned_.size()), owned_.data());
            owned_.clear();
        }
        if (!tq_.empty() && gl.glDeleteQueries) {
            gl.glDeleteQueries(GLsizei(tq_.size()), tq_.data());
            tq_.clear();
        }
    }

    void fail(const std::string & m) {
        if (first_err_.empty()) { first_err_ = m; }
        last_err_ = m;
    }
    mutable std::string last_err_;
    std::string first_err_;      // sticky: the earliest failure since construction
    std::vector<uint32_t> owned_;   // every buffer object this device created
    std::vector<GLuint> tq_;        // one GL_TIME_ELAPSED query per profiled slot
    int      tq_active_ = -1;

    std::string name() const override {
        return path == Path::Texture ? "GL(texture)" : "GL(compute)";
    }

    std::string info() const override {
        std::string s = name();
        if (gl.device_index >= 0) { s += "  egl=" + std::to_string(gl.device_index); }
        if (gl.glGetString) {
            const char * v = gl.glGetString(GL_VENDOR);
            const char * r = gl.glGetString(GL_RENDERER);
            const char * ver = gl.glGetString(GL_VERSION);
            if (v || r || ver) {
                s += "  [";
                if (v)   { s += (std::string)"vendor=" + v; }
                if (r)   { s += (s.back() == '[' ? "" : "  ") + (std::string)"renderer=" + r; }
                if (ver) { s += (std::string)"  version=" + ver; }
                s += "]";
            }
        }
        return s;
    }

    // GL_SHADER_STORAGE_BUFFER is GL 4.3 and does not exist in the 3.3 context
    // the texture path runs on; an array buffer is the same storage with a
    // target that does. Binding a 4.3 target on 3.3 raises GL_INVALID_ENUM.
    GLenum buf_target() const {
        return path == Path::Texture ? GL_ARRAY_BUFFER : GL_SHADER_STORAGE_BUFFER;
    }

    std::unique_ptr<DeviceBuffer> alloc(size_t size) override {
        auto b = std::make_unique<DeviceBuffer>();
        b->size = size;
        gl.glGenBuffers(1, &b->bo);
        if (!b->bo) { return nullptr; }
        owned_.push_back(b->bo);       // freed by ~GlDevice
        const GLenum tgt = buf_target();
        gl.glBindBuffer(tgt, b->bo);
        gl.glBufferData(tgt, GLsizeiptr(size), nullptr, GL_STATIC_DRAW);
        return b;
    }

    void set(DeviceBuffer & b, const void * src, size_t off, size_t n) override {
        const GLenum tgt = buf_target();
        gl.glBindBuffer(tgt, b.bo);
        gl.glBufferSubData(tgt, GLintptr(off), GLsizeiptr(n), src);
    }

    // Mapped write. glBufferSubData on a large SSBO goes through a driver
    // staging path that measured 1.4 GB/s on this box; mapping the range and
    // copying directly is worth measuring before designing the tiled path.
    void set_fast(DeviceBuffer & b, const void * src, size_t off, size_t n) override {
        const GLenum tgt = buf_target();
        gl.glBindBuffer(tgt, b.bo);
        void * p = gl.glMapBufferRange(tgt, GLintptr(off), GLsizeiptr(n),
                                       GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_RANGE_BIT);
        if (p) {
            std::memcpy(p, src, n);
            gl.glUnmapBuffer(tgt);
        } else {
            gl.glBufferSubData(tgt, GLintptr(off), GLsizeiptr(n), src);
        }
    }

    void get(const DeviceBuffer & b, void * dst, size_t off, size_t n) const override {
        // glGetBufferSubData does not exist on a core 4.6 profile; map the range.
        const GLenum tgt = buf_target();
        const_cast<GlDevice *>(this)->gl.glBindBuffer(tgt, b.bo);
        void * p = const_cast<GlDevice *>(this)->gl.glMapBufferRange(
            tgt, GLintptr(off), GLsizeiptr(n), GL_MAP_READ_BIT);
        if (p) {
            std::memcpy(dst, p, n);
            const_cast<GlDevice *>(this)->gl.glUnmapBuffer(tgt);
        }
    }

    std::unique_ptr<WeightMatrix> pack_weights(Type type, const uint8_t * src,
                                               int K, int N, std::string & err) override {
        const int mode = shader_mode(type);
        if (mode < 0) { err = "unsupported weight type"; return nullptr; }
        const uint32_t elems = type_block_elems(type);
        if (elems > 1 && (K % elems) != 0) {
            err = "row length " + std::to_string(K) + " is not a multiple of the " +
                  type_name(type) + " block size " + std::to_string(elems);
            return nullptr;
        }
        // Per-type routing (per-matrix via WeightMatrix::use_deq):
        //   deq   : Q2_K (packed mode 10), IQ4_NL, BF16
        //   packed: Q3_K (mode 11 verified), Q4_K/Q4_1/Q5_K/Q5_1/Q6_K/Q8_K (mode 5/6)
        // Debug overrides: NW_PACKED_Q2K forces Q2 packed; NW_DEQ_Q3K forces Q3 deq.
        const bool fq2 = getenv("NW_PACKED_Q2K") != nullptr;
        const bool fq3deq = getenv("NW_DEQ_Q3K") != nullptr;
        bool deq_type;
        if (type == Type::IQ4_NL || type == Type::BF16) deq_type = true;
        else if (type == Type::Q2_K) deq_type = !fq2;
        else if (type == Type::Q3_K) deq_type = fq3deq;
        else deq_type = false;
        if (deq_type) {
            if (path == Path::Compute && init_texture(err)) { path = Path::Texture; }
            auto w = std::make_unique<WeightMatrix>();
            w->type = type;
            w->K = K;
            w->N = N;
            w->row_words = 0;
            w->native = src;
            w->use_deq = true;
            return w;
        }
        // Packed type: must be off deq and on the texture device, regardless of
        // any deq tensor packed earlier (lut_mode_ is global per device).
        lut_mode_ = 0;
        if (path == Path::Compute && init_texture(err)) { path = Path::Texture; }
        const size_t words = packed_row_words(type, K);
        if (words == 0) { err = "cannot pack " + std::string(type_name(type)); return nullptr; }
        auto w = std::make_unique<WeightMatrix>();
        w->type = type;
        w->K = K;
        w->N = N;
        w->row_words = words;
        w->native = src;
        return w;
    }

    // Upload rows [r0, r1) as the resident set. The engine calls this when its
    // placement decision puts those rows on this device; for weights that do not
    // fit it calls it again with the next tile, reusing the same buffer.
    bool set_resident(WeightMatrix & w, int r0, int r1, std::string & err) override {
        if (path == Path::Texture) {
            // A resident set is one texture, and a texture cannot be taller
            // than GL_MAX_TEXTURE_SIZE. A taller window is a request to
            // *compute*, not a request to store: keep the first tile resident
            // and let gemv tile the rest, rather than refusing a matrix the
            // caller is entitled to -- an embedding over a 128000-row
            // vocabulary, for instance.
            const int tile_rows = (max_tex_ > 0) ? max_tex_ : 8192;
            if (r1 - r0 > tile_rows) { r1 = r0 + tile_rows; }
            return tex_set_resident(w, r0, r1, err);
        }
        if (r1 <= r0) { w.resident_rows = 0; return true; }
        const size_t rows = size_t(r1 - r0);
        const size_t total = w.row_words * rows;
        if (total > (size_t(1) << 31)) {
            err = "a resident tile exceeds the 2 GiB uint index limit";
            return false;
        }
        if (!w.packed || w.packed->size < total * 4) {
            w.packed = alloc(total * 4);
            if (!w.packed) { err = "weight buffer allocation failed"; return false; }
        }
        if (!w.host_packed.empty()) {
            // already repacked on the host once: this is a pure upload
            set_fast(*w.packed, w.host_packed.data() + size_t(r0) * w.row_words, 0, total * 4);
        } else {
            std::vector<uint32_t> tmp(total);
            repack_rows(w.type, w.native, tmp.data(), w.K, r0, r1);
            set_fast(*w.packed, tmp.data(), 0, tmp.size() * 4);
        }
        w.resident_row0 = r0;
        w.resident_rows = int(rows);
        return true;
    }

    // Repack once, up front. Without this the tiled path repacks every token,
    // which measured 0.6 GB/s and cost more than the compute it feeds.
    bool prepare_streaming(WeightMatrix & w, std::string & err) override {
        const size_t total = w.row_words * size_t(w.N);
        if (total > (size_t(1) << 31)) {
            err = "host packed copy exceeds the 2 GiB uint index limit";
            return false;
        }
        if (path == Path::Texture) {
            // The texture holds four words per texel, so each row is padded up
            // to a whole number of texels. Only the *row width* has to fit a
            // texture: host_packed is host memory and gemv tiles the row range
            // across as many textures as it needs.
            const size_t texw = (w.row_words + 3) / 4;
            const size_t stride = texw * 4;
            if (texw > size_t(max_tex_)) {
                err = "padded weight texture width exceeds GL_MAX_TEXTURE_SIZE " +
                      std::to_string(max_tex_);
                return false;
            }
            w.host_packed.assign(stride * size_t(w.N), 0);
            std::vector<uint32_t> one(w.row_words);
            for (int n = 0; n < w.N; n++) {
                repack_rows(w.type, w.native, one.data(), w.K, n, n + 1);
                std::memcpy(w.host_packed.data() + size_t(n) * stride, one.data(),
                            w.row_words * 4);
            }
            return true;
        }
        w.host_packed.assign(total, 0);
        repack_rows(w.type, w.native, w.host_packed.data(), w.K, 0, w.N);
        return true;
    }

    int gemv(const WeightMatrix & w, int row0, int rows,
             const DeviceBuffer & x, DeviceBuffer & y) override {
        return gemv_impl(w, row0, rows, x, y, 0);
    }
    int gemv_acc(const WeightMatrix & w, int row0, int rows,
                 const DeviceBuffer & x, DeviceBuffer & y) override {
        return gemv_impl(w, row0, rows, x, y, 1);
    }

    // Shared body of gemv / gemv_acc. `accum` selects whether the existing y row
    // is added in (residual folded into the projection) or overwritten.
    // Overwrite [row0, row0+rows) of y with NaN so a caller that ignores the
    // return status cannot read stale zeros as if they were results.
    void poison(DeviceBuffer & y, int row0, int rows) {
        uint32_t bits = 0x7fc00000u;              // quiet NaN
        std::vector<float> nanv(static_cast<size_t>(rows));
        for (float & v : nanv) { std::memcpy(&v, &bits, 4); }
        set(y, nanv.data(), size_t(row0) * 4, size_t(rows) * 4);
    }

    int gemv_impl(const WeightMatrix & w, int row0, int rows,
                  const DeviceBuffer & x, DeviceBuffer & y, int accum) {
        // Texture weights live in a texture, not in w.packed (only the compute
        // path packs into a device buffer). Check the path before the guard.
        if (rows <= 0) { return 0; }
        last_err_.clear();
        // A buffer with no GL object (bo == 0) means it was allocated on another
        // device. Without this, glBufferSubData on buffer 0 leaves a stale error
        // that the next upload check misreports, and the GEMV reads zeros.
        if (x.bo == 0 || y.bo == 0) {
            last_err_ = "gemv: missing GL buffer object (buffer allocated on another device?)";
            if (y.bo != 0) { poison(y, row0, rows); }
            return 1;
        }
        if (path == Path::Texture) {
            if (accum == 0) {
                gemv_texture(w, row0, rows, x, y, last_err_);
                if (!last_err_.empty()) { poison(y, row0, rows); return 1; }
                return 0;
            }
            // No accumulate mode in the texture fragment shader. Compute into a
            // persistent scratch, then add into y with the existing elementwise
            // op. Scratch is sized to row0+rows because readback writes at an
            // absolute row offset; forward currently only uses row0 == 0.
            const size_t need = size_t(row0 + rows) * 4;
            if (!acc_tmp_ || acc_tmp_->size < need) { acc_tmp_ = alloc(need); }
            if (!acc_tmp_) { last_err_ = "gemv_acc: scratch alloc failed"; poison(y, row0, rows); return 1; }
            gemv_texture(w, row0, rows, x, *acc_tmp_, last_err_);
            if (!last_err_.empty()) { poison(y, row0, rows); return 1; }
            if (row0 == 0) {
                add(*acc_tmp_, y, y, rows);
            } else {
                std::vector<float> a((size_t)(row0 + rows)), b(a.size());
                get(*acc_tmp_, a.data(), 0, a.size() * 4);
                get(y, b.data(), 0, b.size() * 4);
                for (int i = 0; i < rows; i++) { b[row0 + i] += a[row0 + i]; }
                set(y, b.data(), 0, b.size() * 4);
            }
            return 0;
        }
        if (!w.packed) {
            last_err_ = "gemv: compute path has no packed weight buffer";
            poison(y, row0, rows);
            return 1;
        }
        gl.glUseProgram(prog);
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, w.packed->bo);
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, x.bo);
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, y.bo);
        gl.glUniform1i(loc_k, w.K);
        gl.glUniform1i(loc_n, rows);
        gl.glUniform1i(loc_mode, shader_mode(w.type));
        gl.glUniform1i(loc_ngrp, w.K / 32);
        gl.glUniform1i(loc_accum, accum);
        gl.glUniform1i(loc_row0, row0);
        int rpw = gemv_rpw_;
        if (rpw < 1) { rpw = 1; }
        if (rpw > 8) { rpw = 8; }
        gl.glUniform1i(loc_rpw, rpw);
        // One dispatch cannot exceed GL_MAX_COMPUTE_WORK_GROUP_COUNT. A larger
        // row range used to raise GL_INVALID_VALUE and compute nothing at all.
        const int cg = (max_cg_ > 0) ? max_cg_ : 65535;
        for (int r0 = 0; r0 < rows; r0 += cg) {
            const int rn = std::min(cg, rows - r0);
            gl.glUniform1i(loc_row0, row0 + r0);
            gl.glUniform1i(loc_wrow0, row0 + r0 - w.resident_row0);
            gl.glUniform1i(loc_n, rn);
            gl.glUniform1i(loc_rows, rn);
            const int wg = (rn + rpw - 1) / rpw;
            gl.glDispatchCompute(GLuint(wg), 1, 1);
            if (gl.glGetError) {
                const GLenum e = gl.glGetError();
                if (e != 0 && !last_err_.empty()) {
                    last_err_ = "compute dispatch GL 0x" + std::to_string(e);
                    poison(y, row0, rows);
                    return 1;
                }
            }
        }
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        return 0;
    }

    // Rowwise op dispatch. `w` is only read by RMSNorm (mode 0); softmax and
    // silu bind a dummy for binding 1.
    void row_op(int mode, const DeviceBuffer & x, const DeviceBuffer & w,
                DeviceBuffer & y, int n, float eps) {
        if (path == Path::Texture) {
            last_err_.clear();
            row_op_texture(mode, x, w, y, n, eps, last_err_);
            return;
        }
        gl.glUseProgram(row_prog);
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, x.bo);
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, w.bo);
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, y.bo);
        gl.glUniform1i(rloc_n, n);
        gl.glUniform1i(rloc_mode, mode);
        gl.glUniform1f(rloc_eps, eps);
        gl.glDispatchCompute(1, 1, 1);
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }

    void rmsnorm(const DeviceBuffer & x, const DeviceBuffer & w,
                 DeviceBuffer & y, int n, float eps) override {
        row_op(0, x, w, y, n, eps);
    }

    void qk_norm(DeviceBuffer & x, const DeviceBuffer & w,
                 int n_heads, int head_dim, float eps) override {
        last_err_.clear();
        if (path == Path::Texture) {
            qk_norm_texture(x, w, n_heads, head_dim, eps, last_err_);
            return;
        }
        gl.glUseProgram(row_prog);
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, x.bo);
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, w.bo);
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, x.bo);  // in place
        gl.glUniform1i(rloc_n, n_heads * head_dim);
        gl.glUniform1i(rloc_mode, 7);
        gl.glUniform1f(rloc_eps, eps);
        gl.glUniform1i(rloc_qk_hd, head_dim);
        gl.glDispatchCompute(GLuint(n_heads), 1, 1);
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }

    void softmax(const DeviceBuffer & x, DeviceBuffer & y, int n) override {
        // binding 1 is unused by mode 1; bind x rather than a null buffer
        row_op(1, x, x, y, n, 0.0f);
    }

    void silu(const DeviceBuffer & x, DeviceBuffer & y, int n) override {
        row_op(2, x, x, y, n, 0.0f);
    }

    void add(const DeviceBuffer & x, const DeviceBuffer & y,
             DeviceBuffer & out, int n) override {
        if (path == Path::Texture) { last_err_.clear(); elem2_texture(3, x, y, out, n, 0.0f, last_err_); return; }
        row_op(3, x, y, out, n, 0.0f);
    }
    void add_scaled(const DeviceBuffer & x, DeviceBuffer & y,
                    float scale, int n) override {
        if (path == Path::Texture) { last_err_.clear(); elem2_texture(6, x, y, y, n, scale, last_err_); return; }
        row_op(6, x, y, y, n, scale);
    }
    void mul(const DeviceBuffer & x, const DeviceBuffer & y,
             DeviceBuffer & out, int n) override {
        if (path == Path::Texture) { last_err_.clear(); elem2_texture(4, x, y, out, n, 0.0f, last_err_); return; }
        row_op(4, x, y, out, n, 0.0f);
    }
    void silu_mul(const DeviceBuffer & gate, const DeviceBuffer & up,
                  DeviceBuffer & out, int n) override {
        if (path == Path::Texture) { last_err_.clear(); elem2_texture(5, gate, up, out, n, 0.0f, last_err_); return; }
        row_op(5, gate, up, out, n, 0.0f);
    }

    void attn_dispatch(int mode, const DeviceBuffer & a, const DeviceBuffer & kv,
                       DeviceBuffer & out, int head_dim, int n_kv, float scale) {
        gl.glUseProgram(attn_prog);
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, a.bo);
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, kv.bo);
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, out.bo);
        gl.glUniform1i(aloc_head_dim, head_dim);
        gl.glUniform1i(aloc_n_kv, n_kv);
        gl.glUniform1i(aloc_mode, mode);
        gl.glUniform1f(aloc_scale, scale);
        if (mode == 0) {
            // One workgroup per KV position; tile past GL_MAX_COMPUTE_WORK_GROUP_COUNT.
            const int cg = (max_cg_ > 0) ? max_cg_ : 65535;
            for (int j0 = 0; j0 < n_kv; j0 += cg) {
                const int rn = std::min(cg, n_kv - j0);
                gl.glUniform1i(aloc_j0, j0);
                gl.glDispatchCompute(GLuint(rn), 1, 1);
            }
        } else {
            gl.glUniform1i(aloc_j0, 0);
            gl.glDispatchCompute(1, 1, 1);
        }
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }
    void attn_scores(const DeviceBuffer & q, const DeviceBuffer & k_cache,
                     DeviceBuffer & scores, int head_dim, int n_kv, float scale) override {
        // Delegating to the one-head case of the multi-head texture kernels
        // keeps the Device contract complete on GL 3.3, where the compute
        // shader does not exist. kv_stride == head_dim for a single KV head.
        if (path == Path::Texture) {
            attn_scores_mh(q, k_cache, scores, 1, 1, head_dim, n_kv, head_dim, scale);
            return;
        }
        attn_dispatch(0, q, k_cache, scores, head_dim, n_kv, scale);
    }
    void attn_vsum(const DeviceBuffer & probs, const DeviceBuffer & v_cache,
                   DeviceBuffer & out, int head_dim, int n_kv) override {
        if (path == Path::Texture) {
            attn_vsum_mh(probs, v_cache, out, 1, 1, head_dim, n_kv, head_dim);
            return;
        }
        attn_dispatch(1, probs, v_cache, out, head_dim, n_kv, 1.0f);
    }

    // -- multi-head attention: bind the program, then set the uniforms --
    void mh_bind(const DeviceBuffer & a, const DeviceBuffer & b, const DeviceBuffer & o) {
        gl.glUseProgram(mh_prog);
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, a.bo);
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, b.bo);
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, o.bo);
    }
    void mh_set(int mode, int n, int n2, int n3, int n4, int row0, int hpkv, float param) {
        gl.glUniform1i(mloc_mode, mode);
        gl.glUniform1i(mloc_n, n);
        gl.glUniform1i(mloc_n2, n2);
        gl.glUniform1i(mloc_n3, n3);
        gl.glUniform1i(mloc_n4, n4);
        gl.glUniform1i(mloc_row0, row0);
        gl.glUniform1i(mloc_hpkv, hpkv);
        gl.glUniform1f(mloc_param, param);
    }

    void rope(const DeviceBuffer & x, int n_heads, int head_dim,
              int pos, float base) override {
        last_err_.clear();
        if (path == Path::Texture) {
            const int n = n_heads * head_dim;
            if (!upload_f32(tex_x_, tex_x_w_, tex_x_h_, x, n, last_err_)) { return; }
            if (!ensure_tex(tex_out_, tex_out_w_, tex_out_h_, n, 1, GL_R32F, GL_RED, GL_FLOAT, last_err_)) { return; }
            gl.glActiveTexture(GL_TEXTURE0);
            gl.glBindTexture(GL_TEXTURE_2D, tex_x_);
            gl.glUseProgram(prog_rope);
            gl.glUniform1i(rploc_n, n);
            gl.glUniform1i(rploc_hd, head_dim);
            gl.glUniform1i(rploc_pos, pos);
            gl.glUniform1f(rploc_base, base);
            // Ping-pong through tex_out_: reading and writing the same texture in
            // one pass would race, since each fragment's partner value is also
            // written by its own fragment.
            draw_rows(tex_out_, n);
            readback(const_cast<DeviceBuffer &>(x), n, 0);
            return;
        }
        mh_bind(x, x, x);
        mh_set(0, head_dim, 0, pos, 0, 0, 0, base);
        gl.glDispatchCompute(GLuint(n_heads), 1, 1);
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }

    void attn_scores_mh(const DeviceBuffer & q, const DeviceBuffer & kc,
                        DeviceBuffer & scores, int n_head, int heads_per_kv,
                        int head_dim, int n_kv, int kv_stride, float scale) override {
        last_err_.clear();
        if (path == Path::Texture) {
            last_err_.clear();
            const int total = n_head * n_kv;
            // q: 1 x (n_head*hd).  K cache: width kv_stride, height n_kv.
            if (!upload_f32(tex_x_, tex_x_w_, tex_x_h_, q, n_head * head_dim, last_err_)) { return; }
            if (!upload_f32_2d(tex_kv_, tex_kv_w_, tex_kv_h_, kc, kv_stride, n_kv, last_err_)) { return; }
            if (!ensure_tex(tex_out_, tex_out_w_, tex_out_h_, total, 1, GL_R32F, GL_RED, GL_FLOAT, last_err_)) { return; }
            gl.glActiveTexture(GL_TEXTURE0);
            gl.glBindTexture(GL_TEXTURE_2D, tex_x_);
            gl.glActiveTexture(GL_TEXTURE0 + 1);
            gl.glBindTexture(GL_TEXTURE_2D, tex_kv_);
            gl.glUseProgram(prog_scores);
            gl.glUniform1i(sc_loc_total, total);
            gl.glUniform1i(sc_loc_nkv, n_kv);
            gl.glUniform1i(sc_loc_hd, head_dim);
            gl.glUniform1i(sc_loc_hpkv, heads_per_kv);
            gl.glUniform1i(sc_loc_kvs, kv_stride);
            gl.glUniform1f(sc_loc_scale, scale);
            draw_rows(tex_out_, total);
            readback(scores, total, 0);
            return;
        }
        mh_bind(q, kc, scores);
        const int cg = (max_cg_ > 0) ? max_cg_ : 65535;
        // Work out how many KV positions fit in one dispatch alongside every head.
        const int per = std::max(1, cg / std::max(1, n_head));
        for (int j0 = 0; j0 < n_kv; j0 += per) {
            const int rn = std::min(per, n_kv - j0);
            mh_set(1, head_dim, n_kv, rn, kv_stride, j0, heads_per_kv, scale);
            gl.glDispatchCompute(GLuint(n_head * rn), 1, 1);
        }
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }

    void softmax_rows(const DeviceBuffer & x, DeviceBuffer & y, int rows, int n) override {
        last_err_.clear();
        if (path == Path::Texture) {
            last_err_.clear();
            const int total = rows * n;
            // scores live as width n, height rows so no dimension exceeds the
            // per-axis texture limit; stats go to a small RG32F texture.
            if (!upload_f32_2d(tex_x_, tex_x_w_, tex_x_h_, x, n, rows, last_err_)) { return; }
            if (!ensure_tex(tex_stats_, tex_stats_w_, tex_stats_h_, rows, 1,
                            GL_RG32F, GL_RG, GL_FLOAT, last_err_)) { return; }
            if (!ensure_tex(tex_out_, tex_out_w_, tex_out_h_, total, 1, GL_R32F, GL_RED, GL_FLOAT, last_err_)) { return; }

            gl.glActiveTexture(GL_TEXTURE0);
            gl.glBindTexture(GL_TEXTURE_2D, tex_x_);
            gl.glUseProgram(prog_smrows);
            gl.glUniform1i(sm_loc_total, total);
            gl.glUniform1i(sm_loc_rows, rows);
            gl.glUniform1i(sm_loc_n, n);

            gl.glUniform1i(sm_loc_mode, 0);
            draw_rows(tex_stats_, rows);          // one fragment per row -> (max,sum)

            gl.glActiveTexture(GL_TEXTURE0);
            gl.glBindTexture(GL_TEXTURE_2D, tex_x_);
            gl.glActiveTexture(GL_TEXTURE0 + 1);
            gl.glBindTexture(GL_TEXTURE_2D, tex_stats_);
            gl.glUniform1i(sm_loc_mode, 1);
            draw_rows(tex_out_, total);
            readback(y, total, 0);
            return;
        }
        mh_bind(x, x, y);
        mh_set(2, 0, n, 0, 0, 0, 0, 0.0f);
        gl.glDispatchCompute(GLuint(rows), 1, 1);
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }

    void attn_vsum_mh(const DeviceBuffer & probs, const DeviceBuffer & vc,
                      DeviceBuffer & out, int n_head, int heads_per_kv,
                      int head_dim, int n_kv, int kv_stride) override {
        last_err_.clear();
        if (path == Path::Texture) {
            last_err_.clear();
            const int total = n_head * head_dim;
            if (!upload_f32(tex_x_, tex_x_w_, tex_x_h_, probs, n_head * n_kv, last_err_)) { return; }
            if (!upload_f32_2d(tex_kv_, tex_kv_w_, tex_kv_h_, vc, kv_stride, n_kv, last_err_)) { return; }
            if (!ensure_tex(tex_out_, tex_out_w_, tex_out_h_, total, 1, GL_R32F, GL_RED, GL_FLOAT, last_err_)) { return; }
            gl.glActiveTexture(GL_TEXTURE0);
            gl.glBindTexture(GL_TEXTURE_2D, tex_x_);
            gl.glActiveTexture(GL_TEXTURE0 + 1);
            gl.glBindTexture(GL_TEXTURE_2D, tex_kv_);
            gl.glUseProgram(prog_vsum);
            gl.glUniform1i(vs_loc_total, total);
            gl.glUniform1i(vs_loc_nkv, n_kv);
            gl.glUniform1i(vs_loc_hd, head_dim);
            gl.glUniform1i(vs_loc_hpkv, heads_per_kv);
            gl.glUniform1i(vs_loc_kvs, kv_stride);
            draw_rows(tex_out_, total);
            readback(out, total, 0);
            return;
        }
        mh_bind(probs, vc, out);
        mh_set(3, head_dim, n_kv, 0, kv_stride, 0, heads_per_kv, 0.0f);
        gl.glDispatchCompute(GLuint(n_head), 1, 1);
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }

    void copy(const DeviceBuffer & dst, size_t doff,
              const DeviceBuffer & src, size_t soff, size_t n) override {
        last_err_.clear();
        if (path == Path::Texture) {
            // Pure buffer-to-buffer copy: no host round trip, which matters because
            // the KV cache is written this way on every token.
            if (gl.glCopyBufferSubData) {
                constexpr GLenum kCopyRead = 0x8F36;   // GL_COPY_READ_BUFFER
                constexpr GLenum kCopyWrite = 0x8F37;  // GL_COPY_WRITE_BUFFER
                // glCopyBufferSubData with the SAME target for read and write is
                // INVALID_OPERATION: both resolve to one binding point, so the
                // source and destination are the same buffer and nothing is
                // copied. The KV-cache append used this path, so a silent no-op
                // produced a NaN forward on the texture route.
                gl.glBindBuffer(kCopyRead, src.bo);
                gl.glBindBuffer(kCopyWrite, dst.bo);
                gl.glCopyBufferSubData(kCopyRead, kCopyWrite,
                                       GLintptr(soff), GLintptr(doff), GLsizeiptr(n));
                if (gl.glGetError) {
                    GLenum e = gl.glGetError();
                    if (e == 0) { return; }
                }
            }
            // Host round trip: correct on every context, including those where
            // the copy call is missing or failed.
            std::vector<float> tmp(n / 4);
            get(src, tmp.data(), soff, n);
            set(const_cast<DeviceBuffer &>(dst), tmp.data(), doff, n);
            return;
        }
        mh_bind(dst, src, dst);
        mh_set(4, int(n), 0, int(soff / 4), 0, int(doff / 4), 0, 0.0f);
        const int groups = int((n + 255) / 256);
        gl.glDispatchCompute(GLuint(groups), 1, 1);
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }

    // Texture-path attention ops are implemented (rope / scores / softmax_rows /
    // vsum_mh) and run on GL 3.3 fragment shaders -- the only route on pre-Pascal
    // silicon. They were previously hidden behind this guard even though forward()
    // called them, so the pre-Pascal route was never tested.
    bool attention_available() const override { return true; }
    void sync() override { if (gl.glFinish) { gl.glFinish(); } }

    // One query object PER SECTION SLOT. GL_TIME_ELAPSED cannot nest, so slots are
    // begun and ended strictly alternately -- which the profiled sections already
    // are. Re-beginning a slot overwrites its result, so for a multi-position range
    // a slot reports the LAST position; decode (positions==1) is exact.
    void timer_begin(int slot) override {
        if (!gl.glBeginQuery) { return; }
        if (tq_.size() <= size_t(slot)) { tq_.resize(size_t(slot) + 1, 0); }
        if (!tq_[size_t(slot)] && gl.glGenQueries) { gl.glGenQueries(1, &tq_[size_t(slot)]); }
        if (!tq_[size_t(slot)]) { return; }
        if (tq_active_ != -1) { timer_end(tq_active_); }   // never overlap two targets
        gl.glBeginQuery(GL_TIME_ELAPSED, tq_[size_t(slot)]);
        tq_active_ = slot;
    }
    void timer_end(int slot) override {
        if (tq_active_ == slot && gl.glEndQuery) { gl.glEndQuery(GL_TIME_ELAPSED); }
        if (tq_active_ == slot) { tq_active_ = -1; }
    }
    bool timer_read(std::vector<double> & ms) override {
        ms.clear();
        if (tq_.empty() || !gl.glGetQueryObjectui64v) { return false; }
        for (size_t i = 0; i < tq_.size(); i++) {
            if (!tq_[i]) { ms.push_back(0.0); continue; }
            unsigned long long v = 0;   // GLuint64: no GL headers are included here
            gl.glGetQueryObjectui64v(tq_[i], GL_QUERY_RESULT, &v);
            ms.push_back(double(v) / 1e6);   // GL_TIME_ELAPSED is nanoseconds
        }
        return true;
    }
    bool failed(std::string & e) const override {
        // Report the FIRST failure, not the most recent: several ops run inside one
        // section before the caller checks, and a later "not implemented" masked the
        // real culprit during development.
        const std::string & m = first_err_.empty() ? last_err_ : first_err_;
        e = m;
        return !m.empty();
    }
};

}  // namespace

std::unique_ptr<Device> make_gl_device(std::string & err) {
    auto d = std::make_unique<GlDevice>();
    if (!d->init(err)) {
        return nullptr;
    }
    return d;
}

}  // namespace nw
