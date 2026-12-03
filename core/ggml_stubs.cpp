// Link stubs for the handful of ggml core symbols that ggml-quants.c
// references. Only the dequantize_row_* entry points are actually called, so
// these are never executed; they exist purely so the reference object links
// without dragging in ggml.c and its backend dependencies.
#include <cstdlib>

extern "C" {
#include "ggml.h"
}

extern "C" size_t ggml_type_size(enum ggml_type type) { (void)type; return 0; }
extern "C" size_t ggml_row_size(enum ggml_type type, int64_t ne) { (void)type; (void)ne; return 0; }
extern "C" const char * ggml_type_name(enum ggml_type type) { (void)type; return "?"; }
extern "C" void ggml_abort(const char * file, int line, const char * fmt, ...) {
    (void)file; (void)line; (void)fmt;
    std::abort();
}
