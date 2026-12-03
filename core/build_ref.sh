#!/bin/sh
# Build the ggml dequantization cross-check.
# Points at the local llama.cpp checkout, which is used ONLY as a reference.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
LLAMA=${NEUROWARE_LLAMA_CPP:-/home/aurorar4/llm/llama.cpp}

INC="-I $LLAMA/ggml/include -I $LLAMA/ggml/src -I $LLAMA/ggml/src/ggml-cpu"

# ggml-version.h is generated into the build tree
VD=$(dirname "$(find "$LLAMA" -name ggml-version.h 2>/dev/null | head -1)")
[ -n "$VD" ] && INC="$INC -I $VD"

gcc -c "$LLAMA/ggml/src/ggml-quants.c" -o /tmp/nw-ggml-quants.o $INC -O2 -w

g++ -std=c++17 -O2 -g -I "$HERE" $INC \
    "$HERE/engine.cpp" "$HERE/ggml_ref.cpp" "$HERE/ggml_stubs.cpp" \
    /tmp/nw-ggml-quants.o \
    -o /tmp/nw-ggml-ref -ldl

/tmp/nw-ggml-ref "$@"
