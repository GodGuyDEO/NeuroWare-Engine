#!/bin/sh
# Build the engine programs.
#
#   sh core/build.sh <model.gguf> [args...]   build+run the core test (default)
#   sh core/build.sh --all                    build every program below
#
# Binaries land in /tmp: nw-test-core, nw-test-forward, nw-test-gen,
# nw-test-tok, nw-gen.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
CXX=${CXX:-g++}
FLAGS="-std=c++17 -O2 -g -fopenmp -I $HERE"

build() {
    name=$1; shift
    $CXX $FLAGS "$@" -o "/tmp/nw-$name" -ldl
}

if [ "$1" = "--all" ]; then
    build test-core    "$HERE/engine.cpp" "$HERE/test_core.cpp"
    build test-forward "$HERE/engine.cpp" "$HERE/forward.cpp" "$HERE/test_forward.cpp"
    build test-lfm3    "$HERE/engine.cpp" "$HERE/forward.cpp" "$HERE/test_lfm3.cpp"
    build test-gen     "$HERE/engine.cpp" "$HERE/forward.cpp" "$HERE/test_generate.cpp"
    build test-tok     "$HERE/engine.cpp" "$HERE/tokenizer.cpp" "$HERE/test_tokenizer.cpp"
    build test-texattn "$HERE/engine.cpp" "$HERE/test_texattn.cpp"
    build test-kvt-blocks "$HERE/engine.cpp" "$HERE/test_kvt_blocks.cpp"
    build test-forward-block "$HERE/engine.cpp" "$HERE/forward.cpp" "$HERE/test_forward_block.cpp"
    build test-partial "$HERE/engine.cpp" "$HERE/forward.cpp" "$HERE/test_partial_recompute.cpp"
    build test-qwen35-inspect "$HERE/engine.cpp" "$HERE/test_qwen35_inspect.cpp"
    build test-qwen35-forward "$HERE/engine.cpp" "$HERE/qwen35.cpp" "$HERE/tokenizer.cpp" "$HERE/test_qwen35_forward.cpp"
    build gen          "$HERE/engine.cpp" "$HERE/forward.cpp" "$HERE/tokenizer.cpp" "$HERE/generate.cpp"
    build bench        "$HERE/engine.cpp" "$HERE/bench.cpp"
    # Shared lib for the Python RCE KV adapter (ctypes).
    $CXX $FLAGS -shared -fPIC "$HERE/engine.cpp" "$HERE/forward.cpp" "$HERE/tokenizer.cpp" "$HERE/nwkv_shim.cpp" -o /tmp/libnwkvshim.so -ldl
    echo "built: nw-test-core nw-test-forward nw-test-lfm3 nw-test-gen nw-test-tok nw-test-texattn nw-test-kvt-blocks nw-test-forward-block nw-test-partial nw-test-qwen35-inspect nw-test-qwen35-forward nw-gen nw-bench libnwkvshim"
    exit 0
fi

build test-core "$HERE/engine.cpp" "$HERE/test_core.cpp"
/tmp/nw-test-core "$@"
