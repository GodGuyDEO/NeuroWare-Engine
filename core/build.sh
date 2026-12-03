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
FLAGS="-std=c++17 -O2 -g -I $HERE"

build() {
    name=$1; shift
    $CXX $FLAGS "$@" -o "/tmp/nw-$name" -ldl
}

if [ "$1" = "--all" ]; then
    build test-core    "$HERE/engine.cpp" "$HERE/test_core.cpp"
    build test-forward "$HERE/engine.cpp" "$HERE/forward.cpp" "$HERE/test_forward.cpp"
    build test-gen     "$HERE/engine.cpp" "$HERE/forward.cpp" "$HERE/test_generate.cpp"
    build test-tok     "$HERE/engine.cpp" "$HERE/tokenizer.cpp" "$HERE/test_tokenizer.cpp"
    build test-texattn "$HERE/engine.cpp" "$HERE/test_texattn.cpp"
    build gen          "$HERE/engine.cpp" "$HERE/forward.cpp" "$HERE/tokenizer.cpp" "$HERE/generate.cpp"
    build bench        "$HERE/engine.cpp" "$HERE/bench.cpp"
    echo "built: nw-test-core nw-test-forward nw-test-gen nw-test-tok nw-test-texattn nw-gen nw-bench"
    exit 0
fi

build test-core "$HERE/engine.cpp" "$HERE/test_core.cpp"
/tmp/nw-test-core "$@"
