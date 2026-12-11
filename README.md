# NeuroWare Engine

The C++ inference engine underpinning **NeuroWare** — the fallback engine of
last resort for local inference on any machine (first try ollama → llama.cpp →
the engine; only then NeuroWare itself). A pure GGUF reader, a device-agnostic
`Device` (CPU/GL/OpenCL), and the full forward pass with a windowed KV-cache
tier.

Built from borrowed bits of multiple inference engines (llama.cpp-ish, the
vector engine, etc.): a modern, device-agnostic reader + forward pass for
abnormal and non-standard compute platforms.

The **NeuroWare** platform's planning layer (`neuroware/` package, separate
`NeuroWare` repository) plugs into this engine through its `Device` interface
and GGUF reader; the two are independently versioned.

## Status

- GGUF reader, quant kernels, CPU/GL/OpenCL devices and GEMV (texture and
  accumulate paths) — verified against a CPU/ggml oracle.
- Full forward pass with a windowed KV cache; `core/test_forward.cpp` compares
  CPU vs GL on a real model (argmax match, max_rel ~3.6e-5).
- GEMV failures are loud: status return, NaN poison, stale GL errors drained
  before upload checks, and fail-fast in the forward with layer/tensor/error.
- `core/test_kvt.cpp` verifies the windowed KV-cache reclaimer (evict → host
  archive).

## Build

    g++ -std=c++17 -O2 -I core core/engine.cpp core/forward.cpp core/test_forward.cpp -o /tmp/nw-test-forward -ldl

Or use the wrapper, which builds and runs the full test set:

    core/build.sh

See [`core/engine.h`](core/engine.h) and the inline tier ops in
[`core/forward.h`](core/forward.h).

## Layout

- `core/` — engine source: GGUF reader, quant kernels, device layer, forward pass, KV tier.
- `core/test_forward.cpp` — CPU/GL device-agreement test on a real model.
- `core/test_kvt.cpp` — reclaimer verifier (windowed KV cache, evict → host archive).
- `core/build.sh` — build + run the test suite.

The engine is self-contained (GGUF reader + `Device` + forward pass) and does
not depend on the Python planning layer.