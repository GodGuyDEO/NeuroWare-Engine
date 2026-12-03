# NeuroWare Engine

The C++ inference engine underpinning **NeuroWare** — the fallback engine of
last resort for local inference on any machine (first try ollama → llama.cpp →
atomic engine; only then NeuroWare itself). Runs a pure GGUF reader + a
device-agnostic `Device` (CPU/GL/OpenCL) + the full forward pass with a
windowed KV-cache tier.

The **NeuroWare** platform's planning layer (`neuroware/` package) plugs into
this engine through its `Device` interface and GGUF reader; both live in
separate, independently-versioned repositories.


## Built from borrowed bits of multiple inference engines (llama.cpp-ish, the vector engine, etc.) — a modern, device-agnostic reader + forward pass for abnormal and non-standard compute platforms.

## Build

    g++ -std=c++17 -O2 -I core core/engine.cpp core/forward.cpp core/test_forward.cpp -o /tmp/nw-test-forward -ldl

See [`core/engine.h`](core/engine.h) and the inline tier ops in
[`core/forward.h`](core/forward.h).

## Layout

- `core/` — engine source (device layer + forward pass + KV tier).
- `test_kvt.cpp` — reclaimer verifier (windowed KV cache, evict → host archive).

The engine is self-contained (GGUF reader + `Device` + forward pass) and does not depend on the Python planning layer.
