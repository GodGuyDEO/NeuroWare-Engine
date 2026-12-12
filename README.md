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

## Release state (locked)

- Primary engine for old/odd/used GPUs (NVIDIA/AMD/Intel), CPUs, and exotics
  that llama.cpp does not target.
- Non-goal: CUDA tok/s parity with llama.cpp. CUDA is a regression-guarded
  supported backend, not a parity target.
- Documented floors (qwen2.5-0.5b Q4_K_M): CUDA sm_75 ~75 tok/s; GL ~1.3 tok/s
  (2080 Ti); Fermi GT 335M GL 3.3 texture ~0.24 t/s full gen (0.5B).
- Architectural-only rule: no further isolated GEMV kernel/layout variants —
  both backends are at their measured floors; future work must be architectural
  (execution model, persistent kernels, weight-traffic-reducing fusion, or a
  target-silicon quant layout).
- Fermi baseline (on-box, M11x R2): `results/machines/M11x-R2-Fermi-20261212/`
  — 0.5B forward argmax 90=90 (max_rel 1.6e-5), gen tokens identical, ~0.24 t/s.
- Known issues (e.g. the pre-existing `test-forward-block` hang): see [KNOWN-ISSUES.md](KNOWN-ISSUES.md).

## Build

    core/build.sh --all

Builds every test binary (plus the sm_75 CUDA logits test when nvcc is present)
into /tmp. Single target / run: `sh core/build.sh <model.gguf> [args...]`.

Headless Fermi (no DISPLAY): pin the GPU and force the GL 3.3 texture path when
running, e.g. `NW_GL_DEVICE=1 NW_GL_FORCE=texture`.

See [`core/engine.h`](core/engine.h) and the inline tier ops in
[`core/forward.h`](core/forward.h).

## Layout

- `core/` — engine source: GGUF reader, quant kernels, device layer, forward pass, KV tier.
- `core/test_forward.cpp` — CPU/GL device-agreement test on a real model.
- `core/test_kvt.cpp` — reclaimer verifier (windowed KV cache, evict → host archive).
- `core/build.sh` — build + run the test suite.

The engine is self-contained (GGUF reader + `Device` + forward pass) and does
not depend on the Python planning layer.