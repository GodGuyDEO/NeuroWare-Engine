# NeuroWare-Engine — progress log

## 2026-12-08 — older-gen coverage: device selection + symbol resolution

**Problem.** On a host whose default EGL display is llvmpipe (headless, or hybrid
X running on the iGPU), the texture fallback re-created its 3.3 context with
software allowed. The ladder had just selected a hardware context, but the
fallback replaced it with the CPU rasteriser: default `NW_GL_FORCE=texture`
reported `llvmpipe 4.6` and ran the 0.5B model at 0.35 tok/s instead of the
RTX 2080 Ti at 3.3 / ~1.8 tok/s. A second, quieter blocker: every GL entry
point was resolved with `dlsym` on libGL. GL 3.x entry points are not
guaranteed to be exported by libGL on old drivers, so a 3.3-only Fermi-class
card could fail at startup with "missing GL 3.3+ entry points" even though the
texture path uses only 3.0–3.3 calls.

**Changes** (`core/engine.cpp`).

- The texture path requests a hardware 3.3 context first
  (`allow_software=false`); software 3.3 only if no hardware device grants it.
  The ladder and the texture path now agree on preference order.
- New `gl_proc()` resolves through `dlsym` first, then the context's own
  loader (`eglGetProcAddress`, or `wglGetProcAddress` on Windows).
  `NW_GL_EGL_PROC=1` forces the context loader for every symbol — both the
  diagnostic and the route that matters on drivers with a sparse libGL export
  table.

**Evidence** (RTX 2080 Ti and T400, driver 550.163.01, this host).

- default texture: 2080 Ti 3.3.0 core; 0.5B 16 tokens identical to compute.
- default compute: 2080 Ti 4.6.0; 0.5B 16 tokens identical text, 75.21 tok/s.
- texture vs compute, 0.5B 16 tokens: `TEXT_IDENTICAL`.
- 1.5B 12 tokens: same generated text; texture 1.23 tok/s vs compute 29.51.
- `test-core` texture: Q4_K/Q5_K/Q6_K, ops, attention OK.
- `test-texattn` texture: rope / scores / softmax / vsum / copy / gemv_acc /
  silu_mul OK.
- `test-forward` texture: CPU vs GL(texture) argmax 90 = 90, `max_rel` 1.661e-05.
- `test-gen` texture: batch vs incremental tokens identical.
- `test-partial` / `test-kvt-blocks` texture: OK.
- `NW_GL_EGL_PROC=1`: texture 1.85 tok/s, compute 58.32 tok/s, both correct.
- T400 (device 2) texture 3.3.0: correct, 1.86 tok/s.

**Coverage status.**

- The effective floor is GL 3.3 core, not 4.6. Fermi's documented OpenGL
  ceiling is 3.3 (NVIDIA 195.36 exposed 3.3 to Fermi; nouveau reports the
  GT 335M at 3.3.0 core), so Fermi uses the texture path. The 3.3 path is
  validated on NVIDIA Turing silicon here; no Fermi hardware is attached to
  this host.
- Maxwell reports 4.5/4.6; the 4.3 compute rung covers it (same shaders at a
  lower context). Compute is validated on Turing 4.6; no Maxwell is attached
  here.
- Pre-3.3 (G8x/GT2xx) remains unsupported: no GL 3.3 and no compute/SSBO
  path. That is a hardware limit, not a build issue.

**Next gate — performance, not started.** The texture path is correct but
25–45x slower than compute on the 2080 Ti (1.2–1.9 vs 30–75 tok/s). Coverage
is met; throughput work is parked per the standing gate. The choice for the
next gate: (a) profile the texture GEMV row loop for a structural fix (one
fragment per row is serial in K), (b) add a pre-Pascal auto-select that
prefers texture on Kepler/Maxwell and compute on Pascal+, or (c) leave the
explicit `NW_GL_FORCE` switch. Not started without an explicit GO.