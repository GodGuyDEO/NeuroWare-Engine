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

## 2026-12-09 — M11x R2 Fermi GT 335M: core runs

First on-target run (the local host had no Fermi). Machine: Dell M11x R2,
i5-520U (4 threads, 1.07 GHz), GT215M [GeForce GT 335M] (01:00.0), GF106/Fermi,
compute 2.1, nouveau + Mesa 26.1.6, NVA3 GL 3.3 core, /dev/dri/card1. No
proprietary NVIDIA driver, so the compute rung is unavailable; the core runs the
GL 3.3 texture path. Built on target with `sh core/build.sh --all` (exit 0) and
run pinned with `NW_GL_DEVICE=1 NW_GL_FORCE=texture`.

- `nw-test-core` ALL OK: quant resident vs tiled(16) 7.36e-07 … 8.75e-06, ops
  and attention (scores 6.31e-07, out 4.56e-07) OK.
- `nw-test-texattn` ALL OK.
- `nw-test-forward` qwen2.5-0.5B: CPU argmax 90 = GL argmax 90,
  max_rel 1.609e-05, ALL OK.
- `nw-test-gen` qwen2.5-0.5B, 8 tokens: batch and incremental identical
  (`90 16 92 47822 17 31716 374 279`); 0.05 vs 0.25 tok/s; ALL OK.
- `nw-test-partial` and `nw-test-kvt-blocks` OK.
- Tiny-Moe Q4_K_M, 16 tokens: GPU vs CPU text identical
  (`10. ↨so, if you want to find the area of`), GPU 16.61 s (0.96 tok/s) vs
  CPU 4.85 s (3.30 tok/s). Correct, not faster.

Fixture caveat: the harnesses use tokens {400,1200,9000}; Tiny-Moe's vocab is
4096, so those run on the 0.5B (vocab 151936). The Tiny-Moe run is the
real-model check; the 0.5B is the harness check.

Coverage: the floor is GL 3.3 and the GT 335M is exactly that. Maxwell
(compute 5.0+) shares the texture path and is above the floor; no Maxwell host
is attached. The 0.5B fits under the texture path; BAR1 256M is the PCIe
aperture, not VRAM.

Next: power up a Maxwell host and run the same battery; then the throughput
gate (pre-Pascal auto-select or texture-loop profile). Raw:
`results/machines/M11x-R2-Fermi-20261209/` (remote), summary copied to
`runs/fermi/`.

## 2026-12-09 — LFM3 tokenizer fixed; architecture is the gate

The LFM3 tokenizer was the first blocker: the engine rejected
`pretokenizer 'lfm2'`. Ported the llama.cpp Llama-3 split (`\p{N}{1,3}`
digit grouping), whole-word `ignore_merges`, and the BOS prepend (124894) in
core/tokenizer.cpp/.h; test_tokenizer gained a `--text` id dump. Validated
against the HF tokenizer.json on six prompts (contractions, space-before-
punctuation, repeated spaces, 1999/2024, café/naïve/🙂): all IDs match. Remote
build passes; remote nw-test-tok prints 124894 597 5205 302 3980 355.

Second blocker: the LFM3 architecture. It is a hybrid: shortconv-only blocks
0/1/3/.../23 and attention blocks 2/4/.../22 (attn_q/k/v/output, q/k norm,
attn_gate); shortconv blocks have shortconv.in_proj/conv/out_proj and no
attention. The engine's llama forward requires attention in every block and
fails on `blk.0.attn_output.weight`. The engine core has no LFM arch; llama.cpp
has lfm2/lfm2moe but no lfm3 (8be759e6f). Testing LFM3 needs an LFM3 hybrid
arch port (shortconv causal conv l_cache 7 + attention blocks with head_dim
128, GQA, sliding window, QK norm/gate), or a llama-arch LFM3 variant.

Not a tokenizer failure; the model load is. Next: implement the LFM3 hybrid
arch, or test qwen2.5-1.5B on the Fermi as a supported larger-model data point.

## 2026-12-09 — LFM3 hybrid forward works; root cause was the transposed shortconv kernel

Implemented the LFM3 hybrid loader/forward (`load_lfm3`/`run_range_lfm3`,
uncommitted) and fixed the last blocker: `shortconv.conv.weight` is stored in
the GGUF as `[K][hidden]` (ne0=7, ne1=2048; memory = hidden rows of K), but
the loader treated `dims[0]` as the row count and built a `[7][2048]` host
kernel — a transpose of the depthwise weights. 13 of 24 blocks are conv, so
the model emitted plausible but degenerate text. The loader now builds
`[hidden][K]` (`conv_layout=0`, `conv_k=K`) from `ne1` rows of `ne0`.

Evidence:
- Fixed engine logits on `124894 597 5205 302 3980 355` vs the HF
  `LiquidAI/LFM3-1.7B-Base` loaded with the same GGUF tensors: cos 0.966 on
  the common 127999 logits, same argmax (4741) and top-5 tokens; generation
  is coherent ("Paris, and it is known for the Eiffel Tower...", and "Once
  upon a time" -> a village story) on CPU and GL (GL ~26 tok/s).
- `nw-test-forward` now takes token ids from argv (it hardcoded
  {400,1200,9000} and ignored them — that fake "constant embedding" was a
  test artifact). Token 1 vs 100000 now give different logits (argmax 24 vs
  22), CPU/GL agree to ~1e-6.
- Q6_K dequant was NOT the bug: engine `dequant_one` matches the ggml
  reference exactly (0 mismatches); the earlier norm 1e14 / cos 0.0084
  readings were test-harness artifacts (hardcoded tokens, buggy numpy
  indexing). Do not re-litigate the Q6_K path without the harness fixed.
- `nw-test-core` ALL OK; qwen2.5-0.5b control unchanged.

Regression test: `nw-test-lfm3 <gguf> [expected_argmax]` (core/test_lfm3.cpp,
build target in build.sh --all) loads a real LFM3 GGUF, runs the Paris prompt
on CPU/GL, and fails if the argmax != 4741 (Q4_K_M sentinel) or devices
disagree. Q4_K_M passes (CPU=GL argmax 4741, max_rel 7.3e-07); the
Uncensored-AD Q4_K_M file also passes (argmax 4741, max_rel 5.044e-07) and
generates coherently ("Paris. Statement: ..." at 25.74 tok/s on GL). A
transposed conv kernel regresses the argmax to 278, so this guards the fix.
`nw-test-core` ALL OK; qwen2.5-0.5b control still passes (argmax 90,
max_rel 4.8e-06) after the rebuild.

Commits pushed: fc20fa8 (conv fix), 379930a (log), 4489c15 (regression test
+ gguf-py enum comment), 442720b (layer-pattern comment).

## 2026-12-09 — tokenizer round-trip label (false LOSSY on BOS-prepended tokenizers)

`nw-gen` printed "round-trip LOSSY" for LFM3 because the engine prepends BOS
124894 and `tok.decode(ids)` renders it as `<|startoftext|>`, so the decoded
string never equaled the prompt even though the ids were correct. The check
now strips the leading BOS (from `tokenizer.ggml.bos_token_id`) and compares
`decode(content) == prompt` plus `encode(decode(content)) == ids`. LFM3 and
qwen2.5 both report exact; the check is now a true id round-trip, not a string
equality.

## 2026-12-10 — CUDA backend: LFM3 forward on NVIDIA sm_75

Added `core/cuda_device.cu` (`CudaDevice`: gemv/gemv_acc over dequantized fp32
resident weights, rmsnorm, qk_norm, softmax/softmax_rows, silu/mul/silu_mul,
rope, attention, copy/set/get) + `make_cuda_device()` in `engine.h`. Built and
validated the GPU path: CPU-vs-CUDA logits cos 1.0000000000 / top1 match at
L=1, L=16, L=64 (and vs the HF `LiquidAI/LFM3-1.7B-Base` oracle at L=64/424,
cos ~0.9999998, top1 match). The block-0 divergence was a real bug, not a
kernel: the base `Device::silu_mul` default composes `silu(gate,out)` then
`mul(out,up,out)` with `out` aliased as both input and output, and the CUDA
elementwise `mul` misreads that alias (block-0 hid1, cos ~0.90) while the
individual `silu`/`mul` pass. Fixed by overriding `CudaDevice::silu_mul` with
a fused kernel (no alias). Wired into the build: `core/build.sh --cuda`
(nvcc `-arch=sm_75` + cudart) and `core/test_cuda_logits.cpp` (runs CPU and
CUDA forwards, prints cos/maxdiff/top1, PASS/FAIL exit); `--all` builds it too
(guarded on nvcc). Full `--all` build clean (exit 0), CPU default path
unaffected.

Commits pushed: a3d50ca (CUDA backend), 0a39b0d (build.sh --cuda + test).