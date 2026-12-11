# NeuroWare Engine — KV tier status

Last updated: 2026-12-06

Two KV tiers live in `core/forward.h` (`Layer`): the original **FIFO** tier and a
**block-structured** tier added for the rolling-context work. Both are exercised by
the same synthetic-model tests; the block tier is now numerically identical to FIFO
on a real model.

## Tier v1 — FIFO (baseline)

Resident position-major slab (`k_slab`/`v_slab`) plus a host archive
(`host_k`/`host_v`). When the window is full the oldest slot is copied to the
archive and the window shifts left. One device copy per tensor per position; the
host only ever sees the evicted slot. This is the reference path the block tier
must match.

## Tier v2 — block KV (structured)

KV is cut into fixed blocks (`block_size`, default 64). A block is resident (in the
slab) or archived (in the host). Allocation is at the tail; eviction moves the
oldest non-pinned block to the archive and shifts the survivors left by block
granularity; `block_prefetch` moves an archived block back. `block_pin` /
`block_unpin` protect blocks (used by `recompute_block`). The current block is the
open one at the tail; its unwritten tail is never attended to.

### Invariants (do not break these)

- `block_written` = **allocated** tokens in the resident slab prefix. It includes
  the unwritten tail of the block being filled.
- `block_valid` = **written** tokens resident. This is what `kvt_valid()` returns
  and what the attention kernels read. Attention must never use `block_written`.
- `kvt_advance` increments both `write_pos` and `block_valid`.
- `block_evict` subtracts the evicted block's `tokens` from both `block_valid` and
  `block_written` (it is never the open, partially written block).
- `block_prefetch` adds the block's `tokens` to both `block_written` **and**
  `block_valid` (the block was removed from both on eviction; the restored KV
  must be attended to, not just resident).
- `block_begin` always allocates the **full block capacity** (`bend - bstart`),
  never truncated to the remaining range. A truncated last prefill block cannot be
  continued by decode. The tail is skipped logically by `block_valid`.
- The slab is block-granular: `resident_tokens` should be a whole number of block
  sizes. A block larger than the window cannot be allocated.
- `block_evict` refuses the open block while it is partially written; a fully
  written open block may be evicted.

### Environment

| variable | meaning |
| --- | --- |
| `NW_KV_BLOCKS=1` | enable the block tier (default: FIFO) |
| `NW_KV_BLOCK=N` | block size in positions (default 64) |
| `NW_KV_WINDOW=N` | resident window in positions (default 2048; `0` = full ctx) |

Block mode requires a window (it evicts in block units). `NW_KV_WINDOW=0` resolves
to the full context, not an empty slab.

### recompute_block(start)

Deterministic rebuild of the tier from the token history up to the block starting
at `start`: resets the layers, re-runs the prefix through the block tier, and pins
that block. Tokens after the block are not re-run; the caller re-feeds them. Used
to validate that a rebuilt block matches the original forward.

## Verification

- `core/test_kvt_blocks.cpp` — block primitives (alloc/evict/prefetch/pin,
  ordering, pinned blocks surviving a full-window insert).
- `core/test_forward_block.cpp` — block vs FIFO logits on a synthetic 2-layer
  model: named cases plus a sweep of 788 (sequence, block, window) combinations,
  full window and sliding windows, including the recompute/re-feed path. All
  `max_rel=0`.
- Both clean under ASan+UBSan (788-case sweep included).
- Real model: `qwen2.5-1.5b-instruct-q4_k_m`, greedy, identical seed — block
  16/32/64/128 matches FIFO token-for-token on a ~457-token prompt, full context
  (GL device).
- Windowed (GL, 220-token prompt, `NW_KV_WINDOW=128`): the FIFO reclaim shift
  fix removed a real degeneration — before the fix, FIFO w128 repeated the
  prompt's opening while w256 (no eviction) was fine. After the fix, FIFO w128
  and block16 w128 produce the same continuation; block32/64 w128 produce
  coherent alternative branches because the block window is whole-block-granular
  (it keeps the last N blocks, so with a partial tail block the exact last 128
  positions are 4–36 short). No tier degenerates; the difference is the documented
  block-granular window, not lost/shifted KV.

Known limits: block-granular eviction wastes up to `block_size - 1` slots, and
with a partial tail block the effective window is the last whole blocks (short by
up to `block_size - 1` positions at the front), so windowed block output can
differ from the exact FIFO window by that much while remaining coherent; the
window must be block-aligned for exact sliding-window semantics. If every block
is pinned, allocation fails (`block begin failed`) rather than silently dropping
data. The block ops are device-copy based (no GL tiling yet), so they work on the
CPU and GL devices but are not yet fused kernels.

## External KV manager (RCE) — shim and the contiguous-window constraint

`core/nwkv_shim.cpp` (`build.sh --all` -> `/tmp/libnwkvshim.so`) exposes a small C
boundary over `Forward` so the RCE's Python KV manager
(`rce/kv_neuroware.py`) can drive the real block tier: ensure/prefetch/
recompute/evict by block start, residency and block lists, resident/archive
bytes, encode/decode, and greedy generate. The manager builds token blocks at
the engine's block size so one manager block is one engine block.

The block tier is a forward-only contiguous window: the slab holds the last
`NW_KV_WINDOW` tokens and the host archive holds everything older. That is not
the simulator's arbitrary resident set. Prefetching a block outside the live
window would evict the recent tail, so the adapter routes such recalls to an
assembly recompute (reset and re-prefill the target plus the blocks after it),
which is the contract's "recompute from the text archive" for a block outside
the window. In-window prefetch/evict are byte-exact restores (regression-tested
against FIFO logits).

Fix note (2026-12-06): `block_prefetch` incremented `block_written` but not
`block_valid`, so a prefetched block was resident but not attended to and the KV
diverged from FIFO. Now increments both; covered by the C++ explicit
evict/prefetch test and the real-model adapter test.

### Real-manager recall benchmark (2026-12-06)

`rce/benchmark_neuroware.py` runs the RCE loop against the shim: 24 x 64-token
blocks (1536), hot window 8, target at block 14 (outside the hot), recall rebuilds
the assembly target + the 9 blocks after it (640 tokens). Recall is correct
(target resident; the deterministic double answers "The throttle limit is 82
percent of nominal flow."); the miss control is correct ("I don't know." without
recall). Real assembly recompute 22.536 s (~28 tok/s on GL). The simulator on the
same blocks: per-block recompute 0.048 s, assembly-sum 0.501 s (the simulator's
1831 tok/s placeholder vs the real GL prefill). The contiguous-window recall must
recompute the span target->tail, not one block; the simulator's per-block model
understates the assembly by the span (10x), and its cost model's per-block prefetch
choice is unavailable to the real window for a block outside the live window.
Evidence: `rce/runs/neuroware_recall_20261206T230354Z.json`.

### Real adapter wired into RCE.turn (2026-12-06)

`rce/neuro_adapter.py` (`NeuroWareAdapter`) + `rce/neuro_e2e.py` wire the real
shim into the RCE loop: the adapter resets the engine, prefills the
recalled+hot assembly and generates. `neuro_e2e` runs the spec + question with
recall_blocks 3 vs 0: the recall run evicted 4 / recalled 4 and the real 1.5B's
answer begins "The throttle limit is 82 percent of nominal flow."; the control
recalled 0 and answered "The throttle limit is 100%" (hallucinated, no 82). The
1.5B degenerates after the first sentence on greedy decode — a model limit, not
the wiring. The adapter re-prefills the whole assembly per turn; the rolling
hot-tail (append-only after the first turn) is the next optimization.
### Partial recompute (2026-12-08)

`Forward::recompute_block_keep_tail(start)` rebuilds one block in place from
the token history with the resident tail untouched, and restores `next_pos_`
to the prompt end (the old version reset it to the target boundary, so the
next token overwrote the first tail token). `nwkv_shim.cpp` exposes it plus
a last-position logits hook; `rce/kv_neuroware.py` adds
`NeuroWareKVBlockManager._can_partial` / `recompute_assembly_partial`:
prefetch an in-window target, rebuild it, keep the tail. The guard requires
room in the slab (`position + block <= window`) because prefetching a full
slab evicts the oldest blocks — exactly the context before the target — and
the rebuild would then run against a missing prefix; otherwise the manager
falls back to prefetch or assembly.

Validation: `core/test_partial_recompute.cpp` (resident and
evicted-target/tail-resident cases, synthetic 2-layer model, max_rel=0 on
target/hot/probe, position preserved; built by `build.sh --all`). Real
Qwen2.5-1.5B: the manager evicts a 64-token block with a 576-token resident
tail, prefetches and rebuilds it; the query logits before and after are
bit-identical (max_rel=0) and the position does not move. The benchmark's
in-window partial case is 2.515 s vs 20.461 s assembly on the same 1536-token
corpus (an earlier run reported 13.4 s; the 2.515 s figure is the
steady-state run). `tests/test_kv_neuroware.py::test_partial_recompute_preserves_kv`
covers it in the suite; all 34 RCE tests and the C++ suite pass.

Caveat: the GL shim backend is not deterministic across separate engine
instances at long context (two fresh engines doing the same 1536-token
prefill differ by ~0.5 max_rel). Compare KV before/after within one engine
instance, as the test does; cross-engine generation comparisons are only
meaningful at short context.

## Device coverage (2026-12-08)

The effective floor is **GL 3.3 core**, not 4.6: the ladder tries 4.6 → 4.3 →
3.3 hardware, then software, and the texture path runs on 3.3. Fermi's
documented ceiling is 3.3 (NVIDIA 195.36 exposed 3.3 to Fermi; nouveau reports
the GT 335M at 3.3.0 core), so Fermi is covered by the texture path. Maxwell
reports 4.5/4.6 and is covered by the 4.3 compute rung. Pre-3.3 (G8x/GT2xx)
remains unsupported (no GL 3.3).

Two portability fixes landed this cycle: the texture fallback now prefers a
hardware 3.3 context over the default display's llvmpipe, and GL entry points
resolve through the current context (eglGetProcAddress/wglGetProcAddress)
when libGL does not export them. Measured on an RTX 2080 Ti and T400: the
0.5B and 1.5B outputs are token-identical between the texture and compute
paths, and the C++ texture-path tests pass. The Fermi GT 335M is attached
and the core runs it (2026-12-09): pinned `NW_GL_DEVICE=1 NW_GL_FORCE=texture`,
`nw-test-core`, `nw-test-texattn`, `nw-test-forward` (0.5B, argmax 90,
max_rel 1.609e-05), `nw-test-gen` (batch=incremental), `nw-test-partial` and
`nw-test-kvt-blocks` all pass; Tiny-Moe 16-token GPU vs CPU text is identical
(0.96 vs 3.30 tok/s). Raw: `results/machines/M11x-R2-Fermi-20261209/`.
Maxwell is above the floor and shares the texture path but no Maxwell host is
attached, so it remains documented, not runtime-tested. The parked performance
gate stands: correct but not faster than CPU for a tiny model on this 1.07 GHz
host; on the 2080 Ti the texture path is 25–45x slower than compute.

## CUDA backend (2026-12-10)

A CUDA device path now exists alongside CPU/GL for LFM3: `core/cuda_device.cu`
(`CudaDevice`, dequantized-fp32 resident weights) + `make_cuda_device()` in
`engine.h`. Build/run: `sh core/build.sh --cuda <model.gguf> <ctx> <tok...>`
(nvcc `-arch=sm_75`, `CUDA_LIB` for cudart); `--all` builds it too (guarded on
nvcc). `core/test_cuda_logits.cpp` runs the forward on CPU and CUDA and prints
cos/maxdiff/top1 with a PASS/FAIL exit — the device-agreement gate. Validated
cos 1.0000000000 / top1 match at L=1/16/64, and vs the HF oracle at L=64/424
(cos ~0.9999998, top1 match). Fixed along the way: the base `silu_mul` default
aliases `out` as both input and output, which the CUDA elementwise `mul`
misread (block-0 hid1 diverged) — `CudaDevice::silu_mul` is now a fused
non-aliased kernel. Known limits: single-device (no multi-GPU pooling yet),
and it must clear the HF oracle, not just CPU agreement. Weights are
packed/native-quant by default (Q2_K/Q3_K/IQ4_NL/BF16 dequant on device);
`NW_NATIVE_QUANT=1` opts into the fp32 dequantized path.
