# M11x R2 — Fermi GT 335M: engine core run

- Date: 2026-12-09 (box UTC 2026-12-09 03:44)
- Host: Dell M11x R2, Intel Core i5-520U (4 threads, 1.07 GHz), 7.6 Gi RAM
- GPU: NVIDIA GT215M [GeForce GT 335M] (PCI 01:00.0), GF106/Fermi, compute 2.1
- Driver: nouveau + Mesa 26.1.6, headless, /dev/dri/card1 = NVA3
- Build on target: `sh core/build.sh --all` -> exit 0, 13 targets + libnwkvshim
- Run mode: `NW_GL_DEVICE=1 NW_GL_FORCE=texture` (pin the Fermi, force the GL 3.3 texture route)
- Device: `GL(texture) egl=1 [Mesa / NVA3 / 3.3 (Core Profile) Mesa 26.1.6-1~bpo13+1]`
- Verdict: the core runs on Fermi. 6/6 checks pass and outputs agree with CPU. Not a throughput win.

## Checks

| # | Check | Result |
|---|---|---|
| 1 | `nw-test-core` | ALL OK. Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K resident vs tiled(16): 7.36e-07 … 8.75e-06. CPU and GL rmsnorm/softmax/silu/add/mul OK. Attention scores 6.31e-07, out 4.56e-07, negctl 0.0653. |
| 2 | `nw-test-texattn` | ALL OK: rope, attn_scores_mh, softmax_rows, attn_vsum_mh, copy, gemv_acc, silu_mul. |
| 3 | `nw-test-forward` qwen2.5-0.5B | CPU argmax 90 = GL argmax 90, `max_rel=1.609e-05`, ALL OK. Full 24-layer Qwen2 forward on the Fermi. |
| 4 | `nw-test-gen` qwen2.5-0.5B, 8 tokens | batch `90 16 92 47822 17 31716 374 279` = incremental, identical. 0.05 vs 0.25 tok/s (batch is the slow O(n^2) path). ALL OK. |
| 5 | `nw-test-partial` | OK: resident and evicted cases, max_rel 0. |
| 6 | `nw-test-kvt-blocks` | OK: resident=4 archived=3 evicts=4 prefetches=1 written=236. |
| 7 | Tiny-Moe Q4_K_M, 16 tokens, real model | GPU vs CPU scalar text identical (`10. ↨so, if you want to find the area of`). GPU 16.61 s (0.96 tok/s) vs CPU 4.85 s (3.30 tok/s). Correct, not faster. |

Raw files are alongside this summary in `results/machines/M11x-R2-Fermi-20261209/`.

## Fixture caveat

`nw-test-forward` and `nw-test-gen` use the fixed token set `{400, 1200, 9000}`.
Tiny-Moe's vocabulary is 4096, so token 9000 is out of range and those two
harnesses are run on the 0.5B (vocab 151936), not on Tiny-Moe. The Tiny-Moe
number is the real-model generation check; the 0.5B is the harness check. This
is a fixture mismatch, not an engine failure.

## Coverage and performance

- Effective floor is GL 3.3 core; the GT 335M is exactly that. Fermi uses the
  texture path; the compute rung (4.3+) is unavailable on Fermi.
- Maxwell reports 4.5/4.6 and is above the floor; it shares the texture path
  (and the 4.3 compute rung). No Maxwell host is attached, so Maxwell is
  documented, not runtime-tested here.
- The 0.5B fits in the card's VRAM under the texture path. The 256M BAR1 is the
  PCIe aperture, not VRAM.
- Correct but slow for this tiny model on a 1.07 GHz 4-thread CPU: 0.96 vs 3.30
  tok/s. The GPU route is a portability proof, not a throughput claim. The next
  lever is a pre-Pascal auto-select / texture-loop profile, not correctness.

## Next

Power up a Maxwell host (or a pre-Pascal Pascal/Kepler box with 4.3+ for the
compute rung) and run the same battery with `NW_GL_DEVICE=<index>`. Then decide
the throughput gate: pre-Pascal auto-select, texture-loop profile, or leave the
explicit `NW_GL_FORCE` switch.