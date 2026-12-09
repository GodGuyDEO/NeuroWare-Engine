# Issue: Qwen3.5 GDN forward disagrees with llama.cpp (4B control)

Status: **open — GDN math not validated end-to-end.** The numpy reference is
now reconciled (transpose + strided) and the engine default mapping restored
to strided; layer 0 matches elementwise. The full-sequence top token is still
open. The attention/FFN path is close; the gated-delta-net recurrence is not.
Isolated with two tensor-zeroing controls.

This is the validation issue for the Qwen3.5 hybrid port. The architecture
map and block layout are in [`qwen35-port.md`](qwen35-port.md); this doc is
about why the forward does not yet match llama.cpp.

## What is being tested

`core/qwen35.cpp` implements a standalone CPU forward for the Qwen3.5 GGUF
arch (24 gated-delta-net blocks + 8 full-attention blocks). It is a
reference path, not the KV-block tier. The question: does its next-token
distribution match llama.cpp on the same GGUF?

Ground truth is llama.cpp (`~/llama.cpp-master`, `build75b`) served via
`llama-server /completions` with `logprobs:5`. The engine is
`core/test_qwen35_forward.cpp` (`/tmp/nw-test-qwen35-forward`).

Prompt (fixed for every number below): `The capital of France is`
(token ids `760 6511 314 9338 369`), greedy, single next token.

## Controls

`tools/qwen35-diag/zero_q8.py` copies a GGUF and zeroes one block type, so
the delta between two runs is attributable to one sublayer:

* `attnonly` — zero the 24 `blk.*/ssm_out.weight` (all GDN output). Only the
  8 full-attention blocks can answer.
* `gdnonly` — zero the 8 `blk.*/attn_output.weight` (full-attention output).
  Only the 24 GDN blocks can answer.

Both are 3,032,091,584-byte copies of the 4B Q4_K_M.

## Results

| model run | llama.cpp next token (logprob) | engine next token (logit) |
|---|---|---|
| full 4B | ` Paris` 11751 (-0.994) | does not match (see below) |
| attnonly | ` the` 279 (-1.882); top2: ` the` 279, `.` 13 | `.` 13 (11.829), ` the` 279 (11.323) |
| gdnonly, blocked `h/2` | ` Paris` 11751 (-2.843) | `egner` 166248 (-4.1997) |
| gdnonly, strided `h%16` | ` Paris` 11751 (-2.843) | 11751 = +2.2297, top ` ` 220 (9.276) |

### What is confirmed

1. **Geometry** (from GGUF metadata, not guessed): `ssm.state_size=128`
   (d_state), `ssm.group_count=16` (n_group), `ssm.time_step_rank=32`
   (n_v_heads), `ssm.inner_size=4096` (d_inner), `ssm.conv_kernel=4`. So
   q/k are 16×128, v is 32×128, conv width 8192. The engine's dimensions
   are right.

2. **The attention path is nearly correct.** On `attnonly` the engine's
   top-2 are the *same tokens* as llama.cpp's (`.` and ` the`), flipped
   order, ~0.5 logit apart. RoPE, the attention projections, the norms and
   the FFN are close. The large error is the GDN, not the attention.

3. **The blocked `h/2` GQA mapping is wrong.** It gives `egner` /
   -4.1997. The strided `h%16` mapping is much better (11751 at +2.2297)
   but still not the oracle's top token. The original engine default was
   strided; a later switch to blocked was a regression.

4. **The conv transposition is real but not sufficient.** The engine indexes
   `ssm_conv1d` as `[kernel][channel]` with the channel contiguous, but the
   GGUF stores it dims `[4, 8192]` with ne0=4 (kernel) fastest, i.e. the
   file order is `[channel][kernel]`. A numpy reference sweeping conv order,
   kernel order, GQA mapping, qkv split and head-major/minor for q/k/v/z
   found the best of 12+ configs (split, head-major, conv=file, krev1,
   strided) gives 11751 = **3.587**, argmax still not ` Paris`. So the
   conv fix moves the number but does not close the gap.

### What is not resolved

* No config tested makes 11751 the top on `gdnonly`, so the remaining error
  is in the shared recurrence math (decay, delta update, output) or a detail
  the sweep did not vary.
* **The numpy reference does not exactly mirror the engine.** For the same
  config it gives 1.404 where the engine gives 2.23. Until that is
  reconciled, the sweep's "best" (3.587) carries residual uncertainty.
* Unverified but plausible:
  * the exact `ggml_gated_delta_net` op (the model file only calls it) —
    decay ordering, delta update, output scale;
  * the form of `build_gdn_l2_norm` (unit-L2 vs unit-RMS — a √128 factor
    would change the delta dynamics);
  * llama.cpp's q/k/v views use a head stride equal to the full qkv dim
    (8192), which is not consistent with a contiguous `[q][k][v]` per token;
    the conv output layout may not be what the engine assumes.

## Follow-up 2026-12-08: numpy reference reconciled; blocked mapping was a regression

Two concrete defects found while re-running the layer-0 diff against the
single-token control (token 760, pos 0):

1. **The numpy reference contracted the state the wrong way.** It computed
   `out = S @ q`, but `S` is built as `outer(k, delta)`, i.e.
   `S[i,j] = k_i*delta_j` ([state, value]). The output must be `S^T q`:
   `S` is [state, value] and `q` is [state], so `S @ q` is the wrong
   contraction. The engine already did `S^T q`; the numpy was transposed.
   Fixed in `tools/qwen35-diag/gdn_layout.py` and `gdn_numpy.py`
   (`S[i][hh].T @ q[kh]`). This was the source of the "numpy 1.404 vs
   engine 2.23" discrepancy noted under *What is not resolved*.

2. **The engine's default GQA mapping was a regression.** Blocked
   `h*16/32` (pairs of v heads share a group) gives token 166248 `egner`
   on the gdnonly control. Strided `h%16` keeps 11751 in the top
   (logit 2.2297, top token 220). The original default was strided; a
   later switch to blocked was the regression. The engine now defaults to
   strided (`NW_QWEN35_GDN_GROUPS` unset or 0 = strided `h%16`; 1 =
   blocked).

Validation with the fixes (single token 760, pos 0, layer 0): the engine's
pre-norm `OUTH` matches the numpy for all 32 heads to <= 2e-6 (worst
relative 3.3% on a head with near-cancelling values), and the recurrence
scalars (alpha/beta/dt/a), q/k/v, conv and S all match elementwise. So the
engine's layer-0 GDN math is the same as the corrected numpy.

Still open: the full 5-token prompt does not yet reproduce the oracle top
token. Engine strided: top 220, 11751 at +2.2297. Corrected numpy strided:
top 86, 11751 at +2.324. Oracle: 11751 at -2.843. The layer-0 match is
exact, so the residual is in the multi-token/state-carry/conv path, the
post-norm rmsnorm conditioning (it divides by a tiny RMS and amplifies
float32 accumulation-order noise to O(1) in low-amplitude heads), or the
ggml_gated_delta_net / build_gdn_l2_norm form itself. The next step is the
line-by-line ggml diff in *What would close it*, not another layout sweep.

### ggml core diff (done 2026-12-08)

The engine's recurrence was diffed against the actual ggml CPU kernel
(`ggml/src/ggml-cpu/ops.cpp`, `ggml_compute_forward_gated_delta_net_one_chunk`)
and the model's preprocessing (`src/models/qwen35.cpp`, `build_gdn_l2_norm`).
They match exactly for the scalar-g path:

- decay: `S *= exp(g)`, `g = softplus(alpha + ssm_dt) * ssm_a` — the model
  computes `gate = softplus(alpha + ssm_dt) * ssm_a` and the kernel scales
  `S` by `exp(g_d[0])`.
- delta: `delta[j] = (v[j] - sum_i S[i][j] k[i]) * beta`, `beta = sigmoid(beta)` —
  the kernel's `(v_d[j] - dot(row j of S, k)) * beta_val` with `beta = sigmoid`.
- update: `S[i][j] += k[i] * delta[j]` (outer product `k outer delta`).
- output: `attn_out[j] = sum_i S[i][j] q[i] / sqrt(S_v)` — the kernel's
  `dot(row j of S, q) * (1/sqrtf(S_v))`, with `S_v = 128`.
- l2norm: `build_gdn_l2_norm` is `rms_norm(x, eps/n) * 1/sqrt(n) = x/||x||`,
  i.e. unit-L2 — the engine's q/k unit-L2.

The only ggml difference is the KDA vector-g path (`exp(g[i])` per state row,
g ne0 == S_v), which this model does not use (scalar g). So the engine's
GDN core is identical to ggml's. The residual is therefore not the core
form: it is the multi-token state carry (conv history / GDN state) or a
later-layer path (attention/FFN or ssm_out projection).

## Reproduction

```sh
# controls from the 4B
python3 tools/qwen35-diag/zero_q8.py Qwen3.5-4B-Q4_K_M.gguf /tmp/4b_attnonly.gguf attnonly
python3 tools/qwen35-diag/zero_q8.py Qwen3.5-4B-Q4_K_M.gguf /tmp/4b_gdnonly.gguf gdnonly

# llama.cpp oracle (one server at a time; ~3 GB each)
llama-server -m /tmp/4b_gdnonly.gguf -ngl 99 -p 18084 -t 32
curl -s -X POST http://127.0.0.1:18084/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":1,"temperature":0,"logprobs":5}'

# engine
/tmp/nw-test-qwen35-forward /tmp/4b_gdnonly.gguf "The capital of France is" 1 8
NW_QWEN35_GDN_GROUPS=0 /tmp/nw-test-qwen35-forward /tmp/4b_gdnonly.gguf "The capital of France is" 1 8
```

`NW_QWEN35_GDN_GROUPS=0` = strided `h%16`, `=1` = blocked `h/2`.

## How to build the numpy reference / sweep

```sh
# dump dequantized weights (skips the zeroed attention sublayer)
g++ -std=c++17 -O2 -fopenmp -I core core/engine.cpp tools/qwen35-diag/dump_weights.cpp \
    -o /tmp/dump_weights -ldl
/tmp/dump_weights /tmp/4b_gdnonly.gguf /tmp/w_gdnonly.bin /tmp/w_gdnonly.txt

# forward + sweep (conv order, kernel order, GQA mapping, qkv split, head layout)
python3 tools/qwen35-diag/gdn_numpy.py      # first sweep
python3 tools/qwen35-diag/gdn_layout.py     # layout/head sweep
```

The numpy reads `/tmp/w_gdnonly.bin` + `/tmp/w_gdnonly.txt` (hardcoded; point
them at your dump). It reuses the engine's dequantizer via `dump_weights.cpp`
so the weights match what the forward actually consumes.

## Files

* `core/qwen35.cpp`, `core/qwen35.h` — the GDN + gated-attention forward.
* `core/test_qwen35_forward.cpp` — the driver (`NW_QWEN35_LOGIT_TOKEN`,
  `NW_QWEN35_GDN_GROUPS`, `NW_QWEN35_EMBED_LAYOUT`).
* `core/engine.cpp`, `core/engine.h` — the `WeightMatrix::deq` CPU fast path
  (built once, reused by the CPU gemv; verified on qwen2.5-1.5B:
  argmax 698, logit 13.8431, device agreement 2.652e-06, ALL OK).
* `tools/qwen35-diag/` — `zero_q8.py`, `dump_weights.cpp`,
  `gdn_numpy.py`, `gdn_layout.py`, `README.md`.

## What would close it

A line-by-line diff of the engine's GDN against `ggml_gated_delta_net` and
`build_gdn_l2_norm`, with the numpy reconciled to the engine so the sweep
is trustworthy. Then re-run the three controls.