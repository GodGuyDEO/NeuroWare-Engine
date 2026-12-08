# Qwen3.5-9B hybrid port — architecture map

Status: map and parser check only. `Forward::load` still assumes the dense
llama block layout and fails at `blk.0.attn_output.weight`: 24 of the 32
blocks are GDN (linear-attention/recurrent) and have no attention output
projection. The 8 full-attention blocks use a different q/k head shape
than the current loader assumes. This is an architecture port, not a
tensor-name fix.

The inspection tool (`core/test_qwen35_inspect.cpp`, built by
`build.sh --all`) reads the GGUF with the engine's own parser and prints
the block map and per-block tensor shapes.

## Block map (9B and 4B; both 32 blocks, `full_attention_interval=4`)

GDN (24): 0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22,
24, 25, 26, 28, 29, 30

Full attention (8): 3, 7, 11, 15, 19, 23, 27, 31

Both models share the map. 4B: n_embd 2560, ffn 9216. 9B: n_embd 4096,
ffn 12288. 16 query heads, 4 KV heads, rope base 1e7.

## 9B tensors

GDN block (e.g. blk.0):

| tensor | shape | meaning |
|---|---|---|
| `attn_qkv.weight` | 4096x8192 | fused q/k/v in-projection: q 2048 (16 groups x 128), k 2048, v 4096 (32 heads x 128) |
| `attn_gate.weight` | 4096x4096 | output-gate input z |
| `ssm_alpha.weight` | 4096x32 | alpha/dt projection |
| `ssm_beta.weight` | 4096x32 | beta projection |
| `ssm_conv1d.weight` | 4x8192 | depthwise causal conv, kernel 4 |
| `ssm_out.weight` | 4096x4096 | output projection |
| `ssm_norm.weight` | 128 | gated-norm weight |
| `ssm_a` | 32 | -A_log per time-step rank |
| `ssm_dt.bias` | 32 | dt bias |

Attention block (e.g. blk.3):

| tensor | shape | meaning |
|---|---|---|
| `attn_q.weight` | 4096x8192 | q = 16 x 512 |
| `attn_k.weight` | 4096x1024 | k = 4 x 256 |
| `attn_v.weight` | 4096x1024 | v = 4 x 256 |
| `attn_output.weight` | 4096x4096 | output projection |
| `attn_q_norm.weight` | 256 | QK norm per 256 slice |
| `attn_k_norm.weight` | 256 | QK norm per 256 slice |

So q head_dim is 512 while k/v head_dim is 256, and the norms/rope are
sized for the 256 slice. The current loader derives one `head_dim` from
the Q tensor and assumes k/v use it; that assumption is wrong here.

## GDN block math (from llama.cpp `src/models/qwen35.cpp` and
`ggml/src/ggml-cpu/ops.cpp`)

Per GDN block, after `attn_norm`:

1. `qkvz = x @ attn_qkv^T` (8192) and `z = x @ attn_gate^T` (4096).
2. `alpha = x @ ssm_alpha^T` (32), `beta = x @ ssm_beta^T` (32);
   `beta = sigmoid(beta)`.
3. `gate = softplus(alpha + ssm_dt) * (-exp(ssm_a))` (per rank, per token).
4. Causal depthwise conv1d (kernel 4, groups=8192) over the 8192 qkv,
   then SiLU.
5. Split the convolved qkv into q (2048), k (2048), v (4096); L2-normalize
   q and k per head.
6. State `S` is `[128, 128, 32]` per sequence (128 state size, 32 v heads).
   Per token, per v head:
   - `S *= exp(gate)` (gate is per state dim for KDA, scalar otherwise);
   - `delta = (v - S k) * beta`;
   - `S += k * delta^T`;
   - `out = S q / sqrt(128)`.
7. Gated RMS norm of the GDN output with `z` (`ssm_norm`), reshape to
   4096, then `ssm_out`.
8. Residual add; then `ffn_norm`, the gated-SiLU FFN, residual add.

The engine's existing attention/FFN/RMSNorm/RoPE primitives cover steps
8 and the 8 attention blocks; the GDN block is new work (conv1d, the
delta-rule recurrence, the per-rank gate/beta projections, the gated
norm).

## Memory implication (this is the part that touches the RCE manager)

The 8 attention blocks have a normal K/V cache: the block tier, host
archive, prefetch, evict and partial recompute all apply. The 24 GDN
blocks do not: their state is a recurrent `[128,128,32]` matrix per layer
(2 MiB/layer, ~48 MiB for the 9B) plus a `[3,8192]` conv state, both
per sequence and shared across the whole prefix. They are not per-block
KV that can be evicted and rebuilt from a text archive.

So the manager needs a third memory class: attention KV blocks (evictable,
prefetchable, partially recomputable) vs GDN recurrent state (snapshot or
checkpoint). Recalling a GDN block is not a KV recall; it is a
snapshot/restore or a recompute from the last recurrent checkpoint. The
partial-recompute work carries over unchanged to the 8 attention blocks.

## Plan

1. **4B reference forward (CPU).** Same hybrid map, 2560 hidden; use the
   engine's Gguf/CpuDevice primitives. Validate the token stream and
   top-k against llama.cpp on the 4B. This isolates the GDN math before
   touching the 9B.
2. **Engine integration.** Block-type dispatch (GDN vs attention), the GDN
   layer, conv/recurrent state, separate q/kv head dims and the
   partial-rope path. Keep the attention block tier unchanged.
3. **9B on the 2080 Ti** (22 GB, full offload) and a decode/prefill
   benchmark against llama.cpp.
4. **RCE manager.** Add the recurrent-state memory class and snapshot
   policy; decide whether GDN blocks stay resident or checkpoint.
5. Re-run the partial-recompute suite on the 9B attention blocks.

Caveat: the exact rope section/partial-rotation semantics and the q-norm
512/256 split need one more pass against the llama.cpp weight loading
before step 2. The 4B reference in step 1 is where that gets pinned down.