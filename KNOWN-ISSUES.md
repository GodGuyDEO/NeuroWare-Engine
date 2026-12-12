# Known issues

Pre-existing issues. None block a release tag unless noted.

## `test-forward-block` hangs (pre-existing)

`core/test_forward_block.cpp` (model-free forward block-tier test) prints
`explicit evict/prefetch block 0/1/2: max_rel=0` and then stalls with no further
output (hangs past block 3+). It reproduces at clean HEAD (verified by stashing
the working-tree changes, rebuilding, and running: it builds and hangs at HEAD
too), so it is **not** introduced by the current working-tree changes. Cause not
yet investigated.

The other paths (forward, gen, CUDA logits, CPU logits, bench, KV-cache, tokenizer)
are unaffected. This test is not blocking the current tag; a plain `v1.0.0` should
wait until it is fixed or explicitly accepted as known.