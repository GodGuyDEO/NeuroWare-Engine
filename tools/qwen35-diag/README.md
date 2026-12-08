# Qwen3.5 GDN diagnostic tools

Reproduce the Qwen3.5 forward validation in
`docs/qwen35-gdn-issue.md`. Everything here is CPU-only and reads a GGUF
plus a llama.cpp oracle.

## Pipeline

1. **Make a control** — zero one block type so a sublayer's contribution is
   isolatable:
   ```sh
   python3 zero_q8.py Qwen3.5-4B-Q4_K_M.gguf /tmp/4b_gdnonly.gguf gdnonly
   python3 zero_q8.py Qwen3.5-4B-Q4_K_M.gguf /tmp/4b_attnonly.gguf attnonly
   ```
   `gdnonly` zeroes the 8 `blk.*/attn_output.weight` (only GDN can answer);
   `attnonly` zeroes the 24 `blk.*/ssm_out.weight` (only attention can).

2. **Dump dequantized weights** with the engine's own dequantizer (so the
   numpy sees the exact numbers the forward consumes):
   ```sh
   g++ -std=c++17 -O2 -fopenmp -I ~/NeuroWare-Engine/core \
       ~/NeuroWare-Engine/core/engine.cpp dump_weights.cpp -o /tmp/dump_weights -ldl
   /tmp/dump_weights /tmp/4b_gdnonly.gguf /tmp/w_gdnonly.bin /tmp/w_gdnonly.txt
   ```
   This skips the zeroed attention tensors; it writes a raw float32 blob plus
   a `name<TAB>K<TAB>N<TAB>offset` manifest.

3. **Run the numpy forward / sweep** (takes the manifest path; the `.bin`
   is derived from it):
   ```sh
   python3 gdn_numpy.py  /tmp/w_gdnonly.txt    # conv order / kernel order / GQA mapping
   python3 gdn_layout.py /tmp/w_gdnonly.txt    # qkv split / head-major-minor
   ```

4. **Oracle**: serve the control with llama.cpp and read the top-5 logprobs:
   ```sh
   llama-server -m /tmp/4b_gdnonly.gguf -ngl 99 -p 18084 -t 32
   curl -s -X POST http://127.0.0.1:18084/completions -H 'Content-Type: application/json' \
     -d '{"prompt":"The capital of France is","max_tokens":1,"temperature":0,"logprobs":5}'
   ```

## Files

* `zero_q8.py` — zero `ssm_out` (attnonly) or `attn_output` (gdnonly) tensors
  in a GGUF copy.
* `dump_weights.cpp` — dump dequantized weights via the engine's
  `dequant_element`, skipping the zeroed attention sublayer.
* `gdn_numpy.py` — numpy GDN-only forward (embedding → 24 GDN + FFN-only
  attention layers → norm → tied unembedding); sweeps conv/kernel/GQA.
* `gdn_layout.py` — sweeps qkv split, head-major/minor, and the same conv/mapping.
* `test_prompt.cpp` — engine `Forward` driver: prints token ids + top-5 for a
  prompt on any Qwen2/Qwen3.5 GGUF.
* `test_deq.cpp` — prints a tensor's dequantized elements plus raw block bytes
  and type, to check the dequantizer against the raw GGUF.

## Notes

* The numpy reads `/tmp/w_gdnonly.bin` + `.txt` by default; pass the manifest
  as `argv[1]`.
* The weights in the dump must come from the **same** control file you test
  against the oracle, or the numbers are meaningless.
* The numpy does not exactly mirror the engine (see the issue); use it to
  search configurations, then confirm any winner in the engine binary.