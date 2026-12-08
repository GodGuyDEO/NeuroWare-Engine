import os, sys, shutil
from gguf import GGUFReader

src = os.path.expanduser("~/NeuroWeaver/models/Qwen3.5-4B-Q4_K_M.gguf")
dst = sys.argv[1]
mode = sys.argv[2]  # "attnonly" (zero GDN ssm_out) or "gdnonly" (zero attn output)

r = GGUFReader(src, "readonly")
tensors = {t.name: t for t in r.tensors}

def is_gdn(i):
    # GDN blocks are those with ssm_a; attention at 3,7,11,...
    return ("ssm_a" in tensors and f"blk.{i}.ssm_a" in tensors)

targets = []
for i in range(32):
    p = f"blk.{i}."
    if mode == "attnonly" and f"{p}ssm_out.weight" in tensors:
        targets.append(f"{p}ssm_out.weight")
    elif mode == "gdnonly" and f"{p}attn_output.weight" in tensors:
        targets.append(f"{p}attn_output.weight")

shutil.copyfile(src, dst)
with open(dst, "r+b") as f:
    for name in targets:
        t = tensors[name]
        f.seek(t.data_offset)
        f.write(b"\x00" * t.n_bytes)
print("zeroed", len(targets), "tensors ->", dst)