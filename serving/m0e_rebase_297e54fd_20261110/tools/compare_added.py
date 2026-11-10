"""Compare the added lines of two patches file by file, with an old->new path map for moved base files.

usage: python3 -I -B compare_added.py <old patch> <new patch>
Prints, per file, whether the sequence of '+' lines is identical, and a unified diff of the added lines where not.
Exit 0 always (a report); the caller reads the output."""
import difflib, re, sys
MOVED = {"python/sglang/srt/layers/muse_spark_fp4_moe.py": "python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py",
         "python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py": "python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py"}
def added(path):
    out, cur = {}, None
    for ln in open(path, encoding="utf-8").read().splitlines():
        m = re.match(r"^diff --git a/(\S+) b/(\S+)$", ln)
        if m: cur = m.group(2); out[cur] = []; continue
        if ln.startswith("+++") or ln.startswith("---"): continue
        if cur and ln.startswith("+"): out[cur].append(ln[1:])
    return out
a, b = added(sys.argv[1]), added(sys.argv[2])
a = {MOVED.get(k, k): v for k, v in a.items()}
for k in sorted(set(a) | set(b)):
    if a.get(k) == b.get(k):
        print(f"IDENTICAL {len(b[k]):5d} added lines  {k}")
    else:
        print(f"DIFFERENT {len(a.get(k) or [])}->{len(b.get(k) or [])}  {k}")
        for d in difflib.unified_diff(a.get(k) or [], b.get(k) or [], lineterm="", n=0):
            print("    " + d)
