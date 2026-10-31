"""Per-kernel judge-profile table (GPU time per kernel) for two judge .txt profiles, grouped into components.
usage: python3 kern_table.py <profile_a.txt> <profile_b.txt> [labelA labelB]"""
import re, sys
def comp(k):
    if "moe_fused" in k: return "moe"
    if "attn_kernel" in k: return "attn"
    if "sk2_kernel" in k or "gemm90" in k or "wide_kernel" in k or "gq_kernel" in k or "skinny" in k or "nvjet" in k or "qb_kernel" in k or "projection" in k or "gemm" in k.lower(): return "dense"
    return "glue"
def parse(p):
    out, cur = {}, None
    for line in open(p):
        m = re.match(r"profile \d+: (.*)", line)
        if m:
            c = m.group(1); load = re.search(r"load=(\w+) (\d+)", c); lay = re.search(r"layer=(\w)", c)
            cur = f"{load.group(1)[0]}{load.group(2)}{lay.group(1)}"; out[cur] = {"k": [], "busy": None}; continue
        if cur is None: continue
        m = re.match(r"(.+?)\s+([\d.]+) µs\s+[\d.]+%\s+(\d+)\s*$", line)
        if m: out[cur]["k"].append((m.group(1).strip(), float(m.group(2)), int(m.group(3))))
        m = re.match(r"total\s+([\d.]+) µs", line)
        if m: out[cur]["total"] = float(m.group(1))
        m = re.match(r"GPU busy.*?([\d.]+) µs", line)
        if m: out[cur]["busy"] = float(m.group(1))
    return out
if __name__ == "__main__":
    a = parse(sys.argv[1]); b = parse(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    for s in ["d1s","d1f","d16s","d16f","d32s","d32f","v1s","v1f","v16s","v16f","v32s","v32f"]:
        if s not in a: continue
        g = {}
        for k, t, n in a[s]["k"]: g[comp(k)] = g.get(comp(k), 0) + t
        print(f"{s}: total {a[s].get('total')} busy {a[s]['busy']} | " + " ".join(f"{c} {g.get(c,0):.1f}" for c in ("moe","dense","attn","glue")))
        for k, t, n in a[s]["k"]: print(f"    {t:6.1f} x{n} {k[:70]}")
