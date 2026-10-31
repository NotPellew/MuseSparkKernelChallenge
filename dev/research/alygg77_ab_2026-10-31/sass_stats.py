"""SASS op histogram of okc::moe_fused in a cubin dump (cuobjdump -sass). usage: python3 sass_stats.py <moe.sass>..."""
import collections, re, sys
for p in sys.argv[1:]:
    txt = open(p).read()
    for f in re.split(r"\n\s*Function : ", txt)[1:]:
        name = f.split("\n", 1)[0].strip()
        if "moe_fusedILb1" not in name: continue
        ops = re.findall(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)", f)
        c = collections.Counter(ops)
        print(p, f"total={len(ops)}", " ".join(f"{k}={c[k]}" for k in ("HGMMA", "PRMT", "LOP3", "SHF", "IMAD", "LDS", "STS", "SYNCS", "BAR")))
