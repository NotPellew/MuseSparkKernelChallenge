import sys, torch
from collections import Counter
from pathlib import Path
pt = Path(sys.argv[1])
for s in ["s10on", "s10off", "s10def", "s9on", "s9off", "s8d", "s8doff", "s9onB"]:
    out = []
    for cs in ["S8", "S9", "U9", "S16", "U16", "S16F"]:
        f = pt / f"{s}__{cs}.pt"
        if not f.exists(): continue
        d = torch.load(f, map_location="cpu", weights_only=False)
        p = Counter((str(c.get("path")), str(c.get("o1")), str(c.get("rr"))) for c in d["eager"])
        out.append(f"{cs}:" + ";".join(f"{k[0][:18]}|o1={k[1]}|rr={k[2]} x{v}" for k, v in p.items()))
    print(f"{s:7s} " + "  ".join(out))
