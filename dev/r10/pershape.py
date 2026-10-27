"""Per-shape judge us of check status JSONs (okc status --json) and profile JSONs side by side.
usage: python3 pershape.py name=path.json ..."""
import json, sys
cols, rows = [], {}
for arg in sys.argv[1:]:
    name, path = arg.split("=", 1)
    d = json.load(open(path))
    if "result" in d:
        d = d["result"]
        recs = [r for r in d["records"] if r.get("event") == "benchmark"]
        prep = [r.get("prepare_s") for r in d["records"] if r.get("prepare_s") is not None]
    else:
        recs = d["benchmarks"]; prep = []
    cols.append(name)
    for b in recs:
        c = b["case"]; key = (c["load"], c["layer"], c["m"])
        rows.setdefault(key, {})[name] = (b["median_ns"] / 1000, b["baseline_ns"] / 1000)
    print(name, "speedup", d.get("speedup") or d.get("summary", {}).get("speedup"), "prepare_s", prep[:2])
print("%-10s %-9s %4s | %s | sgl" % ("load", "layer", "m", " ".join("%9s" % k[:9] for k in cols)))
loads = {}
for key, v in rows.items():
    print("%-10s %-9s %4d | %s | %.2f" % (key[0], key[1], key[2], " ".join("%9.2f" % v[k][0] if k in v else "      nan" for k in cols),
                                          next(iter(v.values()))[1]))
    for k in cols:
        if k in v:
            a = loads.setdefault((key[0], k), [0.0, 0.0]); a[0] += v[k][0]; a[1] += v[k][1]
import math
for k in cols:
    lg = [math.log(loads[(l, k)][1] / loads[(l, k)][0]) for l in sorted({l for l, kk in loads if kk == k})]
    print(k, "loads", " ".join("%s %.3f" % (l, loads[(l, k)][1] / loads[(l, k)][0]) for l in sorted({l for l, kk in loads if kk == k})),
          "geo %.4f" % math.exp(sum(lg) / len(lg)))
