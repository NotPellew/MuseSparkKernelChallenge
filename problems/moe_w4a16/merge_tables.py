"""Per bs, compare FULL best/dflt ratios across tuning logs and print the merged [table] (best ratio per bs).
usage: python merge_tables.py log1 [log2 ...]   (each log must contain 'bsN experts=... FULL dflt=X | t:choice ...' and [table])"""
import ast, re, sys
best = {}
for path in sys.argv[1:]:
    txt = open(path).read()
    tl = [l for l in txt.splitlines() if l.startswith("[table] ")]
    if not tl:
        print(path, "no table"); continue
    table = ast.literal_eval(tl[-1][8:])
    for l in txt.splitlines():
        m = re.match(r"bs(\d+) experts=\S+ FULL dflt=([\d.]+) \| ([\d.]+):", l)
        if m:
            bs, d, b = int(m.group(1)), float(m.group(2)), float(m.group(3))
            # the table entry is the best FULL (or dflt if nothing beat it)
            r = min(b, d) / d
            print(f"{path.split('/')[-1]:40s} bs{bs:<4} dflt {d:7.1f} best {b:7.1f} ratio {r:.3f}")
            if bs not in best or r < best[bs][0]:
                best[bs] = (r, table[bs], path.split('/')[-1])
print("[table] " + repr({b: v[1] for b, v in sorted(best.items())}))
for b, v in sorted(best.items()):
    print(f"  bs{b}: ratio {v[0]:.3f} from {v[2]}")
