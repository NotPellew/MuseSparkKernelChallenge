import csv, sys, collections
f = sys.argv[1]
with open(f) as fh:
    r = csv.reader(fh); next(r); hdr = next(r)
    rows = [dict(zip(hdr, x)) for x in r if len(x) > 5]
def num(x):
    try: return float(x.replace(',', ''))
    except: return 0.0
cols = [h for h in hdr if h.startswith('stall_') and 'Not Issued' not in h]
def op(src):
    s = src.strip()
    if s.startswith('@'): s = s.split(None,1)[1]
    return s.split()[0]
agg = collections.defaultdict(collections.Counter)
for i, x in enumerate(rows):
    if 1025 <= i <= 2923 and int(num(x['Instructions Executed'])) == 79176:
        o = op(x['Source'])
        for c in cols: agg[o][c] += num(x[c])
tot = sum(sum(v.values()) for v in agg.values())
for o, s in sorted(agg.items(), key=lambda kv: -sum(kv[1].values()))[:16]:
    t = sum(s.values())
    print(f"{o:42s} {t/tot*100:5.1f}%  " + ", ".join(f"{c[6:]} {v/t*100:.0f}" for c, v in s.most_common(5) if v > 0))
