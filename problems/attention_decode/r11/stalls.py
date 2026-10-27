import csv, sys, collections
f = sys.argv[1]
with open(f) as fh:
    r = csv.reader(fh); next(r); hdr = next(r)
    rows = [dict(zip(hdr, x)) for x in r if len(x) > 5]
def num(x):
    try: return float(x.replace(',', ''))
    except: return 0.0
cols = [h for h in hdr if h.startswith('stall_') and 'Not Issued' not in h]
def region(lo, hi, ex=None, name=""):
    s = collections.Counter(); n=0
    for i, x in enumerate(rows):
        if lo <= i <= hi and (ex is None or int(num(x['Instructions Executed'])) in ex):
            n+=1
            for c in cols: s[c] += num(x[c])
    tot = sum(s.values())
    print(f"== {name}: {n} instr, samples {tot:.0f}")
    print("   " + ", ".join(f"{c[6:]} {v/tot*100:.1f}%" for c, v in s.most_common(9) if v > 0))
region(0, len(rows)-1, None, "all")
region(1025, 2923, {79176}, "consumer loop")
region(2108, 2184, {160704}, "transposer inner")
region(2090, 2870, {20088}, "20088 region")
region(0, len(rows)-1, {1176}, "1176 (per segment)")
