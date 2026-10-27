import re, collections, sys
rows=[]
for line in open("sass_list.txt"):
    m = re.match(r"\s*(\d+) (\w+) ex=\s*(\d+) smp=\s*(\d+) (.*)", line)
    i, a, ex, smp, src = m.groups()
    rows.append((int(i), int(ex), int(smp), src.strip()))
def op(src):
    s = src
    if s.startswith('@'): s = s.split(None,1)[1]
    return s.split()[0]
lo, hi = int(sys.argv[1]), int(sys.argv[2]); want = int(sys.argv[3])
c = collections.Counter(); smp = collections.Counter()
for i, ex, sm, src in rows:
    if lo <= i <= hi and ex == want:
        o = op(src); c[o] += 1; smp[o] += sm
tot = sum(c.values()); ts = sum(smp.values())
print("total", tot, "samples", ts)
for o, n in c.most_common(): print(f"{o:50s} {n:4d}  smp {smp[o]:5d} ({smp[o]/ts*100:5.1f}%)")
