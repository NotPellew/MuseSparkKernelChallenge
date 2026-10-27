import re, collections, sys
rows=[]
for line in open("sass_list.txt"):
    m = re.match(r"\s*(\d+) (\w+) ex=\s*(\d+) smp=\s*(\d+) (.*)", line)
    i, a, ex, smp, src = m.groups()
    rows.append((int(i), int(ex), int(smp), src))
# group by exec count
byex = collections.defaultdict(list)
for r in rows: byex[r[1]].append(r)
tot = sum(r[1] for r in rows)
print("total", tot)
for ex, lst in sorted(byex.items(), key=lambda kv: -kv[0]*len(kv[1]))[:20]:
    print(f"ex={ex:8d} n={len(lst):5d} weight={ex*len(lst)/tot*100:6.2f}% smp={sum(r[2] for r in lst)} first={lst[0][0]} last={lst[-1][0]}")
