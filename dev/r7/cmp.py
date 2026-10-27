import json, sys
def load(p):
    d = json.load(open(p))
    return {(b['case']['layer'], b['case']['m']): b for b in d['benchmarks']}, d['summary']
a, sa = load(sys.argv[1]); b, sb = load(sys.argv[2])
print('A', sa); print('B', sb)
for k in a:
    ta, tb = a[k]['median_ns'] / 1e3, b[k]['median_ns'] / 1e3
    print(f"{k[0]:9s} m{k[1]:<4d} A {ta:6.2f} B {tb:6.2f} d {tb - ta:+6.2f}  spA {a[k]['speedup']:.3f} spB {b[k]['speedup']:.3f}")
