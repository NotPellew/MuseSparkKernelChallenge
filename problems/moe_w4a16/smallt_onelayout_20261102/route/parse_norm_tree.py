"""Parse Triton's sm_90 PTX of _graft_route kind 0: the per-lane reduction DAG of sum(pooled^2) in terms of the lane's
element slots k (element = 32 k + lane), up to the first shfl.sync.bfly. Prints a canonical nested form and checks it
against the balanced-tree hypothesis used by SOW route mode."""
import re, sys
ptx = open(sys.argv[1]).read().split('\n')
start = next(i for i, l in enumerate(ptx) if '%__nv_rsqrtf.exit' in l)
rs_k = {}       # %rsN -> load index k (order of ld.global.b16 in this block)
reg = {}        # %rN -> expression
k = 0
for l in ptx[start:]:
    m = re.search(r'ld\.global\.b16 \{ (%rs\d+) \}', l)
    if m and k < 128:
        rs_k[m.group(1)] = k; k += 1; continue
    m = re.search(r'cvt\.f32\.bf16\s+(%r\d+), (%rs\d+);', l)
    if m and m.group(2) in rs_k:
        reg[m.group(1)] = ('x', rs_k[m.group(2)]); continue
    m = re.search(r'mul\.f32\s+(%r\d+), (%r\d+), (%r\d+);', l)
    if m and m.group(2) in reg and m.group(3) in reg:
        reg[m.group(1)] = ('mul', reg[m.group(2)], reg[m.group(3)]); continue
    m = re.search(r'fma\.rn\.f32\s+(%r\d+), (%r\d+), (%r\d+), (%r\d+);', l)
    if m and all(g in reg for g in m.groups()[1:]):
        reg[m.group(1)] = ('fma', reg[m.group(2)], reg[m.group(3)], reg[m.group(4)]); continue
    m = re.search(r'add\.f32\s+(%r\d+), (%r\d+), (%r\d+);', l)
    if m and m.group(2) in reg and m.group(3) in reg:
        reg[m.group(1)] = ('add', reg[m.group(2)], reg[m.group(3)]); continue
    m = re.search(r'shfl\.sync\.bfly\.b32\s+%r\d+, (%r\d+), 16', l)
    if m:
        root = reg[m.group(1)]; break
def show(e):
    if e[0] == 'x': return f'x{e[1]}'
    return f"{e[0]}(" + ", ".join(show(a) for a in e[1:]) + ")"
# hypothesis: level 1 = fma(x[2i], x[2i], x[2i+1]^2) for i = 0..63, then a balanced tree add(left, right) in order
def hyp():
    lv = [('fma', ('x', 2 * i), ('x', 2 * i), ('mul', ('x', 2 * i + 1), ('x', 2 * i + 1))) for i in range(64)]
    while len(lv) > 1:
        lv = [('add', lv[2 * i], lv[2 * i + 1]) for i in range(len(lv) // 2)]
    return lv[0]
s = show(root)
print('loads', k, 'root expr length', len(s))
print(s[:400])
print('matches hypothesis fma(x2i,x2i,x(2i+1)^2) + balanced tree:', root == hyp())
