# µs -> board score for removing a fraction f of the split-expert re-reads (7.41 µs per extra read, M-SPLIT-REREAD)
import json, math, os
g = json.load(open(os.path.join(os.path.dirname(__file__), 'gap29q.json')))
R = 7.41
moe_ex = {'bs128': 0.39, 'bs256': 1.47}                      # moe_split_check.py (KB: bs256 1.41)
dec_ex = {'verify 16': (0.19, 0.12), 'verify 32': (1.92, 1.75)}  # dl_split.py near-median-load draws (sliding, full)
def score(p, sav):
    logs, base = [], []
    for ld, v in g[p]['loads'].items():
        sg = sum(r[1] * r[2] for r in v['rows']); us = sum(r[1] * r[3] for r in v['rows'])
        us2 = sum(r[1] * (r[3] - sav.get(ld, (0, 0))[i]) for i, r in enumerate(v['rows']))
        logs.append(math.log(sg / us2)); base.append(math.log(sg / us))
    return math.exp(sum(base) / len(base)), math.exp(sum(logs) / len(logs))
ml = list(g['muse_moe_w4a16']['loads'].keys()); print('moe loads', ml)
for f in (1.0, 0.6, 0.39):
    sm = {}
    for ld in ml:
        k = {'verify 32': 'bs256', 'verify 16': 'bs128'}.get(ld)  # load map: verify16->bs128, verify32->bs256
        if k: sm[ld] = (f * R * moe_ex[k],) * 2
    b, a = score('muse_moe_w4a16', sm)
    sd = {ld: tuple(f * R * x for x in xs) for ld, xs in dec_ex.items()}
    bd, ad = score('muse_decode_layer', sd)
    print(f'f={f:.2f}: moe {b:.4f}->{a:.4f} (+{(a/b-1)*100:.2f}%) | decode {bd:.4f}->{ad:.4f} (+{(ad/bd-1)*100:.2f}%) | saved µs moe {[round(v[0],1) for v in sm.values()]} decode {[tuple(round(x,1) for x in v) for v in sd.values()]}')
