# Per-shape score arithmetic for DESIGN_r9_prior-art.md (inputs: profiles/cand_r8_frozen_a.4f2b53078a224cf9.txt).
# Run: .venv-judge/bin/python -I problems/attention_decode/r9_prior_art/score_r9.py
import math
W = (46, 16)
# (sglang sliding, sglang full, ours sliding, ours full, floor sliding, floor full) from profile 4f2b5307
D = {
 'D1':  (20.34, 31.20, 7.17, 17.99, 0.11, 4.27),
 'D16': (26.58, 199.94, 9.36, 94.33, 1.65, 63.18),
 'D32': (31.06, 384.98, 13.49, 185.87, 3.29, 126.35),
 'V1':  (22.74, 36.11, 10.02, 20.99, 0.12, 4.28),
 'V16': (29.33, 204.75, 17.21, 160.88, 1.86, 63.39),
 'V32': (34.34, 389.66, 25.85, 296.44, 3.72, 126.78),
}
def score(ov=None):
    ov = ov or {}
    tot = 0
    loads = {}
    for k, (ss, sf, os_, of, fs, ff) in D.items():
        os2 = ov.get((k, 's'), os_); of2 = ov.get((k, 'f'), of)
        sg = 46*ss + 16*sf; ou = 46*os2 + 16*of2
        loads[k] = (sg, ou, sg/ou)
        tot += math.log(sg/ou)
    return math.exp(tot/6), loads
s0, L0 = score()
print('base score %.4f' % s0)
for k,(sg,ou,r) in L0.items(): print(k, 'sgl %.1f ours %.1f x%.3f' % (sg, ou, r))
print()
print('per shape: %/us, gain if at floor, linear gap share')
rows = []
for k, (ss, sf, os_, of, fs, ff) in D.items():
    sg, ou, r = L0[k]
    for lay, w, t, f, sgt in (('s', 46, os_, fs, ss), ('f', 16, of, ff, sf)):
        mu = 100 * w / (6 * ou)
        sf_, _ = score({(k, lay): f})
        lin = w * (t - f) / ou
        rows.append((k, lay, sgt, t, f, sgt/t, mu, sf_/s0 - 1, lin))
tl = sum(r[-1] for r in rows)
for r in rows:
    print('%-4s %s sgl %7.2f ours %7.2f floor %6.2f x%.3f  %%/us %.3f  atfloor +%.1f%%  share %.1f%%' % (r[0], r[1], r[2], r[3], r[4], r[5], r[6], 100*r[7], 100*r[8]/tl))
print('all floor', score({(k, l): (D[k][4] if l=='s' else D[k][5]) for k in D for l in 'sf'})[0])
print()
# practical floor: 3.5 us single-kernel latency chain + bytes at the measured 3.74 TB/s 128-B gather ceiling
KV = {'D1': (1, 2056, 80000), 'D16': (16, 2056, 80000), 'D32': (32, 2056, 80000),
      'V1': (1, 2056, 80000), 'V16': (16, 2056, 80000), 'V32': (32, 2056, 80000)}
PF = {}
for k, (b, ws, ctx) in KV.items():
    PF[(k, 's')] = 3.5 + b * ws * 256 / 3.74e6
    PF[(k, 'f')] = 3.5 + b * ctx * 256 / 3.74e6
rows = []
for k, (ss, sf, os_, of, fs, ff) in D.items():
    sg, ou, r = L0[k]
    for lay, w, t in (('s', 46, os_), ('f', 16, of)):
        pf = PF[(k, lay)]
        g, _ = score({(k, lay): pf})
        rows.append((k, lay, t, pf, g / s0 - 1, w * max(t - pf, 0) / ou))
tl = sum(r[-1] for r in rows)
for r in rows:
    print('%-4s %s ours %7.2f pfloor %6.2f  at-pfloor +%.1f%%  share %.1f%%' % (r[0], r[1], r[2], r[3], 100*r[4], 100*r[5]/tl))
print('all practical floor', score(PF)[0])

# ---- WV9 stage predictions (DESIGN_r9_prior-art.md section 3.10)
st = [
 ('S1 WV9-sync, static splits', {('V16','f'): 125.0, ('V32','f'): 240.0}),
 ('S2 + intra-WG overlap', {('V16','f'): 115.0, ('V32','f'): 222.0}),
 ('S3 + token-uniform + FUSE + merge v2', {('V16','f'): 110.0, ('V32','f'): 210.0}),
 ('S4 + sliding v16/v32 on WV9', {('V16','f'): 110.0, ('V32','f'): 210.0, ('V16','s'): 9.0, ('V32','s'): 12.0}),
 ('S5 + B1 verify (cluster epilogue)', {('V16','f'): 110.0, ('V32','f'): 210.0, ('V16','s'): 9.0, ('V32','s'): 12.0, ('V1','s'): 8.0, ('V1','f'): 13.0}),
 ('S6 opt: full d1 on WV9-D', {('V16','f'): 110.0, ('V32','f'): 210.0, ('V16','s'): 9.0, ('V32','s'): 12.0, ('V1','s'): 8.0, ('V1','f'): 13.0, ('D1','f'): 12.5}),
]
s0 = score()[0]
for name, ov in st:
    s, L = score(ov)
    print('%-42s %.3f  (+%.1f%%)  ' % (name, s, 100*(s/s0-1)) + ' '.join('%s %.2f' % (k, v[2]) for k, v in L.items()))
# pessimistic / optimistic finals
for name, ov in [('pess', {('V16','f'): 122.0, ('V32','f'): 240.0, ('V16','s'): 11.5, ('V32','s'): 15.0, ('V1','s'): 9.5, ('V1','f'): 16.0}),
                 ('opt', {('V16','f'): 100.0, ('V32','f'): 190.0, ('V16','s'): 7.5, ('V32','s'): 10.0, ('V1','s'): 7.0, ('V1','f'): 12.0})]:
    s, L = score(ov); print(name, '%.3f' % s)
