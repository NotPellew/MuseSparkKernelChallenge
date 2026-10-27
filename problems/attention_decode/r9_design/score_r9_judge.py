# Score arithmetic for DESIGN_r9.md (judge-synthesized plan). Inputs: per-shape judge us of check 4f2b5307
# (profiles/cand_r8_frozen_a.4f2b53078a224cf9.txt). Run: python3 -I score_r9_judge.py
import math
D = {  # load: (sglang sliding, sglang full, ours sliding, ours full)
 'D1':  (20.34, 31.20, 7.17, 17.99), 'D16': (26.58, 199.94, 9.36, 94.33), 'D32': (31.06, 384.98, 13.49, 185.87),
 'V1':  (22.74, 36.11, 10.02, 20.99), 'V16': (29.33, 204.75, 17.21, 160.88), 'V32': (34.34, 389.66, 25.85, 296.44)}
def score(ov):
    t = 0.0
    for k, (ss, sf, os_, of) in D.items():
        t += math.log((46*ss + 16*sf) / (46*ov.get((k, 's'), os_) + 16*ov.get((k, 'f'), of)))
    return math.exp(t / 6)
base = score({})
# per-stage predicted times: (mid, pessimistic, optimistic); pessimistic = board kept where the A/B gate fails
G = {
 'A full v16/v32 (S1)':        {('V16','f'): (112, 125, 102), ('V32','f'): (215, 245, 196)},
 'B sliding v16/v32 (S1 lab, pre-kernel route)': {('V16','s'): (10.5, 12.5, 9.0), ('V32','s'): (13.5, 16.0, 11.5)},
 'C full v1 (S1 lab, s132 + merge)':          {('V1','f'): (14.5, 17.0, 13.0)},
 'D full d1 L=1 (S2)':         {('D1','f'): (13.5, 16.5, 12.0)},
 'E sliding v1 cluster-16 + FUSE (S2)': {('V1','s'): (7.75, 9.0, 6.8)},
 'F fusion: no pre-kernel, token-uniform, merge v2 (S2)': {('V16','f'): (110, 123, 100), ('V32','f'): (211, 241, 192),
     ('V16','s'): (9.5, 11.5, 8.0), ('V32','s'): (12.5, 15.0, 10.5), ('V1','f'): (13.5, 16.0, 12.0)},
 'G sliding decode L=1 vs SL (S3)': {('D1','s'): (6.7, 7.17, 6.2), ('D16','s'): (8.8, 9.36, 8.3), ('D32','s'): (12.6, 13.49, 12.0)},
}
print('base %.4f' % base)
for col, name in ((0, 'mid'), (1, 'pess'), (2, 'opt')):
    ov = {}
    print('--', name)
    for g, d in G.items():
        prev = score(ov)
        for k, v in d.items(): ov[k] = v[col]
        s = score(ov)
        print('  %-55s %.3f  (+%.1f%% stage, +%.1f%% cum)' % (g, s, 100*(s/prev-1), 100*(s/base-1)))
# single-shape-group gains on top of the board (for gain-per-check ranking)
print('-- standalone on the board (mid)')
for g, d in G.items():
    s = score({k: v[0] for k, v in d.items()}); print('  %-55s +%.1f%%' % (g, 100*(s/base-1)))
