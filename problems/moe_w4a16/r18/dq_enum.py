import itertools
T = [15, 8, 7, 6, 31, 24, 23, 22]
M = sum(1 << t for t in T)
def S(k): return {(t - k) % 32 for t in T}
sols = []
for singles in itertools.combinations(range(32), 3):
    sets = [S(k) for k in singles]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)): continue
    R = set(range(32)) - set().union(*sets)
    # 4th output: two rotations (k1, k2) (may include one of singles or 0); each target t from R via k1 or k2
    for k1, k2 in itertools.combinations(range(32), 2):
        # bipartite: targets -> sources in R; small, brute force assignment
        opts = [[(t - k) % 32 for k in (k1, k2) if (t - k) % 32 in R] for t in T]
        if any(not o for o in opts): continue
        for choice in itertools.product(*opts):
            if len(set(choice)) == 8:
                U = set(singles) | {k1, k2}
                cost = len(U - {0}) + 3 + 2
                # wrap analysis per (rotation, used bits)
                used = {}
                for k in singles:
                    used.setdefault(k, set()).update(T)
                for t, s in zip(T, choice):
                    k = (t - s) % 32
                    used.setdefault(k, set()).add(t)
                alu_shift = sum(1 for k, ts in used.items() if k != 0 and any(t - k < 0 for t in ts))
                fma_shift = sum(1 for k, ts in used.items() if k != 0 and not any(t - k < 0 for t in ts))
                sols.append((cost, alu_shift, fma_shift, singles, (k1, k2), choice))
                break
sols = sorted(set(sols))
print(len(sols))
for s in sols[:12]: print(s)
