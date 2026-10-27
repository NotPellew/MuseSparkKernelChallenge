"""Search nibble layouts for the e2m1 -> bf16 dequant: outputs a_r (r=0..3), each 2 bf16 halves with target bits
{sign 15, mag 8,7,6} (+16 for hi half). Output r = OR over k in K_r of (rot(q, k) & mask_rk). Cost = #distinct nonzero
rotations + sum |K_r| (LOP3s). Feasible iff the 32 target bits can be matched to distinct source bits."""
import itertools, sys
T = [15, 8, 7, 6, 31, 24, 23, 22]   # target positions per output
def feasible(Ks):
    # bipartite matching: targets (r, t) -> sources (t - k) % 32
    adj = []
    for r, K in enumerate(Ks):
        for t in T:
            adj.append([(t - k) % 32 for k in K])
    match = {}
    def try_(u, seen):
        for v in adj[u]:
            if v in seen: continue
            seen.add(v)
            if v not in match or try_(match[v], seen):
                match[v] = u
                return True
        return False
    return all(try_(u, set()) for u in range(len(adj)))
best = []
for U_size in (1, 2, 3, 4):
    for U in itertools.combinations(range(1, 32), U_size - 1):
        U = (0,) + U
        subsets = [s for n in (1, 2, 3) for s in itertools.combinations(U, n)]
        for Ks in itertools.combinations_with_replacement(subsets, 4):
            used = set(k for K in Ks for k in K)
            cost = len(used - {0}) + sum(len(K) for K in Ks)
            if cost > 10: continue
            if feasible(Ks):
                best.append((cost, Ks))
best.sort()
print(len(best), best[:15])
