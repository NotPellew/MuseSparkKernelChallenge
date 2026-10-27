import random

STATS = {"cases": 0, "empty_segments": 0, "multi_request_ctas": 0, "t_lt_g": 0,
         "t_eq_g": 0, "t_gt_g": 0, "max_segments": 0, "max_nb": 0, "chunk_tails": set(),
         "static_cases": 0, "static_empty_splits": 0}


def cof(x, g, t):
    return ((x + 1) * g + t - 1) // t - 1


def check_tu(seqs, length, window, bn, g):
    B = len(seqs)
    assert 1 <= B <= 32 and 1 <= length <= 8 and g >= 1 and bn in (64, 128)
    nt = []
    for seq in seqs:
        lo = max(seq - (window - 1), 0) if window else 0
        nt.append((seq + length - lo + bn - 1) // bn)
    excl = []
    incl = []
    total = 0
    for n in nt:
        excl.append(total)
        total += n
        incl.append(total)
    assert total > 0
    cf = [cof(excl[b], g, total) for b in range(B)]
    nb = [cof(incl[b] - 1, g, total) - cf[b] + 1 for b in range(B)]
    off = []
    slots_used = 0
    for n in nb:
        off.append(slots_used)
        slots_used += n
    assert slots_used <= g + B - 1, (seqs, length, window, bn, g, slots_used)

    owners = [set() for _ in range(B)]
    writes = [[] for _ in range(B)]
    covered = [[] for _ in range(B)]
    for c in range(g):
        start = c * total // g
        end = (c + 1) * total // g
        segments = 0
        for b in range(B):
            has = ((start < end and excl[b] < end and incl[b] > start) or
                   (start == end and excl[b] < start < incl[b]))
            if not has:
                continue
            segments += 1
            owners[b].add(c)
            a = max(start, excl[b])
            n = max(min(end, incl[b]) - a, 0)
            slot = off[b] + c - cf[b]
            assert 0 <= slot < g + B
            writes[b].append(slot)
            covered[b].extend(range(a, a + n))
            if n == 0:
                STATS["empty_segments"] += 1
        STATS["multi_request_ctas"] += segments > 1
        STATS["max_segments"] = max(STATS["max_segments"], segments)

    for b in range(B):
        expected_owners = list(range(cf[b], cf[b] + nb[b]))
        assert sorted(owners[b]) == expected_owners, (b, seqs, length, window, bn, g, owners[b], expected_owners)
        assert off[b] == sum(len(owners[j]) for j in range(b))
        assert sorted(writes[b]) == list(range(off[b], off[b] + nb[b]))
        assert len(set(writes[b])) == nb[b]
        assert sorted(covered[b]) == list(range(excl[b], incl[b])), (b, seqs, length, window, bn, g)
        assert nb[b] >= 1
        STATS["max_nb"] = max(STATS["max_nb"], nb[b])
        STATS["chunk_tails"].add(nb[b] % 8)

    STATS["cases"] += 1
    STATS["t_lt_g"] += total < g
    STATS["t_eq_g"] += total == g
    STATS["t_gt_g"] += total > g


def check_static(ntile, ns):
    covered = []
    for sp in range(ns):
        lo = sp * ntile // ns
        hi = (sp + 1) * ntile // ns
        covered.extend(range(lo, hi))
        STATS["static_empty_splits"] += lo == hi
    assert covered == list(range(ntile)), (ntile, ns)
    STATS["static_cases"] += 1


for bn in (64, 128):
    for g in range(1, 17):
        check_tu([g * bn - 1], 1, 0, bn, g)
    for B in (1, 2, 5, 31, 32):
        check_tu([1] * B, 8, 0, bn, 132)
        check_tu([1] * B, 1, 2048, bn, 7)
    check_tu([1, 100000, 2, 65, 127, 2048, 3, 9000], 8, 0, bn, 132)
    check_tu([2040, 2041, 2047, 2048, 2049, 3000], 8, 2048, bn, 17)

rng = random.Random(101052)
edge = [0, 1, 2, 7, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 150, 255, 256,
        511, 1000, 2040, 2041, 2047, 2048, 2049, 3000, 16600, 25900, 80000, 1048576]
batches = [1, 2, 3, 4, 5, 8, 16, 31, 32]
grids = list(range(1, 17)) + [31, 32, 64, 127, 128, 132]
for _ in range(20000):
    B = rng.choice(batches)
    g = rng.choice(grids)
    bn = rng.choice((64, 128))
    length = rng.choice((1, 2, 3, 4, 5, 7, 8))
    window = rng.choice((0, 0, 0, 16, 64, 2048, 4096))
    seqs = []
    for _b in range(B):
        kind = rng.randrange(3)
        if kind == 0:
            seq = rng.choice(edge)
        elif kind == 1:
            seq = rng.randrange(0, 4 * bn + 1)
        else:
            seq = rng.randrange(0, 100001)
        seqs.append(seq)
    check_tu(seqs, length, window, bn, g)

for ns in range(1, 17):
    for ntile in range(1, 71):
        check_static(ntile, ns)

assert STATS["chunk_tails"] == set(range(8)), STATS["chunk_tails"]
assert STATS["empty_segments"] and STATS["multi_request_ctas"]
assert STATS["t_lt_g"] and STATS["t_eq_g"] and STATS["t_gt_g"]
assert STATS["static_empty_splits"]
print("ALL OK TU producer/merge slot ranges and exact tile coverage")
print(STATS)
print(f"ALL OK static split coverage: {STATS['static_cases']} per-request geometries, "
      f"{STATS['static_empty_splits']} empty splits")
