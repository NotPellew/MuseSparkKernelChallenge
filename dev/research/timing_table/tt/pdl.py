"""Exclusive-time attribution of overlapping (PDL) kernels in one graph replay, both credit rules, as
dev/research/d0_2026-10-30/d0_chain.py does:
  rule A: excl_i = end_i - max(end_{i-1 (running max)}, start_i)           overlap credited to the PREDECESSOR
  rule B: excl_i = min(end_i, start_{i+1}) - start_i  (last: end - start)  overlap credited to the SUCCESSOR
  overlap_i = max(0, prev_end - start_i);  gap_i = max(0, start_i - prev_end)
Both rules are computed per replay and medians are taken over replays (as D0 does)."""
import statistics


def attribute(replay):
    """replay: [(start_ns, end_ns), ...] in start order -> dict of lists (us)."""
    n = len(replay)
    out = {k: [] for k in ("dur", "a", "b", "overlap", "gap")}
    pe = None
    for i, (s, e) in enumerate(replay):
        out["dur"].append((e - s) / 1e3)
        out["a"].append((e - (max(pe, s) if pe is not None else s)) / 1e3)
        out["overlap"].append(max(0, (pe if pe is not None else s) - s) / 1e3)
        out["gap"].append(max(0, s - pe) / 1e3 if pe is not None else 0.0)
        nxt = replay[i + 1][0] if i + 1 < n else e
        out["b"].append((min(e, nxt) - s) / 1e3)
        pe = e if pe is None else max(pe, e)
    return out


def median_over_replays(replays):
    """replays: list of equal-length kernel lists -> per-kernel medians {dur,a,b,overlap,gap} and span median"""
    attr = [attribute(r) for r in replays]
    k = len(replays[0])
    med = {key: [statistics.median(a[key][i] for a in attr) for i in range(k)] for key in ("dur", "a", "b", "overlap", "gap")}
    span = statistics.median((max(e for _, e in r) - r[0][0]) / 1e3 for r in replays)
    return med, span


def moved_flag(a, b, rel=0.10, abs_us=0.05):
    """attribution changes by > 10 % between the two PDL credit rules"""
    if a is None or b is None:
        return None
    m = max(abs(a), abs(b))
    return bool(abs(a - b) > rel * m and abs(a - b) > abs_us)
