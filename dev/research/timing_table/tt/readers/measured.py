"""Readers for the three window-B measurement files the zz changes consume (formats are PROPOSED here; window B's builders must
write them, or a one-function reader is added).  All three are JSON with a `format` tag.

tt-stream-v1   the SOL stream arm (single-kernel streaming bandwidth vs size; replaces the job-0245 placeholder curve):
               {"format":"tt-stream-v1","source":"<job / file note>","points":[{"mb":4.0,"tbps":2.45}, ...]}
tt-noop-v1     the measured no-op / empty-kernel launch inside a CUDA graph (the ONLY allowed source of a latency floor):
               {"format":"tt-noop-v1","source":"...","noop_us":1.9,"per_grid":[{"grid":96,"us":2.0}, ...]}   (per_grid optional)
tt-routing-v1  the routing of the traced run (actual touched experts):
               {"format":"tt-routing-v1","source":"...","shapes":[{"case":{...},"expert_ids":[[e,...] per token] |
                "tokens_per_expert":[...], "local_count":32, "local_start": optional}]}
"""
import json
from pathlib import Path

N_EXPERTS = 256


def _load(path, fmt):
    d = json.loads(Path(path).read_text())
    if d.get("format") != fmt:
        raise ValueError(f"{path}: expected format {fmt!r}, got {d.get('format')!r}")
    return d


def read_stream_arm(path):
    d = _load(path, "tt-stream-v1")
    pts = [(float(p["mb"]), float(p["tbps"])) for p in d["points"]]
    if len(pts) < 2 or any(m <= 0 or b <= 0 for m, b in pts):
        raise ValueError(f"{path}: need >= 2 points with positive mb and tbps")
    return dict(points=sorted(pts), source=d.get("source", ""), path=str(path))


class LatencyFloor:
    """Measured no-op launch floor (us); optionally per grid size (the nearest measured grid <= the kernel's grid, else the default)."""

    def __init__(self, noop_us, per_grid=None, source=""):
        self.noop_us, self.per_grid, self.source = float(noop_us), dict(per_grid or {}), source

    def us_for(self, grid=None):
        if grid is not None and self.per_grid:
            fit = [g for g in self.per_grid if g <= grid]
            if fit:
                return self.per_grid[max(fit)]
        return self.noop_us


def read_noop(path):
    d = _load(path, "tt-noop-v1")
    if float(d["noop_us"]) <= 0:
        raise ValueError(f"{path}: noop_us must be > 0 (a latency floor is a measured number, never invented)")
    return LatencyFloor(d["noop_us"], {int(p["grid"]): float(p["us"]) for p in d.get("per_grid", [])}, d.get("source", str(path)))


def local_load(expert_ids, local_count=32, local_start=None, n_experts=N_EXPERTS):
    """(routes, distinct experts, local_start) on a range of `local_count` experts, as the reference's `_busiest_load` /
    `_local_load` do: the range the routing sends the most pairs to unless local_start is given; pairs with
    (id - local_start) mod n_experts < local_count are local."""
    flat = [int(e) for row in expert_ids for e in row]
    if any(e < 0 or e >= n_experts for e in flat):
        raise ValueError("expert id out of range")
    if local_start is None:
        pairs = {}
        for e in flat:
            pairs[e // local_count] = pairs.get(e // local_count, 0) + 1
        local_start = local_count * max(sorted(pairs), key=lambda r: pairs[r]) if pairs else 0
    local = [e for e in flat if (e - local_start) % n_experts < local_count]
    return len(local), len(set(local)), local_start


def read_routing(path):
    """-> [dict(case, touched, routes, source)] one per shape"""
    d = _load(path, "tt-routing-v1")
    out = []
    for s in d["shapes"]:
        lc = int(s.get("local_count", 32))
        if "expert_ids" in s:
            routes, touched, start = local_load(s["expert_ids"], lc, s.get("local_start"))
            how = f"expert_ids of {len(s['expert_ids'])} tokens, local experts {start}..{start + lc - 1}"
        elif "tokens_per_expert" in s:
            tpe = [int(x) for x in s["tokens_per_expert"]]
            if len(tpe) == lc:                      # already the local experts
                routes, touched, how = sum(tpe), sum(1 for x in tpe if x > 0), f"tokens_per_expert of the {lc} local experts"
            elif len(tpe) == N_EXPERTS:             # all experts: busiest range unless local_start given
                ids = [[e] * n for e, n in enumerate(tpe)]
                routes, touched, start = local_load(ids, lc, s.get("local_start"))
                how = f"tokens_per_expert of all {N_EXPERTS} experts, local experts {start}..{start + lc - 1}"
            else:
                raise ValueError(f"{path}: tokens_per_expert has {len(tpe)} entries (expected {lc} or {N_EXPERTS})")
        else:
            raise ValueError(f"{path}: shape {s.get('case')} has neither expert_ids nor tokens_per_expert")
        out.append(dict(case=s["case"], touched=touched, routes=routes, source=f"{Path(path).name}: {how}"))
    return out
