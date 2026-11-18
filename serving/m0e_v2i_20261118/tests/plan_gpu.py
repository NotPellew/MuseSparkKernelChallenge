"""Compare every field with the old route planner and time the eager planning node."""
import argparse
import json
import itertools
import statistics
import sys
import time
from pathlib import Path

import torch


def planners(r, route_plan):
    def original(ids, lo):
        le, c, host = r.count_routes(ids, lo)
        rows = sum(64 * -(-x // 64) for x in host)
        return (rows, tuple(r.plan_routes(le, c, host, lo=lo)[1:]) if 0 < rows <= r.REGROUP_MAX_ROWS else ())

    def tiled(ids, lo):
        prefix = route_plan.count_tiles(ids, lo, 32)
        host = prefix[-1].tolist()
        rows = sum(64 * -(-x // 64) for x in host)
        return (rows, route_plan.make_rows(ids, prefix, lo, rows, 64) if 0 < rows <= r.REGROUP_MAX_ROWS else ())

    return original, tiled


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tree", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[2] / "m0e_v2g_20261116/tests"
    sys.path.insert(0, str(source))
    from regroup_cpu import load_runner, routing
    r, _ = load_runner(args.tree)
    from sglang.srt.layers.moe.muse_spark_wgs import route_plan

    original, tiled = planners(r, route_plan)
    cases = []
    for m in [1, 31, 32, 33, 751, 1536, 3013, 8192, 10017, 16384, 24579]:
        for k, kind in enumerate(["uniform", "hot", "skewed", "empty", "one", "alllocal"]):
            lo = 32 * ((m + k) % 8)
            ids = routing(kind, m, lo, m).cuda().contiguous()
            # Include masked/padded rows emitted by the serving router.
            ids[::13, :2] = -1
            counts = route_plan.count_tiles(ids, lo, 32)[-1].tolist()
            assert counts == r.count_routes(ids, lo)[2], (m, kind)
            a, b = original(ids, lo), tiled(ids, lo)
            assert a[0] == b[0] and len(a[1]) == len(b[1]), (m, kind, a[0], b[0])
            if a[1]:
                for field, u, v in zip(r.RoutePlan._fields[1:], a[1], b[1], strict=True):
                    assert u.dtype == v.dtype and torch.equal(u, v), (m, kind, field)
            cases.append((m, kind, a[0]))
    # The final tile of the largest single-block prefix and the first case
    # on the general scan, with valid routes on both sides of tile boundaries.
    for m in [65536, 65537]:
        lo = 64
        ids = torch.full((m, 8), -1, device="cuda", dtype=torch.int32)
        ids[::31, 1] = lo + 31
        ids[-1, -1] = lo
        a, b = original(ids, lo), tiled(ids, lo)
        assert a[0] == b[0] > 0
        for u, v in zip(a[1], b[1], strict=True):
            assert torch.equal(u, v)
        cases.append((m, "prefix-boundary", a[0]))
    print("exact counts and all route-plan fields", len(cases), flush=True)
    times = {}
    for m in [8192, 11519, 16384]:
        ids_pool = [routing("uniform", m, 64, seed).cuda().contiguous() for seed in range(12)]
        for ids in ids_pool[:2]:
            original(ids, 64)
            tiled(ids, 64)
        torch.cuda.synchronize()
        samples = []
        for rep in range(24):
            ids = ids_pool[rep % len(ids_pool)]
            order = list(itertools.permutations(("r1", "v2i", "aa")))[rep % 6]
            row = {}
            for arm in order:
                start = time.perf_counter_ns()
                (tiled if arm == "v2i" else original)(ids, 64)
                torch.cuda.synchronize()
                row[arm] = (time.perf_counter_ns() - start) / 1000
            samples.append(row)
        times[m] = samples
        print(m, {k: round(statistics.median(s[k] for s in samples), 1) for k in samples[0]}, flush=True)
    args.out.write_text(json.dumps(dict(device=torch.cuda.get_device_name(), cases=cases, wall_us=times), indent=2))


if __name__ == "__main__":
    main()
