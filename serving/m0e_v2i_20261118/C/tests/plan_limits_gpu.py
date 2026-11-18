"""Check production prefix and shape-dispatch boundaries against A's recursive CPU plan."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from grouped_gpu import cpu_map, prev


def route_ids(m, kind, lo):
    # Eight distinct experts per token. Row-wise random starts avoid a large
    # [m,256] sort and repeat the same route pattern across the scan boundary.
    generator = torch.Generator().manual_seed(28771)
    base = torch.randint(256, (m, 1), generator=generator, dtype=torch.int32)
    lanes = torch.arange(8, dtype=torch.int32)
    global_ids = (base + 17 * lanes) % 256
    if kind == "uniform":
        return global_ids
    local = lo + (base + 5 * lanes) % 32
    if kind == "local":
        return local
    assert kind == "mixed"
    # Dense left subtree, sparse right subtree, and an entirely nonlocal tail.
    global_ids[:m//2] = local[:m//2]
    global_ids[3*m//4:] = (global_ids[3*m//4:] + 1) % lo
    return global_ids


def equality(expected, actual):
    assert len(expected) == len(actual) == 4
    for name, want, got in zip(("owners", "tokens", "pos", "bounds"), expected, actual):
        assert want.shape == got.shape and want.dtype == got.dtype, name
        assert torch.equal(want, got), name


def defects(expected, actual):
    caught = []
    for idx, name in ((1, "tokens"), (3, "bounds")):
        altered = list(actual)
        altered[idx] = altered[idx].clone()
        if name == "tokens":
            # Corrupt a real route; the owner, bounds and positions still agree.
            altered[idx][0, 0] += 1
        else:
            live = torch.nonzero(altered[3][:, 1] > altered[3][:, 0]).flatten()
            assert len(live) >= 2
            left, right = map(int, live[:2])
            altered[3][[left, right]] = altered[3][[right, left]]
        try:
            equality(expected, altered)
        except AssertionError as exc:
            assert exc.args == (name,), exc
            caught.append(name)
        else:
            raise AssertionError("corruption escaped comparison: " + name)
    return caught


def dispatch(runner, m, expected):
    # run_regrouped consults only x.shape[0] and ids.is_cuda/dtype before
    # calling either helper. Empty-width x/out avoid allocating unused data.
    kwargs = {"device": "cuda"}
    x = torch.empty((m, 0), dtype=torch.bfloat16, **kwargs)
    ids = torch.empty((m, 8), dtype=torch.int32, **kwargs)
    tw = torch.empty((m, 8), dtype=torch.float32, **kwargs)
    with patch.object(runner, "shared_state", return_value={}), \
         patch.object(runner, "_run_device_grouped") as grouped, \
         patch.object(runner, "_regroup_pass") as legacy:
        runner.run_regrouped(object(), x, ids, tw, x)
        assert grouped.call_count + legacy.call_count == 1
        branch = "grouped" if grouped.called else "legacy"
        assert branch == expected
    return dict(tokens=m, path=branch)


def main(tree, output):
    runner, _ = prev.load_runner(tree)
    from sglang.srt.layers.moe.muse_spark_wgs import route_plan

    rows = []
    negative = []
    lo = 224
    for m, kind, leaves, records in [(65536, "uniform", 32, 2048), (65537, "uniform", 32, 2080),
                                     (180479, "mixed", 64, 5696), (180480, "local", 64, 5696)]:
        ids = route_ids(m, kind, lo)
        expected = cpu_map(ids, lo)
        gpu_ids = ids.cuda()
        with patch.object(torch, "cumsum", wraps=torch.cumsum) as scan:
            got = route_plan.compatible_rows(gpu_ids, lo, 32, 64, 24576)
            if records > 2048:
                scan.assert_called_once()
                h, = scan.call_args.args
                assert h.shape == (records, 32)
                assert scan.call_args.kwargs == {"dim": 0, "dtype": torch.int32}
            else:
                scan.assert_not_called()
        actual = tuple(t.cpu() for t in got)
        equality(expected, actual)
        owners, tokens, pos, bounds = actual
        assert len(owners) == leaves
        lengths = bounds[:, 1] - bounds[:, 0]
        live = lengths[lengths > 0]
        assert int(live.sum()) == m
        if kind == "local":
            assert len(live) == 64 and bool((pos >= 0).all())
            negative = defects(expected, actual)
        if kind == "mixed":
            assert 1 < len(live) < 64 and int(live.max()) > 2 * int(live.min())
        rows.append(dict(tokens=m, routes=kind, leaves=leaves, histogram_records=records,
                         scan="torch.cumsum" if records > 2048 else "triton",
                         active_passes=len(live), min_pass=int(live.min()), max_pass=int(live.max()),
                         local_routes=int((pos >= 0).sum()), padded_rows=int(owners[:, -1].sum()) * 64))
    paths = []
    for m, n, branch in [(180480, 64, "grouped"), (180481, 128, "legacy")]:
        assert route_plan.compatible_leaves(m, 32, 8, 64, 24576) == n
        paths.append(dispatch(runner, m, branch))
    result = dict(device=torch.cuda.get_device_name(), maps=rows, dispatch_only=paths, caught=negative)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print("B_PLAN_LIMITS_PASS", len(rows), "maps,", len(paths), "dispatches, controls", negative, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tree", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    main(args.tree, args.output)
