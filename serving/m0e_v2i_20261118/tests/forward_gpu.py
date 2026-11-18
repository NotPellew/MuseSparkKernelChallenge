"""Run FastMoe.forward_regrouped, CUDA finalize and a WGS stand-in against r1 and FP64."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch


def reference(x, ids, scores, lo):
    # Independent token/slot reference. The stand-in's exact FP32 route row is
    # BF16 x times an exactly representable expert gain. Compute from raw ids.
    for begin in range(0, len(ids), 64):
        rows = slice(begin, begin + 64)
        v = ids[rows].double() - lo
        y = x[rows].double()[:, None, :] * (1 + v[:, :, None] / 64)
        normed = y * torch.rsqrt((y * y).mean(-1, keepdim=True) + 1e-8)
        yield rows, (normed * torch.where((v >= 0) & (v < 32), scores[rows], 0)[:, :, None]).sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tree", type=Path)
    ap.add_argument("r1", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "m0e_v2g_20261116/tests"))
    from regroup_cpu import load_runner, routing, SW
    runner, _ = load_runner(args.tree)
    from sglang.srt.layers.moe.muse_spark_wgs import route_plan
    file = Path(runner.__file__).relative_to(args.tree)
    spec = importlib.util.spec_from_file_location("parent_runner", args.r1 / file)
    parent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)
    device = torch.device("cuda", 0)
    results = []
    torch.manual_seed(192)
    for kind, n, ids_type in [("uniform", 8193, "i32"), ("alllocal", 3121, "i32"),
                              ("empty", 513, "i32"), ("one", 1001, "i32"),
                              ("hot", 1001, "i64"), ("uniform", 1025, "strided")]:
        ids = routing(kind, n, 96, 129 + n).to(device).contiguous()
        if ids_type == "strided":
            ids = ids.T.contiguous().T
        if ids_type == "i64":
            ids = ids.long()
        x = torch.randn(n, 4096, dtype=torch.bfloat16, device=device)
        scores = torch.rand(n, 8, device=device)
        norm = object()
        def run(mod):
            out = torch.full_like(x, float("nan"))
            # r1 flattens the id view directly. Feed it the same ordered ids
            # in its supported layout when verifying the strided caller.
            input_ids = ids.contiguous() if mod is parent else ids
            ext = SW.StandInExt(SW.csrc_constants(args.tree), lo=96)
            fast = mod.FastMoe(weights=[torch.zeros(1, device=device)] * 5,
                               local_start=96, defines=(), ext=ext, post_expert_norm=norm, device=device)
            fast.forward_regrouped(hidden_states=x, topk_ids=input_ids, topk_weights=scores,
                                   post_expert_norm=norm, out=out)
            return out
        with patch.object(route_plan, "count_tiles", wraps=route_plan.count_tiles) as count:
            actual = run(runner)
            calls = count.call_count
        assert (calls > 0) == (ids_type != "i64")
        if kind == "alllocal":
            assert calls > 1
        baseline = run(parent)
        assert torch.equal(actual.view(torch.int16), baseline.view(torch.int16))
        worst_a = worst_b = 0.
        for rows, ref in reference(x, ids, scores, 96):
            scale = torch.linalg.vector_norm(ref, dim=1).clamp_min(1e-20)
            a = torch.linalg.vector_norm(actual[rows].double() - ref, dim=1) / scale
            b = torch.linalg.vector_norm(baseline[rows].double() - ref, dim=1) / scale
            assert torch.isfinite(a).all() and (a <= 1.25 * b).all()
            worst_a = max(worst_a, a.max().item())
            worst_b = max(worst_b, b.max().item())
        results.append(dict(kind=kind,n=n,ids_type=ids_type,tiles_calls=calls,
                            unequal_elements=0,max_rel_l2_fp64=worst_a,baseline_max_rel_l2_fp64=worst_b))
        print(results[-1], flush=True)

    # The GPU comparison must observe corrupted assignments downstream.
    ids = routing("uniform", 513, 96, 812).cuda().contiguous()
    x = x[:513]
    scores = scores[:513]
    baseline = run(parent)
    real = route_plan.make_rows
    def wrong(*args):
        tokens, experts, weights, pos = real(*args)
        return tokens.roll(1), experts, weights, pos
    with patch.object(route_plan, "make_rows", side_effect=wrong):
        bad = run(runner)
    changed = (bad != baseline).sum().item()
    assert changed > 0
    args.out.write_text(json.dumps(dict(cases=results,corrupt_token_map_changed_elements=changed),indent=2))


if __name__ == "__main__":
    main()
