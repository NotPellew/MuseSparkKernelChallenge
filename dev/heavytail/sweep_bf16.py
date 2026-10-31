"""NEVER-SUBMIT. Item 2 heavy-tailed sweep, bf16_proj. Candidate vs reference (bf16-rounded FP64 product), FP64 gold
(unrounded), and the local baseline (F.linear / router hi+lo = harness baseline).
usage: dev/gpurun .venv-judge/bin/python dev/heavytail/sweep_bf16.py CAND OUT.jsonl
x: reference.generate_input(m, layer, seed, "normal"); every non-probe row replaced by heavy_tail.rows at the
generated row's RMS (probe rows kept, so the probe check still applies).
"""
import json, os, sys, time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "dev")); sys.path.insert(0, str(Path(__file__).parent))
import reference as R  # noqa: E402
import heavy_tail as HT  # noqa: E402
from checks import relative_l2  # noqa: E402
import importlib.util  # noqa: E402

SCORED_MS = (1, 16, 32, 8, 128, 256)
MS = sorted({v for m in SCORED_MS for v in (m - 1, m, m + 1) if v >= 1})
LAYERS = ("qkv_gate", "o", "pooler", "unpooler", "router")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def main():
    cand, out_path = sys.argv[1], sys.argv[2]
    assert not os.path.exists(out_path), "exists: " + out_path
    only = os.environ.get("HT_LIMIT")  # e.g. "2" = first 2 dists only (smoke)
    dists = HT.DISTS[: int(only)] if only else HT.DISTS
    H = load(str(REPO / "dev/harness.py"), "h_bf16")
    mod = load(cand, "cand")
    w = R.generate_weights(R.WEIGHTS_SEED)
    st = mod.prepare({k: v.clone() for k, v in w.items()})
    bst = H.baseline_prepare(w)
    torch.cuda.synchronize()
    f = open(out_path, "x")
    t0 = time.time()
    for layer in LAYERS:
        for m in MS:
            d0 = R.generate_input(m, layer, seed=0)
            n = d0["config"]["n"]
            wl = w[layer][:n].double()
            for seed in HT.SEEDS:
                g0 = R.generate_input(m, layer, seed=seed, dist="normal")
                xo = g0["x"].float()
                probes = R.probe_rows(g0["x"])
                keep = torch.zeros(m, dtype=torch.bool, device="cuda"); keep[probes] = True
                rms = xo.pow(2).mean(-1).sqrt()
                for dist in dists:
                    x = HT.rows(dist, rms, xo.shape[1], seed)
                    x = torch.where(keep[:, None], xo, x).to(torch.bfloat16)
                    data = {"x": x, "config": dict(g0["config"])}
                    gold = x.double() @ wl.T
                    ref = R.ref_kernel(data, w)
                    out = mod.kernel_fn(data, st); torch.cuda.synchronize()
                    bout = H.baseline_kernel(data, bst); torch.cuda.synchronize()
                    finite = bool(torch.isfinite(out.float()).all())
                    ok, msg = R.check_implementation(data, out, w)
                    row = dict(problem="bf16_proj", layer=layer, m=m, scored=m in SCORED_MS, seed=seed, dist=dist,
                               tol=R.ROUTER_TOL if layer in R.FP32_LAYERS else R.REL_L2_TOL, finite=finite, ok=bool(ok),
                               msg=msg[:200],
                               err_ours_ref=relative_l2(out.double(), ref.double()) if finite else None,
                               err_base_ref=relative_l2(bout.double(), ref.double()),
                               err_ours_gold=relative_l2(out.double(), gold) if finite else None,
                               err_ref_gold=relative_l2(ref.double(), gold),
                               err_base_gold=relative_l2(bout.double(), gold))
                    f.write(json.dumps(row) + "\n")
            f.flush()
        print(f"{layer} done {time.time() - t0:.0f}s", flush=True)
    f.close()


if __name__ == "__main__":
    main()
