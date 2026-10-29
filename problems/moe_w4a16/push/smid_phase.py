#!/usr/bin/env python3
import importlib.util
import json
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "problems/moe_w4a16"))
sys.path.insert(0, str(HERE))
import reference
import split_geometry as sg
import work_geometry as wg

CAND = HERE / "cand_mp5_smid.py"
OUT = HERE / "results/mp5_smid.json"


def load():
    spec = importlib.util.spec_from_file_location("moe_push_mp5_smid", CAND)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def routing(data):
    ids = data["topk_ids"].cpu()
    local = ids[(ids >= 0) & (ids < 32)].long()
    counts = torch.bincount(local, minlength=32).tolist()
    jobs, experts, nonfirst = [], [], []
    for expert, count in enumerate(counts):
        if count > 8:
            for start in range(0, count, 64):
                jobs.append(min(64, count - start))
                experts.append(expert)
                nonfirst.append(start > 0)
        elif count:
            jobs.append(count)
            experts.append(expert)
            nonfirst.append(False)
    return jobs, experts, nonfirst


def capture(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


def main():
    mod = load()
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    grid = state["grid"]
    defs = tuple(mod._main_defines(state["sfx"])) + state["sfx"]
    ext = mod._ext(defs)
    flush = torch.ones(64 * 1024, 1024, device="cuda", dtype=torch.int32)
    records, checks = [], []
    for bs in (128, 256):
        same_graph = None
        for mode in ("same", "different"):
            for rep in range(5):
                if mode == "same" and rep > 0:
                    graph, out, data, meta, expected = same_graph
                else:
                    seed = 4242 + bs if mode == "same" else 5242 + bs + 1000 * rep
                    data = reference.generate_input(bs, "ep8", seed=seed, dist="normal", device="cuda")
                    jobs, experts, nonfirst = routing(data)
                    _, features = wg.metadata(jobs, experts, nonfirst)
                    meta = features
                    expected = [p["packA"] for p in sg.packs(jobs, 0)] + [p["packB"] for p in sg.packs(jobs, 1)]
                    x = data["hidden_states"].contiguous()
                    ids = data["topk_ids"].to(torch.int32).contiguous()
                    tw = data["topk_weights"].to(torch.float32).contiguous()
                    out = torch.empty((bs, 4096), dtype=torch.bfloat16, device="cuda")
                    dbg = torch.zeros(grid * 40, dtype=torch.int64, device="cuda")
                    scratch = list(state["scratch"]) + [dbg]

                    def fn():
                        ext.okc_run(state["w"], scratch, x, ids, tw, out, 0, 32, grid)

                    graph = capture(fn)
                    if mode == "same":
                        same_graph = (graph, out, data, meta, expected)
                seed = 4242 + bs if mode == "same" else 5242 + bs + 1000 * rep
                dbg = scratch[3]
                dbg.zero_()
                flush.add_(1)
                graph.replay()
                torch.cuda.synchronize()
                tt = dbg[:grid * 8].view(grid, 8).cpu().numpy()
                smids = dbg[grid * 8:2 * grid * 8].cpu().numpy()
                valid = tt[:, 0] > 0
                t0 = tt[valid, 0].min()
                for cta in range(grid):
                    records.append({
                        "bs": bs, "mode": mode, "rep": rep, "seed": seed, "cta": cta,
                        "smid": int(smids[cta]),
                        "A_end_us": float(tt[cta, 2] - t0) / 1000.0,
                        "B_end_us": float(tt[cta, 3] - t0) / 1000.0,
                        "A_us": float(tt[cta, 2] - tt[cta, 1]) / 1000.0,
                        "B_us": float(tt[cta, 3] - tt[cta, 2]) / 1000.0,
                        "packA": expected[cta], "packB": expected[grid + cta],
                        **{name: int(values[cta]) for name, values in meta.items()},
                    })
                ok, msg = reference.check_implementation(data, out, weights)
                checks.append({"bs": bs, "mode": mode, "rep": rep, "seed": seed, "ok": bool(ok), "msg": str(msg)})
                recent = records[-grid:]
                a_spread = max(r["A_end_us"] for r in recent) - min(r["A_end_us"] for r in recent)
                b_spread = max(r["B_end_us"] for r in recent) - min(r["B_end_us"] for r in recent)
                print(f"SMID_CASE bs{bs} {mode} rep{rep} seed{seed} "
                      f"A_spread={a_spread:.3f} B_spread={b_spread:.3f} "
                      f"sm_count={len(set(smids.tolist()))} check={bool(ok)}", flush=True)
                if not ok:
                    raise RuntimeError(f"reference failed bs{bs} {mode} rep{rep}: {msg}")
                if mode == "different":
                    del graph, out, data
                    torch.cuda.empty_cache()
        del same_graph
        torch.cuda.empty_cache()
    OUT.write_text(json.dumps({"records": records, "checks": checks}, indent=1) + "\n")
    print(f"SMID_WROTE {OUT} records={len(records)}", flush=True)
    print("SMID_DONE", flush=True)


if __name__ == "__main__":
    main()
