"""Sweep the CUTLASS variants of cutl.py (and their runtime scheduler knobs) at the decode verify shapes, cold-L2 graph
replay timing (measure.py's method), output checked against an FP32 reference.
usage: python3 sweep_cutl.py [layers=pr,un,o] [Ts=128,256]      env GLT_VARIANTS=0,1,... to restrict"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cutl  # noqa: E402
import measure as M  # noqa: E402

dev = torch.device("cuda")


def opt_grid(sched):
    if sched == "pp":
        return [dict(decomp=0, splits=1, raster=r, swizzle=s, red=0) for r in (0, 1, 2) for s in (1, 2)]
    g = [dict(decomp=1, splits=1, raster=r, swizzle=s, red=0) for r in (0, 1) for s in (1, 2)]
    g += [dict(decomp=2, splits=k, raster=0, swizzle=1, red=0) for k in (2, 3, 4)]
    g += [dict(decomp=3, splits=1, raster=r, swizzle=s, red=red) for r in (0, 1) for s in (1, 2) for red in (0, 1)]
    g += [dict(decomp=0, splits=1, raster=0, swizzle=1, red=0)]
    return g


def main():
    layers = (sys.argv[1] if len(sys.argv) > 1 else "pr,un,o").split(",")
    Ts = [int(t) for t in (sys.argv[2] if len(sys.argv) > 2 else "128,256").split(",")]
    sel = os.environ.get("GLT_VARIANTS")
    vs = [v for v in cutl.VARIANTS if sel is None or str(v[0]) in sel.split(",")]
    t0 = time.time()
    ext = cutl.build()
    print(f"cutl build/load {time.time() - t0:.0f}s", flush=True)
    w = M.make_weights()
    ws = torch.empty(256 << 20, device=dev, dtype=torch.uint8)
    res = []
    for T in Ts:
        for name in layers:
            N, K, od = M.LAYERS[name]
            f32 = od == torch.float32
            x = (torch.randn(T, K, device=dev) * 0.5).to(torch.bfloat16)
            ref = x.float() @ w[name].float().t()
            out = torch.empty(T, N, device=dev, dtype=od)
            base = M.time_fn(lambda: torch.mm(x, w[name].t(), out_dtype=od) if f32 else torch.mm(x, w[name].t()))
            print(M.report(name, T, base, "torch.mm (np2c pr path)" if f32 else "torch.mm"), flush=True)
            rows = []
            for v in vs:
                vid, sched = v[0], v[7]
                for o in opt_grid(sched):
                    args = (o["decomp"], o["splits"], o["raster"], o["swizzle"], 132, o["red"])
                    need = ext.ws(vid, f32, T, N, K, *args)
                    if need < 0 or need > ws.numel():
                        continue
                    out.fill_(float("nan"))
                    rc = ext.run(vid, x, w[name], out, ws, *args)
                    torch.cuda.synchronize()
                    if rc != 0:
                        continue
                    err = float((out.float() - ref).norm() / ref.norm())
                    if not err < 1e-2:
                        print(f"  BAD v{vid} {o} err {err}", flush=True)
                        continue
                    us = M.time_fn(lambda: ext.run(vid, x, w[name], out, ws, *args), 20)
                    rows.append({"vid": vid, "v": list(v), "opt": o, "us": us, "err": err, "ws": need})
            rows.sort(key=lambda r: r["us"])
            for r in rows[:8]:
                r["us_full"] = M.time_fn(lambda: ext.run(r["vid"], x, w[name], out, ws, r["opt"]["decomp"], r["opt"]["splits"],
                                                         r["opt"]["raster"], r["opt"]["swizzle"], 132, r["opt"]["red"]))
            rows[:8] = sorted(rows[:8], key=lambda r: r["us_full"])
            print(f"== {name} T={T}: {len(rows)} valid", flush=True)
            for r in rows[:8]:
                print("   " + M.report(name, T, r["us_full"], f"v{r['v']} {r['opt']} ws {r['ws'] >> 10} KB"), flush=True)
            # best per variant (eager-like screening value)
            best = {}
            for r in rows:
                best.setdefault(r["vid"], r)
            print("   per variant: " + "  ".join(f"v{k} {b['us']:.1f}" for k, b in sorted(best.items())), flush=True)
            res.append({"layer": name, "T": T, "torch_mm": base, "rows": rows})
    tag = os.environ.get("GLT_TAG", "cutl")
    with open(os.path.join(M.OUT, f"sweep_{tag}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("SWEEP CUTL DONE", flush=True)


if __name__ == "__main__":
    main()
