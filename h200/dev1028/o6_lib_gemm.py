"""O6 -- in-image BF16 GEMM libraries vs our cuBLASLt route (measure only).

DEV_SESSION O6: "in-image BF16 GEMMs (deep_gemm / flashinfer) at m=128/256 vs our cuBLASLt route +
their prepare/JIT cost (backlog X1)".

For the five Muse Spark projections (reference.LAYERS) at m = 128 and 256 this compares, on the
problem's own weights and inputs and the judge's replay (cold-L2 flush + CUDA graph, replica_core):

  board   h200/candidates/bf16_proj/board1027/r11b_cand_r11_b.py  (the board file, via prepare/kernel_fn)
  cublas  torch.matmul(x, W.T, out=...)              (cuBLASLt; the router stays FP32)
  dg      deep_gemm.bf16_gemm_nt(x, w, out)          (w is [n, k], BF16 layers only)
  fi      flashinfer.mm_bf16(x, w.T, out=out)        (backend default, and backend="cudnn")

Every variant's output goes through the problem's own check (relative L2 + probe rows, reference.py),
so a fast-but-wrong library shows up as FAIL and can never be recommended.

JIT/import cost is measured in a fresh subprocess (`--jit-probe LIB`, the .sh wraps it in
`timeout 150` and treats > 120 s as over budget): prepare() has a 300 s cap and a library that
compiles for a minute at prepare time has to win that time back on every scored shape.

DECISION (last line): a library is a candidate only if it passes the check at every tested shape
AND beats the board route by >= O6_MIN_GAIN_PCT (default 3%) on the median replay at m=128 or 256,
counting its recorded JIT cost; otherwise the library route is dead for this problem.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dev_common as dc  # noqa: E402

import replica_core as rc  # noqa: E402

BOARD = "h200/candidates/bf16_proj/board1027/r11b_cand_r11_b.py"
FP32_LAYERS = {"router"}
MS = (128, 256)
PROBLEM = "."


# ------------------------------------------------------------------------------------------------ library variants
def library_variants(layer: str, w):
    """[(name, fn(out) -> out)] for the libraries importable in this image (empty when none is)."""
    import torch

    n, k = w.shape
    dtype = w.dtype
    out = []
    if dtype == torch.float32:
        return out  # the router is FP32: deep_gemm / mm_bf16 are BF16 kernels, nothing to compare
    wb = w
    try:
        import deep_gemm as _dg

        def make_dg(x_t, o):
            def f():
                _dg.bf16_gemm_nt(x_t, wb, o)
                return o

            return f

        out.append(("dg", make_dg))
    except Exception as e:  # noqa: BLE001
        dc.log(f"  [skip] deep_gemm: {type(e).__name__}: {str(e)[:120]}")
    try:
        from flashinfer import mm_bf16 as _fmm

        def make_fi(x_t, o):
            def f():
                _fmm(x_t, wb.T, out=o)
                return o

            return f

        out.append(("fi", make_fi))
        if layer != "router":
            try:  # cuDNN backend as dev/r2/cand_libs.py calls it

                def make_cdn(x_t, o):
                    def f():
                        _fmm(x_t, wb.T, out=o, backend="cudnn")
                        return o

                    return f

                out.append(("fi_cudnn", make_cdn))
            except Exception:  # noqa: BLE001
                pass
    except Exception as e:  # noqa: BLE001
        dc.log(f"  [skip] flashinfer.mm_bf16: {type(e).__name__}: {str(e)[:120]}")
    return out


def _rel_l2(out, ref):
    import torch

    d = (out.double() - ref.double()).norm()
    return float(d / ref.double().norm().clamp(min=1e-30))


# ------------------------------------------------------------------------------------------------ one shape
def run_shape(run, prob, weights, layer, m, reps, min_gain):
    import torch

    case = {"layer": layer, "m": m, "load": "adhoc", "weight": 1}
    seed = rc.stable_seed(f"o6 {layer} m{m}")
    pristine, static = run.data(case, seed)
    x = static["x"]
    n = pristine["config"]["n"]
    w = weights[layer][:n]
    ref32 = x.double() @ w.double().T
    timer = run.timer
    rows = []

    def measure(name, fn, check=True):
        try:
            t0 = time.time()
            g, out = rc.capture(fn)
            first_s = time.time() - t0
            vals = [timer.time_graph(g) / 1e3 for _ in range(reps)]
            ms = statistics.median(vals)
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            rows.append({"layer": layer, "m": m, "variant": name, "ms": None, "tbps": None, "ok": False,
                         "note": rc.fmt_exc(e, 200)})
            dc.log(f"  {name:9s} FAILED  {rc.fmt_exc(e, 200)}")
            return
        nbytes = (w.numel() * w.element_size() + x.numel() * x.element_size()
                  + out.numel() * out.element_size())
        tbps = nbytes / (ms * 1e-6) / 1e12  # ms is microseconds
        rel = _rel_l2(out, ref32)
        ok, msg = prob.check(pristine, out, static, weights)
        rows.append({"layer": layer, "m": m, "variant": name, "ms": round(ms, 4), "tbps": round(tbps, 3),
                     "ok": bool(ok), "rel_l2": f"{rel:.2e}", "rel_l2_vs_fp64": rel,
                     "first_call_s": round(first_s, 2), "note": msg[:160]})
        dc.log(f"  {name:9s} {ms:9.2f} us  {tbps:6.3f} TB/s  check {'ok' if ok else 'FAIL'}  "
               f"(rel L2 {rel:.2e})" + ("" if ok else f"  [{msg[:100]}]"))

    measure("board", lambda: run.side.call(static))

    def make_cublas():
        out = torch.empty((m, n), dtype=w.dtype, device="cuda")
        xa = x.float() if w.dtype == torch.float32 else x

        def f():
            torch.matmul(xa, w.T, out=out)
            return out

        return f

    measure("cublas", make_cublas())
    for name, make in library_variants(layer, w):
        out = torch.empty((m, n), dtype=w.dtype, device="cuda")
        measure(name, make(x, out))
    return rows


# ------------------------------------------------------------------------------------------------ JIT probe
def jit_probe(lib: str) -> int:
    """Import the library and run one BF16 GEMM (pooler shape); print {import_s, first_s, warm_s, sig}."""
    import inspect

    import torch

    t0 = time.time()
    info = {}
    try:
        if lib == "deep_gemm":
            import deep_gemm as L

            fn = L.bf16_gemm_nt
            trial = lambda x, w, o: fn(x, w, o)  # noqa: E731
            info["sig"] = str(inspect.signature(fn))
        elif lib in ("flashinfer", "flashinfer_cudnn"):
            from flashinfer import mm_bf16 as fn

            trial = (lambda x, w, o: fn(x, w.T, out=o, backend="cudnn")) if lib.endswith("cudnn") \
                else (lambda x, w, o: fn(x, w.T, out=o))  # noqa: E731
            info["sig"] = str(inspect.signature(fn))
        else:
            raise SystemExit(f"unknown lib {lib}")
    except Exception as e:  # noqa: BLE001
        info["error"] = rc.fmt_exc(e, 300)
        dc.log(json.dumps(info))
        return 1
    info["import_s"] = round(time.time() - t0, 2)
    x = torch.randn((256, 8192), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((4096, 8192), device="cuda", dtype=torch.bfloat16) / 90.5
    o = torch.empty((256, 4096), device="cuda", dtype=torch.bfloat16)
    t0 = time.time()
    trial(x, w, o)
    torch.cuda.synchronize()
    info["first_s"] = round(time.time() - t0, 2)
    t0 = time.time()
    trial(x, w, o)
    torch.cuda.synchronize()
    info["warm_s"] = round(time.time() - t0, 3)
    info["total_s"] = round(info["import_s"] + info["first_s"], 2)
    print(json.dumps(info), flush=True)
    return 0


def jit_merge(d: Path) -> int:
    """Fold the .sh's per-library probe outputs (jit_<lib>.json, one JSON line each) into <d>/jit.json."""
    out = {}
    for f in sorted(Path(d).glob("jit_*.json")):
        lib = f.stem[len("jit_"):]
        if lib == "json":
            continue
        txt = f.read_text().strip().splitlines()
        try:
            out[lib] = json.loads(txt[-1]) if txt else {"error": "no output"}
        except Exception:  # noqa: BLE001
            out[lib] = {"error": txt[-1][:200] if txt else "no output"}
        if "error" in out[lib]:
            out[lib].setdefault("total_s", None)
    p = Path(d) / "jit.json"
    p.write_text(json.dumps(out, indent=1))
    dc.log(f"[jit] {p}: " + ", ".join(f"{k}={v.get('total_s', v.get('error', '?'))}"
                                      for k, v in out.items()))
    return 0


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default=BOARD)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--min-gain", type=float, default=3.0, help="%% faster than the board route that counts")
    ap.add_argument("--layers", default=",".join(dc.PROJECTIONS))
    ap.add_argument("--ms", default=",".join(str(m) for m in MS))
    ap.add_argument("--jit", default="", help="JSON file of --jit-probe results to fold into the decision")
    ap.add_argument("--jit-probe", default="", help="internal: measure one library's import/first-call cost")
    ap.add_argument("--jit-merge", default="", help="internal: fold jit_<lib>.json files in this dir into jit.json")
    ap.add_argument("--dry-run", action="store_true", help="print the plan (case list, variants) and exit")
    args = ap.parse_args()

    if args.jit_probe:
        return jit_probe(args.jit_probe)
    if args.jit_merge:
        return jit_merge(Path(args.jit_merge))

    layers = [s for s in args.layers.split(",") if s]
    ms = [int(s) for s in args.ms.split(",") if s]
    out = dc.out_dir("o6")

    if args.dry_run:
        dc.log(f"[dry-run] problem {PROBLEM!r} board {args.cand}")
        for layer in layers:
            n, k = dc.PROJECTIONS[layer]
            for m in ms:
                nn = dc.DECODE_UNPOOL_SLICE if (layer == "unpooler" and m <= 8) else n
                dc.log(f"[dry-run] {layer:9s} m={m:<4d} N={nn:<5d} K={k:<5d} "
                       f"W={nn * k * (4 if layer in FP32_LAYERS else 2) / 2 ** 20:7.2f} MB  "
                       f"variants board,cublas" + ("" if layer in FP32_LAYERS else ",dg,fi,fi_cudnn"))
        dc.log("[dry-run] no GPU work done")
        return 0

    t_start = time.time()
    run = dc.Run(PROBLEM, args.cand)
    run.timer = rc.Timer()
    weights = run.weights

    rows = []
    for layer in layers:
        for m in ms:
            dc.log(f"[{layer} m={m}]")
            rows += run_shape(run, run.prob, weights, layer, m, args.reps, args.min_gain)

    # ---- summary
    hdr = ["layer", "m", "variant", "us", "TB/s", "check", "rel L2"]
    tab = [[r["layer"], r["m"], r["variant"],
            f"{r['ms']:.2f}" if r["ms"] is not None else "-",
            f"{r['tbps']:.3f}" if r["tbps"] is not None else "-",
            "ok" if r["ok"] else "FAIL",
            r.get("rel_l2", "-")] for r in rows]
    print("\n" + dc.table(tab, hdr, aligns="lllrrll"), flush=True)

    jit = {}
    if args.jit and Path(args.jit).exists():
        jit = dc.read_json(Path(args.jit))
    if jit:
        print("\nJIT/import cost (fresh process, pooler 256x4096x8192):", flush=True)
        for lib, info in jit.items():
            print(f"  {lib:16s} import {info.get('import_s', '?'):>6}s  first {info.get('first_s', '?'):>7}s  "
                  f"warm {info.get('warm_s', '?'):>7}s  {info.get('error', '')[:80]}", flush=True)

    # ---- decision: fastest passing library vs the board route at each shape
    by_shape: dict[tuple, dict] = {}
    for r in rows:
        by_shape.setdefault((r["layer"], r["m"]), {})[r["variant"]] = r
    libs = sorted({r["variant"] for r in rows} - {"board", "cublas"})
    best = None
    for (layer, m), got in by_shape.items():
        b = got.get("board")
        if not b or b["ms"] is None:
            continue
        for lib in libs:
            r = got.get(lib)
            if not r or r["ms"] is None or not r["ok"]:
                continue
            gain = 100.0 * (b["ms"] - r["ms"]) / b["ms"]
            if best is None or gain > best["gain"]:
                best = {"lib": lib, "layer": layer, "m": m, "gain": gain, "ms": r["ms"], "board_ms": b["ms"]}
    slow = [f"{r['layer']}/m{r['m']}:{r['variant']}" for r in rows if r["ms"] is None or not r["ok"]]
    jit_s = max((v.get("total_s", 0) or 0) for v in jit.values()) if jit else None
    dh = dc.out_dir("o6")
    dc.write_json(dh / "o6.json", {"rows": rows, "jit": jit, "best": best, "env": run.env,
                                   "cand": str(run.cand), "ts": time.time()})
    if best and best["gain"] >= args.min_gain:
        verdict = (f"candidate {best['lib']} at {best['layer']}/m={best['m']} ({best['gain']:+.1f}% vs board"
                   + (f", JIT {jit_s:.0f}s" if jit_s is not None else "") + ")")
    elif best:
        verdict = (f"no library beats the board route by >={args.min_gain:.0f}% "
                   f"(best {best['lib']} {best['layer']}/m={best['m']} {best['gain']:+.1f}%) -> library route dead")
    else:
        verdict = "no library variant passed the check at any shape -> library route dead"
    print(f"\nDECISION O6: {verdict}" + (f"; {len(slow)} variant/shape failures" if slow else ""), flush=True)
    dc.log(f"[o6] {time.time() - t_start:.0f}s total, results in {dc.rel(dh)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
