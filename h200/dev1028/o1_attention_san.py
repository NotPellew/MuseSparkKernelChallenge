"""O1 -- real-HW compute-sanitizer on the attention r11 board's B33-64 verify routes.

DEV_SESSION O1: "real-HW compute-sanitizer (racecheck + synccheck + memcheck) on attention r11_b B33-64
routes (WV9 static SYNC, merge_t<4)" -- both reviews only saw the sm_120 emulation.

What runs: the board file's kernel_fn for batch 33 / 48 / 64, full layer, q_len 8, ctx 20000. Those
shapes are not in the board's `_TABLE`, so the r11 branch of the route chooser picks
    ("wv9", (132 // b, (128, 4, 2, 0, 0), "t"))     # split counts 4 / 2 / 2, static SYNC, merge_t
on sm_90 (`_mt_ok()` is true there: M2 = WV8 + WV9 + merge_t). merge_t needs thread-block clusters and
only exists in the sm_90 build, so on the local RTX 5070 Ti (sm_120) the same shapes take the emulated
fallback instead -- that is exactly the gap this item closes on H200.

The .sh runs this file once per tool with `compute-sanitizer --kernel-name regex:wv9` (plus `wv9m` for
merge_t) so only the routed kernels are instrumented, then calls `--summarize` on the logs.

Route evidence: `--check-route` (default on, off under the sanitizer) profiles one eager call per shape
and prints the kernel names, so a run that silently fell back to another route is visible.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dev_common as dc  # noqa: E402

CAND = "h200/candidates/attention_decode/round13/cand_r11_frozen_b.py"
PROBLEM = "problems/attention_decode"
SHAPES = "33,48,64"
Q_LEN = 8
CTX = 20000


def case_for(b: int) -> dict:
    return {"batch": b, "ctx": CTX, "layer": "full", "heads": "tp8", "q_len": Q_LEN, "page": 1,
            "load": "adhoc o1", "weight": 1}


def measure(args) -> int:
    import torch

    out = dc.out_dir("o1")
    run = dc.Run(PROBLEM, args.cand)
    batches = [int(s) for s in args.shapes.split(",") if s]
    rows = []
    for b in batches:
        case = case_for(b)
        label = dc.rc.case_label(case)
        seed = rc_seed(label)
        t0 = time.time()
        d = run.prob.make_input(case, seed)
        static = rc_clone(d)
        names = []
        if args.check_route:
            from torch.profiler import profile

            run.side.call(static)
            torch.cuda.synchronize()
            with profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                run.side.call(static)
                torch.cuda.synchronize()
            names = sorted({e.key for e in prof.key_averages() if e.device_type.name == "CUDA"
                            or "wv9" in e.key or "attn" in e.key or "lsk" in e.key})
        o = run.side.call(static)
        torch.cuda.synchronize()
        ok, msg = run.check(d, o, static)
        rdy = route_names(names)
        rows.append({"batch": b, "label": label, "check": bool(ok), "msg": msg[:200],
                     "route_kernels": rdy, "kernels": names[:40], "s": round(time.time() - t0, 1)})
        dc.log(f"[b={b}] check={'ok' if ok else 'FAIL'} route={','.join(rdy) or '?'} "
               f"({time.time() - t0:.0f}s) {'' if ok else msg[:120]}")
    dc.write_json(out / "o1_shapes.json", {"cand": str(run.cand), "env": run.env, "q_len": Q_LEN, "ctx": CTX,
                                           "rows": rows, "prepare_s": round(run.side.prepare_s, 1)})
    print("\n" + dc.table([[r["batch"], r["label"][:44], "ok" if r["check"] else "FAIL",
                           ",".join(r["route_kernels"]) or "?"] for r in rows],
                          ["batch", "shape", "check", "wv9/merge_t kernels seen"], aligns="llll"), flush=True)
    if args.check_route:
        emu = [r["batch"] for r in rows if not any("wv9" in k for k in r["route_kernels"])]
        if emu:
            dc.log(f"[o1] WARNING: no wv9 kernel at batch {emu}: this GPU took the fallback route "
                   f"(cc {run.env['cc']}); the sanitizer would not cover the WV9 path")
    return 0


def route_names(names: list[str]) -> list[str]:
    keep = ("wv9", "wv9m", "wv_merge", "merge_t", "attn_bnd", "lsk")
    return [n for n in names if any(k in n for k in keep)]


def summarize(dirpath: Path, shapes: list[int]) -> int:
    """Read san_<tool>.log files: ERROR SUMMARY per tool + hazard classes, then one DECISION line."""
    tools = ["racecheck", "synccheck", "memcheck"]
    res = {}
    for t in tools:
        p = dirpath / f"san_{t}.log"
        if not p.exists():
            res[t] = {"missing": True}
            continue
        txt = p.read_text(errors="replace")
        errs = [int(m) for m in __import__("re").findall(r"ERROR SUMMARY:\s*(\d+) error", txt)]
        # racecheck prints "RACECHECK SUMMARY: 26 hazards displayed (25 errors, 1 warning)" instead
        errs += [int(x) for x in __import__("re").findall(
            r"(?:RACECHECK|SYNCCHECK|MEMCHECK) SUMMARY:[^\n(]*\((\d+)\s+error", txt)]
        blocked = "ERR_NVGPUCTRPERM" in txt or "permission" in txt.lower() and "sanitizer" not in txt.lower()
        classes: dict[str, int] = {}
        for line in txt.splitlines():
            if "========= " not in line:
                continue
            body = line.split("=========", 2)[-1].strip()
            for cls in ("Invalid __shared__", "Invalid __global__", "Invalid __local__", "Invalid PC",
                        "Misaligned", "Race", "Hazard", "Thread overflow", "Barrier error",
                        "Invalid memcpy_async", "invalid memcpy_async", "Warp group", "Potential RAW"):
                if cls in body:
                    classes[cls] = classes.get(cls, 0) + 1
                    break
        res[t] = {"errors": sum(errs), "reports": len(errs), "classes": classes, "blocked": blocked,
                  "no_summary": not errs, "log": str(p)}
    print("")
    print(dc.table([[t, res[t].get("errors", "?"), res[t].get("reports", "-"),
                     ", ".join(f"{k}x{v}" for k, v in res[t].get("classes", {}).items()) or "-"]
                    for t in tools], ["tool", "errors", "reports", "classes"], "lrrl"), flush=True)
    # the documented false positive: cp.async + mbarrier rings report "invalid memcpy_async synchronization"
    fp = ("invalid memcpy_async", "Invalid memcpy_async")
    real = {t: sum(v for k, v in res[t].get("classes", {}).items() if k not in fp) for t in tools}
    fp_only = {t: res[t].get("errors", 0) - real[t] for t in tools}
    blocked = [t for t in tools if res[t].get("blocked")]
    missing = [t for t in tools if res[t].get("missing") or res[t].get("no_summary")]
    hard = {t: res[t].get("errors", 0) for t in tools if t not in fp_only or real[t]}
    bad = [t for t in ("racecheck", "synccheck", "memcheck")
           if res[t].get("missing") or real[t] or (t == "memcheck" and res[t].get("errors", 0))]
    dc.write_json(dirpath / "o1_san.json", {"tools": res, "real": real, "fp_only": fp_only,
                                            "shapes": shapes})
    if blocked:
        print(f"\nDECISION O1: sanitizer blocked on {blocked} (counters not permitted) -> NOT verified", flush=True)
        return 3
    if missing:
        print(f"\nDECISION O1: no usable sanitizer summary for {missing} "
              f"(hazard classes seen: {[(t, res[t].get('classes')) for t in missing]}) -> NOT verified", flush=True)
        return 1
    if bad:
        print(f"\nDECISION O1: HAZARDS on the WV9 route (b={','.join(str(s) for s in shapes)}) in {bad}: "
              f"real={real}, memcheck={res['memcheck'].get('errors', 0)}, fp-async={fp_only} -> do NOT submit "
              "this route", flush=True)
        return 1
    print(f"\nDECISION O1: WV9 static-SYNC + merge_t route at b={','.join(str(s) for s in shapes)} is "
          f"sanitizer-clean (racecheck/synccheck/memcheck 0 errors"
          + (f", {sum(fp_only.values())} known cp.async false positives ignored" if sum(fp_only.values()) else "")
          + ") -> route stands", flush=True)
    return 0


def rc_seed(label: str) -> int:
    import replica_core as rc
    return rc.stable_seed(label)


def rc_clone(d):
    import replica_core as rc
    return rc.clone_data(d)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default=CAND)
    ap.add_argument("--shapes", default=SHAPES)
    ap.add_argument("--check-route", dest="check_route", action="store_true", default=True)
    ap.add_argument("--no-check-route", dest="check_route", action="store_false")
    ap.add_argument("--summarize", default="", help="dir with san_<tool>.log files")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        return summarize(Path(args.summarize), [int(s) for s in args.shapes.split(",") if s])
    if args.dry_run:
        out = dc.out_dir("o1")
        dc.log(f"[dry-run] problem {PROBLEM} candidate {args.cand}, batches {args.shapes}, "
               f"full layer, q_len {Q_LEN}, ctx {CTX}")
        for b in (int(s) for s in args.shapes.split(",") if s):
            c = case_for(b)
            dc.log(f"[dry-run] b={b:<3d} {dc.rc.case_label(c)[:60]}  expect route "
                   f'("wv9", ({132 // b}, (128, 4, 2, 0, 0), "t")) = static SYNC + merge_t')
        dc.log(f"[dry-run] output {dc.rel(out)}; the .sh runs compute-sanitizer --kernel-name "
               "regex:wv9|wv9m per tool")
        return 0
    return measure(args)


if __name__ == "__main__":
    sys.exit(main())
