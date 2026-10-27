"""O2 -- real-HW compute-sanitizer on the MoE r19 board's mkw buckets (256/512/1024/2048).

DEV_SESSION O2: "real-HW sanitizer on MoE r19_fc mkw buckets 256/512/1024/2048 (native wgmma, a4 cold
hybrid, W128/S=8 one-pass)" -- Kimi and Grok only had judge-side coverage.

The board's prepare() builds the mkw extension and then self-tests every entry, which is far too slow
under a sanitizer. So, exactly like problems/moe_w4a16/r19/rev/san_mkw.py: set MKW_ALWAYS_BUILD=True
and KW_TABLE={} before prepare() (build + repack, no self-tests), then call `_kw_fused` with the SHIPPED
entries captured at import time. That is the same tuple the board passes, so the kernels instrumented
here are the ones that run:
    256 : _hd32(256, cold=128)    hybrid, board cold side + (2,1,128,8,1) mkw hot side
    512 : _hd32(512)              hybrid
    1024: _hd32(1024)             hybrid
    2048: (("w",(2,1,128,8,1)),("w",(2,1,128,8,1)))   KW_BIG, one pass above BS_CHUNK
plus `--native` (default on) one all-mkw pair at bs 256, the plain native-wgmma path.

Each item is checked with the problem's reference.check_implementation and `state["rdy"]` must be 0
after the call (the board's own "all waves done" counter).

The .sh runs one compute-sanitizer tool per process (racecheck / synccheck / memcheck) and then calls
`--summarize`, which folds the three ERROR SUMMARYs into one DECISION line. racecheck's documented
cp.async+mbarrier false positive class ("invalid memcpy_async synchronization") is counted separately.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dev_common as dc  # noqa: E402

REPO = HERE.parent.parent
CAND = "h200/candidates/moe_w4a16/round13/cand_r19_fc.py"
PROB = REPO / "problems" / "moe_w4a16"
BUCKETS = "256,512,1024,2048"
NATIVE = (("w", (2, 1, 128, 8, 1)), ("w", (2, 1, 128, 8, 1)))


def harness():
    sys.path.insert(0, str(PROB))
    sys.path.insert(0, str(PROB / "r18" / "rev"))
    import harness_local as H  # noqa: E402
    import reference  # noqa: E402
    from routings import make_input  # noqa: E402
    return H, reference, make_input


def measure(args) -> int:
    import torch

    out = dc.out_dir("o2")
    H, reference, make_input = harness()
    t0 = time.time()
    m = H.load_module(str((REPO / args.cand).resolve()))
    m.VERBOSE = False
    if hasattr(m, "LAB_SIZES"):
        m.LAB_SIZES = ()
    shipped = dict(getattr(m, "KW_TABLE", {}) or {})
    m.MKW_ALWAYS_BUILD = True
    m.KW_TABLE = {}          # build + repack only; no per-entry self-tests under the sanitizer
    W = H.local_weights()
    st = m.prepare(W)
    torch.cuda.synchronize()
    t_prep = time.time() - t0
    t0 = time.time()
    m._mkw_prepare(st, W, table={})
    torch.cuda.synchronize()
    t_mkw = time.time() - t0
    mkw_on = isinstance(st, dict) and "kw_occ" in st   # set by _mkw_prepare right after _mkw_build() succeeded
    dc.log(f"[o2] prepare {t_prep:.0f}s, mkw build+repack {t_mkw:.0f}s, shipped buckets {sorted(shipped)}, "
           f"mkw {'built' if mkw_on else 'OFF'}")
    if not mkw_on:
        dc.write_json(out / "o2_shapes.json", {"cand": str((REPO / args.cand).resolve()),
                                               "env": dc.rc.gpu_env(), "shipped": sorted(shipped),
                                               "mkw_off": True, "rows": [], "prepare_s": round(t_prep, 1)})
        dc.log("[o2] the mkw path did not build (state has no kw_occ; typically no sm_90 / no sf_fast on this GPU): "
               "there is nothing for the sanitizer to check -- exiting 2 so the summary says NOT verified")
        return 2

    rows = []
    items = []
    for b in (int(s) for s in args.buckets.split(",") if s):
        if b in shipped:
            items.append((b, shipped[b], f"shipped bucket {b}"))
        else:
            dc.log(f"[o2] bucket {b} not in the shipped KW_TABLE -- skipped")
    if args.native:
        items.append((256, NATIVE, "native wgmma pair at bs 256"))
    for b, kw, tag in items:
        bs = args.bs if args.bs else b
        t1 = time.time()
        try:
            d = make_input(bs, args.dist, 99 + bs)
            got = m._kw_fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], st, kw, 0, 32)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(d, got, W)
            rdy = int(st["rdy"].abs().sum()) if isinstance(st, dict) and "rdy" in st else -1
        except Exception as e:  # noqa: BLE001
            ok, msg, rdy = False, dc.fmt_exc(e, 200) if hasattr(dc, "fmt_exc") else str(e)[:200], -1
        rows.append({"bucket": b, "bs": bs, "tag": tag, "kw": repr(kw)[:120], "check": bool(ok),
                     "msg": str(msg)[:200], "rdy": rdy, "s": round(time.time() - t1, 1)})
        dc.log(f"[o2] {tag} bs={bs}: check={'ok' if ok else 'FAIL'} rdy={rdy} ({rows[-1]['s']}s)"
               + ("" if ok else f"  {str(msg)[:120]}"))

    dc.write_json(out / "o2_shapes.json", {"cand": str((REPO / args.cand).resolve()), "env": dc.rc.gpu_env(),
                                           "shipped": sorted(shipped), "rows": rows,
                                           "prepare_s": round(t_prep, 1), "mkw_s": round(t_mkw, 1)})
    print("\n" + dc.table([[r["bucket"], r["bs"], r["tag"][:34], "ok" if r["check"] else "FAIL", r["rdy"]]
                           for r in rows], ["bucket", "bs", "path", "check", "rdy"], "lllrl"), flush=True)
    return 0


def summarize(dirpath: Path) -> int:
    tools = ["racecheck", "synccheck", "memcheck"]
    res, shapes = {}, {}
    for t in tools:
        p = dirpath / f"san_{t}.log"
        if not p.exists():
            res[t] = {"missing": True}
            continue
        txt = p.read_text(errors="replace")
        errs = [int(x) for x in re.findall(r"ERROR SUMMARY:\s*(\d+) error", txt)]
        # racecheck prints "RACECHECK SUMMARY: 26 hazards displayed (25 errors, 1 warning)" instead
        errs += [int(x) for x in re.findall(r"(?:RACECHECK|SYNCCHECK|MEMCHECK) SUMMARY:[^\n(]*\((\d+)\s+error",
                                           txt)]
        classes: dict[str, int] = {}
        for line in txt.splitlines():
            if "========= " not in line:
                continue
            body = line.split("=========", 2)[-1].strip()
            for cls in ("Invalid __shared__", "Invalid __global__", "Invalid __local__", "Invalid PC",
                        "Misaligned", "Race", "Hazard", "Thread overflow", "Barrier error",
                        "invalid memcpy_async", "Invalid memcpy_async", "Warp group", "Potential RAW"):
                if cls in body:
                    classes[cls] = classes.get(cls, 0) + 1
                    break
        res[t] = {"errors": sum(errs), "reports": len(errs), "classes": classes,
                  "blocked": "ERR_NVGPUCTRPERM" in txt,
                  "no_summary": not errs}
    if (dirpath / "o2_shapes.json").exists():
        shapes = dc.read_json(dirpath / "o2_shapes.json")
    bad_shapes = [r for r in shapes.get("rows", []) if not r["check"] or r["rdy"] not in (0, -1)]
    mkw_off = bool(shapes.get("mkw_off"))
    print("")
    print(dc.table([[t, res[t].get("errors", "?"), res[t].get("reports", "-"),
                     ", ".join(f"{k}x{v}" for k, v in res[t].get("classes", {}).items()) or "-"]
                    for t in tools], ["tool", "errors", "reports", "classes"], "lrrl"), flush=True)
    fp = ("invalid memcpy_async", "Invalid memcpy_async")
    real = {t: sum(v for k, v in res[t].get("classes", {}).items() if k not in fp) for t in tools}
    fp_only = {t: res[t].get("errors", 0) - real[t] for t in tools}
    dc.write_json(dirpath / "o2_san.json", {"tools": res, "real": real, "fp_only": fp_only,
                                            "bad_shapes": bad_shapes, "shapes": shapes})
    blocked = [t for t in tools if res[t].get("blocked")]
    missing = [t for t in tools if res[t].get("missing") or res[t].get("no_summary")]
    if mkw_off:
        print("\nDECISION O2: the mkw path was OFF (no kw_occ after _mkw_prepare) -> nothing was verified", flush=True)
        return 1
    if blocked:
        print(f"\nDECISION O2: sanitizer blocked on {blocked} -> mkw buckets NOT verified", flush=True)
        return 3
    if missing:
        print(f"\nDECISION O2: no usable sanitizer summary for {missing} "
              f"(hazard classes seen: {[(t, res[t].get('classes')) for t in missing]}) -> NOT verified", flush=True)
        return 1
    hard = [t for t in tools if real[t] or (t == "memcheck" and res[t].get("errors", 0))]
    if hard or bad_shapes:
        print(f"\nDECISION O2: HAZARDS {hard or ''} / bad shapes {[r['tag'] for r in bad_shapes]} -> "
              f"real={real}, memcheck={res['memcheck'].get('errors', 0)}: do NOT submit the mkw buckets",
              flush=True)
        return 1
    print(f"\nDECISION O2: shipped mkw buckets {shapes.get('shipped', '?')} are sanitizer-clean "
          f"(racecheck/synccheck/memcheck 0 errors"
          + (f", {sum(fp_only.values())} known cp.async false positives ignored" if sum(fp_only.values()) else "")
          + f"), {len(shapes.get('rows', []))} paths checked -> buckets stand", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default=CAND)
    ap.add_argument("--buckets", default=BUCKETS)
    ap.add_argument("--bs", type=int, default=0, help="run every bucket at this bs (default: the bucket)")
    ap.add_argument("--dist", default="normal")
    ap.add_argument("--native", dest="native", action="store_true", default=True)
    ap.add_argument("--no-native", dest="native", action="store_false")
    ap.add_argument("--summarize", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        return summarize(Path(args.summarize))
    if args.dry_run:
        out = dc.out_dir("o2")
        dc.log(f"[dry-run] candidate {args.cand}, buckets {args.buckets}, native pair {args.native}")
        dc.log("[dry-run] prepare(KW_TABLE={}, MKW_ALWAYS_BUILD=True) -> _mkw_prepare(table={}) -> one "
               "_kw_fused per shipped entry, each checked + rdy==0")
        dc.log(f"[dry-run] output {dc.rel(out)}; the .sh runs compute-sanitizer racecheck/synccheck/memcheck")
        return 0
    if not os.environ.get("OKC_DEV1028_SAN") and args.summarize == "":
        dc.log("[o2] note: running without the sanitizer (this is just the correctness pass)")
    return measure(args)


if __name__ == "__main__":
    sys.exit(main())
