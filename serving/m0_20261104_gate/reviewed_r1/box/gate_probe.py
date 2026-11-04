#!/usr/bin/env python3
"""Gate measurement on the H200 (PREREG.md): frozen M0d (module 36e9d2b9), stock Marlin and the module's FP64 oracle on the
self-test's own inputs, for 21 real (layer, rank) items; element-level evidence, candidate statistics, planted defects.
Report only. Runs inside the judge image (run_gate.sh), one stage per process:

  m0dwarm   build M0d's two SC6 libraries (Arm A default) while the weights download
  measure   every item in manifest/items.json order, as its slices arrive; per item a JSON + two CSV tables, written at once

Reuses by pinned md5 (checked here): serving/m0_20261104_realprobe/box/realprobe.py (its pins check, module import, real
post-expert norm, slice loading, FastMoe rebuild without the self-test) and, through it, the qualification driver m0_box.py
(stock Marlin). Nothing here changes the module: the FastMoe is built by the module's own functions from the slice's bytes,
exactly as `realprobe.rebuild_fast` did for the batch's recomputation.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
GATE = HERE.parent
REPO = GATE.parents[1]
RP_PATH = REPO / "serving/m0_20261104_realprobe/box/realprobe.py"
RP_MD5 = "29f0846e1981e24db25d4bfebb650044"
DEV = os.environ.get("GATE_DEVICE", "cuda")                       # "cpu" only in the CPU fixtures
MANIFEST = Path(os.environ.get("GATE_MANIFEST_DIR", str(GATE / "manifest")))   # another dir only in the CPU fixtures
FULL_T = (1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 32, 128, 256, 385, 400)
ISO_T = (32, 128, 1024)            # iso32 / iso128: the self-test's; iso1024 (32 rows per expert): the candidate block unit
EXPERT_P, ROW_P = 5, 7             # PREREG 4: the qualification's planted expert (local 5) and row (7)
ROW_CSV = ["layer", "rank", "case", "arm", "row", "rel", "cf_rel", "excess", "bias", "n_sig", "ulpmax", "ndiff", "ndiff_sig", "n1", "n2p_sig",
           "share", "floor", "dom", "dom_n", "nonfinite"]
BLOCK_CSV = ["layer", "rank", "case", "arm", "block", "rel", "cf_rel", "excess", "bias", "n_sig", "ulpmax", "ndiff", "n1"]


def load_by_path(name, path, want):
    if hashlib.md5(Path(path).read_bytes()).hexdigest() != want:
        raise SystemExit(f"PIN MISMATCH {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rp = load_by_path("realprobe", RP_PATH, RP_MD5)
sys.path.insert(0, str(HERE))
import gate_lib as G  # noqa: E402


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(p: Path, v):
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(v, default=str))
    t.replace(p)


def progress(out: Path, s: str):
    t = out / "progress.tmp"
    t.write_text(f"{s}\n{now()}\n")
    t.replace(out / "progress.txt")


def fnum(v):
    return "" if v is None else (f"{v:.6g}" if isinstance(v, float) else str(v))


# --------------------------------------------------------------------------------------------- stage: m0dwarm
def stage_m0dwarm(a, out: Path, res: dict) -> dict:
    B = rp.m0box()
    res["env"] = rp.pins_check(B)
    M = rp.fast_module(B)
    defines = M._kernel_defines(prmt=True, sc6=True)
    res["defines"] = [list(d) for d in defines]
    t0 = time.time()
    for d in defines:
        progress(out, f"cpu:m0dwarm:build:{len(res.setdefault('built', []))}")
        M._load_kernel(d, time.monotonic() + M._BUILD_TIMEOUT_S)
        res["built"].append(round(time.time() - t0, 1))
    res["seconds"] = round(time.time() - t0, 1)
    res["verdict"] = "REPORT"
    return res


# --------------------------------------------------------------------------------------------- stage: measure
def module_values(M, case, out, ref, store):
    """The module's own gate values (its _rel_l2 / _row_rel), exactly as the batch's recomputation (replay_selftest)."""
    v = {"row": float(M._row_rel(out, ref).max())}
    if not (case.startswith("T") and int(case[1:]) < 8):
        v["batch"] = M._rel_l2(out, ref)
    if case.startswith("iso"):
        blk = out.shape[0] // 32
        v["expert"] = max(M._rel_l2(out[e * blk:(e + 1) * blk], ref[e * blk:(e + 1) * blk]) for e in range(32))
    if case.startswith("T") and int(case[1:]) < 8:
        store.append((out, ref))
    return v


def reproduce(expected: dict, got: dict) -> list:
    """Every recorded value of every gate the batch recorded for this item must be reproduced (rel diff <= 1e-9)."""
    bad = []
    for lab, vals in expected.items():
        if lab == "empty":
            continue
        g = got.get(lab)
        for k, want in vals.items():
            have = None if g is None else g.get(k)
            if have is None or abs(have - want) > 1e-9 * max(abs(want), 1e-30):
                bad.append([lab, k, want, have])
    return bad


def stats_rows(L, r, case, arm, rs, wr):
    n = len(rs["rel"])
    cols = {k: rs[k].tolist() for k in ("rel", "cf_rel", "excess", "bias", "n_sig", "ulpmax", "ndiff", "ndiff_sig", "n1", "n2p_sig", "share", "floor",
                                        "dom", "dom_n", "nonfinite")}
    for i in range(n):
        wr.writerow([L, r, case, arm, i] + [fnum(cols[k][i]) if not (isinstance(cols[k][i], float) and cols[k][i] != cols[k][i]) else "nan"
                                            for k in ROW_CSV[5:]])


def measure_item(B, M, S, tc, it, expected, out: Path, deadline: float) -> dict:
    import torch

    L, r = it["layer"], it["rank"]
    lo = 32 * r
    tag = f"L{L}.r{r}"
    small = rp.load_small(S, L)
    t = rp.rank_tensors(S, L, r, small)
    ns = types.SimpleNamespace(**{k: t[k].to(DEV) for k in B.NATIVES})
    del t
    norm = rp.real_post_norm(small["post_expert_norm.weight"], float(tc["post_norm_eps"]), L)
    fast = rp.rebuild_fast(M, ns, norm, lo)
    if fast is None:
        raise RuntimeError("the module refused the norm gain (rebuild_fast returned None)")
    gs13, gs2, eff = fast.weights[2], fast.weights[5], 1.0 + fast.weights[7].float()
    eff_bf16 = norm._get_effective_weight().detach().to(torch.bfloat16)
    jstar = int(eff_bf16.float().argmax())
    w = {"w13": ns.gate_up_proj, "w13_sf": ns.gate_up_proj_weight_scale, "w13_gs2": ns.gate_up_proj_weight_scale_2, "w2": ns.down_proj,
         "w2_sf": ns.down_proj_weight_scale, "w2_gs": ns.down_proj_weight_scale_2}
    stock = B.marlin_stock(w, eff_bf16, lo)
    rec = {"layer": L, "rank": r, "role": it["role"], "utc_start": now(), "build": rp.build_of(fast.defines[0]), "defines": [list(d) for d in fast.defines],
           "gain_argmax": jstar, "gain_max": float(eff_bf16.float().max()), "gain_median": float(eff_bf16.float().median()),
           "cases": {}, "worst_rows": {}, "failing_dumps": [], "defects": []}
    got = {}
    pooled = {"m0d": [], "stock": []}
    keep = {}
    rows_f = gzip.open(out / f"{tag}_rows.csv.gz", "wt", newline="")
    rw = csv.writer(rows_f)
    rw.writerow(ROW_CSV)
    blocks_f = open(out / f"{tag}_blocks.csv", "w", newline="")
    bw = csv.writer(blocks_f)
    bw.writerow(BLOCK_CSV)
    cases = [(f"T{x}", *M._synthetic(x, 256, lo, 4242 + x, DEV)) for x in FULL_T] + \
            [(f"iso{x}", *M._isolation(x, 256, lo, 7000 + x, DEV)) for x in ISO_T]
    for case, x, ids, tw in cases:
        if time.time() > deadline:
            raise TimeoutError("internal deadline inside an item")
        ref = M._reference(ns, x, ids, tw, gs13, gs2, eff, lo)
        arms = {"m0d": M._run(fast, x, ids, tw), "stock": stock(x, ids, tw)}
        s2 = stock(x, ids, tw)
        torch.cuda.synchronize() if DEV == "cuda" else None
        c = {"rows": int(x.shape[0]), "stock_aa_bitequal": bool(torch.equal(arms["stock"].view(torch.int16), s2.view(torch.int16)))}
        for arm, o in arms.items():
            store = pooled[arm] if case.startswith("T") and int(case[1:]) < 8 else []
            mv = module_values(M, case, o, ref, store)
            if arm == "m0d" and case != "iso1024":
                got[case] = dict(mv)
            gl = G.module_gates(case, o, ref)
            bs = G.batch_stats(o, ref)
            rs = G.row_stats(o, ref)
            stats_rows(L, r, case, arm, rs, rw)
            wi = int(rs["rel"].argmax())
            c[arm] = {"module": mv, "gates": gl, "fails": G.gate_fails(case, {**gl, **{k: mv[k] for k in mv}}), "batch": bs,
                      "dominant_1ulp_rows": int(((rs["dom_n"] == 1) & (rs["share"] >= 0.5)).sum()),
                      "rows_n2p_sig": int((rs["n2p_sig"] > 0).sum()), "ndiff": int(rs["ndiff"].sum()), "n1": int(rs["n1"].sum()),
                      "ndiff_sig": int(rs["ndiff_sig"].sum()), "n2p_sig": int(rs["n2p_sig"].sum()), "elements": int(o.numel())}
            rec["worst_rows"][f"{case}|{arm}"] = G.elem_dump(o, ref, wi)
            if case.startswith("iso"):
                bk = G.block_stats(o, ref, 32)
                for e in range(32):
                    bw.writerow([L, r, case, arm, e] + [fnum(float(bk[k][e]) if bk[k].dtype.is_floating_point else int(bk[k][e]))
                                                        for k in BLOCK_CSV[5:]])
        for f in it["failing"]:   # the batch's failing gates: the full three vectors of M0d's worst row there
            if f["case"] == case and f["gate"] in ("row", "expert", "batch"):
                rs = G.row_stats(arms["m0d"], ref)
                wi = int(rs["rel"].argmax())
                rec["failing_dumps"].append({"case": case, "gate": f["gate"], "row": wi, "oracle": G.bits_list(ref[wi]),
                                             "m0d": G.bits_list(arms["m0d"][wi]), "stock": G.bits_list(arms["stock"][wi])})
        rec["cases"][case] = c
        if case in ("T128", "iso32", "iso1024"):
            keep[case] = (x, ids, tw, ref, arms["m0d"], arms["stock"])
        del arms, s2
    for arm in ("m0d", "stock"):   # the pooled T < 8 gate (28 rows) and its counterfactual
        o = torch.cat([p[0] for p in pooled[arm]])
        ref = torch.cat([p[1] for p in pooled[arm]])
        b = G.batch_stats(o, ref)
        rec["cases"].setdefault("pooled", {})[arm] = {"module": {"batch": M._rel_l2(o, ref)}, "gates": {"pooled": b["rel"], "cf_pooled": b["cf_rel"]},
                                                     "fails": G.gate_fails("pooled", {"pooled": M._rel_l2(o, ref), "cf_pooled": b["cf_rel"]})}
        if arm == "m0d":
            got["T<8 pooled"] = {"batch": M._rel_l2(o, ref)}
            if any(f["case"] == "pooled" for f in it["failing"]):
                rs = G.row_stats(o, ref)
                wi = int(rs["rel"].argmax())
                so = torch.cat([p[0] for p in pooled["stock"]])
                rec["failing_dumps"].append({"case": "pooled", "gate": "pooled", "row": wi, "oracle": G.bits_list(ref[wi]), "m0d": G.bits_list(o[wi]),
                                             "stock": G.bits_list(so[wi])})
    rec["reproduction_mismatches"] = reproduce(expected, got)
    rec["reproduced"] = not rec["reproduction_mismatches"]
    rows_f.close()
    blocks_f.close()
    rec["defects"] = planted(B, M, ns, norm, fast, lo, jstar, keep, gs13, gs2, eff)
    rec["utc_end"] = now()
    del fast, stock, ns, keep
    torch.cuda.empty_cache() if DEV == "cuda" else None
    return rec


def planted(B, M, ns, norm, fast, lo, jstar, keep, gs13, gs2, eff) -> list:
    """PREREG 4: every planted defect, on this item, with every candidate statistic on its unit."""
    import torch

    out = []
    blk = slice(32 * EXPERT_P, 32 * EXPERT_P + 32)   # iso1024: local expert 5's 32 rows

    def block_unit(o, ref):
        bs = G.block_stats(o, ref, 32)
        rs = G.row_stats(o[blk], ref[blk])
        b = G.batch_stats(o, ref)
        return {"unit": "block", **G_unit(bs, EXPERT_P), "row_max_ulpmax": int(rs["ulpmax"].max()), "row_max_excess": float(rs["excess"].max()),
                "batch_rel": b["rel"]}

    def row_unit(o, ref, i):
        rs = G.row_stats(o, ref)
        b = G.batch_stats(o, ref)
        return {"unit": "row", **G_unit(rs, i), "batch_rel": b["rel"]}

    x, ids, tw, ref, m0, _ = keep["iso1024"]
    mask = torch.zeros(ref.shape[0], dtype=torch.bool, device=ref.device)
    mask[blk] = True
    target = (G.EXPERT_TOL * G.ROW_TOL) ** 0.5
    o, frac, e = G.tuned_bump(m0, ref, mask, target, (target / 5.6e-3) ** 2, 1)
    out.append({"defect": "Q-expert", "required": True, "frac": frac, "achieved_rel": e, **block_unit(o, ref)})
    tw2 = tw.clone()
    tw2[blk, 0] *= 1.0 + 3.8e-3
    o = M._run(fast, x, ids, tw2)
    out.append({"defect": "K-expert", "required": True, **block_unit(o, ref)})
    for name, ch, kb, req in (("K-scale16", jstar, 16, True), ("K-scale1", jstar, 1, False), ("K-scale16-mid", 2048, 16, False)):
        sf, ch_rec = G.scale_bytes_defect(ns.down_proj_weight_scale, EXPERT_P, ch, kb)
        ns2 = types.SimpleNamespace(**{**vars(ns), "down_proj_weight_scale": sf})
        f2 = rp.rebuild_fast(M, ns2, norm, lo)
        o = M._run(f2, x, ids, tw)
        out.append({"defect": name, "required": req, "channel": ch, "kblocks": kb, "scale_bytes": ch_rec,
                    "same_build": [list(d) for d in f2.defines] == [list(d) for d in fast.defines], **block_unit(o, ref)})
        del f2, ns2, sf
    x, ids, tw, ref, m0, _ = keep["T128"]
    mask = torch.zeros(ref.shape[0], dtype=torch.bool, device=ref.device)
    mask[ROW_P] = True
    target = 1.5 * G.ROW_TOL
    o, frac, e = G.tuned_bump(m0, ref, mask, target, (target / 1.12e-2) ** 2, 2, cap1=True)
    out.append({"defect": "Q-row", "required": True, "frac": frac, "achieved_rel": e, **row_unit(o, ref, ROW_P)})
    j0 = 16 * (jstar // 16)
    o = m0.clone()
    o[ROW_P, j0:j0 + 16] = (o[ROW_P, j0:j0 + 16].double() * 2).float().to(torch.bfloat16)
    out.append({"defect": "O-group16", "required": True, "group_start": j0, **row_unit(o, ref, ROW_P)})
    o = m0.clone()
    dom = int(ref[ROW_P].double().abs().argmax())
    od = G.ordv(o[ROW_P, dom:dom + 1])
    o[ROW_P, dom] = G.from_ord(od + torch.where(od >= 0, 4, -4))[0]
    out.append({"defect": "O-elem4", "required": False, "element": dom, **row_unit(o, ref, ROW_P)})
    x, ids, tw, ref, m0, _ = keep["iso32"]
    mask = torch.zeros(ref.shape[0], dtype=torch.bool, device=ref.device)
    mask[EXPERT_P] = True
    target = (G.EXPERT_TOL * G.ROW_TOL) ** 0.5
    o, frac, e = G.tuned_bump(m0, ref, mask, target, (target / 5.6e-3) ** 2, 1)
    out.append({"defect": "Q-expert-iso32", "required": False, "frac": frac, "achieved_rel": e, **row_unit(o, ref, EXPERT_P)})
    return out


def G_unit(st: dict, i: int) -> dict:
    return {k: (float(st[k][i]) if st[k].dtype.is_floating_point else int(st[k][i])) for k in ("rel", "cf_rel", "excess", "bias", "n_sig", "ulpmax")}


def stage_measure(a, out: Path, res: dict) -> dict:
    import torch

    B = rp.m0box()
    res["env"] = rp.pins_check(B)
    res["server_flags"] = rp.publish_judge()
    M = rp.fast_module(B)
    tc, _ = rp.official_configs()
    torch.set_grad_enabled(False)
    S = rp.Scratch()
    items = json.loads((MANIFEST / "items.json").read_text())["items"]
    expected = json.loads((MANIFEST / "expected_gates.json").read_text())["gates"]
    deadline = time.time() + a.budget_s
    res.update(items_planned=len(items), items_done=[], items_failed=[], started_epoch=time.time())
    (out / "items").mkdir(exist_ok=True)
    for it in items:
        L, r = it["layer"], it["rank"]
        tag = f"L{L}.r{r}"
        ids = [f"L{L}.{s}" for s in rp.SMALL] + [f"L{L}.r{r}.{s}" for s in rp.BIG]
        if time.time() > deadline:
            res["items_failed"].append({"item": tag, "why": "NO TIME"})
            continue
        if not S.wait(ids, deadline, out, tag):
            res["items_failed"].append({"item": tag, "why": "NO DATA"})
            write_json(out / "stage_measure.json", res)
            continue
        progress(out, f"gpu:measure:{tag}")
        t0 = time.time()
        try:
            rec = measure_item(B, M, S, tc, it, expected[tag], out / "items", deadline)
            rec["seconds"] = round(time.time() - t0, 1)
            write_json(out / "items" / f"{tag}.json", rec)
            res["items_done"].append(tag)
            print(f"{tag} {it['role']}: reproduced={rec['reproduced']} {rec['seconds']}s", flush=True)
        except Exception as exc:  # noqa: BLE001  (recorded; the next item still runs)
            res["items_failed"].append({"item": tag, "why": f"ERROR {type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-3000:]})
            print(f"{tag}: ERROR {type(exc).__name__}: {exc}", flush=True)
            try:
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
        write_json(out / "stage_measure.json", res)
    res["verdict"] = "REPORT"
    return res


STAGES = {"m0dwarm": stage_m0dwarm, "measure": stage_measure}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-s", type=float, default=600.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"stage": a.stage, "started_utc": now()}
    try:
        res = STAGES[a.stage](a, out, res)
        res["ended_utc"] = now()
        write_json(out / f"stage_{a.stage}.json", res)
        progress(out, f"done:{a.stage}")
        return 0
    except BaseException as exc:  # noqa: BLE001
        res.update(verdict="CRASH", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-6000:], ended_utc=now())
        write_json(out / f"stage_{a.stage}.json", res)
        traceback.print_exc()
        return 4


if __name__ == "__main__":
    sys.exit(main())
