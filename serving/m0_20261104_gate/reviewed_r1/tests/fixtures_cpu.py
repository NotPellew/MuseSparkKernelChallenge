#!/usr/bin/env python3
"""CPU fixtures for the gate measurement (host .venv torch, CPU only; no GPU, no network, no sm_90a kernel).

  .venv/bin/python -I serving/m0_20261104_gate/tests/fixtures_cpu.py

L  box/gate_lib.py: the grid ordinal (all 65,536 BF16 patterns), grid distances, every statistic on rows with known
   answers (a one-ULP flip of a dominant element, a three-step error, away-from-zero and toward-zero moves, blocks), the
   counterfactual gate test, the qualification's bump rule (against an independent re-implementation), the FP8 scale defect.
P  box/gate_probe.py's measure stage end to end on CPU stand-ins (the frozen module's own rebuild / input makers / _run
   with a stub kernel; a cheap oracle; a stock stand-in), every planted defect wired, then box/gate_summary.py's rules:
   a clean stand-in run SUPPORTS; mutations give INCOMPLETE (missing item / truncated table / killed stage), DOES NOT
   SUPPORT (not reproduced / an unexplained failing gate / a stock failure not explained / a weak defect / no stock
   mechanism) and FETCH FAILED CLOSED.
C  the transfer cap: the real plan (19.03 GB) is refused by the pinned fetcher under a 1 GB cap before any request; the
   launcher passes 25e9; a fake server: cap below the plan -> refused with no request, cap == plan -> exact bytes.
S  pins and static checks (launcher syntax, the reused files' md5s, the plan is the realprobe plan's own items).
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
GATE = HERE.parent
REPO = GATE.parents[1]
RPB = REPO / "serving/m0_20261104_realprobe"
RES = []
torch.set_num_threads(min(8, os.cpu_count() or 1))


def check(name, ok, detail=""):
    RES.append((name, bool(ok)))
    print(f"{'OK  ' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


os.environ["GATE_DEVICE"] = "cpu"
os.environ["RP_DEVICE"] = "cpu"
G = load("gate_lib", GATE / "box/gate_lib.py")


def bf(vals):
    return torch.tensor(vals, dtype=torch.float32).to(torch.bfloat16)


# ============================================================================ L. statistics
def part_l():
    allb = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
    v = allb.view(torch.bfloat16)
    fin = torch.isfinite(v.float())
    rt = G.from_ord(G.ordv(v))
    same = (rt.view(torch.int16) == allb) | ((allb == -32768) & (rt.view(torch.int16) == 0))
    check("L1 grid ordinal round-trips every finite BF16 pattern (-0 -> +0)", bool(same[fin].all()))
    vs = v[fin].float()
    order = torch.argsort(vs, stable=True)
    o = G.ordv(v[fin])[order]
    check("L2 the ordinal is monotone in value (each step one representable value)", bool((o[1:] >= o[:-1]).all()))
    a = bf([1.0, 4.0, -4.0, 0.0])
    b = G.from_ord(G.ordv(a) + torch.tensor([1, -1, 1, 1]))
    check("L3 one grid step: 1.0 -> 1.0078125, 4.0 -> 3.984375 (lower binade), -4.0 -> -3.984375, 0 -> 2^-133",
          b.float().tolist() == [1.0078125, 3.984375, -3.984375, 2.0 ** -133], str(b.float().tolist()))
    # a peaked row: one dominant element (8.0) and 4095 small ones; flip the dominant by one step up (away from zero)
    ref = torch.full((1, 4096), 0.0625).to(torch.bfloat16)
    ref[0, 7] = 8.0
    out = ref.clone()
    out[0, 7] = G.from_ord(G.ordv(ref[0, 7:8]) + 1)[0]
    rs = G.row_stats(out, ref)
    norm = float(ref.double().norm())
    check("L4 one-ULP flip of the dominant element: rel == ulp/||row|| == the one-ULP floor; counterfactual 0; excess 0; ulpmax 1",
          abs(float(rs["rel"][0]) - 0.0625 / norm) < 1e-15 and abs(float(rs["floor"][0]) - 0.0625 / norm) < 1e-15 and float(rs["cf_rel"][0]) == 0.0
          and float(rs["excess"][0]) == 0.0 and int(rs["ulpmax"][0]) == 1 and int(rs["dom"][0]) == 7 and int(rs["dom_n"][0]) == 1,
          f"rel {float(rs['rel'][0]):.4e} floor {float(rs['floor'][0]):.4e}")
    sig = int(rs["n_sig"][0])
    check("L5 bias = +1 / (number of significant elements) for one away-from-zero step; significance = |ref| >= 2^-8 max",
          abs(float(rs["bias"][0]) - 1.0 / sig) < 1e-15 and sig == 4096, f"n_sig {sig}")
    out2 = ref.clone()
    out2[0, 3] = G.from_ord(G.ordv(ref[0, 3:4]) - 3)[0]          # three steps toward zero on a small element
    rs2 = G.row_stats(out2, ref)
    step = float(ref[0, 3]) - float(G.from_ord(G.ordv(ref[0, 3:4]) - 1)[0])
    want = (abs(float(out2[0, 3]) - float(ref[0, 3])) - step) / norm
    check("L6 three steps toward zero: excess == (|delta| - one step)/||row||, bias negative, ulpmax 3, counterfactual keeps it",
          abs(float(rs2["excess"][0]) - want) < 1e-15 and float(rs2["bias"][0]) < 0 and int(rs2["ulpmax"][0]) == 3
          and float(rs2["cf_rel"][0]) == float(rs2["rel"][0]), f"excess {float(rs2['excess'][0]):.3e} want {want:.3e}")
    neg = -ref
    outn = neg.clone()
    outn[0, 7] = G.from_ord(G.ordv(neg[0, 7:8]) - 1)[0]       # -8 -> -8.0625: away from zero
    check("L7 away-from-zero is positive for negative values too; crossing zero is negative",
          float(G.row_stats(outn, neg)["bias"][0]) > 0 and int(G.parts(bf([-0.0078125]), bf([0.0078125]))["m"][0]) < 0)
    g = {"row": float(rs["rel"][0]), "cf_row": float(rs["cf_rel"][0])}
    big = torch.full((1, 4096), 0.0625).to(torch.bfloat16)
    big[0, 7] = 4.0
    o3 = big.clone()
    o3[0, 7] = G.from_ord(G.ordv(big[0, 7:8]) + 1)[0]
    rs3 = G.row_stats(o3, big)
    f3 = G.gate_fails("T128", {"row": float(rs3["rel"][0]), "cf_row": float(rs3["cf_rel"][0])})
    o4 = big.clone()
    o4[0, 7] = G.from_ord(G.ordv(big[0, 7:8]) + 3)[0]
    rs4 = G.row_stats(o4, big)
    f4 = G.gate_fails("T128", {"row": float(rs4["rel"][0]), "cf_row": float(rs4["cf_rel"][0])})
    check("L8 the counterfactual gate test: a row failing on ONE dominant-element step passes without it; a 3-step failure does not",
          f3 and f3[0]["cf_passes"] and f4 and not f4[0]["cf_passes"], f"{f3} | {f4}")
    blk_ref = torch.randn(64, 4096, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    blk_out = G.from_ord(G.ordv(blk_ref) + (torch.rand(64, 4096, generator=torch.Generator().manual_seed(4)) < 0.25).long())
    bs = G.block_stats(blk_out, blk_ref, 2)
    p = G.parts(blk_out, blk_ref)
    r0 = blk_ref[:32].double()
    sg = r0.abs() >= G.SIG * r0.abs().max()
    want_b = float(p["m"][:32][sg].double().mean())
    check("L9 block statistics: block 0's bias equals the mean move over its significant elements; blocks are row ranges",
          abs(float(bs["bias"][0]) - want_b) < 1e-12 and bs["rel"].shape[0] == 2, f"{float(bs['bias'][0]):.4f} vs {want_b:.4f}")
    # the qualification's bump rule, re-implemented independently (image_check_m0.py OracleExt)
    x = torch.randn(16, 4096, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
    mask = torch.zeros(16, dtype=torch.bool)
    mask[7] = True
    got = G.bump(x, mask, 0.3, 2)
    bits = x.view(torch.int16)
    gen = torch.Generator().manual_seed(11)
    sel = (torch.rand(bits.shape, generator=gen) < 0.3) & mask[:, None] & ((bits & 0x7FFF) != 0)
    ind = torch.where(sel, bits + 2, bits).view(torch.bfloat16)
    check("L10 bump() is the qualification's OracleExt rule (seed 11, frac share, step bits away from zero, selected rows only)",
          torch.equal(got.view(torch.int16), ind.view(torch.int16)) and not torch.equal(got[7], x[7]) and torch.equal(got[:7], x[:7]))
    sf = torch.full((32, 4096, 16), 0x60, dtype=torch.uint8)
    sf[5, 100, 3] = 0x7A
    sf = sf.view(torch.float8_e4m3fn)
    new, chg = G.scale_bytes_defect(sf, 5, 100, 16)
    nb, ob = new.view(torch.uint8), sf.view(torch.uint8)
    check("L11 FP8 scale defect: byte+8 doubles the e4m3 value (or byte-8 halves it where +8 would leave 0x40..0x7E); nothing else changes",
          float(new[5, 100, 0].float()) == 2 * float(sf[5, 100, 0].float()) and int(nb[5, 100, 3]) == 0x72
          and int((nb != ob).sum()) == 16, f"{chg['before'][:4]} -> {chg['after'][:4]}")
    d = G.elem_dump(out, ref, 0)
    check("L12 element dump: the differing element, both bit patterns, its signed distance, the dominant facts",
          d["diff"] == [[7, int(ref[0, 7:8].view(torch.int16)), int(out[0, 7:8].view(torch.int16)), 1]] and d["dom"] == 7 and d["dom_n"] == 1)


# ============================================================================ P. the measure stage on CPU stand-ins
def setup_standins():
    gp = load("gate_probe", GATE / "box/gate_probe.py")
    rp = gp.rp
    B = rp.m0box()
    MOD = REPO / "serving/m0_20261103/out_m0d/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py"
    assert hashlib.md5(MOD.read_bytes()).hexdigest() == "36e9d2b9711455b78be3d1de0f9525e4"
    M = load("msfm_frozen_gate", MOD)
    M._ARM_A.clear()
    M._ARM_A.append((True, False))
    torch.cuda.synchronize = lambda *a, **k: None
    torch.cuda.empty_cache = lambda *a, **k: None

    def cheap(x, ids, tw, lo, s2, eff, dt):
        """Stand-in arithmetic: per local route, rmsnorm(x * c_e) * eff, with c_e[j] = mean_k(scale(e, j, k)); weighted sum."""
        c = s2.float().mean(-1).to(dt)                   # [32, 4096]
        out = torch.zeros((x.shape[0], 4096), dtype=dt)
        xd = x.to(dt)
        for e in torch.unique(ids).tolist():
            if not lo <= e < lo + 32:
                continue
            tok, slot = (ids == e).nonzero(as_tuple=True)
            z = xd[tok] * c[e - lo] * eff.to(dt)
            z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-8)
            out.index_add_(0, tok, z * tw[tok, slot].to(dt)[:, None])
        return out.to(torch.float32).to(torch.bfloat16)

    def jitter(y, salt):
        """Symmetric one-step disagreements on ~2 % of the elements (content-seeded, deterministic)."""
        bits = y.contiguous().view(torch.int16)
        h = (torch.arange(bits.numel()).reshape(bits.shape) * 2654435761 + int(bits.long().sum()) * 97 + salt) % 100
        sel = (h < 2) & ((bits & 0x7FFF) != 0)
        o = G.ordv(y) + torch.where(h % 2 == 0, 1, -1)
        return torch.where(sel, G.from_ord(o).view(torch.int16), bits).view(torch.bfloat16)

    class Stub:
        def okc_run(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
            out.copy_(jitter(cheap(x, ids, tw, lo, w[4], 1.0 + w[7].float(), torch.float32), 1))

    M._load_kernel = lambda d, deadline: Stub()
    M._shared = lambda dev: {"scratch": None, "grid": 132}
    M._build_weights = lambda layer, *, sc6, norm_w, sh, deadline=None: [layer.gate_up_proj, layer.gate_up_proj_weight_scale,
                                                                         layer.gate_up_proj_weight_scale_2.float(), layer.down_proj,
                                                                         layer.down_proj_weight_scale, layer.down_proj_weight_scale_2.float(), None, norm_w]
    M._reference = lambda layer, x, ids, tw, gs13, gs2, eff, lo, *, deadline=None: cheap(x, ids, tw, lo, layer.down_proj_weight_scale, eff, torch.float64)

    class Norm(torch.nn.Module):
        def __init__(self, w, eps):
            super().__init__()
            self.weight = torch.nn.Parameter(w.to(torch.bfloat16), requires_grad=False)
            self.eps = eps

        def _get_effective_weight(self):
            return (self.weight + 1.0).to(torch.bfloat16)

    plan = json.loads((RPB / "manifest/fetch_plan.json").read_text())
    byid = {i["id"]: i for i in plan["items"]}

    class Scratch:
        def __init__(self):
            self.items = byid

        def ready(self, iid):
            return iid in byid

        def wait(self, ids, deadline, out, label):
            return all(self.ready(i) for i in ids)

        def load(self, iid, device=None):
            it = byid[iid]
            g = torch.Generator().manual_seed(int(hashlib.md5(iid.encode()).hexdigest()[:8], 16))
            if iid.endswith("down_proj_weight_scale"):
                return torch.randint(0x48, 0x76, (32, 4096, 16), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn)
            if it["dtype"] == "F8_E4M3":
                return torch.randint(0x48, 0x76, (32, 16, 8), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn)
            if it["dtype"] == "U8":
                return torch.zeros((32, 16, 8), dtype=torch.uint8)
            if it["dtype"] == "F32":
                return torch.rand(it["shape"], generator=g) * 2e-5 + 1e-5
            w = (torch.rand(4096, generator=g) * 0.6 - 0.3)
            w[1591] = 63.0                               # one dominant gain channel: peaked rows, as on the real layers (DIAGNOSIS 2.2)
            return w.to(torch.bfloat16)

    class Stock:
        def __init__(self, w, eff_bf16, lo):
            self.s2, self.eff, self.lo = w["w2_sf"], eff_bf16.float(), lo

        def __call__(self, x, ids, tw):
            return jitter(cheap(x, ids, tw, self.lo, self.s2, self.eff, torch.float32), 2)

    rp.m0box = lambda: B
    rp.pins_check = lambda B_: {"fixture": True}
    rp.publish_judge = lambda: {"fixture": True}
    rp.fast_module = lambda B_: M
    rp.Scratch = Scratch
    rp.real_post_norm = lambda w, eps, L: Norm(w, eps)
    B.marlin_stock = lambda w, eff, lo: Stock(w, eff, lo)
    return gp


def run_measure(gp, man: Path, root: Path):
    gp.MANIFEST = man
    d = root / "03_measure"
    (d / "run").mkdir(parents=True, exist_ok=True)
    a = types.SimpleNamespace(out=str(d / "run"), budget_s=3600.0)
    res = {"stage": "measure", "started_utc": gp.now()}
    res = gp.STAGES["measure"](a, d / "run", res)
    res["ended_utc"] = gp.now()
    gp.write_json(d / "run/stage_measure.json", res)
    (d / "exitcode").write_text("0\n")
    (root / "fetch").mkdir(exist_ok=True)
    (root / "fetch/fetch_state.json").write_text(json.dumps({"status": "complete", "bytes_used": 1, "cap_bytes": 25_000_000_000, "abort": None}))
    (root / "cleanup_receipt.json").write_text(json.dumps({"verified": True}))
    return res


def summarize(root: Path, man: Path):
    S = load("gate_summary", GATE / "box/gate_summary.py")
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        rc = S.main(["--results", str(root), "--manifest-dir", str(man)])
    return rc, json.loads((root / "summary.json").read_text())


def part_p():
    gp = setup_standins()
    work = Path(tempfile.mkdtemp(prefix="gate_fx_"))
    man0 = work / "man0"
    man0.mkdir()
    picks = [(1, 0, "fallback"), (59, 2, "fallback"), (1, 1, "control")]
    (man0 / "items.json").write_text(json.dumps({"items": [{"layer": L, "rank": r, "role": ro, "failing": []} for L, r, ro in picks]}))
    (man0 / "expected_gates.json").write_text(json.dumps({"gates": {f"L{L}.r{r}": {} for L, r, _ in picks}}))
    cal = work / "cal"
    run_measure(gp, man0, cal)
    # the fixture manifest: failing gates = what the stand-in's M0d arm actually failed; expected values = its own values
    items, expected = [], {}
    for L, r, ro in picks:
        rec = json.loads((cal / "03_measure/run/items" / f"L{L}.r{r}.json").read_text())
        fails = []
        for case, c in rec["cases"].items():
            for g in c["m0d"]["fails"]:
                fails.append({"case": case, "gate": g["gate"], "value": g["value"], "bound": g["bound"], "scope": "fixture"})
        expected[f"L{L}.r{r}"] = {k: v["m0d"]["module"] for k, v in rec["cases"].items() if k not in ("iso1024", "pooled")}
        expected[f"L{L}.r{r}"]["T<8 pooled"] = rec["cases"]["pooled"]["m0d"]["module"]
        items.append({"layer": L, "rank": r, "role": ro if fails or ro == "control" else "control", "failing": fails})
    man = work / "man"
    man.mkdir()
    (man / "items.json").write_text(json.dumps({"items": items}))
    (man / "expected_gates.json").write_text(json.dumps({"gates": expected}))
    root = work / "run"
    run_measure(gp, man, root)
    n_fail = sum(len(i["failing"]) for i in items)
    rec = json.loads((root / "03_measure/run/items/L1.r0.json").read_text())
    check("P1 the measure stage ran every item through the frozen module's rebuild and _run (stub kernel), the oracle and stock "
          "stand-ins: 18 cases + pooled, both arms, per-item JSON + row and block tables", all((root / "03_measure/run/items" / f"L{L}.r{r}{s}").exists()
                                                                                               for L, r, _ in picks for s in (".json", "_rows.csv.gz", "_blocks.csv"))
          and len(rec["cases"]) == 19 and rec["reproduced"], f"{len(rec['cases'])} cases")
    names = {x["defect"]: x for x in rec["defects"]}
    check("P2 every planted defect is wired: Q-expert / K-expert / K-scale16 (block 5 of iso1024), Q-row / O-group16 (T128 row 7), "
          "report-only K-scale1 / K-scale16-mid / O-elem4 / Q-expert-iso32", set(names) == {"Q-expert", "K-expert", "K-scale16", "K-scale1", "K-scale16-mid",
                                                                                            "Q-row", "O-group16", "O-elem4", "Q-expert-iso32"})
    check("P3 the scale defect goes through the KERNEL path: the FastMoe is rebuilt from the modified bytes (same build), its output moves",
          names["K-scale16"]["same_build"] and names["K-scale16"]["ulpmax"] > 1 and names["K-scale16"]["scale_bytes"]["after"] != names["K-scale16"]["scale_bytes"]["before"],
          f"ulpmax {names['K-scale16']['ulpmax']}")
    check("P4 the expert defect through the kernel path (tw x 1.0038 on expert 5) moves block 5 away from zero; the bump defects hit their target units",
          names["K-expert"]["bias"] > 0.1 and names["Q-expert"]["bias"] > 0.1 and names["Q-row"]["bias"] > 0.1 and names["Q-row"]["unit"] == "row",
          f"K {names['K-expert']['bias']:.3f} Q {names['Q-expert']['bias']:.3f} row {names['Q-row']['bias']:.3f}")
    dumps = rec["failing_dumps"]
    check("P5 failing gates carry the full oracle / M0d / stock vectors of their worst row (4096 BF16 patterns each)",
          (n_fail == 0 or (len(dumps) >= 1 and all(len(x["oracle"]) == 4096 and len(x["m0d"]) == 4096 and len(x["stock"]) == 4096 for x in dumps))),
          f"{n_fail} failing gate instances in the fixture manifest, {len(dumps)} dumps on L1 r0")
    rc, s = summarize(root, man)
    check("P6 the clean stand-in run: complete, reproduced, C1-C3 hold, every required defect separated (R = 4) -> SUPPORTS (exit 0)",
          rc == 0 and s["verdict"].startswith("SUPPORTS") and n_fail >= 1, f"rc {rc} {s['verdict']} failing instances {n_fail}")
    print("   (stand-in separation: " + ", ".join(f"{n}: {max(v['stats'].values(), key=lambda q: q['ratio'])['ratio']:.1f}"
                                                 for n, v in s.get("separation", {}).get("defects", {}).items()) + ")")

    def mutated(fn, want_rc, needle, tag):
        r2 = work / f"m_{tag}"
        shutil.copytree(root, r2)
        fn(r2)
        rc2, s2 = summarize(r2, man)
        check(f"P {tag}: exit {want_rc} ({needle})", rc2 == want_rc and needle in s2["verdict"], f"rc {rc2} {s2['verdict'][:120]}")

    items_dir = "03_measure/run/items"

    def edit(r2, tag, f):
        p = r2 / items_dir / f"{tag}.json"
        x = json.loads(p.read_text())
        f(x)
        p.write_text(json.dumps(x))

    mutated(lambda r2: (r2 / items_dir / "L59.r2.json").unlink(), 3, "INCOMPLETE", "M1 an item record missing")
    def trunc(r2):
        p = r2 / items_dir / "L1.r1_rows.csv.gz"
        lines = gzip.open(p, "rt").read().splitlines()[:-10]
        with gzip.open(p, "wt") as f:
            f.write("\n".join(lines) + "\n")
    mutated(trunc, 3, "INCOMPLETE", "M2 a row table truncated")
    mutated(lambda r2: (r2 / "03_measure/exitcode").write_text("124\n"), 3, "INCOMPLETE", "M3 the measure stage killed by its cap")
    mutated(lambda r2: edit(r2, "L1.r1", lambda x: x["cases"].pop("T400")), 3, "INCOMPLETE", "M4 a case missing")
    mutated(lambda r2: edit(r2, "L1.r1", lambda x: x.update(reproduced=False)), 1, "did not reproduce", "M5 not reproduced")

    def unexplained(x):
        for c in x["cases"].values():
            for g in c["m0d"]["fails"]:
                g["cf_passes"] = False
    first_fail = next((f"L{i['layer']}.r{i['rank']}" for i in items if i["failing"]), "L1.r0")
    mutated(lambda r2: edit(r2, first_fail, unexplained), 1, "do not behave", "M6 a failing M0d gate NOT explained by one-ULP diffs")

    def stock_unexplained(x):
        x["cases"]["T400"]["stock"]["fails"] = [{"gate": "row", "value": 9e-3, "cf_value": 8e-3, "bound": 5.2e-3, "cf_passes": False}]
    mutated(lambda r2: edit(r2, "L1.r1", stock_unexplained), 1, "do not behave", "M7 a stock failure not explained")

    def no_stock_mech(r2):
        for L, r, _ in picks:
            edit(r2, f"L{L}.r{r}", lambda x: [c["stock"].__setitem__("dominant_1ulp_rows", 0) for k, c in x["cases"].items() if k != "pooled"])
    mutated(no_stock_mech, 1, "do not behave", "M8 stock never shows the dominant one-ULP mechanism")

    def weak(r2):
        for L, r, _ in picks:
            edit(r2, f"L{L}.r{r}", lambda x: [d.update(bias=1e-6, excess=1e-9, ulpmax=1, batch_rel=1e-9) for d in x["defects"] if d["defect"] == "Q-expert"])
    mutated(weak, 1, "planted defect is not separated", "M9 a required defect too weak on every statistic")
    mutated(lambda r2: (r2 / "fetch/fetch_state.json").write_text(json.dumps({"abort": {"kind": "pin_mismatch", "error": "x"}})), 4,
            "FETCH FAILED CLOSED", "M10 fetch failed closed")
    empty = work / "empty"
    empty.mkdir()
    rc3, s3 = summarize(empty, man)
    check("P7 an empty results dir: INCOMPLETE (exit 3), never a verdict, no crash", rc3 == 3 and s3["verdict"].startswith("INCOMPLETE"))
    shutil.rmtree(work)


# ============================================================================ C. transfer cap
def part_c():
    plan = json.loads((GATE / "manifest/fetch_plan.json").read_text())
    rpp = {i["id"]: i for i in json.loads((RPB / "manifest/fetch_plan.json").read_text())["items"]}
    same = all(rpp.get(i["id"]) == i for i in plan["items"])
    total = sum(i["end"] - i["start"] for i in plan["items"])
    check("C1 the plan is the realprobe plan's own items (same ids, files, byte ranges): 104 slices, 19.03 GB <= 20e9 < the 25e9 cap",
          same and len(plan["items"]) == 104 and total == plan["total_bytes"] <= 20_000_000_000, f"{total}")
    d = Path(tempfile.mkdtemp(prefix="gate_cap_"))
    r = subprocess.run([sys.executable, "-I", str(RPB / "box/hfrange.py"), "fetch", "--plan", str(GATE / "manifest/fetch_plan.json"), "--manifest",
                        str(RPB / "manifest/PINNED_MANIFEST.json"), "--scratch", str(d / "s"), "--state-dir", str(d / "st"), "--cap-bytes", "1000000000",
                        "--test-base", "http://127.0.0.1:9"], capture_output=True, text=True, timeout=60)
    reqs = (d / "st/fetch_requests.jsonl").read_text() if (d / "st/fetch_requests.jsonl").exists() else ""
    check("C2 the pinned fetcher accepts the real plan against the pinned manifest and REFUSES it under a 1 GB cap before any request",
          r.returncode == 2 and reqs.strip() == "", f"rc {r.returncode} {r.stdout.strip()[-120:]}")
    shutil.rmtree(d)
    src = (GATE / "box/run_gate.sh").read_text()
    check("C3 the launcher passes --cap-bytes 25000000000 to the fetcher", src.count("--cap-bytes 25000000000") == 1)
    fx = load("rp_fixtures", RPB / "tests/fixtures_cpu.py")
    import random
    rnd = random.Random(9)
    files = {"model-00001-of-00001.safetensors": bytes(rnd.getrandbits(8) for _ in range(400_000))}
    fake = fx.FakeHF(files)
    f1 = list(files)[0]
    items = [{"id": "a", "group": "q1", "file": f1, "start": 0, "end": 200_000}, {"id": "b", "group": "q1", "file": f1, "start": 200_000, "end": 400_000}]
    rc, st, ab, dd, _ = fx.run_fetch(fake, items, cap=399_999)
    check("C4 fake server: cap one byte below the plan -> refused, no request sent", rc == 2 and fake.count["get"] == 0 and fake.count["head"] == 0, f"rc {rc}")
    rc, st, ab, dd, _ = fx.run_fetch(fake, items, cap=400_000)
    check("C5 fake server: cap == plan -> complete, bytes read == planned == cap, exact bytes",
          rc == 0 and st.get("bytes_used") == 400_000 and (dd / "scratch/a.bin").read_bytes() == files[f1][:200_000], f"rc {rc} {st.get('bytes_used')}")
    fake.srv.shutdown()


# ============================================================================ S. static
def part_s():
    for f in ("box/run_gate.sh", "box/detached.sh"):
        r = subprocess.run(["bash", "-n", str(GATE / f)], capture_output=True, text=True)
        check(f"S1 bash -n {f}", r.returncode == 0, r.stderr[:200])
    rpl = hashlib.md5((RPB / "box/rp_lib.sh").read_bytes()).hexdigest()
    check("S2 the launcher's rp_lib.sh pin equals the file's md5 (checked before it is sourced)", rpl in (GATE / "box/run_gate.sh").read_text(), rpl)
    rpp = hashlib.md5((RPB / "box/realprobe.py").read_bytes()).hexdigest()
    check("S3 gate_probe's realprobe.py pin equals the file's md5 (checked before import)", rpp in (GATE / "box/gate_probe.py").read_text(), rpp)
    if (GATE / "PINS.md5").exists():
        r = subprocess.run(["md5sum", "-c", "--quiet", str(GATE / "PINS.md5")], capture_output=True, text=True, cwd=str(REPO))
        check("S4 PINS.md5 verifies (PREREG.md sealed; every reused file pinned)", r.returncode == 0, r.stdout[-200:] + r.stderr[-200:])
    items = json.loads((GATE / "manifest/items.json").read_text())
    roles = [i["role"] for i in items["items"]]
    check("S5 the item list: 9 fallbacks, 8 forced-sweep failures, 4 controls; 25 failing gate instances",
          roles.count("fallback") == 9 and roles.count("forced") == 8 and roles.count("control") == 4 and items["failing_gate_instances"] == 25)


def main():
    part_l()
    part_s()
    part_c()
    part_p()
    bad = [n for n, ok in RES if not ok]
    print(f"\nGATE_FIXTURES {len(RES) - len(bad)}/{len(RES)} OK" + (f"; FAILED {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
