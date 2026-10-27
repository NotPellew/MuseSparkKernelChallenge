#!/usr/bin/env python3
"""Why does the r5/r6/r7 MoE family fail its prepare self-test on the H200? (rental lab, no timing, ~60-120 s)

Judge evidence (2026-10-24): r5a_lab 25c33973, r6c8_lab f868e0f2 and r6_c3t 3166ada8 all logged
"self-test failed bs=40 normal: rel err 4.5e-01 .. 5.4e-01" and ran SGLang Marlin (~1.00x). The incumbent
(cand_tune3_frozen_bf16nw, 296cb762) has the SAME bucket-32 tuple and passes on the judge; the r6 hybrid passes every
self-test on the local sm_120 (70 SMs). prepare() stops at its first failing case, so bs=128 / 257 never ran there.
One difference that grows with the die: r5+ size the grid from the occupancy AT THE ACTUAL bs (_occ(vi, bs)), the
incumbent from the occupancy at the 1024-token chunk (_OCC[vi]); on the H200 (132 SMs, 227 KB smem) bs=40 can get
more CTAs than anywhere it was tested.

Steps (each guarded; one `DIAG` line per result, METRICS_JSON at the end):
  1. repro   : the candidate's own prepare() as the judge runs it (its [prepare] lines are printed)
  2. sweep   : the table's own pick at bs 1..257 (the prepare self-test cases + bucket edges): which bs fail
  3. variants: bs 40 with every bucket's choice and fallback3: which kernel variants fail
  4. cross   : K1 of bucket 32 + K2 of fallback3 and vice versa: K1 or K2
  4b. split  : bs 40 kernel by kernel: y (K1+K2) row by row vs an fp32 per-slot reference, and the combine (K3) vs a
               torch combine of the same y: which stage, which (token, slot, expert, rank) rows
  5. grid    : bs 40 with pdl 0/1, CTAs/SM (c1, c2), and emulated SM counts (grid = nsm x min(cps, occ)): does the
               failure follow the grid size? (K1/K2 are grid-stride over tasks, no co-residency needed, so a
               larger emulated grid is safe; the cooperative single-kernel path is not used here)
  5b. poison : the prepare self-test cases with every scratch buffer (inter, y, out) pre-filled with NaN / 1e4: a
               read of a row nobody wrote fails here even where fresh memory happens to hide it
  6. repeat  : the failing config x5: deterministic (logic bug) or varying (race)
  7. experts : bs 40 with one local expert routed at a time: which experts / which ranks inside an expert are wrong
  8. control : the incumbent file (same tuple) through the same sweep + grid steps, in the same process

Emulation (local repro of the H200 grid on a smaller GPU): --nsm 132 --occ 3 sets every launch's grid as on the
H200 (the kernels run fine oversubscribed). Never imported by a submission; nothing here is timed.

usage: python3 h200/candidates/moe_w4a16/lab/selftest_diag.py [--cand F] [--inc F|none] [--nsm N] [--occ K]
       [--out DIR] [--quick]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
import traceback
from pathlib import Path

H200 = Path(__file__).resolve().parents[3]
REPO = H200.parent
sys.path.insert(0, str(H200))

RESULT: dict = {}


def say(*a):
    print("DIAG", *a, flush=True)


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class Runner:
    """Runs choices of one module (candidate or incumbent) against the module's own fp32 torch reference."""

    def __init__(self, mod, state, weights, torch, tag):
        self.m, self.st, self.w, self.torch, self.tag = mod, state, weights, torch, tag
        self.refs = {}

    def data(self, bs, dist="normal", seed=None):
        key = (bs, dist, seed)
        if key not in self.refs:
            d = self.m._synth(bs, 1000 + bs if seed is None else seed, dist, "cuda")
            self.refs[key] = (d, self.m._ref_out(d, self.w))
        return self.refs[key]

    def run(self, ch, d, poison=None):
        """poison: fill every float buffer _fused allocates with torch.empty (inter, y, out) with this value first:
        a kernel that reads a row nobody wrote then shows it (fresh / zeroed memory hides it)."""
        m, torch = self.m, self.torch
        if hasattr(m, "_with_fz"):
            ch = m._with_fz(ch, 0)
        real = torch.empty
        if poison is not None:
            def empty(*a, **k):
                t = real(*a, **k)
                if t.is_floating_point():
                    t.fill_(poison)
                return t
            torch.empty = empty
        try:
            got = m._fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], self.st, ch, 0, 32)
        finally:
            torch.empty = real
        torch.cuda.synchronize()
        return got

    def err(self, ch, bs, dist="normal", seed=None, poison=None):
        d, ref = self.data(bs, dist, seed)
        got = self.run(ch, d, poison)
        e = self.m._rel(got, ref)
        return e if bool(self.torch.isfinite(got).all()) else float("inf")

    def pick(self, bs):
        ch = self.m._pick(self.st, bs)
        return self.st["fallback3"] if ch[0] < 0 else ch

    def bucket(self, bs):
        return min(self.m.BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))

    def grid(self, ch, bs):
        m = self.m
        g = getattr(m, "_grid", None)
        try:
            return g(ch[0], bs, ch[1]), g(ch[2], bs, ch[3])
        except Exception:  # noqa: BLE001
            return None


def ok(e):
    return e < 1e-2


def fmt(e):
    return "inf" if e == float("inf") else f"{e:.2e}"


def emulate(mod, nsm, occ):
    """Set the module's SM count / occupancy the way the H200 would see them (restores nothing: per-process)."""
    if nsm:
        mod._NSM = int(nsm)
    if occ:
        if hasattr(mod, "_occ"):
            mod._occ = lambda vi, bs, _k=int(occ): _k
        if hasattr(mod, "_OCC"):
            for k in list(mod._OCC):
                mod._OCC[k] = int(occ)


def step(name, fn):
    t0 = time.time()
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        say(f"{name}: ERROR {type(e).__name__}: {str(e)[:300]}")
        traceback.print_exc(limit=3)
        RESULT.setdefault("errors", []).append(f"{name}: {type(e).__name__}")
    say(f"{name}: {time.time() - t0:.1f}s")


def diagnose(r: Runner, quick: bool, full: bool):
    """Steps 2-7 for one module; returns its summary dict."""
    m, st, torch = r.m, r.st, r.torch
    out = {}
    tests = [(1, "normal"), (5, "normal"), (40, "normal"), (128, "skewed"), (257, "normal")]
    extra = [(8, "normal"), (16, "normal"), (24, "normal"), (32, "normal"), (33, "normal"), (36, "normal"),
             (44, "normal"), (48, "normal"), (56, "normal"), (64, "normal"), (90, "normal"), (96, "normal")]
    sweep = tests + ([] if quick else extra)

    def s_sweep():
        fails = []
        for bs, dist in sweep:
            ch = r.pick(bs)
            e = r.err(ch, bs, dist)
            say(f"{r.tag} sweep bs={bs:<4} {dist:<6} bucket={r.bucket(bs):<4} grid={r.grid(ch, bs)} err={fmt(e)}"
                + ("" if ok(e) else "  FAIL"))
            if not ok(e):
                fails.append(bs)
        out["fail_bs"] = fails
    step(f"{r.tag}.sweep", s_sweep)

    bs = 40
    b40 = r.pick(bs)
    out["b40_choice"] = list(b40[:5])

    if full:
        def s_variants():
            res = {}
            for b in sorted(st["table"]):
                ch = st["table"][b]
                if ch[0] < 0:
                    continue
                e = r.err(ch, bs)
                res[f"b{b}"] = e
                say(f"{r.tag} variants bs=40 with bucket {b:<3} choice {tuple(ch[:5])} grid={r.grid(ch, bs)} "
                    f"err={fmt(e)}" + ("" if ok(e) else "  FAIL"))
            e = r.err(st["fallback3"], bs)
            res["fallback3"] = e
            say(f"{r.tag} variants bs=40 fallback3 {tuple(st['fallback3'][:5])} err={fmt(e)}" + ("" if ok(e) else "  FAIL"))
            out["variant_fail"] = sorted(k for k, v in res.items() if not ok(v))
        step(f"{r.tag}.variants", s_variants)

        def s_cross():
            f3 = st["fallback3"]
            k1 = (b40[0], b40[1], f3[2], f3[3], b40[4]) + tuple(b40[5:])
            k2 = (f3[0], f3[1], b40[2], b40[3], b40[4]) + tuple(b40[5:])
            e1, e2 = r.err(k1, bs), r.err(k2, bs)
            say(f"{r.tag} cross bs=40 K1(b40)+K2(fb3) err={fmt(e1)} | K1(fb3)+K2(b40) err={fmt(e2)}")
            out["cross"] = {"k1_b40": e1, "k2_b40": e2}
            if not ok(r.err(b40, bs)):
                out["culprit"] = ("K1+K2" if not ok(e1) and not ok(e2) else "K1" if not ok(e1) else "K2"
                                  if not ok(e2) else "only_together")
        step(f"{r.tag}.cross", s_cross)

    if full and hasattr(m, "_gemm1") and hasattr(m, "_knobs"):
        def s_split():
            """bs 40, the table's choice run kernel by kernel: y (K1+K2) row by row against an fp32 per-slot reference,
            and the combine (K3) against a torch combine of the SAME y: which stage is wrong, and which rows."""
            d, ref = r.data(bs)
            x, ids, topw = d["hidden_states"], d["topk_ids"], d["topk_weights"]
            ch = m._with_fz(b40, 0) if hasattr(m, "_with_fz") else b40
            v1, c1, v2, c2, pdl = ch[:5]
            x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, _fz = m._knobs(ch)
            HD = m.HD
            inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=x.device)
            y = torch.empty((bs * 8, HD), dtype=torch.float32, device=x.device)
            o3 = torch.empty((bs, HD), dtype=torch.bfloat16, device=x.device)
            m._gemm1(st, v1, m._grid(v1, bs, c1), ids, x, inter, 0, 32, False, x1, pf1, pm, ev1, w2kb, w2when)
            m._gemm2(st, v2, m._grid(v2, bs, c2), ids, inter, y, 0, 32, bool(pdl), x2, pf2, pm, ev2)
            m._EXT.combine(ids, topw, y, st["norm_w"], o3, 0, 32, bool(pdl))
            torch.cuda.synchronize()
            loc = (ids >= 0) & (ids < 32)
            yv = y.view(bs, 8, HD) * (st["norm_w"].float() + 1.0)
            yv = yv * torch.rsqrt(yv.pow(2).mean(-1, keepdim=True) + 1e-8)
            tc = (torch.where(loc[..., None], yv, torch.zeros_like(yv)) * (topw * loc)[..., None]).sum(1)
            e_y, e_k3 = m._rel(tc, ref), m._rel(o3, tc)
            say(f"{r.tag} split bs=40: torch-combine(kernel y) vs ref err={fmt(e_y)} (K1+K2) | kernel combine vs "
                f"torch-combine(same y) err={fmt(e_k3)} (K3)")
            out["split"] = {"k12": e_y, "k3": e_k3}
            # per-slot y rows against fp32 (inter rounded to bf16 like the kernel)
            w = r.w
            dq = m.dequantize
            dexp = HD
            bad_rows = []
            for e in sorted(set(int(v) for v in ids[loc].flatten().tolist())):
                ts, ss = torch.nonzero(ids == e, as_tuple=True)
                h = x[ts].float() @ dq(w["w13"][e], w["w13_sf"][e], w["w13_gs"][e]).T
                it = (torch.nn.functional.silu(h[:, :dexp]) * h[:, dexp:]).to(torch.bfloat16).float()
                yr = it @ dq(w["w2"][e], w["w2_sf"][e], w["w2_gs"][e]).T
                yk = y.view(bs, 8, HD)[ts, ss]
                rel = ((yk - yr).norm(dim=-1) / yr.norm(dim=-1).clamp(min=1e-12))
                for k in torch.nonzero(~(rel < 1e-2)).flatten().tolist():
                    bad_rows.append((int(ts[k]), int(ss[k]), e, k, float(rel[k])))
            out["bad_y_rows"] = len(bad_rows)
            say(f"{r.tag} split bs=40: {len(bad_rows)} of {int(loc.sum())} y rows wrong"
                + (" (token, slot, expert, rank in expert, rel): " + " ".join(
                    f"({t},{s_},e{e},r{k},{v:.1e})" for t, s_, e, k, v in bad_rows[:24]) if bad_rows else ""))
            if bad_rows:
                ex_cnt = {}
                for _, _, e, _, _ in bad_rows:
                    ex_cnt[e] = ex_cnt.get(e, 0) + 1
                say(f"{r.tag} split bad rows per expert: {dict(sorted(ex_cnt.items()))}; ranks min/max "
                    f"{min(b[3] for b in bad_rows)}/{max(b[3] for b in bad_rows)}")
            out["stage"] = ("K1+K2" if not ok(e_y) else "") + ("K3" if not ok(e_k3) else "") or "none"
        step(f"{r.tag}.split", s_split)

    def s_grid():
        res = {}
        base_nsm = m._num_sms()
        for pdl in (1, 0):
            ch = tuple(b40[:4]) + (pdl,) + tuple(b40[5:])
            e = r.err(ch, bs)
            res[f"pdl{pdl}"] = e
            say(f"{r.tag} grid bs=40 pdl={pdl} err={fmt(e)}" + ("" if ok(e) else "  FAIL"))
        for c1, c2 in ((1, 1), (2, 2), (3, 2), (3, 3), (4, 4)):
            ch = (b40[0], c1, b40[2], c2) + tuple(b40[4:])
            e = r.err(ch, bs)
            res[f"cps{c1}{c2}"] = e
            say(f"{r.tag} grid bs=40 cps=({c1},{c2}) grid={r.grid(ch, bs)} err={fmt(e)}" + ("" if ok(e) else "  FAIL"))
        saved = m._NSM
        for nsm in sorted({66, 70, 100, 114, base_nsm, 132, 2 * base_nsm}):
            m._NSM = nsm
            try:
                e = r.err(b40, bs)
                res[f"nsm{nsm}"] = e
                say(f"{r.tag} grid bs=40 nsm={nsm:<3} grid={r.grid(b40, bs)} err={fmt(e)}" + ("" if ok(e) else "  FAIL"))
            finally:
                m._NSM = saved
        out["grid"] = {k: (None if v == float("inf") else v) for k, v in res.items()}
        out["grid_fail"] = sorted(k for k, v in res.items() if not ok(v))
    step(f"{r.tag}.grid", s_grid)

    def s_poison():
        res = {}
        for pv in (float("nan"), 1.0e4):
            for bs_, dist in tests:
                ch = r.pick(bs_)
                e = r.err(ch, bs_, dist, poison=pv)
                res[f"{pv:g}@{bs_}"] = e
                say(f"{r.tag} poison={pv:g} bs={bs_:<4} {dist:<6} err={fmt(e)}" + ("" if ok(e) else "  FAIL"))
        out["poison_fail"] = sorted(k for k, v in res.items() if not ok(v))
    step(f"{r.tag}.poison", s_poison)

    if full:
        def s_repeat():
            errs = [r.err(b40, bs) for _ in range(5)]
            say(f"{r.tag} repeat bs=40 x5 errs=" + ",".join(fmt(e) for e in errs))
            fin = [e for e in errs if e != float("inf")]
            out["repeat"] = fin
            out["deterministic"] = bool(fin) and (max(fin) - min(fin)) <= 1e-6 * max(1.0, max(fin))
        step(f"{r.tag}.repeat", s_repeat)

        def s_experts():
            pois = float("nan") if out.get("poison_fail") and not out.get("fail_bs") else None
            if pois is not None:
                say(f"{r.tag} experts: run with NaN-poisoned scratch (only poison exposed a failure)")
            d, _ = r.data(bs)
            ids = d["topk_ids"]
            loc = ids[(ids >= 0) & (ids < 32)]
            cnt = torch.bincount(loc.long().flatten(), minlength=32).tolist()
            say(f"{r.tag} experts bs=40 local routes={int(loc.numel())} per-expert counts={cnt}")
            bad = []
            for e_id in range(32):
                if cnt[e_id] == 0:
                    continue
                dd = dict(d)
                dd["topk_ids"] = torch.where(ids == e_id, ids, torch.full_like(ids, 200)).contiguous()
                ref = m._ref_out(dd, r.w)
                got = r.run(b40, dd, pois)
                rows = torch.nonzero((ids == e_id).any(-1)).flatten().tolist()  # token order = rank inside the expert
                gr, rr = got.float()[rows], ref.float()[rows]
                rel = ((gr - rr).norm(dim=-1) / rr.norm(dim=-1).clamp(min=1e-12)).tolist()
                ranks = [i for i, v in enumerate(rel) if not v < 1e-2]
                if ranks:
                    bad.append({"expert": e_id, "count": cnt[e_id], "bad_ranks": ranks})
                    say(f"{r.tag} experts e{e_id:<2} count={cnt[e_id]:<3} bad ranks={ranks}")
            out["bad_experts"] = bad
            out["max_count"] = max(cnt)
            if not bad:
                say(f"{r.tag} experts: every single-expert run is correct")
        step(f"{r.tag}.experts", s_experts)
    return out


def verdict(c: dict) -> str:
    if not c.get("fail_bs") and not c.get("grid_fail") and not c.get("poison_fail"):
        return "no_repro"
    g = c.get("grid") or {}
    small_ok = [k for k in g if k.startswith("nsm") and g[k] is not None and g[k] < 1e-2]
    big_bad = [k for k in g if k.startswith("nsm") and (g[k] is None or g[k] >= 1e-2)]
    parts = []
    if small_ok and big_bad:
        parts.append("grid_dependent(ok:" + "/".join(sorted(small_ok)) + "|bad:" + "/".join(sorted(big_bad)) + ")")
    if g.get("pdl0") is not None and g["pdl0"] < 1e-2 and (g.get("pdl1") is None or g["pdl1"] >= 1e-2):
        parts.append("pdl_race")
    if c.get("poison_fail") and not c.get("fail_bs"):
        parts.append("uninit_read(poison:" + ",".join(c["poison_fail"][:6]) + ")")
    elif c.get("poison_fail"):
        parts.append("poison_also_fails")
    if c.get("deterministic") is False:
        parts.append("nondeterministic")
    if c.get("stage") and c["stage"] != "none":
        parts.append("stage=" + c["stage"])
    if c.get("culprit"):
        parts.append("culprit=" + c["culprit"])
    return ";".join(parts) or "fails_unexplained"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cand", default="h200/candidates/moe_w4a16/10_hyb_r6_c6big.py")
    ap.add_argument("--inc", default="h200/calib/moe/cand_tune3_frozen_bf16nw.296cb762.py",
                    help="control file with the same bucket-32 tuple ('none' to skip)")
    ap.add_argument("--nsm", type=int, default=0, help="emulate this SM count for every launch (local repro)")
    ap.add_argument("--occ", type=int, default=0, help="emulate this CTAs/SM occupancy for every variant")
    ap.add_argument("--out", default=None)
    ap.add_argument("--quick", action="store_true", help="prepare self-test cases only in the sweep")
    ap.add_argument("--small-weights", choices=("auto", "yes", "no"), default="auto")
    args = ap.parse_args()
    t0 = time.time()
    import torch
    import replica_core as rc

    p = torch.cuda.get_device_properties(0)
    RESULT.update(gpu=p.name, sms=p.multi_processor_count, smem_optin=getattr(p, "shared_memory_per_block_optin", 0),
                  emulate_nsm=args.nsm, emulate_occ=args.occ)
    say(f"gpu={p.name} sms={p.multi_processor_count} cc={p.major}.{p.minor} torch={torch.__version__} "
        f"emulate nsm={args.nsm or '-'} occ={args.occ or '-'}")
    # the full 256-expert bank where it fits (as judge_replica does on the H200; prepare and the reference only read
    # experts 0-31, so the 32-expert bank is equivalent on small GPUs)
    small = p.total_memory < 40 * 2 ** 30 if args.small_weights == "auto" else args.small_weights == "yes"
    prob = rc.Problem("moe", small_weights=small)
    weights = prob.make_weights([])
    RESULT["small_weights"] = small
    torch.cuda.synchronize()
    say(f"weights {time.time() - t0:.1f}s small={small}")

    cand = load(REPO / args.cand, "moe_diag_cand")
    emulate(cand, args.nsm, args.occ)
    st = {}

    def s_repro():
        nonlocal st
        st = cand.prepare(weights)
        emulate(cand, args.nsm, args.occ)  # prepare's _init_occupancy rewrites _OCC: apply the emulation again
        RESULT["prepare_mode"] = st.get("mode")
        say(f"repro: prepare mode={st.get('mode')} (fused = self-test passed here; sgl/torch = it failed)")
    step("cand.repro", s_repro)
    if "w13_q" not in st or "table" not in st or not st["table"]:
        say("cand: prepare did not get as far as the repack/table: nothing more to diagnose (see its log above)")
        RESULT["verdict"] = "prepare_failed_early"
        print("METRICS_JSON " + json.dumps(RESULT, default=str), flush=True)
        return 0
    occs = {}
    try:
        for b, ch in st["table"].items():
            if ch[0] >= 0:
                occs[b] = (cand._occ(ch[0], b) if hasattr(cand, "_occ") else None,
                           cand._occ(ch[2], b) if hasattr(cand, "_occ") else None)
        occ40 = cand._occ(st["table"][32][0], 40), cand._occ(st["table"][32][2], 40)
        say(f"cand occupancy (K1,K2 CTAs/SM) per bucket at its own bs: {occs}; bucket 32 at bs=40: {occ40}; "
            f"nsm={cand._num_sms()}")
        RESULT["occ_b32_bs40"] = occ40
    except Exception as e:  # noqa: BLE001
        say(f"cand occupancy: {type(e).__name__}: {e}")
    rc_ = Runner(cand, st, weights, torch, "cand")
    c = diagnose(rc_, args.quick, full=True)
    RESULT["cand"] = c
    RESULT["verdict"] = verdict(c)

    if args.inc and args.inc != "none" and (REPO / args.inc).exists():
        def s_control():
            inc = load(REPO / args.inc, "moe_diag_inc")
            emulate(inc, args.nsm, args.occ)
            sti = inc.prepare(weights)
            emulate(inc, args.nsm, args.occ)
            say(f"control: incumbent prepare mode={sti.get('mode')}")
            if sti.get("mode") != "fused":
                RESULT["control"] = {"prepare_mode": sti.get("mode")}
                return
            ri = Runner(inc, sti, weights, torch, "inc")
            RESULT["control"] = diagnose(ri, quick=True, full=False)
        step("inc.control", s_control)

    RESULT["wall_s"] = round(time.time() - t0, 1)
    say(f"VERDICT {RESULT['verdict']}  (fail_bs={c.get('fail_bs')} culprit={c.get('culprit')} "
        f"grid_fail={c.get('grid_fail')} deterministic={c.get('deterministic')})")
    flat = {"prepare_mode": RESULT.get("prepare_mode"), "verdict": RESULT["verdict"],
            "fail_bs": ",".join(map(str, c.get("fail_bs") or [])) or "none",
            "culprit": c.get("culprit"), "stage": c.get("stage"), "bad_y_rows": c.get("bad_y_rows"),
            "grid_fail": ",".join(c.get("grid_fail") or []) or "none",
            "poison_fail": ",".join(c.get("poison_fail") or []) or "none",
            "deterministic": c.get("deterministic"), "wall_s": RESULT["wall_s"]}
    print("METRIC " + " ".join(f"{k}={v}" for k, v in flat.items()), flush=True)
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "selftest_diag.json").write_text(json.dumps(RESULT, indent=1, default=str))
    print("METRICS_JSON " + json.dumps(flat, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
