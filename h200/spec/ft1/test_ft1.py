#!/usr/bin/env python3
"""FT-1 CPU unit tests (PC): floors vs the reference formula and the judge SOL, the attribution partition, segment /
marker splitting, roles, score conversion, ncu marker mapping, stamp readers on REAL box data, the P4 parser, and an
end-to-end report on a synthetic results tree (incl. a planted 'split distorted' shape and missing passes).

  OKC_NOLOCK=1 .venv-judge/bin/python h200/spec/ft1/test_ft1.py
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ft1_common as C  # noqa: E402
import ft1_floors as F  # noqa: E402
import ft1_ncu as N  # noqa: E402
import ft1_report as R  # noqa: E402
import ft1_smi as S  # noqa: E402
import ft1_stamps as ST  # noqa: E402
import ft1_trace as T  # noqa: E402

RES = C.REPO / "h200" / "results"
FAILS = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def t_floors():
    worst = 0.0
    for p in ("decode", "moe", "attn"):
        for c in C.scored(p):
            grid = [(0.0, 0.0)] if p == "attn" else [(rl, rd) for rl in (0, 7.5, 300, 5000) for rd in (0, 1.2, 9, 40)]
            for rl, rd in grid:
                ours = F.sol_ns(F.components(p, c, rl, rd))
                ref = F.ref_sol_ns(p, c, rl, rd)
                worst = max(worst, abs(ours - ref) / ref)
    check(worst < 1e-9, f"components reproduce reference.speed_of_light_ns on every scored shape x routing grid (max rel {worst:.1e})")
    dev = []
    for p in ("decode", "moe", "attn"):
        for c in C.judge_cases(p):
            bs = F.backsolve(p, c, c["_judge_sol_ns"])
            comps = F.components(p, c, bs["router_load"], bs["router_distinct"])
            tot = sum(F.role_floors_us(p, comps).values())
            dev.append(abs(tot - c["_judge_sol_ns"] / 1e3) / (c["_judge_sol_ns"] / 1e3))
            # TASK.md floor column (0.1 us rounding) agrees too
            assert abs(c["_judge_sol_ns"] / 1e3 - c["_floor_us"]) <= 0.051, (p, c["_text"])
    check(max(dev) < 0.01, f"GATE_FLOOR: role floors sum to the judge speed_of_light_ns within 1 % on all 30 board shapes (max {100 * max(dev):.2e} %)")
    c = C.judge_cases("decode")[4]   # d32 sliding: pooler and router separate
    bs = F.backsolve("decode", c, c["_judge_sol_ns"])
    comps = F.components("decode", c, bs["router_load"], bs["router_distinct"])
    for present in (["qkv", "attention", "o", "glue", "pooler", "router", "experts", "unpooler"],
                    ["qkv", "attention", "o", "pooler+router", "experts", "unpooler"],
                    ["dense_group", "attention", "experts", "glue"], ["experts"]):
        rf = F.role_floors_us("decode", comps, present)
        check(abs(sum(rf.values()) - c["_judge_sol_ns"] / 1e3) < 1e-6,
              f"role groups {present[:4]}.. sum to SOL ({sum(rf.values()):.3f} us; unassigned {[k for k in rf if k.startswith('unassigned')]})")
    a = F.components("moe", C.judge_cases("moe")[0], 8, 6, share=1.0)
    check(abs(a["expert_weights"][0] - 6 * 3 * 4096 * 4096 * (0.5 + 1 / 16)) < 1, "floor_actual uses the counted distinct experts (share 1.0)")


def synth_replay(rng, n=6, pdl=True):
    t, ks = 0, []
    for i in range(n):
        d = rng.randint(2000, 20000)
        s = t - (rng.randint(0, 1500) if pdl and i else 0) + (rng.choice([0, 0, 700]) if i else 0)
        s = max(s, ks[-1][0] + 1 if ks else 0)
        ks.append((s, s + d, f"k{i}", 1))
        t = s + d
    return sorted(ks)


def t_attribution():
    rng = random.Random(7)
    ok = True
    for _ in range(300):
        rp = synth_replay(rng, rng.randint(1, 9), pdl=rng.random() < 0.8)
        out, span = T.attribute(rp)
        a = sum(k["exA"] + k["gap"] for k in out)
        b = sum(k["exB"] + k["gap"] for k in out)
        ok &= a == span and b == span and all(k["exA"] >= 0 and k["exB"] >= 0 for k in out)
    check(ok, "rule A and rule B (+ gaps) partition the replay span exactly (300 random PDL / gap replays)")
    rp = [(0, 10, "a", 1), (8, 20, "b", 1), (25, 30, "c", 1)]   # b overlaps a by 2, gap 5 before c
    out, span = T.attribute(rp)
    check([k["exA"] for k in out] == [10, 10, 5] and [k["exB"] for k in out] == [8, 12, 5] and out[2]["gap"] == 5
          and out[1]["ovl"] == 2 and span == 30, "planted overlap 2 / gap 5: rule A credits the predecessor, rule B the successor")


def t_segments():
    plan = [{"seg": 0, "begin": 1, "end": 4097, "idx": 0, "T": 1, "side": "board"},
            {"seg": 1, "begin": 2, "end": 4098, "idx": 3, "T": 1, "side": "board"}]
    rows, t = [], 0

    def k(name, d, gx=1):
        nonlocal t
        rows.append((t, t + d, name, gx))
        t += d + 100
    k("junk_prepare", 500)
    k(T.MARK, 5, 1)
    for _ in range(3):
        k(T.FLUSH, 1000)
        k("x", 50)
        k("y", 60)
    k(T.MARK, 5, 4097)
    k("input_gen_between_segments", 300)
    k(T.MARK, 5, 2)
    for i in range(4):
        k(T.FLUSH, 1000)
        k("x", 50)
        if i == 2:
            k("odd", 10)   # one replay with a different sequence: dropped
        k("y", 60)
    k(T.MARK, 5, 4098)
    segs = T.split_segments(rows, plan)
    s0, s1 = T.segment_stats(segs[0]), T.segment_stats(segs[1])
    check(len(segs[0]) == 3 and s0["names"] == ["x", "y"] and s1["used"] == 3 and s1["dropped"] == 1,
          "markers delimit segments, flushes delimit replays, junk between segments ignored, odd replay dropped")


def t_roles():
    # in-graph order from the real stack8d T1 nsys trace (C7, job 0717)
    rows = T.read_trace(RES / "c7_ncu_clock" / "c7_nsys_cuda_gpu_trace.csv")
    st = T.segment_stats(T.split_segments(rows, [])[0])
    rl = T.roles("decode", st["names"], 1)
    check(rl == ["qkv", "attention", "o", "pooler+router", "experts", "unpooler", "glue"], f"decode T1 roles from the real trace: {rl}")
    ex = {r: round(k["exA"], 2) for k, r in zip(st["kernels"], rl)}
    d0 = {"qkv": 9.76, "attention": 5.15, "o": 5.22, "pooler+router": 17.30, "experts": 22.11, "unpooler": 3.78, "glue": 4.35}
    check(all(abs(ex[r] - d0[r]) < 0.2 for r in d0), f"rule A per kernel matches D0_table.md T1 within 0.2 us: {ex}")
    t32 = ["void sk2_kernel<2, 32, 3, 1, 4, 2, 4, true, false, 1, 1, x>", "void (anonymous namespace)::attn_kernel<1, false, 1>(p)",
           "void sk2_kernel<2, 32, 2, 2, 2, 2, 3, true, false, 1, 1, x>", "_boundary1",
           "void sk2_kernel<2, 32, 2, 2, 2, 2, 5, true, false, 1, 1, x>", "void sk2_kernel<2, 32, 1, 1, 8, 1, 4, false, true, 4, 3, x>",
           "_route_split", "void okc::moe_fused<false>(okc::Params)", "void sk2_kernel<2, 32, 4, 2, 2, 2, 3, true, false, 1, 1, x>", "_boundary2"]
    check(T.roles("decode", t32, 32) == ["qkv", "attention", "o", "glue", "pooler", "router", "glue", "experts", "unpooler", "glue"],
          "decode T32 order: pooler and router split by the sk2 router signature")
    t256 = ["nvjet_sm90_tss_144x64", "void (anonymous namespace)::attn_kernel<8, false, 3>(p)", "_boundary1", "void rl_early_projection<256>(m)",
            "void okc::moe_fused<true>(okc::Params)", "_route", "nvjet_sm90_tst_72x64"]
    check(T.roles("decode", t256, 256) == ["dense_group", "attention", "glue", "dense_group", "experts", "glue", "dense_group"],
          "decode T256: projections = dense_group")


def t_score():
    cs = C.scored("moe")
    t = {c["idx"]: 10.0 * (c["idx"] + 1) for c in cs}
    sc = C.score_pct_per_us(cs, t)
    check(all(abs(sc[c["idx"]] - 100 * 60 / (6 * 60 * t[c["idx"]])) < 1e-12 for c in cs), "score %/us = 100 w / (6 L_load), one shape per MoE load")
    cs = C.scored("decode")
    t = {c["idx"]: 100.0 for c in cs}
    sc = C.score_pct_per_us(cs, t)
    check(abs(sc[0] - 100 * 46 / (6 * (46 + 16) * 100)) < 1e-12, "decode: sliding / full share a load (L = 46 t_s + 16 t_f)")
    # first-order check against the exact geomean
    cs = C.scored("attn")
    t = {c["idx"]: 5.0 + c["idx"] for c in cs}
    def lnS(tt):
        L = {}
        for c in cs:
            L[c["load"]] = L.get(c["load"], 0) + c["weight"] * tt[c["idx"]]
        return -sum(math.log(v) for v in L.values()) / len(L)
    t2 = dict(t)
    t2[3] -= 0.01
    check(abs(100 * (math.exp(lnS(t2) - lnS(t)) - 1) / 0.01 - C.score_pct_per_us(cs, t)[3]) < 1e-3, "score %/us = d(geomean speedup)/dt numerically")


def t_ncu():
    plan = {"segments": [{"seg": 0, "begin": 1, "end": 4097, "side": "board", "idx": 0},
                         {"seg": 1, "begin": 2, "end": 4098, "side": "cand", "idx": 0}]}
    rows = [{"Kernel Name": "_ft1_marker", "Grid Size": "(1, 1, 1)"}, {"Kernel Name": "a", "gpu__time_duration.sum": "1,000"},
            {"Kernel Name": "b", "gpu__time_duration.sum": "2000"}, {"Kernel Name": "_ft1_marker", "Grid Size": "(4097, 1, 1)"},
            {"Kernel Name": "_ft1_marker", "Grid Size": "(2, 1, 1)"}, {"Kernel Name": "a", "gpu__time_duration.sum": "1500"}]
    m = N.map_to_segments(rows, plan)
    check([(s, k, x["name"], x["dur_us"]) for s, k, x in m] == [(0, 0, "a", 1.0), (0, 1, "b", 2.0), (1, 0, "a", 1.5)],
          "ncu results map to segments through the marker grid size")
    real = N.read_raw(RES / "c7_ncu_clock" / "node_none.csv")
    mm = N.metrics(real[4])
    check(len(real) == 21 and abs(mm["dur_us"] - 24.256) < 1e-6 and "moe_fused" in mm["name"],
          "real C7 ncu raw page parsed (21 results, moe_fused 24.256 us)")
    r3 = N.read_raw(RES / "round3_opus" / "ncu3_c1b_idx1.csv")
    check(bool(N.metrics(r3[0]).get("stalls_top")), "stall reasons parsed from the round-3 ncu page: " + N.mechanism(N.metrics(r3[0]))[:90])


def t_stamps():
    d = ST.decode_dir(RES / "s9_restamp" / "s9")
    k = d["T1"]["kernels"]
    check(k["qkv"]["ncta"] == 96 and k["experts"]["ncta"] == 132 and "experts" not in d["T16"]["kernels"]
          and 0 < k["o"]["wait"] < 5 and k["qkv"]["first"] == 0, "real s9 stamps (job s9_restamp): CTA counts, waits, T16 MID has no MoE stamps")
    order = [k[n]["first"] for n in ("qkv", "o", "pooler+router", "experts", "unpooler")]
    check(order == sorted(order), f"stamped kernels start in graph order at T1: {[round(x, 1) for x in order]}")
    m = ST.moe_stp([RES / "round2_opus1" / "stp_h200_p1.json", RES / "round2_opus1" / "stp_h200_p2.json"])
    ch = sum(v for _, v in m[8]["chain"] if v)
    check(abs(ch - m[8]["exit_max_us"]) < 0.5, f"MoE STP chain telescopes to exit_max at bs8 ({ch:.2f} vs {m[8]['exit_max_us']:.2f} us)")


def t_smi():
    s = S.summary(S.read(RES / "c7_ncu_clock" / "clk_node_base.csv"))
    check(s["active_sm_min"] == 1500.0 and s["active_sm_median"] == 1830.0, "real C7 base-clock log: min 1500 / median 1830 MHz (active samples)")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "clk.csv"
        p.write_text("".join(f"2026/10/31 08:00:{i // 10:02d}.{i % 10}00, {1830 if i < 50 else 1600} MHz, 3201 MHz, "
                             f"{'0x0000000000000004' if i >= 50 else '0x0000000000000000'}, 90 %, 650.0 W, 60\n" for i in range(100)))
        s = S.summary(S.read(p))
        check(s["busy"] == 100 and abs(s["sw_power_cap_frac"] - 0.5) < 1e-9 and s["clock_perturbed"], "SW power cap fraction + CLOCK-PERTURBED flag")


def t_end_to_end():
    with tempfile.TemporaryDirectory() as td:
        res = Path(td)
        cases = C.judge_cases("decode")
        rng = random.Random(3)
        names_T1 = ["void sk2_kernel<1, 8, 3, 1, 4, 2, 6, true, false, 1, 1, x>", "void (anonymous namespace)::attn_kernel<1, false, 13>(p)",
                    "void sk2_kernel<1, 8, 4, 1, 4, 1, 4, true, false, 2, 1, x>", "void sk2_kernel<1, 16, 4, 1, 8, 1, 5, true, false, 2, 1, x>",
                    "void okc::moe_fused<false>(okc::Params)", "void sk2_kernel<1, 8, 1, 1, 8, 2, 4, true, false, 2, 1, x>", "_boundary2"]
        durs = [9.9, 5.9, 7.9, 18.7, 22.2, 4.8, 5.1]
        p1 = res / "decode" / "p1"
        p2 = res / "decode" / "p2"
        p1.mkdir(parents=True)
        p2.mkdir(parents=True)
        for tag in ("main", "aa"):
            shapes = {}
            for c in cases:
                base = 69.7   # = the synthetic replay span below (durations - 0.8 us PDL overlap each)
                sides = {"board": {"median_us": base + 4.2, "routing": {"routes": 8, "distinct": 3}},
                         "cand": {"median_us": base + 4.2 - 0.6, "routing": {"routes": 8, "distinct": 3}}}
                if tag == "main":
                    sides["sglang"] = {"median_us": 2.3 * base + 4.2}
                    sides["board"]["check"] = {"ok": True, "msg": ""}
                shapes[str(c["idx"])] = {"sides": sides, "paired_cand_minus_board_us": -0.6}
            (p1 / f"time_{tag}.json").write_text(json.dumps({"overhead": {"overhead_ns": 4200.0}, "shapes": shapes}))
        for side, shift in (("board", 0.0), ("cand", -0.3)):
            rows, plan, t = [], [], 1_000_000
            for seg, c in enumerate(cases):
                plan.append({"seg": seg, "begin": 1 + seg, "end": 4097 + seg, "side": side, "idx": c["idx"], "T": 1, "iters": 24})
                rows.append([t, 5, 1 + seg, T.MARK])
                t += 1000
                for _ in range(24):
                    rows.append([t, 126000, 528, T.FLUSH])
                    t += 130000
                    s = t
                    for j, (n, d) in enumerate(zip(names_T1, durs)):
                        dd = d + (shift if j == 4 else 0) + (40.0 if (c["idx"] == 11 and j == 4) else 0)   # planted distortion at v32f
                        rows.append([s, int(dd * 1000 + rng.randint(-30, 30)), 132, n])
                        s += int((dd - 0.8) * 1000) if j < len(names_T1) - 1 else 0
                    t = s + 30000
                rows.append([t, 5, 4097 + seg, T.MARK])
                t += 5000
            with open(p2 / f"nsys_{side}_cuda_gpu_trace.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["Start (ns)", "Duration (ns)", "GrdX", "Name"])
                w.writerows(rows)
            (p2 / f"plan_{side}.json").write_text(json.dumps({"segments": plan}))
        out, gates, meta = R.build("decode", res)
        kinds = {r["kind"] for r in out}
        check({"total", "busy", "PDL-wait", "role"} <= kinds, f"end-to-end decode rows: kinds {sorted(kinds)}")
        check(all(r["clean_us"] != 0 for r in out) and any(r["clean_us"] == R.NM and r["kind"] == "PDL-wait" for r in out),
              "no stamps -> PDL-wait clean_us 'not measured', never 0")
        check(all(abs(g[2]) <= 1.0 for g in gates["floor"]) and len(gates["floor"]) == 24, "GATE_FLOOR passes on all 12 shapes x 2 files")
        bad = [g for g in gates["nsys"] if not g[3]]
        check(bad and all(g[1] == "v32f" for g in bad), f"GATE_NSYS flags only the planted v32f distortion: {bad[:2]}")
        sh = [r for r in out if r["file"] == "stack10" and r["kind"] == "role" and r["role"] == "experts" and r["shape"] == "d1s"]
        check(sh and abs(sh[0]["time_shift_us"] - (-0.3)) < 0.1, f"time_shift stack10 - v2bw4 on the experts role: {sh[0]['time_shift_us'] if sh else None}")
        tot = [r for r in out if r["kind"] == "total" and r["file"] == "stack10" and r["shape"] == "d1s"][0]
        check(tot["time_shift_us"] == -0.6 and abs(tot["clean_us"] - 69.7 + 0.6) < 1e-9 and tot["sglang_us"] != R.NM,
              "total row: clean = P1 median - overhead, shift = P1 paired, SGLang from P1")
        md = R.report_md("decode", out, gates, meta, {}, None)
        check("GATE_FLOOR" in md and "split distorted" in md, "report.md renders the gates")
        # resumability: no P1 -> totals 'not measured' but the floors + nsys rows still build
        for f in p1.glob("*.json"):
            f.unlink()
        out2, g2, m2 = R.build("decode", res)
        check(any(r["kind"] == "total" and r["clean_us"] == R.NM for r in out2) and m2["score_src"]["board"].startswith("judge"),
              "missing P1: totals 'not measured', score falls back to the judge medians (labelled)")


def t_pick_outside():
    """T3 2026-10-31 (KernelLab zzc): pick.json logs the kernels outside the top-N per (side, shape) with stem_profiled."""
    import ft1_pick as PK
    saved = (PK.R.nsys_side, PK.F.backsolve, PK.T.roles, PK.F.role_floors_us, PK.F.components, PK.C.files, PK.C.judge_cases)
    names = [f"void k{j}<(int){j}>(int)" for j in range(10)] + ["void k1<(int)99>(int)"]   # 11 kernels; k1 twice (2 configs)
    seg = {"names": names, "T": 1, "kernels": [{"exA": float(20 - j), "name": n} for j, n in enumerate(names)]}
    try:
        PK.R.nsys_side = lambda d, s: {i: seg for i in PK.C.NCU_SHAPES["moe"]}
        PK.F.backsolve = lambda *a, **k: {"router_load": 0, "router_distinct": 0}
        PK.T.roles = lambda p, n, t: ["r"] * len(n)
        PK.F.role_floors_us = lambda *a, **k: {}
        PK.F.components = lambda *a, **k: {}
        PK.C.files = lambda p: [{"role": "board"}]
        PK.C.judge_cases = lambda p: [{"_floor_us": 1.0} for _ in range(8)]
        with tempfile.TemporaryDirectory() as td:
            rx, src = PK.pick("moe", Path(td))
            pj = json.loads((Path(td) / "moe" / "p3" / "pick.json").read_text())
    finally:
        (PK.R.nsys_side, PK.F.backsolve, PK.T.roles, PK.F.role_floors_us, PK.F.components, PK.C.files, PK.C.judge_cases) = saved
    nsh = len(C.NCU_SHAPES["moe"])
    check(src == "P2 top-N" and len(pj["ranked"]) == C.NCU_TOP_N * nsh, f"pick: top-{C.NCU_TOP_N} per shape ranked")
    out = pj.get("outside_top_n", [])
    check(len(out) == (len(names) - C.NCU_TOP_N) * nsh, f"pick: {len(names) - C.NCU_TOP_N} kernels per shape logged outside the top-N ({len(out)})")
    lost = {x["kernel"] for x in out if not x["stem_profiled"]}
    kept = {x["kernel"] for x in out if x["stem_profiled"]}
    check(all("k8" in k or "k9" in k for k in lost) and kept and all("k1" in k for k in kept),
          f"pick: k8 / k9 have no phase data, k1<99> rides on the profiled k1 stem (lost {sorted(lost)}, kept {sorted(kept)})")


if __name__ == "__main__":
    for t in (t_floors, t_attribution, t_segments, t_roles, t_score, t_ncu, t_stamps, t_smi, t_end_to_end, t_pick_outside):
        print(f"--- {t.__name__}")
        t()
    print(f"FT1 TESTS {'ALL OK' if not FAILS else 'FAILED: ' + str(len(FAILS))}")
    sys.exit(1 if FAILS else 0)
