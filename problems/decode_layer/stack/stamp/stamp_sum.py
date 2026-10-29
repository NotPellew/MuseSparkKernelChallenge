#!/usr/bin/env python3
"""Analysis of stamp_drv.py's stamps (CPU only). Rules PRE-REGISTERED 2026-10-29, before any box data.

  python3 stamp_sum.py <out_dir>

Words (relative to sk2 word 8192 of each slot; slot 0 qkv, 1 o, 2 pr, 3 un):
- CTA c: entry [3c + 1], tid-0 end [3c + 2] (smid [3c]);
- wait returned [2048 + c]; warp 0 main loop done [3072 + c];
- routing verdict [4096 + 4c], np_rtop [4096 + 4c + 1], 1 + np_rlast [4096 + 4c + 2];
- routing warp w end [5120 + 4c + w].
MoE (K7) word [8c + k]: 3 = phase B end (trigger), 4 = grid barrier exit, 5 = CTA exit.

LEVER A (pr = slot 2). Per replay:
- CTA end = max(tid-0 end, routing warps' ends);
- the routing CTA = the one CTA with np_rtop = 1;
- D = routing CTA end - median CTA end;
- S = routing CTA end - latest other CTA end (0 if the routing CTA is not last).
Then per shape: median D, median S, and the fraction L of replays in which the routing CTA ends last.
UNITS (pre-registered 2026-10-29 20:08Z, before any stamp data): the GO / NO-GO thresholds are judged on RAW us at
the box clock, NOT on clock-scaled us. Reasons:
  (1) the thresholds and the +0.28 / +0.52 % prior come from raw box measurements (nsys +2.03 / +1.71 us, the ncu tail)
      taken at the same ~1830 MHz;
  (2) the %-per-us table is built from box spans at that clock too, so scaling only the margin would mix units;
  (3) the judge's SM clock was never measured (1980 was an assumption), and the routing tail is not pure ALU:
      acq_rel atomics, __ldcg partials and the counter round trip do not scale with the SM clock.
Every us margin is also printed as the at-1980 equivalent (raw x clock / 1980) for information only.
- GO: L >= 0.8 AND median D >= 1.5 us at BOTH T8 and T16 -> build stack9 (stack8d + lever A).
  - Prior estimate +0.28 % realistic / +0.52 % best.
  - Refined from the stamps: best = S_T8 x 0.164 + S_T16 x 0.108 %, realistic = 0.55 x best.
- NO-GO: median D < 0.8 us at BOTH T8 and T16, OR L < 0.5 at both -> lever A closed (the tail is elsewhere).
- Otherwise GRAY.
Also printed: the routing work (routing CTA: last routing-warp end - verdict) over T, and how many CTAs finalized a router tile.

L1 (KernelLab 29zd), T1 (d1) and T8 (v1). K8 = un = slot 3, K7 = MoE.
- R1 (d1): K8 land spread (max - min entry) < 0.2 us -> "one wave": H2 row claiming not worth it at d1.
- R2 (d1). This operationalizes 29zd's "constant vs varies" (pre-registered here). It is ACROSS REPLAYS: with one
  landing wave, per-CTA spreads cannot separate the models. Per replay: F = K8 end (max finish), W = median wait
  return, L = median land; fw = F - W, fl = F - L; sd over replays.
  - model (i) if sd(fw) <= 0.6 sd(fl) and 1.8 <= median(fw) <= 3.2 us -> next: K8-only BFP_PDL_N = 4;
  - model (ii) if sd(fl) <= 0.6 sd(fw) and 3.8 <= median(fl) <= 5.4 us -> next: K7 arrive-and-exit;
  - else MIXED (both printed; per-CTA pooled values printed for information).
- R3 (v1 = T8): the last-finishing K8 CTA is among the 28 latest landers in >= 80 % of replays -> row claiming is the v1 lever.
Also printed, relative to K7's last phase-B end (trigger): K7 barrier exit min / max, K7 exit max, K8 first / last land,
K8 wait min / max, K8 finish max.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

W = {"T8": 0.164, "T16": 0.108}


def us(x):
    return x / 1e3


def lever_a(sk):
    """Routing set = CTAs whose flag word is non-zero (bit 0: the top CTA, which finalized the last router tile; bit 1,
    stack9 only: an A2 waiter that routes its own token). D = latest routing-set end - median CTA end; S = latest
    routing-set end - latest other CTA end (0 if a non-routing CTA is last); L = a routing-set CTA ends last."""
    pr = sk[:, 2, :].astype(np.int64)   # [reps, 6144]
    reps = pr.shape[0]
    out = {"D": [], "S": [], "last": [], "rwork": [], "nfin": [], "nroute": [], "err": 0}
    for r in range(reps):
        v = pr[r]
        ends0 = v[2:3 * 256:3]
        n = int((ends0 > 0).sum())
        ends0 = ends0[:n]
        rend = v[5120:5120 + 4 * n].reshape(n, 4).max(axis=1)
        end = np.maximum(ends0, rend)
        flag = v[4096 + 1:4096 + 4 * n:4]
        tops = np.nonzero(flag & 1)[0]
        rset = np.nonzero(flag != 0)[0]
        if len(tops) != 1:
            out["err"] += 1
            continue
        c = int(tops[0])
        med = np.median(end)
        rmax = end[rset].max()
        others = np.delete(end, rset)
        out["D"].append(us(rmax - med))
        out["S"].append(us(max(0, rmax - (others.max() if len(others) else rmax))))
        out["last"].append(int(np.argmax(end) in set(rset.tolist())))
        out["rwork"].append(us(rend[c] - v[4096 + 4 * c]))
        out["nfin"].append(int((v[4096 + 2:4096 + 4 * n:4] == 2).sum()))
        out["nroute"].append(len(rset))
    return out


def l1(sk, moe, tag):
    un = sk[:, 3, :].astype(np.int64)
    res = {}
    spreads, fw, fl, r3, rfw, rfl = [], [], [], [], [], []
    rel = {k: [] for k in ("k7_bar_min", "k7_bar_max", "k7_exit_max", "k8_land_min", "k8_land_max", "k8_wait_min",
                           "k8_wait_max", "k8_fin_max")}
    for r in range(un.shape[0]):
        v = un[r]
        fin = v[2:3 * 256:3]
        n = int((fin > 0).sum())
        land, fin, wait = v[1:3 * n:3], fin[:n], v[2048:2048 + n]
        spreads.append(us(land.max() - land.min()))
        fw.extend(us(fin - wait))
        fl.extend(us(fin - land))
        rfw.append(us(fin.max() - np.median(wait)))
        rfl.append(us(fin.max() - np.median(land)))
        late = np.argsort(land)[-28:]
        r3.append(int(np.argmax(fin) in late))
        m = moe[r].astype(np.int64)[:132 * 8].reshape(132, 8)
        if (m[:, 3] > 0).all():
            trig = m[:, 3].max()
            rel["k7_bar_min"].append(us(m[:, 4].min() - trig))
            rel["k7_bar_max"].append(us(m[:, 4].max() - trig))
            rel["k7_exit_max"].append(us(m[:, 5].max() - trig))
            rel["k8_land_min"].append(us(land.min() - trig))
            rel["k8_land_max"].append(us(land.max() - trig))
            rel["k8_wait_min"].append(us(wait.min() - trig))
            rel["k8_wait_max"].append(us(wait.max() - trig))
            rel["k8_fin_max"].append(us(fin.max() - trig))
    res["spread"] = float(np.median(spreads))
    res["fw_med"], res["fw_sd"] = float(np.median(fw)), float(np.std(fw))
    res["fl_med"], res["fl_sd"] = float(np.median(fl)), float(np.std(fl))
    res["r3"] = float(np.mean(r3))
    res["rfw_med"], res["rfw_sd"] = float(np.median(rfw)), float(np.std(rfw))
    res["rfl_med"], res["rfl_sd"] = float(np.median(rfl)), float(np.std(rfl))
    res["rel"] = {k: (float(np.median(x)) if x else None) for k, x in rel.items()}
    return res


def cmp_main(da, db):
    """Pre-registered (2026-10-29, before the re-stamp): A2 is KEPT if the routing tail D (latest routing-set end -
    median CTA end, raw us) drops by >= 1.0 us from stack8d (da) to stack9 (db) at BOTH T8 and T16; GRAY if at
    exactly one; KILLED if at neither. Expected (DERIVED from 0662 + the handoff budget): T8 ~1.4 us, T16 ~3 us."""
    res = {}
    for tag in ("T1", "T2", "T4", "T8", "T16"):
        row = []
        for d in (da, db):
            p = Path(d) / f"stamps_{tag}.npz"
            if not p.exists():
                row.append(None)
                continue
            a = lever_a(np.load(p)["sk2"])
            row.append((float(np.median(a["D"])), float(np.mean(a["last"])), float(np.median(a["nroute"]))) if a["D"] else None)
        res[tag] = row
        if None in row:
            print(f"CMP {tag}: missing data {row}")
            continue
        (d0, l0, n0), (d1, l1, n1) = row
        print(f"CMP {tag}: D stack8d {d0:.2f} us (routing CTAs {n0:.0f}, last {100 * l0:.0f} %) -> stack9 {d1:.2f} us (routing "
              f"CTAs {n1:.0f}, last {100 * l1:.0f} %): tail reduction {d0 - d1:+.2f} us")
    red = {t: (res[t][0][0] - res[t][1][0]) for t in ("T8", "T16") if res.get(t) and None not in res[t]}
    if len(red) == 2:
        k = sum(v >= 1.0 for v in red.values())
        dec = "KEEP" if k == 2 else ("GRAY" if k == 1 else "KILL")
        print(f"A2_DECISION {dec} (tail reduction T8 {red['T8']:+.2f} us, T16 {red['T16']:+.2f} us; KEEP needs >= 1.0 at both, "
              f"KILL if neither)")
        print("STAMP_CMP OK")
        return 0
    print("STAMP_CMP FAILED (T8 / T16 data missing)")
    return 1


def main():
    if sys.argv[1] == "--cmp":
        sys.exit(cmp_main(sys.argv[2], sys.argv[3]))
    d = Path(sys.argv[1])
    fail = 0
    clk = None
    try:
        import json
        c = json.loads((d / "clock.json").read_text())
        clk = float(c["start"]["spin_mhz"])
        e = c.get("end", {})
        print(f"CLOCK start spin {clk:.0f} MHz (nvidia-smi median {c['start'].get('smi_median_mhz')}), end spin "
              f"{e.get('spin_mhz')} MHz; decisions on RAW us, 'eq1980' = raw x clock / 1980 for information")
    except (OSError, KeyError, ValueError):
        print("CLOCK: no clock.json (eq1980 values use the npz clock_mhz if present)")

    def eq(x, z):
        c_ = clk if clk else (float(z["clock_mhz"]) if "clock_mhz" in z else None)
        return f" (eq1980 {x * c_ / 1980:.2f})" if c_ else ""
    A = {}
    for tag in ("T1", "T2", "T4", "T8", "T16"):
        p = d / f"stamps_{tag}.npz"
        if not p.exists():
            print(f"{tag}: no stamps file")
            fail = 1
            continue
        z = np.load(p)
        sk, moe = z["sk2"], z["moe"]
        a = lever_a(sk)
        if a["err"] or not a["D"]:
            print(f"STAMP_SUM FAIL {tag}: {a['err']} replays without exactly one routing CTA in slot 2")
            fail = 1
            continue
        A[tag] = {k: float(np.median(a[k])) for k in ("D", "S", "rwork", "nroute")}
        A[tag]["L"] = float(np.mean(a["last"]))
        A[tag]["nfin"] = float(np.median(a["nfin"]))
        print(f"A {tag}: routing CTA end - median CTA end D {A[tag]['D']:.2f} us{eq(A[tag]['D'], z)}, over the next-latest "
              f"S {A[tag]['S']:.2f} us{eq(A[tag]['S'], z)}, routing CTA last in {100 * A[tag]['L']:.0f} % of {len(a['D'])} "
              f"replays, routing work {A[tag]['rwork']:.2f} us{eq(A[tag]['rwork'], z)}, "
              f"tile finalizers {A[tag]['nfin']:.0f}, routing CTAs {A[tag]['nroute']:.0f}; graph us no-stamp {np.median(z['t_nostamp']):.2f} / stamp "
              f"{np.median(z['t_stamp']):.2f}")
        if tag in ("T1", "T8"):
            r = l1(sk, moe, tag)
            rr = r["rel"]
            print(f"L1 {tag}: K8 land spread {r['spread']:.2f} us{eq(r['spread'], z)}; per replay K8 end - median wait "
                  f"{r['rfw_med']:.2f}{eq(r['rfw_med'], z)} +- "
                  f"{r['rfw_sd']:.2f}, K8 end - median land {r['rfl_med']:.2f}{eq(r['rfl_med'], z)} +- {r['rfl_sd']:.2f} (sd over replays); per CTA "
                  f"finish-wait {r['fw_med']:.2f} +- {r['fw_sd']:.2f}, finish-land {r['fl_med']:.2f} +- {r['fl_sd']:.2f}; last "
                  f"finisher among the 28 latest landers {100 * r['r3']:.0f} %")
            if rr["k8_fin_max"] is not None:
                print(f"L1 {tag} (us after K7's last trigger): K7 barrier exit {rr['k7_bar_min']:+.2f}..{rr['k7_bar_max']:+.2f}, "
                      f"K7 exit max {rr['k7_exit_max']:+.2f}; K8 land {rr['k8_land_min']:+.2f}..{rr['k8_land_max']:+.2f}, "
                      f"wait {rr['k8_wait_min']:+.2f}..{rr['k8_wait_max']:+.2f}, finish max {rr['k8_fin_max']:+.2f}")
            if tag == "T1":
                print(f"L1_R1 {'ONE WAVE (row claiming not worth it at d1)' if r['spread'] < 0.2 else 'SPREAD >= 0.2 us'}")
                if r["rfw_sd"] <= 0.6 * r["rfl_sd"] and 1.8 <= r["rfw_med"] <= 3.2:
                    m = "MODEL (i) post-wait-bound -> next: K8-only BFP_PDL_N = 4"
                elif r["rfl_sd"] <= 0.6 * r["rfw_sd"] and 3.8 <= r["rfl_med"] <= 5.4:
                    m = "MODEL (ii) start-bound -> next: K7 arrive-and-exit"
                else:
                    m = "MIXED (neither model's rule holds)"
                print(f"L1_R2 {m}")
            else:
                print(f"L1_R3 {'ROW CLAIMING is the v1 lever' if r['r3'] >= 0.8 else 'row claiming NOT supported at v1'}")
    if "T8" in A and "T16" in A:
        a8, a16 = A["T8"], A["T16"]
        if a8["L"] >= 0.8 and a16["L"] >= 0.8 and a8["D"] >= 1.5 and a16["D"] >= 1.5:
            dec = "GO"
        elif (a8["D"] < 0.8 and a16["D"] < 0.8) or (a8["L"] < 0.5 and a16["L"] < 0.5):
            dec = "NO-GO"
        else:
            dec = "GRAY"
        best = a8["S"] * W["T8"] + a16["S"] * W["T16"]
        sc = f"; eq1980 D {a8['D'] * clk / 1980:.2f} / {a16['D'] * clk / 1980:.2f} us (information only)" if clk else ""
        print(f"LEVER_A_DECISION {dec} on RAW us (T8: D {a8['D']:.2f} us, last {100 * a8['L']:.0f} %; T16: D "
              f"{a16['D']:.2f} us, last {100 * a16['L']:.0f} %){sc}; stamp-refined estimate best +{best:.2f} %, realistic "
              f"+{0.55 * best:.2f} % (prior +0.28 / +0.52 %)")
    print("STAMP_SUM OK" if not fail else "STAMP_SUM FAILED")
    sys.exit(fail)


if __name__ == "__main__":
    main()
