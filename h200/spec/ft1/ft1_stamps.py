"""FT-1 in-graph stamp readers (CPU). These are the only per-kernel numbers measured under clean timing (P1).

decode: problems/decode_layer/stack/stamp/stamp_drv.py npz (stamps_<T>.npz: sk2 = [reps, 4 slots, 6144] int64 globaltimer
  words 8192.. of each slot: qkv / o / pr / un; moe = [reps, 1584] MoE tiny DBG words, T <= 8 only). Word layout
  (stamp_sum.py docstring): CTA c entry [3c+1], tid-0 end [3c+2]; wait returned [2048+c]; pr routing-warp ends [5120+4c+w].
  MoE [8c+k]: 0 entry, 1 after the wait, 2 / 3 phase A / B end, 4 grid barrier exit, 5 CTA exit.
  Per kernel and replay: wait = median over CTAs (wait returned - entry) = the PDL wait (griddepcontrol.wait);
  work = last CTA end - median wait return; tail = last CTA end - median CTA end; first entry / last end relative to the
  replay's first stamped entry (qkv). Medians over replays.
  The stamped graph is a lab copy (stack9 / stack10 + write-only stamps); its A/A vs the unstamped graph is in the npz
  (t_stamp vs t_nostamp) and is reported next to every number.
moe: problems/moe_w4a16/round2/stp_run.py JSON (stp_h200_p<k>.json, arm V1s = c1b + OKC_STP write-only stamps; V1n = c1b,
  V3 = the pure weight stream kernel), bs 1 / 8 / 16 (the skinny builds; the WGS shapes have no stamps -> not measured).
  Chain (median-CTA times, us from the replay start): prologue = first A landed; phase A = A done - first A; A->B =
  first B landed - A done (incl. the readiness spin); phase B = B done - first B; B tail = latest B done - median B done;
  barrier wait = barrier passed - (latest arrive); final = last exit - barrier passed. The chain telescopes to exit_max.
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

MOE_G = 132
SLOTS = ["qkv", "o", "pooler+router", "unpooler"]   # stamp_drv slots 0..3 = the four sk2 launches (T <= 16)


def _med(v):
    v = [x for x in v if x is not None]
    return st.median(v) if v else None


def decode_npz(path) -> dict:
    import numpy as np
    z = np.load(path)
    sk, mo = z["sk2"].astype(np.int64), z["moe"].astype(np.int64)
    reps = sk.shape[0]
    out = {"reps": reps, "t_nostamp_us": float(np.median(z["t_nostamp"])), "t_stamp_us": float(np.median(z["t_stamp"])),
           "clock_mhz": float(z["clock_mhz"]), "kernels": {}}
    per = {k: {"wait": [], "work": [], "tail": [], "first": [], "last": [], "ncta": []} for k in SLOTS + ["experts"]}
    for r in range(reps):
        t0 = None
        rows = {}
        for s, name in enumerate(SLOTS):
            v = sk[r, s]
            n = int((v[2:3 * 682:3] > 0).sum())   # CTAs with an end stamp (c <= 681: words 3c+1 / 3c+2 stay below 2048)
            if n == 0:
                continue
            ent, end = v[1:3 * n:3], v[2:3 * n + 1:3]
            keep = (ent > 0) & (end > 0)
            if not keep.any():
                continue
            if name == "pooler+router":
                rend = v[5120:5120 + 4 * n].reshape(n, 4).max(axis=1)
                end = np.maximum(end, rend)
            wt = v[2048:2048 + n]
            ent, end, wt = ent[keep], end[keep], wt[keep]
            rows[name] = (ent, end, wt)
            t0 = ent.min() if t0 is None else min(t0, ent.min())
        m = mo[r][:MOE_G * 8]   # the in-layer MoE grid is 132 CTAs (stamp_sum.py l1); words past G*8 hold other stamps
        n = int((m[0::8] > 0).sum())
        if n:
            ent, aft, ext = m[0:8 * n:8], m[1:8 * n:8], m[5:8 * n:8]
            if (ent > 0).all() and (ext > 0).all():
                rows["experts"] = (ent, ext, aft)
        if t0 is None:
            continue
        for name, (ent, end, wt) in rows.items():
            ok = wt > 0
            per[name]["wait"].append(float(np.median(wt[ok] - ent[ok])) / 1e3 if ok.any() else None)
            per[name]["work"].append(float(end.max() - np.median(wt[ok])) / 1e3 if ok.any() else None)
            per[name]["tail"].append(float(end.max() - np.median(end)) / 1e3)
            per[name]["first"].append(float(ent.min() - t0) / 1e3)
            per[name]["last"].append(float(end.max() - t0) / 1e3)
            per[name]["ncta"].append(len(ent))
    for name, d in per.items():
        if d["first"]:
            out["kernels"][name] = {k: _med(v) for k, v in d.items()}
    return out


def decode_dir(d) -> dict:
    """{tag: decode_npz} for stamps_T*.npz in a stamp_drv output dir"""
    out = {}
    for p in sorted(Path(d).glob("stamps_T*.npz")):
        out[p.stem.split("_", 1)[1]] = decode_npz(p)
    return out


MOE_CHAIN = [("prologue (start -> first A unit landed)", None, "first_a"),
             ("phase A (first A landed -> A done, median CTA)", "first_a", "a_done"),
             ("A->B transition (A done -> first B landed, incl. readiness spin)", "a_done", "first_b"),
             ("phase B (first B landed -> B done, median CTA)", "first_b", "b_done"),
             ("B tail (median -> latest B done)", "b_done", "b_done_max"),
             ("B done -> latest barrier arrive", "b_done_max", "arrive_max"),
             ("grid barrier (latest arrive -> passed)", "arrive_max", "pass"),
             ("final pass (barrier passed -> last CTA exit)", "pass", "exit_max")]


def moe_stp(paths) -> dict:
    """{bs: {chain: [(label, us)], total_V1n, total_V1s, V3 (pure stream), aa_us, spin_sum, procs}} merged over processes
    (median of the per-process values)"""
    res = [json.loads(Path(p).read_text()) for p in paths]
    out = {}
    for key in sorted({k for r in res for k in r.get("cases", {})}):
        rows = [r["cases"][key] for r in res if key in r.get("cases", {})]
        bs = int(key[2:])
        s = [r["V1s"] for r in rows]
        ch = []
        for lab, a, b in MOE_CHAIN:
            v = []
            for x in s:
                ta = 0.0 if a is None else x.get(a)
                tb = x.get(b)
                v.append(None if ta is None or tb is None else tb - ta)
            ch.append((lab, _med(v)))
        out[bs] = {"chain": ch, "V1n_us": _med([r["median_us"]["V1n"] for r in rows]),
                   "V1s_us": _med([r["median_us"]["V1s"] for r in rows]),
                   "V3_stream_us": _med([r["median_us"].get("V3") for r in rows]),
                   "aa_V1s_minus_V1n_us": _med([r["paired_diff_us"]["V1s-V1n"][0] for r in rows]),
                   "spin_sum_us": _med([x.get("spin_sum") for x in s]),
                   "a_stream_bound": _med([x.get("a_stream_bound") for x in s]),
                   "b_stream_bound": _med([x.get("b_stream_bound") for x in s]),
                   "exit_max_us": _med([x.get("exit_max") for x in s]), "procs": len(rows)}
    return out
