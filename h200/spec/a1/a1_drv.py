#!/usr/bin/env python3
"""A1 driver: per-step stamps inside one KV tile + the finalize chain of the attention board kernel hard3 (sliding b1 q1 = sd1,
sliding b1 q8 = sv1), standalone, cold-L2 graph replays (as problems/attention_decode/sliding/phase.py = job 0276).

  python3 a1_drv.py run  --proc 1 [--reps 80] [--shapes sd1,sv1] [--out DIR]     one process: both shapes, writes DIR/a1_<shape>_p<k>.json
  python3 a1_drv.py table DIR                                                    per-phase table (+ agreement of the 2 processes) -> stdout

Stamps (slot k = thread 0, k+16 = the CTA's last warp; ns = %globaltimer, cycles = clock64 in row [64 + slot]); see README.md.
Per replay the LAST-FINISHING CTA (max slot-22 stamp; for the last-CTA-finalize plan the CTA that ran the finalize, slot 14) is the
critical path. Step time = clock64 delta / that CTA's mean SM clock (cycles per ns over its lifetime, slot 0 -> 22).
The stamped build is a COPY of hard3 (a1_hard3_stamps.py, audited by a1_audit.py); it perturbs scheduling slightly (instrumentation
effect = stamped net - hard3 net is reported), so the table is NOT an additive decomposition of the uninstrumented time.
"""
import argparse
import glob
import hashlib
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
HARD3 = os.path.join(ROOT, "h200/candidates/attention_decode/board1030_hard3/cand_vj_hard3.py")
HARD3_MD5 = "8c222e4322b21dd8276caeada0aea432"
STAMPED = os.path.join(HERE, "a1_hard3_stamps.py")

# (name, from slot, to slot, thread-1 variant ok?)  thread-0 slots: 0..22 (+ A1 slots 24..35); last warp: slot + 16 for slots >= 24
COMMON_HEAD = [
    ("entry_to_segment", 0, 16), ("page_and_raw_issue", 16, 17), ("page_wait_barrier", 17, 1), ("initial_kv_issue", 1, 8),
    ("raw_q_residual_wait", 8, 18), ("rope_table", 18, 9), ("q_norm_rope_pack", 9, 10), ("new_kv_norm_store", 10, 11),
    ("new_kv_patch", 11, 2), ("consumer_setup", 2, 19), ("first_kv_residual_wait", 19, 12),
]
TILE = {
    "sd1": [("T1 tile issue/commit (after sync)", 12, 24), ("T2 K frags LDS", 24, 25), ("T3 Q.K mma (+ K cvt)", 25, 26),
            ("T4 softmax (mask, max, exp, sum)", 26, 27), ("T5 P.V (V frags + mma)", 27, 28), ("T6 tile tail", 28, 13)],
    "sv1": [("T1 QK wgmma issue (after sync)", 12, 24), ("T2 V->V^T transpose+fence", 24, 25), ("T3 V^T warpgroup sync", 25, 26),
            ("T4 QK wgmma wait", 26, 27), ("T5 mask / offset", 27, 28), ("T6 exp+pack P half 0", 28, 29),
            ("T7 PV0 fence+sync+issue, exp+pack half 1", 29, 30), ("T8 PV1 issue + wgmma wait (PV landed)", 30, 31),
            ("T9 tile tail", 31, 13)],
}
TAIL = {
    "sd1": [("drain after loop", 13, 3), ("warp-half state exchange", 3, 35), ("partial store: reds issued", 35, 20),
            ("publication: fence + CTA barrier", 20, 21), ("request wait / last-CTA detect (counter atomic)", 21, 4),
            ("finalize: acquire fence", 4, 14), ("finalize: gate+workspace loads", 14, 32), ("finalize: normalize / gate math", 32, 33),
            ("finalize: stores issued (pass loop end)", 33, 34), ("finalize: reset + end", 34, 5), ("final CTA sync", 5, 22)],
    "sv1": [("drain after loop", 13, 3), ("pre-merge", 3, 35), ("partial store: reds issued", 35, 20),
            ("publication: fence + CTA barrier", 20, 21), ("request wait (all splits' merges)", 21, 4),
            ("finalize slice: workspace+gate loads", 4, 32), ("finalize slice: normalize / gate math", 32, 33),
            ("finalize slice: stores issued", 33, 34), ("finalize: counter reset + end", 34, 5), ("final CTA sync", 5, 22)],
}


def med(v):
    return st.median(v) if v else None


def pct(v, q):
    if not v:
        return None
    s = sorted(v)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def stat3(v):
    return None if not v else {"median": med(v), "p10": pct(v, .1), "p90": pct(v, .9), "n": len(v)}


def steps_for(shape):
    return COMMON_HEAD + TILE[shape] + TAIL[shape]


def step_us(x, a, b, off1=False):
    """x = one CTA's 128-int row. -> microseconds of clock64 delta / mean SM clock of this CTA, or None"""
    sa, sb = a + (16 if (off1 and a >= 24) else 0), b + (16 if (off1 and b >= 24) else 0)
    if x[sa] <= 0 or x[sb] <= 0 or x[64 + sa] <= 0 or x[64 + sb] <= 0:
        return None
    d = x[64 + sb] - x[64 + sa]
    if d < 0:
        return None
    if x[0] <= 0 or x[22] <= 0 or x[22] <= x[0] or x[64 + 22] <= x[64]:
        return None
    f = (x[64 + 22] - x[64]) / (x[22] - x[0])    # cycles per ns
    return d / f / 1000.0


def run(args):
    import torch
    sys.path[:0] = [os.path.join(ROOT, "h200"), os.path.join(ROOT, "problems/attention_decode")]
    import harness_ad as H
    import reference
    import replica_core as rc
    assert hashlib.md5(open(HARD3, "rb").read()).hexdigest() == HARD3_MD5, "hard3 md5"
    shapes = {"sd1": H.SCORED[0], "sv1": H.SCORED[2]}
    assert "layer sliding" in shapes["sd1"] and "q_len" not in shapes["sd1"] and "batch 1," in shapes["sd1"], shapes["sd1"]
    assert "layer sliding" in shapes["sv1"] and "q_len 8" in shapes["sv1"] and "batch 1," in shapes["sv1"], shapes["sv1"]
    base = H.load_module(HARD3)
    lab = H.load_module(STAMPED)
    timer = rc.Timer(flush_mb=512, gate_us=300)
    overhead = timer.overhead(reps=20)["overhead_ns"]
    os.makedirs(args.out, exist_ok=True)
    print("A1_START", json.dumps(rc.gpu_env()), "overhead_us", overhead / 1000, flush=True)
    for name in args.shapes.split(","):
        shape = shapes[name]
        data = reference.generate_input(seed=4242, **H.parse(shape))
        cfg = data["config"]
        B, L = cfg["batch"], cfg["q_len"]
        pairs = cfg["num_kv_heads"] // 2
        plan = base._plan(B, pairs, L, cfg["window"], data["page_table"].shape[1], cfg["page_size"], data["qkv"].device)
        plan.update(base._TUNED.get((B, L, True, pairs), {}))
        n = plan["n_splits"] * B * pairs
        dbg = torch.zeros((max(n, 1024), 128), device="cuda", dtype=torch.int64)
        ga, oa = rc.capture(lambda: base.kernel_fn(data))
        gd, od = rc.capture(lambda: lab._launch(data, dbg=dbg))
        ta, td, rows = [], [], []
        for rep in range(args.reps):
            dbg.zero_()
            if rep % 2:
                td.append(timer.time_graph(gd) - overhead); ta.append(timer.time_graph(ga) - overhead)
            else:
                ta.append(timer.time_graph(ga) - overhead); td.append(timer.time_graph(gd) - overhead)
            d = dbg[:n].cpu().tolist()
            rows.append([x for x in d if x[0] > 0 and x[22] > 0])
        # outputs: stamped vs hard3 (the fp32 reds are order-nondeterministic, so also hard3 vs itself)
        ga.replay(); torch.cuda.synchronize(); o1 = oa.clone()
        ga.replay(); torch.cuda.synchronize(); o2 = oa.clone()
        gd.replay(); torch.cuda.synchronize(); o3 = od.clone()
        ok_b, msg_b = reference.check_implementation(data, reference.collect(data, oa))
        ok_s, msg_s = reference.check_implementation(data, reference.collect(data, od))
        diff = lambda a, b: float((a.float() - b.float()).abs().max())
        ident = dict(max_abs_hard3_vs_hard3=diff(o1, o2), max_abs_hard3_vs_stamped=diff(o1, o3),
                     neq_hard3_vs_hard3=int((o1 != o2).sum()), neq_hard3_vs_stamped=int((o1 != o3).sum()), numel=int(o1.numel()),
                     ref_ok_hard3=bool(ok_b), ref_ok_stamped=bool(ok_s), ref_msg_hard3=str(msg_b)[:200], ref_msg_stamped=str(msg_s)[:200])
        print("A1_IDENT", name, json.dumps(ident), flush=True)
        if not (ok_b and ok_s):
            print("A1_REF_FAIL", name, flush=True)
        json.dump(dict(shape_name=name, shape=shape, plan=plan, ctas=n, proc=args.proc, reps=args.reps, hard3_md5=HARD3_MD5,
                       stamped_md5=hashlib.md5(open(STAMPED, "rb").read()).hexdigest(), overhead_us=overhead / 1000,
                       net_hard3_us=[x / 1000 for x in ta], net_stamped_us=[x / 1000 for x in td], ident=ident, gpu=rc.gpu_env(),
                       stamps=rows),
                  open(os.path.join(args.out, f"a1_{name}_p{args.proc}.json"), "w"))
        print(f"A1_SHAPE {name} plan={plan} ctas={n} net_hard3={med(ta)/1000:.3f}us net_stamped={med(td)/1000:.3f}us", flush=True)
        del ga, gd, oa, od, data, dbg
        torch.cuda.empty_cache()


def analyze(doc):
    name = doc["shape_name"]
    steps = steps_for(name)
    coop = doc["plan"].get("coop", 0)
    crit = {s[0]: [] for s in steps}
    crit1 = {s[0]: [] for s in steps}
    allc = {s[0]: [] for s in steps}
    spans, chain, tile = [], [], []
    for rows in doc["stamps"]:
        if not rows:
            continue
        cand = [x for x in rows if x[14] > 0] if not coop and name == "sd1" else rows      # last-CTA finalize: the CTA that finalized
        cand = cand or rows
        c = max(cand, key=lambda x: x[22])
        spans.append((max(x[22] for x in rows) - min(x[0] for x in rows)) / 1000)
        tot = 0.0
        for (nm, a, b) in steps:
            v = step_us(c, a, b)
            if v is not None:
                crit[nm].append(v)
                tot += v
            v1 = step_us(c, a, b, off1=True) if (a >= 24 and b >= 24) else None
            if v1 is not None:
                crit1[nm].append(v1)
            for x in rows:
                w = step_us(x, a, b)
                if w is not None:
                    allc[nm].append(w)
        chain.append(tot)
        t = step_us(c, 12, 13)
        if t is not None:
            tile.append(t)
    return dict(steps=steps, crit={k: stat3(v) for k, v in crit.items()}, crit_lastwarp={k: stat3(v) for k, v in crit1.items() if v},
                allctas={k: stat3(v) for k, v in allc.items()}, chain_sum=stat3(chain), tile_12_13=stat3(tile), device_span=stat3(spans),
                net_hard3=stat3(doc["net_hard3_us"]), net_stamped=stat3(doc["net_stamped_us"]),
                instr_effect_us=med(doc["net_stamped_us"]) - med(doc["net_hard3_us"]), ident=doc["ident"], plan=doc["plan"], ctas=doc["ctas"])


def fmt(s):
    return "      -        " if not s else f"{s['median']:6.3f} [{s['p10']:5.3f},{s['p90']:5.3f}]"


def table(d):
    out = []
    for name in ("sd1", "sv1"):
        docs = sorted(glob.glob(os.path.join(d, f"a1_{name}_p*.json")))
        if not docs:
            continue
        an = [analyze(json.load(open(f))) for f in docs]
        a0 = an[0]
        out.append(f"## {name}: {json.load(open(docs[0]))['shape']}   plan {a0['plan']}  CTAs {a0['ctas']}  processes {len(an)}")
        for i, a in enumerate(an, 1):
            out.append(f"   p{i}: net hard3 {fmt(a['net_hard3'])} us | net stamped {fmt(a['net_stamped'])} us | instrumentation effect {a['instr_effect_us']:+.3f} us | "
                       f"device span {fmt(a['device_span'])} | critical-CTA chain sum {fmt(a['chain_sum'])} | tile 12->13 {fmt(a['tile_12_13'])}")
            out.append(f"       outputs: {json.dumps({k: v for k, v in a['ident'].items() if not k.startswith('ref_msg')})}")
        out.append("   per step, median [p10,p90] us over replays; 'crit' = last-finishing CTA (finalizer CTA at sd1), 'all' = pooled over every CTA and replay")
        out.append(f"   {'step':54s} " + " | ".join(f"p{i} crit" + " " * 12 for i in range(1, len(an) + 1)) + " | % of chain (p1) | p1 all-CTAs         | p1 crit last-warp")
        chain1 = an[0]["chain_sum"]["median"] if an[0]["chain_sum"] else None
        for (nm, a, b) in a0["steps"]:
            cells = [fmt(x["crit"][nm]) for x in an]
            c1 = an[0]["crit"][nm]
            share = f"{100 * c1['median'] / chain1:5.1f}%" if (c1 and chain1) else "   -  "
            out.append(f"   {nm:54s} " + " | ".join(cells) + f" |      {share}      | {fmt(an[0]['allctas'][nm])} | {fmt(an[0]['crit_lastwarp'].get(nm))}")
        out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--proc", type=int, default=1)
    r.add_argument("--reps", type=int, default=80)
    r.add_argument("--shapes", default="sd1,sv1")
    r.add_argument("--out", default=os.path.join(ROOT, "h200/results/a1_attn_stamps"))
    t = sub.add_parser("table")
    t.add_argument("dir")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    else:
        print(table(a.dir))


if __name__ == "__main__":
    main()
