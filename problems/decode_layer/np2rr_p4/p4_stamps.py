"""LAB ONLY (np2rr Problem 4). One stamp variant (p4_w.py or p4_rr.py), judge-style cold-L2 graph replays of the T 1 / 8 / 16
fused-path shapes; per replay reads, on one %globaltimer clock:
  sk2f (fused pooler + router): per-CTA start / end (sk2's SK2_DIAG record, dg = 32);
  _route_split (p4_w only): per-program start (after gdc_wait) / end;
  MoE: per-CTA entry, after wait, before route() (p4_rr: after the rstd prologue), routing tables, phase A / B done,
       grid barrier, exit.
Medians over REPS replays of each quantity (us, relative to sk2f's first CTA start). Writes results/<variant>.json.
usage: python3 problems/decode_layer/np2rr_p4/p4_stamps.py <p4_w.py|p4_rr.py> [reps=12]"""
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
sys.path.insert(0, LAYER)
sys.path.insert(0, os.path.join(LAYER, "rebase", "lab"))
import local_check as lc  # noqa: E402
import reference  # noqa: E402
from fusion_driver import graph_of  # noqa: E402

VAR = sys.argv[1]
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
SHAPES = ["batch 1, ctx 80000, layer sliding, page 1, dist soft",
          "batch 1, ctx 80000, layer sliding, page 1, q_len 8, dist soft",
          "batch 16, ctx 80000, layer sliding, page 1, spread agentic, dist soft",
          "batch 16, ctx 80000, layer full, page 1, spread agentic, dist soft"]
W = reference.generate_weights(reference.WEIGHTS_SEED)
mod = lc.load_module(os.path.join(HERE, VAR))
st = mod.prepare({k: v.clone() for k, v in W.items()})
G = st["nsm"] if isinstance(st["nsm"], int) else 132
moe = st["ma_scratch"][3]
skd = torch.zeros(8192 + 3 * 1024, dtype=torch.int64, device="cuda")
mod.bfp__get_ext().sk2_set_p4dbg(skd.data_ptr())
rtd = None
if hasattr(mod, "P4_RDBG"):
    rtd = torch.zeros(128, dtype=torch.int64, device="cuda")
    mod.P4_RDBG = rtd
flush = torch.ones(64 * 1024, 1024, device="cuda")
sink = torch.empty(1024, device="cuda")


def q(v, f):
    v = sorted(v)
    return {"min": v[0], "med": v[len(v) // 2], "max": v[-1], "2nd": v[-2] if len(v) > 1 else v[-1]}[f]


res = {"variant": VAR, "reps": REPS, "shapes": []}
for i, text in enumerate(SHAPES):
    d = lc.make_data(lc.parse_case(text, 4242 + i), W)
    T = d["config"]["tokens"]
    g, _ = graph_of(mod, st, d)
    for _ in range(3):
        torch.sum(flush, dim=0, out=sink)
        g.replay()
    torch.cuda.synchronize()
    acc = {}
    nsk = []
    for _ in range(REPS):
        moe.zero_(); skd.zero_()
        if rtd is not None:
            rtd.zero_()
        torch.sum(flush, dim=0, out=sink)
        g.replay()
        torch.cuda.synchronize()
        sk = skd[8192:].view(-1, 3).cpu()
        sk = sk[sk[:, 1] > 0]
        a = moe[:G * 10].cpu().tolist()
        if len(sk) == 0 or a[0 * 8] == 0:
            continue
        nsk.append(len(sk))
        t0 = int(sk[:, 1].min())
        us = lambda xs: [(x - t0) / 1e3 for x in xs if x > 0]   # noqa: E731
        m = {k: us([a[c * 8 + k] for c in range(G)]) for k in range(6)}
        m["wait"] = us(a[G * 8:G * 9])
        m["preroute"] = us(a[G * 9:G * 10])
        vals = {"sk_start_max": q(us(sk[:, 1].tolist()), "max"), "sk_end_med": q(us(sk[:, 2].tolist()), "med"),
                "sk_end_2nd": q(us(sk[:, 2].tolist()), "2nd"), "sk_end_max": q(us(sk[:, 2].tolist()), "max")}
        if rtd is not None:
            r = rtd[:2 * T].view(T, 2).cpu()
            vals["rt_start_min"] = q(us(r[:, 0].tolist()), "min")
            vals["rt_end_max"] = q(us(r[:, 1].tolist()), "max")
        for k, nm in ((0, "entry"), ("wait", "wait"), ("preroute", "preroute"), (1, "tables"), (2, "A"), (3, "B"), (4, "bar"),
                      (5, "exit")):
            if m[k]:
                for f in ("min", "med", "max"):
                    vals[f"moe_{nm}_{f}"] = q(m[k], f)
        pred = vals.get("rt_end_max", vals["sk_end_max"])
        der = {"gap_after_pred": ("moe_entry_min", None), "moe_entry_minus_sk_end": ("moe_entry_min", "sk_end_max"),
               "moe_span": ("moe_exit_max", "moe_entry_min"), "moe_incr_proxy": ("moe_exit_max", None),
               "prologue": ("moe_preroute_med", "moe_wait_med"), "tables": ("moe_tables_med", "moe_preroute_med"),
               "phaseA": ("moe_A_med", "moe_tables_med"), "phaseB": ("moe_B_med", "moe_A_med"),
               "tail": ("moe_exit_max", "moe_B_med")}
        for k, (a1, a2) in der.items():   # a missing stamp only drops the quantities that need it
            if a1 in vals and (a2 is None or a2 in vals):
                vals[k] = vals[a1] - (pred if a2 is None else vals[a2])
        for k, v in vals.items():
            acc.setdefault(k, []).append(v)
    row = {"text": text, "T": T, "n_sk_ctas": statistics.median(nsk) if nsk else 0,
           "q": {k: statistics.median(v) for k, v in acc.items()}}
    res["shapes"].append(row)
    qq = row["q"]
    print(f"{VAR} T={T:2d} {text[:34]:34s} sk_end_max {qq.get('sk_end_max', 0):6.2f} (2nd {qq.get('sk_end_2nd', 0):6.2f}) "
          + (f"rt {qq['rt_start_min']:6.2f}-{qq['rt_end_max']:6.2f} " if 'rt_end_max' in qq else "")
          + f"| moe entry {qq.get('moe_entry_min', 0):6.2f}/{qq.get('moe_entry_max', 0):6.2f} gap {qq.get('gap_after_pred', 0):5.2f} "
          f"entry-skend {qq.get('moe_entry_minus_sk_end', 0):5.2f} | wait {qq.get('moe_wait_med', 0):6.2f} prologue {qq.get('prologue', 0):5.2f} "
          f"tables {qq.get('tables', 0):5.2f} A {qq.get('phaseA', 0):6.2f} B {qq.get('phaseB', 0):6.2f} tail {qq.get('tail', 0):5.2f} "
          f"| span {qq.get('moe_span', 0):6.2f} incr~ {qq.get('moe_incr_proxy', 0):6.2f}", flush=True)
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(res, open(os.path.join(HERE, "results", VAR.replace(".py", ".json")), "w"), indent=1)
print("P4 STAMPS DONE", VAR, flush=True)
