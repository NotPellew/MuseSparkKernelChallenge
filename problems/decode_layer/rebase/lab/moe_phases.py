"""MoE phase breakdown per scored shape (lab/v_moedbg.py): judge-style cold-L2 graph replays, per-CTA %globaltimer
stamps of vjeux's MoE kernel read after each replay. Reports, per stamp, the median over replays of the earliest /
median / latest CTA relative to the earliest kernel entry (us). Writes lab/results/fusion/moe_phases.json.
usage: python3 problems/decode_layer/rebase/lab/moe_phases.py"""
import json, os, statistics, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAYER)
sys.path.insert(0, HERE)
import local_check as lc  # noqa: E402
import reference  # noqa: E402
from fusion_driver import graph_of  # noqa: E402

NAMES = {0: "entry", 8: "after wait", 1: "routing tables", 7: "WGS gather", 6: "WGS ranges", 2: "phase A done",
         3: "phase B done", 4: "grid barrier", 5: "exit"}
W = reference.generate_weights(reference.WEIGHTS_SEED)
mod = lc.load_module(os.path.join(HERE, "v_moedbg.py"))
st = mod.prepare({k: v.clone() for k, v in W.items()})
dbg = st["ma_scratch"][3]
flush = torch.ones(64 * 1024, 1024, device="cuda")
sink = torch.empty(1024, device="cuda")
out = []
for i, text in enumerate(lc.SCORED):
    d = lc.make_data(lc.parse_case(text, 4242 + i), W)
    g, _ = graph_of(mod, st, d)
    for _ in range(3):
        torch.sum(flush, dim=0, out=sink)
        g.replay()
    torch.cuda.synchronize()
    G = st["nsm"] if isinstance(st["nsm"], int) else 132
    reps = {k: {"min": [], "med": [], "max": []} for k in NAMES}
    for _ in range(12):
        dbg.zero_()
        torch.sum(flush, dim=0, out=sink)
        g.replay()
        torch.cuda.synchronize()
        a = dbg[:G * 9].view(-1).cpu().tolist()
        t = {k: [a[c * 8 + k] for c in range(G) if a[c * 8 + k] > 0] for k in range(8)}
        t[8] = [x for x in a[G * 8:G * 9] if x > 0]
        if not t[0]:
            continue
        t0 = min(t[0])
        for k in NAMES:
            if t[k]:
                v = sorted((x - t0) / 1e3 for x in t[k])
                reps[k]["min"].append(v[0]); reps[k]["med"].append(v[len(v) // 2]); reps[k]["max"].append(v[-1])
    row = {"text": text, "T": d["config"]["tokens"], "stamps": {}}
    for k, nm in NAMES.items():
        if reps[k]["min"]:
            row["stamps"][nm] = {q: statistics.median(reps[k][q]) for q in ("min", "med", "max")}
    out.append(row)
    s = row["stamps"]
    print(f"{i:2d} T={row['T']:3d} " + "  ".join(f"{nm}: {v['min']:.1f}/{v['med']:.1f}/{v['max']:.1f}" for nm, v in s.items()), flush=True)
json.dump(out, open(os.path.join(HERE, "results", "fusion", "moe_phases.json"), "w"), indent=1)
print("MOE PHASES DONE", flush=True)
