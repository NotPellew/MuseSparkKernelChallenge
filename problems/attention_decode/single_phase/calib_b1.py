#!/usr/bin/env python3
"""SP-b1 calibration (KernelLab 29g lever 2, MEASURED screen, not an adoption verdict). Two numbers the SP-b1 estimate
rests on, measured on the frozen hard3 at sd1 / sv1 (batch 1, sliding) with plan overrides only (no rebuild):
  1. the cost of each extra 64-key tile per CTA once tiles are pipelined (plain split-KV with 16 / 8 splits =
     2 / 4 tiles per CTA vs the default one tile per CTA);
  2. hard3's existing cluster epilogue (cluster barrier + DSMEM pull, cs 4 / 8 / 16, one cluster per request) as the
     baseline an mbarrier-push epilogue must beat (SP-b1 = cs 8 with push).
Kill rule (orchestrator 10-29): SP-b1 must reach sd1 <= 4.6 us and sv1 <= 6.6 us.

For the batch-1 sliding scored shapes: every config is reference-checked (attention reference), then all configs are
timed interleaved (rotating order) under judge-style cold-L2 graph replay (h200/replica_core: 512 MB flush + gate),
REPS replays each, medians. Configs that fail to launch (cluster residency) or fail the reference are reported and
skipped. usage: python3 problems/attention_decode/single_phase/calib_b1.py [reps=40]"""
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ATT = HERE.parent
sys.path[:0] = [str(ATT), str(ATT.parents[1] / "h200")]
import torch  # noqa: E402
import harness_ad as H  # noqa: E402
import reference  # noqa: E402
import replica_core as rc  # noqa: E402

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
m = H.load_module(str(ATT / "rebase" / "cand_vj_hard3.py"))
timer = rc.Timer(flush_mb=512, gate_us=300)
ov = timer.overhead(reps=20)["overhead_ns"]
rows = []
for shape in [s for s in H.SCORED if "sliding" in s and s.startswith("batch 1,")]:
    case = H.parse(shape)
    cfg0 = reference.generate_input(seed=4242, **case)["config"]
    B, L = cfg0["batch"], cfg0["q_len"]
    pairs = cfg0["num_kv_heads"] // 2
    plan = m._plan(B, pairs, L, cfg0["window"], reference.generate_input(seed=4242, **case)["page_table"].shape[1],
                   cfg0["page_size"], torch.device("cuda"))
    plan = dict(plan, **m._TUNED.get((B, L, True, pairs), {}))
    n0 = plan["n_splits"]
    configs = {"default": None}
    for ns in (16, 8):
        configs[f"plain_n{ns}"] = dict(n_splits=ns, cs=0, ncl=1, nc=1, coop=plan.get("coop", 0))
    for cs in (4, 8, 16):
        configs[f"cl{cs}"] = dict(cs=cs, ncl=1, coop=0)
    graphs, ok = {}, {}
    for name, o in configs.items():
        data = reference.generate_input(seed=4242, **case)
        fn = (lambda data=data: m.kernel_fn(data)) if o is None else (lambda data=data, o=o: m._launch(data, **o))
        try:
            g, out = rc.capture(fn)
            g.replay()
            torch.cuda.synchronize()
            good, msg = reference.check_implementation(data, reference.collect(data, out))
        except Exception as ex:  # noqa: BLE001
            good, msg, g = False, f"launch: {repr(ex)[:120]}", None
        print(f"REF {shape[:60]:60s} {name:10s} {good} {msg[:90]}", flush=True)
        if good:
            graphs[name] = (g, data, out)
    names = list(graphs)
    times = {n: [] for n in names}
    for i in range(REPS):
        order = names[i % len(names):] + names[:i % len(names)]
        for n in order:
            times[n].append((timer.time_graph(graphs[n][0]) - ov) / 1000)
    med = {n: st.median(t) for n, t in times.items()}
    base = med.get("default")
    print(f"SWEEP B={B} L={L} plan n_splits={n0} coop={plan.get('coop', 0)} | " +
          "  ".join(f"{n} {v:.2f}" + (f" ({v / base:.3f})" if base else "") for n, v in med.items()), flush=True)
    rows.append({"shape": shape, "plan": {k: v for k, v in plan.items() if isinstance(v, (int, float))}, "medians": med,
                 "times": times})
    del graphs
    torch.cuda.empty_cache()
out = HERE / "results" / "calib_b1.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({"status": "MEASURED SCREEN ONLY (one process, interleaved, no A/A)", "reps": REPS, "rows": rows},
                          indent=1))
print("CALIB B1 DONE", flush=True)
