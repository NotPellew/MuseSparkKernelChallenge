#!/usr/bin/env python3
"""L1 (O7-splitK) desk count input: the K7 moe_fused -> K8 sk2 unpooler -> K9 _boundary2 handoff at T = 1 / 8, MEASURED from
the nsys GPU traces of the stack spans job (box, fusion_driver 20 cold graph replays per shape, 2 warm dropped; copied to
results/: stks8b_1 = board v2bw4 7e60888d, stks8b_3 = stack8b). Per shape: K7 duration / end, K8 start relative to K7's
end (negative = PDL overlap), K8 duration and how long it runs after K7 ends, same for K9 after K8.
  python3 problems/decode_layer/o7splitk/handoff.py"""
import csv
import json
import os
import statistics

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
for tag in ("stks8b_1_cand_v2bw4", "stks8b_3_cand_stack8b"):
    order = json.load(open(f"{D}/{tag}_nsys.order.json"))
    rows = list(csv.DictReader(open(f"{D}/{tag}_nsys_cuda_gpu_trace.csv")))
    reps, replays, cur = order["reps"], [], None
    for r in rows:
        if "reduce_kernel" in r["Name"]:
            cur = []
            replays.append(cur)
            continue
        if cur is not None:
            cur.append((int(r["Start (ns)"]), int(r["Duration (ns)"]), r["Name"]))
    for rp in replays:
        while rp and rp[-1][2].startswith("[CUDA memset]"):
            rp.pop()
    print("==", tag)
    for si, s in enumerate(order["shapes"]):
        if s["T"] not in (1, 8):
            continue
        rs = replays[si * reps:(si + 1) * reps][2:]
        cnt = statistics.mode(len(r) for r in rs)
        rs = [r for r in rs if len(r) == cnt]
        names = [k[2] for k in rs[0]]
        k7 = next(i for i, n in enumerate(names) if "moe_fused" in n)
        k8, k9 = k7 + 1, k7 + 2
        assert "sk2" in names[k8] and "boundary2" in names[k9], (names[k8][:30], names[k9][:30])
        m = lambda f: statistics.median(f(r) for r in rs) / 1e3  # noqa: E731
        end = lambda r, k: r[k][0] + r[k][1]  # noqa: E731
        print(f"  {s['text'][:26]:26s} T{s['T']}  K7 {m(lambda r: r[k7][1]):5.1f} us | K8 start {m(lambda r: r[k8][0] - end(r, k7)):+5.2f} "
              f"dur {m(lambda r: r[k8][1]):4.2f} after-K7 {m(lambda r: end(r, k8) - end(r, k7)):4.2f} | K9 start "
              f"{m(lambda r: r[k9][0] - end(r, k8)):+5.2f} dur {m(lambda r: r[k9][1]):4.2f} after-K8 {m(lambda r: end(r, k9) - end(r, k8)):4.2f}")
