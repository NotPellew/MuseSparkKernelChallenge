#!/usr/bin/env bash
# Harness diagnostic (KernelLab 28f, agreed by orchestrator + KernelLab 2026-10-28): does the fixed A-then-B input clone +
# graph capture in ab_block.py:81 cause the per-shape A/A offsets (b1 full ~+0.9 %)? 6 A/A blocks with the current harness
# and 6 with ab_block_capalt.py (clone + capture in the block order), interleaved in one session. A = np2b, B = v_aa_np2b.
set -uo pipefail
R=problems/decode_layer/rebase; A=$R/cand_vj_np2b.py; B=$R/lab/v_aa_np2b.py; O=dev/research/harness_diag
for i in 1 2 3 4 5 6; do
  if (( i % 2 )); then ord=AB; else ord=BA; fi
  timeout 600 python3 $R/lab/ab_block.py        $A $B $O/cur/block_$i.json $ord 40 2>&1 | grep -E "BAD|BLOCK DONE|Error" | sed "s/^/cur $i $ord: /"
  timeout 600 python3 $R/lab/ab_block_capalt.py $A $B $O/alt/block_$i.json $ord 40 2>&1 | grep -E "BAD|BLOCK DONE|Error" | sed "s/^/alt $i $ord: /"
done
python3 - "$O" <<'PY'
import json, math, statistics as st, sys, glob, os
O = sys.argv[1]
def med_ratio(blk, s):
    a, b = blk[s]["A"], blk[s]["B"]; n = min(len(a), len(b))
    return st.median(b[i] / a[i] for i in range(n))
res = {}
for h in ("cur", "alt"):
    blocks = []
    for i in range(1, 7):
        p = f"{O}/{h}/block_{i}.json"
        if os.path.exists(p):
            d = json.load(open(p)); d = {k: v for k, v in d.items() if isinstance(v, dict) and "A" in v}
            blocks.append((i, d))
    shapes = sorted(set().union(*[set(d) for _, d in blocks])) if blocks else []
    res[h] = {}
    for s in shapes:
        allr = [med_ratio(d, s) for _, d in blocks if s in d]
        ab = [med_ratio(d, s) for i, d in blocks if s in d and i % 2 == 1]
        ba = [med_ratio(d, s) for i, d in blocks if s in d and i % 2 == 0]
        g = lambda v: math.exp(st.mean(math.log(x) for x in v)) if v else float("nan")
        res[h][s] = (g(allr), g(ab), g(ba))
print("per-shape A/A (B/A geomean of block medians): all | AB-order blocks | BA-order blocks")
for s in res.get("cur", {}):
    c, a = res["cur"][s], res.get("alt", {}).get(s, (float("nan"),) * 3)
    print(f"{s[:62]:<62} cur {c[0]:.4f} | {c[1]:.4f} | {c[2]:.4f}    alt {a[0]:.4f} | {a[1]:.4f} | {a[2]:.4f}")
json.dump(res, open(f"{O}/summary.json", "w"), indent=1)
PY
echo "HARNESS DIAG DONE"
