#!/usr/bin/env python3
"""Per-shape idle budget + per-boundary prices for the decode layer (deliverable 1 of the megakernel investigation).
Pure analysis: reads existing repo files, writes dev/research/megakernel/idle_budget_data.json.  python3 -I idle_budget.py

Inputs (all MEASURED unless noted):
  trace   : trace_parse.load(tag), tag in {stack8b (primary, newest), v2bw4 (board file)}; 20 cold-L2 replays/shape, 2 dropped
  bytes   : ROOFLINE_np2b.md section 9 per-kernel tables (ncu DRAM MB + GFLOP, job 0235)
  curve   : problems/decode_layer/rebase/lab/results/fusion/bw_probe.json (lone streaming kernel, cold L2, job 0245)
  judge   : problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.{72eeacf8..,98626206..}.json (okc runs of the board file)
Score model: exact load-level geomean.  load_j = 46 * t_sliding_j + 16 * t_full_j, 6 loads; gain = 1/6 * sum_j ln(L_j / (L_j - dL_j)).
"""
import json, math, os, re, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trace_parse as tp

REPO = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
NP2B = f"{REPO}/problems/decode_layer/rebase/ROOFLINE_np2b.md"
BWP = f"{REPO}/problems/decode_layer/rebase/lab/results/fusion/bw_probe.json"
JUDGE = [f"{REPO}/problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.{h}.json" for h in ("72eeacf87bc548ee", "986262069d844172")]

SHAPES = ["d1s", "d1f", "d16s", "d16f", "d32s", "d32f", "v1s", "v1f", "v16s", "v16f", "v32s", "v32f"]
W = [46, 16] * 6                       # weight per shape (TASK.md)
LOADS = [("decode 1", 0, 1), ("decode 16", 2, 3), ("decode 32", 4, 5), ("verify 1", 6, 7), ("verify 16", 8, 9), ("verify 32", 10, 11)]
TENSOR_TFLOPS = 989.0
ASYM_TBS = 4.43      # DRAM read ceiling, one kernel >= 520 MB (bw_probe 4.40-4.42, ROOFLINE_np2b s1: 4.42-4.45)
T_SYNC = 0.9         # in-kernel grid-wide dependency, hot: MoE grid barrier 0.8-1.0 us (np2b s4 / COUNT.md; MEASURED 0252)
T_LAUNCH_PDL, T_LAUNCH_PLAIN = 0.59, 0.66


# ---------------------------------------------------------------- curve
def build_curve():
    d = json.load(open(BWP))
    best = {}
    for r in d["read"]:
        best[r["mb"]] = min(best.get(r["mb"], 1e9), r["us"])
    xs = sorted(best)
    return xs, [best[x] for x in xs]


CX, CY = build_curve()


def t_curve(mb):
    """lone streaming kernel time (us) for `mb` MB, cold L2, best CTA config; linear interpolation in MB between probe points"""
    if mb <= CX[0]:
        return CY[0]
    if mb >= CX[-1]:
        return CY[-1] * mb / CX[-1]
    for i in range(1, len(CX)):
        if mb <= CX[i]:
            f = (mb - CX[i - 1]) / (CX[i] - CX[i - 1])
            return CY[i - 1] + f * (CY[i] - CY[i - 1])


def bracket(mb):
    lo = max([x for x in CX if x <= mb] or [CX[0]])
    hi = min([x for x in CX if x >= mb] or [CX[-1]])
    return lo, hi


# ---------------------------------------------------------------- np2b bytes / flops
def parse_np2b():
    txt = open(NP2B).read()
    out = {}
    cur = None
    names = ["d1s", "d1f", "d16s", "d16f", "d32s", "d32f", "v1s", "v1f", "v16s", "v16f", "v32s", "v32f"]
    hdr = re.compile(r"^### (decode|verify) (\d+) (sliding|full) ")
    for line in txt.splitlines():
        if line.startswith("#") and not hdr.match(line):
            cur = None
        m = hdr.match(line)
        if m:
            cur = f"{m.group(1)[0]}{m.group(2)}{m.group(3)[0]}"
            out[cur] = []
            continue
        if cur and line.startswith("| ") and re.match(r"^\| \d+ \| ", line):
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) < 16:
                continue
            out[cur].append(dict(stage=c[1], incr=float(c[5]), dur=float(c[6]), gap=float(c[7]), mb=float(c[8]), gflop=float(c[10])))
    for s in out:
        seen_pr = 0
        for r in out[s]:
            st = r["stage"]
            if st == "pr":
                r["role"] = "pr" if seen_pr == 0 else "rt2"
                seen_pr += 1
            else:
                r["role"] = {"bnd1": "b1", "bnd2": "b2"}.get(st, st)
    return out


NP = parse_np2b()


# ---------------------------------------------------------------- judge
def judge_yours():
    runs = []
    for f in JUDGE:
        d = json.load(open(f))
        ys = []
        for b in d["benchmarks"]:
            ys.append((b.get("yours_ns") or b.get("candidate_ns") or None))
        runs.append(d)
    return runs


def judge_table():
    """judge 'yours' and 'sglang' us per shape from the .txt profiles (two board runs of cand_v2bw4)"""
    res = []
    for f in JUDGE:
        t = open(f.replace(".json", ".txt")).read().splitlines()
        rows = [l for l in t if l.startswith("batch=")][:12]
        yours, sg = [], []
        for l in rows:
            parts = l.split()
            # ... sglang yours speedup sol   (last 4 columns)
            sg.append(float(parts[-4])); yours.append(float(parts[-3]))
        res.append((sg, yours))
    return res


JT = judge_table()
JY = [statistics.mean(JT[k][1][i] for k in range(2)) for i in range(12)]    # mean 'yours' of the two board runs
JS = [statistics.mean(JT[k][0][i] for k in range(2)) for i in range(12)]


# ---------------------------------------------------------------- score model
def load_times(ts):
    return [W[a] * ts[a] + W[b] * ts[b] for _, a, b in LOADS]


def score_gain(save, base=None):
    """exact geomean gain (fraction) for per-shape savings `save` (us, len 12), base shape times in us"""
    base = base or JY
    L = load_times(base)
    dL = load_times(save)
    return math.exp(sum(math.log(l / (l - d)) for l, d in zip(L, dL)) / 6) - 1


# ---------------------------------------------------------------- per-shape rows
def rows_for(tag):
    tr = tp.load(tag)
    out = []
    for si in range(12):
        s = tr[si]
        nb = NP[SHAPES[si]]
        by_role = {r["role"]: r for r in nb}
        ks = []
        prev_end = 0.0
        for k in s["kernels"]:
            b = by_role.get(k["role"])
            mb = b["mb"] if b else 0.0
            gf = b["gflop"] if b else 0.0
            tc = t_curve(mb)
            tt = gf * 1000.0 / TENSOR_TFLOPS
            fl_c = max(tc, tt)
            fl_a = max(mb / ASYM_TBS, tt)
            incr = k["end"] - prev_end
            row = dict(k)
            row.update(mb=mb, gflop=gf, t_curve=tc, t_tensor=tt, floor_c=fl_c, floor_a=fl_a,
                       rate=(mb / tc if tc > 0 else 0.0), incr=incr, idle=k["dur"] - fl_c, X=incr - fl_c)
            ks.append(row)
            prev_end = k["end"]
        out.append(dict(idx=si, name=SHAPES[si], T=s["T"], span=s["span"], kernels=ks, span_all=s["span_all"]))
    return out


# ---------------------------------------------------------------- boundary prices
# np2b s3 ablation (MEASURED 0253): removing a glue kernel node entirely (work free), us per call
GLUE_REMOVAL = {  # role -> (T<=32 range, T=128/256 range)
    "b1": ((2.0, 3.7), (6.6, 12.2)),
    "route": ((3.4, 4.5), (5.3, 7.1)),
    "b2": ((3.6, 5.2), (5.3, 9.0)),
}
# class-mean np2b incr of the glue kernels at T<=32 (np2b s9, 8 shapes) -> residual left when the node is removed
def _np_mean_incr(role):
    v = [r["incr"] for s in SHAPES[:8] for r in NP[s] if r["role"] == role]
    return statistics.mean(v)


GLUE_RESID = {}
for role in ("b1", "route", "b2"):
    lo, hi = GLUE_REMOVAL[role][0]
    GLUE_RESID[role] = max(0.0, _np_mean_incr(role) - (lo + hi) / 2)

# handoff-type caps (us); evidence in the report, section 4
E_EDGE_PDL = 1.5     # one PDL kernel edge, T<=32.  np2b s3: an EMPTY (work-skipped) glue node still costs incr-skip ~2.6 us = two edges; D-MEGA lab 1.0 us/edge
E_EDGE_PLAIN = 1.0   # T>=128 (plain launches): MEASURED gap +0.3..+0.9 us per edge plus the consumer's first-bytes ramp
ATTN_HANDOFF_CAP = 1.0   # np2b s10: sliding attention incr vs the lone-kernel fit differ by 0.1-1.2 us
MOE_HANDOFF = 0.3        # D-RF-NP2RR-P4: MoE enters 0.29-0.35 us after the producer's last CTA


# np2b s3 ablations (MEASURED 0236/0251/0253): glue node WORK SKIPPED (launch + PDL wait stay) mid-range, us per call, by class
GLUE_SKIP = {"b1": (2.4, 8.3), "route": (2.9, 4.55), "b2": (2.95, 5.5)}          # (T<=32, T=128/256)
GLUE_REMOVED_MID = {"b1": (2.85, 9.4), "route": (3.95, 6.2), "b2": (4.4, 7.15)}


def boundary_rows(shape_rows):
    """per shape: list of boundaries (producer role -> consumer role).  Edge cost is attributed to the CONSUMER kernel, except that a glue
    node owns both of its edges: its price sits on the INPUT edge (prod|glue); the output edge (glue|next) carries V = 0.
    V   = tier-1 price: handoff-type cost removable at zero fused-work cost
    Pl  = (glue input edges only) launch+handoff part when the glue work chain stays (removed - work-skipped, class mid)
    rest= what is left of the consumer's excess over its lone-kernel floor: tier2 (attn chain / MoE structure) or tier3 (GEMM inefficiency),
          for glue nodes the edge that survives node removal ('resid')"""
    res = []
    for sr in shape_rows:
        T = sr["T"]
        ks = sr["kernels"]
        bl = []
        for i in range(1, len(ks)):
            p, c = ks[i - 1], ks[i]
            gap = c["start"] - p["end"]
            lead = c["start"] - p["start"]
            ov = max(0.0, -gap)
            role = c["role"]
            X = c["X"]
            Pl = None
            if role in ("b1", "route", "b2"):
                V = max(0.0, c["incr"] - GLUE_RESID[role]) if T <= 32 else c["incr"]
                rest = c["incr"] - V
                cls = "glue"
                j = 0 if T <= 32 else 1
                Pl = min(V, GLUE_REMOVED_MID[role][j] - GLUE_SKIP[role][j])
            else:
                if role == "attn":
                    V = min(max(X, 0.0), ATTN_HANDOFF_CAP); cls = "attn"
                elif role == "moe":
                    V = min(max(X, 0.0), MOE_HANDOFF); cls = "moe"
                else:   # o, pr, rt2, un
                    V = min(max(X, 0.0), E_EDGE_PDL if T <= 32 else E_EDGE_PLAIN); cls = "gemm"
                rest = max(X, 0.0) - V
                if p["role"] in ("b1", "route"):      # edge out of a glue node: priced inside the glue node
                    rest += V; V = 0.0
            bl.append(dict(prod=p["role"], cons=role, cls=cls, gap=gap, lead=lead, overlap=ov, prod_dur=p["dur"], cons_dur=c["dur"],
                           cons_incr=c["incr"], cons_floor=c["floor_c"], X=X, V=V, Pl=Pl, rest=rest))
        res.append(bl)
    return res


def main():
    out = {}
    for tag in ("stack8b", "v2bw4"):
        sr = rows_for(tag)
        br = boundary_rows(sr)
        out[tag] = dict(shapes=sr, boundaries=br)
    out["judge_yours"] = JY
    out["judge_sglang"] = JS
    out["glue_resid"] = GLUE_RESID
    json.dump(out, open(os.path.join(HERE, "idle_budget_data.json"), "w"), indent=1)
    # quick console summary
    for tag in ("stack8b", "v2bw4"):
        print("==", tag)
        for sr, br in zip(out[tag]["shapes"], out[tag]["boundaries"]):
            fc = sum(k["floor_c"] for k in sr["kernels"]); fa = sum(k["floor_a"] for k in sr["kernels"])
            idle = sum(k["idle"] for k in sr["kernels"]); gaps = sum(b["gap"] for b in br)
            H = sum(b["V"] for b in br); t2 = sum(b["rest"] for b in br)
            print(f"{sr['name']:5s} span {sr['span']:7.2f} judge {JY[sr['idx']]:7.2f} floorC {fc:7.2f} floorA {fa:7.2f} idle {idle:6.2f} gaps {gaps:+6.2f} "
                  f"check {fc+idle+gaps-sr['span']:+.2f} | H {H:5.2f} tier2 {t2:5.2f}")
    print("glue resid", GLUE_RESID)


if __name__ == "__main__":
    main()
