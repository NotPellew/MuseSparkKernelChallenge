#!/usr/bin/env python3
"""gemm_enum.py - deterministic tiling search for out = x @ W.T on one H200 (CPU only, stdlib only).

Every number this script prints is MODELED unless a column says "measured". Measured values are read
from repo files (paths in SOURCES) and never changed. Hardware constants carry a source or "ASSUMED".

Usage:
  python3 dev/research/tools/gemm_enum.py                      # all problems -> CSV + summary
  python3 dev/research/tools/gemm_enum.py --one 128 4096 8192 bf16   # one shape, print top 10
"""
import argparse, csv, json, math, os, re, statistics, sys
from itertools import product

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

# ---------------------------------------------------------------- hardware (H200 SXM)
HW = dict(
    SMS=132,                 # NVIDIA H200/H100 SXM spec: 132 SMs
    SMEM_SM=228 * 1024,      # Hopper tuning guide: 228 KB smem per SM
    SMEM_CTA=227 * 1024,     # Hopper tuning guide: 227 KB max dynamic smem per block
    REGS_SM=65536,           # Hopper: 64K 32-bit registers per SM
    PEAK=989.4e12,           # H200 datasheet: dense BF16 989 TFLOPS (judge uses the same 989)
    EFF=0.75,                # ASSUMED (task brief): achievable fraction of peak tensor rate
    HBM=4.05e12,             # MEASURED in repo: our marginal HBM rate 4.05 TB/s (dev/research/GROKBOT_answer_2026-10-29n, 29f)
    L2=None,                 # ASSUMED / fitted: L2->SM aggregate bandwidth, set by calibrate() grid, sensitivity reported
    LAT=1.0e-6,              # ASSUMED: loaded DRAM latency ~1 us for Little's law (repo 29n uses the same ~1 us)
    FEED=32.0,               # ASSUMED: FLOP per smem byte an SM needs to keep wgmma fed (4096 FLOP/clk / 128 B/clk)
    FIX_SMALL=1.5e-6,        # task brief: fixed per-kernel cost (ramp, epilogue) for m < 128
    FIX_BIG=2.0e-6,          # task brief: fixed cost for m >= 128
    RED_GLOBAL=2.5e-6,       # MEASURED (h200/notes/bf16_r5_round5.md null-mode): global split-K adds +2.2..2.7 us
    RED_DSMEM=1.0e-6,        # ASSUMED: cluster DSMEM reduce; r5 measured C ~= P at S<=16, so sensitivity uses 2.5 us
    EPI_PERSIST=0.1e-6,      # ASSUMED: per extra tile round in a persistent grid
    EPI_OVERLAP=0.3e-6,      # ASSUMED: per extra wave a one-shot grid re-pays CTA launch + pipeline fill; persistent hides it
    ACC_MAX=168,             # ASSUMED: accumulator registers/thread that fit a 232-reg consumer (setmaxnreg)
)
L2_GRID = [6e12, 8e12, 10e12, 12e12, 15e12, 20e12, 30e12]
WBYTES = {"bf16": 2.0, "c12": 1.5, "w4a16": 0.5 + 1.0 / 16, "fp32hl": 4.0}  # bytes per weight value

# ---------------------------------------------------------------- one config
def evaluate(s, c, hw):
    """s: shape dict (m,n,k,wfmt,G,out_bytes). c: config dict. Returns metrics or None if infeasible."""
    m, n, k, G = s["m"], s["n"], s["k"], s.get("G", 1)
    wb = WBYTES[s["wfmt"]]
    flop_mult = 2 if s["wfmt"] == "fp32hl" else 1          # router: hi and lo bf16 GEMMs
    TM, TN, TK, ST, S = c["TM"], c["TN"], c["TK"], c["stages"], c["S"]
    ax, cl, red = c["axis"], c["cl"], c["red"]
    if k % S or (k // S) % TK:
        return None
    ksteps = (k // S) // TK
    if ST > ksteps + 1:
        return None
    mt, nt = math.ceil(m / TM), math.ceil(n / TN)
    if ax == "M" and (mt % cl or mt < cl):
        return None
    if ax == "N" and nt % cl:
        return None
    csize = cl * (S if red == "dsmem" else 1)
    if csize > 8:                                         # portable cluster limit
        return None
    tiles = mt * nt * G
    ctas = tiles * S
    # registers / threads
    nwg = 1 if TM <= 64 else (3 if TM == 192 else 2)
    acc = math.ceil(TM / nwg) * TN / 128
    if acc > hw["ACC_MAX"]:
        return None
    regs_cta = 128 * 40 + 128 * nwg * min(232, 8 * math.ceil((acc + 64) / 8))
    smem = ST * (TM * TK * 2 + TN * TK * wb) + 1024
    if red == "dsmem":
        smem = max(smem, TM * TN * 4 + 1024)             # partial tile lives in smem for the push
    if smem > hw["SMEM_CTA"]:
        return None
    occ = min(hw["SMEM_SM"] // (smem + 1024), hw["REGS_SM"] // regs_cta, 2)
    if occ < 1:
        return None
    slots = hw["SMS"] * occ
    # bytes
    W = n * k * wb * G
    X = m * k * 2 * G                                     # activations bf16, one copy per GEMM/expert
    O = m * n * s.get("out_bytes", 2) * G
    P = 2 * S * m * n * 4 * G if (S > 1 and red == "global") else 0.0
    hbm = W + X + O + P
    w_l2 = mt * W / (cl if ax == "M" else 1)
    x_l2 = nt * X / (cl if ax == "N" else 1)
    l2 = w_l2 + x_l2 + (P / 2)
    flops = 2.0 * (mt * TM) * (nt * TN) * k * G * flop_mult      # padded tiles do real MMA work
    useful = 2.0 * m * n * k * G * flop_mult
    inflight = max(1, ST - 1) * (TN * TK * wb + TM * TK * 2)
    feed = min(1.0, (TM * TN / (TM + TN)) / hw["FEED"])
    # waves: full waves + last wave, each CTA does 1/ctas of the work
    waves = math.ceil(ctas / slots)
    last = ctas - (waves - 1) * slots
    t_body, parts = 0.0, {"hbm": 0.0, "l2": 0.0, "comp": 0.0}
    for nw, cw in ((waves - 1, slots), (1, last)):
        if nw <= 0 or cw <= 0:
            continue
        f = nw * cw / ctas
        sms = min(hw["SMS"], math.ceil(cw / occ))
        bw = min(hw["HBM"], cw * inflight / hw["LAT"])
        th = f * hbm / bw
        tl = f * l2 / (hw["L2"] * sms / hw["SMS"])
        tc = f * flops / (hw["EFF"] * hw["PEAK"] * feed * sms / hw["SMS"])
        t_body += max(th, tl, tc)
        parts["hbm"] += th; parts["l2"] += tl; parts["comp"] += tc
    if c["persist"]:
        if waves == 1:
            return None                                   # identical to one-shot
        t_body += (waves - 1) * hw["EPI_PERSIST"]         # persistent: per-tile epilogue only partly hidden
    else:
        t_body += (waves - 1) * hw["EPI_OVERLAP"]          # one-shot: each extra wave re-pays launch + pipeline fill
    fixed = hw["FIX_BIG"] if m >= 128 else hw["FIX_SMALL"]
    t_red = 0.0 if S == 1 else (hw["RED_GLOBAL"] if red == "global" else hw["RED_DSMEM"]) * waves  # one reduce per tile round
    t = t_body + fixed + t_red
    bound = max(parts, key=parts.get)
    return dict(ctas=ctas, waves=waves, last_fill=round(last / slots, 3), occ=occ, smem_KB=round(smem / 1024, 1),
                acc_regs=int(acc), hbm_MB=hbm / 1e6, l2sm_MB=l2 / 1e6, partial_MB=P / 1e6,
                reread_risk=int(mt > 1 and not (ax == "M" and cl >= mt)),
                AI=useful / hbm, ridge=hw["PEAK"] / hw["HBM"], bound=bound,
                t_hbm=parts["hbm"] * 1e6, t_l2=parts["l2"] * 1e6, t_comp=parts["comp"] * 1e6,
                t_fixed=fixed * 1e6, t_red=t_red * 1e6, t_us=t * 1e6)


def configs(s):
    m = s["m"]
    TMs = [64, 128, 192, 256] + ([8, 16, 32] if m <= 32 else []) + ([16, 32] if 32 < m <= 64 else [])
    TMs = [t for t in TMs if t < 2 * max(m, 8) or t == 64]   # no tile over 2x the token count (pure padding)
    TNs = [32, 64, 96, 128, 192, 256] + ([16] if m <= 32 else [])
    Ss = [1, 2, 4] + ([8] if m <= 32 else [])
    for TM, TN, TK, ST, S in product(TMs, TNs, [64, 128], range(2, 9), Ss):
        reds = ["none"] if S == 1 else ["dsmem", "global"]
        for red, (ax, cl), persist in product(reds, [("-", 1), ("M", 2), ("M", 4), ("N", 2), ("N", 4)], [0, 1]):
            yield dict(TM=TM, TN=TN, TK=TK, stages=ST, S=S, red=red, axis=ax, cl=cl, persist=persist)


def cfg_str(c):
    r = f"{c['TM']}x{c['TN']}x{c['TK']} st{c['stages']}"
    if c["S"] > 1:
        r += f" splitK{c['S']}-{c['red']}"
    if c["cl"] > 1:
        r += f" cl{c['cl']}{c['axis']}"
    if c["persist"]:
        r += " persist"
    return r


def search(s, hw, top=None):
    out = []
    wf_list = s.get("wfmt_options", [s["wfmt"]])
    for wf in wf_list:
        ss = dict(s, wfmt=wf)
        for c in configs(ss):
            r = evaluate(ss, c, hw)
            if r:
                out.append((r["t_us"], wf, c, r))
    out.sort(key=lambda z: (round(z[0], 2), z[2]["S"], z[2]["cl"], z[2]["persist"], z[2]["stages"], z[2]["TK"]))
    return out if top is None else out[:top]


def distinct(allc, n=3):
    """Top n with distinct structure (wfmt, tile, split, reduce, cluster); the cheapest stage count represents each."""
    seen, out = set(), []
    for z in allc:
        c = z[2]
        key = (z[1], c["TM"], c["TN"], c["S"], c["red"])
        if key in seen:
            continue
        seen.add(key); out.append(z)
        if len(out) == n:
            break
    return out

# ---------------------------------------------------------------- cuBLAS kernel names -> config
NVJET = re.compile(r"nvjet_sm90_t\w\w_(\d+)x(\d+)_(\d+)x(\d+)_(\d)x(\d)_([hv])_bz_((?:splitK_)?)(?:coop[AB]_)?([NT])([NT])([NT])")

def parse_nvjet(name, split_assumed=2):
    """First layout letter N -> first tile dim on m (tokens); T -> first tile dim on n (W rows).
    cluster AxB is (along first dim) x (along second dim). Split factor is not in the name: ASSUMED 2, global."""
    g = NVJET.search(name)
    if not g:
        return None
    a, b, tk, st, c1, c2, _, sk, l1 = g.groups()[:9]
    a, b, c1, c2 = int(a), int(b), int(c1), int(c2)
    if l1 == "N":
        TM, TN, cm, cn = a, b, c1, c2
    else:
        TM, TN, cm, cn = b, a, c2, c1
    ax, cl = ("M", cm) if cm > 1 else (("N", cn) if cn > 1 else ("-", 1))
    S = split_assumed if sk else 1
    return dict(TM=TM, TN=TN, TK=int(tk), stages=int(st), S=S, red="global" if S > 1 else "none",
                axis=ax, cl=cl, persist=0)

# ---------------------------------------------------------------- problem shapes and measured data
def bf16_shapes():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "dev/research/bf16_desk_check.csv"))))
    out = []
    for r in rows:
        m, n, k = int(r["m"]), int(r["n"]), int(r["k"])
        fmt = r["current_weight_format(inferred)"]
        wf = "fp32hl" if r["layer"] == "router" else ("c12" if fmt.startswith("c12") else "bf16")
        opts = [wf] if wf == "fp32hl" else (["bf16", "c12"] if m <= 64 else ["bf16"])
        out.append(dict(problem="bf16_proj", load=r["load"], layer=r["layer"], m=m, n=n, k=k, wfmt=wf,
                        wfmt_options=opts, G=1, out_bytes=2, weight=62,
                        measured_us=float(r["ours_us_mean2(measured)"]),
                        sglang_us=float(r["sglang_us_mean2(measured)"]),
                        kernel=r["judge_kernel_9217ec59"]))
    return out

# decode_layer: dense GEMMs are the same shapes as bf16_proj. Per-GEMM times at T<=32 live inside lsk (aggregate),
# so the bf16_proj measurement of the same shape is used as a PROXY. At T=128/256 the judge profile shows nvjet rows
# (problems/decode_layer/profiles/cand_o12b_frozen.b1f590ec3a284e0d.txt); the row -> GEMM mapping is INFERRED.
DECODE_LOADS = {  # load: (T, sliding_us, full_us) from cand_o12b_frozen.b1f590ec3a284e0d (measured judge)
    "decode 1": (1, 84.39, 96.29), "decode 16": (16, 145.67, 235.04), "decode 32": (32, 179.47, 345.64),
    "verify 1": (8, 128.82, 132.91), "verify 16": (128, 314.21, 414.26), "verify 32": (256, 386.44, 548.76)}
DECODE_NVJET = {  # (load, layer): (kernel, measured_us incl. PDL waits, mapping note)
    ("verify 16", "pooler+router"): ("nvjet_sm90_tst_128x64_64x8_1x2_h_bz_splitK_NNT", 22.1 + 3.15, "inferred; + half of splitKreduce 6.3/2 calls"),
    ("verify 16", "unpooler"): ("nvjet_sm90_tst_128x64_64x8_1x2_h_bz_NNT", 21.9, "inferred (same kernel as bf16_proj v16 unpooler)"),
    ("verify 16", "qkv_gate"): ("nvjet_sm90_tst_96x64_64x10_4x2_h_bz_splitK_TNN", 15.4 + 3.15, "inferred; + half of splitKreduce"),
    ("verify 16", "o"): ("nvjet_sm90_tst_128x64_64x8_1x2_h_bz_TNT", 7.8, "inferred"),
    ("verify 32", "pooler+router"): ("nvjet_sm90_tst_80x128_64x8_4x2_h_bz_TNN", 31.7, "inferred"),
    ("verify 32", "qkv_gate"): ("nvjet_sm90_tst_96x64_64x10_2x4_h_bz_TNN", 22.6, "inferred"),
    ("verify 32", "unpooler"): ("nvjet_sm90_tst_128x128_64x6_2x1_v_bz_TNT", None, "inferred; 34.9 us over 2 calls shared with o"),
    ("verify 32", "o"): ("nvjet_sm90_tst_128x128_64x6_2x1_v_bz_TNT", None, "inferred; 34.9 us over 2 calls shared with unpooler"),
}

def decode_shapes(bf16):
    proxy = {(r["load"], r["layer"]): r["measured_us"] for r in bf16}
    out = []
    for load, (T, ts, tf) in DECODE_LOADS.items():
        small = T <= 32
        wf = "c12" if small else "bf16"   # Wqkv 12-bit at T<=32 per dev/research/kernel_map_2026-10-29.md; others INFERRED same
        layers = [("qkv_gate", 2304, 8192), ("o", 8192, 1024),
                  ("unpooler", 1024 if T <= 8 else 8192, 4096)]
        layers += [("pooler", 4096, 8192), ("router", 256, 8192)] if small else [("pooler+router", 4608, 8192)]
        for layer, n, k in layers:
            d = dict(problem="decode_layer", load=load, layer=layer, m=T, n=n, k=k,
                     wfmt="fp32hl" if layer == "router" else wf,
                     wfmt_options=["fp32hl"] if layer == "router" else ([wf] if not small else ["c12", "bf16"]),
                     G=1, out_bytes=4 if layer in ("o", "unpooler") else 2, weight=62,
                     L_load=46 * ts + 16 * tf, n_loads=6)
            nv = DECODE_NVJET.get((load, layer))
            if nv:
                d["kernel"], d["measured_us"], d["note"] = nv[0], nv[1], nv[2]
            elif (load, layer) in proxy:
                d["measured_us"], d["kernel"], d["note"] = proxy[(load, layer)], "lsk/sk2 (aggregate)", "PROXY: bf16_proj time of the same shape"
            out.append(d)
    return out

PREFILL_LOADS = {  # load: (T, [(weight, ours_us)]) from problems/prefill_layer/profiles/cand_r8_lab4.a6f249477a20417f.txt
    "turn 1": (753, [(46, 882.35), (16, 1291.34)]),
    "turn 4": (3012, [(46, 2427.21), (16, 3933.78)]),
    "first turn": (16384, [(16, 10315.29), (138, 10166.10), (16, 14075.33), (16, 17166.95)])}
PREFILL_NVJET_VISIBLE = {"turn 1": 153.8 + 39.1 + 13.0, "turn 4": (320.7 + 253.2 + 149.8 + 37.4),
                         "first turn": 2506.9 + 1372.9 + 287.6}   # first shape of each load; only top-12 rows visible

def prefill_shapes():
    out = []
    for load, (T, ws) in PREFILL_LOADS.items():
        L = sum(w * t for w, t in ws)
        for layer, n, k, wf in [("qkv_gate", 2304, 8192, "bf16"), ("o", 8192, 1024, "bf16"), ("pooler", 4096, 8192, "bf16"),
                                ("router", 256, 8192, "fp32hl"), ("unpooler", 8192, 4096, "bf16")]:
            out.append(dict(problem="prefill_layer", load=load, layer=layer, m=T, n=n, k=k, wfmt=wf, wfmt_options=[wf],
                            G=1, out_bytes=2, weight=sum(w for w, _ in ws), L_load=L, n_loads=3,
                            note="per-GEMM time not determined (nvjet row mapping unknown)"))
    return out

MOE = {  # bs: (distinct local experts, judge mean; ours_us c1b-era measured total) dev/research/GROKBOT_answer_2026-10-29n
    1: (2.56, 25.6), 16: (12.05, 99.8), 32: (16.17, 125.5), 8: (8.54, 68.4), 128: (22.58, 182.6), 256: (24.79, 222.5)}

def moe_shapes():
    out = []
    for bs, (E, ours) in MOE.items():
        Gi = math.ceil(E)
        me = max(1, math.ceil(bs / E))   # ASSUMED: ~bs local routes (8 of 256 experts x bs tokens / 8 GPUs), spread evenly
        for layer, n, k in [("w13", 8192, 4096), ("w2", 4096, 4096)]:
            out.append(dict(problem="moe_w4a16", load=f"bs{bs}", layer=layer, m=me, n=n, k=k, wfmt="w4a16",
                            wfmt_options=["w4a16"], G=Gi, out_bytes=2, weight=60, moe_total_us=ours, E=E,
                            note=f"REFERENCE ONLY (frozen). G=ceil({E})={Gi} experts, m/expert={me} ASSUMED"))
    return out

# ---------------------------------------------------------------- already-tried notes
def tried(s, best_wf, c):
    p, m, layer = s["problem"], s["m"], s["layer"]
    notes = []
    if p == "moe_w4a16":
        return "MoE frozen; reference only"
    if best_wf == "c12" and m >= 64:
        notes.append("12-bit tensor GEMM at m>=64 tried: zg (dev/r10) 1.6-1.7x slower than cuBLAS (lee leads mailbox)")
    if m >= 128 and c["S"] > 1:
        notes.append("custom wgmma split-K tried: r5 'wg' S2..S16 (global P and cluster C) lost 0.7-2.5 us (h200/notes/bf16_r5_round5.md)")
        if layer in ("pooler", "qkv_gate") and m == 128:
            notes.append("cuBLASLt split-K4 algo tried: -0.45 us in-run (dev/r10/NOTES.md LT lab)")
    if m >= 128 and c["S"] == 1 and c["cl"] == 1:
        notes.append("plain tile without cluster: close to cuBLAS heuristic space (r10 LT sweep: ties)")
    if m <= 32 and layer == "qkv_gate":
        notes.append("more CTAs/stream-K for qkv T<=32 closed by measurement (QUESTIONS_FOR_YANNIC.md:102, 0395/0414)")
    if m <= 8 and layer == "unpooler":
        notes.append("BN64/S8 -> 128 CTAs planned as W1-unpool (dev/tough/PLAN.md:61)")
    if c["S"] > 1 and c["red"] == "global":
        notes.append("global split-K tail 8-9.5 us seen (lee leads); r5 null-mode +2.2..2.7 us")
    return "; ".join(notes) if notes else "no record found"

# ---------------------------------------------------------------- calibration
def calib_points(bf16, dec):
    pts = []
    for r in bf16:  # tier A: cuBLAS tile known from the judge kernel name, exact shape
        c = parse_nvjet(r["kernel"])
        if c:
            pts.append(dict(tier="A cuBLAS bf16_proj", shape=f"{r['load']} {r['layer']}", s=r, c=c, meas=r["measured_us"]))
    for r in dec:   # tier B: decode_layer nvjet rows, mapping inferred, PDL waits included
        if r.get("kernel", "").startswith("nvjet") and r.get("measured_us"):
            c = parse_nvjet(r["kernel"])
            if c:
                pts.append(dict(tier="B decode_layer nvjet (inferred map, PDL)", shape=f"{r['load']} {r['layer']}", s=r, c=c, meas=r["measured_us"]))
    ours = {  # tier C: our kernels, config GUESSED from template parameters
        ("verify 16", "o"): dict(TM=128, TN=128, TK=64, stages=4, S=1, red="none", axis="-", cl=1, persist=0),
        ("verify 32", "o"): dict(TM=256, TN=64, TK=64, stages=5, S=1, red="none", axis="-", cl=1, persist=0),
        ("decode 32", "unpooler"): dict(TM=32, TN=64, TK=64, stages=4, S=2, red="dsmem", axis="-", cl=1, persist=0)}
    for r in bf16:
        c = ours.get((r["load"], r["layer"]))
        if c:
            # m32w_gemm's 15.62 us is below the bf16 HBM floor (67.1 MB / 4.05 TB/s = 16.6 us) -> 12-bit (INFERRED)
            wf = "c12" if r["layer"] == "unpooler" else "bf16"
            pts.append(dict(tier="C ours (config guessed from template)", shape=f"{r['load']} {r['layer']}",
                            s=dict(r, wfmt=wf), c=c, meas=r["measured_us"]))
    return pts

def run_calib(pts, hw):
    res = []
    for p in pts:
        e = evaluate(p["s"], p["c"], hw)
        res.append(dict(p, model=e["t_us"] if e else None, bound=e["bound"] if e else "infeasible"))
    return res

def med_abs(res, tier=None):
    v = [abs(r["model"] - r["meas"]) for r in res if r["model"] and (tier is None or r["tier"].startswith(tier))]
    return statistics.median(v) if v else None

# ---------------------------------------------------------------- main
def dln(L, n_loads, dT_load):
    if dT_load <= 0 or L is None:
        return 0.0
    return math.log(L / (L - dT_load)) / n_loads

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", nargs=4, metavar=("M", "N", "K", "WFMT"))
    ap.add_argument("--l2", type=float, default=None, help="L2->SM TB/s (default: calibration fit)")
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(ROOT, "dev/research/gemm_enum_results.csv"))
    a = ap.parse_args()
    hw = dict(HW)
    bf16, dec, pre, moe = bf16_shapes(), decode_shapes(bf16_shapes()), prefill_shapes(), moe_shapes()
    for r in bf16:  # bf16_proj load sums (all layers weight 62 -> L = 62 * sum of times)
        r["L_load"] = 62 * sum(x["measured_us"] for x in bf16 if x["load"] == r["load"])
        r["n_loads"] = 6
    pts = calib_points(bf16, dec)
    # L2 bandwidth: fit on tier A, report sensitivity
    sens = []
    for bw in L2_GRID:
        hw["L2"] = bw
        res = run_calib(pts, hw)
        sens.append((bw, med_abs(res, "A"), med_abs(res)))
    best_bw = min(sens, key=lambda z: (z[1], -z[0]))[0]
    hw["L2"] = a.l2 * 1e12 if a.l2 else best_bw
    if a.one:
        s = dict(m=int(a.one[0]), n=int(a.one[1]), k=int(a.one[2]), wfmt=a.one[3], G=1, out_bytes=2)
        for t, wf, c, r in distinct(search(s, hw), 10):
            print(f"{t:8.2f} us  {wf:6s} {cfg_str(c):40s} ctas={r['ctas']} waves={r['waves']} bound={r['bound']}")
        return
    calib = run_calib(pts, hw)
    rows, summary = [], []
    for s in bf16 + dec + pre + moe:
        allc = search(s, hw)
        best = distinct(allc, 3)
        kn = s.get("kernel", "")
        cur = parse_nvjet(kn) if (kn.startswith("nvjet") and "splitK" not in kn) else None  # split factor unknown -> no like-for-like
        cur_model = evaluate(dict(s, wfmt="bf16"), cur, hw)["t_us"] if cur and evaluate(dict(s, wfmt="bf16"), cur, hw) else None
        meas = s.get("measured_us")
        ent = dict(problem=s["problem"], load=s["load"], layer=s["layer"], m=s["m"], n=s["n"], k=s["k"],
                   measured_us=meas, kernel=s.get("kernel", ""), current_cfg=cfg_str(cur) if cur else "",
                   current_model_us=cur_model, n_feasible=len(allc), note=s.get("note", ""), top=[])
        # sensitivity: DSMEM reduce as slow as global (r5 measured C ~= P at S<=16)
        pess = search(s, dict(hw, RED_DSMEM=hw["RED_GLOBAL"]))
        ent["best_us_dsmem_eq_global"] = pess[0][0] if pess else None
        ent["best_cfg_dsmem_eq_global"] = (pess[0][1] + " " + cfg_str(pess[0][2])) if pess else ""
        for rank, (t, wf, c, r) in enumerate(best, 1):
            gain_meas = (meas - t) if meas else None
            gain_like = (cur_model - t) if cur_model else None
            dT = gain_like if gain_like is not None else gain_meas
            w = s.get("weight", 62)
            g = dln(s.get("L_load"), s.get("n_loads", 1), w * dT) if (dT and s["problem"] != "moe_w4a16") else 0.0
            ent["top"].append(dict(rank=rank, wfmt=wf, cfg=cfg_str(c), t_us=t, bound=r["bound"], ctas=r["ctas"],
                                   waves=r["waves"], gain_vs_measured_us=gain_meas, gain_vs_model_current_us=gain_like,
                                   dln_score=g, tried=tried(s, wf, c), **{k2: r[k2] for k2 in ("hbm_MB", "l2sm_MB", "last_fill", "smem_KB", "occ", "acc_regs", "reread_risk")}))
        summary.append(ent)
        for rank, (t, wf, c, r) in enumerate(allc[:a.top], 1):
            rows.append(dict(problem=s["problem"], load=s["load"], layer=s["layer"], m=s["m"], n=s["n"], k=s["k"], G=s.get("G", 1),
                             wfmt=wf, rank=rank, config=cfg_str(c), **c, **{k2: (round(v, 3) if isinstance(v, float) else v) for k2, v in r.items()},
                             measured_us=meas if meas else "", measured_kernel=s.get("kernel", ""),
                             label="MODELED (t_us); measured_us is MEASURED"))
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    side = dict(hw={k: v for k, v in hw.items()}, l2_sensitivity=[dict(L2_TBs=b / 1e12, medabs_A=x, medabs_all=y) for b, x, y in sens],
                calibration=[dict(tier=r["tier"], shape=r["shape"], cfg=cfg_str(r["c"]), measured_us=r["meas"], model_us=r["model"],
                                  resid_us=(r["model"] - r["meas"]) if r["model"] else None, bound=r["bound"]) for r in calib],
                medabs={"A": med_abs(calib, "A"), "B": med_abs(calib, "B"), "C": med_abs(calib, "C"), "all": med_abs(calib)},
                shapes=summary,
                prefill_visible_nvjet_us=PREFILL_NVJET_VISIBLE)
    # Yannic's Q1.4 worked example: verify-16 pooler, current cuBLAS tile vs candidates, at two L2 assumptions
    poo = next(x for x in bf16 if x["load"] == "verify 16" and x["layer"] == "pooler")
    unp = next(x for x in bf16 if x["load"] == "verify 16" and x["layer"] == "unpooler")
    qkv = next(x for x in bf16 if x["load"] == "verify 32" and x["layer"] == "qkv_gate")
    base = dict(TK=64, persist=0)
    q14 = []
    for l2 in (11e12, hw["L2"]):
        h2 = dict(hw, L2=l2)
        for nm, sh, c in [("pooler now 64x64 cl2 (W not shared)", poo, dict(base, TM=64, TN=64, stages=13, S=1, red="none", axis="N", cl=2)),
                          ("pooler 64x64 cl2 along M (W multicast)", poo, dict(base, TM=64, TN=64, stages=13, S=1, red="none", axis="M", cl=2)),
                          ("pooler 128x64 no split (64 CTAs)", poo, dict(base, TM=128, TN=64, stages=8, S=1, red="none", axis="-", cl=1)),
                          ("pooler 128x64 split-K2 DSMEM (128 CTAs)", poo, dict(base, TM=128, TN=64, stages=8, S=2, red="dsmem", axis="-", cl=1)),
                          ("unpooler now 128x64 cl2", unp, dict(base, TM=128, TN=64, stages=8, S=1, red="none", axis="N", cl=2)),
                          ("qkv v32 now 64x72 (check)", qkv, dict(base, TM=64, TN=72, stages=12, S=1, red="none", axis="-", cl=1))]:
            e = evaluate(dict(sh, wfmt="bf16"), c, h2)
            q14.append(dict(L2_TBs=l2 / 1e12, case=nm, measured_us=sh["measured_us"], model_us=e["t_us"], l2sm_MB=e["l2sm_MB"],
                            hbm_MB=e["hbm_MB"], ctas=e["ctas"], bound=e["bound"]))
    side["q14"] = q14
    side["q14_dsmem_2p5us"] = evaluate(dict(poo, wfmt="bf16"), dict(base, TM=128, TN=64, stages=8, S=2, red="dsmem", axis="-", cl=1),
                                       dict(hw, RED_DSMEM=2.5e-6))["t_us"]
    # opportunity list (bf16_proj and decode_layer only; prefill has no per-GEMM measurement, MoE frozen)
    opp = []
    for e in summary:
        if e["problem"] in ("bf16_proj", "decode_layer") and e["top"]:
            t = e["top"][0]
            if t["dln_score"] > 0:
                opp.append(dict(problem=e["problem"], load=e["load"], layer=e["layer"], m=e["m"], measured_us=e["measured_us"],
                                kernel=e["kernel"], best=t["wfmt"] + " " + t["cfg"], model_us=t["t_us"], bound=t["bound"], ctas=t["ctas"],
                                gain_us=t["gain_vs_model_current_us"] if t["gain_vs_model_current_us"] is not None else t["gain_vs_measured_us"],
                                basis="model-vs-model (current cfg known)" if t["gain_vs_model_current_us"] is not None else "measured-vs-model",
                                score_pct=100 * (math.exp(t["dln_score"]) - 1), tried=t["tried"], note=e["note"]))
    opp.sort(key=lambda z: -z["score_pct"])
    side["opportunities"] = opp
    json.dump(side, open(os.path.join(ROOT, "dev/research/gemm_enum_summary.json"), "w"), indent=1, default=str)
    print(f"L2 fit {hw['L2']/1e12:.0f} TB/s; median |resid| A {side['medabs']['A']:.2f} B {side['medabs']['B']} C {side['medabs']['C']} all {side['medabs']['all']:.2f} us")
    print(f"rows {len(rows)} -> {a.out}")

if __name__ == "__main__":
    main()
