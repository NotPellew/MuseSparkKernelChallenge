#!/usr/bin/env python3
"""Recompute every number in GROKBOT_answer_2026-10-28.md from first principles (CPU only).

Run from the repo root:
    .venv/bin/python dev/research/verify_math_2026-10-28.py            # all sections
    .venv/bin/python dev/research/verify_math_2026-10-28.py --mc 400   # more Monte-Carlo seeds
    .venv/bin/python dev/research/verify_math_2026-10-28.py --no-okc   # skip the live leaderboard read

Sources: problems/*/reference.py (imported for the exact SOL formulas and the MoE generate_input),
okc profile JSONs under problems/*/rebase/profiles and dev/r13_hybrid/profiles (per-case
baseline_ns / median_ns / speed_of_light_ns and the kernel tables), and `okc leaderboard <b> --json`
(read-only). No GPU, no submit/check. Every ASSUMPTION is printed as such.
"""
import argparse, json, math, os, re, subprocess, sys
from collections import OrderedDict, defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = lambda *a: os.path.join(ROOT, *a)
HW = {"hbm_bytes_per_s": 4.8e12, "bf16_dense_flops_per_s": 989e12}  # TASK.md / okc SOL constants
SMS, CLK = 132, 1.98e9          # H200 SMs; judge clock (okc machine.gpu_before clocks.sm = 1980)
FP8_DENSE = 1979e12             # ASSUMPTION: H200 FP8 dense spec
MUFU_PER_CLK_SM = 16            # ASSUMPTION: CUDA guide cc9.0 throughput for exp2f (MUFU.EX2), fp32
LAT_DRAM_US = 0.7               # ASSUMPTION: loaded HBM round trip on H100/H200 (~0.6-0.8 us)
MB = 1e6

PROFILES = {
    "bf16":      "dev/r13_hybrid/profiles/cand_r13_hybrid_frozen.9217ec59230544c6.json",
    "bf16_chk":  "dev/r13_hybrid/profiles/cand_r13_hybrid_frozen.3e6185f471614511.json",
    "attn":      "problems/attention_decode/rebase/profiles/cand_vj_hard3.73302b07de254974.json",
    "attn_h4":   "problems/attention_decode/rebase/profiles/cand_vj_hard4.5d600ee2b2e44059.json",
    "moe_base":  "problems/moe_w4a16/rebase/profiles/cand_vj_base.8d31dd9e37164978.json",
    "moe_h3":    "problems/moe_w4a16/rebase/profiles/cand_vj_hard3.56a1e76b67d94cb3.json",
    "moe_h4":    "problems/moe_w4a16/rebase/profiles/cand_vj_hard4.1a097aaf87834835.json",
    "dec":       "problems/decode_layer/rebase/profiles/cand_vj_np2b.e617b3e2f320499e.json",
    "dec_chk":   "problems/decode_layer/rebase/profiles/cand_vj_np2b.11b90b2da50a42df.json",
    "pre_base":  "problems/prefill_layer/rebase/profiles/cand_vj_base.76bc6f9c3f55495d.json",
    "pre_h1":    "problems/prefill_layer/rebase/profiles/cand_vj_hard1.8ea3e7d8aeb143fb.json",
}
BOARDS = {"bf16": "muse_bf16_proj", "attn": "muse_attention_decode", "moe": "muse_moe_w4a16",
          "dec": "muse_decode_layer", "pre": "muse_prefill_layer"}

def H(t): print("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)
def chk(label, got, claim, tol=0.02, unit=""):
    """VERIFIED if |got-claim| <= tol*|claim|, else CORRECTED."""
    ok = abs(got - claim) <= tol * max(abs(claim), 1e-12)
    print(f"  [{'VERIFIED ' if ok else 'CORRECTED'}] {label}: report {claim:g}{unit} -> recomputed {got:.4g}{unit}")
    return ok

def ref(name):
    sys.path.insert(0, P("problems", name)); import importlib
    m = importlib.import_module("reference"); sys.path.pop(0); sys.modules.pop("reference", None); return m

# ---------------------------------------------------------------- okc data
def load(key):
    d = json.load(open(P(PROFILES[key])))
    recs = [r for r in d["benchmarks"]]
    prof = {}
    for p in d.get("profiles", []):
        rows = OrderedDict()
        for line in p["report"].splitlines():
            m = re.match(r"^(.*?)\s+([\d.]+) µs\s+[\d.]+%\s+(\d+)$", line)
            if m: rows[m.group(1).strip()] = rows.get(m.group(1).strip(), 0) + float(m.group(2))
            m2 = re.match(r"^(total|GPU busy.*?)\s+([\d.]+) µs$", line)
            if m2: rows["#" + m2.group(1).split()[0]] = float(m2.group(2))
        prof[p["index"]] = rows
    return d, recs, prof

def score(recs, t_ns=None):
    """okc score: per load L, ratio_L = sum_w baseline / sum_w yours; speedup = geomean_L ratio_L;
    score_us = geomean_L(sum_w baseline)/speedup /1e3 /sum... (checked against summary below)."""
    t_ns = t_ns or {}
    base, mine = defaultdict(float), defaultdict(float)
    for i, r in enumerate(recs):
        w, L = r["case"]["weight"], r["case"]["load"]
        base[L] += w * r["baseline_ns"]; mine[L] += w * t_ns.get(i, r["median_ns"])
    Ls = list(base)
    sp = math.exp(sum(math.log(base[L] / mine[L]) for L in Ls) / len(Ls))
    return sp, Ls, base, mine

def score_us(recs, t_ns=None, baseline_us=None):
    sp, *_ = score(recs, t_ns)
    return baseline_us / sp, sp

def ctx_str(c): return " ".join(f"{k}={v}" for k, v in c.items() if k not in ("seed", "repeats", "dist", "page"))

# ================================================================ 1. scoring formula
def sec_scoring(data):
    H("1. SCORING FORMULA  speedup = geomean_loads( sum_w SGLang / sum_w yours ); score_us = baseline_us / speedup")
    print("  per-case 'yours' = SGLang median / median paired ratio (median_ns in the JSON); fixed graph cost "
          "(~4 us) is subtracted from both sides by the judge (replay_overhead.overhead_ns = 2*one - two)")
    for k, (d, recs, _) in data.items():
        sp, *_ = score(recs)
        bu = d["summary"]["score_us"] * d["summary"]["speedup"]
        print(f"  {k:9s} summary speedup {d['summary']['speedup']:.5f}  recomputed {sp:.5f}  "
              f"score_us {d['summary']['score_us']:.1f}  (baseline_us = score*speedup = {bu:.1f})")
    d, recs, _ = data["dec"]
    ov = [r.get("replay_overhead", {}) for r in recs if "replay_overhead" in r]
    if ov:
        o = ov[0]; print(f"  fixed-cost check (decode d1 sliding): one {o['one_ns']:.0f} ns, two {o['two_ns']:.0f} ns, "
                         f"2*one-two = {2*o['one_ns']-o['two_ns']:.0f} = overhead_ns {o['overhead_ns']:.0f}")
        print(f"  overhead_ns over decode cases: " + ", ".join(f"{r['replay_overhead']['overhead_ns']/1e3:.2f}" for r in recs))
    print("  sensitivity: d ln(score) = -(1/n_loads) * sum_L (sum_c in L w_c dt_c) / (sum_c in L w_c t_c)")

# ================================================================ 2. MoE
def moe_mc(nseeds):
    import torch
    R = ref("moe_w4a16")
    out = {}
    for bs in (1, 8, 16, 32, 128, 256):
        ds, ls = [], []
        for s in range(nseeds):
            x = R.generate_input(bs, "ep8", 10_000 + s, device="cpu")
            ids = x["topk_ids"].long(); loc = ids[ids < 32]
            ds.append(int(torch.unique(loc).numel())); ls.append(int(loc.numel()))
        m = sum(ds) / len(ds); sd = (sum((v - m) ** 2 for v in ds) / (len(ds) - 1)) ** .5
        out[bs] = (m, sd / len(ds) ** .5, sum(ls) / len(ls))
    return out, R

def sec_moe(data, nmc):
    H("2. MoE W4A16  (reference.speed_of_light_ns; ROUTING_SHARE 0.75; BLOCK 16)")
    R = ref("moe_w4a16")
    per_expert = 3 * R.D_EXPERT * R.D_HIDDEN
    eb = per_expert * (0.5 + 1 / 16)
    chk("bytes per expert (w13+w2 int4 codes + E4M3 scales per 16)", eb / MB, 28.31, 0.001, " MB")
    ring = 4 * 36864
    chk("skinny ring OKC_NS 4 x UNIT_BYTES 36864 (=32768 codes + 4096 scales)", ring, 147456, 0)
    print(f"  per expert units: w13 {2*R.D_EXPERT*R.D_HIDDEN*0.5625/36864:.0f}, w2 {R.D_EXPERT*R.D_HIDDEN*0.5625/36864:.0f} (36,864 B each)")
    _, h3, _ = data["moe_h3"]; _, b0, _ = data["moe_base"]; _, h4, _ = data["moe_h4"]
    print("\n  SOL-implied judge router_distinct (exact inversion of the memory branch):")
    implied = {}
    for r in h3:
        bs = r["case"]["bs"]
        tot = r["speed_of_light_ns"] * 1e-9 * HW["hbm_bytes_per_s"]
        touched = (tot - bs * 4096 * 4) / eb
        implied[bs] = touched / 0.75
    mc = {}
    if nmc:
        mc, _ = moe_mc(nmc)
    claim = {1: 2.6, 8: 8.4, 16: 11.9, 32: 16.0, 128: 22.8, 256: 24.4}
    print(f"  {'bs':>4} {'implied':>8} {'MC mean+-se (CPU RNG, normal, busiest)':>40} {'MC local routes':>16}")
    for bs in (1, 8, 16, 32, 128, 256):
        m = mc.get(bs)
        print(f"  {bs:>4} {implied[bs]:8.3f} " + (f"{m[0]:>32.3f} +- {m[1]:.3f} {m[2]:16.1f}" if m else "   (MC skipped)"))
        chk(f"distinct bs{bs}", implied[bs], claim[bs], 0.02)
    print("  ASSUMPTION: the judge's router_distinct is a mean over CUDA-RNG seeds; CPU-RNG MC estimates the same expectation.")
    print("\n  per case (real bytes = implied distinct x 28.31 MB + bs*4096*4):")
    print(f"  {'case':10} {'bytes MB':>9} {'base us':>8} {'hard3':>8} {'hard4':>8} {'BW h3 TB/s':>10} {'@4.0 us':>8} {'@4.8':>7} {'gap h3-@4.0':>11}")
    byB = {r["case"]["bs"]: r for r in b0}; by4 = {r["case"]["bs"]: r for r in h4}
    for r in h3:
        bs = r["case"]["bs"]; byt = implied[bs] * eb + bs * 4096 * 4
        t3 = r["median_ns"] / 1e3
        print(f"  {r['case']['load']:10} {byt/MB:9.1f} {byB[bs]['median_ns']/1e3:8.2f} {t3:8.2f} {by4[bs]['median_ns']/1e3:8.2f} "
              f"{byt/(t3*1e-6)/1e12:10.2f} {byt/4.0e12*1e6:8.1f} {byt/4.8e12*1e6:7.1f} {t3-byt/4.0e12*1e6:11.1f}")
    # AI: FLOPs per byte per expert = 2*M*per_expert / eb
    print(f"\n  AI per expert with M rows = 2*M*{per_expert/1e6:.1f}M / {eb/MB:.2f} MB = {2*per_expert/eb:.3f}*M FLOP/B "
          f"(ridge {HW['bf16_dense_flops_per_s']/HW['hbm_bytes_per_s']:.0f}); M=8..20 -> {2*per_expert/eb*8:.0f}..{2*per_expert/eb*20:.0f}")
    lat = LAT_DRAM_US * 1e-6
    for bw in (4.0e12, 4.8e12):
        infl = bw * lat
        print(f"  Little's law @{bw/1e12:.1f} TB/s x {LAT_DRAM_US} us (ASSUMPTION) = {infl/MB:.2f} MB in flight = {infl/SMS/1e3:.1f} KB/SM; "
              f"ring 147.5 KB = {ring/(infl/SMS):.1f}x  (3 of 4 slots in flight: {3*36864/(infl/SMS):.1f}x)")
    print("\n  d1 unit quantization (integer experts k touched; 512 w13 + 256 w2 units per expert, 132 SMs):")
    for k in (1, 2, 3, 4):
        a, b = 512 * k, 256 * k
        wa = 1 - (a / SMS) / math.ceil(a / SMS); wb = 1 - (b / SMS) / math.ceil(b / SMS)
        print(f"    k={k}: phase A {a/SMS:.2f}/SM -> waste {wa*100:.1f}%, phase B {b/SMS:.2f}/SM -> waste {wb*100:.1f}%")
    print("    report used the non-integer mean 2.58 -> 10.05/5.02 per SM -> 9%/20%; with integer k the waste is <=3.3%/<=3.0%"
          " (k=2,3) unless units are assigned per expert rather than pooled")
    hb = {r["case"]["bs"]: r["median_ns"] / 1e3 for r in h3}
    print(f"\n  hard4 vs hard3 bs16: {hb[16]:.2f} -> {by4[16]['median_ns']/1e3:.2f} us ({(by4[16]['median_ns']/1e3/hb[16]-1)*100:+.1f}%); "
          f"report said 94.3 -> 105.8 (that 94.3 is base {byB[16]['median_ns']/1e3:.2f})")
    print(f"  fence cost hard3 vs base (base has no fence): " + ", ".join(
        f"bs{bs} {(hb[bs]/(byB[bs]['median_ns']/1e3)-1)*100:+.1f}%" for bs in hb))
    return implied, eb

# ================================================================ 3. attention
def sec_attn(data):
    H("3. ATTENTION DECODE  (KV = 2 kv-heads x 64 x (K+V) x 1 B FP8 = 256 B/token)")
    R = ref("attention_decode")
    kvb = 2 * 64 * 2 * 1
    chk("KV bytes/token", kvb, 256, 0)
    d, recs, prof = data["attn"]
    print(f"  {'case':38} {'w':>3} {'yours':>7} {'SOL':>6} {'real MB':>8} {'BW TB/s':>8} {'@4.0us':>7}")
    for r in recs:
        c = r["case"]; B = c["batch"]; q = c.get("q_len", 1)
        att = 2048 if c["layer"] == "sliding" else c["ctx"]   # mean length = ctx for 'agentic' (uniform +-7.5%)
        byt = B * att * kvb + B * q * (2 * 16 + 2 * 2) * 64 * 2 * 2
        t = r["median_ns"] / 1e3
        print(f"  {c['load']+' '+c['layer']:38} {c['weight']:>3} {t:7.2f} {r['speed_of_light_ns']/1e3:6.2f} {byt/MB:8.2f} "
              f"{byt/(t*1e-6)/1e12:8.2f} {byt/4e12*1e6:7.2f}")
    print("  report: full bs16 303 MB/3.45, bs32 606 MB/3.60 used the SOL's lower-bound share 0.925; real mean length is ctx")
    print("  (uniform ctx*(1+-0.075)), so 327.7/655.4 MB -> see BW column. sliding v1 reads 2048 tokens x 256 B = 0.52 MB, not ~4 MB.")
    # load sums of sliding share
    sp, Ls, base, mine = score(recs)
    for L in ("decode 1", "verify 1"):
        sl = sum(r["case"]["weight"] * r["median_ns"] for r in recs if r["case"]["load"] == L and r["case"]["layer"] == "sliding")
        print(f"  load {L}: sum_w yours = {mine[L]/1e3:.1f} us, sliding part {sl/1e3:.1f} ({sl/mine[L]*100:.0f}%)")
    return recs, d

# ================================================================ 4. decode layer
def sec_decode(data, eb):
    H("4. DECODE LAYER  (reference.speed_of_light_ns lines 681-697)")
    R = ref("decode_layer")
    dense_small = R.QKV_SIZE * R.HIDDEN + R.HIDDEN * R.Q_SIZE + R.D_EXPERT * R.HIDDEN + R.UNPOOL_SLICE * R.D_EXPERT
    dense_big = R.QKV_SIZE * R.HIDDEN + R.HIDDEN * R.Q_SIZE + R.D_EXPERT * R.HIDDEN + R.HIDDEN * R.D_EXPERT
    chk("dense params T<=8", dense_small / 1e6, 65.0, 0.002, " M")
    chk("dense BF16 bytes T<=8", 2 * dense_small / MB, 130.0, 0.002, " MB")
    chk("router hi+lo bytes 4*256*8192", 4 * 256 * 8192 / MB, 8.4, 0.01, " MB")
    d, recs, prof = data["dec"]
    print(f"\n  {'case':30} {'yours':>7} {'SOL':>6} {'distinct*':>9} {'real MB':>8} {'BW':>5} {'@4.0':>6} {'glue b1+b2+route':>16} {'moe':>6} {'attn':>6}")
    implied = {}
    for i, r in enumerate(recs):
        c = r["case"]; B = c["batch"]; q = c.get("q_len", 1); T = B * q
        dense = dense_small if T <= 8 else dense_big
        att = min(c["ctx"], 2048) if c["layer"] == "sliding" else c["ctx"]
        share = 0.925 if c.get("spread") == "agentic" else 1.0
        tot = r["speed_of_light_ns"] * 1e-9 * HW["hbm_bytes_per_s"]
        rest = 2 * dense + 4 * 256 * 8192 + B * att * share * 256 + T * 8192 * 12
        touched = (tot - rest) / eb
        floor_t = 1 if T < 16 else 2 if T < 128 else 6
        dist = touched / 0.75 if touched > floor_t + 1e-6 else float("nan")
        implied[(c["load"], c["layer"])] = dist
        real = 2 * dense + 4 * 256 * 8192 + (dist if dist == dist else touched) * eb + B * att * 256 + T * 8192 * 12
        t = r["median_ns"] / 1e3
        pr = prof.get(i, {})
        glue = sum(v for k, v in pr.items() if k in ("_boundary1", "_boundary2", "_route_split"))
        moe = sum(v for k, v in pr.items() if "moe_fused" in k); at = sum(v for k, v in pr.items() if "attn_kernel" in k)
        print(f"  {c['load']+' '+c['layer']:30} {t:7.2f} {r['speed_of_light_ns']/1e3:6.2f} {dist:9.2f} {real/MB:8.1f} "
              f"{real/(t*1e-6)/1e12:5.2f} {real/4e12*1e6:6.1f} {glue:16.1f} {moe:6.1f} {at:6.1f}")
    print("  * distinct = judge router_distinct implied by SOL (nan = SOL at the floor touched value)")
    print("  NOTE: profile rows are raw GPU kernel times incl. PDL waits; 'yours' is the judge's net median (fixed cost removed).")
    r0 = recs[0]; t0 = r0["median_ns"] / 1e3
    real0 = 2 * dense_small + 4 * 256 * 8192 + implied[("decode 1", "sliding")] * eb + 2048 * 256 + 8192 * 12
    chk("bs1 sliding real bytes", real0 / MB, 210, 0.01, " MB"); chk("bs1 sliding BW", real0 / (t0 * 1e-6) / 1e12, 2.72, 0.01, " TB/s")
    chk("bs1 sliding gap to 4.0 TB/s", t0 - real0 / 4e12 * 1e6, 24, 0.05, " us")
    names = [k for k in prof.get(0, {}) if not k.startswith("#")]
    print("  bs1 sliding kernels:", "; ".join(f"{k[:40]} {prof[0][k]:.1f}" for k in names))
    for i in (8, 10):
        if i in prof:
            print(f"  profile {i} ({recs[i]['case']['load']} {recs[i]['case']['layer']}):",
                  "; ".join(f"{k[:44]} {v:.1f}" for k, v in prof[i].items() if not k.startswith("#")))
    return recs, d

# ================================================================ 5. RMSNorm 4-sum identity
def sec_rms():
    H("5. RMSNorm 4-SUM IDENTITY vs _boundary1 (cand_vj_np2b.py:13174) and _gemm_o/_bnd1_apply (13010/13056)")
    import torch
    print("  algebra: s1 = al*s + be*a*r, r = rsqrt(mean a^2 + 1e-8)  =>  sum s1^2 = sum (al s)^2 + 2 r sum (al s)(be a) + r^2 sum (be a)^2")
    print("  so r1 = rsqrt((q1 + 2 r q2 + r^2 q3)/N + 1e-5) with q0=sum a^2 (gives r).  _bnd1_apply line: "
          "r1 = tl.rsqrt((s1q + 2.0 * r * s2q + r * r * s3q) / N + 1e-5)  -> SAME identity, ALREADY IMPLEMENTED (gluev2)")
    g = torch.Generator().manual_seed(0); N = 8192
    worst = 0.0
    for scale_s, scale_a in ((1, 1), (30, 0.05), (0.01, 50), (100, 1)):
        for T in (1, 8, 32):
            gw = torch.randn(N, generator=g) * 1.5
            beta = torch.sigmoid(gw / 0.3); alpha = torch.sqrt(torch.clamp(torch.sigmoid(-gw / 0.3) * (1 + beta), min=1e-3))
            s = torch.randn(T, N, generator=g) * scale_s; a = torch.randn(T, N, generator=g) * scale_a
            gn = torch.randn(N, generator=g) * 0.1
            def direct(dt):
                al, be, ss, aa = alpha.to(dt), beta.to(dt), s.to(dt), a.to(dt)
                n = aa * torch.rsqrt((aa * aa).mean(-1, keepdim=True) + 1e-8)
                s1 = al * ss + be * n
                return s1 * torch.rsqrt((s1 * s1).mean(-1, keepdim=True) + 1e-5) * (1 + gn.to(dt))
            def four(dt):
                al, be, ss, aa = alpha.to(dt), beta.to(dt), s.to(dt), a.to(dt)
                q0 = (aa * aa).sum(-1, keepdim=True); A = al * ss; Bv = be * aa
                q1 = (A * A).sum(-1, keepdim=True); q2 = (A * Bv).sum(-1, keepdim=True); q3 = (Bv * Bv).sum(-1, keepdim=True)
                r = torch.rsqrt(q0 / N + 1e-8); r1 = torch.rsqrt((q1 + 2 * r * q2 + r * r * q3) / N + 1e-5)
                return (A + Bv * r) * r1 * (1 + gn.to(dt))
            ref64 = direct(torch.float64)
            e_dir = ((direct(torch.float32).double() - ref64).abs().max() / ref64.abs().max()).item()
            e_4 = ((four(torch.float32).double() - ref64).abs().max() / ref64.abs().max()).item()
            e_44 = ((four(torch.float64) - ref64).abs().max() / ref64.abs().max()).item()
            worst = max(worst, e_4)
            print(f"  scale s {scale_s:>5} a {scale_a:>5} T {T:>2}: fp64 identity err {e_44:.1e}; fp32 direct {e_dir:.1e}; fp32 4-sum {e_4:.1e}")
    print(f"  worst fp32 4-sum rel err {worst:.1e} (BF16 output ulp ~3.9e-3) -> numerically safe; the q2 cross term can cancel "
          "only when al*s ~ -be*a*r channel-wise, which still sums to a non-negative total")
    print("  CAVEAT: the sums need the FULL a per element; with split-K partials (the _boundary1 path sums S partials) the epilogue "
          "cannot form sum a^2. _gemm_o is the no-split-K o GEMM (K=1024) for exactly that reason.")

# ================================================================ 6. bf16
def sec_bf16(data):
    H("6. BF16_PROJ  (bytes = n*k*2 + m*k*2 + m*n*2; flops = 2mnk; router = hi+lo 2x256x8192)")
    d, recs, _ = data["bf16"]
    shapes = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096), "router": (512, 8192)}
    xs, ys = [], []
    loads = defaultdict(lambda: [0.0, 0.0])
    for r in recs:
        c = r["case"]; n, k = shapes[c["layer"]]; m = c["m"]
        if c["layer"] == "unpooler" and m <= 8: n = 1024
        byt = n * k * 2 + m * k * 2 + m * n * 2; fl = 2 * m * n * k
        sol = max(byt / HW["hbm_bytes_per_s"], fl / HW["bf16_dense_flops_per_s"]) * 1e9
        t = r["median_ns"] / 1e3; raw = r.get("median_raw_ns", float("nan")) / 1e3
        loads[c["load"]][0] += t; loads[c["load"]][1] += r["speed_of_light_ns"] / 1e3
        if m == 1: xs.append(byt); ys.append(t)
        if c["layer"] in ("pooler", "router") or m == 256:
            print(f"  {c['layer']:9} m{m:<4} bytes {byt/MB:6.2f} MB  flops {fl/1e9:6.2f} G  AI {fl/byt:6.1f}  SOL {sol/1e3:6.2f} "
                  f"(okc {r['speed_of_light_ns']/1e3:.2f})  net {t:6.2f}  raw {raw:6.2f}  net BW {byt/(t*1e-6)/1e12:5.2f} TB/s  raw BW {byt/(raw*1e-6)/1e12:5.2f}")
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sl = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    print(f"  m1 LSQ fit over 5 layers: t = {my - sl*mx:.2f} us + bytes/{1/sl/1e6:.2f} TB/s  (report: 1.6 us + bytes/4.8)")
    for L, (t, s) in loads.items(): print(f"  load {L:10}: sum yours {t:6.1f} / sum SOL {s:6.1f}")
    print("  L2 is cold per replay (TASK.md); pooler m1 net < SOL is an artefact of subtracting the ~4 us fixed cost, part of which"
          " overlaps the kernel (raw BW column is < 4.8 TB/s).")

# ================================================================ 7. prefill
def sec_prefill(data, eb):
    H("7. PREFILL LAYER")
    R = ref("prefill_layer")
    db, rb, pb = data["pre_base"]; dh, rh, ph = data["pre_h1"]
    sp, Ls, base, mine = score(rh)
    ft = [r for r in rh if r["case"]["load"] == "first turn"]
    s32 = [r for r in ft if r["case"]["layer"] == "sliding" and r["case"]["ctx"] == 32768][0]
    chk("32K-sliding share of first-turn load (hard1 times)", s32["case"]["weight"] * s32["median_ns"] / mine["first turn"] * 100, 67.6, 0.02, "%")
    print(f"  {'case':32} {'w':>3} {'base':>9} {'hard1':>9} {'MoE base':>9} {'MoE h1':>8} {'dMoE':>6} {'d case':>7}")
    new = {}
    for i, (a, b) in enumerate(zip(rb, rh)):
        mb = sum(v for k, v in pb.get(i, {}).items() if "moe_fused" in k); mh = sum(v for k, v in ph.get(i, {}).items() if "moe_fused" in k)
        new[i] = b["median_ns"] - (mh - mb) * 1e3
        print(f"  {b['case']['load']+' '+b['case']['layer']+' '+str(b['case']['ctx']):32} {b['case']['weight']:>3} {a['median_ns']/1e3:9.1f} {b['median_ns']/1e3:9.1f} "
              f"{mb:9.1f} {mh:8.1f} {(mh/mb-1)*100:+5.0f}% {(b['median_ns']/a['median_ns']-1)*100:+6.1f}%")
    bu = dh["summary"]["score_us"] * dh["summary"]["speedup"]
    s_new, _ = score_us(rh, new, bu)
    print(f"  hard1 {dh['summary']['score_us']:.1f} us; hard1 with MoE kernel times swapped to base (serial-path assumption) -> {s_new:.1f}; "
          f"base actual {db['summary']['score_us']:.1f}")
    # SOL inversions
    print("\n  SOL inversion (compute branch gives router_load where compute-bound):")
    dense_big = R.QKV_SIZE * R.HIDDEN + R.HIDDEN * R.Q_SIZE + R.D_EXPERT * R.HIDDEN + R.HIDDEN * R.D_EXPERT
    per_expert = 3 * 4096 * 4096
    for i, r in enumerate(rh):
        c = r["case"]; B = c["batch"]; q = c["q_len"]; T = B * q
        att = min(c["ctx"], 2048) if c["layer"] == "sliding" else c["ctx"]
        kv = B * att
        fl_dense = 2.0 * T * (dense_big + 256 * 8192); fl_attn = 4.0 * kv * q * 1024
        byt_rest = 2 * dense_big + 4 * 256 * 8192 + kv * 256 + T * 8192 * 12
        sol = r["speed_of_light_ns"] * 1e-9
        t_mem_min = (byt_rest + 6 * eb) / HW["hbm_bytes_per_s"]; t_fl_min = (fl_dense + 2 * T * per_expert + fl_attn) / HW["bf16_dense_flops_per_s"]
        if abs(sol - t_fl_min) / sol < 1e-6 or sol * HW["bf16_dense_flops_per_s"] > fl_dense + 2 * T * per_expert + fl_attn + 1:
            routes = (sol * HW["bf16_dense_flops_per_s"] - fl_dense - fl_attn) / (2 * per_expert)
            mode = "compute"
        else:
            routes = float("nan"); mode = "memory"
        touched_mem = (sol * HW["hbm_bytes_per_s"] - byt_rest) / eb
        moe = sum(v for k, v in ph.get(i, {}).items() if "moe_fused" in k)
        nv = sum(v for k, v in ph.get(i, {}).items() if k.startswith("nvjet"))
        rl = routes / 0.75 if routes == routes else float("nan")
        print(f"  {c['load']+' '+c['layer']+' '+str(c['ctx']):32} SOL {sol*1e6:8.1f} us [{mode}]  "
              + (f"0.75*load={routes:8.0f} -> router_load {rl:8.0f}; MoE {2*rl*per_expert/1e12:5.2f} TFLOP in {moe:.0f} us = {2*rl*per_expert/(moe*1e-6)/1e12:4.0f} TFLOP/s"
                 if mode == "compute" else f"touched(mem)={touched_mem:5.1f} -> distinct {touched_mem/0.75:5.1f}")
              + f"; dense {fl_dense/1e12:.2f} TFLOP in nvjet {nv:.0f} us = {fl_dense/(nv*1e-6)/1e12 if nv else 0:4.0f} TFLOP/s")
    print("  NOTE: turn1 distinct>32 is impossible (32 local experts): the SOL there is capped by touched<=0.75*32=24 -> see value.")
    # boundaries
    bb = 16384 * 8192 * 12
    print(f"\n  boundary bytes at 16K tokens if s fp32 r+w + a,h bf16: {bb/1e9:.2f} GB -> {bb/4.8e12*1e6:.0f} us @4.8, {bb/3.6e12*1e6:.0f} @3.6")
    for k, v in ph.get(5, {}).items():
        if "boundary" in k: print(f"    {k[:60]} {v:.1f} us -> {bb/(v*1e-6)/1e12:.2f} TB/s if it moved {bb/1e9:.2f} GB")
    # exps, MUFU, tensor feed
    mufu = MUFU_PER_CLK_SM * SMS * CLK
    feed = FP8_DENSE / 256
    print(f"\n  MUFU ex2 rate = {MUFU_PER_CLK_SM} x {SMS} x {CLK/1e9:.2f} GHz = {mufu/1e12:.2f} T/s (ASSUMPTION fp32 MUFU.EX2 16/clk/SM)")
    print(f"  FP8 tensor feed per exp = {FP8_DENSE/1e12:.0f} T / (2*64 QK + 2*64 PV = 256 FLOP) = {feed/1e12:.2f} T exp/s -> ratio {feed/mufu:.2f}x")
    for (name, ctx, idx) in (("ctx0 full", 0, 4), ("32K full", 32768, 6), ("64K full", 65536, 7), ("32K sliding", 32768, 5)):
        q = 16384
        ex = 16 * (q * 2048 if "sliding" in name else (q * ctx + q * (q + 1) // 2))
        at = sum(v for k, v in ph.get(idx, {}).items() if "attn_fwd" in k)
        print(f"  {name:12} exps {ex/1e9:6.2f} G  MUFU floor {ex/mufu*1e6:7.0f} us  FP8 floor {ex*256/FP8_DENSE*1e6:6.0f} us  "
              f"attn_fwd {at:7.1f} us  MUFU util {ex/mufu*1e6/at*100 if at else 0:4.0f}%")
    print("  profile template attn_fwd_kernel<3, 0, ...> = <NWG=3, EXPMODE=0>: all exps on MUFU fp32 at the scored shapes;"
          " EXPMODE 16 (poly) and -1 (ex2.f16x2) variants exist in cand_vj_hard1.py but are not the launched ones.")
    return rh, dh

# ================================================================ 8. gains via the scoring formula
def sec_gains(data, moe_implied, eb):
    H("8. GAINS THROUGH THE REAL SCORING FORMULA (each row: modify per-case times, recompute score_us)")
    def run(key, f, label):
        d, recs, prof = data[key]; bu = d["summary"]["score_us"] * d["summary"]["speedup"]
        t = {}
        for i, r in enumerate(recs):
            v = f(i, r, prof.get(i, {}))
            if v is not None: t[i] = v * 1e3
        s, _ = score_us(recs, t, bu)
        print(f"  {label:78} {d['summary']['score_us']:10.1f} -> {s:10.1f}  ({(s/d['summary']['score_us']-1)*100:+5.1f}%)")
        return s
    # attention bs1/bs8 latency
    def att(targets):
        def f(i, r, p):
            c = r["case"]; key = (c["load"], c["layer"])
            return targets.get(key)
        return f
    run("attn", att({("decode 1", "sliding"): 3.0, ("verify 1", "sliding"): 3.5, ("decode 1", "full"): 7.0, ("verify 1", "full"): 9.0}),
        "attn: d1/v1 sliding 5.18/6.77->3.0/3.5, full 10.81/14.37->7.0/9.0 (latency targets, ASSUMED)")
    run("attn", att({("decode 1", "sliding"): 4.1, ("verify 1", "sliding"): 5.1, ("decode 1", "full"): 8.9, ("verify 1", "full"): 11.7}),
        "attn: half of that (5.18->4.1, 6.77->5.1, 10.81->8.9, 14.37->11.7)")
    def bw40(i, r, p):
        c = r["case"]
        if c["layer"] == "full" and c["batch"] > 1:
            byt = c["batch"] * c["ctx"] * 256 + c["batch"] * c.get("q_len", 1) * 36 * 256
            return min(r["median_ns"] / 1e3, byt / 4.0e12 * 1e6)
    run("attn", bw40, "attn: full bs16/32 (and v16/v32) at 4.0 TB/s of real bytes")
    # MoE
    def moe_bw(bw):
        def f(i, r, p):
            bs = r["case"]["bs"]; byt = moe_implied[bs] * eb + bs * 4096 * 4
            return min(r["median_ns"] / 1e3, byt / bw * 1e6)
        return f
    run("moe_h3", moe_bw(4.0e12), "MoE hard3: every case at 4.0 TB/s of real bytes")
    run("moe_h3", moe_bw(3.8e12), "MoE hard3: every case at 3.8 TB/s")
    run("moe_h3", lambda i, r, p: r["median_ns"] / 1e3 - 2.0 if r["case"]["bs"] == 1 else None, "MoE hard3: -2 us fixed cost at d1 only")
    # decode glue
    def dec_glue(dt, tmax=32):
        def f(i, r, p):
            c = r["case"]; T = c["batch"] * c.get("q_len", 1)
            return r["median_ns"] / 1e3 - dt if T <= tmax else None
        return f
    run("dec", dec_glue(4.0), "decode: -4 us per layer at T<=32 (glue fusion, low)")
    run("dec", dec_glue(8.0), "decode: -8 us per layer at T<=32 (glue fusion, high)")
    run("dec", lambda i, r, p: r["median_ns"] / 1e3 - 4.0 if (r["case"]["batch"] == 1 and r["case"]["layer"] == "sliding") else None,
        "decode: -4 us at bs1/bs8 sliding only (in-call L2 prefetch of pooler weights)")
    def dec_moe(bw):
        def f(i, r, p):
            moe = sum(v for k, v in p.items() if "moe_fused" in k)
            c = r["case"]; T = c["batch"] * c.get("q_len", 1)
            if T >= 128 and moe:
                return r["median_ns"] / 1e3 - moe * (1 - 3.5e12 / bw)
        return f
    run("dec", dec_moe(4.0e12), "decode: MoE kernel 3.5->4.0 TB/s at T>=128 (scale profile MoE row)")
    # prefill
    d, rh, ph = data["pre_h1"]; _, rb, pb = data["pre_base"]
    def fence(frac):
        def f(i, r, p):
            mb = sum(v for k, v in pb.get(i, {}).items() if "moe_fused" in k); mh = sum(v for k, v in p.items() if "moe_fused" in k)
            return r["median_ns"] / 1e3 - frac * (mh - mb)
        return f
    run("pre_h1", fence(1.0), "prefill hard1: recover 100% of the MoE fence delta (profile rows)")
    run("pre_h1", fence(0.5), "prefill hard1: recover 50%")
    def poly(frac):
        def f(i, r, p):
            at = sum(v for k, v in p.items() if "attn_fwd" in k)
            if r["case"]["layer"] == "full" or r["case"]["ctx"] == 32768:
                return r["median_ns"] / 1e3 - frac * at
        return f
    run("pre_h1", poly(0.15), "prefill: attn_fwd -15% on every 16K/full case (poly exp2 offload, ASSUMED)")
    run("pre_h1", poly(0.25), "prefill: attn_fwd -25%")
    def bnd(dt):
        def f(i, r, p):
            if r["case"]["q_len"] == 16384: return r["median_ns"] / 1e3 - dt
        return f
    run("pre_h1", bnd(400.0), "prefill: -400 us on each 16K case (boundary fusion into custom GEMM epilogues)")
    # bf16
    def bf_router(i, r, p):
        c = r["case"]
        if c["layer"] == "router": return min(r["median_ns"] / 1e3, 1.6 + r["speed_of_light_ns"] / 1e3)
    run("bf16", bf_router, "bf16: router at 1.6 us + SOL")
    def bf_big(i, r, p):
        c = r["case"]
        if c["m"] >= 128 and c["layer"] in ("pooler", "unpooler"): return min(r["median_ns"] / 1e3, 1.6 + r["speed_of_light_ns"] / 1e3)
    run("bf16", bf_big, "bf16: m128/256 pooler+unpooler at 1.6 us + SOL")
    def bf_all(i, r, p): return min(r["median_ns"] / 1e3, 1.6 + r["speed_of_light_ns"] / 1e3)
    run("bf16", bf_all, "bf16: every case at 1.6 us + SOL (upper bound of this model)")

# ================================================================ 9. leaderboards
def sec_boards(no_okc, scores):
    H("9. LEADERBOARD POSITION OF EACH CANDIDATE SCORE (live `okc leaderboard <board> --json`, read-only)")
    if no_okc: print("  skipped (--no-okc)"); return
    env = dict(os.environ); env["PATH"] = os.path.expanduser("~/.okc/bin") + ":" + env.get("PATH", "")
    for k, b in BOARDS.items():
        try:
            j = json.loads(subprocess.run(["okc", "leaderboard", b, "--json"], capture_output=True, text=True, env=env, timeout=60).stdout)
        except Exception as ex:  # noqa: BLE001
            print(f"  {b}: unavailable ({ex!r:.60})"); continue
        rows = j.get("rows", []); you = j.get("you", {})
        vals = sorted(r.get("value", 1e30) for r in rows if r.get("team") != you.get("team"))
        line = f"  {b:24} ranked {j.get('ranked')}  you #{you.get('rank')} {you.get('value', '?')}"
        for s in scores.get(k, []):
            line += f" | {s:.1f} -> ~#{1 + sum(v < s for v in vals)}"
        print(line + f"  (#1 {vals[0] if vals else '?'}; rows listed {len(rows)})")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mc", type=int, default=200); ap.add_argument("--no-okc", action="store_true")
    a = ap.parse_args()
    data = {k: load(k) for k in PROFILES}
    sec_scoring(data)
    implied, eb = sec_moe(data, a.mc)
    sec_attn(data)
    sec_decode(data, eb)
    sec_rms()
    sec_bf16(data)
    sec_prefill(data, eb)
    sec_gains(data, implied, eb)
    sec_boards(a.no_okc, {"moe": [data["moe_h3"][0]["summary"]["score_us"], data["moe_h4"][0]["summary"]["score_us"]],
                          "pre": [data["pre_h1"][0]["summary"]["score_us"], data["pre_base"][0]["summary"]["score_us"]],
                          "attn": [data["attn_h4"][0]["summary"]["score_us"]], "dec": [data["dec_chk"][0]["summary"]["score_us"]],
                          "bf16": [data["bf16_chk"][0]["summary"]["score_us"]]})

if __name__ == "__main__":
    main()
