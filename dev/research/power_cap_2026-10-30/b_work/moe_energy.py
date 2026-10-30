"""Energy per MoE call on this PC's RTX 5070 Ti (sm_120): DIRECTION ONLY, not H200 numbers.

Arms (per shape, judge seed, the build c1b's kernel_fn picks, localized as the feed probe does: 1-slot ring, FAST1 1, FT_T 16):
  c1b     unitready/cand_push_c1b.py (md5 832a2eae), okc_run of its own module (the unmodified control)
  bw0     b_work copy c1b_bw.py, OKC_BWAIT=0 (same code as c1b, another module: the A/A of c1b)
  bw1     OKC_BWAIT=1: mbar_wait = try_wait + __nanosleep 16..100 ns exponential
  bw2     OKC_BWAIT=2: mbar_wait = try_wait with suspendTimeHint 0x989680
  nomath  feed probe V2 (fp_c1b.py -DOKC_FPNOMATH=1): every load / flag / barrier / ring, no dequant + MMA
  stream  feed probe V3 (fp_stream.py): exactly c1b's traced weight units in c1b's per-CTA order, no routing / flags / barrier
  stock   stockref.StockLike (Triton gptq_awq int4 MoE GEMMs at the same bytes, SGLang structure; tuned per M)
Method: each arm is a CUDA graph of NI back-to-back calls (no L2 flush: the weights per call exceed L2); per sample the graph
is replayed for >= SEC s; REP rounds, arm order rotated per round, an idle window of SEC s (GPU idle) before each round;
NVML energy counter interpolated over the exact window; J/call = (E - P_idle_median * t) / calls. Alongside: power, SM clock,
temperature, clocks_event_reasons (SW power cap 0x4 etc.). A cold-L2 CUDA-event pass (flush before each call) gives us/call.
Outputs: bw0/bw1/bw2 vs c1b bitwise (c1b vs itself too: its float-atomic order), c1b vs the reference check.
"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
FP = os.path.join(ROOT, "dev", "probes", "feed_probe_2026-10-29")
if "--local" not in sys.argv:
    sys.argv.append("--local")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/okc_b_energy_ext")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
BUILD_ONLY = "--build" in sys.argv
if BUILD_ONLY:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, FP)
sys.path.insert(0, HERE)
import fp_common as C  # noqa: E402  (local nvcc slot env, judge seeds, localized loader)
import torch  # noqa: E402

if BUILD_ONLY:
    torch.cuda.get_device_capability = lambda *a, **k: (12, 0)
import fp_stream  # noqa: E402
import nvml_energy as NV  # noqa: E402

BW = os.path.join(HERE, "c1b_bw.py")
SEC = float(os.environ.get("ME_SEC", "10"))
REP = int(os.environ.get("ME_REP", "5"))
NI = int(os.environ.get("ME_NI", "16"))
SHAPES = [int(s) for s in os.environ.get("ME_SHAPES", "1,8,16").split(",")]
ARMS = os.environ.get("ME_ARMS", "c1b,bw0,bw1,bw2,nomath,stream,stock").split(",")
OUT = os.environ.get("ME_OUT", os.path.join(HERE, "moe_energy_out.json"))
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def load_bw():
    """c1b_bw.py through the feed probe's localized loader (short hashed module names, local defines), own prefix"""
    import re
    import types
    text = open(BW, encoding="utf-8").read()
    short = 'f"bw' + "mod" + '_{__import__("hashlib").md5(tag.encode()).hexdigest()[:12]}'
    text, n = re.subn(r'(name=|\)\()f"okc_moe_w4a16_[a-z0-9]+_\{tag\}', lambda m: m.group(1) + short, text)
    assert n == 1, n
    mod = types.ModuleType("bwmod")
    mod.__file__ = BW
    exec(compile(text, BW, "exec"), mod.__dict__)
    mod.TINY_DEFINES = C._localize(mod.TINY_DEFINES)
    mod.TINY2_DEFINES = C._localize(mod.TINY2_DEFINES)
    mod.MID_DEFINES = C._localize(mod.MID_DEFINES)
    mod.MAIN_DEFINES = ("-DOKC_URLOCAL=1",)
    return mod


def builds(c1b, fp, bw, sfx):
    out = []
    for M in SHAPES:
        base = C.base_defines(c1b, M, sfx)
        out.append((c1b, base + tuple(sfx)))
        for k in (0, 1, 2):
            out.append((bw, C.base_defines(bw, M, sfx) + (f"-DOKC_BWAIT={k}",) + tuple(sfx)))
        out.append((fp, C.v2_defines(fp, M, sfx)))
        out.append((fp, C.trace_defines(fp, M, sfx)))
    return out


def graph_of(fn, n):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    torch.cuda.synchronize()
    return g


def main():
    c1b, fp = C.load_mods()
    bw = load_bw()
    sfx = ("-DOKC_PRMTSC=1",)  # what prepare() picks for the reference weights (FP_PREPARED sfx in the feed-probe log)
    if BUILD_ONLY:
        import concurrent.futures
        bl = builds(c1b, fp, bw, sfx)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            list(ex.map(lambda md: md[0]._ext(md[1]), bl))
        fp_stream.ext()
        log(f"ME_BUILT {len(bl)} builds + stream")
        return
    dev = torch.device("cuda")
    full = C.reference.generate_weights(C.reference.WEIGHTS_SEED, device="cuda")
    weights = {k: (v[:32].clone() if v.dim() and v.shape[0] == 256 else v) for k, v in full.items()}
    del full
    torch.cuda.empty_cache()
    state = c1b.prepare(weights)
    G = state["grid"]
    assert tuple(state.get("sfx", ())) == sfx, state.get("sfx")
    import stockref
    sl = stockref.StockLike(weights)
    scratch2 = c1b._make_scratch(dev)
    dbg = torch.zeros(G + G * C.FPT_CAP, dtype=torch.int64, device=dev)
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)
    sink = torch.zeros(G * 4, dtype=torch.int32, device=dev)
    sx = fp_stream.ext()
    res = {"gpu": torch.cuda.get_device_name(), "grid": G, "sec": SEC, "rep": REP, "ni": NI, "arms": ARMS, "cases": {},
           "md5": {"c1b": C.md5(C.C1B), "c1b_bw": C.md5(BW), "fp_c1b": C.md5(C.FPC), "fp_stream": C.md5(fp_stream.__file__),
                   "stockref": C.md5(os.path.join(HERE, "stockref.py")), "moe_energy": C.md5(__file__)},
           "power_limit_W": NV.power_limit_mw() / 1000}
    for bs in SHAPES:
        data = C.judge_case(bs)
        x, ids, tw = C.run_args(data)
        base = C.base_defines(c1b, bs, sfx)
        e = {"c1b": c1b._ext(base + sfx)}
        for k in (0, 1, 2):
            e[f"bw{k}"] = bw._ext(C.base_defines(bw, bs, sfx) + (f"-DOKC_BWAIT={k}",) + sfx)
        e2 = fp._ext(C.v2_defines(fp, bs, sfx))
        et = fp._ext(C.trace_defines(fp, bs, sfx))
        outs = {a: torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev) for a in ("c1b", "bw0", "bw1", "bw2", "c1b_2", "nomath")}

        def okc(a, ext, scr=None, o=None):
            return lambda: ext.okc_run(state["w"], scr if scr is not None else state["scratch"], x, ids, tw,
                                       o if o is not None else outs[a], state["lo"], state["cnt"], G)
        # ---- correctness: c1b vs reference; variants vs c1b (bitwise), c1b vs itself
        row = {"build": " ".join(base)}
        okc("c1b", e["c1b"])()
        okc("c1b_2", e["c1b"], o=outs["c1b_2"])()
        for a in ("bw0", "bw1", "bw2"):
            okc(a, e[a])()
        torch.cuda.synchronize()
        ok, msg = C.reference.check_implementation(data, outs["c1b"], weights)
        row["c1b_ref_ok"] = bool(ok)
        row["c1b_ref_msg"] = str(msg)[:200]
        cmp = {}
        for a in ("c1b_2", "bw0", "bw1", "bw2"):
            d = (outs[a].float() - outs["c1b"].float()).abs()
            cmp[a] = {"bit_equal_frac": float((outs[a].view(torch.int16) == outs["c1b"].view(torch.int16)).float().mean()),
                      "max_abs": float(d.max()), "ref_ok": bool(C.reference.check_implementation(data, outs[a], weights)[0])}
        row["vs_c1b"] = cmp
        log(f"ME_CHECK bs{bs}: c1b ref {ok} " + json.dumps(cmp))
        # ---- V3 table from the trace build
        dbg.zero_()
        out_t = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
        et.okc_run(state["w"], list(state["scratch"]) + [dbg], x, ids, tw, out_t, state["lo"], state["cnt"], G)
        torch.cuda.synchronize()
        cnt = dbg[:G].cpu().tolist()
        tab = dbg[G:].view(G, C.FPT_CAP).cpu()
        lists = [tab[b, :cnt[b]].tolist() for b in range(G)]
        t3, s3 = fp_stream.table(lists, dev)
        nunits = sum(cnt)
        row["units"] = nunits
        row["weight_MB"] = nunits * fp_stream.UNIT_BYTES / 1e6
        l2h = 0 if "-DOKC_L2H=0" in base else 1
        # ---- stock-like: tune, then check it runs
        tb = time.time()
        row["stock_cfg"] = {str(k): v for k, v in stockref.tune(sl, x, data["topk_ids"], data["topk_weights"], state["lo"], flush).items()}
        log(f"ME_STOCK_TUNED bs{bs} in {time.time() - tb:.0f}s: {row['stock_cfg']}")
        fns = {"c1b": okc("c1b", e["c1b"]), "bw0": okc("bw0", e["bw0"]), "bw1": okc("bw1", e["bw1"]), "bw2": okc("bw2", e["bw2"]),
               "nomath": okc("nomath", e2, scr=scratch2),
               "stream": lambda: sx.fp_stream_run(t3, s3, sink, G, 1, l2h),
               "stock": lambda: sl.run(x, data["topk_ids"], data["topk_weights"], state["lo"])}
        arms = [a for a in ARMS if a in fns]
        # ---- cold-L2 us/call (CUDA events, flush before each call), 30 interleaved rounds
        g1 = {a: graph_of(fns[a], 1) for a in arms}
        tm = {a: [] for a in arms}
        for r in range(30):
            for a in arms[r % len(arms):] + arms[:r % len(arms)]:
                flush.add_(1)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                g1[a].replay()
                e1.record()
                torch.cuda.synchronize()
                tm[a].append(e0.elapsed_time(e1) * 1000)
        row["cold_us_med"] = {a: statistics.median(v) for a, v in tm.items()}
        row["cold_us_iqr"] = {a: statistics.quantiles(v, n=4)[2] - statistics.quantiles(v, n=4)[0] for a, v in tm.items()}
        log(f"ME_COLD bs{bs}: " + json.dumps({a: round(v, 2) for a, v in row["cold_us_med"].items()}))
        del g1
        # ---- energy
        gN = {a: graph_of(fns[a], NI) for a in arms}
        samples = []
        with NV.Sampler(0.01) as S:
            for r in range(REP):
                torch.cuda.synchronize()
                time.sleep(1.0)
                ti0 = time.perf_counter()
                time.sleep(SEC)
                ti1 = time.perf_counter()
                samples.append({"rep": r, "arm": "IDLE", "t": ti1 - ti0, "J": S.energy_between(ti0, ti1), **S.stats(ti0, ti1)})
                for a in arms[r % len(arms):] + arms[:r % len(arms)]:
                    torch.cuda.synchronize()
                    time.sleep(0.5)
                    n = 0
                    t0 = time.perf_counter()
                    while True:
                        gN[a].replay()
                        n += 1
                        if n % 8 == 0 and time.perf_counter() - t0 >= SEC:
                            break
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    calls = n * NI
                    smp = {"rep": r, "arm": a, "t": t1 - t0, "calls": calls, "J": S.energy_between(t0, t1), **S.stats(t0, t1)}
                    samples.append(smp)
                    log(f"ME bs{bs} rep{r} {a:7s} {smp['J'] / smp['t']:6.1f} W  {1e6 * smp['t'] / calls:8.2f} us/call  "
                        f"sm {smp.get('sm_MHz_med')}  T {smp.get('temp_C_max')}  cap {smp.get('swcap_frac', 0):.2f}  reasons {smp.get('reasons_or')}")
        idle = [s_["J"] / s_["t"] for s_ in samples if s_["arm"] == "IDLE"]
        pid = statistics.median(idle)
        summ = {}
        for a in arms:
            ss = [s_ for s_ in samples if s_["arm"] == a]
            jpc = [(s_["J"] - pid * s_["t"]) / s_["calls"] for s_ in ss]
            upc = [1e6 * s_["t"] / s_["calls"] for s_ in ss]
            pw = [s_["J"] / s_["t"] for s_ in ss]
            summ[a] = {"mJ_per_call_med": 1000 * statistics.median(jpc), "mJ_per_call_min": 1000 * min(jpc),
                       "mJ_per_call_max": 1000 * max(jpc), "us_per_call_med": statistics.median(upc),
                       "us_per_call_min": min(upc), "us_per_call_max": max(upc),
                       "W_total_med": statistics.median(pw), "W_above_idle_med": statistics.median(pw) - pid,
                       "sm_MHz_med": statistics.median(s_["sm_MHz_med"] for s_ in ss),
                       "sm_MHz_min": min(s_["sm_MHz_min"] for s_ in ss), "temp_C_max": max(s_["temp_C_max"] for s_ in ss),
                       "swcap_frac_max": max(s_["swcap_frac"] for s_ in ss), "reasons_or": [s_["reasons_or"] for s_ in ss]}
        row["idle_W_med"] = pid
        row["idle_W_all"] = idle
        row["energy"] = summ
        row["samples"] = samples
        res["cases"][f"bs{bs}"] = row
        log(f"ME_SUMMARY bs{bs} idle {pid:.1f} W: " + json.dumps({a: {k: round(v, 3) for k, v in s.items() if isinstance(v, float)} for a, s in summ.items()}))
        json.dump(res, open(OUT, "w"), indent=1)
        del gN
        torch.cuda.empty_cache()
    log(f"ME_DONE {OUT}")


if __name__ == "__main__":
    main()
