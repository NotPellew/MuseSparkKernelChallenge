"""Follow-up to moe_energy.py (same method, same harness): why does the pure weight stream (feed-probe V3) draw more power
than c1b? Arms: stream (V3, its try_wait loop has no suspend hint), stream_h (the same kernel with suspendTimeHint, b_work
copy fp_stream_hint.py), c1b, bw2 (c1b with the hint), and the composite c1b+gemm / bw2+gemm (the MoE call followed by a
bf16 [M,4096]x[4096,4096] GEMM in the same graph: does energy or time move into the next kernel?).
"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import moe_energy as ME  # noqa: E402  (sets the local env, imports fp_common / torch / fp_stream / nvml)
C, torch, NV, fp_stream = ME.C, ME.torch, ME.NV, ME.fp_stream
import fp_stream_hint  # noqa: E402

ARMS = os.environ.get("ME2_ARMS", "stream,stream_h,c1b,bw2,c1b+gemm,bw2+gemm").split(",")
OUT = os.environ.get("ME2_OUT", os.path.join(HERE, "moe_energy2_out.json"))


def main():
    if ME.BUILD_ONLY:
        fp_stream_hint.ext()
        print("ME2_BUILT")
        return
    c1b, fp = C.load_mods()
    bw = ME.load_bw()
    sfx = ("-DOKC_PRMTSC=1",)
    dev = torch.device("cuda")
    full = C.reference.generate_weights(C.reference.WEIGHTS_SEED, device="cuda")
    weights = {k: (v[:32].clone() if v.dim() and v.shape[0] == 256 else v) for k, v in full.items()}
    del full
    torch.cuda.empty_cache()
    state = c1b.prepare(weights)
    G = state["grid"]
    dbg = torch.zeros(G + G * C.FPT_CAP, dtype=torch.int64, device=dev)
    sink = torch.zeros(G * 4, dtype=torch.int32, device=dev)
    sx, sxh = fp_stream.ext(), fp_stream_hint.ext()
    wproj = (torch.randn(4096, 4096, device=dev) * 0.02).to(torch.bfloat16)
    res = {"gpu": torch.cuda.get_device_name(), "sec": ME.SEC, "rep": ME.REP, "ni": ME.NI, "arms": ARMS, "cases": {},
           "md5": {"fp_stream_hint": C.md5(os.path.join(HERE, "fp_stream_hint.py")), "moe_energy2": C.md5(__file__),
                   "c1b_bw": C.md5(ME.BW)}}
    for bs in ME.SHAPES:
        data = C.judge_case(bs)
        x, ids, tw = C.run_args(data)
        base = C.base_defines(c1b, bs, sfx)
        e1 = c1b._ext(base + sfx)
        e2 = bw._ext(C.base_defines(bw, bs, sfx) + ("-DOKC_BWAIT=2",) + sfx)
        et = fp._ext(C.trace_defines(fp, bs, sfx))
        o1 = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
        o2 = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
        p1 = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
        p2 = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
        dbg.zero_()
        out_t = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
        et.okc_run(state["w"], list(state["scratch"]) + [dbg], x, ids, tw, out_t, state["lo"], state["cnt"], G)
        torch.cuda.synchronize()
        cnt = dbg[:G].cpu().tolist()
        tab = dbg[G:].view(G, C.FPT_CAP).cpu()
        t3, s3 = fp_stream.table([tab[b, :cnt[b]].tolist() for b in range(G)], dev)
        l2h = 0 if "-DOKC_L2H=0" in base else 1

        def m1():
            e1.okc_run(state["w"], state["scratch"], x, ids, tw, o1, state["lo"], state["cnt"], G)

        def m2():
            e2.okc_run(state["w"], state["scratch"], x, ids, tw, o2, state["lo"], state["cnt"], G)
        fns = {"stream": lambda: sx.fp_stream_run(t3, s3, sink, G, 1, l2h),
               "stream_h": lambda: sxh.fp_stream_run(t3, s3, sink, G, 1, l2h),
               "c1b": m1, "bw2": m2,
               "c1b+gemm": lambda: (m1(), torch.mm(o1, wproj, out=p1)),
               "bw2+gemm": lambda: (m2(), torch.mm(o2, wproj, out=p2))}
        arms = [a for a in ARMS if a in fns]
        gN = {a: ME.graph_of(fns[a], ME.NI) for a in arms}
        samples = []
        with NV.Sampler(0.01) as S:
            for r in range(ME.REP):
                torch.cuda.synchronize()
                time.sleep(1.0)
                ti0 = time.perf_counter()
                time.sleep(ME.SEC)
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
                        if n % 8 == 0 and time.perf_counter() - t0 >= ME.SEC:
                            break
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    calls = n * ME.NI
                    smp = {"rep": r, "arm": a, "t": t1 - t0, "calls": calls, "J": S.energy_between(t0, t1), **S.stats(t0, t1)}
                    samples.append(smp)
                    ME.log(f"ME2 bs{bs} rep{r} {a:9s} {smp['J'] / smp['t']:6.1f} W  {1e6 * smp['t'] / calls:8.2f} us/call  "
                           f"sm {smp.get('sm_MHz_med')}  mem {smp.get('mem_MHz_med')}  T {smp.get('temp_C_max')}  cap {smp.get('swcap_frac', 0):.2f}")
        idle = [s_["J"] / s_["t"] for s_ in samples if s_["arm"] == "IDLE"]
        pid = statistics.median(idle)
        summ = {}
        for a in arms:
            ss = [s_ for s_ in samples if s_["arm"] == a]
            jpc = [(s_["J"] - pid * s_["t"]) / s_["calls"] for s_ in ss]
            upc = [1e6 * s_["t"] / s_["calls"] for s_ in ss]
            pw = [s_["J"] / s_["t"] for s_ in ss]
            summ[a] = {"mJ_per_call_med": 1000 * statistics.median(jpc), "mJ_per_call_min": 1000 * min(jpc), "mJ_per_call_max": 1000 * max(jpc),
                       "us_per_call_med": statistics.median(upc), "us_per_call_min": min(upc), "us_per_call_max": max(upc),
                       "W_total_med": statistics.median(pw), "W_above_idle_med": statistics.median(pw) - pid,
                       "sm_MHz_med": statistics.median(s_["sm_MHz_med"] for s_ in ss),
                       "mem_MHz_med": statistics.median(s_["mem_MHz_med"] for s_ in ss),
                       "temp_C_max": max(s_["temp_C_max"] for s_ in ss), "swcap_frac_max": max(s_["swcap_frac"] for s_ in ss)}
        res["cases"][f"bs{bs}"] = {"idle_W_med": pid, "idle_W_all": idle, "energy": summ, "samples": samples}
        ME.log(f"ME2_SUMMARY bs{bs} idle {pid:.1f} W: " + json.dumps({a: {k: round(v, 3) for k, v in s.items() if isinstance(v, float)} for a, s in summ.items()}))
        json.dump(res, open(OUT, "w"), indent=1)
        del gN
        torch.cuda.empty_cache()
    ME.log(f"ME2_DONE {OUT}")


if __name__ == "__main__":
    main()
