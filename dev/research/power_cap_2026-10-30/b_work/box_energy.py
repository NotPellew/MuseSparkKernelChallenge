#!/usr/bin/env python3
"""H200 box arm (PREPARED, NOT RUN): MoE energy per call, ours vs stock vs the wait variants, at the serving shapes.

Same NVML method as the local study (nvml_energy.py): per sample >= SEC s of back-to-back CUDA-graph replays (NI calls per
graph, no L2 flush: one call streams 0.4-0.7 GB, the L2 is 50 MB), REP rounds with the arm order rotated, an idle window of
SEC s before every round, energy counter interpolated over the exact window; temperature, SM / memory clock, power and
clocks_event_reasons logged alongside (reason 0x4 = SW power cap).

Arms (judge-like inputs, reference.generate_input ep8 normal, the judge's case seed of the shape):
  stock      problems/moe_w4a16/baseline.py kernel_fn (SGLang Marlin MoE: align, 2 x moe_wna16_marlin_gemm, silu_and_mul,
             Triton post-norm weighted sum): the stock serving arm's MoE
  c1b        unitready/cand_push_c1b.py kernel_fn (WGS at M >= 17; TINY / TINY2 / MID below)
  bw1, bw2   b_work/c1b_bw1.py / c1b_bw2.py kernel_fn: c1b with mbar_wait = try_wait + nanosleep 16..100 ns / try_wait +
             suspendTimeHint (every TMA-ring wait: WGS consumers, both WGS producers, skinny compute + helper warps)
  c1b_aa     the same call as c1b in its own arm slot: the energy A/A (noise band of a paired delta)
  c1b_wgs, bw2_wgs   at bs <= 16 only: the WGS build forced (the serving port's default "wgs" layout runs EVERY batch on WGS)
Shapes: bs 8 (c1, one 8-token verify block), 128 (c16), 256 (c32); env BE_SHAPES.
Modes:
  --energy   the energy pass (run it once per clock state, see BOX_SPEC in b_energy_waste.md); writes $BE_OUT
  --timing   serving-path latency gate: cold-L2 (256 MB READ flush) CUDA-event timing of single-call graphs, 150 interleaved
             rounds; paired per-round ratios bw/c1b with a bootstrap 95 % CI (the kernel-track gate is vj_ab.py, not this)
  --nsys     ~1.5 s of replays per arm inside NVTX ranges "arm/bs" (run it under nsys --gpu-metrics-devices; never timed)
"""
import importlib.util
import json
import os
import random
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
PROB = os.path.join(ROOT, "problems", "moe_w4a16")
sys.path.insert(0, PROB)
sys.path.insert(0, HERE)
import torch  # noqa: E402
import reference  # noqa: E402
import nvml_energy as NV  # noqa: E402

JUDGE_SEEDS = {1: 8498658049937637325, 8: 8498727295477810651, 16: 8498681131784361766, 32: 8498704213631086208,
               128: 8498750377324535095, 256: 8498773459171259540}
FILES = {"c1b": os.path.join(PROB, "unitready", "cand_push_c1b.py"), "bw1": os.path.join(HERE, "c1b_bw1.py"),
         "bw2": os.path.join(HERE, "c1b_bw2.py"), "stock": os.path.join(PROB, "baseline.py")}
MD5 = {"c1b": "832a2eaefea0f102a92c17009a3010a7", "bw1": "7f300b4a69768329720959cacaa4ae25", "bw2": "9f5529cb10beb62664b38e11d4d40e1f"}
SEC = float(os.environ.get("BE_SEC", "10"))
REP = int(os.environ.get("BE_REP", "5"))
NI = int(os.environ.get("BE_NI", "16"))
SHAPES = [int(s) for s in os.environ.get("BE_SHAPES", "8,128,256").split(",")]
ARMS = os.environ.get("BE_ARMS", "stock,c1b,c1b_aa,bw1,bw2,c1b_wgs,bw2_wgs").split(",")
OUT = os.environ.get("BE_OUT", os.path.join(ROOT, "h200", "results", "power_cap_b", f"be_{os.environ.get('BE_TAG', 'run')}.json"))
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def md5(p):
    import hashlib
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def setup():
    for k, v in MD5.items():
        assert md5(FILES[k]) == v, f"{k} changed"
    mods = {k: load(f"be_{k}", FILES[k]) for k in FILES}
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    states = {k: mods[k].prepare(weights) for k in mods}
    return mods, weights, states


def arm_fns(mods, states, data, bs):
    fns = {}
    for k in ("stock", "c1b", "bw1", "bw2"):
        fns[k] = (lambda k=k: mods[k].kernel_fn(data, states[k]))
    fns["c1b_aa"] = lambda: mods["c1b"].kernel_fn(data, states["c1b"])  # energy A/A: the same call as c1b, its own arm slot
    for k in ("c1b", "bw2"):  # the serving port's "wgs" layout: the WGS build at every M
        m, st = mods[k], states[k]
        if bs <= 16 and st.get("sfx"):
            ext = m._ext(tuple(m._main_defines(st["sfx"])) + tuple(st["sfx"]))
            x = data["hidden_states"].contiguous()
            ids = data["topk_ids"].to(torch.int32).contiguous()
            tw = data["topk_weights"].to(torch.float32).contiguous()
            out = torch.empty((bs, 4096), dtype=torch.bfloat16, device=x.device)
            fns[f"{k}_wgs"] = (lambda ext=ext, st=st, x=x, ids=ids, tw=tw, out=out:
                               ext.okc_run(st["w"], st["scratch"], x, ids, tw, out, st["lo"], st["cnt"], st["grid"]) or out)
    return fns


def check(mods, weights, fns, data, bs):
    ok = {}
    outs = {a: f() for a, f in fns.items()}
    torch.cuda.synchronize()
    for a, o in outs.items():
        ok[a] = bool(reference.check_implementation(data, o, weights)[0])
    for a in ("bw1", "bw2", "bw2_wgs"):
        b = "c1b_wgs" if a == "bw2_wgs" else "c1b"
        if a in outs and b in outs:
            ok[f"{a}_bit_equal_frac_vs_{b}"] = float((outs[a].view(torch.int16) == outs[b].view(torch.int16)).float().mean())
    return ok


def energy():
    mods, weights, states = setup()
    res = {"gpu": torch.cuda.get_device_name(), "sec": SEC, "rep": REP, "ni": NI, "md5": {k: md5(p) for k, p in FILES.items()},
           "power_limit_W": NV.power_limit_mw() / 1000, "cases": {}}
    for bs in SHAPES:
        data = reference.generate_input(bs, "ep8", seed=JUDGE_SEEDS[bs], dist="normal", device="cuda")
        fns = arm_fns(mods, states, data, bs)
        arms = [a for a in ARMS if a in fns]
        row = {"check": check(mods, weights, fns, data, bs)}
        log(f"BE_CHECK bs{bs}: {json.dumps(row['check'])}")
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
                    n, t0 = 0, time.perf_counter()
                    while True:
                        gN[a].replay()
                        n += 1
                        if n % 8 == 0 and time.perf_counter() - t0 >= SEC:
                            break
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    smp = {"rep": r, "arm": a, "t": t1 - t0, "calls": n * NI, "J": S.energy_between(t0, t1), **S.stats(t0, t1)}
                    samples.append(smp)
                    log(f"BE bs{bs} rep{r} {a:8s} {smp['J'] / smp['t']:6.1f} W {1e6 * smp['t'] / smp['calls']:8.2f} us/call "
                        f"sm {smp.get('sm_MHz_med')} mem {smp.get('mem_MHz_med')} T {smp.get('temp_C_max')} cap {smp.get('swcap_frac', 0):.2f}")
        pid = statistics.median(s_["J"] / s_["t"] for s_ in samples if s_["arm"] == "IDLE")
        summ = {}
        for a in arms:
            ss = [s_ for s_ in samples if s_["arm"] == a]
            jpc = [(s_["J"] - pid * s_["t"]) / s_["calls"] for s_ in ss]
            upc = [1e6 * s_["t"] / s_["calls"] for s_ in ss]
            summ[a] = {"mJ_per_call_med": 1e3 * statistics.median(jpc), "mJ_per_call_range": [1e3 * min(jpc), 1e3 * max(jpc)],
                       "us_per_call_med": statistics.median(upc), "us_per_call_range": [min(upc), max(upc)],
                       "W_total_med": statistics.median(s_["J"] / s_["t"] for s_ in ss),
                       "sm_MHz_med": statistics.median(s_["sm_MHz_med"] for s_ in ss), "sm_MHz_min": min(s_["sm_MHz_min"] for s_ in ss),
                       "swcap_frac_med": statistics.median(s_["swcap_frac"] for s_ in ss), "temp_C_max": max(s_["temp_C_max"] for s_ in ss)}
        row.update({"idle_W_med": pid, "energy": summ, "samples": samples})
        res["cases"][f"bs{bs}"] = row
        log(f"BE_SUMMARY bs{bs} idle {pid:.1f} W: " + json.dumps(summ))
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        json.dump(res, open(OUT, "w"), indent=1)
        del gN
        torch.cuda.empty_cache()
    log(f"BE_DONE {OUT}")


def timing():
    mods, weights, states = setup()
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    fsink = torch.empty(1, dtype=torch.int64, device="cuda")
    res = {"gpu": torch.cuda.get_device_name(), "cases": {}}
    pairs = (("bw2_wgs", "c1b_wgs"), ("bw1", "c1b"), ("bw2", "c1b"))
    for bs in SHAPES:
        data = reference.generate_input(bs, "ep8", seed=JUDGE_SEEDS[bs], dist="normal", device="cuda")
        fns = arm_fns(mods, states, data, bs)
        arms = [a for a in ("c1b", "bw1", "bw2", "c1b_wgs", "bw2_wgs") if a in fns]
        g1 = {a: graph_of(fns[a], 1) for a in arms}
        tm = {a: [] for a in arms}
        for r in range(int(os.environ.get("BE_ROUNDS", "150"))):
            for a in arms[r % len(arms):] + arms[:r % len(arms)]:
                torch.sum(flush, dtype=torch.int64, out=fsink)  # READ-only flush, as the judge
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                g1[a].replay()
                e1.record()
                torch.cuda.synchronize()
                tm[a].append(e0.elapsed_time(e1) * 1000)
        row = {"median_us": {a: statistics.median(v) for a, v in tm.items()}}
        for b_, a_ in pairs:
            if b_ in tm and a_ in tm:
                rr = [x / y for x, y in zip(tm[b_], tm[a_])]
                boots = sorted(statistics.median(random.choices(rr, k=len(rr))) for _ in range(2000))
                row[f"{b_}/{a_}"] = [statistics.median(rr), boots[50], boots[1949]]
        res["cases"][f"bs{bs}"] = row
        log(f"BE_TIMING bs{bs}: {json.dumps(row)}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT.replace(".json", "_timing.json"), "w"), indent=1)


def nsys_pass():
    mods, weights, states = setup()
    for bs in SHAPES:
        data = reference.generate_input(bs, "ep8", seed=JUDGE_SEEDS[bs], dist="normal", device="cuda")
        fns = arm_fns(mods, states, data, bs)
        for a in [a for a in ARMS if a in fns]:
            g = graph_of(fns[a], NI)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push(f"{a}/bs{bs}")
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 1.5:
                g.replay()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
            time.sleep(0.3)
            log(f"BE_NSYS {a}/bs{bs}")


if __name__ == "__main__":
    {"--energy": energy, "--timing": timing, "--nsys": nsys_pass}[sys.argv[1]]()
