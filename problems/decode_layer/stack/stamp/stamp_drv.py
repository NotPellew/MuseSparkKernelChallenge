#!/usr/bin/env python3
"""Stamp driver (lab only): cand_s8d_stamp.py at T 1 / 2 / 4 / 8 / 16 (sliding, judge-like inputs).

  python3 stamp_drv.py <cand_s8d_stamp.py> <out_dir> [--reps 30]
  python3 stamp_drv.py --clock-only       (SM clock check, then exit)

1. SM clock UNDER LOAD (an idle nvidia-smi read says nothing: 1830 MHz idle with a working lock, 10-27 rental):
   (a) nvidia-smi clocks.sm / clocks.mem / event reasons sampled every ~0.1 s from a background thread while a warm
       timed loop of 1 GiB read-only sums (the judge flush pattern) runs for 3 s;
   (b) torch.cuda._sleep(N) spins N SM cycles, so N / elapsed = the SM clock (median of 5 after 3 warm-ups).
   STABILITY RULE (the box cannot reach 1980: clock gate 2026-10-29 20:04Z read 1830 MHz under load after -lgc):
   pass if, over the samples after a 0.5 s settle, n >= 5, median >= 1800 MHz, min >= median - 15 MHz, no power /
   thermal event bit (mask 0xEC: SwPowerCap 0x4, HwSlowdown 0x8, SwThermal 0x20, HwThermal 0x40, PowerBrake 0x80)
   and the spin agrees with the nvidia-smi median within 2 %. Else exit 4. Repeated (short) at the end of the run,
   which must also stay within 15 MHz of the start median. The start spin clock is the run's recorded clock:
   <out_dir>/clock.json and clock_mhz in every npz (stamp_sum.py prints raw us plus the at-1980 equivalent).
2. One import + prepare. Per shape:
   - g0 = graph WITHOUT stamps (sk2 unarmed, no MoE scratch[3]);
   - g1 = graph WITH stamps (sk2_set_stamp armed only around the capture: 4 sk2 launches = slots qkv / o / pr / un;
     MoE scratch[3] appended for the capture only).
   reps rounds, each: 256 MB read-only L2 flush (torch.sum(flush, dim=0, out=sink)) -> g0 replay (timed, events);
   zero the stamp buffers -> flush -> g1 replay (timed) -> copy the stamps to the host.
3. Checks (rev 2026-10-29 after job 0662):
   - FAIL: the capture's sk2 launch count differs from the candidate's own picks (state mm_pick: one sk2 launch per
     layer picked "bfp" / "bfpf" among qkv / o / pr / un; T 2..4 run the unpooler on cuBLAS / Triton -> 3 launches);
   - FAIL: g1's outputs fail the judge's check_implementation;
   - REPORTED, not failing: 5 interleaved g0 / g1 replays; g0's own replay-to-replay noise; g1 vs g0 float rel (WARN
     above max(10 x noise, 1e-6)); routing id flips (g1 replays whose ids match none of g0's id variants). Job 0662 saw
     rel 4e-3 at T8 with the same binary in both graphs (stores-only stamps): timing-dependent numerics, not a path change.
Writes <out_dir>/stamps_<T>.npz (sk2 words 8192..14335 of each slot, MoE words 0..1583) and prints the g0 / g1 median us.
"""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "h200"))

SHAPES = [
    ("T1", "batch 1, ctx 80000, layer sliding, page 1, dist soft"),
    ("T2", "batch 2, ctx 80000, layer sliding, page 1, dist soft"),
    ("T4", "batch 4, ctx 80000, layer sliding, page 1, dist soft"),
    ("T8", "batch 1, ctx 80000, layer sliding, page 1, q_len 8, dist soft"),
    ("T16", "batch 16, ctx 80000, layer sliding, page 1, spread agentic, dist soft"),
]
SLOT = 16384
MIN_MHZ = 1800        # floor (the box sits at 1830 under load; 1980 is not reachable)
STEADY_MHZ = 15       # min >= median - 15 over the settled samples; end median within 15 of the start median
THROTTLE_MASK = 0xEC  # SwPowerCap | HwSlowdown | SwThermalSlowdown | HwThermalSlowdown | HwPowerBrakeSlowdown
SETTLE_S = 0.5


def sm_clock_ghz(torch):
    cyc = 20_000_000
    vals = []
    for i in range(8):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        torch.cuda._sleep(cyc)
        b.record()
        torch.cuda.synchronize()
        if i >= 3:
            vals.append(cyc / (a.elapsed_time(b) * 1e6))
    return statistics.median(vals)


def loaded_clock(torch, secs=3.0):
    """nvidia-smi sampled from a thread while a warm 1 GiB read-only loop runs -> (median MHz, min MHz, mem MHz, reasons, n)."""
    import subprocess
    import threading
    buf = torch.ones(256 * 1024, 1024, device="cuda")   # 1 GiB fp32, read only
    sink = torch.empty(1024, device="cuda")
    for _ in range(5):
        torch.sum(buf, dim=0, out=sink)
    torch.cuda.synchronize()
    samples, stop = [], threading.Event()
    t_settle = time.time() + SETTLE_S

    def poll():
        while not stop.is_set():
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,clocks_event_reasons.active",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
                f = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
                if time.time() >= t_settle:   # ramp-up samples (the first reads after the loop starts) are not used
                    samples.append((int(f[0]), int(f[1]), f[2]))
            except Exception as e:   # noqa: BLE001  (a missing nvidia-smi = no samples = fail below)
                print(f"[clock] nvidia-smi sample failed: {e}", flush=True)
                stop.wait(1.0)
            stop.wait(0.1)
    th = threading.Thread(target=poll, daemon=True)
    th.start()
    t_end = time.time() + SETTLE_S + secs
    while time.time() < t_end:
        for _ in range(20):
            torch.sum(buf, dim=0, out=sink)
        torch.cuda.synchronize()
    stop.set()
    th.join(timeout=15)
    del buf
    if not samples:
        return None, None, None, set(), 0
    sm = sorted(x[0] for x in samples)
    return statistics.median(sm), sm[0], statistics.median(x[1] for x in samples), {x[2] for x in samples}, len(samples)


def clock_ok(torch, tag, secs=3.0, ref_mhz=None):
    """Stability rule (module docstring). Returns (ok, info)."""
    med, lo, mem, reasons, n = loaded_clock(torch, secs)
    spin = sm_clock_ghz(torch) * 1e3
    bits = 0
    for r in reasons:
        try:
            bits |= int(r, 16)
        except ValueError:
            bits |= THROTTLE_MASK   # unreadable reasons count as a throttle bit (fail loudly)
    why = []
    if med is None or n < 5:
        why.append(f"only {n} nvidia-smi samples")
    else:
        if med < MIN_MHZ:
            why.append(f"median {med} < {MIN_MHZ} MHz")
        if lo < med - STEADY_MHZ:
            why.append(f"min {lo} < median - {STEADY_MHZ}")
        if abs(spin - med) > 0.02 * med:
            why.append(f"spin {spin:.0f} vs nvidia-smi {med} MHz differ > 2 %")
        if ref_mhz is not None and abs(med - ref_mhz) > STEADY_MHZ:
            why.append(f"median moved {med - ref_mhz:+.0f} MHz since the start")
    if bits & THROTTLE_MASK:
        why.append(f"power / thermal event bits 0x{bits & THROTTLE_MASK:x}")
    info = {"tag": tag, "smi_median_mhz": med, "smi_min_mhz": lo, "mem_mhz": mem, "reasons": sorted(reasons),
            "samples": n, "spin_mhz": round(spin, 1), "ok": not why, "why": why}
    print(f"[clock] {tag} under load: nvidia-smi clocks.sm median {med} MHz (min {lo}, {n} samples after {SETTLE_S} s), "
          f"clocks.mem {mem} MHz, event reasons {sorted(reasons)}; cycle-counted spin {spin:.0f} MHz -> "
          f"{'STEADY' if not why else 'NOT OK: ' + '; '.join(why)}", flush=True)
    return not why, info


def find_key(obj, key, depth=0):
    if depth > 4:
        return None
    if isinstance(obj, dict):
        if key in obj:
            return obj
        vals = obj.values()
    elif isinstance(obj, (list, tuple)):
        vals = obj
    else:
        return None
    for v in vals:
        r = find_key(v, key, depth + 1)
        if r is not None:
            return r
    return None


def flat(out):
    import torch
    if torch.is_tensor(out):
        return [out]
    if isinstance(out, dict):
        return [t for v in out.values() for t in flat(v)]
    if isinstance(out, (list, tuple)):
        return [t for v in out for t in flat(v)]
    return []


def main():
    import numpy as np
    import torch
    ok0, clk0 = clock_ok(torch, "start")
    if not ok0:
        print("CLOCK NOT STEADY / BELOW 1800 MHz UNDER LOAD: check `remote_dev.sh status` (clock gate), rerun", flush=True)
        sys.exit(4)
    if "--clock-only" in sys.argv:
        print("CLOCK OK", flush=True)
        return
    a = sys.argv[1:]
    reps = int(a[a.index("--reps") + 1]) if "--reps" in a else 30
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] != "--reps")]
    cand, out_dir = Path(pos[0]).resolve(), Path(pos[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    import json
    clock_mhz = clk0["spin_mhz"]
    (out_dir / "clock.json").write_text(json.dumps({"start": clk0}, indent=1))

    import replica_core as rc
    env = rc.gpu_env()
    prob = rc.Problem("muse_decode_layer", small_weights=env["mem_gb"] < 40)
    weights = prob.make_weights(prob.scored())
    side = rc.Side("submission", cand, "submission", prob, weights, rc.sandbox_dir("okc_stamp_"), clone_weights=False)
    print(f"[drv] {cand.name} prepare {side.prepare_s:.1f} s", flush=True)
    ext = side.mod.bfp__get_ext()
    assert hasattr(ext, "sk2_set_stamp"), "not the stamp lab copy"
    ms = find_key(side.state, "ma_scratch")
    assert ms is not None and len(ms["ma_scratch"]) == 3, "ma_scratch not found / not 3 buffers"
    sk2buf = torch.zeros(8 * SLOT, dtype=torch.int64, device="cuda")
    moebuf = torch.zeros(4096, dtype=torch.int64, device="cuda")
    flush = torch.ones(64 * 1024, 1024, device="cuda")   # 256 MB, read only
    sink = torch.empty(1024, device="cuda")
    fail = 0
    for tag, text in SHAPES:
        case = rc.parse_shape(text)
        case.setdefault("load", "adhoc")
        lab = rc.case_label(case)
        data = prob.make_input(case, rc.stable_seed(lab), weights)
        static = rc.clone_data(data)
        case_T = int(case.get("batch", 1)) * int(case.get("q_len", 1))
        ext.sk2_set_stamp(0, 0)
        g0, out0 = rc.capture(lambda: side.call(static), warmup=3)
        # g1: stamps armed for the capture only (warm-up unarmed, as rc.capture does it, then arm and capture)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            side.call(static)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        ms["ma_scratch"].append(moebuf)
        ext.sk2_set_stamp(sk2buf.data_ptr(), 0)
        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1):
            out1 = side.call(static)
        torch.cuda.synchronize()
        n = ext.sk2_set_stamp(0, 0)
        ms["ma_scratch"].pop()
        mmp = (find_key(side.state, "mm_pick") or {}).get("mm_pick", {})
        bk = getattr(side.mod, "_bucket", lambda t: t)

        def pick(nm):
            return mmp.get((case_T, nm), mmp.get((bk(case_T), nm), False))
        expect = sum(pick(nm) in ("bfp", "bfpf") for nm in ("qkv", "o", "pr", "un"))
        if n != expect:
            print(f"FAIL {tag}: the stamped capture saw {n} sk2 launches, the picks say {expect}", flush=True)
            fail = 1
        t0s, t1s, sk, mo = [], [], [], []
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        for r in range(reps):
            torch.sum(flush, dim=0, out=sink)
            ev[0].record()
            g0.replay()
            ev[1].record()
            sk2buf.zero_()
            moebuf.zero_()
            torch.sum(flush, dim=0, out=sink)
            ev[2].record()
            g1.replay()
            ev[3].record()
            torch.cuda.synchronize()
            t0s.append(ev[0].elapsed_time(ev[1]) * 1e3)
            t1s.append(ev[2].elapsed_time(ev[3]) * 1e3)
            sk.append(sk2buf.view(8, SLOT)[:4, 8192:14336].cpu().numpy().copy())
            mo.append(moebuf[:1584].cpu().numpy().copy())
        # checks: 5 interleaved g0 / g1 replays; g0's own noise; g1 vs g0 (reported); routing id flips (reported);
        # the judge's reference check on g1 (FAIL)
        def run(g, out):
            torch.sum(flush, dim=0, out=sink)
            g.replay()
            torch.cuda.synchronize()
            return [t.detach().clone() for t in flat(out)]

        def rel(xs, ys):
            fl = [(x, y) for x, y in zip(xs, ys) if x.is_floating_point()]
            return max(((x.float() - y.float()).abs().max() / (y.float().abs().max() + 1e-30)).item() for x, y in fl) if fl else 0.0

        def ids(xs):
            return [x for x in xs if not x.is_floating_point()]
        r0, r1 = [], []
        for _ in range(5):
            r0.append(run(g0, out0))
            r1.append(run(g1, out1))
        noise = max(rel(x, r0[0]) for x in r0[1:])
        r10 = max(rel(x, r0[0]) for x in r1)
        v0 = []
        for x in r0:
            if not any(all(torch.equal(a, b) for a, b in zip(ids(x), w)) for w in v0):
                v0.append(ids(x))
        flips = sum(not any(all(torch.equal(a, b) for a, b in zip(ids(x), w)) for w in v0) for x in r1)
        ok, msg = prob.check(data, out1, static, weights)
        warn = "" if r10 <= max(10 * noise, 1e-6) else " WARN(stamped vs unstamped above 10 x noise)"
        if not ok:
            print(f"FAIL {tag}: reference check of the stamped graph: {msg[:160]}", flush=True)
            fail = 1
        same, r00 = flips == 0, noise
        np.savez_compressed(out_dir / f"stamps_{tag}.npz", sk2=np.stack(sk), moe=np.stack(mo),
                            t_nostamp=np.array(t0s), t_stamp=np.array(t1s), clock_mhz=np.array(clock_mhz))
        print(f"[drv] {tag}: {reps} rounds; graph us/replay no-stamp {statistics.median(t0s):.2f}, stamp "
              f"{statistics.median(t1s):.2f} (delta {statistics.median(t1s) - statistics.median(t0s):+.2f}); "
              f"stamped vs unstamped rel {r10:.1e} (unstamped noise {r00:.1e}, {len(v0)} unstamped id variant(s), stamped id "
              f"flips {flips}/5){warn}; launches {n}; reference check {'OK' if ok else 'FAIL'} | {text}", flush=True)
    ok1, clk1 = clock_ok(torch, "end", secs=1.5, ref_mhz=clk0["smi_median_mhz"])
    (out_dir / "clock.json").write_text(json.dumps({"start": clk0, "end": clk1}, indent=1))
    if not ok1:
        print("CLOCK NOT STEADY at the end of the run (see the [clock] end line)", flush=True)
        fail = 1
    print("STAMP DRV OK" if not fail else "STAMP DRV FAILED", flush=True)
    sys.exit(fail)


if __name__ == "__main__":
    main()
