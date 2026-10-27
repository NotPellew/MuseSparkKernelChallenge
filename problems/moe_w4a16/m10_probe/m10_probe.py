#!/usr/bin/env python3
"""M10 decider: does a smaller NVFP4 block-scale payload turn into kernel time on the H200?

Backlog M10 = lossless 5-bit index per matrix over the E4M3 block scales (-4.17 % of the expert byte
stream, zero escapes measured). The two verifiers disagree on whether the bytes reach the clock:
dequant + MMA is nearly co-bound with the loads at bs16/32. This probe decides it by measurement.

What is measured
  The board pipeline of those shapes, unchanged: K1 (W13 + SwiGLU) -> K2 (W2) -> combine, launched by
  the board's own _fused() out of m10_kernel.py (a copy of r20/cand_r20_fc.py). The only thing that
  varies is the scale bytes each GEMM reads per row-block k256 step, as a compile-time variant:

    256 B   today. One 16 B window per lane over the 256 B chunk (16 windows) = the board kernel.
    192 B   6-bit payload. 12 windows; garbage scales (no encoder is built) -- bytes only.
    160 B   5-bit payload. 10 windows; garbage scales, plus a dummy 5-bit unpack (one bit-field
            extract + one smem LDS LUT lookup per scale) in place of scale2x's PRMT+IMAD.

  Each payload is built twice: `full` = the real GEMM (PR 0) and `wonly` = the r14 loads-only probe
  (PR 1: weight/x loads folded into the accumulator, no dequant, no MMA), which isolates the bytes.

Timing
  CUDA-graph replay, a 256 MB cold-L2 read before every replay, CUDA events, 60 replays, and the
  variants interleaved (ABCABC, order reversed on odd rounds) so drift and position cancel.

Decision rule (fixed before the run)
  ADOPT M10 only if FULL(160 B, dummy unpack) / FULL(256 B) <= 0.97 at BOTH bs16 and bs32, and the
  wonly (GEMM-only) column confirms the byte effect at both sizes. Everything else is DROP.

Read the output: `wonly` shows whether the bytes are visible at all; `full` shows whether they survive
the co-bound dequant + MMA. The `gemm` columns subtract a separately timed combine kernel (the third
launch of the pipeline, which M10 does not touch) and are there to tell a near miss from a real one.
The verdict uses the measured pipeline times (like the verifiers' own +3.7 % shape arithmetic).

Usage
  python3 problems/moe_w4a16/m10_probe/m10_probe.py                 # the H200 run (see H200_COMMAND.md)
  python3 problems/moe_w4a16/m10_probe/m10_probe.py --smoke         # local sm_120 build, 32 experts, 3 reps
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROB = HERE.parent                      # problems/moe_w4a16 (nvfp4.py, reference.py live there)
for _p in (str(HERE), str(PROB)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

import m10_kernel as K                  # the patched board copy
import nvfp4

HD = 4096
NLOCAL = 32
PER_EXPERT_CODES = 3 * 4096 * 4096 * 0.5        # W13 + W2 nibbles, bytes
PER_EXPERT_SCALES = 3 * 4096 * 256              # 256 scales per row of 4096, 1 B each
FLUSH_BYTES = 256 << 20
BOARD_REF_US = {16: 106.4, 32: 136.2}   # r19/r20 board times of this shape, for a sanity read


# ----------------------------------------------------------------------------------------------- inputs
def gen_weights(seed, nexperts, device="cuda"):
    """The judge's own generate_weights() for the real run; `--smoke` instead runs the same two
    random_weights() draws (reference.py:40-41) with leading=(32,) so the local card's VRAM holds it."""
    if nexperts == 256:
        import reference
        return reference.generate_weights(seed, device)
    D, E = 4096, nexperts
    gen = torch.Generator(device=device).manual_seed(seed)
    w13, w13_sf, gs13 = nvfp4.random_weights(2 * D, D, generator=gen, device=device, leading=(E,))
    w2, w2_sf, gs2 = nvfp4.random_weights(D, D, generator=gen, device=device, leading=(E,))
    return {
        "w13": w13, "w13_sf": w13_sf, "w13_gs": gs13.expand(E).contiguous(),
        "w2": w2, "w2_sf": w2_sf, "w2_gs": gs2.expand(E).contiguous(),
        "post_norm_w": (0.1 * torch.randn((D,), generator=gen, device=device)).to(torch.bfloat16),
    }


def gen_input(bs, seed, device="cuda"):
    """The scored routing: dist=normal, rank=busiest (reference.generate_input, as the judge's shapes)."""
    import reference
    d = reference.generate_input(bs, "ep8", seed, dist="normal", rank="busiest", device=device)
    x = d["hidden_states"].contiguous()
    ids = d["topk_ids"].to(torch.int32).contiguous()
    topw = d["topk_weights"].to(torch.float32).contiguous()
    return x, ids, topw, d["config"]


def payload_state(base, payload):
    """A copy of the prepared state whose two scale tensors hold `payload` bytes per row-block super-step.
    256 B is today's tensor untouched; 192/160 slice the first 12/10 of its 16 x 16 B windows per step."""
    if payload == 256:
        return base
    st = dict(base)
    for n in ("w13", "w2"):
        s = base[n + "_s"]
        E, nrb = s.shape[0], s.shape[1]
        st[n + "_s"] = s.reshape(E, nrb, 16, 256)[:, :, :, :payload].contiguous()
    return st


def build_state(weights):
    dev = weights["w13"].device
    st = {"weights": weights}
    st["norm_w"] = weights["post_norm_w"].to(torch.bfloat16).contiguous()
    st["zrow"] = torch.zeros(HD, dtype=torch.bfloat16, device=dev)
    st["rdy"] = torch.zeros(32, dtype=torch.int32, device=dev)
    t0 = time.time()
    st.update(K._repack(weights, 0, NLOCAL))
    print(f"[m10] repacked {NLOCAL} experts in {time.time() - t0:.1f}s "
          f"(w13 nrb={st['w13_nrb']}, w2 nrb={st['w2_nrb']}, sf_fast={st['sf_fast']})", flush=True)
    assert st["sf_fast"], "the judge generator always gives positive normal scales; sf_fast=False means this is not it"
    return st


def choice(bs, payload, mode):
    v1 = K.m10_variant(bs, payload, mode, 1)
    v2 = K.m10_variant(bs, payload, mode, 0)
    return (v1, 2, v2, 2, 163) + K.KNOBS0       # 163 = DEFAULTS' bucket 16/32 pdl (DFL, flush window 2)


# ----------------------------------------------------------------------------------------------- timing
def capture(fn, warm=3):
    """Warm on a side stream, then capture one replay of fn into a private graph."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warm):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    return g, out


def median(xs):
    return statistics.median(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="local sm_120 build: 32 experts, 3 reps, timings meaningless")
    ap.add_argument("--bs", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261027, help="routing seed (scored routing: normal/busiest)")
    ap.add_argument("--weights-seed", type=int, default=5252, help="the judge's WEIGHTS_SEED (reference.py:26)")
    ap.add_argument("--experts", type=int, default=256, help="experts to generate; 256 = the judge")
    ap.add_argument("--no-check", action="store_true", help="skip the fp32 reference check of the 256 B pipeline")
    ap.add_argument("--compile-only", action="store_true", help="build the extension (nvcc) and exit")
    args = ap.parse_args()

    if args.smoke:
        args.experts = min(args.experts, 32)
        args.reps = min(args.reps, 3)
        args.warmup = min(args.warmup, 2)
        args.bs = args.bs or [16]

    if not torch.cuda.is_available():
        raise SystemExit("[m10] no CUDA device")
    dev = torch.device("cuda")
    cap = torch.cuda.get_device_capability()
    print(f"[m10] {torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]}, torch {torch.__version__}"
          f"{'  *** SMOKE: timings meaningless, 32 experts ***' if args.smoke else ''}", flush=True)

    t0 = time.time()
    K._build_ext()
    print(f"[m10] extension ready in {time.time() - t0:.1f}s, {len(K.VARIANTS)} variants "
          f"({len(K.M10_PAYLOADS)} payloads x {len(K.M10_MODES)} modes x {len(args.bs)} bs x K1/K2)", flush=True)
    if args.compile_only:
        return

    K._num_sms()
    K._init_occupancy()

    t0 = time.time()
    weights = gen_weights(args.weights_seed, args.experts, str(dev))
    print(f"[m10] generator: {args.experts} experts (seed {args.weights_seed}) in {time.time() - t0:.1f}s", flush=True)
    base = build_state(weights)
    states = {p: payload_state(base, p) for p in K.M10_PAYLOADS}

    # ---- the 256 B pipeline must still be the board's (a broken probe measures something else)
    x, ids, topw, cfg = gen_input(args.bs[0], args.seed, str(dev))
    if not args.no_check:
        t0 = time.time()
        got = K._fused(x, ids, topw, states[256], choice(args.bs[0], 256, "full"), 0, NLOCAL)
        torch.cuda.synchronize()
        ref = K._ref_out({"hidden_states": x, "topk_ids": ids, "topk_weights": topw, "config": cfg}, weights)
        err = K._rel(got, ref)
        print(f"[m10] check: 256 B full vs fp32 torch reference at bs{args.bs[0]}: rel L2 {err:.3e} "
              f"({'OK' if err < 1e-2 else 'FAIL'}) in {time.time() - t0:.1f}s", flush=True)
        if not (err < 1e-2):
            raise SystemExit("[m10] the 256 B variant is not the board kernel any more -- stop")

    # ---- graphs
    flush = torch.empty(FLUSH_BYTES // 4, dtype=torch.float32, device=dev)
    fg, _ = capture(lambda: torch.sum(flush), warm=1)

    runs = []          # (bs, payload, mode, graph, choice)
    handles = {}
    for bs in args.bs:
        x, ids, topw, _ = gen_input(bs, args.seed, str(dev))
        touched = int(torch.unique(ids[ids < NLOCAL]).numel())
        lpair = int((ids < NLOCAL).sum().item())
        for p in K.M10_PAYLOADS:
            for m in K.M10_MODES:
                ch = choice(bs, p, m)
                g, out = capture(lambda c=ch, s=states[p]: K._fused(x, ids, topw, s, c, 0, NLOCAL))
                runs.append((bs, p, m, g))
                handles[(bs, p, m)] = out
        # a combine-only graph of the same shape, to report the GEMM part of the pipeline
        y = torch.empty((bs * 8, HD), dtype=torch.float32, device=dev)
        o = torch.empty((bs, HD), dtype=torch.bfloat16, device=dev)
        cg, _ = capture(lambda y=y, o=o: K._EXT.combine(ids, topw, y, states[256]["norm_w"], o, 0, NLOCAL,
                                                       True, states[256]["rdy"], 32))
        runs.append((bs, 0, "combine", cg))
        print(f"[m10] bs{bs}: {lpair} local pairs, {touched} touched experts, "
              f"{len([r for r in runs if r[0] == bs])} graphs", flush=True)

    for (_, _, _, g) in runs:                      # warm every graph (and its private pool)
        for _ in range(args.warmup):
            g.replay()
    torch.cuda.synchronize()

    times = {i: [] for i in range(len(runs))}
    evs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in runs]
    t0 = time.time()
    for rep in range(args.reps):
        order = range(len(runs)) if rep % 2 == 0 else range(len(runs) - 1, -1, -1)
        for i in order:
            fg.replay()                            # cold L2 before every replay
            e0, e1 = evs[i]
            e0.record()
            runs[i][3].replay()
            e1.record()
        torch.cuda.synchronize()
        for i in range(len(runs)):
            times[i].append(evs[i][0].elapsed_time(evs[i][1]) * 1e3)   # ms -> us
    print(f"[m10] {args.reps} interleaved rounds (ABCABC, reversed on odd rounds) in {time.time() - t0:.1f}s", flush=True)

    # ---- report
    med = {i: median(times[i]) for i in range(len(runs))}
    p10 = {i: sorted(times[i])[max(0, len(times[i]) // 10 - 1)] for i in range(len(runs))}
    idx = {(r[0], r[1], r[2]): i for i, r in enumerate(runs)}

    print("")
    print("[m10] times are CUDA-graph replays, cold L2 (256 MB read) before each, median of "
          f"{args.reps}; 192/160 B scales are GARBAGE by design (bytes and unpack only, output not checked)")
    verdict_rows = {}
    for bs in args.bs:
        comb = med[idx[(bs, 0, "combine")]]
        x, ids, topw, _ = gen_input(bs, args.seed, str(dev))
        touched = int(torch.unique(ids[ids < NLOCAL]).numel())
        base_full = med[idx[(bs, 256, "full")]]
        base_won = med[idx[(bs, 256, "wonly")]]
        print("")
        raw = times[idx[(bs, 256, "full")]]
        m0 = median(raw)
        mad = median([abs(x - m0) for x in raw]) / m0 * 1e2
        print(f"[m10] bs={bs}  touched experts={touched}  combine={comb:.2f} us  "
              f"(256 B full: median {m0:.2f} us, MAD {mad:.2f} %)")
        ref = BOARD_REF_US.get(bs)
        if ref:
            print(f"[m10] bs={bs}  board reference for this shape: {ref:.1f} us -> probe/board = {m0 / ref:.2f} "
                  f"(far from 1.0 means this is not the board kernel; the payload ratios stay comparable)")
        print(f"  {'payload':>8} {'unpack':>7} | {'wonly us':>9} {'p10':>7} {'/256':>7} | "
              f"{'full us':>8} {'p10':>7} {'/256':>7} | {'gemm us':>8} {'/256':>7} | {'GB/s':>7} {'bytes MB':>8}")
        for p in K.M10_PAYLOADS:
            w = med[idx[(bs, p, "wonly")]]
            f = med[idx[(bs, p, "full")]]
            fgemm = f - comb
            mb = touched * (PER_EXPERT_CODES + PER_EXPERT_SCALES * p / 256.0) / 1e6
            gbs = mb / max(fgemm, 1e-9) * 1e3          # MB / us = 1e12 B/s = 1000 GB/s
            verdict_rows[(bs, p)] = (f, f / base_full, fgemm, w, w / base_won, w - comb,
                                     (w - comb) / (base_won - comb))
            print(f"  {p:>{6}} B {'5b LUT' if p == 160 else 'bytes':>7} | {w:9.2f} {p10[idx[(bs, p, 'wonly')]]:7.2f} "
                  f"{w / base_won:7.4f} | {f:8.2f} {p10[idx[(bs, p, 'full')]]:7.2f} {f / base_full:7.4f} | "
                  f"{fgemm:8.2f} {fgemm / max(base_full - comb, 1e-9):7.4f} | {gbs:7.2f} {mb:8.1f}")

    # ---- the fixed rule
    print("")
    ok = True
    print("[m10] rule: ADOPT iff full(160 B + dummy unpack)/full(256 B) <= 0.9700 at BOTH bs, "
          "and wonly (GEMM only) confirms the bytes at both")
    for bs in args.bs:
        f160, rf, g160, w160, rw, wg160, rwg = verdict_rows[(bs, 160)]
        f192, rf192, g192, w192, rw192, wg192, rwg192 = verdict_rows[(bs, 192)]
        p = rf <= 0.97
        ok = ok and p
        print(f"[m10]   bs{bs}: full {be(verdict_rows[(bs, 256)][0])} -> {f160:.2f} us  ratio {rf:.4f}  "
              f"{'PASS' if p else 'FAIL'} (needs <= 0.9700)   | 6-bit column {rf192:.4f}   "
              f"| gemm-only {g160 / max(verdict_rows[(bs, 256)][2], 1e-9):.4f}")
        pw = rwg < 1.0
        ok = ok and pw
        print(f"[m10]   bs{bs}: wonly gemm {verdict_rows[(bs, 256)][5]:.2f} -> {wg160:.2f} us  ratio {rwg:.4f}  "
              f"{'byte effect visible' if pw else 'NO byte effect'} (needs < 1.0)")
    print(f"[m10] VERDICT {'ADOPT' if ok else 'DROP'}")


def be(v):
    return f"{v:.2f}"


if __name__ == "__main__":
    main()
