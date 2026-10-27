"""Correctness of muse_moe against the problem's reference.py (the judge's check: relative L2 <= 1.5% overall and 5x per row,
no NaN/Inf), eager and under CUDA-graph replay on fresh inputs after a cold-L2 read, with the release counters required to be zero
after every call.

  --set tests        the 5 judge tests of TASK.md (bs 4, 33, 257, 128 skewed, 1)
  --set scored       the 6 scored shapes (bs 1, 16, 32, 8, 128, 256)
  --set boundary     one size on each side of every dispatch boundary, normal + skewed
  --set adversarial  hot1 / hot4 / all8 / sparse1 / nolocal / dup routings (hot experts with many tokens, no local pair, duplicated experts)
  --set chunked      bs 1100 and 2049 (1024-token chunks + a tail)
  --set forced       every kernel pair of the package, forced onto sizes where it fits the card (portable, generic-scale, the
                     dequant-once a4 pair at bs <= 34); a bank with subnormal block scales (detected at repack -> generic-scale kernels)
  --set fallback     the fallback plumbing (unsupported input -> callable) and the error path (L1: counters zeroed)
  --set streams      L2: two chains in flight at once on two streams, each with its own Workspace (counters), outputs bit-identical to serial runs
  --set all
The local card is sm_120 (99 KB dynamic shared memory per block): the dequant-once a4 K1 (buckets 256-1024, bs >= 182) needs more
above bs 34, so there the portable pair runs locally ("plan" is printed per shape); what runs only on an H200 is listed in README 7.

usage: dev/gpurun .venv-judge/bin/python -I dev/upstream/moe_w4a16/tests/test_correctness.py [--set all] [--seed 11] [--replays 3]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]

import torch

import common as C
from muse_moe import MuseMoE, Workspace, build, dispatch

ap = argparse.ArgumentParser()
ap.add_argument("--set", default="all", choices=["tests", "scored", "boundary", "adversarial", "chunked", "forced", "fallback", "streams", "all"])
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--replays", type=int, default=3)
args = ap.parse_args()

t0 = time.time()
w = C.local_weights()
mw = C.moe_weights(w)
moe = MuseMoE(mw)
assert moe.ext is not None, build.info()
print(f"[env] {torch.cuda.get_device_name()} sm_{build.capability()[0]}{build.capability()[1]}  build: {build.info()}  "
      f"smem opt-in {moe.dev.smem_max} B  sf_fast={mw.sf_fast}  setup {time.time() - t0:.0f}s", flush=True)

n_ok = n_bad = 0
failures = []


def report(label, ok, msg, plan=""):
    global n_ok, n_bad
    n_ok += ok
    n_bad += (not ok)
    if not ok:
        failures.append(label)
    print(f"{'PASS' if ok else 'FAIL'}  {label:34s} {plan:42s} {msg}", flush=True)


def shapes(which):
    out = []
    if which in ("tests", "all"):
        out += [(bs, d, "adv") for bs, d in C.TESTS]
    if which in ("scored", "all"):
        out += [(bs, d, "adv") for bs, d in C.SCORED]
    if which in ("boundary", "all"):
        out += [(bs, d, "adv") for bs in C.BOUNDARY if bs <= 1024 for d in ("normal", "skewed")]
    if which in ("adversarial", "all"):
        out += [(bs, d, "adv") for d in ("hot1", "hot4", "all8", "sparse1", "nolocal", "dup") for bs in (1, 8, 33, 129, 257)]
    if which in ("chunked", "all"):
        out += [(1100, "normal", "adv"), (2049, "skewed", "adv")]
    return out


seen = set()
for bs, dist, _ in shapes(args.set):
    if (bs, dist) in seen:
        continue
    seen.add((bs, dist))
    e = moe.plan(min(bs, dispatch.BS_CHUNK))
    ok, msg = C.run_case(moe, w, bs, dist, args.seed + bs, replays=args.replays)
    report(f"bs {bs} {dist}", ok, msg, f"{e.k1}+{e.k2}" + (f" FL{e.dfl}" if e.dfl else ""))

if args.set in ("forced", "all"):
    # every kernel pair, forced (monkeypatching the plan, as the reviews' forced-a4 runs did)
    forced = [(f"table[{b}]", e) for b, e in dispatch.TABLE.items()] + [("portable", dispatch.PORTABLE),
              ("genscale", dispatch.Entry("k1_genscale", "k2_genscale", 2, 2, 0)),
              ("a4 pair forced", dispatch.TABLE[256])]
    orig = moe.plan
    for label, e in forced:
        for bs in (1, 5, 8, 33, 34, 100, 129, 257):
            if not (moe.dev.smem_ok(e.k1, bs) and moe.dev.smem_ok(e.k2, bs)):
                print(f"skip  {label} bs {bs}: does not fit this card's shared memory ({moe.dev.smem_max} B) - judge-only", flush=True)
                continue
            moe.plan = lambda b, e=e: e
            ok, msg = C.run_case(moe, w, bs, "normal" if bs != 129 else "skewed", args.seed + 7 * bs, replays=2)
            report(f"forced {label} bs {bs}", ok, msg, f"{e.k1}+{e.k2}")
    moe.plan = orig
    # the dataflow kill switch: the DFL kernel binaries with the run-time flag off (K2 executes griddepcontrol.wait, K3 leaves the counters alone)
    moe_nodf = MuseMoE(mw, workspace=moe.ws, dataflow=False)
    for bs in (3, 8, 16, 33, 128, 181):
        e = moe_nodf.plan(bs)
        ok, msg = C.run_case(moe_nodf, w, bs, "normal" if bs != 128 else "skewed", args.seed + 3 * bs, replays=2)
        report(f"dataflow=False bs {bs}", ok and e.dfl == 0, msg, f"{e.k1}+{e.k2} FL{e.dfl}")
    # a bank with subnormal / negative block scales: the repack detects it and the generic-scale kernels must be exact.
    # Expert 3's W2 scales are random subnormals (1..7), expert 5's W13 scales are random bytes (any sign, any exponent, no NaN):
    # the post-expert RMSNorm makes an expert's output scale-invariant, so a wrong decode of these scales is fully visible.
    g = torch.Generator(device="cuda").manual_seed(99)
    w_bad = dict(w)
    w_bad["w2_sf"] = w["w2_sf"].clone()
    w_bad["w13_sf"] = w["w13_sf"].clone()
    sub = torch.randint(1, 8, w_bad["w2_sf"][3].shape, generator=g, device="cuda", dtype=torch.uint8)
    w_bad["w2_sf"].view(torch.uint8)[3] = sub
    rnd = torch.randint(0, 256, w_bad["w13_sf"][5].shape, generator=g, device="cuda", dtype=torch.uint8)
    rnd = torch.where((rnd & 0x7F) == 0x7F, torch.full_like(rnd, 0x38), rnd)
    w_bad["w13_sf"].view(torch.uint8)[5] = rnd
    mw_bad = C.moe_weights(w_bad)
    moe_bad = MuseMoE(mw_bad, workspace=moe.ws)
    assert not mw_bad.sf_fast, "subnormal / negative scales must be detected by the repack"
    for bs, dist in ((3, "all8"), (33, "all8"), (130, "all8"), (33, "normal")):
        e = moe_bad.plan(bs)
        ok, msg = C.run_case(moe_bad, w_bad, bs, dist, args.seed + bs, replays=2)
        report(f"subnormal-scale bank bs {bs} {dist}", ok and e.k1 == "k1_genscale", msg, f"{e.k1}+{e.k2}")
    # negative control: the fast scale path on that bank must NOT pass (the detection is what makes the fast kernels safe)
    mw_bad.sf_fast = True
    ok, msg = C.run_case(moe_bad, w_bad, 33, "all8", args.seed, replays=0, graph=False)
    report("control: fast kernels on such scales FAIL the check", not ok, msg, "(a FAIL of the check is the expected outcome)")
    mw_bad.sf_fast = False
    del moe_bad, mw_bad, w_bad

if args.set in ("fallback", "all"):
    calls = []

    def standin(x, ids, tw):
        calls.append(tuple(x.shape))
        return torch.zeros(x.shape, dtype=torch.bfloat16, device=x.device)

    m2 = MuseMoE(mw, fallback=standin, workspace=moe.ws)
    d = C.make_input(16, "normal", 5)
    r = m2(d["hidden_states"].float(), d["topk_ids"], d["topk_weights"])            # not bf16 -> fallback
    r2 = m2(d["hidden_states"][:, :4000], d["topk_ids"], d["topk_weights"])          # wrong width -> fallback
    r3 = m2(d["hidden_states"], d["topk_ids"][:, :4], d["topk_weights"][:, :4])      # top-k != 8 -> fallback
    report("fallback plumbing", len(calls) == 3, f"{len(calls)} of 3 unsupported inputs went to the fallback")
    try:
        MuseMoE(mw)(d["hidden_states"].float(), d["topk_ids"], d["topk_weights"])
        report("no fallback -> error", False, "no exception")
    except ValueError:
        report("no fallback -> error", True, "ValueError as specified")
    z = m2(d["hidden_states"][:0], d["topk_ids"][:0], d["topk_weights"][:0])
    report("bs 0", tuple(z.shape) == (0, 4096), f"shape {tuple(z.shape)}")
    # L1: an aborted chain (K1 launched, K2 fails) must leave the counters at zero
    m3 = MuseMoE(mw, workspace=moe.ws)
    d = C.make_input(33, "normal", 6)
    orig_k2 = m3._launch_k2

    def broken_k2(*a, **k):
        raise RuntimeError("injected K2 launch failure")

    m3._launch_k2 = broken_k2
    pre = int(moe.ws.rdy.abs().sum())
    try:
        m3(d["hidden_states"], d["topk_ids"], d["topk_weights"])
    except RuntimeError:
        pass
    torch.cuda.synchronize()
    post = int(moe.ws.rdy.abs().sum())
    report("L1: counters zero after an aborted chain", pre == 0 and post == 0, f"before {pre}, after {post}")
    # negative control: without the reset the K1 releases remain
    m3._launch_k2 = broken_k2
    m3.ws.reset = lambda: None
    try:
        m3(d["hidden_states"], d["topk_ids"], d["topk_weights"])
    except RuntimeError:
        pass
    torch.cuda.synchronize()
    dirty = int(moe.ws.rdy.abs().sum())
    report("control: counters stay dirty without the L1 reset", dirty > 0, f"counters sum {dirty} (expected > 0)")
    moe.ws.rdy.zero_()
    torch.cuda.synchronize()

if args.set in ("streams", "all"):
    sA, sB = torch.cuda.Stream(), torch.cuda.Stream()
    mA = MuseMoE(mw, workspace=Workspace(mw.device))
    mB = MuseMoE(mw, workspace=Workspace(mw.device))
    for bs, dist in ((8, "normal"), (33, "skewed"), (130, "normal"), (1, "normal"), (257, "normal")):
        dA, dB = C.make_input(bs, dist, 31 + bs), C.make_input(bs, dist, 77 + bs)
        refA = mA(dA["hidden_states"], dA["topk_ids"], dA["topk_weights"]).clone()      # serial references (the kernels are deterministic)
        refB = mB(dB["hidden_states"], dB["topk_ids"], dB["topk_weights"]).clone()
        torch.cuda.synchronize()
        bad_iters = 0
        for it in range(40):
            sA.wait_stream(torch.cuda.current_stream()); sB.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(sA):
                oA = mA(dA["hidden_states"], dA["topk_ids"], dA["topk_weights"])
            with torch.cuda.stream(sB):
                oB = mB(dB["hidden_states"], dB["topk_ids"], dB["topk_weights"])
            torch.cuda.synchronize()
            bad_iters += (not torch.equal(oA.view(torch.int16), refA.view(torch.int16))) + (not torch.equal(oB.view(torch.int16), refB.view(torch.int16)))
            bad_iters += int(mA.ws.rdy.abs().sum() + mB.ws.rdy.abs().sum()) != 0
        report(f"two streams, two workspaces, bs {bs}", bad_iters == 0, f"40 concurrent iterations, {bad_iters} mismatches / dirty counters",
               f"{mA.plan(bs).k1}")

print(f"\n{n_ok} passed, {n_bad} failed  ({time.time() - t0:.0f}s){'  FAILED: ' + ', '.join(failures) if failures else ''}")
sys.exit(1 if n_bad else 0)
