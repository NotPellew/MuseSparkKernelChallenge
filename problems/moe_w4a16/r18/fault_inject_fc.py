"""Fault injection for _validate_table's except branch (decode o10i review, Kimi BLOCKER; the MoE copy of the pattern).
After prepare(), re-runs the candidate's real _validate_table with _fused wrapped so that ONE DFL validation call of the
last-validated DF-active bucket (the table is reordered so it is last) raises after K1 launched (--where k1: the second ext.gemm raises, K2 never launches) or before the
combine kernel (--where combine: K1 and K2 launched), i.e. before the combine that resets the K1 release counters
state["rdy"]. Then it reports the counters and runs a victim DFL call (another DF-active bucket, fresh routing) against
the same kernels with DF off; the free allocator blocks of the victim's buffers are NaN-poisoned first, so a K2 that reads
`inter` early (stale counts) cannot be masked by stale-but-correct values. With a slow-producer copy (r18/rev/make_hooked.py
+ MOE_REVSLOW=1: every 5th DFL K1 CTA sleeps 40 us per task) the early read is also timing-visible.
PASS = counters all zero after _validate_table AND the victim matches the DF-off result (rel L2 < 1e-3; NaN fails).
usage (from problems/moe_w4a16, under dev/gpurun): MOE_REVSLOW=1 python r18/fault_inject_fc.py <hooked cand.py>
       [--where k1|combine] [--trials 3] [--control]"""
import argparse
import os
import sys

import torch

PROB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROB)
sys.path.insert(0, os.path.join(PROB, "r18", "rev"))
import harness_local as H  # noqa: E402
from routings import make_input  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cand")
ap.add_argument("--where", default="k1", choices=["k1", "combine"])
ap.add_argument("--trials", type=int, default=3)
ap.add_argument("--control", action="store_true")
args = ap.parse_args()

mod = H.load_module(args.cand)
weights = H.local_weights()
state = mod.prepare({k: v.clone() for k, v in weights.items()})
assert state["mode"] == "fused", state["mode"]
torch.cuda.synchronize()
dev = state["norm_w"].device
real_fused = mod._fused


class _Boom(RuntimeError):
    pass


def df_active(ch, bs):
    v1, _c1, v2, _c2, pdl = ch[:5]
    return bool(v1 >= 0 and mod._dfl(pdl) and not mod._knobs(ch)[-1] and state["sf_fast"]
                and mod._smem_ok(v1, bs) and mod._smem_ok(v2, bs))


active = [b for b, ch in state["table"].items() if df_active(ch, b)]
print(f"table order {list(state['table'])}; DF-active buckets here: {active}", flush=True)
assert len(active) >= 2, "need two DF-active buckets (one to fault, one as the victim)"
target, victim_b = active[-1], active[0]
# validate the faulty bucket LAST (as on the H200, where bucket 1024 is the last DFL bucket): on this sm_120 box the buckets after
# it fall back to fallback3 with df still set, and their combine would clear the stale counters by accident
table0 = {b: ch for b, ch in state["table"].items() if b != target}
table0[target] = state["table"][target]
armed = {"on": False, "fired": 0}


class _ExtProxy:
    def __init__(self, ext, where):
        self._ext, self._where, self._n = ext, where, 0

    def __getattr__(self, n):
        if n == "gemm" and self._where == "k1":
            def gemm(*a, **k):
                self._n += 1
                if self._n == 2:   # K1 launched, K2 not
                    raise _Boom("injected after K1")
                return self._ext.gemm(*a, **k)
            return gemm
        if n == "combine" and self._where == "combine":
            def boom(*a, **k):
                raise _Boom("injected before combine")
            return boom
        return getattr(self._ext, n)


def wrapped(x, ids, topw, st, choice, lstart, lcount):
    if armed["on"] and x.shape[0] == target and df_active(choice, x.shape[0]):
        armed["on"] = False
        armed["fired"] += 1
        real_ext = mod._EXT
        mod._EXT = _ExtProxy(real_ext, args.where)
        try:
            return real_fused(x, ids, topw, st, choice, lstart, lcount)
        finally:
            mod._EXT = real_ext
    return real_fused(x, ids, topw, st, choice, lstart, lcount)


def rdy_stats():
    r = state["rdy"].cpu()
    return int((r != 0).sum()), int(r.abs().sum())


def victim(seed):
    bs = victim_b
    ch = state["table"][victim_b]
    assert mod._dfl(ch[4]), "victim bucket is DF-off already"
    off = tuple(ch[:4]) + (1,) + tuple(ch[5:])   # same kernels, DF off
    d = make_input(bs, "normal", 5000 + seed)
    x, ids, topw = d["hidden_states"].contiguous(), d["topk_ids"].to(torch.int32).contiguous(), d["topk_weights"].float().contiguous()
    torch.cuda.synchronize()
    before = rdy_stats()
    ref = real_fused(x, ids, topw, state, off, 0, 32)
    torch.cuda.synchronize()
    mid = rdy_stats()
    junk = [torch.empty((bs * 8, mod.HD), dtype=torch.bfloat16, device=dev) for _ in range(4)]
    junk += [torch.empty((bs * 8, mod.HD), dtype=torch.float32, device=dev) for _ in range(4)]
    junk += [torch.empty((bs, mod.HD), dtype=torch.bfloat16, device=dev) for _ in range(4)]
    for j in junk:
        j.fill_(float("nan"))
    del junk
    got = real_fused(x, ids, topw, state, ch, 0, 32)
    torch.cuda.synchronize()
    err = float((got.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-12))
    return err, before, mid, rdy_stats()


mod._fused = wrapped
ok_all = True
for t in range(args.trials):
    state["table"].clear()
    state["table"].update(table0)
    armed["fired"], armed["on"] = 0, not args.control
    mod._validate_table(state, weights)       # the real function, real except branch
    torch.cuda.synchronize()
    nz, sm = rdy_stats()
    tgt_dfl = bool(mod._dfl(state["table"][target][4]))
    fired = armed["fired"]
    err, before, mid, after = victim(t)
    good = nz == 0 and err < 1e-3 and (args.control or (fired == 1 and not tgt_dfl))
    ok_all &= good
    print(f"trial {t}: fault_fired={fired} bucket{target}_still_dfl={tgt_dfl} | after _validate_table: nonzero_counters={nz}/32 sum={sm}"
          f" | victim bucket {victim_b} DFL vs DF-off rel_L2={err:.3e} | rdy before/mid/after victim = {before}/{mid}/{after}"
          f" -> {'PASS' if good else 'FAIL'}", flush=True)
print(f"{os.path.basename(args.cand)} where={args.where} control={args.control}: " + ("ALL PASS" if ok_all else "FAILED"), flush=True)
sys.exit(0 if ok_all else 1)
