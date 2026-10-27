"""Fault injection for the DFL self-check's except branch (Kimi's BLOCKER on o10i, dev/research/kimi_presubmit_decode_o10i.md).
Runs the candidate's real _ms_setup / _ms_df_check with _ms_fused2 wrapped so that ONE DFL self-check call of the target
bucket raises after K1 launched (--where k1: via the after_k1 hook; --where combine: K1 and K2 launched, ext.combine
raises), i.e. before the combine kernel that resets the K1 release counters st["rdy"]. Then it reports the counters and
runs a victim DFL call (the table's bucket-32 DFL entry, fresh routing) against the same kernels with DF off. With the
slow-producer copy (o13/make_o10j_slowhook.py) a stale count lets K2 read `inter` early: the old handler gives a wrong
result (Kimi: rel L2 0.43), the fixed one is exact. Each trial re-arms the fault through the real _ms_df_check.
PASS = counters all zero after the handler AND the victim call matches the DF-off reference (rel L2 < 1e-3; NaN fails).
The victim's free allocator blocks are NaN-poisoned first, so a K2 that reads `inter` early cannot be masked by stale-but-correct values.
usage (under dev/gpurun): python o13/fault_inject_o10j.py <cand.py> [--where k1|combine] [--bucket 128] [--trials 3]
       [--victim 32] [--control]   (--control: no injection, the normal path must leave zero counters and pass)"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import local_check as lc  # noqa: E402
import reference  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cand")
ap.add_argument("--where", default="k1", choices=["k1", "combine"])
ap.add_argument("--bucket", type=int, default=128)
ap.add_argument("--victim", type=int, default=32)
ap.add_argument("--trials", type=int, default=3)
ap.add_argument("--control", action="store_true")
args = ap.parse_args()

mod = lc.load_module(args.cand)
weights = reference.generate_weights(reference.WEIGHTS_SEED)
real_fused2 = mod._ms_fused2
armed = {"on": False, "fired": 0}


class _Boom(RuntimeError):
    pass


class _ExtProxy:
    """ext whose combine raises (after K1 and K2 launched)."""

    def __init__(self, ext):
        self._ext = ext

    def __getattr__(self, n):
        if n == "combine":
            def boom(*a, **k):
                raise _Boom("injected before combine")
            return boom
        return getattr(self._ext, n)


def wrapped(x, ids, topw, state, choice, lstart, lcount, after_k1=None, k1pdl=False):
    b = args.bucket
    sizes = {b, max(1, (3 * b) // 4)}
    is_dfl_call = (mod._ms_dfl(choice[4]) and mod._ms_is_dfl(choice[0]) and mod._ms_is_dfl(choice[2])
                   and mod._ms_smem_ok(choice[0], x.shape[0]) and mod._ms_smem_ok(choice[2], x.shape[0]))
    if armed["on"] and after_k1 is None and x.shape[0] in sizes and is_dfl_call:
        armed["on"] = False
        armed["fired"] += 1
        if args.where == "k1":
            def boom():
                raise _Boom("injected after K1")
            return real_fused2(x, ids, topw, state, choice, lstart, lcount, boom, k1pdl)
        real_ext = mod._ms_EXT
        mod._ms_EXT = _ExtProxy(real_ext)
        try:
            return real_fused2(x, ids, topw, state, choice, lstart, lcount, after_k1, k1pdl)
        finally:
            mod._ms_EXT = real_ext
    return real_fused2(x, ids, topw, state, choice, lstart, lcount, after_k1, k1pdl)


mod._ms_fused2 = wrapped
HD = mod._ms_HD


def rdy_stats(st):
    r = st["rdy"].cpu()
    return int((r != 0).sum()), int(r.abs().sum())


def victim(st, seed):
    """DFL entry of the victim bucket vs the same kernels with DF off, fresh synthetic routing at the bucket's size."""
    bs = args.victim
    ch = st["table"][args.victim]
    assert mod._ms_dfl(ch[4]), "victim bucket is not DFL in the table (DF-off already?)"
    off = tuple(ch[:4]) + (1,) + tuple(ch[5:])
    dev = st["norm_w"].device
    g = torch.Generator(device=dev).manual_seed(9000 + seed)
    x = (torch.randn((bs, HD), generator=g, device=dev) * 0.5).to(torch.bfloat16)
    perm = torch.argsort(torch.rand((bs, mod.N_EXPERTS), generator=g, device=dev), dim=1)[:, :mod.TOP_K]
    lids = torch.where(perm < mod.LOCAL_EXPERTS, perm, torch.full_like(perm, -1)).to(torch.int32).contiguous()
    tw = torch.rand((bs, mod.TOP_K), generator=g, device=dev).float().contiguous()
    torch.cuda.synchronize()
    before = rdy_stats(st)
    ref = real_fused2(x, lids, tw, st, off, 0, mod.LOCAL_EXPERTS)   # DF off: neither polls nor resets the counters
    torch.cuda.synchronize()
    mid = rdy_stats(st)
    # the DFL call's torch.empty buffers (inter bf16, y fp32, out bf16) would otherwise reuse the reference call's freed blocks,
    # which hold the right values: fill every free block of those sizes with NaN, so an early read is visible
    junk = [torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=dev) for _ in range(4)]
    junk += [torch.empty((bs * 8, HD), dtype=torch.float32, device=dev) for _ in range(4)]
    junk += [torch.empty((bs, HD), dtype=torch.bfloat16, device=dev) for _ in range(4)]
    for j in junk:
        j.fill_(float("nan"))
    del junk
    got = real_fused2(x, lids, tw, st, ch, 0, mod.LOCAL_EXPERTS)    # the victim DFL call
    torch.cuda.synchronize()
    err = float((got.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-12))
    return err, before, mid, rdy_stats(st)


ok_all = True
st = None
dfl_entry = None
for t in range(args.trials):
    armed["fired"] = 0
    armed["on"] = not args.control
    if st is None:
        st = mod._ms_setup(weights)   # runs the real _ms_df_check; the fault fires inside it
        assert st is not None, "_ms_setup failed"
        cur = st["table"][args.bucket]   # DF-off after a fault; the DFL entry in the control run
        dfl_entry = tuple(cur[:4]) + (mod._ms_DEFAULTS[args.bucket][4],) + tuple(cur[5:])
    else:
        # re-arm through the real self-check: put the target bucket's DFL entry back and run the real _ms_df_check again
        st["table"][args.bucket] = dfl_entry
        mod._ms_df_check(st)
    nz, sm = rdy_stats(st)
    tbl_dfl = bool(mod._ms_dfl(st["table"][args.bucket][4]))
    fired = armed["fired"]
    err, before, mid, after = victim(st, t)
    good = (nz == 0) and err < 1e-3 and (args.control or (fired == 1 and not tbl_dfl))
    ok_all &= good
    print(f"trial {t}: fault_fired={fired} bucket{args.bucket}_still_dfl={tbl_dfl} | after handler: nonzero_counters={nz}/32 sum={sm}"
          f" | victim T{args.victim} DFL vs DF-off rel_L2={err:.3e} | rdy before/mid/after victim = {before}/{mid}/{after}"
          f" -> {'PASS' if good else 'FAIL'}", flush=True)
print(f"{os.path.basename(args.cand)} where={args.where} control={args.control}: " + ("ALL PASS" if ok_all else "FAILED"), flush=True)
sys.exit(0 if ok_all else 1)
