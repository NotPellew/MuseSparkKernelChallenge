"""W2 lab: cand_r12_frozen_c.py + --ptf (sliding verify B1 = WV variant 19) + an import-time paired A/B
of variant 3 (today's route) vs variant 19. Judge-like replays: fresh inputs, 512 MB flush, rotated
order, every replay reference-checked (E4M3 q, the WV route's precision) and bitwise vs variant 3.
The lab runs at import on sm_90, inside the prepare window, before tests and timing. Never submit.

usage: python r13/mk_w2lab.py <base.py> <out.py>
"""
import hashlib
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mk_w2 import apply_ptf  # noqa: E402

base_p, out_p = sys.argv[1:3]
base = apply_ptf(open(base_p).read())
assert "if (!NOFC) fence_async_smem();" in base

lab1 = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "r12", "mk_r12lab1.py")).read()
t1 = lab1[lab1.index("tail = r'''") + len("tail = r'''"):lab1.index("\n'''\nsrc = ")]


def grab(name):
    m = re.search(r"\ndef " + name + r"\(.*?(?=\n\n\n)", t1, re.S)
    assert m, name
    return m.group(0).lstrip("\n")


helpers = "\n\n\n".join(grab(n) for n in [
    "_l12_lengths", "_l12_meta", "_l12_data", "_l12_refresh", "_l12_ref", "_l12_err", "_l12_capture", "_l12_med",
])
# WV quantizes q to E4M3. Keep the E4M3-q reference (do not switch it to bf16).
assert "q = q.to(FP8).float() * cfg[\"qk_scale_factor\"]" in helpers

tail = r'''

# ======== appended (CHECK ONLY, never submit): W2 in-prepare paired A/B, sliding verify
# kernel_fn's sliding-v1 route is variant 19 (page-table loads before the FUSE q prologue).
# The replay below compares that launch with variant 3, today's route, on the same inputs.
import hashlib as _w2_hashlib  # noqa: E402


@@HELPERS@@


# (tag, batch, ctx, q_len, spread, sliding, page, kvs, reps). sv1 is the scored route. The others are the
# same kernel on nearby shapes (v2, page 64, kv_scale 1/64): not all of them are the production route.
_W2_SHAPES = [
    ("sv1", 1, 80000, 8, "fixed", True, 1, 1.0, 48),
    ("sv2", 2, 80000, 8, "agentic", True, 1, 1.0, 20),
    ("sv1p64", 1, 80000, 8, "fixed", True, 64, 1.0, 12),
    ("sv1kv", 1, 80000, 8, "fixed", True, 1, 0.015625, 12),
]
_W2_DEADLINE = 262.0  # s after import start (the judge's prepare limit is 300 s)


def _lab_w2(only=None, deadline=_W2_DEADLINE, reps_scale=1.0, reps_override=None):
    """Paired cold replays of WV variant 3 vs variant 19. ratio is median(ptf/base) of the raw graph times."""
    t0 = time.time()
    dev = torch.device("cuda", torch.cuda.current_device())
    if _wv_module() is None:
        print(f"LABW2 no wv module: {_WV.get('err')}", flush=True)
        return
    try:
        src = open(__file__).read()
    except OSError:
        src = ""
    print(f"LABW2 start md5 {_w2_hashlib.md5(src.encode()).hexdigest()[:12]}", flush=True)
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    nbad_all = 0
    for si, (tag, batch, ctx, length, spread, sliding, page, kvs, reps) in enumerate(_W2_SHAPES):
        if only is not None and tag not in only:
            continue
        reps = reps_override if reps_override is not None else max(4, int(reps * reps_scale))
        if time.time() - _IMPORT_T0 > deadline - 25:
            print(f"LABW2 skip {tag}: prepare budget", flush=True)
            continue
        try:
            data, gen, mp = _l12_data(batch, ctx, length, spread, page, kvs, dev, 14000 + si, sliding)
            route = _choice(data["config"], data["page_table"].shape)
            fns = [("base", lambda: _run_wv(data, (33, 3))), ("ptf", lambda: _run_wv(data, (33, 19)))]
            gs, outs = [], []
            for _, fn in fns:
                g, o = _l12_capture(fn)
                gs.append(g)
                outs.append(o)
            ts = [[], []]
            bad = [0, 0]
            errs = [0.0, 0.0]
            ndiff = 0
            dmax = 0.0
            done = 0
            for r in range(reps):
                if time.time() - _IMPORT_T0 > deadline:
                    break
                if r > 0:
                    _l12_refresh(data, gen, ctx, spread, mp)
                torch.cuda.synchronize()
                ev = []
                for k in range(2):
                    i = (k + r) % 2  # rotate which launch goes first
                    a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    flush.sum()
                    a.record()
                    gs[i].replay()
                    e.record()
                    torch.cuda.synchronize()
                    ev.append((i, a, e))
                for i, a, e in ev:
                    ts[i].append(a.elapsed_time(e) * 1e3)
                sl_ = data["seq_lens"]
                bs = list(range(batch)) if r == 0 else sorted({int(sl_.argmax()), r % batch})
                refs, kerr = _l12_ref(data, bs)
                for i in range(2):
                    err = _l12_err(outs[i], refs)
                    errs[i] = max(errs[i], err if err == err else float("inf"))
                    if not (err <= 0.03 and kerr <= 0.08) or not bool(torch.isfinite(outs[i]).all()):
                        bad[i] += 1
                nd = int((outs[1].view(torch.int16) != outs[0].view(torch.int16)).sum().item())
                ndiff = max(ndiff, nd)
                if nd:
                    d = float((outs[1].float() - outs[0].float()).abs().max())
                    dmax = max(dmax, d)
                done += 1
            nbad_all += bad[0] + bad[1]
            ratios = sorted(ts[1][r] / ts[0][r] for r in range(done)) if done else [float("nan")]
            dus = sorted(ts[0][r] - ts[1][r] for r in range(done)) if done else [float("nan")]
            med = [_l12_med(t) for t in ts]
            ratio = ratios[len(ratios) // 2]
            print(
                f"LABW2 {tag} [{_fmt(route)}] n{done} | base {med[0]:.2f}us b{bad[0]} e{errs[0]:.4f} | "
                f"ptf {med[1]:.2f}us b{bad[1]} e{errs[1]:.4f} | ratio {ratio:.4f} dus {_l12_med(dus):.3f}us "
                f"ndiff {ndiff} dmax {dmax:.3e}",
                flush=True,
            )
            del gs, outs, data, fns
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            import traceback

            print(f"LABW2 {tag} failed: {type(e).__name__}: {str(e)[:300]} | "
                  f"{traceback.format_exc().splitlines()[-3:]}", flush=True)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    del flush
    torch.cuda.empty_cache()
    print(f"LABW2 done {time.time() - t0:.1f}s (import +{time.time() - _IMPORT_T0:.0f}s), bad replays {nbad_all}",
          flush=True)


if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
    try:
        _lab_w2()
    except Exception as _e:  # noqa: BLE001
        print(f"LABW2 failed: {type(_e).__name__}: {str(_e)[:300]}", flush=True)
'''
tail = tail.replace("@@HELPERS@@", helpers)
src = base.rstrip("\n") + "\n" + tail
src = src.replace(
    "# okc: problem=muse_attention_decode\n",
    "# okc: problem=muse_attention_decode\n# r13 W2 LAB (never submit): sliding v1 page-table hoist, in-prepare paired A/B\n",
    1,
)
assert src.count("if (!NOFC) fence_async_smem();") == 1
assert "wv_kernel_ptf" in src and "variant 19" in src
open(out_p, "w").write(src)
print(f"wrote {out_p}: {len(src.splitlines())} lines, md5 {hashlib.md5(src.encode()).hexdigest()}")
