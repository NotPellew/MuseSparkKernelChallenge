"""Round 12 lab file 9 (judge check / H200 dev, never submit): cand_r12_frozen_c.py (F-c12) + an import-time paired
A/B of F-c12's routes against F-b12's routes (cand_r12_frozen_b.py = the board) on the scored shapes, in ONE process.

Why: the exact checks of the two files ran on different nodes (F-c12 bd62bb2d 2.157x vs F-b12 c33f3be0 2.184x / e36e6783
2.1505x); the unchanged bandwidth-bound shapes (full d16 / d32 / v16 / v32, identical SASS) moved 1-5 % between those
runs and swamp the small-shape gains. This lab times both route sets on the same node, same data, rotated, cold L2.
F-b12's routes, rebuilt inside F-c12's modules (every F-b12 kernel is compiled in F-c12):
  sliding d1  SL (16, 0, 8, 1, 1)          push            (F-c12: + UNR)
  full d1     SL (2, 0, 8, 66, 1, 1)       push + PIPE     (F-c12: n2/c132 push + PIPE + SW)
  sliding d16 SL (6, 0, 8, 1, 1)           push            (F-c12: + SW)
  sliding d32 SL (7, 0, 8, 1, 1)           push            (F-c12: + PIPE + SW)
  full v1     WV9 14848, no PW             (F-c12: PW = PDL from the blocked pre-kernel)
  sliding v16 / v32  WV9 with F-b12's _pre_kernel_r (accurate libdevice cos / sin; F-c12: compact RoPE --pf)
  controls (identical code in both files): sliding v1 (WV /d/f s33), full v16 (WV9 TU 15136 + merge_tu)
Per shape: paired replays (order rotates), 512 MB flush, fresh lengths / page table / qkv every replay, both outputs
reference-checked (bf16-q reference for SL routes, E4M3-q for WV / WV9) on every replay's first and a rotating
request. Prints per shape the medians, the paired ratio b12/c12 (> 1 = F-c12 faster) with a 95 % CI, bad counts, and a
score estimate: load ratios from the paired ratios applied to F-c12's per-shape judge us (check bd62bb2d), unchanged
shapes 1.0.
usage: python r12/mk_r12lab9.py cand_r12_frozen_c.py r12/cand_r12_lab9.py"""
import hashlib
import os
import re
import sys

base_p, out_p = sys.argv[1:3]
base = open(base_p).read()
assert hashlib.md5(base.encode()).hexdigest().startswith("c7ad9960") or "--any" in sys.argv, \
    "base is not F-c12 (cand_r12_frozen_c.py md5 c7ad9960)"
assert "_lab12i" not in base
here = os.path.dirname(os.path.abspath(__file__))
fb = open(os.path.join(os.path.dirname(here), "cand_r12_frozen_b.py")).read()
i = fb.index("@triton.jit\ndef _pre_kernel_r(")
j = fb.index("\n\n\n", i)
pre_b12 = fb[i:j].replace("def _pre_kernel_r(", "def _pre_kernel_rb12(")
assert "libdevice.cos(ang)" in pre_b12 and "fast_cosf" not in pre_b12

lab1 = open(os.path.join(here, "mk_r12lab1.py")).read()
t1 = lab1[lab1.index("tail = r'''") + len("tail = r'''"):lab1.index("\n'''\nsrc = ")]


def grab(name):
    m = re.search(r"\ndef " + name + r"\(.*?(?=\n\n\n)", t1, re.S)
    assert m, name
    return m.group(0).lstrip("\n")


helpers = "\n\n\n".join(grab(n) for n in ["_l12_lengths", "_l12_meta", "_l12_data", "_l12_refresh", "_l12_ref",
                                          "_l12_err", "_l12_capture", "_l12_med"]).replace("_l12_", "_l9h_")
old_q = "        q = q.to(FP8).float() * cfg[\"qk_scale_factor\"]\n"
assert helpers.count(old_q) == 1 and helpers.count("def _l9h_ref(data, bs):") == 1
helpers = helpers.replace(old_q, "        q = (q.to(FP8).float() if qf8 else q.float()) * cfg[\"qk_scale_factor\"]  # SL keeps q in f16\n")
helpers = helpers.replace("def _l9h_ref(data, bs):", "def _l9h_ref(data, bs, qf8=True):")

tail = r'''

# ======== appended (CHECK ONLY, never submit): round-12 lab 9 -- F-c12 routes vs F-b12 routes, paired (r12/mk_r12lab9.py)
# Everything above is cand_r12_frozen_c.py, unchanged. Nothing here is used by kernel_fn. Inert on other GPUs.
@@PRE_B12@@


def _pre_b12(data):
    """F-b12's _pre_r (the accurate libdevice cos / sin)."""
    cfg = data["config"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    tokens = cfg["batch"] * cfg["q_len"]
    st = _dev_state(qkv.device)
    q8 = torch.empty((tokens, hq, 64), dtype=FP8, device=qkv.device)
    _pre_kernel_rb12[(tokens,)](qkv, q8, data["k_cache"], data["v_cache"], data["cache_loc"], data["positions"],
                                data["k_scale"], data["v_scale"], _inv_freq(st, cfg["rope_theta"], qkv.device),
                                qkv.stride(1), RMS_EPS, HQ=hq, HKV=hkv, ROPE=bool(cfg["rope_theta"]),
                                HP2=_next_p2(hq + 2 * hkv), num_warps=4)
    return q8


def _run_wv9_b12(data, wc):
    """F-b12's WV9 route: the same config / merge, no PW (PDL pre-kernel), F-b12's pre-kernel."""
    global _pre_r, _R12_PW
    saved = (_pre_r, _R12_PW)
    try:
        _pre_r, _R12_PW = _pre_b12, {}
        return _run_wv9(data, wc)
    finally:
        _pre_r, _R12_PW = saved


@@HELPERS@@


# (tag, batch, ctx, q_len, spread, sliding, reps, F-b12 route or None = same as F-c12 (control))
_L9_SHAPES = [
    ("sd1", 1, 80000, 1, "fixed", True, 240, ("sl", (16, 0, 8, 1, 1))),
    ("fd1", 1, 80000, 1, "fixed", False, 160, ("sl", (2, 0, 8, 66, 1, 1))),
    ("sv16", 16, 80000, 8, "agentic", True, 160, ("wv9b12", None)),
    ("sd32", 32, 80000, 1, "agentic", True, 160, ("sl", (7, 0, 8, 1, 1))),
    ("fv1", 1, 80000, 8, "fixed", False, 160, ("wv9b12", None)),
    ("sd16", 16, 80000, 1, "agentic", True, 160, ("sl", (6, 0, 8, 1, 1))),
    ("sv32", 32, 80000, 8, "agentic", True, 120, ("wv9b12", None)),
    ("sv1", 1, 80000, 8, "fixed", True, 120, None),
    ("fv16", 16, 80000, 8, "agentic", False, 40, None),
]
# F-c12's exact check bd62bb2dc1af4b97, mean us per shape (load, sliding, full) and the load weights
_L9_US = {"d1": (10.41, 20.84), "d16": (13.29, 99.96), "d32": (16.42, 189.81), "v1": (14.03, 20.59),
          "v16": (17.99, 112.71), "v32": (21.25, 201.86)}
_L9_DEADLINE = 262.0


def _l9_ci(r):
    r = sorted(r)
    n = len(r)
    k = max(0, int(n / 2 - 0.98 * math.sqrt(n)))
    return r[n // 2], r[k], r[n - 1 - k]


def _lab12i(only=None, deadline=_L9_DEADLINE, reps_scale=1.0):
    t0 = time.time()
    dev = torch.device("cuda", torch.cuda.current_device())
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    ratios, ctl = {}, []
    for si, (tag, batch, ctx, length, spread, sliding, reps, b12) in enumerate(_L9_SHAPES):
        if only is not None and tag not in only:
            continue
        reps = max(4, int(reps * reps_scale))
        if time.time() - _IMPORT_T0 > deadline - 20:
            print(f"LAB12I skip {tag}: prepare budget", flush=True)
            continue
        try:
            data, gen, mp = _l9h_data(batch, ctx, length, spread, 1, 1.0, dev, 14100 + si, sliding)
            cfg = data["config"]
            route = _choice(cfg, data["page_table"].shape)
            if b12 is None:
                fb = lambda: kernel_fn(data)  # control: the same route twice
            elif b12[0] == "sl":
                fb = (lambda sc: (lambda: _run_sl(data, sc)))(b12[1])
            else:
                assert route[0] == "wv9", route
                fb = (lambda wc: (lambda: _run_wv9_b12(data, wc)))(route[1])
            qf8 = route[0] != "sl"
            fns = [("b12", fb), ("c12", lambda: kernel_fn(data))]
            gs, outs = [], []
            for name, f in fns:
                g_, o = _l9h_capture(f)
                gs.append(g_)
                outs.append(o)
            ts = [[], []]
            bad, errs = [0, 0], [0.0, 0.0]
            done = 0
            for r in range(reps):
                if time.time() - _IMPORT_T0 > deadline:
                    break
                if r > 0:
                    _l9h_refresh(data, gen, ctx, spread, mp)
                torch.cuda.synchronize()
                ev = []
                for k in range(2):
                    i = (k + r) % 2
                    a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    flush.sum()
                    a.record()
                    gs[i].replay()
                    e.record()
                    ev.append((i, a, e))
                torch.cuda.synchronize()
                for i, a, e in ev:
                    ts[i].append(a.elapsed_time(e) * 1e3)
                if r % 4 == 0:  # reference check of both routes (replay each again: the last order may differ)
                    sl_ = data["seq_lens"]
                    bs = sorted({0, int(sl_.argmax()), r % batch})
                    refs, kerr = _l9h_ref(data, bs, qf8)
                    for i in (0, 1):
                        gs[i].replay()
                        torch.cuda.synchronize()
                        err = _l9h_err(outs[i], refs)
                        errs[i] = max(errs[i], err if err == err else float("inf"))
                        if not (err <= 0.03 and kerr <= 0.08) or not bool(torch.isfinite(outs[i]).all()):
                            bad[i] += 1
                done += 1
            rat = [ts[0][q] / ts[1][q] for q in range(done)]
            med, lo, hi = _l9_ci(rat)
            if b12 is None:
                ctl.append(med)
            else:
                ratios[tag] = med
            print(f"LAB12I {tag} [{_fmt(route)}] n{done} | b12 {_l9h_med(ts[0]):.2f} b{bad[0]} e{errs[0]:.4f} | c12 "
                  f"{_l9h_med(ts[1]):.2f} b{bad[1]} e{errs[1]:.4f} | b12/c12 x{med:.4f} [{lo:.4f}, {hi:.4f}]"
                  f"{' (control: same code)' if b12 is None else ''}", flush=True)
            del gs, outs, data
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            import traceback

            print(f"LAB12I {tag} failed: {type(e).__name__}: {str(e)[:300]} | {traceback.format_exc().splitlines()[-3:]}", flush=True)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    del flush
    torch.cuda.empty_cache()
    # score estimate: each load's (46 x sliding + 16 x full) us with F-c12's judge us; F-b12 = c12 x the paired ratio
    lr = []
    for ld, (us_s, us_f) in _L9_US.items():
        c = 46 * us_s + 16 * us_f
        b = 46 * us_s * ratios.get("s" + ld, 1.0) + 16 * us_f * ratios.get("f" + ld, 1.0)
        lr.append(b / c)
    gm = math.exp(sum(math.log(x) for x in lr) / len(lr))
    print(f"LAB12I SCORE F-c12 / F-b12 (paired shapes, others 1.0): x{gm:.4f} | loads " +
          " ".join(f"{ld} x{x:.4f}" for ld, x in zip(_L9_US, lr)) + f" | controls {['%.4f' % c for c in ctl]}", flush=True)
    print(f"LAB12I done {time.time() - t0:.1f}s", flush=True)


if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
    try:
        _lab12i()
    except Exception as _e:  # noqa: BLE001
        print(f"LAB12I failed: {type(_e).__name__}: {str(_e)[:300]}", flush=True)
'''
tail = tail.replace("@@PRE_B12@@", pre_b12).replace("@@HELPERS@@", helpers)
src = base.rstrip("\n") + "\n" + tail
src = src.replace("# okc: problem=muse_attention_decode\n",
                  "# okc: problem=muse_attention_decode\n# r12 LAB-9 FILE (never submit): F-c12 + paired A/B of F-c12 vs F-b12 routes\n", 1)
open(out_p, "w").write(src)
print(f"wrote {out_p}: {len(src.splitlines())} lines, md5 {hashlib.md5(src.encode()).hexdigest()}")
