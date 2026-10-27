"""Round 12 lab file 8 (H200 dev / check, never submit): <base> + an import-time lab of a compact RoPE in WV9's Triton
pre-kernel. ncu (H200 job 0045): _pre_kernel_r at sliding verify B16 is 1,608 SASS instr, no_instruction 36 % + imc 14 % of the
stall samples -- the inlined libdevice cos / sin (accurate, with slow-path branches) dominate the code. _pre_kernel_rf = the same
kernel with the angle reduced to [-pi, pi] in fp64 (fma(-rint(a / 2pi), 2pi, a), a = the fp32 product pos * invf as before) and
libdevice.fast_cosf / fast_sinf -- the math SL already ships for sliding q and the new K rows (norm_rope8). Variants: the WV9 route
with _pre_kernel_rf (PF), the pre-kernels alone (diagnostics), and the byte difference of q8 / the new cache rows vs _pre_kernel_r.
usage: python r12/mk_r12lab8.py <base.py> <out.py>"""
import hashlib
import os
import re
import sys

base_p, out_p = sys.argv[1:3]
base = open(base_p).read()
assert "_lab12f" not in base
i = base.index("@triton.jit\ndef _pre_kernel_r(")
j = base.index("\n\n\n", i)
pk = base[i:j]
old = ("        cs = libdevice.cos(ang)[None, :]\n        sn = libdevice.sin(ang)[None, :]\n")
assert pk.count(old) == 1
pf = pk.replace("def _pre_kernel_r(", "def _pre_kernel_rf(").replace(old, (
    "        a64 = ang.to(tl.float64)  # r12 PF: reduce to [-pi, pi] in fp64, then the fast (MUFU) sin / cos, as SL's norm_rope8\n"
    "        inv2pi = tl.full([32], 0.15915494309189535, tl.float64)\n"
    "        twopi = tl.full([32], 6.283185307179586, tl.float64)\n"
    "        red = libdevice.fma(-libdevice.rint(a64 * inv2pi), twopi, a64).to(tl.float32)\n"
    "        cs = libdevice.fast_cosf(red)[None, :]\n        sn = libdevice.fast_sinf(red)[None, :]\n"))

lab1 = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mk_r12lab1.py")).read()
t1 = lab1[lab1.index("tail = r'''") + len("tail = r'''"):lab1.index("\n'''\nsrc = ")]


def grab(name):
    m = re.search(r"\ndef " + name + r"\(.*?(?=\n\n\n)", t1, re.S)
    assert m, name
    return m.group(0).lstrip("\n")


helpers = "\n\n\n".join(grab(n) for n in ["_l12_lengths", "_l12_meta", "_l12_data", "_l12_refresh", "_l12_ref",
                                          "_l12_err", "_l12_capture", "_l12_med"]).replace("_l12_", "_l8h_")

tail = r'''

# ======== appended (never submit): round-12 lab 8 -- compact RoPE in the WV9 pre-kernel (PF)
@@PF@@


def _pre_rf(data):
    cfg = data["config"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    tokens = cfg["batch"] * cfg["q_len"]
    st = _dev_state(qkv.device)
    q8 = torch.empty((tokens, hq, 64), dtype=FP8, device=qkv.device)
    _pre_kernel_rf[(tokens,)](qkv, q8, data["k_cache"], data["v_cache"], data["cache_loc"], data["positions"],
                              data["k_scale"], data["v_scale"], _inv_freq(st, cfg["rope_theta"], qkv.device),
                              qkv.stride(1), RMS_EPS, HQ=hq, HKV=hkv, ROPE=bool(cfg["rope_theta"]),
                              HP2=_next_p2(hq + 2 * hkv), num_warps=4)
    return q8


def _run_wv9_pre(data, wc, pre):
    """the board's _run_wv9 with another pre-kernel (the same WV9 config / merge)."""
    global _pre_r
    saved = _pre_r
    try:
        _pre_r = pre
        return _run_wv9(data, wc)
    finally:
        _pre_r = saved


@@HELPERS@@


_L8_SHAPES = [("sv16", 16, 80000, 8, "agentic", True, 120), ("sv32", 32, 80000, 8, "agentic", True, 100),
              ("sv24", 24, 20000, 8, "agentic", True, 40), ("sv16p64", 16, 3000, 8, "agentic", True, 40)]
_L8_DEADLINE = 262.0


def _lab12f(only=None, deadline=_L8_DEADLINE, reps_scale=1.0):
    t0 = time.time()
    dev = torch.device("cuda", torch.cuda.current_device())
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    for si, (tag, batch, ctx, length, spread, sliding, reps) in enumerate(_L8_SHAPES):
        if only is not None and tag not in only:
            continue
        reps = max(4, int(reps * reps_scale))
        if time.time() - _IMPORT_T0 > deadline - 20:
            print(f"LAB12F skip {tag}: prepare budget", flush=True)
            continue
        try:
            data, gen, mp = _l8h_data(batch, ctx, length, spread, 64 if tag.endswith("p64") else 1, 1.0, dev, 13100 + si, sliding)
            cfg = data["config"]
            route = _choice(cfg, data["page_table"].shape)
            if route[0] != "wv9":
                print(f"LAB12F {tag}: route {_fmt(route)} is not WV9 -- skipped", flush=True)
                continue
            # byte comparison of the two pre-kernels on the same inputs (q8 + the new cache rows)
            kc0, vc0 = data["k_cache"].clone(), data["v_cache"].clone()
            qa = _pre_r(data)
            ka, va = data["k_cache"].clone(), data["v_cache"].clone()
            data["k_cache"].copy_(kc0)
            data["v_cache"].copy_(vc0)
            qb = _pre_rf(data)
            torch.cuda.synchronize()
            dq = int((qa.view(torch.uint8) != qb.view(torch.uint8)).sum())
            dk = int((ka.view(torch.uint8) != data["k_cache"].view(torch.uint8)).sum())
            dv = int((va.view(torch.uint8) != data["v_cache"].view(torch.uint8)).sum())
            print(f"LAB12F {tag} bytes differing vs _pre_kernel_r: q8 {dq} / {qa.numel()}, k rows {dk}, v rows {dv}", flush=True)
            del kc0, vc0, ka, va
            fns = [("route", lambda: kernel_fn(data), True), ("PF", lambda: _run_wv9_pre(data, route[1], _pre_rf), True),
                   ("pre", lambda: _pre_r(data), False), ("preF", lambda: _pre_rf(data), False)]
            gs, outs = [], []
            for f in fns:
                g_, o = _l8h_capture(f[1])
                gs.append(g_)
                outs.append(o)
            nv = len(fns)
            ts = [[] for _ in range(nv)]
            bad, errs, diff = [0] * nv, [0.0] * nv, [0.0] * nv
            done = 0
            for r in range(reps):
                if time.time() - _IMPORT_T0 > deadline:
                    break
                if r > 0:
                    _l8h_refresh(data, gen, ctx, spread, mp)
                torch.cuda.synchronize()
                ev = []
                for k in range(nv):
                    i = (k + r) % nv
                    a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    flush.sum()
                    a.record()
                    gs[i].replay()
                    e.record()
                    torch.cuda.synchronize()
                    ev.append((i, a, e))
                for i, a, e in ev:
                    ts[i].append(a.elapsed_time(e) * 1e3)
                # outputs of the two full routes: the last replay order may differ; re-run both eagerly for the check
                for i in (0, 1):
                    gs[i].replay()
                    torch.cuda.synchronize()
                    sl_ = data["seq_lens"]
                    bs = list(range(batch)) if r == 0 else sorted({int(sl_.argmax()), r % batch})
                    refs, kerr = _l8h_ref(data, bs)  # E4M3 q (WV9)
                    err = _l8h_err(outs[i], refs)
                    errs[i] = max(errs[i], err if err == err else float("inf"))
                    if i == 1:
                        diff[i] = max(diff[i], float((outs[1].float() - outs[0].float()).abs().max()))
                    if not (err <= 0.03 and kerr <= 0.08) or not bool(torch.isfinite(outs[i]).all()):
                        bad[i] += 1
                done += 1
            med = [_l8h_med(t) for t in ts]
            parts = []
            for i in range(nv):
                rat = sorted(ts[0 if i < 2 else 2][r] / ts[i][r] for r in range(done))
                parts.append(f"{fns[i][0]} {med[i]:.2f} x{rat[len(rat) // 2]:.3f}" + (f" b{bad[i]} e{errs[i]:.4f} d{diff[i]:.1e}" if fns[i][2] else " (diag, vs pre)"))
            print(f"LAB12F {tag} [{_fmt(route)}] n{done} | " + " | ".join(parts), flush=True)
            del gs, outs, data
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            import traceback

            print(f"LAB12F {tag} failed: {type(e).__name__}: {str(e)[:300]} | {traceback.format_exc().splitlines()[-3:]}", flush=True)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    del flush
    torch.cuda.empty_cache()
    print(f"LAB12F done {time.time() - t0:.1f}s", flush=True)


if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
    try:
        _lab12f()
    except Exception as _e:  # noqa: BLE001
        print(f"LAB12F failed: {type(_e).__name__}: {str(_e)[:300]}", flush=True)
'''
tail = tail.replace("@@PF@@", pf).replace("@@HELPERS@@", helpers)
src = base.rstrip("\n") + "\n" + tail
src = src.replace("# okc: problem=muse_attention_decode\n",
                  "# okc: problem=muse_attention_decode\n# r12 LAB-8 FILE (never submit): base + compact-RoPE pre-kernel lab\n", 1)
open(out_p, "w").write(src)
print(f"wrote {out_p}: {len(src.splitlines())} lines, md5 {hashlib.md5(src.encode()).hexdigest()}")
