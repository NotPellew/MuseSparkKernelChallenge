"""Round 12 lab CHECK file 5 (never submit): <base> (a frozen r12 candidate, unchanged) + an appended import-time lab of the
sliding verify B1 merge (route = r4 WV /d/f s33 + wv_merge, a B*L*16-CTA one-row-per-CTA merge): the r4 WV kernel (lab copy,
namespace wvx, kernels unchanged; host: variant bit 8 = skip wv_merge) followed by a warp-per-row merge (lab copy of r10
merge_t, namespace wv9t2, __launch_bounds__(256, 1) so 17..64 split loads per lane stay in registers: MAXP 40 / 64), and
the split count (idea 4 of dev/research/ideas/VERIFY_attention_2026-10-27.md: 33 / 17 / 9). Paired, judge-like (fresh
inputs, 512 MB flush, rotated, every replay reference-checked with E4M3 q, bitwise vs the route).
usage: python r12/mk_r12lab5.py <base.py> <out.py>"""
import hashlib
import os
import re
import sys

base_p, out_p = sys.argv[1:3]
base = open(base_p).read()
assert "_LAB12" not in base


def grab_str(name, q):
    i = base.index(f"{name} = r{q}") + len(f"{name} = r{q}")
    return base[i:base.index(q, i)]


def rep(s, old, new, count=1):
    assert s.count(old) == count, (s.count(old), old[:100])
    return s.replace(old, new)


wv = grab_str("_WV_CU", "'''")
wv = rep(wv, "  if (variant == 1)\n    wv::wv_kernel<true, false>", "  if (vi == 1)\n    wv::wv_kernel<true, false>")
wv = rep(wv, "  else if (variant == 2)\n    wv::wv_kernel<false, true>", "  else if (vi == 2)\n    wv::wv_kernel<false, true>")
wv = rep(wv, "  else if (variant == 3)\n    wv::wv_kernel<true, true>", "  else if (vi == 3)\n    wv::wv_kernel<true, true>")
wv = rep(wv, "  C10_CUDA_CHECK(cudaGetLastError());\n  cudaLaunchConfig_t cfg = {};\n",
         "  C10_CUDA_CHECK(cudaGetLastError());\n  if (variant & 8) return;  // r12 lab: the caller merges (warp-per-row merge_tw)\n"
         "  cudaLaunchConfig_t cfg = {};\n")
wv = (wv.replace("namespace wv {", "namespace wvx {").replace("}  // namespace wv\n", "}  // namespace wvx\n")
      .replace("wv::", "wvx::").replace("void wv_launch(", "void wvx_launch("))
mt = grab_str("_MT_CU", "'''")
mt = rep(mt, "constexpr int MT_MAXP = 16;", "constexpr int MT_MAXP = 64;")
mt = rep(mt, "template <int MAXP>\n__global__ void __launch_bounds__(256, 2) merge_t(const MParams p) {",
         "template <int MAXP>\n__global__ void __launch_bounds__(256, 1) merge_t(const MParams p) {")
mt = rep(mt, "    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wv9t::merge_t<16>, p));\n",
         "    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nsplit <= 16 ? wv9t::merge_t<16> : (nsplit <= 40 ? wv9t::merge_t<40> : wv9t::merge_t<64>), p));\n")
mt = (mt.replace("namespace wv9t {", "namespace wv9t2 {").replace("}  // namespace wv9t\n", "}  // namespace wv9t2\n")
      .replace("wv9t::", "wv9t2::").replace("void wv9m_launch(", "void wv9mw_launch("))
assert "'''" not in wv + mt and '"""' not in wv + mt

lab1 = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mk_r12lab1.py")).read()
t1 = lab1[lab1.index("tail = r'''") + len("tail = r'''"):lab1.index("\n'''\nsrc = ")]


def grab(name):
    m = re.search(r"\ndef " + name + r"\(.*?(?=\n\n\n)", t1, re.S)
    assert m, name
    return m.group(0).lstrip("\n")


helpers = "\n\n\n".join(grab(n) for n in ["_l12_lengths", "_l12_meta", "_l12_data", "_l12_refresh", "_l12_ref",
                                          "_l12_err", "_l12_capture", "_l12_med"])

tail = r'''

# ======== appended (CHECK ONLY, never submit): round-12 attention lab 5 -- sliding verify B1 merge / split count
# Everything above is the base candidate, unchanged. Nothing here is used by kernel_fn. Inert on other GPUs.
import hashlib  # noqa: E402

_L5_CU = r"""@@WV@@
@@MT@@"""
_L5_DECL = _WV_DECL.replace("void wv_launch(", "void wvx_launch(") + "\n" + _MT_DECL.replace("void wv9m_launch(", "void wv9mw_launch(")
_L5 = {"mod": None, "err": None}


def _l5_module():
    if _L5["mod"] is None and _L5["err"] is None:
        try:
            from torch.utils.cpp_extension import load_inline

            arch, flags = _m_flags()
            tag = hashlib.sha1((_L5_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _L5["mod"] = load_inline(name=f"ad_l5_{tag}", cpp_sources=_L5_DECL, cuda_sources=_L5_CU,
                                     functions=["wvx_launch", "wv9mw_launch"], extra_cuda_cflags=flags, verbose=False)
            print(f"LAB12E module built in {time.time() - t0:.1f}s (WV r4 no-merge + merge_t 40 / 64)", flush=True)
        except Exception as e:  # noqa: BLE001
            _L5["err"] = f"{type(e).__name__}: {str(e)[-600:]}"
            print(f"LAB12E module build failed: {_L5['err']}", flush=True)
    return _L5["mod"]


def _run_wvm(data, nsplit, variant, own_merge):
    """r4 WV (lab copy); own_merge: skip wv_merge (variant bit 8) and run the warp-per-row merge (merge_t 16 / 40 / 64)."""
    cfg = data["config"]
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    qkv = data["qkv"]
    dev = qkv.device
    q8 = qkv if variant & 2 else _pre(data)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    ws = torch.empty((batch * nsplit * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((batch * nsplit * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    m = _L5["mod"]
    m.wvx_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv, data["k_scale"],
                 data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, nsplit, qkv.stride(1),
                 cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, variant | (8 if own_merge else 0),
                 cfg["window"], _inv_freq(_dev_state(dev), cfg["rope_theta"], dev), int(bool(cfg["rope_theta"])))
    if own_merge:
        m.wv9mw_launch(ws, wsl, qkv, data["v_scale"], out, batch, length, nsplit, qkv.stride(1), RMS_EPS,
                       data["seq_lens"], cfg["window"], 0)
    return out


@@HELPERS@@


# (tag, batch, ctx, q_len, spread, sliding, reps, variants (name, nsplit, variant, own merge))
_L5_SHAPES = [
    ("sv1", 1, 80000, 8, "fixed", True, 150,
     [("ctl", 33, 3, False), ("MT33", 33, 3, True), ("MT24", 24, 3, True), ("MT17", 17, 3, True), ("MT16", 16, 3, True),
      ("MT9", 9, 3, True), ("s17", 17, 3, False), ("s9", 9, 3, False)]),
    ("sv1c3k", 1, 3000, 8, "fixed", True, 60, [("MT33", 33, 3, True), ("MT17", 17, 3, True)]),
    ("sv2", 2, 80000, 8, "agentic", True, 60, [("wv33", 33, 3, False), ("MT33", 33, 3, True), ("MT17", 17, 3, True)]),
]
_L5_DEADLINE = 262.0


def _lab12e(only=None, deadline=_L5_DEADLINE, reps_scale=1.0):
    t0 = time.time()
    dev = torch.device("cuda", torch.cuda.current_device())
    if _l5_module() is None:
        return
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    nbad_all = 0
    for si, (tag, batch, ctx, length, spread, sliding, reps, var) in enumerate(_L5_SHAPES):
        if only is not None and tag not in only:
            continue
        reps = max(4, int(reps * reps_scale))
        if time.time() - _IMPORT_T0 > deadline - 20:
            print(f"LAB12E skip {tag}: prepare budget", flush=True)
            continue
        try:
            data, gen, mp = _l12_data(batch, ctx, length, spread, 1, 1.0, dev, 12900 + si, sliding)
            cfg = data["config"]
            route = _choice(cfg, data["page_table"].shape)
            fns = [("route", lambda: kernel_fn(data))]
            for name, ns, v, own in var:
                fns.append((name, (lambda ns=ns, v=v, own=own: _run_wvm(data, ns, v, own))))
            gs, outs = [], []
            for f in fns:
                g_, o = _l12_capture(f[1])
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
                    _l12_refresh(data, gen, ctx, spread, mp)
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
                sl_ = data["seq_lens"]
                bs = list(range(batch)) if r == 0 else sorted({int(sl_.argmax()), r % batch})
                refs, kerr = _l12_ref(data, bs)  # E4M3 q (WV r4)
                for i in range(nv):
                    err = _l12_err(outs[i], refs)
                    errs[i] = max(errs[i], err if err == err else float("inf"))
                    d = float((outs[i].float() - outs[0].float()).abs().max())
                    diff[i] = max(diff[i], d if d == d else float("inf"))
                    if not (err <= 0.03 and kerr <= 0.08) or not bool(torch.isfinite(outs[i]).all()):
                        bad[i] += 1
                done += 1
            med = [_l12_med(t) for t in ts]
            parts = []
            for i in range(nv):
                rat = sorted(ts[0][r] / ts[i][r] for r in range(done))
                parts.append(f"{fns[i][0]} {med[i]:.2f} x{rat[len(rat) // 2]:.3f} b{bad[i]} e{errs[i]:.4f} d{diff[i]:.1e}")
                nbad_all += bad[i]
            print(f"LAB12E {tag} [{_fmt(route)}] n{done} | " + " | ".join(parts), flush=True)
            del gs, outs, data, fns
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            import traceback

            print(f"LAB12E {tag} failed: {type(e).__name__}: {str(e)[:300]} | {traceback.format_exc().splitlines()[-3:]}",
                  flush=True)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    del flush
    torch.cuda.empty_cache()
    print(f"LAB12E done {time.time() - t0:.1f}s (import +{time.time() - _IMPORT_T0:.0f}s), bad replays {nbad_all}", flush=True)


if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
    try:
        _lab12e()
    except Exception as _e:  # noqa: BLE001
        print(f"LAB12E failed: {type(_e).__name__}: {str(_e)[:300]}", flush=True)
'''
tail = (tail.replace("@@WV@@", wv).replace("@@MT@@", mt)
        .replace("@@HELPERS@@", helpers)).replace("_l12_", "_l5h_")  # own helper names (a later lab tail may redefine _l12_*)
src = base.rstrip("\n") + "\n" + tail
src = src.replace("# okc: problem=muse_attention_decode\n",
                  "# okc: problem=muse_attention_decode\n# r12 LAB-5 CHECK FILE (never submit): base + sliding verify B1 merge / split lab\n", 1)
open(out_p, "w").write(src)
print(f"wrote {out_p}: {len(src.splitlines())} lines, md5 {hashlib.md5(src.encode()).hexdigest()}")
