#!/usr/bin/env python3
"""Generator for cand_hyb.py (NotPellew final push, 2026-11-02).

cand_hyb.py = A (cand_keell_p3.py, keell0renz Apache-2.0 derivative, md5 d997b0ae...) + a small appended block that routes
exactly two scored cells, qkv_gate m=32 and qkv_gate m=128, to two kernels taken UNCHANGED from Nathen Fernandes' v18 (MIT,
commit 86aff75e6aca72511bf9b41b6dc190bf1e763373, submission.py sha256 111630ff...):
  * m=32  : tt_v10_m32x qkv_gate kernel (m32x_q_gemv, lossless 12-bit "c12" weight repack, FP32 DSMEM cluster reduce, one BF16 round)
  * m=128 : tt_v14_qkv "qkvbig" kernel (qb_kernel<64,36,128,3,8,539,5>, TMA + wgmma, FP32 DSMEM cluster reduce, one BF16 round)
The v18 text is not rewritten: the top-level statements of v18 that these two paths need (found by an AST name closure) are cut
out byte-for-byte, zlib+base64'd, pinned by sha256 and exec'd in a private namespace at prepare time.

usage: python3 gen_hyb.py            (writes cand_hyb.py and v18_qkv_extract.py next to this file)
"""
import ast
import base64
import collections
import hashlib
import pathlib
import re
import sys
import zlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
A_PATH = ROOT / "problems/bf16_proj/pubbase_20261102/keell/cand_keell_p3.py"
A_MD5 = "d997b0aee485658610991c730b0e0f7c"
B_PATH = ROOT / "dev/r13_hybrid/cand_r13_hybrid_frozen.py"
B_MD5 = "ff4ddc0f19ab57cd4e536f549a01ca25"
V18_SHA = "111630ff363e5988ca57f28434a2e1a7e9c1d524079c64727b52c6aa287dcb44"
V18_COMMIT = "86aff75e6aca72511bf9b41b6dc190bf1e763373"

SEEDS = """tt_v10_m32x__q_build tt_v10_m32x__q_make_plan tt_v10_m32x__q_run tt_v10_m32x__q_verify_onehot
tt_v10_m32x__q_verify_random tt_v14_qkv_build_qkv tt_v14_qkv_qbig_pack tt_v14_qkv_prepare_qbig_candidates
tt_v14_qkv_run_qbig_candidate tt_v14_qkv_EXPERIMENT_CONFIGS tt_v14_qkv_ENABLED_ROUTES tt_v14_qkv_prepare_qkvbig
tt_v14_qkv_run_qkvbig""".split()


def load_v18():
    b = B_PATH.read_bytes()
    assert hashlib.md5(b).hexdigest() == B_MD5, "board file B changed"
    m = re.search(r'_HYB_V18_B64\s*=\s*"""(.*?)"""', b.decode(), re.S)
    src = zlib.decompress(base64.b64decode(m.group(1))).decode()
    assert hashlib.sha256(src.encode()).hexdigest() == V18_SHA, "v18 blob pin"
    return src


def extract(src):
    tree = ast.parse(src)
    defs = collections.defaultdict(list)
    for i, st in enumerate(tree.body):
        names = []
        if isinstance(st, (ast.FunctionDef, ast.ClassDef)):
            names = [st.name]
        elif isinstance(st, ast.Assign):
            names = [n.id for tg in st.targets for n in ast.walk(tg) if isinstance(n, ast.Name)]
        for n in names:
            defs[n].append(i)

    def refs(st):
        return {n.id for n in ast.walk(st) if isinstance(n, ast.Name)}

    need, stack, order = set(), list(SEEDS), set()
    while stack:
        n = stack.pop()
        if n in need:
            continue
        need.add(n)
        for i in defs.get(n, ()):
            order.add(i)
            stack.extend(r for r in refs(tree.body[i]) if r in defs)
    # every statement picked must be a function or an assignment defined exactly once (no hidden redefinition)
    segs = []
    for i in sorted(order):
        st = tree.body[i]
        assert isinstance(st, (ast.FunctionDef, ast.Assign)), (i, type(st))
        nm = st.name if isinstance(st, ast.FunctionDef) else [t.id for t in st.targets if isinstance(t, ast.Name)][0]
        assert len(defs[nm]) == 1, ("multiply defined", nm, defs[nm])
        segs.append(ast.get_source_segment(src, st))
    header = ("# Extract of NathenFernandes/muse-bf16-proj submission.py @ %s (MIT, Copyright (c) 2026 Nathen Fernandes):\n"
              "# top-level statements needed by tt_v10_m32x qkv_gate (m=32) and tt_v14_qkv qkvbig (m=128), byte-for-byte.\n"
              "# Expected globals: torch, hashlib, load_inline, _zsrc_zlib, _zsrc_b64.\n" % V18_COMMIT)
    return header + "\n\n".join(segs) + "\n"


CODE = r'''

# ======================================================================================================================
# NotPellew final-push hybrid block (2026-11-02), appended to the unchanged keell0renz-derived file above.
# Routes ONLY qkv_gate m = 32 and qkv_gate m = 128 (by shape) to two kernels of NathenFernandes/muse-bf16-proj v18
# (MIT, commit 86aff75e6aca72511bf9b41b6dc190bf1e763373, Copyright (c) 2026 Nathen Fernandes, full notice in the header):
#   m = 32  : tt_v10_m32x qkv kernel (m32x_q_gemv): lossless 12-bit c12 weight repack (bit-exact verified in prepare), FP32
#             accumulation, FP32 DSMEM cluster reduce, one BF16 round of the completed GEMM output.
#   m = 128 : tt_v14_qkv qkvbig kernel (qb_kernel<64,36,128,3,8,539,5>): TMA + wgmma, FP32 accumulation, FP32 DSMEM cluster
#             reduce (st.async v4.f32), one BF16 round (cvt.rn) of the completed output.
# The v18 text is cut out byte-for-byte (statements listed in the extract header), zlib + base64, pinned by sha256 and exec'd
# into a private namespace. Only the two selected builds run (the other v18 kernels are never built); the qkvbig build is
# pruned from v18's 3 experiment configs to config 0 (the routed one, the same template instantiation).
# Each cell is adopted in prepare() only if it passes a numeric check (fp64 reference, normal and outlier inputs, probe rows)
# and is faster than the base route in a paired cold-L2 CUDA-graph timing; otherwise the base route stays. Any failure leaves
# the base file's behaviour. Nothing here depends on input VALUES: the dispatch is on (layer, m, dtype, contiguity, alignment).
# ======================================================================================================================
import base64 as _hq_b64
import hashlib as _hq_hash
import threading as _hq_thr
import time as _hq_time
import zlib as _hq_zlib

import torch as _hq_torch
from torch.utils.cpp_extension import load_inline as _hq_load_inline

_HQ_SHA = "@@SHA@@"
_HQ_COMMIT = "@@COMMIT@@"
_HQ_GAIN = 0.97            # a cell is adopted only if the hybrid kernel runs in < 97 % of the base route's time
_HQ_REPS = 24
_HQ_CELLS = (("qkv_gate", 32), ("qkv_gate", 128))
_HQ_LOG = []

_HQ_B64 = """@@B64@@"""


def _hq_say(text):
    _HQ_LOG.append(text)


def _hq_ns():
    src = _hq_zlib.decompress(_hq_b64.b64decode(_HQ_B64)).decode()
    if _hq_hash.sha256(src.encode()).hexdigest() != _HQ_SHA:
        raise RuntimeError("v18 qkv extract does not match its sha256 pin")
    ns = {"__name__": "nathen_v18_qkv", "torch": _hq_torch, "hashlib": _hq_hash, "load_inline": _hq_load_inline,
          "_zsrc_zlib": _hq_zlib, "_zsrc_b64": _hq_b64}
    exec(compile(src, "<nathen_v18_qkv %s>" % _HQ_COMMIT, "exec"), ns)
    ns["tt_v14_qkv_EXPERIMENT_CONFIGS"] = list(ns["tt_v14_qkv_EXPERIMENT_CONFIGS"][:1])   # config 0 = the routed one
    if ns["tt_v14_qkv_ENABLED_ROUTES"] != {128: 0}:
        raise RuntimeError("unexpected v18 qkvbig route table")
    return ns


def _hq_prep32(ns, w):
    """v18 tt_v10_m32x_prepare_m32x, qkv_gate branch only (same calls, same verification, formats tried in the same order)."""
    if tuple(w.shape) != (2304, 8192) or w.dtype != _hq_torch.bfloat16 or not w.is_cuda:
        return None
    ext = ns["tt_v10_m32x__q_build"]()
    cfg = ns["tt_v10_m32x__Q_CFG"]
    for fmt in (1, 0):
        plan = ns["tt_v10_m32x__q_make_plan"](ext, w, fmt)
        if plan is None:
            continue
        if (ns["tt_v10_m32x__q_verify_onehot"](ext, plan["idx"], plan, w, cfg, 32)
                and ns["tt_v10_m32x__q_verify_random"](ext, plan["idx"], plan, w, cfg, [9, 16, 17, 24, 32])):
            return plan
    return None


def _hq_x(m, gen, dev, outliers):
    x = _hq_torch.randn((m, 8192), generator=gen, device=dev)
    if outliers:
        x[:, _hq_torch.randperm(8192, generator=gen, device=dev)[:82]] *= 30
    for j, r in enumerate(sorted({0, m - 1})):
        x[r] = 0
        x[r, (r * 977 + 31 * j + 5) % 8192] = 64.0 if j == 0 else -32.0
    return x.to(_hq_torch.bfloat16)


def _hq_numeric_ok(fn, m, w64, gen, dev):
    for outliers in (False, True):
        x = _hq_x(m, gen, dev, outliers)
        out = fn(x)
        if out is None or tuple(out.shape) != (m, 2304) or out.dtype != _hq_torch.bfloat16:
            return False
        ref = x.double() @ w64.T
        o = out.double()
        err = float((o - ref).norm() / ref.norm())
        rows = sorted({0, m - 1})
        pr = float(((o[rows] - ref[rows]).norm(dim=1) / ref[rows].norm(dim=1)).max())
        if not (err < 6e-3 and pr < 1e-3):
            _hq_say("HQ|bad|m%d outliers=%d err %.2e probe %.2e" % (m, outliers, err, pr))
            return False
    return True


def _hq_paired(base_fn, hyb_fn, x, flush, sink, reps):
    """median cold-L2 CUDA-graph replay time (us) of both routes, replays interleaved in alternating order"""
    gs = []
    for fn in (base_fn, hyb_fn):
        fn(x)
        _hq_torch.cuda.synchronize()
        g = _hq_torch.cuda.CUDAGraph()
        with _hq_torch.cuda.graph(g):
            fn(x)
        gs.append(g)
    ev = [(_hq_torch.cuda.Event(enable_timing=True), _hq_torch.cuda.Event(enable_timing=True)) for _ in gs]
    ts = [[], []]
    for rep in range(reps + 3):
        for i in ((0, 1) if rep % 2 == 0 else (1, 0)):
            _hq_torch.sum(flush, dim=0, out=sink)
            ev[i][0].record()
            gs[i].replay()
            ev[i][1].record()
            _hq_torch.cuda.synchronize()
            if rep >= 3:
                ts[i].append(ev[i][0].elapsed_time(ev[i][1]) * 1e3)
    del gs
    return [sorted(v)[len(v) // 2] for v in ts]


_hq_prepare_base = prepare
_hq_kernel_base = kernel_fn


def prepare(weights):
    t0 = _hq_time.perf_counter()
    ns, warm = None, None
    w = weights["qkv_gate"]
    arm = (w.is_cuda and _hq_torch.cuda.get_device_capability(w.device) == (9, 0)
           and "H200" in _hq_torch.cuda.get_device_name(w.device))
    if arm:
        try:
            ns = _hq_ns()

            def _bg():   # nvcc only (no GPU work): overlaps the base file's own builds; the later build calls hit the cache
                try:
                    ns["tt_v10_m32x__q_build"]()
                    ns["tt_v14_qkv_build_qkv"](ns["tt_v14_qkv_EXPERIMENT_CONFIGS"])
                except Exception as error:  # noqa: BLE001
                    _hq_say("HQ|warm|%s" % str(error).replace("\n", " ")[:120])

            warm = _hq_thr.Thread(target=_bg, daemon=True)
            warm.start()
        except BaseException as error:  # noqa: BLE001
            ns = None
            _hq_say("HQ|load failed|%s: %s" % (type(error).__name__, str(error).replace("\n", " ")[:120]))
    else:
        _hq_say("HQ|skip: not an H200 (sm_90)")
    state = _hq_prepare_base(weights)
    if warm is not None:
        warm.join()
    state["hq"] = {}
    if ns is not None:
        try:
            _hq_adopt(ns, weights, state)
        except BaseException as error:  # noqa: BLE001  (any failure leaves the base file's behaviour)
            state["hq"] = {}
            _hq_say("HQ|FAILED|%s: %s" % (type(error).__name__, str(error).replace("\n", " ")[:160]))
            try:
                _hq_torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass
    _hq_say("HQ|DONE|adopt=%s %.1f s" % (",".join(str(m) for m in sorted(state["hq"])) or "-", _hq_time.perf_counter() - t0))
    print("\n".join(_HQ_LOG), flush=True)
    return state


def _hq_adopt(ns, weights, state):
    dev = weights["qkv_gate"].device
    w = weights["qkv_gate"]
    plan32 = _hq_prep32(ns, w)
    st128 = ns["tt_v14_qkv_prepare_qkvbig"]({"qkv_gate": w})
    runners = {}
    if plan32 is not None:
        runners[32] = lambda x: ns["tt_v10_m32x__q_run"](x, plan32)
    if st128.get("routes", {}).get(128) is not None:
        runners[128] = lambda x: ns["tt_v14_qkv_run_qkvbig"](x, "qkv_gate", 2304, st128)
    _hq_torch.cuda.synchronize()
    w64 = w.double()
    gen = _hq_torch.Generator(device=dev).manual_seed(6061)
    flush = _hq_torch.zeros(65536, 1024, dtype=_hq_torch.float32, device=dev)   # 256 MB read sweep before every replay
    sink = _hq_torch.empty(1024, dtype=_hq_torch.float32, device=dev)
    for m in (32, 128):
        run = runners.get(m)
        if run is None:
            _hq_say("HQ|m%d|no hybrid plan" % m)
            continue

        def base_fn(x, m=m):
            return _hq_kernel_base({"x": x, "config": {"m": m, "n": 2304, "k": 8192, "layer": "qkv_gate"}}, state)

        if not _hq_numeric_ok(run, m, w64, gen, dev):
            continue
        x = _hq_x(m, gen, dev, False)
        tb, th = _hq_paired(base_fn, run, x, flush, sink, _HQ_REPS)
        _hq_say("HQ|m%d|base %.2f us hyb %.2f us ratio %.3f" % (m, tb, th, th / tb))
        if th < _HQ_GAIN * tb:
            state["hq"][m] = run
    del w64, flush
    _hq_torch.cuda.empty_cache()


def kernel_fn(data, state):
    hq = state.get("hq")
    if hq:
        x = data["x"]
        run = hq.get(x.shape[0]) if x.ndim == 2 else None
        if (run is not None and data["config"]["layer"] == "qkv_gate" and x.shape[1] == 8192 and x.is_cuda
                and x.dtype == _hq_torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0):
            _ctx_bind(x)   # the per-thread primary-context bind of the base file (TMA encode needs a current context)
            out = run(x)
            if out is not None:
                return out
    return _hq_kernel_base(data, state)
'''


def main():
    a = A_PATH.read_bytes()
    assert hashlib.md5(a).hexdigest() == A_MD5, "A changed"
    src = load_v18()
    ext = extract(src)
    (HERE / "v18_qkv_extract.py").write_text(ext)
    compile(ext, "v18_qkv_extract.py", "exec")
    sha = hashlib.sha256(ext.encode()).hexdigest()
    b64 = base64.b64encode(zlib.compress(ext.encode(), 9)).decode()
    b64 = "\n".join(b64[i:i + 140] for i in range(0, len(b64), 140))
    code = CODE.replace("@@SHA@@", sha).replace("@@COMMIT@@", V18_COMMIT).replace("@@B64@@", b64)
    out = a.decode()
    # attribution: put Nathen Fernandes' full MIT notice for the v18 pieces into the header comments, right after line 1
    notice = (
        "# NotPellew final-push hybrid addendum (2026-11-02): this file = the keell0renz-derived file described below + an appended\n"
        "# block (end of file) that routes qkv_gate m=32 and m=128 to two kernels of NathenFernandes/muse-bf16-proj, branch solution,\n"
        "# commit %s (v18, MIT, Copyright (c) 2026 Nathen Fernandes; full text below), taken byte-for-byte\n"
        "# as an extract (statements tt_v10_m32x qkv_gate + tt_v14_qkv qkvbig). The base file's own attributions are kept unchanged\n"
        "# (keell0renz Apache-2.0, vjeux, alygg77, chenwainuo, Matsvei, CUTLASS BSD-3, Nathen @ 7385e5d); no r12 code is imported.\n"
        "#\n"
        "# MIT License for the v18 extract:\n"
        "# Copyright (c) 2026 Nathen Fernandes\n"
        "#\n"
        "# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated\n"
        "# documentation files (the \"Software\"), to deal in the Software without restriction, including without limitation the\n"
        "# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit\n"
        "# persons to whom the Software is furnished to do so, subject to the following conditions:\n"
        "#\n"
        "# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the\n"
        "# Software.\n"
        "#\n"
        "# THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE\n"
        "# WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR\n"
        "# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR\n"
        "# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.\n"
        "# This combined file is also submitted under the Apache License 2.0 (base file); the MIT extract keeps its own notice.\n"
        % V18_COMMIT)
    first, rest = out.split("\n", 1)
    assert first == "# okc: problem=muse_bf16_proj"
    out = first + "\n" + notice + rest + code
    compile(out, "cand_hyb.py", "exec")
    (HERE / "cand_hyb.py").write_text(out)
    print("wrote cand_hyb.py", len(out), "bytes; extract sha256", sha, "lines", ext.count("\n"))


if __name__ == "__main__":
    sys.exit(main())
