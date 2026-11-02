#!/usr/bin/env python3
"""Generator for cand_hyb2.py (NotPellew final push, 2026-11-02). Same routing as cand_hyb.py, but the v18 statements are plain
source text in their own marked section (no zlib / base64 / exec). Writes cand_hyb2.py and v18_qkv_extract_plain.py next to this file.

Section text = the top-level statements of v18 submission.py (commit 86aff75e..., MIT) that tt_v10_m32x qkv_gate (m=32) and
tt_v14_qkv qkvbig (m=128) need, cut out byte-for-byte, with ONE mechanical difference: the two CUDA source strings that v18 stores
as `_zsrc("<zlib+base64>")` are written out as the decoded text (raw triple-quoted string; the generator asserts that the literal
evaluates to exactly `_zsrc(payload)`), and the helper `_zsrc` itself is dropped because nothing decodes any more.
"""
import ast
import base64
import collections
import hashlib
import pathlib
import re
import sys
import zlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_hyb as g1  # noqa: E402  (only for the pinned inputs and load_v18)

HERE = g1.HERE
BEGIN = "# >>>>>>>>>> BEGIN v18 extract (verbatim, plain text) >>>>>>>>>>"
END = "# <<<<<<<<<< END v18 extract <<<<<<<<<<"


def extract_plain(src):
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

    need, stack, order = set(), list(g1.SEEDS), set()
    while stack:
        n = stack.pop()
        if n in need:
            continue
        need.add(n)
        for i in defs.get(n, ()):
            order.add(i)
            stack.extend(r for r in refs(tree.body[i]) if r in defs)
    zsrc_ns = {"_zsrc_zlib": zlib, "_zsrc_b64": base64}
    segs, n_stmt, n_decoded = [], 0, 0
    for i in sorted(order):
        st = tree.body[i]
        assert isinstance(st, (ast.FunctionDef, ast.Assign)), (i, type(st))
        nm = st.name if isinstance(st, ast.FunctionDef) else [t.id for t in st.targets if isinstance(t, ast.Name)][0]
        assert len(defs[nm]) == 1, ("multiply defined", nm)
        if nm == "_zsrc":
            continue   # the decoder helper; not needed once the two payloads are written out
        seg = ast.get_source_segment(src, st)
        v = st.value if isinstance(st, ast.Assign) else None
        if (isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "_zsrc"
                and len(v.args) == 1 and isinstance(v.args[0], ast.Constant)):
            decoded = zlib.decompress(base64.b64decode(v.args[0].value)).decode()
            assert "'''" not in decoded and not decoded.endswith("\\") and "\r" not in decoded, nm
            seg = "%s = r'''%s'''" % (nm, decoded)
            assert eval(seg.split(" = ", 1)[1]) == decoded   # raw literal == decoded value == _zsrc(payload)
            n_decoded += 1
        else:
            assert "_zsrc" not in seg, nm
        segs.append(seg)
        n_stmt += 1
    return "\n\n".join(segs) + "\n", n_stmt, n_decoded


# my block: direct calls of the extracted functions (no namespace, no exec)
CODE = r'''
# ======================================================================================================================
# NotPellew final-push hybrid block (2026-11-02). Routes ONLY qkv_gate m = 32 and qkv_gate m = 128 (by shape) to the two
# v18 kernels extracted above:
#   m = 32  : tt_v10_m32x qkv kernel (m32x_q_gemv): lossless 12-bit c12 weight repack (bit-exact verified in prepare), FP32
#             accumulation, FP32 DSMEM cluster reduce, one BF16 round of the completed GEMM output.
#   m = 128 : tt_v14_qkv qkvbig kernel (qb_kernel<64,36,128,3,8,539,5>): TMA + wgmma, FP32 accumulation, FP32 DSMEM cluster
#             reduce (st.async v4.f32), one BF16 round (cvt.rn) of the completed output.
# Only these two builds run (the other v18 kernels are not in this file). A cell is adopted in prepare() only if it passes a
# numeric check (fp64 reference, normal and outlier inputs, probe rows) and is faster than the base route in a paired
# cold-L2 CUDA-graph timing; otherwise the base route stays. Any failure leaves the base file's behaviour. Nothing here depends
# on input VALUES: the dispatch is on (layer, m, shape, dtype, contiguity, alignment).
# ======================================================================================================================
import threading as _hq_thr
import time as _hq_time

import torch as _hq_torch

_HQ_GAIN = 0.97            # a cell is adopted only if the hybrid kernel runs in < 97 % of the base route's time
_HQ_REPS = 24
_HQ_LOG = []

# NotPellew change (not v18 text): build only config 0 of v18's 3 qkvbig experiment configs; it is the one routed at m = 128
# (tt_v14_qkv_ENABLED_ROUTES = {128: 0}); the same qb_kernel<64,36,128,3,8,539,5> template instance, fewer launch-switch cases.
tt_v14_qkv_EXPERIMENT_CONFIGS = tt_v14_qkv_EXPERIMENT_CONFIGS[:1]


def _hq_say(text):
    _HQ_LOG.append(text)


def _hq_prep32(w):
    """v18 tt_v10_m32x_prepare_m32x, qkv_gate branch only (same calls, same verification, formats tried in the same order)."""
    if tuple(w.shape) != (2304, 8192) or w.dtype != _hq_torch.bfloat16 or not w.is_cuda:
        return None
    ext = tt_v10_m32x__q_build()
    cfg = tt_v10_m32x__Q_CFG
    for fmt in (1, 0):
        plan = tt_v10_m32x__q_make_plan(ext, w, fmt)
        if plan is None:
            continue
        if (tt_v10_m32x__q_verify_onehot(ext, plan["idx"], plan, w, cfg, 32)
                and tt_v10_m32x__q_verify_random(ext, plan["idx"], plan, w, cfg, [9, 16, 17, 24, 32])):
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
    warm = None
    w = weights["qkv_gate"]
    arm = (w.is_cuda and _hq_torch.cuda.get_device_capability(w.device) == (9, 0)
           and "H200" in _hq_torch.cuda.get_device_name(w.device)
           and tt_v14_qkv_ENABLED_ROUTES == {128: 0})
    if arm:
        def _bg():   # nvcc only (no GPU work): overlaps the base file's own builds; the later build calls hit the cache
            try:
                tt_v10_m32x__q_build()
                tt_v14_qkv_build_qkv(tt_v14_qkv_EXPERIMENT_CONFIGS)
            except Exception as error:  # noqa: BLE001
                _hq_say("HQ|warm|%s" % str(error).replace("\n", " ")[:120])

        warm = _hq_thr.Thread(target=_bg, daemon=True)
        warm.start()
    else:
        _hq_say("HQ|skip: not an H200 (sm_90)")
    state = _hq_prepare_base(weights)
    if warm is not None:
        warm.join()
    state["hq"] = {}
    if arm:
        try:
            _hq_adopt(weights, state)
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


def _hq_adopt(weights, state):
    dev = weights["qkv_gate"].device
    w = weights["qkv_gate"]
    plan32 = _hq_prep32(w)
    st128 = tt_v14_qkv_prepare_qkvbig({"qkv_gate": w})
    runners = {}
    if plan32 is not None:
        runners[32] = lambda x: tt_v10_m32x__q_run(x, plan32)
    if st128.get("routes", {}).get(128) is not None:
        runners[128] = lambda x: tt_v14_qkv_run_qkvbig(x, "qkv_gate", 2304, st128)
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

MIT = """MIT License

Copyright (c) 2026 Nathen Fernandes

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE."""


def comment(text):
    return "\n".join(("# " + l).rstrip() for l in text.splitlines()) + "\n"


def main():
    a = g1.A_PATH.read_bytes()
    assert hashlib.md5(a).hexdigest() == g1.A_MD5, "A changed"
    src = g1.load_v18()
    body, n_stmt, n_dec = extract_plain(src)
    compile(body, "v18_qkv_extract_plain.py", "exec")
    (HERE / "v18_qkv_extract_plain.py").write_text(body)
    sha = hashlib.sha256(body.encode()).hexdigest()
    first, rest = a.decode().split("\n", 1)
    assert first == "# okc: problem=muse_bf16_proj"
    notice = (
        "# NotPellew final-push hybrid addendum (2026-11-02): this file = the keell0renz-derived file described below + an appended\n"
        "# section (end of file) that routes qkv_gate m=32 and m=128 to two kernels of NathenFernandes/muse-bf16-proj, branch solution,\n"
        "# commit %s (v18, submission.py, MIT, Copyright (c) 2026 Nathen Fernandes; full text below). The v18 statements are\n"
        "# included as plain, readable source in a marked section (BEGIN/END v18 extract), extracted verbatim. The base file's own\n"
        "# attributions are kept unchanged (keell0renz Apache-2.0, vjeux, alygg77, chenwainuo, Matsvei, CUTLASS BSD-3,\n"
        "# Nathen @ 7385e5d); no r12 code is imported.\n"
        "#\n" % g1.V18_COMMIT) + comment(MIT) + \
        "# This combined file is also submitted under the Apache License 2.0 (base file); the MIT extract keeps its own notice.\n"
    section = (
        "\n\n# ======================================================================================================================\n"
        "# v18 EXTRACT: kernels of NathenFernandes/muse-bf16-proj (https://github.com/NathenFernandes/muse-bf16-proj), branch\n"
        "# solution, commit %s, file submission.py (v18), licensed under the MIT License.\n"
        "# Copyright (c) 2026 Nathen Fernandes. The MIT notice applies to everything between the BEGIN and END lines below:\n"
        "#\n" % g1.V18_COMMIT + comment(MIT) +
        "#\n"
        "# EXTRACTED VERBATIM from that submission.py: %d top-level statements (the tt_v10_m32x qkv_gate m=32 path and the tt_v14_qkv\n"
        "# qkvbig m=128 path with everything they call), copied unchanged and in v18's order. The one mechanical difference: v18 keeps\n"
        "# its two large CUDA sources (tt_v10_m32x__Q_CUDA, tt_v14_qkv_QKVBIG_CUDA) zlib+base64 compressed behind its helper\n"
        "# _zsrc(); here they are written out as the decoded plain text (identical string value), and _zsrc itself is dropped.\n"
        "# Nothing in this section is encoded and nothing is exec'd.\n"
        "# sha256 of the text between the BEGIN and END lines (excluding both lines), for the reviewer: %s\n"
        "# (the same text is in v18_qkv_extract_plain.py next to this candidate). v18 submission.py sha256: %s\n"
        "# ======================================================================================================================\n"
        % (n_stmt, sha, g1.V18_SHA))
    glue = ("import hashlib\nimport torch\nfrom torch.utils.cpp_extension import load_inline\n")
    out = (first + "\n" + notice + rest + section + BEGIN + "\n" + "# (module-level names the extracted v18 text expects)\n" + glue
           + body + END + "\n" + CODE)
    # the section body must be recoverable byte-for-byte for the sha comment
    s0 = out.index(glue) + len(glue)
    assert out[s0:s0 + len(body)] == body and hashlib.sha256(out[s0:s0 + len(body)].encode()).hexdigest() == sha
    compile(out, "cand_hyb2.py", "exec")
    added = body + CODE   # code only (the comments mention the words on purpose)
    bad = [t for t in ("b64decode", "zlib", "exec(", "_zsrc", "eval(") if t in added]
    assert not bad, (bad, [l for l in added.splitlines() if any(t in l for t in bad)][:5])
    (HERE / "cand_hyb2.py").write_text(out)
    print("wrote cand_hyb2.py", len(out), "bytes; section sha256", sha, "statements", n_stmt, "decoded strings", n_dec)


if __name__ == "__main__":
    sys.exit(main())
