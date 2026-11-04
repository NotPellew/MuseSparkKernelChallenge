#!/usr/bin/env python3
"""Local (RTX 5070 Ti, sm_120) control-flow test of V5 (cand_keell_p3_sow6_v5.py). NOT an H200 test, never a timing.

The two v18 kernels need sm_90a (wgmma, TMA) and cannot run here; their source is checked for verbatim identity and they
are replaced by fakes (torch GEMMs) to test V5's own glue, i.e. what V5 adds around them:
  X0  verbatim: every extracted statement in the V5 section equals the first definition of that name in cand_hyb2.py /
      cand_stack10.py (md5-pinned), and the qkvbig / olayer builders produce the template instances the judge ran
      (qb_kernel<64,36,128,3,8,539,5>, ol_projection<128,128,4,3,1,1,1>), source digests printed.
  R1  _rq_gemm dispatch: T = 128 "qkv" [128, 8192] / "o" [128, 1024] BF16 go to the V5 runners; T = 127 / 129 / 256,
      other names, wrong K, 3-D x, FP32 x, a 16-byte-misaligned x, no "np5" state and state None fall through to the
      parent (_rq_gemm of p3_sow6, which returns None with chen_rq = {}); a non-contiguous x is made contiguous first.
  R2  dense(x, w, 128, state, "o") with a pinned plan returns the V5 result as [1, 128, 8192], S = 1; without "np5" it
      runs the parent's cuBLASLt path (stubbed) unchanged.
  A1  _np5_adopt with fake v18 entry points: correct FP32-accumulate / one-BF16-round GEMMs are adopted for both GEMMs;
      a wrong kernel (scaled 1.01, wrong shape, BF16-rounded split-K partials over 8 slices) is rejected per GEMM; the
      numeric bars and the measured errors of a correct GEMM are recorded.
  P1  prepare wrapper with a stub parent: not armed on a non-H200 (np5 = {}); armed (forced) with fast builds -> both
      routes; builds slower than NP5_JOIN_S -> no routes, prepare returns; an adopt exception -> no routes.

  OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 OKC_MEM=8G dev/gpurun .venv-judge/bin/python \
      problems/decode_layer/pubbase_20261102/keell/glue_v/local_v5_logic_test.py
"""
import ast
import hashlib
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
KEELL = os.path.dirname(HERE)
PROB = os.path.abspath(os.path.join(KEELL, "..", "..", ".."))
sys.path.insert(0, HERE)
import torch  # noqa: E402
import make_v5  # noqa: E402

FILE = os.path.join(KEELL, "cand_keell_p3_sow6_v5.py")
if "--file" in sys.argv:   # e.g. --file cand_keell_p3_sow7.py (the receipt is named after the file)
    FILE = os.path.join(KEELL, sys.argv[sys.argv.index("--file") + 1])
_bn = os.path.basename(FILE)
STEM = _bn[len("cand_keell_p3_sow6_"):-3] if _bn.startswith("cand_keell_p3_sow6_") else _bn[len("cand_keell_"):-3]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def x0(mod):
    text = open(FILE).read()
    a = text.index("# >>>>>>>>>> BEGIN v18 extract (verbatim) >>>>>>>>>>")
    b = text.index("# <<<<<<<<<< END v18 extract <<<<<<<<<<")
    sec = text[a:b]
    ok = True
    rows = {}
    for path, md5, names in ((make_v5.HYB2, make_v5.HYB2_MD5, make_v5.HYB2_NAMES), (make_v5.S10, make_v5.S10_MD5, make_v5.S10_NAMES)):
        raw = open(path, "rb").read()
        assert hashlib.md5(raw).hexdigest() == md5
        src = raw.decode()
        lines = src.splitlines(keepends=True)
        seen = set()
        for node in ast.parse(src).body:
            nm = node.name if isinstance(node, ast.FunctionDef) else (
                node.targets[0].id if isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) else None)
            if nm in names and nm not in seen:
                seen.add(nm)
                seg = "".join(lines[node.lineno - 1:node.end_lineno])
                rows[nm] = seg in sec
                ok &= rows[nm]
    # the routed instances (source text only; nothing is compiled here)
    q = mod.tt_v14_qkv_EXPERIMENT_CONFIGS
    inst_ok = (list(q) == [(64, 36, 128, 3, 8, 539, 5)] and mod.NP5_OLAYER_CFG == (128, 128, 4, 3, 1, 1))
    osrc = mod.olayer_source([mod.NP5_OLAYER_CFG])
    inst_ok &= "case 0: return ol_launch_t<128,128,4,3,1,1,1>(x,w,out,m,stream,query);" in osrc
    return ok and inst_ok, {"statements_verbatim": rows, "instances_ok": inst_ok,
                            "olayer_source_sha256_12": hashlib.sha256(osrc.encode()).hexdigest()[:12]}


def fake_gemm(w, scale=1.0, split=0):
    def run(x):
        if split:   # BF16-rounded split-K partials (the forbidden scheme), FP32 sum of the rounded partials
            ks = torch.chunk(torch.arange(x.shape[1], device=x.device), split)
            acc = torch.zeros((x.shape[0], w.shape[0]), device=x.device)
            for k in ks:
                acc += (x[:, k].float() @ w[:, k].float().T).to(torch.bfloat16).float()
            return acc.to(torch.bfloat16)
        return ((x.float() @ w.float().T) * scale).to(torch.bfloat16)
    return run


def main():
    t0 = time.time()
    dev = "cuda"
    mod = load(FILE, "keell_v5_logic")
    rep = {"file": os.path.basename(FILE), "md5": hashlib.md5(open(FILE, "rb").read()).hexdigest(),
           "gpu": torch.cuda.get_device_name(), "evidence": "MEASURED local control flow (fake kernels), not H200"}
    ok_x0, rep["X0"] = x0(mod)
    print("X0", ok_x0, flush=True)
    ok = ok_x0
    g = torch.Generator(device=dev).manual_seed(5)
    wq = (torch.randn(2304, 8192, generator=g, device=dev) / 90.5).to(torch.bfloat16)
    wo = (torch.randn(8192, 1024, generator=g, device=dev) / 32).to(torch.bfloat16)
    calls = []

    def rec(tag, w):
        f = fake_gemm(w)

        def run(x):
            calls.append((tag, tuple(x.shape), bool(x.is_contiguous())))
            return f(x)
        return run

    # ---- R1: _rq_gemm dispatch
    st = {"np5": {"qkv": rec("qkv", wq), "o": rec("o", wo)}, "chen_rq": {}}
    xq = torch.randn(128, 8192, device=dev).to(torch.bfloat16)
    xo = torch.randn(128, 1024, device=dev).to(torch.bfloat16)

    def r1(name, x, T, state=st):
        calls.clear()
        out = mod._rq_gemm(state, name, x, T)
        return (None if out is None else tuple(out.shape)), list(calls)

    off = torch.empty(128 * 1024 + 1, device=dev, dtype=torch.bfloat16)[1:].view(128, 1024)
    nc = torch.randn(1024, 128, device=dev).to(torch.bfloat16).t()
    cases = {
        "qkv_T128": r1("qkv", xq, 128), "o_T128": r1("o", xo, 128),
        "qkv_T256": r1("qkv", torch.randn(256, 8192, device=dev).to(torch.bfloat16), 256),
        "o_T127": r1("o", xo[:127], 127), "o_T129": r1("o", torch.randn(129, 1024, device=dev).to(torch.bfloat16), 129),
        "un_T128": r1("un", torch.randn(128, 4096, device=dev).to(torch.bfloat16), 128),
        "pr_T128": r1("pr", xq, 128),
        "o_wrongK": r1("o", xq, 128), "qkv_3d": r1("qkv", xq.view(1, 128, 8192), 128),
        "o_fp32": r1("o", xo.float(), 128), "o_misaligned": r1("o", off, 128),
        "o_noncontig": r1("o", nc, 128), "no_np5": r1("o", xo, 128, {"chen_rq": {}}), "state_none": r1("o", xo, 128, None),
    }
    want = {"qkv_T128": ((128, 2304), [("qkv", (128, 8192), True)]), "o_T128": ((128, 8192), [("o", (128, 1024), True)]),
            "o_noncontig": ((128, 8192), [("o", (128, 1024), True)])}
    r1_ok = all((cases[k][0], cases[k][1]) == (want[k][0], want[k][1]) if k in want else cases[k] == (None, [])
                for k in cases)
    rep["R1"] = {k: [v[0], [list(c) for c in v[1]]] for k, v in cases.items()}
    print("R1", r1_ok, flush=True)
    ok &= r1_ok
    # ---- R2: dense() at T = 128 (pinned plan present) returns the V5 result; without np5 the cuBLASLt path runs
    saved = mod._graft_lt_run
    lt = []
    mod._graft_lt_run = lambda x, plan: (lt.append(1), torch.zeros((x.shape[0], plan["n"]), device=dev, dtype=torch.bfloat16))[1]
    try:
        st2 = {"graft_lt": {("o", 128): {"n": 8192}}, "np5": {"o": rec("o", wo)}, "chen_rq": {}}
        calls.clear()
        P, S = mod.dense(xo, wo, 128, st2, "o")
        r2a = (tuple(P.shape), S, len(calls), len(lt))
        ref = fake_gemm(wo)(xo)
        r2_eq = bool(torch.equal(P.view(128, 8192), ref))
        calls.clear()
        P2, S2 = mod.dense(xo, wo, 128, {"graft_lt": {("o", 128): {"n": 8192}}, "chen_rq": {}}, "o")
        r2b = (tuple(P2.shape), S2, len(calls), len(lt))
    finally:
        mod._graft_lt_run = saved
    r2_ok = r2a == ((1, 128, 8192), 1, 1, 0) and r2_eq and r2b == ((1, 128, 8192), 1, 0, 1)
    rep["R2"] = {"np5": list(r2a), "equal_to_fake": r2_eq, "parent": list(r2b)}
    print("R2", r2_ok, flush=True)
    ok &= r2_ok
    # ---- A1: adoption with fake v18 entry points
    names = ("tt_v14_qkv_prepare_qkvbig", "tt_v14_qkv_run_qkvbig", "prepare_olayer_candidates", "run_olayer_candidate")
    keep = {k: getattr(mod, k) for k in names}

    def adopt_with(qf, of, routes=True):
        mod.tt_v14_qkv_prepare_qkvbig = lambda wd: {"routes": {128: 0} if routes else {}}
        mod.tt_v14_qkv_run_qkvbig = lambda x, layer, n, s: qf(x)
        mod.prepare_olayer_candidates = lambda wd, cfgs: {"cfgs": cfgs}
        mod.run_olayer_candidate = lambda x, s, i: of(x)
        stt = {}
        mod._np5_adopt({"qkv_gate": wq, "o": wo}, stt)
        return sorted(stt["np5"])

    try:
        a1 = {
            "both_correct": adopt_with(fake_gemm(wq), fake_gemm(wo)),
            "qkv_scaled_1.01": adopt_with(fake_gemm(wq, 1.01), fake_gemm(wo)),
            "o_scaled_1.01": adopt_with(fake_gemm(wq), fake_gemm(wo, 1.01)),
            "o_wrong_shape": adopt_with(fake_gemm(wq), lambda x: torch.zeros((x.shape[0], 4096), device=dev, dtype=torch.bfloat16)),
            "qkv_bf16_splitk8": adopt_with(fake_gemm(wq, split=8), fake_gemm(wo)),
            "o_bf16_splitk8": adopt_with(fake_gemm(wq), fake_gemm(wo, split=8)),
            "qkv_no_route": adopt_with(fake_gemm(wq), fake_gemm(wo), routes=False),
        }
    finally:
        for k, v in keep.items():
            setattr(mod, k, v)
    want_a1 = {"both_correct": ["o", "qkv"], "qkv_scaled_1.01": ["o"], "o_scaled_1.01": ["qkv"], "o_wrong_shape": ["qkv"],
               "qkv_no_route": ["o"]}
    a1_ok = all(a1[k] == v for k, v in want_a1.items())
    rep["A1"] = a1
    rep["A1_note"] = ("BF16-rounded split-K (8 slices) result per GEMM: adopted means the numeric bar alone does not "
                      "catch that scheme; the real kernels' FP32-only reduction is established by source reading "
                      "(cand_hyb2 NOTES / G3) and is not what this bar tests")
    print("A1", a1_ok, a1, flush=True)
    ok &= a1_ok
    # ---- P1: prepare wrapper
    pkeep = {k: getattr(mod, k) for k in ("_np5_parent_prepare", "_np5_arm", "_np5_build", "_np5_adopt", "NP5_JOIN_S")}
    res = {}
    try:
        mod._np5_parent_prepare = lambda w: {"base": True}
        res["not_armed"] = sorted(mod.prepare({"qkv_gate": wq, "o": wo})["np5"])
        mod._np5_arm = lambda d: True
        mod._np5_build = lambda: time.sleep(0.2)

        def fake_adopt(w, s):
            s["np5"] = {"qkv": 1, "o": 2}
        mod._np5_adopt = fake_adopt
        res["armed_fast"] = sorted(mod.prepare({"qkv_gate": wq, "o": wo})["np5"])
        mod._np5_build = lambda: time.sleep(3.0)
        mod.NP5_JOIN_S = 1.0
        tp = time.time()
        res["armed_slow_build"] = sorted(mod.prepare({"qkv_gate": wq, "o": wo})["np5"])
        res["slow_build_prepare_s"] = round(time.time() - tp, 2)
        mod.NP5_JOIN_S = 230.0
        mod._np5_build = lambda: None

        def bad_adopt(w, s):
            s["np5"] = {"qkv": 1}
            raise RuntimeError("boom")
        mod._np5_adopt = bad_adopt
        res["adopt_raises"] = sorted(mod.prepare({"qkv_gate": wq, "o": wo})["np5"])
    finally:
        for k, v in pkeep.items():
            setattr(mod, k, v)
    time.sleep(2.5)   # let the slow fake build thread end
    p1_ok = (res["not_armed"] == [] and res["armed_fast"] == ["o", "qkv"] and res["armed_slow_build"] == []
             and res["slow_build_prepare_s"] < 2.5 and res["adopt_raises"] == [])
    rep["P1"] = res
    rep["P1_arm_on_this_gpu"] = bool(mod._np5_arm(torch.device(dev)))
    print("P1", p1_ok, res, flush=True)
    ok &= p1_ok and rep["P1_arm_on_this_gpu"] is False
    # numeric errors of a correct GEMM against the bars (fp64 reference)
    gen = torch.Generator(device=dev).manual_seed(6061)
    errs = {}
    for name, w in (("qkv", wq), ("o", wo)):
        f = fake_gemm(w)
        x = mod._np5_x(128, w.shape[1], gen, dev, True)
        o = f(x).double()
        r = x.double() @ w.double().T
        errs[name] = float((o - r).norm() / r.norm())
    rep["correct_gemm_rel_l2_vs_fp64_outliers"] = errs
    rep["seconds"] = round(time.time() - t0, 1)
    rep["verdict"] = "PASS" if ok else "FAIL"
    with open(os.path.join(HERE, f"local_{STEM}_logic_test.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps({k: rep[k] for k in ("X0", "R2", "A1", "P1", "correct_gemm_rel_l2_vs_fp64_outliers")}, indent=1)[:3000])
    print(rep["verdict"])


if __name__ == "__main__":
    main()
