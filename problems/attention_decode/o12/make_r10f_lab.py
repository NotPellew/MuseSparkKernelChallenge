"""LABQ (CHECK ONLY, never submit): cand_r10_frozen_f.py (kernel_fn = r10f: C1 with hi/lo E4M3 decode queries, so the
check's score is one judge sample of r10f) + an import-time paired A/B of C1 decode variants against the file's C1
("new"): "old" (cand_r10_frozen_e.py's C1, E4M3 queries) and "P" (new + the cp.async prologue issued before the query
prep = cand_r10_frozen_fp.py's C1), compiled as ONE load_inline module (namespaces / launchers c1o / c1p). CUDA-graph
replays of _run_c1 on the file's own C1 route, cold L2 (512 MB flush before every replay), LABQ_ROUNDS order-alternated
rounds of LABQ_REPS replays, medians; every variant's output compared with "new" on the same input. Shapes: the
scored C1 shapes d16f / d32f (B16 / B32 ctx 80K full) and the C1 tests / nearby shapes (B4 ctx 3K, B2 ctx 9K, B1 ctx
3K / 500, B32 ctx 2K). Prints speed vs new = t_new / t_variant (> 1 = faster than the file's C1).
usage: python o12/make_r10f_lab.py cand_r10_frozen_f.py cand_r10_frozen_e.py cand_r10_frozen_fp.py o12/cand_r10f_lab.py"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "decode_layer", "o12"))
from c1_qsplit import rep  # noqa: E402

f_path, e_path, fp_path, out_path = sys.argv[1:5]
assert hashlib.md5(open(e_path, "rb").read()).hexdigest() == "ebc0f6f2eebacce8e1e2a306f565bd81"
s, e, fp = open(f_path).read(), open(e_path).read(), open(fp_path).read()
assert "C1_QSPLIT = True" in s and "prologue before the query prep" in fp
head = "_C1_CU = r'''"


def c1_src(text):
    i = text.index(head) + len(head)
    return text[i:text.index("'''", i)]


def ns(cu, name):
    cu = rep(cu, "namespace c1 {", f"namespace {name} {{")
    cu = cu.replace("c1::", f"{name}::")
    return rep(cu, "void c1_launch(", f"void {name}_launch(")


var_cu = ns(c1_src(e), "c1o") + "\n" + ns(c1_src(fp), "c1p")
assert "'''" not in var_cu

s = rep(s, '''    print("[table] " + "; ".join(''', '''    if LABQ and (torch.cuda.get_device_capability(dev)[0] == 9 or LABQ_FORCE_LOCAL):
        c1_keep = _C1["mod"]
        try:
            _labq()
        except Exception as e:  # noqa: BLE001
            print(f"[labq] failed: {type(e).__name__}: {e}", flush=True)
        finally:
            _C1["mod"] = c1_keep
            torch.cuda.synchronize()
    print("[table] " + "; ".join(''')

lab = r'''
# ============================================================================ LABQ (CHECK ONLY; o12/make_r10f_lab.py)
LABQ = True
LABQ_FORCE_LOCAL = False  # local testing only
LABQ_ROUNDS = 12
LABQ_REPS = 31
LABQ_BUILD_EST_S = 60.0  # the 2-variant C1 module on the slow node class (C1 alone ~46 s)
LABQ_END_S = 270.0
_C1VAR_CU = r"""__VAR_CU__"""
_C1VAR_DECL = "\n".join(_C1_DECL.replace("c1_launch", n + "_launch") for n in ("c1o", "c1p"))


class _LabC1:
    def __init__(self, fn):
        self.c1_launch = fn


def _labq_capture(fn):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def _labq():
    import statistics

    from torch.utils.cpp_extension import load_inline

    el = time.time() - _IMPORT_T0
    if _C1["mod"] is None or el + LABQ_BUILD_EST_S + 15.0 > LABQ_END_S:
        print(f"[labq] skipped (C1 {'ok' if _C1['mod'] is not None else 'missing'}, import at {el:.0f}s)", flush=True)
        return
    dev = torch.device("cuda", torch.cuda.current_device())
    major, minor = torch.cuda.get_device_capability(dev)
    arch = f"{major}{minor}" + ("a" if major == 9 and _M1.get("mod") is not None else "")
    tag = hashlib.sha1((_C1VAR_CU + arch).encode()).hexdigest()[:12]
    t0 = time.time()
    m = load_inline(name=f"ad_c1var_{tag}", cpp_sources=_C1VAR_DECL, cuda_sources=_C1VAR_CU,
                    functions=["c1o_launch", "c1p_launch"],
                    extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
    print(f"[labq] variant C1 module (old, P) built in {time.time() - t0:.1f}s (sm_{arch})", flush=True)
    mods = {"new": _C1["mod"], "old": _LabC1(m.c1o_launch), "P": _LabC1(m.c1p_launch)}
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    parts = [("d16f B16 c80K full", 16, 80000, 3100), ("d32f B32 c80K full", 32, 80000, 3101),
             ("t4 B4 c3K full", 4, 3000, 3102), ("t2 B2 c9K full", 2, 9000, 3103), ("n1 B1 c3K full", 1, 3000, 3104),
             ("n1s B1 c500 full", 1, 500, 3105), ("n32 B32 c2K full", 32, 2000, 3106),
             ("d16f#2", 16, 80000, 3200), ("d32f#2", 32, 80000, 3201)]
    t1 = time.time()
    for ptag, batch, ctx, seed in parts:
        if time.time() - _IMPORT_T0 > LABQ_END_S:
            print(f"[labq] {ptag}: skipped (import at {time.time() - _IMPORT_T0:.0f}s)", flush=True)
            continue
        try:
            data = _synth(batch, 1, False, dev, seed=seed, ctx=ctx)
            cfg = data["config"]
            c = _choice(cfg, data["page_table"].shape)
            if c[0] != "c1":
                print(f"[labq] {ptag}: route {c[0]} (not C1), skipped", flush=True)
                continue
            outs = {}
            for n, mm in mods.items():
                _C1["mod"] = mm
                outs[n] = _run_c1(data, c[1]).float().clone()
                torch.cuda.synchronize()
            ref = outs["new"]
            cmp = " ".join(f"{n} vs new {float((outs[n] - ref).norm() / ref.norm()):.1e}" for n in mods if n != "new")
            graphs = {}
            for n, mm in mods.items():
                _C1["mod"] = mm
                graphs[n] = _labq_capture(lambda: _run_c1(data, c[1]))
            _C1["mod"] = mods["new"]
            ts = {n: [] for n in graphs}
            names = list(graphs)
            for r in range(LABQ_ROUNDS):
                for n in (names if r % 2 == 0 else names[::-1]):
                    g = graphs[n]
                    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                          for _ in range(LABQ_REPS)]
                    for a, b in ev:
                        flush.sum()
                        a.record()
                        g.replay()
                        b.record()
                    torch.cuda.synchronize()
                    v = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
                    ts[n].append(v[len(v) // 2])
            med = {n: statistics.median(v) for n, v in ts.items()}
            print(f"[labq] {ptag} C1 {c[1]} ({cmp}): " + " | ".join(
                f"{n}={med[n]:.2f} ({min(ts[n]):.2f}-{max(ts[n]):.2f})"
                + ("" if n == "new" else f" vs new x{statistics.median([a / b for a, b in zip(ts['new'], ts[n])]):.4f}")
                for n in names) + " us", flush=True)
            del graphs, data, outs
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception as ex:  # noqa: BLE001
            print(f"[labq] {ptag}: ERR {type(ex).__name__}: {str(ex)[:160]}", flush=True)
            torch.cuda.synchronize()
    _C1["mod"] = mods["new"]
    print(f"[labq] done in {time.time() - t1:.1f}s (import at {time.time() - _IMPORT_T0:.0f}s)", flush=True)


'''
tail = "try:\n    _init()\nexcept"
assert s.count(tail) == 1
s = s.replace(tail, lab.replace("__VAR_CU__", var_cu) + tail)
if "import hashlib" not in s.split("_IMPORT_T0")[0]:
    s = s.replace("import math\n", "import hashlib\nimport math\n", 1)
s = s.replace('# okc: problem=muse_attention_decode\n"""', '# okc: problem=muse_attention_decode\n"""LABQ CHECK FILE (o12/make_r10f_lab.py) - NOT A SUBMIT CANDIDATE.\n', 1)
open(out_path, "w").write(s)
print("wrote", out_path, hashlib.md5(s.encode()).hexdigest())
