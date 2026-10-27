"""LABH (CHECK ONLY, never submit): cand_o10g_frozen.py (kernel_fn = o10g, the fixed C1) + an in-prepare paired A/B of
C1 decode variants against the file's C1 ("new"): "old" (o10f's C1, E4M3 queries), "F" (new + the exp2 scale folded
into one FMA, o12/c1_qsplit.patch_c1_fold) and "FP" (F + the cp.async prologue issued before the query prep,
patch_c1_early). The three are compiled as ONE load_inline module (namespaces / launchers renamed c1o / c1f / c1fp)
with the active C1 module's arch flags. Same method as LABG (G-2): whole-layer and C1-only CUDA-graph replays, cold
L2 (512 MB flush per replay), LABG_ROUNDS order-alternated rounds of TUNE_REPS replays, every variant checked against
"new" on the same input (_agree). Prints speed vs new = t_new / t_variant (> 1 = faster than the file's C1).
usage: python o12/make_o10g_lab3.py cand_o10g_frozen.py cand_o10f_frozen.py o12/cand_o10g_lab3.py"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c1_qsplit import patch_c1_early, patch_c1_fold, rep  # noqa: E402

g_path, f_path, out_path = sys.argv[1:4]
assert hashlib.md5(open(g_path, "rb").read()).hexdigest() == "1ea3c937323add87508fd455735f7acb"
assert hashlib.md5(open(f_path, "rb").read()).hexdigest() == "ef09f70835b34d425ddeaa28e623c36e"
s = open(g_path).read()
f = open(f_path).read()
head = "_C1_CU = r'''"


def c1_src(text):
    i = text.index(head) + len(head)
    return text[i:text.index("'''", i)]


new_cu, old_cu = c1_src(s), c1_src(f)


def ns(cu, name):
    cu = rep(cu, "namespace c1 {", f"namespace {name} {{")
    cu = cu.replace("c1::", f"{name}::")
    return rep(cu, "void c1_launch(", f"void {name}_launch(")


var_cu = ns(old_cu, "c1o") + "\n" + ns(patch_c1_fold(new_cu), "c1f") + "\n" + ns(patch_c1_early(patch_c1_fold(new_cu)), "c1fp")
assert "'''" not in var_cu

s = rep(s, '''    _warm_plans(state)
    torch.cuda.synchronize()
    if not TUNE:
        print("[plans] "''', '''    _warm_plans(state)
    torch.cuda.synchronize()
    if LABG and (torch.cuda.get_device_capability(dev)[0] == 9 or LABG_FORCE_LOCAL):
        c1_keep = state.get("c1")
        try:
            _labg(state)
        except Exception as e:  # noqa: BLE001
            print(f"[labh] failed: {type(e).__name__}: {e}", flush=True)
        finally:
            state["c1"] = c1_keep
            torch.cuda.synchronize()
    if not TUNE:
        print("[plans] "''')

lab = r"""


# ============================================================================ LABH (CHECK ONLY; o12/make_o10g_lab3.py)
LABG = True
LABG_FORCE_LOCAL = False  # local testing only
LABG_ROUNDS = 12
LABG_END_S = 270.0  # start no part past this prepare time (the judge kills prepare at 300 s)
LABG_BUILD_EST_S = 60.0  # the 3-variant C1 module on the slow node class (one C1 alone: 42 s in G-2)
_C1VAR_CU = r'''__VAR_CU__'''
_C1VAR_DECL = "\n".join(_C1_DECL.replace("c1_launch", n + "_launch") for n in ("c1o", "c1f", "c1fp"))


class _LabC1:
    def __init__(self, fn):
        self.c1_launch = fn


def _labg_var_modules():
    from torch.utils.cpp_extension import load_inline

    major, minor = _a9_arch()
    arch = f"{major}{minor}" + ("a" if major == 9 and _CSL2.get("mod") is not None else "")
    tag = _ms_hashlib.sha1((_C1VAR_CU + arch).encode()).hexdigest()[:12]
    t0 = time.time()
    m = load_inline(name=f"dl_c1var_{tag}", cpp_sources=_C1VAR_DECL, cuda_sources=_C1VAR_CU,
                    functions=["c1o_launch", "c1f_launch", "c1fp_launch"],
                    extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
    print(f"[labh] variant C1 module (old, F, FP) built in {time.time() - t0:.1f}s (sm_{arch})", flush=True)
    return {"old": _LabC1(m.c1o_launch), "F": _LabC1(m.c1f_launch), "FP": _LabC1(m.c1fp_launch)}
"""
# reuse LABG's input / capture / rounds helpers verbatim from the G-2 lab generator's text
g2 = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_o10g_lab.py")).read()
a = g2.index("def _labg_input(")
b = g2.index("def _labg_part(")
lab += "\n\n" + g2[a:b]
lab += r'''def _labg_part(state, mods, data, tag, flush, kernel=True):
    cfg = data["config"]
    T = cfg["tokens"]
    plan = _plan_for(state, T)
    route = _attn_choice(state, cfg, data["page_table"].shape, plan)
    if route[0] != "c1":
        print(f"[labh] {tag}: route {route[0]} (not C1), skipped", flush=True)
        return
    names = list(mods)
    state["c1"] = mods["new"]
    ref = _snapshot(data, state, plan)
    for n in names[1:]:
        state["c1"] = mods[n]
        ok, conclusive, msg = _agree(_snapshot(data, state, plan), ref)
        print(f"[labh] {tag}: C1 {route[1]} {n} vs new: {'ok' if ok else 'MISMATCH'} {msg}", flush=True)
    graphs, kgraphs = {}, {}
    qkv = _gemm(data["attn_input"], state["qkv_gate"], plan["qkv"], state, False)
    qkv3 = qkv.view(cfg["batch"], 1, QKV_N)
    for n in names:
        state["c1"] = mods[n]
        graphs[n] = _labg_capture(lambda: _layer(data, state, plan))
        if kernel:
            kgraphs[n] = _labg_capture(lambda: _run_c1(data, qkv3, route[1], state))
    state["c1"] = mods["new"]
    for kind, gs in (("layer", graphs), ("c1 only", kgraphs)):
        if not gs:
            continue
        ts = _labg_rounds(gs, flush)
        med = {n: statistics.median(v) for n, v in ts.items()}
        print(f"[labh] {tag} {kind}: " + " | ".join(
            f"{n}={med[n]:.2f} ({min(ts[n]):.2f}-{max(ts[n]):.2f})"
            + ("" if n == "new" else f" vs new x{statistics.median([a / b for a, b in zip(ts['new'], ts[n])]):.4f}")
            for n in names) + " us", flush=True)
    del graphs, kgraphs
    torch.cuda.synchronize()


def _labg(state):
    if state.get("c1") is None:
        print("[labh] no C1 module, skipped", flush=True)
        return
    el = time.time() - _PREP_T0[0]
    if el + LABG_BUILD_EST_S + 15.0 > LABG_END_S + 5.0:
        print(f"[labh] skipped (prepare at {el:.0f}s)", flush=True)
        return
    dev = state["qkv_gate"].device
    mods = {"new": state["c1"], **_labg_var_modules()}
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    t0 = time.time()
    parts = [("d16f B16 c80K full agentic", 16, 80000, "full", "agentic", 2100, True),
             ("d32f B32 c80K full agentic", 32, 80000, "full", "agentic", 2101, True),
             ("t33 B33 c20K full mixed", 33, 20000, "full", "mixed", 2102, True),
             ("t16 B16 c20K full mixed", 16, 20000, "full", "mixed", 2103, True),
             ("n32 B32 c2K full", 32, 2000, "full", "fixed", 2105, True),
             ("t1 B1 c3K full", 1, 3000, "full", "fixed", 2104, True),
             ("d16f#2", 16, 80000, "full", "agentic", 2200, False),
             ("d32f#2", 32, 80000, "full", "agentic", 2201, False)]
    for tag, batch, ctx, layer, spread, seed, kernel in parts:
        if time.time() - _PREP_T0[0] > LABG_END_S:
            print(f"[labh] {tag}: skipped (prepare at {time.time() - _PREP_T0[0]:.0f}s)", flush=True)
            continue
        data = _labg_input(batch, ctx, layer, dev, seed, spread)
        try:
            _labg_part(state, mods, data, tag, flush, kernel)
        except Exception as e:  # noqa: BLE001
            print(f"[labh] {tag}: ERR {type(e).__name__}: {str(e)[:160]}", flush=True)
            torch.cuda.synchronize()
        del data
        torch.cuda.empty_cache()
    state["c1"] = mods["new"]
    print(f"[labh] done in {time.time() - t0:.1f}s (prepare at {time.time() - _PREP_T0[0]:.0f}s)", flush=True)
'''
s = s.rstrip("\n") + "\n" + lab.replace("__VAR_CU__", var_cu)
s = s.replace('# okc: problem=muse_decode_layer\n"""', '# okc: problem=muse_decode_layer\n"""LABH CHECK FILE (o12/make_o10g_lab3.py) - NOT A SUBMIT CANDIDATE.\n', 1)
open(out_path, "w").write(s)
print("wrote", out_path, hashlib.md5(s.encode()).hexdigest())
