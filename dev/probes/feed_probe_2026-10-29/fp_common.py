"""Shared setup of the feed probe: loads c1b (V1, untouched file) and fp_c1b.py (V2 + trace builds), picks the build
c1b's kernel_fn would pick for M tokens, and the judge cases. --local = this PC's sm_120 (1-slot ring, no WGS)."""
import hashlib
import importlib.util
import os
import re
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
PROB = os.path.join(ROOT, "problems", "moe_w4a16")
C1B = os.path.join(PROB, "unitready", "cand_push_c1b.py")
FPC = os.path.join(HERE, "fp_c1b.py")
C1B_MD5 = "832a2eaefea0f102a92c17009a3010a7"
LOCAL = "--local" in sys.argv
if LOCAL:  # this PC: slot-held nvcc, private build dir (as unitready/local_check.py)
    os.environ.setdefault("CUDA_HOME", "/tmp/okc_cuda_slot")
    os.environ["PATH"] = "/tmp/okc_cuda_slot/bin:" + os.environ.get("PATH", "")
    os.environ.setdefault("MAX_JOBS", "1")
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/okc_fp29_ext")
sys.path.insert(0, PROB)
sys.path.insert(0, HERE)
import reference  # noqa: E402

# the judge's case seeds of the 6 scored MoE shapes (dev/tools/vj_ab.py JUDGE_SEEDS)
JUDGE_SEEDS = {1: 8498658049937637325, 8: 8498727295477810651, 16: 8498681131784361766, 32: 8498704213631086208,
               128: 8498750377324535095, 256: 8498773459171259540}
V2_EXTRA = ("-DOKC_FPNOMATH=1",)
V2F_EXTRA = ("-DOKC_FPNOFIN=1",)  # V2f = V2 + the final pass compiled out (REVIEW_opus1 M1)
TRACE_EXTRA = ("-DOKC_FPT=1",)
FPT_CAP = 4096
LOCAL_DEFS = ("-DOKC_NS=1", "-DOKC_NSF=1", "-DOKC_FT_T=16")


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def _localize(defs):
    return tuple("-DOKC_FAST1=1" if d.startswith("-DOKC_FAST1=") else d for d in defs) + LOCAL_DEFS


def load(path, name):
    if not LOCAL:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    text = open(path, encoding="utf-8").read()  # short extension prefix (PyInit_ name limit with the local defines)
    # (local build names are hashed: the localized define list makes the PyInit_ symbol too long)
    short = 'f"fp' + name[-3:] + '_{__import__("hashlib").md5(tag.encode()).hexdigest()[:12]}'  # (3.12 f-string)
    # c1b: name=f"okc_..._{tag}..."; fp_c1b.py: name=(lambda n: ...)(f"okc_..._{tag}...") (long-name hash, make_probe.py)
    text, n = re.subn(r'(name=|\)\()f"okc_moe_w4a16_[a-z0-9]+_\{tag\}', lambda m: m.group(1) + short, text)
    assert n == 1, n
    mod = types.ModuleType(name)
    mod.__file__ = path
    exec(compile(text, path, "exec"), mod.__dict__)
    mod.TINY_DEFINES = _localize(mod.TINY_DEFINES)
    mod.TINY2_DEFINES = _localize(mod.TINY2_DEFINES)
    mod.MID_DEFINES = _localize(mod.MID_DEFINES)
    mod.MAIN_DEFINES = ("-DOKC_URLOCAL=1",)  # no WGS build on sm_120
    real = mod._ext

    def ext(defines=None):
        if defines is not None and "-DOKC_URLOCAL=1" in tuple(defines):
            return None
        return real(defines)
    mod._ext = ext
    return mod


def load_mods():
    assert md5(C1B) == C1B_MD5, "c1b changed"
    c1b = load(C1B, "fp_v1c")
    fp = load(FPC, "fp_v2p")
    return c1b, fp


def base_defines(mod, M, sfx):
    """the build c1b's kernel_fn picks for M tokens (same order of tests)"""
    if mod.TINY_DEFINES and M <= mod.TINY_MAX_M:
        return tuple(mod.TINY_DEFINES)
    if mod.TINY2_DEFINES and M <= mod.TINY2_MAX_M and (sfx or "-DOKC_WGS=1" not in tuple(mod.TINY2_DEFINES)):
        return tuple(mod.TINY2_DEFINES)
    if mod.MID_DEFINES and M <= mod.MID_MAX_M:
        return tuple(mod.MID_DEFINES)
    return tuple(mod._main_defines(sfx))


def v2_defines(mod, M, sfx):
    b = base_defines(mod, M, sfx)
    return b + V2_EXTRA + (("-DOKC_WGSX=1",) if "-DOKC_WGS=1" in b else ()) + tuple(sfx)


def v2f_defines(mod, M, sfx):
    b = base_defines(mod, M, sfx)
    return b + V2_EXTRA + V2F_EXTRA + (("-DOKC_WGSX=1",) if "-DOKC_WGS=1" in b else ()) + tuple(sfx)


def trace_defines(mod, M, sfx):
    return base_defines(mod, M, sfx) + TRACE_EXTRA + tuple(sfx)


def v2trace_defines(mod, M, sfx):
    """V2 + the address trace: V2's own weight-unit order (REVIEW_opus1 M2)"""
    b = base_defines(mod, M, sfx)
    return b + V2_EXTRA + TRACE_EXTRA + (("-DOKC_WGSX=1",) if "-DOKC_WGS=1" in b else ()) + tuple(sfx)


def all_builds(mod, sfx, shapes):
    out = []
    for M in shapes:
        for d in (v2_defines(mod, M, sfx), v2f_defines(mod, M, sfx), trace_defines(mod, M, sfx),
                  v2trace_defines(mod, M, sfx)):
            if d not in out:
                out.append(d)
    return out


def judge_case(bs):
    return reference.generate_input(bs, "ep8", seed=JUDGE_SEEDS[bs], dist="normal", device="cuda")


def run_args(data):
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch_int32()).contiguous()
    if ids.data_ptr() & 15:
        ids = ids.clone()
    tw = data["topk_weights"].float().contiguous()
    return x, ids, tw


def torch_int32():
    import torch
    return torch.int32
