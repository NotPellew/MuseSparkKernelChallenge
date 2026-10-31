#!/usr/bin/env python3
"""CPU fake production boundary for prof_drv_v2.py (v2.2). One scenario per process (clean /proc/self/maps):

  CUDA_VISIBLE_DEVICES= python -I -B fx_drv.py <mode> <tmpdir> <driver.py> [label]

Real: the driver's main(), CPU torch tensors, the REAL problems/decode_layer/reference.py new_slots/collect/unpack
(the production pack of output + new K/V rows), the real arm source file (md5 pin), real /proc/self/maps, real dlopen
of copied system .so files. Fake: torch.cuda entry points (no CUDA init; asserted), triton (marker), local_check
(small seq_lens/caches), reference.check_implementation (exact-byte comparison against a deterministic expected
step), the arm module (kernel_fn writes the new K/V rows at new_slots(data) and returns the 3 outputs).
Modes inject: first/last profiled launch K/V or output corruption, seq_lens advance, history-row write, warm-call
mutation, marker-JIT binary load, unlisted binary loaded during profiling / post checks, unmapped main extension.
Prints FX_RESULT {"rc", "cuda_initialized"} as the last line."""
import ctypes
import importlib.util
import json
import os
import shutil
import sys
import types

MODE, TMP, DRV = sys.argv[1], sys.argv[2], sys.argv[3]
LABEL = sys.argv[4] if len(sys.argv) > 4 else "B_L6F"
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, "..", ".."))
REPO = os.path.abspath(os.path.join(PKG, "..", "..", ".."))
PROB = os.path.join(REPO, "problems", "decode_layer")
LIBZ = next(p for p in ("/usr/lib/x86_64-linux-gnu/libz.so.1", "/lib/x86_64-linux-gnu/libz.so.1") if os.path.exists(p))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch  # noqa: E402

sys.path.insert(0, PROB)
_spec = importlib.util.spec_from_file_location("real_reference", os.path.join(PROB, "reference.py"))
RR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RR)
STATE = {"profiling": False, "stopped": False, "marker_jit": False, "calls": {}, "launch": {}}


def load_copy(name):
    p = os.path.join(TMP, name)
    shutil.copyfile(LIBZ, p)
    return ctypes.CDLL(p), p


# ---- torch.cuda fakes (no CUDA initialization) -------------------------------------------------------------
class Cudart:
    def cudaProfilerStart(self):
        STATE["profiling"] = True

    def cudaProfilerStop(self):
        STATE["profiling"], STATE["stopped"] = False, True


torch.cuda.current_device = lambda: 0
torch.cuda.get_device_capability = lambda d=None: (9, 0)
torch.cuda.get_device_name = lambda d=None: "NVIDIA H200 (FAKE cpu)"
torch.cuda.synchronize = lambda *a, **k: None
torch.cuda.cudart = lambda: Cudart()
for _n in ("empty", "zeros"):
    _f = getattr(torch, _n)
    setattr(torch, _n, (lambda f: lambda *a, device=None, **k: f(*a, device="cpu", **k))(_f))

# ---- triton fake ----------------------------------------------------------------------------------------------
triton = types.ModuleType("triton")
triton.__version__ = "fake-3.6"
tl = types.ModuleType("triton.language")
tl.program_id = tl.store = None


class Compiled:
    asm = {"cubin": b"fake-marker-cubin"}


class Kern:
    def __getitem__(self, grid):
        def run(P, v):
            if not STATE["marker_jit"]:
                STATE["marker_jit"] = True
                if MODE in ("marker_loads_so", "ok"):
                    load_copy("triton_launcher_marker_fake.so")   # stands for the marker's JIT launcher stub
            P.fill_(int(v))
            return Compiled()
        return run


triton.jit = lambda fn: Kern()
triton.language = tl
sys.modules["triton"], sys.modules["triton.language"] = triton, tl

# ---- reference fake (real pack/unpack, exact-byte checker) ---------------------------------------------------------
T_OF = {3: (16, 1), 5: (32, 1), 11: (32, 8)}


def expected(d):
    s = d["stream"]
    T, B, Lq = d["config"]["tokens"], d["config"]["batch"], d["config"]["q_len"]
    hidden = (s * 0.5).to(torch.bfloat16)
    stream = s * 1.25 + d["seq_lens"].float().repeat_interleave(Lq)[:, None]
    ids = (torch.arange(T * 8, dtype=torch.int32).reshape(T, 8) % 256)
    kv = (s[:, :128] * 0.1 + d["positions"].float()[:, None] * 1e-3).reshape(B, Lq, 2, 64).to(RR.FP8)
    return hidden, stream, ids, kv, (kv.float() * 0.5).to(RR.FP8)


def check_implementation(data, raw, weights):
    parts = RR.unpack(raw, data["config"])
    if parts is None:
        return False, "malformed output"
    for name, got, want in zip(("hidden", "stream", "ids", "key", "value"), parts, expected(data)):
        if not torch.equal(got.reshape(-1).view(torch.uint8), want.contiguous().reshape(-1).view(torch.uint8)):
            return False, f"{name} mismatch"
    return True, "exact"


ref = types.ModuleType("reference")
ref.__file__ = os.path.abspath(__file__)
ref.WEIGHTS_SEED = 5353
ref.generate_weights = lambda seed: {"w": torch.ones(4)}
ref.new_slots, ref.collect, ref.unpack = RR.new_slots, RR.collect, RR.unpack
ref.check_implementation = check_implementation
sys.modules["reference"] = ref

# ---- local_check fake --------------------------------------------------------------------------------------------
lc = types.ModuleType("local_check")
lc.__file__ = os.path.abspath(__file__)
lc.SCORED = [f"idx {i}" for i in range(12)]
lc.parse_case = lambda text, seed: {"idx": int(text.split()[1]), "seed": seed, "batch": T_OF.get(int(text.split()[1]), (1, 1))[0],
                                    "q_len": T_OF.get(int(text.split()[1]), (1, 1))[1]}


def make_data(case, weights):
    g = torch.Generator().manual_seed(case["seed"])
    B, Lq = case["batch"], case["q_len"]
    T, maxp = B * Lq, 64
    seq = torch.randint(8, 40, (B,), generator=g)
    perm = torch.randperm(B * maxp, generator=g).to(torch.int32)
    pt = perm.reshape(B, maxp).clone()
    pos = (seq[:, None] + torch.arange(Lq)).reshape(-1)
    loc = (torch.gather(pt.long(), 1, pos.view(B, Lq)) + 0).reshape(-1)
    kc = torch.randint(0, 120, (B * maxp, 1, 2, 64), generator=g, dtype=torch.uint8).view(RR.FP8)
    vc = torch.randint(0, 120, (B * maxp, 1, 2, 64), generator=g, dtype=torch.uint8).view(RR.FP8)
    return {"stream": torch.randn(T, 8192, generator=g), "positions": pos, "cache_loc": loc,
            "cache_seqlens": (seq + Lq).to(torch.int32), "k_cache": kc, "v_cache": vc,
            "k_scale": torch.tensor(1.0), "v_scale": torch.tensor(1.0), "page_table": pt, "seq_lens": seq.to(torch.int32),
            "config": {"batch": B, "q_len": Lq, "tokens": T, "page_size": 1}, "_case": case["idx"], "_seed": case["seed"]}


lc.make_data = make_data

# ---- arm fake ------------------------------------------------------------------------------------------------------
arm = types.ModuleType("cand_fake")
EXT = {"so": None, "path": None}


class Ext:
    def okc_run(self, *x):
        return None


def prepare(w):
    tag = {"B_L6F": "kp3l6f", "B_L5wF": "kp3l5wf", "B_rnx4w_kperm3": "kp3", "A_rnx4w": "rnx4w"}[LABEL]
    name = f"okc_moe_main_{tag}_fake.so"
    if MODE == "ext_unmapped":
        EXT["path"] = os.path.join(TMP, name)
        shutil.copyfile(LIBZ, EXT["path"])
    else:
        EXT["so"], EXT["path"] = load_copy(name)
    return {"moe_layout": "wgs_only", "kperm3": 1, "moe_route": {"x": "agent"}, "ma_sfx": ("s",)}


def kernel_fn(d, st):
    arm._moe().okc_run()
    key = (d["_case"], d["_seed"])
    n = STATE["calls"][key] = STATE["calls"].get(key, -1) + 1   # 0 = pre-check, 1-2 warm, 3-5 profiled
    prof = n - 3 if STATE["profiling"] else None
    if MODE == "warm_mutate" and n == 1 and d["_case"] == 5:
        d["seq_lens"] += 1
    if MODE == "load_unlisted_profiled" and prof == 1 and d["_case"] == 5:
        load_copy("libunlisted_helper_prof.so")
    if MODE == "load_unlisted_post" and STATE["stopped"] and d["_case"] == 11:
        load_copy("libunlisted_helper_post.so")
    h, s, ids, k, v = expected(d)
    first, last = prof == 0 and d["_case"] == 3, prof == 2 and d["_case"] == 3
    if (MODE == "kv_first" and first) or (MODE == "kv_last" and last):
        k = (k.float() + 1.0).to(RR.FP8)
    if MODE == "out_first" and first:
        h = (h.float() + 1.0).to(torch.bfloat16)
    slots = RR.new_slots(d)
    d["k_cache"].view(-1, 2, 64)[slots] = k
    d["v_cache"].view(-1, 2, 64)[slots] = v
    if MODE == "hist_first" and first:
        sl = set(slots.reshape(-1).tolist())
        r = next(x for x in range(d["k_cache"].shape[0]) if x not in sl)
        d["k_cache"].view(-1, 2, 64)[r] = d["k_cache"].view(-1, 2, 64)[r].view(torch.uint8).add(1).view(RR.FP8)
    if MODE == "seq_advance" and prof is not None and d["_case"] == 3:
        d["seq_lens"] += 1
    return h, s, ids


arm.prepare, arm.kernel_fn = prepare, kernel_fn
arm._np4_path_class = lambda st: "normal_wgs"
arm._moe_kind = lambda T, sfx: "main"
arm._np_moe_backend = lambda st, T: "agent"
arm._moe = lambda *a, **k: Ext()
arm._moe_get = lambda kind, sfx: types.SimpleNamespace(__file__=EXT["path"], __name__="okc_moe_main_fake")
lc.load_module = lambda p: arm
sys.modules["local_check"] = lc

# ---- run the real driver main() --------------------------------------------------------------------------------------
_ds = importlib.util.spec_from_file_location("drv_under_test", DRV)
drv = importlib.util.module_from_spec(_ds)
_ds.loader.exec_module(drv)
man = os.path.join(TMP, "m.json")
sys.argv = ["prof_drv_v2.py", "--arm", os.path.join(PKG, "arms", LABEL + ".py"), "--label", LABEL, "--run-id", "fx-run",
            "--manifest", man, "--shapes", "3,5,11", "--launches", "3"]
os.environ["KPIP_FLUSH_MB"] = "512"
rc = 0
try:
    drv.main()
except SystemExit as e:
    rc = e.code if isinstance(e.code, int) else 1
print("FX_RESULT " + json.dumps({"rc": rc, "cuda_initialized": bool(torch.cuda.is_initialized()), "mode": MODE}), flush=True)
