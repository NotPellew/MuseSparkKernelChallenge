#!/usr/bin/env python3
"""ROUND 3 (T3 decision 1): the COMPLETE, realistic, clean control results tree, generated through the REAL producer code.

  .venv/bin/python -I serving/m0_20261104_realprobe/tests/control_from_producer.py [--out DIR]

Host CPU only (no GPU, no network, no SGLang install): realprobe.py's own stage functions run end to end through
rp.stage_main (stage_q1 with its serving-order seed logic, q1_item, hook_layer, replay_selftest, q1_record; stage_q3 with
q3_rank, cmp_case and the eight-rank sums; stage_q2; stage_q4 with m0_box's own prepare / measure / stock_aa /
numerics_verdict; stage_stockwarm; stage_q5rank x 8 plus q5_parent_finalize; stage_q5nonroot), so every field name and
every derived field comes from the producer, and the validator (box/rp_summary.py) must accept the tree (exit 0).
The FROZEN module's own admission code runs too (prepare_layer -> _prepare: _FULL_TEST_PASSED keys, _self_test with the
real sweep sizes, bounds and input makers, its logged summary line), so the replay-vs-log identity is the real one.

Stand-ins (test only, each named): the SGLang classes (MuseSpark1xFp4Experts / its quant hook / the post-expert norm) by a
plain module holding the same parameter names; the CUDA kernel by a stub ext whose output is the cheap oracle with ~1 % of
elements moved by one BF16 ulp (realistic gate values ~1e-4); the module oracle (_reference) and m0_box's independent
reference (ref_models) by one cheap FP32 function (so indep_bit_equal is 1 by construction here); stock Marlin by the same
function with its own per-call 1-ulp jitter (a nonzero stock A/A); _check_layer / _check_serving_mode (need an SM90 device
and a published server config) by None; Arm A pinned to the judge default (True, False); the Q3 front end (SGLang router,
routing, GEMM) by seeded top-8 routing; m0_box.soak_one (CUDA graphs) by a record with exactly soak_one's fields (checked
against its source by AST); the fetch receipt by hfrange.Executor.state on the real plan with every item done; the
cleanup receipt in the launcher's format. tests/judge_image_cpu.py runs the real SGLang classes and hook in the judge
image for the plumbing these stand-ins replace.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PROBE = HERE.parent
REPO = PROBE.parents[1]
MODULE = REPO / "serving/m0_20261103/out_m0d/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py"
MODULE_MD5 = "36e9d2b9711455b78be3d1de0f9525e4"
os.environ["RP_DEVICE"] = "cpu"
torch.set_num_threads(min(4, os.cpu_count() or 1))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rp = load("realprobe", PROBE / "box/realprobe.py")
hf = load("hfrange", PROBE / "box/hfrange.py")
assert rp.DEV == "cpu"
B = rp.m0box()   # the pinned qualification driver (md5-checked by realprobe itself)
assert hashlib.md5(MODULE.read_bytes()).hexdigest() == MODULE_MD5
M = load("muse_spark_fast_moe_frozen", MODULE)   # the FROZEN M0d module (its admission logic and constants run as is)
CAP = B.LogCapture()
M.logger.addHandler(CAP)
M.logger.setLevel(logging.INFO)
M._rp_log = M._box_log = CAP

# ---------------------------------------------------------------------------------------------- stand-ins (test only)
torch.cuda.synchronize = lambda *a, **k: None
torch.cuda.empty_cache = lambda *a, **k: None
torch.cuda.max_memory_allocated = lambda *a, **k: int(3.1 * 2**30)
torch.cuda.max_memory_reserved = lambda *a, **k: int(3.6 * 2**30)
M._ARM_A.clear()
M._ARM_A.append((True, False))      # the judge default (MEASURED in the judge image, release receipts); m0_box.set_arm_a does the same
M._check_layer = lambda layer, gs: None
M._check_serving_mode = lambda: None
M._shared = lambda dev: {"scratch": None, "grid": 132}
BUILD_ROOT = "/root/.cache/torch_extensions/py312_cu129"


def cheap(x, ids, tw, lo):
    """The control's one arithmetic model: per token, the routed weight of its LOCAL experts times x times a per-expert gain."""
    local = (ids >= lo) & (ids < lo + 32)
    e = (ids.long() - lo).clamp(0, 31).float()
    w = (tw.float() * local).sum(-1, keepdim=True)
    g = 1.0 + 0.03 * ((e * local).sum(-1, keepdim=True) / local.sum(-1, keepdim=True).clamp_min(1))
    return (x.float() * w * g).to(torch.bfloat16)


def jitter(y, seed, share=97):
    """One BF16 ulp on ~1/share of the nonzero elements (deterministic in seed): a realistic small kernel difference."""
    flat = y.contiguous().view(torch.int16).flatten().clone()
    idx = torch.arange(flat.numel())
    pick = ((idx * 2654435761 + seed * 40503) % share == 0) & ((flat & 0x7FFF) != 0)   # never a +-0 (exact zeros stay zero)
    flat[pick] += 1
    return flat.view(torch.bfloat16).reshape(y.shape)


# Producer-generated VARIANTS (round 3, T3 decision 4): a marker byte as the FIRST down-projection scale byte of a layer's
# rank slices (0x3F: below 0x40 -> the plain PRMT build, a second define key; 0x41: still SC6), and optionally the stub
# failing the small-T (T < 8) rows for that marker (a full-sweep-only failure: serving's later-layer sweep has no T < 8).
VARIANTS = {
    "clean": ({}, set()),
    "prmt_l2_l31": ({2: 0x3F, 31: 0x3F}, set()),      # Sol RP2-S3: layer 2 caches a SECOND key; layer 31 must then run short
    "conditional_l31": ({31: 0x3F}, {0x3F}),           # layer 31 new key, history unknown, full-only failure: CONDITIONAL
    "certain_l2": ({2: 0x3F}, {0x3F}),                 # layer 2 new key, history complete (layer 1 sampled): certain B3
    "forced_l59": ({59: 0x41}, {0x41}),                # layer 59 short sweep passes, its forced full sweep would fail: report
}
MARK, FAIL_SMALL = {}, set()


class StubExt:
    __file__ = f"{BUILD_ROOT}/okc_wgs_m0d_sc6/okc_wgs_m0d_sc6.so"

    def okc_run(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
        y = jitter(cheap(x, ids, tw, lo), 1)
        if FAIL_SMALL and x.shape[0] < 8 and int(w[3].contiguous().view(torch.uint8).flatten()[0]) in FAIL_SMALL:
            y = (y.float() * 1.02).to(torch.bfloat16)   # the planted small-T miss (row rel ~2e-2 > 5.2e-3)
        out.copy_(y)

    def okc_set_pdl(self, on):
        pass


STUB = StubExt()


def _load_kernel(defines, deadline):
    M._LOADED[tuple(defines)] = STUB
    return STUB


M._load_kernel = _load_kernel
M._reference = lambda layer, x, ids, tw, gs13, gs2, eff, lo, *, deadline=None: cheap(x, ids, tw, lo)


def _build_weights(layer, *, sc6, norm_w, sh, deadline=None):
    s13, s2 = layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale
    return [torch.zeros(16, dtype=torch.uint8), s13, layer.gate_up_proj_weight_scale_2.float(), s2, torch.zeros(4),
            layer.down_proj_weight_scale_2.float(), torch.zeros(4), norm_w]


M._build_weights = _build_weights


class FakeNorm(torch.nn.Module):
    """Stand-in for MuseSpark1xRMSNormWithInputScale after precompute_effective_weight (zero-centred gain, centre one)."""

    def __init__(self, w_bf16, eps):
        super().__init__()
        self.weight = torch.nn.Parameter(w_bf16.to(torch.bfloat16).clone(), requires_grad=False)
        self.eps = eps

    def _get_effective_weight(self):
        return (1.0 + self.weight.float()).to(torch.bfloat16)


NATIVE_OF = {"w13": "gate_up_proj", "w13_sf": "gate_up_proj_weight_scale", "w13_gs2": "gate_up_proj_weight_scale_2", "w2": "down_proj",
             "w2_sf": "down_proj_weight_scale", "w2_gs": "down_proj_weight_scale_2"}


class FakeHook:
    """Stand-in for MuseSparkNvFp4FusedMoEMethod.process_weights_after_loading: the frozen prepare_layer, natives freed on
    the fast path (the stock repack is not modelled: the control has no fallback)."""

    def process_weights_after_loading(self, layer):
        fast = M.prepare_layer(layer, group_size=16)
        layer.fast_moe = fast
        if fast is not None:
            for n in B.NATIVES:
                layer._parameters.pop(n, None)


class FakeLayer(torch.nn.Module):
    def __init__(self, tensors: dict, lo: int, norm):
        super().__init__()
        for n, v in tensors.items():
            self.register_parameter(n, torch.nn.Parameter(v, requires_grad=False))
        self.post_expert_norm = norm
        self.local_expert_offset, self.global_num_experts, self.use_marlin = lo, 256, True
        self.quant_method, self.fast_moe = FakeHook(), None

    def _forward_marlin(self, x, tw, ids, norm):
        return M._run(self.fast_moe, x, ids, tw)


def scale_bytes(shape, seed, lo=0x48, hi=0x7E):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(lo, hi + 1, shape, dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn)


def seed_of(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


class FakeScratch:
    """Stand-in for rp.Scratch: every planned item 'fetched'; small tensors with realistic bytes (the real slices are 0.2 GB
    each). scale_2 / input scales / norm gains keep their real shapes (the producer slices them per rank)."""

    def __init__(self):
        plan = json.loads((rp.MAN / "fetch_plan.json").read_text())
        self.items = {it["id"]: it for it in plan["items"]}

    def ready(self, iid):
        return iid in self.items

    def wait(self, ids, deadline, out, label):
        return all(self.ready(i) for i in ids)

    def fetch_state(self):
        return {"status": "complete"}

    def load(self, iid, device=None):
        it, s = self.items[iid], seed_of(iid)
        g = torch.Generator().manual_seed(s)
        dt, shape = it["dtype"], list(it["shape"])
        if dt == "F8_E4M3":
            t = scale_bytes((shape[0], 16, 8), s)
            L = it.get("layer")
            if iid.endswith(".down_proj_weight_scale") and L in MARK:
                t.view(torch.uint8).view(-1)[0] = MARK[L]
            return t
        if dt == "U8":
            return torch.randint(0, 256, (shape[0], 16, 8), dtype=torch.uint8, generator=g)
        if dt == "F32":
            return torch.rand(shape, generator=g) * 2e-5 + 1e-5
        if iid.endswith("post_expert_norm.weight"):
            return (torch.rand(shape, generator=g) * 3.4 - 0.4).to(torch.bfloat16)
        return (torch.randn(shape, generator=g) * 0.1).to(torch.bfloat16)


def cpu_input(t, offset, seed, local_bias=True):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((t, 4096), generator=g).to(torch.bfloat16)
    pr = torch.rand((t, 256), generator=g)
    if local_bias:   # the board's EP8 routing concentrates on the busy range [offset, offset + 32)
        pr[:, offset:offset + 32] += 0.9
    ids = pr.argsort(dim=1, descending=True)[:, :8].to(torch.int32).contiguous()
    tw = torch.softmax(torch.randn((t, 8), generator=g), -1).float().contiguous()
    return x, ids, tw


class StockCopy:
    """Stand-in for one prepared stock Marlin copy: the same arithmetic, its own per-call one-ulp jitter."""
    n = 0

    def __init__(self, lo):
        self.lo = lo

    def __call__(self, x, ids, tw):
        StockCopy.n += 1
        return jitter(cheap(x, ids, tw, self.lo), 1000 + StockCopy.n, share=211)


rp.m0box = lambda: B
rp.pins_check = lambda B_: {"control": "CPU stand-in (env_check needs the H200)", "patch_md5": rp.PATCH_MD5}
rp.publish_judge = lambda: {"enable_two_batch_overlap": False, "enable_single_batch_overlap": False, "enable_pdmux": False,
                            "published": "control stand-in", "moe_runner_backend": "MoeRunnerBackend.MARLIN"}
rp.fast_module = lambda B_: M
rp.quant_config = lambda q: None
rp.Scratch = FakeScratch
rp.real_post_norm = lambda w, eps, L: FakeNorm(w, eps)
rp.real_layer = lambda qc, lo, tensors, norm: FakeLayer(dict(tensors), lo, norm)
B.publish_config = lambda **k: {"published": "control stand-in"}
B.uniform_input = lambda t, offset, seed: cpu_input(t, offset, seed, local_bias=False)
B.serving_input = lambda t, offset, seed, dist="normal": cpu_input(t, offset, seed)
B.make_norm = lambda w_raw, eps=1e-8: FakeNorm(w_raw, eps)
B.base_weights = lambda weights_seed=None: {"post_norm_w": (torch.rand(4096, generator=torch.Generator().manual_seed(3)) * 3.4 - 0.4).to(torch.bfloat16)}
B.make_layer = lambda w, offset, norm, clone=False: FakeLayer({NATIVE_OF[k]: v for k, v in w.items() if k in NATIVE_OF}, offset, norm)
B.marlin_stock = lambda w, eff_bf16, offset: StockCopy(offset)
B.ref_models = lambda layer, eff_bf16, x, ids, tw, lo, dt: (lambda o: {"exact": o, "stock_scale": o, "sub_share": 0.0})(cheap(x, ids, tw, lo))
B.load_variant = lambda variant, stub=True: M


def layer_weights(kind, seed=7, weights_seed=None):
    s = seed_of(kind)
    g = torch.Generator().manual_seed(s)
    lo, hi = {"early": (0x5A, 0x7E), "late": (0x48, 0x7E)}.get(kind, (0x40, 0x7E))
    gate = torch.rand(32, generator=g) * 2e-5 + 1e-5
    return {"w13": torch.zeros((32, 16, 8), dtype=torch.uint8), "w13_sf": scale_bytes((32, 16, 8), s, lo, hi),
            "w13_gs2": torch.stack((gate, gate * 1.3), 1), "w2": torch.zeros((32, 16, 8), dtype=torch.uint8),
            "w2_sf": scale_bytes((32, 16, 8), s + 1, lo, hi), "w2_gs": torch.rand(32, generator=g) * 2e-5 + 1e-5,
            "post_norm_w": B.base_weights()["post_norm_w"]}


B.layer_weights = layer_weights
SOAK_SRC = (REPO / "serving/m0_20261103/box/m0_box.py").read_text()


def soak_fields() -> set:
    """Every key soak_one writes into its record r (its dict literal plus r[...] assignments), read from m0_box's source."""
    fn = next(n for n in ast.walk(ast.parse(SOAK_SRC)) if isinstance(n, ast.FunctionDef) and n.name == "soak_one")
    keys = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "r" for t in n.targets) and isinstance(n.value, ast.Dict):
            keys |= {k.value for k in n.value.keys if isinstance(k, ast.Constant)}
        if isinstance(n, (ast.Assign, ast.AugAssign)):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "r" and isinstance(t.slice, ast.Constant):
                    keys.add(t.slice.value)
    return keys


def soak_one(mod, fast, layer, t, args, rc, oc, config, out):
    """Stand-in for m0_box.soak_one (CUDA graphs): a clean bit-exact run's record, exactly soak_one's field set."""
    r = {"config": config, "T": t, "N": args.replays, "K": args.inputs, "R": args.ring, "synced": args.synced, "fail": 0, "nonfinite": 0,
         "synced_fail": [], "max_vs_synced": 0.0, "max_vs_oracle": 3.1e-4 + 1e-6 * t, "bit_equal_vs_synced_min": 1.0, "examples": [],
         "witnesses": [], "bit_exact_rule": True, "synced_bits_differ": 0, "synced_bits_max_elems": 0, "queued_bits_differ": 0,
         "queued_bits_max_elems": 0, "oracles_finite": True, "synced_vs_oracle_max": 3.1e-4 + 1e-6 * t, "synced_spread_max": 0.0}
    r["pass"] = bool(r["fail"] == 0 and not r["synced_fail"] and r["oracles_finite"] and r["nonfinite"] == 0)
    assert set(r) == soak_fields(), sorted(set(r) ^ soak_fields())
    return r


B.soak_one = soak_one
FR_SEED = {}


def load_front(S, L, tc):
    return {"router_paths": {}, "gemm_backend": "control stand-in (SGLang bf16_gemm_dispatch on the box)"}


def front_end(B_, fr, fam, T, L, tc):
    x, ids, tw = cpu_input(T, 0, 100_000 * L + 1000 * T + (1 if fam == "R" else 2), local_bias=False)
    fr["router_paths"][(fam, T)] = "split2 (BF16 hi+lo)" if T > 8 else "fp32 F.linear on bf16(h).float()"
    return x, ids, tw * float(tc["routed_scaling_factor"])


rp.load_front, rp.front_end = load_front, front_end
# stage_q2 imports SGLang's is_layer_skipped: stand-in = substring match on the official exclude list (layers.0. / layers.61. /
# self_attn / lm_head); the real function is run in the judge image (tests/judge_image_cpu.py J17)
for name in ("sglang", "sglang.srt", "sglang.srt.layers", "sglang.srt.layers.quantization", "sglang.srt.layers.quantization.utils"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["sglang.srt.layers.quantization.utils"].is_layer_skipped = lambda prefix, ignored, fused_mapping=None: any(i in prefix for i in ignored)


# ---------------------------------------------------------------------------------------------- the tree
def stage(root: Path, d: str, name: str, fn, **extra) -> dict:
    sd = root / d
    (sd / "run").mkdir(parents=True, exist_ok=True)
    a = types.SimpleNamespace(out=str(sd / "run"), budget_s=3600.0, rank=0, **extra)
    buf = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(buf):
        rc = rp.stage_main(name, fn, a)
    (sd / f"{name}.log").write_text(buf.getvalue())
    (sd / "exitcode").write_text(f"{rc}\n")
    print(f"  stage {name}: rc {rc} ({time.time() - t0:.1f} s)", flush=True)
    return json.loads((sd / f"run/stage_{name}.json").read_text())


def stage_q5build(a, out, res):
    """The parent's record exactly as rp.stage_q5build assembles it, with the 8 ranks run IN PROCESS through the real
    stage_q5rank (fresh admission state per rank, as 8 processes have); subprocess spawning and NVML are the stand-ins."""
    import pwd

    res["env"] = rp.pins_check(B)
    res["process"] = {"uid": 0, "gid": 0, "user": "root", "cwd": str(REPO), "nproc": 32}
    res["env_vars"] = {k: None for k in ("HOME", "USER", "TORCH_EXTENSIONS_DIR", "MAX_JOBS", "TRITON_CACHE_DIR", "XDG_CACHE_HOME", "PYTHONPATH",
                                         "CUDA_HOME", "TORCH_CUDA_ARCH_LIST", "PYTHONDONTWRITEBYTECODE", "CUDA_VISIBLE_DEVICES")}
    res["judge_default_env"], res["build_root"] = True, BUILD_ROOT
    res["synthetic"] = {"control": "stand-in synthetic tensors"}
    mem = rp.mem_record(150 * 2**30, int(0.6 * 2**30), int(149.4 * 2**30), int(31.8 * 2**30), 412)
    res["memory_gate"] = {"free_gib": mem["free_before_gib"], "need_gib": rp.Q5_MIN_FREE_GIB}
    t0 = time.time()
    res["ready_ranks"] = list(range(8))
    res["t_go"] = time.time()
    (out / "GO").write_text(rp.now())
    res["ranks"] = []
    synth = {n: v for n, v in layer_weights("board").items() if n in NATIVE_OF}
    rp.load_synthetic = lambda d: {NATIVE_OF[k]: v.clone() for k, v in synth.items()}
    for r in range(8):
        M._FULL_TEST_PASSED.clear()
        M._GIVE_UP.clear()
        M._LOADED.clear()
        a2 = types.SimpleNamespace(rank=r, out=str(out), budget_s=60.0)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rp.stage_q5rank(a2, out, {"stage": "q5rank", "rank": r})
        (out / f"rank_{r}.log").write_text(buf.getvalue())
        rec = json.loads((out / f"rank_{r}.json").read_text())
        rec["rc"] = 0
        rec.setdefault("verdict", "NO RECORD")
        rec["wall_s"] = round(rec.get("t_end", time.time()) - t0, 2)
        rec["hook_wall_s"] = round(rec["t_hook_end"] - rec["t_hook_start"], 2)
        res["ranks"].append(rec)
    res["ranks_wall_s"] = round(time.time() - t0, 2)
    res["memory"] = mem
    res["written_since_marker"] = {"n": 2, "by_prefix": {}, "sample": [], "find_rc": 0}
    return rp.q5_parent_finalize(res)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="clean", choices=sorted(VARIANTS) + ["all"])
    ap.add_argument("--out", default=None, help="default tests/out/control_tree (clean) or tests/out/control_<variant>")
    a = ap.parse_args(argv)
    if a.variant == "all":
        rcs = {v: generate(v, HERE / ("out/control_tree" if v == "clean" else f"out/control_{v}")) for v in VARIANTS}
        print(f"CONTROL validator exits {rcs}")
        return 0 if rcs["clean"] == 0 else 1
    rc = generate(a.variant, Path(a.out) if a.out else HERE / ("out/control_tree" if a.variant == "clean" else f"out/control_{a.variant}"))
    return 0 if rc == 0 or a.variant != "clean" else 1


def generate(variant: str, out: Path) -> int:
    MARK.clear()
    MARK.update(VARIANTS[variant][0])
    FAIL_SMALL.clear()
    FAIL_SMALL.update(VARIANTS[variant][1])
    StockCopy.n = 0
    for st in (M._FULL_TEST_PASSED, M._GIVE_UP, M._LOADED):
        st.clear()
    M._ARM_A.clear()
    M._ARM_A.append((True, False))
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    t0 = time.time()
    print(f"control tree ({variant}) -> {out}", flush=True)
    stage(out, "01_q5build", "q5build", stage_q5build)
    stage(out, "01b_stockwarm", "stockwarm", rp.stage_stockwarm)
    for M_state in (M._FULL_TEST_PASSED, M._GIVE_UP):
        M_state.clear()
    stage(out, "02_q1", "q1", rp.stage_q1)
    stage(out, "03_q3", "q3", rp.stage_q3)
    stage(out, "04_q2", "q2", rp.stage_q2)
    stage(out, "05_q4", "q4", rp.stage_q4)
    M._ARM_A.clear()
    M._ARM_A.append((True, False))
    synth_dir = out / "_synth"
    synth_dir.mkdir()
    (synth_dir / "index.json").write_text("{}")
    rp.SYNTH_DIR = synth_dir
    stage(out, "06_q5nonroot", "q5nonroot", rp.stage_q5nonroot)
    shutil.rmtree(synth_dir)
    # the fetch receipt: hfrange's own state record on the real plan, every item done, every planned byte counted
    plan = json.loads((rp.MAN / "fetch_plan.json").read_text())
    pins = hf.load_pins(json.loads((rp.MAN / "PINNED_MANIFEST.json").read_text()))
    fd = out / "fetch"
    fd.mkdir()
    ex = hf.Executor(plan, pins, out / "_scratch_unused", fd, cap=plan["cap_bytes"], deadline=time.time() + 3600, workers=1, test_base=None,
                     rps=6.0, chunk=64 << 20)
    ex.done = [it["id"] for it in plan["items"]]
    ex.budget.used = sum(it["end"] - it["start"] for it in plan["items"])
    ex.write_state("complete")
    ex.logf.close()
    (fd / "fetcher.exitcode").write_text("0\n")
    (fd / "fetcher.log").write_text("FETCH complete rc=0 (control)\n")
    # the cleanup receipt, in the launcher's format (box/run_realprobe.sh cleanup)
    (out / "cleanup_receipt.json").write_text(json.dumps({"verified": True, "container": "rp_control", "container_absent": True,
                                                          "scratch": "/var/tmp/rp_weights_control", "scratch_absent": True,
                                                          "checked_utc": rp.now(), "by": "launcher"}, indent=1))
    (out / ".cleanup_done").write_text("")
    print(f"control generated in {time.time() - t0:.0f} s; validating", flush=True)
    r = subprocess.run([sys.executable, "-I", str(PROBE / "box/rp_summary.py"), "--results", str(out)], capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-2000:])
    print(f"CONTROL ({variant}) validator exit {r.returncode}", flush=True)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
