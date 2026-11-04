#!/usr/bin/env python3
"""CPU integration fixture INSIDE the judge image (no GPU, no network): realprobe.py's real-SGLang plumbing.

Run by tests/judge_image_cpu.sh (docker --network none, CUDA hidden, RP_DEVICE=cpu, the M0d tree on PYTHONPATH). Stand-ins,
all test-only: torch.cuda reports an SM90 / 132-SM device and no-op synchronize / empty_cache (no kernel ever runs);
torch.nn.Parameter claims is_cuda for the Q2 guard mock (as serving/release_m0d_20261104/receipts/check_d/
check_d2_real_layer.py); the fast module's build is either a sentinel that raises (the fallback path) or m0_box's own
local stub idea (okc_run copies x on locally routed rows; bounds opened; tiny sweep), so the FAST path, the self-test
replay and its summary-string identity run end to end; the stock Marlin repack of a refused layer is a no-op.
Checked: the real MuseSpark1xFp4Experts takes the rank's checkpoint slices (names, dtypes, shapes); the real hook
falls back with the sentinel's reason and latches; with the stub the hook takes the fast path, frees the natives, and the
full-precision replay reproduces the module's logged self-test string exactly; Q2's whole stage on a fake scratch finds
every planted defect (a zero global scale, an inexact norm gain, a LUT byte, a plain-PRMT byte) and nothing else; rp_summary
turns that record into the right blockers; the Q3 front end gives top-8-of-256 routing with renormalised weights.
"""
from __future__ import annotations

import importlib.util
import json
import re
import os
import sys
import tempfile
import time
import types
from pathlib import Path

import torch

PROBE = Path(os.environ["RP_PROBE"])
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"{'OK  ' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


# ---------------------------------------------------------------------------------------------- stand-ins (test only)
# sgl_kernel picks its library from the device capability at first import: import the SGLang modules realprobe needs while
# torch still reports no GPU (as check_d2_real_layer.py's order does), then install the SM90 stand-ins.
import sglang.srt.layers.moe.utils  # noqa: E402,F401
import sglang.srt.layers.muse_spark_fp4_moe  # noqa: E402,F401
import sglang.srt.layers.muse_spark_layers  # noqa: E402,F401
import sglang.srt.layers.quantization.modelopt_quant  # noqa: E402,F401
import sglang.srt.layers.quantization.utils  # noqa: E402,F401
import sglang.srt.runtime_context  # noqa: E402,F401
import sglang.srt.server_args  # noqa: E402,F401
import sglang.srt.models.muse_spark  # noqa: E402,F401  (round 2: Q3 uses its MuseSpark1xRouter and split-router rule)
import sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing  # noqa: E402,F401
import sglang.srt.layers.quantization.unquant  # noqa: E402,F401

torch.cuda.is_available = lambda: True
torch.cuda.get_device_capability = lambda *a, **k: (9, 0)
torch.cuda.current_device = lambda: 0
torch.cuda.get_device_name = lambda *a, **k: "NVIDIA H200 (CPU stand-in)"
torch.cuda.get_device_properties = lambda *a, **k: types.SimpleNamespace(multi_processor_count=132, major=9, minor=0,
                                                                          name="NVIDIA H200 (stand-in)", total_memory=141 * 2**30)
torch.cuda.synchronize = lambda *a, **k: None
torch.cuda.empty_cache = lambda *a, **k: None


class CudaClaim(torch.nn.Parameter):
    is_cuda = property(lambda self: True)


spec = importlib.util.spec_from_file_location("realprobe", PROBE / "box/realprobe.py")
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)
assert rp.DEV == "cpu"
spec2 = importlib.util.spec_from_file_location("rp_summary", PROBE / "box/rp_summary.py")
rs = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(rs)

# ---------------------------------------------------------------------------------------------- a fake scratch
SCR = Path(os.environ["RP_SCRATCH"])
FET = Path(os.environ["RP_FETCH_DIR"])
SCR.mkdir(parents=True, exist_ok=True)
FET.mkdir(parents=True, exist_ok=True)
plan = json.loads((rp.MAN / "fetch_plan.json").read_text())
items = {it["id"]: it for it in plan["items"]}
g = torch.Generator().manual_seed(1)
ESZ = {"U8": 1, "F8_E4M3": 1, "F32": 4, "BF16": 2}


def put(iid, fill=None):
    it = items[iid]
    n = it["end"] - it["start"]
    if fill is not None:
        data = fill(it)
    elif it["dtype"] == "F8_E4M3":
        data = torch.randint(0x48, 0x7F, (n,), dtype=torch.uint8, generator=g)
    elif it["dtype"] == "U8":
        data = torch.randint(0, 256, (n,), dtype=torch.uint8, generator=g)
    elif it["dtype"] == "F32":
        k = n // 4
        data = (torch.rand(k, generator=g) * 2e-5 + 1e-5).view(torch.uint8) if "scale" in it["tensor"] else \
            (torch.randn(k, generator=g) * 0.02).view(torch.uint8)
    else:
        k = n // 2
        data = (torch.randn(k, generator=g) * 0.1).to(torch.bfloat16).view(torch.uint8)
    assert data.numel() == n, (iid, data.numel(), n)
    (SCR / f"{iid}.bin").write_bytes(data.numpy().tobytes())


for L in range(1, 61):
    for s in rp.SMALL:
        put(f"L{L}.{s}")
# planted Q2 defects
put("L17.down_proj_weight_scale_2", lambda it: torch.cat((torch.full((70,), 2e-5), torch.zeros(1), torch.full((185,), 2e-5))).float().view(torch.uint8))
# a raw gain of 258 (exact in BF16): BF16(258 + 1) = 260, and 1 + BF16(260 - 1) = 261 != 260, so _kernel_norm_weight refuses.
# (With BF16 effective gains, 1 + BF16(eff - 1) == eff can only fail where the BF16 grid is coarser than 1, |w| >= 256.)
put("L44.post_expert_norm.weight", lambda it: torch.full((4096,), 258.0).to(torch.bfloat16).view(torch.uint8))
for iid, it in items.items():
    if it["group"] == "q2scales" and it["layer"] in (12, 50, 7) and it["rank"] == 1:
        if it["layer"] == 50:
            put(iid, lambda it: torch.cat((torch.full((5,), 0x05, dtype=torch.uint8), torch.randint(0x48, 0x7F, (it["end"] - it["start"] - 5,), dtype=torch.uint8, generator=g))))
        elif it["layer"] == 12:
            put(iid, lambda it: torch.cat((torch.full((3,), 0x3F, dtype=torch.uint8), torch.randint(0x48, 0x7F, (it["end"] - it["start"] - 3,), dtype=torch.uint8, generator=g))))
        else:
            put(iid)
for s in rp.BIG:
    put(f"L59.r3.{s}")
    put(f"L1.r3.{s}")   # round 2: layer 1 (serving's full first-layer sweep) on the same rank
for s in rp.FRONT:
    put(f"L59.{s.replace('mlp.', '')}")
put("embed.r20000-20256")
(FET / "fetch_state.json").write_text(json.dumps({"status": "complete"}))
S = rp.Scratch()

# ---------------------------------------------------------------------------------------------- 1. real class + hook (fallback)
B = rp.m0box()
info = rp.pins_check(B)
check("J1 the qualification's env_check passes on the M0d tree (module pinned, Arm A switches present)", info["tree_module"].endswith("muse_spark_fast_moe.py"))
flags = rp.publish_judge()
check("J2 judge flags published explicitly: overlap modes off, marlin backend", not any(flags[k] for k in ("enable_two_batch_overlap", "enable_single_batch_overlap", "enable_pdmux"))
      and flags["published"].startswith("explicit") and "marlin" in flags["moe_runner_backend"].lower(), str(flags))
M = rp.fast_module(B)
tc, q = rp.official_configs()
qc = rp.quant_config(q)
small = rp.load_small(S, 59)
t = rp.rank_tensors(S, 59, 3, small)
check("J3 rank slices load with the tensor map's dtypes / shapes", t["gate_up_proj"].shape == (32, 8192, 2048) and t["gate_up_proj_weight_scale"].dtype == torch.float8_e4m3fn
      and t["gate_up_proj_weight_scale_2"].shape == (32, 2) and t["down_proj_weight_scale_2"].shape == (32,), str({k: (str(v.dtype), tuple(v.shape)) for k, v in t.items()}))
norm = rp.real_post_norm(small["post_expert_norm.weight"], float(tc["post_norm_eps"]), 59)
layer = rp.real_layer(qc, 96, t, norm)


def claim_cuda(lay):   # test only (as check_d2_real_layer.py): the CPU parameters claim CUDA for the module's device guard
    for name in list(lay._parameters):
        lay._parameters[name] = CudaClaim(lay._parameters[name].data, requires_grad=False)


claim_cuda(layer)
check("J4 the REAL MuseSpark1xFp4Experts (EP offset 96) takes every slice; marlin backend; expert map = one block of 32",
      layer.use_marlin and int((layer._expert_map >= 0).sum()) == 32 and int(layer._expert_map[96]) == 0
      and torch.equal(layer.gate_up_proj.data, t["gate_up_proj"]))
base = type(layer.quant_method).__mro__[1]
base.process_weights_after_loading = lambda self, layer: None   # test only: no stock Marlin repack on the CPU


class Sentinel(RuntimeError):
    pass


def sentinel(defines, deadline):
    raise Sentinel("SENTINEL build " + " ".join(defines))


M._load_kernel = sentinel
M._GIVE_UP.clear()
rec, keep, fast = rp.hook_layer(M, layer, B.NATIVES)
check("J5 build failure in the real hook: FALLBACK, reason recorded, the process latches (_GIVE_UP)", rec["path"] == "FALLBACK"
      and "SENTINEL" in str(rec.get("reason")) and rec["give_up"] and "-DOKC_SC6W=1" in str(rec.get("reason")), str(rec.get("reason"))[:160])
check("J6 on a refusal the hook takes stock's branch (Marlin aliases set, then the natives dropped after the repack)",
      "w13_weight" in layer._parameters and "w2_weight_scale" in layer._parameters and not any(n in layer._parameters for n in B.NATIVES))

# ---------------------------------------------------------------------------------------------- 2. FAST path with a stub kernel
class StubExt:
    def okc_run(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
        loc = ((ids >= lo) & (ids < lo + nloc)).any(-1, keepdim=True)
        out.copy_(torch.where(loc, x, torch.zeros((), dtype=x.dtype)))

    def okc_set_pdl(self, on):
        pass


stub = StubExt()
M._load_kernel = lambda defines, deadline: stub
M._SELFTEST_TOL = M._ROW_TOL = M._EXPERT_TOL = M._POOLED_SMALL_TOL = 10.0
M._ORACLE_DTYPE = torch.float32
M._FULL_SIZES = (1, 2, 8)
M._LAYER_SIZES = (8,)
M._ISOLATION_SIZES = (32,)
M._GIVE_UP.clear()
M._FULL_TEST_PASSED.clear()
layer2 = rp.real_layer(qc, 96, t, norm)
claim_cuda(layer2)
keep_ns = types.SimpleNamespace(**{n: layer2._parameters[n].data for n in B.NATIVES})
t0 = time.time()
rec2, keep2, fast2 = rp.hook_layer(M, layer2, B.NATIVES)
check("J7 stub kernel: the real hook takes the FAST path with the SC6 build (bytes 0x48..0x7E) and frees the natives",
      rec2["path"] == "FAST" and rec2["build"] == "SC6" and sorted(rec2["natives_freed"]) == sorted(B.NATIVES), f"{rec2['path']} {rec2.get('build')} {rec2['log'][-1][:120]}")
rp_ = rp.replay_selftest(M, fast2, keep_ns)
check("J8 the full-precision replay reproduces the module's logged self-test summary string exactly",
      rp_["summary"] == rec2.get("selftest_logged"), f"{rp_['summary'][:90]} | {str(rec2.get('selftest_logged'))[:90]}")
check("J9 the replay records every gate with value, bound and headroom (pooled 28-row gate present)",
      any("pooled" in x["label"] for x in rp_["gates"]) and all("headroom" in x for x in rp_["gates"]) and any(x["label"] == "empty" for x in rp_["gates"]))
y = layer2._forward_marlin(torch.randn(8, 4096).to(torch.bfloat16), torch.full((8, 8), 0.125),
                           torch.arange(96, 104, dtype=torch.int32).repeat(8, 1), layer2.post_expert_norm)
check("J10 the real class's forward runs the fast path (finite, [T, 4096] bf16)", tuple(y.shape) == (8, 4096) and y.dtype == torch.bfloat16 and rp.nonfinite(y) == 0)
print(f"   (stub FAST + replay {time.time() - t0:.0f} s)")
del layer, layer2, keep, keep2, fast2, t

# ---------------------------------------------------------------------------------------------- 3. Q2 stage end to end
for k in [k for k in sys.modules if k.endswith("muse_spark_fast_moe")]:   # stage_q2 re-runs env_check, which wants it unimported
    del sys.modules[k]
torch.nn.Parameter = CudaClaim     # test only: the guard mock's parameters claim CUDA (shape / dtype / contiguity are real)
M2 = M
M2._load_kernel = sentinel
out = Path(tempfile.mkdtemp(prefix="rp_q2_"))
res = rp.stage_q2(types.SimpleNamespace(out=str(out), budget_s=600), out, {"stage": "q2"})
torch.nn.Parameter = CudaClaim.__mro__[1]
gf = {x["layer"]: {r["rank"]: r["refusal"] for r in x["ranks"]} for x in res["guard_failures"]}
check("J11 Q2 measured all 60 layers from the fake scratch", res["measured_layers"] == 60, str(res["measured_layers"]))
check("J12 Q2 must-FAIL: a zero global scale on layer 17 rank 2 is a guard refusal there (and nowhere else)",
      17 in gf and list(gf[17]) == [2] and "finite and positive" in str(gf[17][2]), str(gf.get(17)))
check("J13 Q2 must-FAIL: an inexact post-expert norm gain on layer 44 refuses all 8 ranks",
      44 in gf and sorted(gf[44]) == list(range(8)) and all("exactly" in str(x) for x in gf[44].values()), str(gf.get(44))[:200])
check("J14 Q2 no other guard refusal (clean layers pass every guard)", sorted(gf) == [17, 44], str(sorted(gf)))
check("J15 Q2 must-FAIL: a sampled 0x05 scale byte on layer 50 -> LUT layer; a 0x3F byte on layer 12 -> plain PRMT; nothing else",
      res["lut_layers"] == [50] and res["prmt_not_sc6_layers"] == [12], f"lut {res['lut_layers']} prmt {res['prmt_not_sc6_layers']}")
L59 = next(x for x in res["layers"] if x["layer"] == 59)
src = {s["rank"]: s["source"] for s in L59["scale_bytes"]}
check("J16 Q2 uses the Q1 census where the full slice exists (L59 rank 3), samples elsewhere", src.get(3, "").startswith("census") and src.get(0) == "none fetched", str(src))
check("J17 Q2 header check: layers 1-60 NVFP4 with the contract's shapes, not excluded; layers 0 / 61 BF16 and excluded",
      not res["header_failures"] and all(v["gate_up_proj"] == "BF16" and all(v["excluded"]) for v in res["bf16_layers"].values()),
      f"{res['header_failures']} {res['bf16_layers']}")
check("J18 Q2 config: post_norm_eps equals the kernel's 1e-8", res["config"]["post_norm_eps_equals_kernel"] is True)
# the summary on this record
root = Path(tempfile.mkdtemp(prefix="rp_q2sum_"))
(root / "04_q2/run").mkdir(parents=True)
(root / "04_q2/exitcode").write_text("0\n")
(root / "04_q2/run/progress.txt").write_text("done:q2\n")
res["verdict"] = "COMPLETE"
(root / "04_q2/run/stage_q2.json").write_text(json.dumps(res, default=str))
ev = rs.Ev()
rs.check_q2(ev, json.loads(json.dumps(res, default=str)), json.loads((rp.MAN / "tensor_map.json").read_text())["tensors"],
            json.loads((rp.MAN / "official/config.json").read_text()))
B_, R_ = ev.B, ev.R
b3 = {int(re.search(r"layer (\d+)", b).group(1)) for b in B_ if b.startswith("B3")}
check("J19 rp_summary re-derives the real Q2 record: B3 on layers 17 (1 rank) and 44 (all 8 ranks) only, B4 on layer 50 only, "
      "PRMT layer 12 report-only, and no INVALID evidence", b3 == {17, 44} and sum(b.startswith("B3") for b in B_) == 9
      and [b for b in B_ if b.startswith("B4")] and all("layer 50" in b for b in B_ if b.startswith("B4")) and any("layer 12" in r for r in R_)
      and not ev.X, f"{sorted(b3)} {len(B_)} X {ev.X[:2]}")

# ---------------------------------------------------------------------------------------------- 4. Q3 front end
fr = rp.load_front(S, 59, tc)
fr["gemm"] = lambda x, w, b: torch.nn.functional.linear(x, w, b)   # test only: sglang::bf16_gemm_dispatch is registered for CUDA only
from sglang.kernels.ops.muse_spark_v12.router_gemm import MAX_TOKENS as _RGMAX   # noqa: E402
_cpu_rule = fr["split_rule"](32)
fr["split_rule"] = lambda n: n > _RGMAX   # test only: SM90's rule (_split_bf16_router_supported() is False on this CPU)
_mm = torch.mm


def _mm_cpu(a, b, *args, out_dtype=None, **kw):   # test only: aten::mm.dtype (BF16 x BF16 -> FP32) has no CPU kernel; the same
    if out_dtype is not None and a.device.type == "cpu":   # products accumulate exactly in FP32 when upcast first
        return _mm(a.to(out_dtype), b.to(out_dtype))
    return _mm(a, b, *args, **kw)


torch.mm = _mm_cpu
# (on the box it is called as is; on SM90 with the judge's 'auto' backend it resolves to this same F.linear, MEASURED by source)
ok = True
for fam in ("R", "E"):
    for T in (1, 8, 32, 256):
        x, ids, tw = rp.front_end(B, fr, fam, T, 59, tc)
        ok &= fr["router_paths"][(fam, T)].startswith("split2" if T > 8 else "fp32")
        ok &= tuple(x.shape) == (T, 4096) and x.dtype == torch.bfloat16 and ids.dtype == torch.int32 and tuple(ids.shape) == (T, 8)
        ok &= bool(((ids >= 0) & (ids < 256)).all()) and all(len(set(r.tolist())) == 8 for r in ids)
        ok &= bool(torch.allclose(tw.sum(-1), torch.full((T,), float(tc["routed_scaling_factor"])), atol=1e-5)) and rp.nonfinite(x) == 0
check("J20 Q3 front end via SGLang's own code (R and E): serving's router path by width (FP32 on bf16(h) at T <= 8, split2 BF16 hi+lo "
      "above), FusedMuseSparkRouting.forward_native, bf16_gemm_dispatch; bf16 [T, 4096], top-8 distinct of 256, renormalised weights",
      ok, f"{fr['router_paths']} gemm {fr['gemm_backend']}; SGLang's own rule on this CPU said split2(32)={_cpu_rule}")
torch.mm = _mm
a = torch.randn(16, 4096).to(torch.bfloat16)
c = rp.cmp_case(B, a, a, a, a, a, "std", torch.ones(16, dtype=torch.bool))
check("J21 Q3 cmp_case: identical arms give 0 gap, bit share 1, A/A 0", c["vs_marlin"] == 0 and c["marlin_bit_equal"] == 1.0 and c["stock_aa"]["batch"] == 0)
wb = rp.written_since(Path("/etc/hostname"))
check("J22 Q5 helper: the container write listing runs (find -xdev -newer)", wb["find_rc"] in (0, 1) and isinstance(wb["n"], int))
check("J23 Q5 helper: torch's default extension root resolves without TORCH_EXTENSIONS_DIR", "torch_extensions" in rp.default_build_root(), rp.default_build_root())

# ---------------------------------------------------------------------------------------------- 5. stage_q1 end to end (stub kernel)
# The whole Q1 stage loop on the fake scratch (only L59 rank 3 has expert slices): the real class, the real hook, the forced
# full sweep, the replay, the forwards, the per-item JSON; then a self-test FAILURE variant through rebuild_fast.
_orig_fm, _orig_rl, _orig_m0 = rp.fast_module, rp.real_layer, rp.m0box


def _cpu_uniform(t, offset, seed):
    gg = torch.Generator().manual_seed(seed)
    x = torch.randn((t, 4096), generator=gg).to(torch.bfloat16)
    ids = torch.rand((t, 256), generator=gg).argsort(dim=1)[:, :8].to(torch.int32).contiguous()
    return x, ids, torch.full((t, 8), 0.125)


def _m0_cpu():
    b = _orig_m0()
    b.uniform_input = _cpu_uniform
    return b


POOLED = {"tol": 10.0}


def _fm_stub(b):
    m = _orig_fm(b)
    m._load_kernel = lambda defines, deadline: stub
    m._SELFTEST_TOL = m._ROW_TOL = m._EXPERT_TOL = 10.0
    m._POOLED_SMALL_TOL = POOLED["tol"]
    m._ORACLE_DTYPE = torch.float32
    m._FULL_SIZES = (1, 2, 8)
    m._LAYER_SIZES = (8,)
    m._ISOLATION_SIZES = (32,)
    if POOLED.get("batch_tol") is not None:
        m._SELFTEST_TOL = POOLED["batch_tol"]
    return m


def _rl_claim(*a, **k):
    lay = _orig_rl(*a, **k)
    claim_cuda(lay)
    return lay


rp.fast_module, rp.real_layer, rp.m0box = _fm_stub, _rl_claim, _m0_cpu
for k in [k for k in sys.modules if k.endswith("muse_spark_fast_moe")]:
    del sys.modules[k]
out1 = Path(tempfile.mkdtemp(prefix="rp_q1_"))
r1 = rp.stage_q1(types.SimpleNamespace(out=str(out1), budget_s=900), out1, {"stage": "q1"})
it1 = next(i for i in r1["items"] if i["layer"] == 1 and i["rank"] == 3)
it = next(i for i in r1["items"] if i["layer"] == 59 and i["rank"] == 3)
check("J24 stage_q1 end to end (stub): L1 r3 FAST with the FULL sweep (serving's first layer); L59 r3 FAST with serving's later-layer "
      "sweep, seeded by layer 1's key on that rank; both recomputations reproduce the logged strings; 3 finite forwards; Marlin backend",
      it1["path"] == "FAST" and it1["admission_mode"] == "full" and it1["replay_matches_module_log"] is True
      and it["path"] == "FAST" and it["build"] == "SC6" and it["admission_mode"] == "short" and it["seed_keys"] == [it1["own_key"]]
      and it["history"] == {"sampled_lower": [1], "complete": False}
      and it["replay_matches_module_log"] is True and len(it["forwards"]) == 3 and all(f["nonfinite"] == 0 for f in it["forwards"])
      and it["guards"]["use_marlin"] is True and it["module_seconds"] is not None,
      f"L1 {it1.get('path')} {it1.get('admission_mode')} {it1.get('replay_matches_module_log')} | L59 {it.get('path')} {it.get('admission_mode')} "
      f"{it.get('replay_matches_module_log')} {it.get('admission_seed')} {it.get('history')}")
nod = [i for i in r1["items"] if i.get("path") == "NO DATA"]
check("J25 stage_q1: the 30 items without fetched slices are NO DATA (not a pass), verdict INCOMPLETE",
      len(nod) == 30 and r1["verdict"] == "INCOMPLETE" and (out1 / "stage_q1.json").exists(), f"{len(nod)} {r1['verdict']}")
for k in [k for k in sys.modules if k.endswith("muse_spark_fast_moe")]:
    del sys.modules[k]
POOLED["batch_tol"] = 1e-12   # every T >= 8 batch gate now fails the module's own self-test (full AND later-layer sweep)
out2 = Path(tempfile.mkdtemp(prefix="rp_q1f_"))
r2 = rp.stage_q1(types.SimpleNamespace(out=str(out2), budget_s=900), out2, {"stage": "q1"})
it21 = next(i for i in r2["items"] if i["layer"] == 1 and i["rank"] == 3)
it2 = next(i for i in r2["items"] if i["layer"] == 59 and i["rank"] == 3)
g8 = next((g for g in (it2.get("replay") or {}).get("gates", []) if g["label"] == "T8"), {})
check("J26 must-FAIL: a self-test failure is a FALLBACK with the module's reason on layer 1 (full sweep) and, since layer 1 fell back "
      "(not cached), layer 59 runs the full sweep again and falls back too; the rebuilt FastMoe's recomputation shows the failing gate",
      it21["path"] == "FALLBACK" and it2["path"] == "FALLBACK" and it2["admission_mode"] == "full" and "self-test T8" in str(it2.get("reason"))
      and g8.get("pass") is False and not it2.get("give_up"), f"L1 {it21.get('path')} | L59 {it2.get('path')} {it2.get('admission_mode')} {str(it2.get('reason'))[:100]} {g8.get('pass')}")
root = Path(tempfile.mkdtemp(prefix="rp_q1sum_"))
(root / "02_q1/run").mkdir(parents=True)
(root / "02_q1/exitcode").write_text("0\n")
(root / "02_q1/run/progress.txt").write_text("done:q1\n")
(root / "02_q1/run/stage_q1.json").write_text(json.dumps(r2, default=str))
ev = rs.Ev()
rs.check_q1(ev, json.loads(json.dumps(r2, default=str)))
check("J27 rp_summary (round 3) on the real stage_q1 record from the STUB: the module ran with opened bounds and a reduced sweep, which "
      "the stage record states (module_gates / full_sizes), so the whole Q1 record is INVALID evidence, never a pass or a B3 verdict "
      "(the B3 / conditional rules are exercised on the frozen module's own sweep by tests/control_from_producer.py variants)",
      not ev.B and any("Q1:" in x and ("module_gates" in x or "full_sizes" in x) for x in ev.X), f"{ev.B[:1]} {ev.X[:1]}")
ev = rs.Ev()
rs.check_q1(ev, json.loads(json.dumps(r1, default=str)))
check("J28 the same for the stub's 'clean' Q1 record: INVALID (opened bounds), never a pass", not ev.B and ev.X, f"{ev.B[:1]} {ev.X[:1]}")
rp.fast_module, rp.real_layer, rp.m0box = _orig_fm, _orig_rl, _orig_m0

bad = [n for n, okk in RESULTS if not okk]
print(f"\nJUDGE_IMAGE_CPU {len(RESULTS) - len(bad)}/{len(RESULTS)} OK" + (f"; FAILED {bad}" if bad else ""))
sys.exit(1 if bad else 0)
