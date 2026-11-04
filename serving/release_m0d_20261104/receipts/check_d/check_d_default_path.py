"""CPU-only default-path proof for the frozen M0d patch (run inside the judge image, no GPU, read-only mounts).

Environment: PYTHONPATH = the scratch export of base a55ab7d5 with patch.diff applied; NO SGLANG_* / OKC_* variable set.
"""
import ast, hashlib, json, os, re, sys, argparse, logging

OUT = {}
def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest()
def show(k, v): OUT[k] = v; print(f"{k}: {v}")

show("A.env_matching_SGLANG|OKC|MSFM|M0_BOX|TORCH_EXT|MAX_JOBS", {k: v for k, v in os.environ.items() if k.startswith(("SGLANG", "OKC", "MSFM", "M0_BOX", "TORCH_EXT", "MAX_JOBS"))})
show("A.cuda_visible_devices", repr(os.environ.get("CUDA_VISIBLE_DEVICES")))
import torch
show("A.torch", torch.__version__ + " cuda_available=" + str(torch.cuda.is_available()))
import sglang
show("A.sglang_file", sglang.__file__)
import sglang.srt.layers.moe.muse_spark_fast_moe as M
show("A.module_file", M.__file__)
show("A.module_md5", md5(M.__file__))
assert md5(M.__file__) == "36e9d2b9711455b78be3d1de0f9525e4"

# ---- B: switch defaults
from sglang.srt.environ import envs
show("B.SGLANG_ENABLE_MUSE_SPARK_FAST_MOE", envs.SGLANG_ENABLE_MUSE_SPARK_FAST_MOE.get())
show("B.EAGER_DONE_A", envs.SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A.get())
show("B.EAGER_DONE_A_SMALL_T", envs.SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A_SMALL_T.get())
show("B.arm_a_resolved (outside 4..32, inside 4..32)", M._arm_a())
show("B.SGLANG_FORCE_FUSED_OP_BACKEND", envs.SGLANG_FORCE_FUSED_OP_BACKEND.get() if hasattr(envs, "SGLANG_FORCE_FUSED_OP_BACKEND") else "n/a")

# ---- C: the judge's flags -> parsed + published
from sglang.srt.server_args import ServerArgs
JUDGE = ["--model-path", "meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
         "--speculative-draft-model-path", "RadixArk/Muse-Spark-Open-DFlash2", "--tp-size", "8", "--ep-size", "8",
         "--quantization", "modelopt_fp4", "--moe-runner-backend", "marlin", "--mem-fraction-static", "0.85",
         "--speculative-algorithm", "DFLASH", "--speculative-num-draft-tokens", "8",
         "--enable-hierarchical-cache", "--chunked-prefill-size", "16384", "--context-length", "131072",
         "--enable-cache-report", "--incremental-streaming-output", "--random-seed", "1234",
         "--max-running-requests", "32", "--cuda-graph-max-bs-decode", "32"]
p = argparse.ArgumentParser(); ServerArgs.add_cli_args(p); ns = p.parse_args(JUDGE)
GUARD_FIELDS = ["enable_two_batch_overlap", "enable_single_batch_overlap", "enable_pdmux", "tp_size", "ep_size",
                "moe_dp_size", "attn_cp_size", "enable_dp_attention", "moe_a2a_backend", "moe_runner_backend",
                "quantization", "speculative_algorithm", "enable_hierarchical_cache", "dtype", "disable_cuda_graph"]
show("C.parsed_judge_flags", {f: getattr(ns, f, "<no such arg>") for f in GUARD_FIELDS})

from sglang.srt.runtime_context import SpawnRanks, get_context, get_disagg, get_exec, get_parallel, publish, reset_context
try:
    kw = dict(model_path="dummy", tp_size=8, ep_size=8, quantization="modelopt_fp4", moe_runner_backend="marlin")
    reset_context(); publish(ServerArgs(**kw), role="test", ranks=SpawnRanks(world_rank=0, dp_rank=None))
    mode = "ServerArgs(model_path=dummy, tp=8, ep=8, modelopt_fp4, marlin) published"
except Exception as exc:
    mode = f"publish with tp8/ep8 failed ({type(exc).__name__}: {str(exc)[:200]}); falling back to ServerArgs(model_path='dummy')"
    reset_context(); publish(ServerArgs(model_path="dummy"), role="test", ranks=SpawnRanks(world_rank=0, dp_rank=None))
show("C.publish_mode", mode)
ov = get_exec().overlap
show("C.published enable_two_batch_overlap/enable_single_batch_overlap/enable_pdmux",
     (ov.enable_two_batch_overlap, ov.enable_single_batch_overlap, get_disagg().enable_pdmux))
try:
    par = get_parallel()
    show("C.published tp/ep/moe_tp/moe_dp", (par.tp_size, par.moe_ep_size, par.moe_tp_size, par.moe_dp_size))
except Exception as exc:
    show("C.published parallel read", f"{type(exc).__name__}: {str(exc)[:200]}")

# the namespace path of each guard field is what _check_serving_mode reads
from sglang.srt.arg_groups.arg_utils import namespace_of
nsmap = namespace_of(ServerArgs)
show("C.namespace_of", {f: nsmap.get(f) for f in ("enable_two_batch_overlap", "enable_single_batch_overlap", "enable_pdmux")})

# ---- D: guard on the published context, plus negative controls
show("D._check_serving_mode() [published, default flags]", M._check_serving_mode())
for flag in ("enable_two_batch_overlap", "enable_single_batch_overlap"):
    with get_exec().overlap.override(**{flag: True}):
        show(f"D.negative control {flag}=True", M._check_serving_mode())
with get_disagg().override(enable_pdmux=True):
    show("D.negative control enable_pdmux=True", M._check_serving_mode())
reset_context()
show("D.negative control unpublished context", M._check_serving_mode())

# ---- E: expert TP under tp8/ep8 (the layer's `expert_tp`)
from sglang.srt.runtime_context import derive_parallel_widths
w = derive_parallel_widths(tp_size=8, attn_cp_size=1, attn_dp_size=1, moe_ep_size=8, moe_dp_size=1, dcp_size=1, dcp_enabled=False)
show("E.derive_parallel_widths(tp8, ep8)", w)
show("E.expert_tp = moe_tp_size > 1", w["moe_tp_size"] > 1)

# ---- F: defines handed to nvcc for every scale-suffix state (no environment involved)
rows = {}
for prmt, sc6 in ((True, True), (True, False), (False, False)):
    main, small = M._kernel_defines(prmt=prmt, sc6=sc6)
    for name, d in (("main", main), ("small", small)):
        assert "-DOKC_DET=1" in d and "-DOKC_MRND=2" in d and "-DOKC_WGS=1" in d, d
    rows[f"prmt={int(prmt)} sc6={int(sc6)}"] = {"main": list(main), "small": list(small), "distinct_builds": len({main, small})}
show("F.kernel_defines (judge default arm A)", rows)

# ---- G: AST read: where DET reaches nvcc, and no caller bypasses the tail's defines
src = open(M.__file__).read()
tree = ast.parse(src)
callers = []
for node in ast.walk(tree):
    if isinstance(node, ast.Call):
        f = node.func
        nm = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)
        if nm in ("_ext", "_load_kernel", "_child_build"):
            callers.append((nm, node.lineno))
show("G.call sites of _ext/_load_kernel/_child_build (name, line)", callers)
lines = src.split("\n")
show("G.CUDA default define", [(i + 1, l.strip()[:110]) for i, l in enumerate(lines) if re.match(r"#define OKC_DET\b", l)])
show("G.python tail passes DET", [(i + 1, l.strip()[:150]) for i, l in enumerate(lines) if '"-DOKC_DET=1"' in l])
show("G.os.environ/getenv reads in module", [(i + 1, l.strip()[:100]) for i, l in enumerate(lines) if re.search(r"os\.environ|os\.getenv|getenv\(", l)])
print("OUT_JSON " + json.dumps(OUT, default=str))
