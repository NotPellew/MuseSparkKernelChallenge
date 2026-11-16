#!/usr/bin/env python3
"""M4 (DECISION_fable.md sections 2 and 6): replay N layers through a tree's real quantization hook and real admission on
the local GPU with PyTorch's real caching allocator, the WGS kernel stubbed, and measure what stays reserved but
unallocated after the load (what SGLang counts as weight memory but no tensor holds).

  dev/gpurun .venv-judge/bin/python -I -B serving/m0e_v2d_20261113/tests/replay_alloc_gpu.py --tree <tree> --out <json> \\
      [--layers 4] [--expect v2c|v2d]

What runs for real:
- the hook, `MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin`, extracted from the tree's own base file and run
  with real torch: its marking, admission call, native deletion and any `torch.cuda.empty_cache()` it has;
- admission (`prepare_layer`, `_prepare`, the watchdog), packing (`build_banks`, `verify_banks` twice), runner
  (`FastMoe`, `run` with its own `out`, id and weight casts, and `shared_state`, so the scratch is allocated where the
  tree allocates it), the self-test and the mixed check with their FP64 references.
What is stubbed, as the decision lists: `check_layer` (None), `build.load_kernel` (a stand-in extension), the self-test's
`_check_norm_semantics` (it runs stock's Triton finalize), the device facts of the hook (`_fast_moe_may_run` True; the
local GPU is sm_120) and the switch. The stand-in extension's `wgs_moe_forward` writes the self-test's own FP64
reference for exactly the rows it is given (found through a weak reference by the input's address, so no tensor lives
longer than in the tree) or zeros where no reference exists (the empty-route launches), so every check passes and
every layer is admitted, as on the real weights.

The checkpoint tensors of all layers are created up front at the real shapes, as after `load_weights`, with in-place
random fill (no temporaries): codes uint8 [32, 8192, 2048] and [32, 4096, 2048], block scales in 0x40..0x7E (SC6 and
PRMT exact) as float8_e4m3fn [32, 8192, 256] and [32, 4096, 256], global scales 1.0.

After the last layer: synchronize, `empty_cache`, then `memory_allocated`, `memory_reserved`,
`memory_stats()["inactive_split_bytes.all.current"]`, `mem_get_info` and the partly used segments of `memory_snapshot`.
--expect v2c checks the decision's prediction for v2c (reserved - allocated in 700-850 MiB for 4 layers; under 500 MiB
is the stop rule: H1 not reproduced); --expect v2d checks reserved - allocated < 64 MiB and the allocated delta equal to
the tensor arithmetic (N x -24 MiB per SC6 layer + the 157 MiB scratch, within 2 MiB: the allocator's segment rounding).
--prewarm-blas runs one FP64 matmul first, so cuBLAS's 32 MiB workspace (the process's, not the patch's) is allocated
before the measured load; the stage 1 suites use it. Exit 0 iff the expectation holds.
V2E (serving/m0e_v2e_20261114; edits marked V2E): admission now also runs the regroup check (runner.run_regrouped against
runner.run on 1,536 mixed-route tokens) on the first layer, so a launch with no registered reference (the regroup
check's chunk loop and its regrouped launches) runs tests/standin_wgs.py's StandInExt (route()'s expert sort, ybuf rows,
the kernel's final pass) instead of writing zeros; the empty-route launches give zeros as before. --expect v2e is
--expect v2d's criterion with the v2e scratch (+2 x 384 x 4096 bf16 launch buffers, 6 MiB) and the regroup check run
once and passed (the real Triton finalize runs on this GPU).
V2F (serving/m0e_v2f_20261115; edits marked V2F): admission also runs the decode-once checks on the first prmt layer
(selftest.check_decode: the real decoder against the checkpoint dequant; selftest.check_decode_once: run_regrouped with
every routed expert decoded once, real decoder and GEMMs, against the chunk loop). The chunk loop here runs the
stand-in kernel, which does not compute the experts, so decode_once_statistic is wrapped: the real function runs (all
its allocations and launches) and its value is recorded but replaced by 0; tests/decode_gemm_gpu.py's T7 checks that
path's numerics against the FP64 oracle. On a GPU other than SM90 gemm.py's tile configurations are set to
decode_gemm_gpu.LOCAL_CONFIG (this GPU cannot hold the H200 tiles). --expect v2f is --expect v2e's criterion and the
decode-once checks run once and passed.
"""
import argparse
import ast
import json
import logging
import sys
import textwrap
import time
import types
import weakref
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # V2E
import standin_wgs as SW  # noqa: E402  V2E

MIB = 1 << 20
N_LOC, H, I = 32, 4096, 4096
MUSE_EP8 = {"num_local_experts": N_LOC, "hidden_size": H, "intermediate_size_per_partition": I, "top_k": 8,
            "global_num_experts": 256, "params_dtype": torch.bfloat16,
            "moe_runner_config": types.SimpleNamespace(is_gated=True)}
NATIVE_BYTES = 905_969_664  # 512 + 64 + 256 + 32 MiB per layer (the four code and block-scale tensors)
SC6_BANK_BYTES = 587_202_560 + 293_601_280
SCRATCH_BYTES = 164_685_344  # runner._make_scratch: int32 32,800 + fp32 71,329,280 + bf16 93,323,264
LAUNCH_BUF_BYTES = 2 * 384 * 4096 * 2  # V2E: shared_state's xbuf and obuf (bf16 [384, 4096] each)


class StubNorm(torch.nn.Module):
    def __init__(self, dev):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(H, dtype=torch.bfloat16, device=dev), requires_grad=False)
        self.eps = 1e-8

    def _get_effective_weight(self):
        return self.weight + 1.0


def install_stubs(tree: Path):
    root = tree / "python/sglang"
    for name, path in (("sglang", root), ("sglang.srt", root / "srt"), ("sglang.srt.layers", root / "srt/layers"),
                       ("sglang.srt.layers.moe", root / "srt/layers/moe"), ("sglang.kernels", root / "kernels"),
                       ("sglang.kernels.ops", root / "kernels/ops"), ("sglang.kernels.ops.moe", root / "kernels/ops/moe"),
                       ("sglang.srt.layers.muse_spark", root / "srt/layers/muse_spark")):
        m = types.ModuleType(name)
        m.__path__ = [str(path)]
        sys.modules[name] = m
    rc = types.ModuleType("sglang.srt.runtime_context")
    rc.get_parallel = lambda: types.SimpleNamespace(moe_ep_size=8, moe_ep_rank=2)
    sys.modules["sglang.srt.runtime_context"] = rc
    ml = types.ModuleType("sglang.srt.layers.muse_spark.muse_spark_layers")
    ml.MuseSpark1xRMSNormWithInputScale = StubNorm
    sys.modules["sglang.srt.layers.muse_spark.muse_spark_layers"] = ml
    import sglang.srt.layers.moe.muse_spark_wgs.admission as admission  # noqa: E402
    return admission


def load_hook(tree: Path):
    """The tree's hook functions and two methods, executed with REAL torch against a stub base class."""
    src = (tree / "python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py").read_text()
    t = ast.parse(src)
    want_fn = {"_fast_moe_may_run", "_prepare_fast_moe", "_fast_moe_eligible"}
    parts = [ast.get_source_segment(src, n) for n in t.body
             if (isinstance(n, ast.FunctionDef) and n.name in want_fn)
             or (isinstance(n, ast.Assign) and any(getattr(x, "id", "").startswith("_FAST_MOE_") for x in n.targets))]
    cls = next(n for n in t.body if isinstance(n, ast.ClassDef) and n.name == "MuseSparkNvFp4FusedMoEMethod")
    meths = [ast.get_source_segment(src, n) for n in cls.body
             if isinstance(n, ast.FunctionDef) and n.name in ("_process_weights_for_marlin", "restore_weights_before_loading")]
    aliases = next(ast.get_source_segment(src, n) for n in cls.body if isinstance(n, ast.Assign)
                   and getattr(n.targets[0], "id", "") == "_MARLIN_PARAM_ALIASES")
    envs = types.SimpleNamespace(SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=types.SimpleNamespace(get=lambda: True))
    ns = {"torch": torch, "envs": envs, "logger": logging.getLogger("replay_hook")}
    body = "\n\n".join(parts) + "\n\nclass _Base:\n    def process_weights_after_loading(self, layer):\n        layer.stock = True\n" \
           "    def restore_weights_before_loading(self, layer):\n        layer.restored = True\n\nclass Hook(_Base):\n" \
           "    quant_config = type('Q', (), {'group_size': 16})()\n" + textwrap.indent(aliases, "    ") + "\n" \
           + "\n".join(textwrap.indent(textwrap.dedent(m), "    ") for m in meths) + "\n"
    exec(compile(body, "hook_extract", "exec"), ns)
    ns["_fast_moe_may_run"] = lambda: True  # the local GPU is sm_120; the kernel is stubbed
    return ns


class Layer(torch.nn.Module):
    num_marlin_layers = 10**6  # no per-rank summary line

    def __init__(self, dev, gen):
        super().__init__()
        for key, value in MUSE_EP8.items():
            setattr(self, key, value)
        self.local_expert_offset, self._expert_map, self.fast_moe = 64, None, None

        def codes(*shape):
            return torch.empty(shape, dtype=torch.uint8, device=dev).random_(0, 256, generator=gen)

        def scales(*shape):
            return torch.empty(shape, dtype=torch.uint8, device=dev).random_(0x40, 0x7F, generator=gen).view(torch.float8_e4m3fn)

        p = lambda t: torch.nn.Parameter(t, requires_grad=False)  # noqa: E731
        self.gate_up_proj = p(codes(N_LOC, 2 * I, H // 2))
        self.gate_up_proj_weight_scale = p(scales(N_LOC, 2 * I, H // 16))
        self.down_proj = p(codes(N_LOC, H, I // 2))
        self.down_proj_weight_scale = p(scales(N_LOC, H, I // 16))
        self.gate_up_proj_weight_scale_2 = p(torch.ones(N_LOC, 2, device=dev))
        self.down_proj_weight_scale_2 = p(torch.ones(N_LOC, device=dev))
        self._modules["post_expert_norm"] = StubNorm(dev)


DECODE_ONCE_VALUES = []  # V2F: the wrapped decode-once statistic's real values


def stub_admission(adm, tree):  # V2E: tree (the csrc constants of the stand-in)
    st = adm.selftest
    if hasattr(st, "decode_once_statistic"):  # V2F (absent from the v2c / v2d / v2e trees)
        real_once = st.decode_once_statistic

        def decode_once_statistic(fast, layer):  # runs for real; its value is meaningless against the stand-in
            DECODE_ONCE_VALUES.append(real_once(fast, layer))
            return 0.0

        st.decode_once_statistic = decode_once_statistic
        if torch.cuda.get_device_capability() != (9, 0):  # this GPU cannot hold the H200 tiles
            import decode_gemm_gpu

            adm.runner.gemm.GATE_UP_CONFIG = dict(decode_gemm_gpu.LOCAL_CONFIG)
            adm.runner.gemm.DOWN_CONFIG = dict(decode_gemm_gpu.LOCAL_CONFIG)
    standin = SW.StandInExt(SW.csrc_constants(tree), lo=64)  # V2E
    refs = []  # (weakref to x, weakref to its reference): no tensor lives longer than in the tree

    real_reference = st._reference

    def reference(*, x, **kw):
        ref = real_reference(x=x, **kw)
        refs.append((weakref.ref(x), weakref.ref(ref)))
        return ref

    class Ext:
        __name__ = "replay_stand_in"

        @staticmethod
        def wgs_moe_forward(weights, scratch, x, ids, tw, out, lo, nloc, grid):
            ptr = x.data_ptr()
            for wx, wr in refs:
                bx, br = wx(), wr()
                if bx is None or br is None:
                    continue
                start, rows = bx.data_ptr(), bx.shape[0]
                if start <= ptr < start + rows * bx.stride(0) * bx.element_size():
                    r0 = (ptr - start) // (bx.stride(0) * bx.element_size())
                    out.copy_(br[r0:r0 + x.shape[0]])
                    return
            standin.wgs_moe_forward(weights, scratch, x, ids, tw, out, lo, nloc, grid)  # V2E (was out.zero_())

    adm.check_layer = lambda layer, group_size: None
    adm.build.load_kernel = lambda defines, deadline: Ext()
    st._check_norm_semantics = lambda norm, eff: "norm:stub"
    st._reference = reference


def stats(dev) -> dict:
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(dev)
    ms = torch.cuda.memory_stats(dev)
    alloc, res = torch.cuda.memory_allocated(dev), torch.cuda.memory_reserved(dev)
    partial = []
    for seg in torch.cuda.memory_snapshot():
        if seg.get("device") == dev.index and seg["allocated_size"] < seg["total_size"]:
            partial.append({"segment_mib": round(seg["total_size"] / MIB, 2), "allocated_mib": round(seg["allocated_size"] / MIB, 2)})
    return {"allocated": alloc, "reserved": res, "reserved_minus_allocated": res - alloc,
            "inactive_split_bytes": ms.get("inactive_split_bytes.all.current", 0), "mem_get_info_free": free,
            "mem_get_info_total": total, "partly_used_segments": sorted(partial, key=lambda s: -s["segment_mib"])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--expect", choices=("v2c", "v2d", "v2e", "v2f", "none"), default="none")  # V2E: v2e; V2F: v2f
    ap.add_argument("--prewarm-blas", action="store_true",
                    help="run one FP64 matmul before the checkpoint tensors exist, so cuBLAS's workspace (a long-lived "
                         "allocation of the process, not of the patch) gets its own segment before the measured load")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    tree = Path(a.tree)
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    adm = install_stubs(tree)
    stub_admission(adm, tree)  # V2E
    ns = load_hook(tree)
    if a.prewarm_blas:
        w = torch.ones(64, 64, dtype=torch.float64, device=dev)
        (w @ w).sum().item()
        del w
        torch.cuda.empty_cache()
    gen = torch.Generator(device=dev).manual_seed(20261113)
    layers = [Layer(dev, gen) for _ in range(a.layers)]
    before = stats(dev)
    rec = {"tree": str(tree), "layers": a.layers, "torch": torch.__version__, "device": torch.cuda.get_device_name(dev),
           "alloc_conf": __import__("os").environ.get("PYTORCH_CUDA_ALLOC_CONF"), "prewarm_blas": a.prewarm_blas,
           "before": before, "per_layer": []}
    for i, layer in enumerate(layers):
        t0 = time.monotonic()
        ns["Hook"]()._process_weights_for_marlin(layer)
        dt = time.monotonic() - t0
        torch.cuda.synchronize(dev)
        rec["per_layer"].append({"layer": i, "fast": layer.fast_moe is not None, "hook_s": round(dt, 3),
                                 "natives_left": [n for _, n in ns["Hook"]._MARLIN_PARAM_ALIASES if n in layer._parameters],
                                 "allocated": torch.cuda.memory_allocated(dev), "reserved": torch.cuda.memory_reserved(dev)})
    after = stats(dev)
    rec["after"] = after
    delta = after["allocated"] - before["allocated"]
    fast = sum(1 for r in rec["per_layer"] if r["fast"])
    want_delta = fast * (SC6_BANK_BYTES - NATIVE_BYTES) + SCRATCH_BYTES + (LAUNCH_BUF_BYTES if a.expect in ("v2e", "v2f") else 0)
    rma = after["reserved_minus_allocated"]
    rec["summary"] = {"fast_layers": fast, "allocated_delta": delta, "allocated_delta_mib": round(delta / MIB, 2),
                      "tensor_arithmetic_delta": want_delta, "tensor_arithmetic_delta_mib": round(want_delta / MIB, 2),
                      "reserved_minus_allocated_mib": round(rma / MIB, 2),
                      "inactive_split_mib": round(after["inactive_split_bytes"] / MIB, 2),
                      "free_drop_mib": round((before["mem_get_info_free"] - after["mem_get_info_free"]) / MIB, 2),
                      "regroup_check": [str(v) for v in getattr(adm, "_REGROUP", {}).values()],  # V2E
                      "regroup_failed": list(getattr(adm.runner, "REGROUP_FAILED", [])),  # V2E
                      "decode_check": [str(v) for v in getattr(adm, "_DECODE", {}).values()],  # V2F
                      "decode_once_failed": list(getattr(adm.runner, "DECODE_ONCE_FAILED", [])),  # V2F
                      "decode_once_statistic_vs_standin": DECODE_ONCE_VALUES}  # V2F (not judged)
    ok = fast == a.layers
    if a.expect == "v2c":
        ok = ok and 700 * MIB <= rma <= 850 * MIB
        rec["summary"]["stop_rule_h1_not_reproduced"] = rma < 500 * MIB
    elif a.expect == "v2d":
        # 2 MiB: one segment-rounding unit. A fresh segment is rounded up to 2 MiB and a rest of at most 1 MiB is not
        # split off, so a new 89 MiB tensor (the bf16 scratch) counts 90 MiB allocated (MEASURED: +1.03 MiB)
        ok = ok and rma < 64 * MIB and abs(delta - want_delta) <= 2 * MIB
    elif a.expect == "v2e":  # V2E: v2d's criterion, and the regroup check ran once and passed
        ok = (ok and rma < 64 * MIB and abs(delta - want_delta) <= 2 * MIB and not adm.runner.REGROUP_FAILED
              and list(adm._REGROUP.values()) == ["passed"])
    elif a.expect == "v2f":  # V2F: v2e's criterion, and the decode-once checks ran once and passed
        ok = (ok and rma < 64 * MIB and abs(delta - want_delta) <= 2 * MIB and not adm.runner.REGROUP_FAILED
              and list(adm._REGROUP.values()) == ["passed"] and not adm.runner.DECODE_ONCE_FAILED
              and list(adm._DECODE.values()) == ["passed"] and len(DECODE_ONCE_VALUES) == 1)
    rec["summary"]["expect"], rec["summary"]["prewarm_blas"], rec["summary"]["pass"] = a.expect, a.prewarm_blas, ok
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec["summary"], indent=1))
    print(f"REPLAY {a.expect} prewarm_blas={a.prewarm_blas} {'PASS' if ok else 'FAIL'}: {fast}/{a.layers} fast, reserved-allocated {rma / MIB:.1f} MiB, "
          f"allocated delta {delta / MIB:.2f} MiB (tensor arithmetic {want_delta / MIB:.2f} MiB)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
