#!/usr/bin/env python3
"""H200 image probe for the MoE track (seconds, no timing): is humming-kernels importable (research: the one SM90
NVFP4 x BF16 grouped GEMM in the image, A/B point vs our K1/K2), and is SGLang's SM90 K3 replacement
FusedPostExpertNormWeightedSumTRTLLM importable (Kimi: cheap A/B vs our moe_combine)? Prints the call signatures
and docstrings Sunday's A/B code needs. Never imported by a submission.

Output: `METRIC humming=0|1 humming_version=... k3_trtllm=0|1 ...` and `METRICS_JSON {...}`; exit 0 even when
nothing imports (the absence is the answer)."""
from __future__ import annotations

import importlib
import inspect
import json
import time

K3_MOD = "sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_trtllm"
K3_CLS = "FusedPostExpertNormWeightedSumTRTLLM"
K3_CUTE = "sglang.kernels.ops.muse_spark_v12.fi_trtllm_moe_finalize_with_rmsnorm_cutedsl"


def sig(obj) -> str:
    try:
        return str(inspect.signature(obj))[:600]
    except (TypeError, ValueError):
        return "?"


def doc(obj, n=600) -> str:
    return (inspect.getdoc(obj) or "").strip().replace("\n", " | ")[:n]


def main():
    t0 = time.time()
    out = {}
    try:
        import humming  # noqa: F401
        out["humming"] = 1
        out["humming_version"] = getattr(humming, "__version__", "?")
        out["humming_file"] = getattr(humming, "__file__", "?")
        for modname, fn in (("humming.ops.gemm", "humming_gemm"), ("humming.ops", "humming_gemm")):
            try:
                m = importlib.import_module(modname)
                f = getattr(m, fn)
                out["humming_gemm"] = f"{modname}.{fn}{sig(f)}"
                out["humming_gemm_doc"] = doc(f)
                break
            except Exception as e:  # noqa: BLE001
                out.setdefault("humming_gemm_err", f"{modname}: {type(e).__name__}: {str(e)[:200]}")
        for modname in ("humming.schema.modelopt", "humming.transform", "humming.tune.sm90"):
            try:
                m = importlib.import_module(modname)
                out[f"has_{modname}"] = sorted(n for n in dir(m) if not n.startswith("_"))[:40]
            except Exception as e:  # noqa: BLE001
                out[f"has_{modname}"] = f"{type(e).__name__}: {str(e)[:160]}"
    except Exception as e:  # noqa: BLE001
        out["humming"] = 0
        out["humming_err"] = f"{type(e).__name__}: {str(e)[:300]}"
    try:
        m = importlib.import_module(K3_MOD)
        c = getattr(m, K3_CLS)
        out["k3_trtllm"] = 1
        out["k3_init"] = sig(c.__init__) if inspect.isclass(c) else sig(c)
        out["k3_doc"] = doc(c)
        for meth in ("forward", "__call__", "forward_cute_dsl", "forward_cuda"):
            if hasattr(c, meth):
                out[f"k3_{meth}"] = sig(getattr(c, meth))
        out["k3_module_names"] = sorted(n for n in dir(m) if not n.startswith("_"))[:40]
    except Exception as e:  # noqa: BLE001
        out["k3_trtllm"] = 0
        out["k3_err"] = f"{type(e).__name__}: {str(e)[:300]}"
    try:
        m = importlib.import_module(K3_CUTE)
        out["k3_cutedsl"] = 1
        out["k3_cutedsl_names"] = sorted(n for n in dir(m) if not n.startswith("_"))[:40]
    except Exception as e:  # noqa: BLE001
        out["k3_cutedsl"] = 0
        out["k3_cutedsl_err"] = f"{type(e).__name__}: {str(e)[:200]}"
    out["probe_s"] = round(time.time() - t0, 1)
    for k, v in out.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            print(f"{k}: {v}")
    print(f"METRIC humming={out['humming']} k3_trtllm={out['k3_trtllm']} k3_cutedsl={out['k3_cutedsl']} "
          f"humming_version={str(out.get('humming_version', 'none')).replace(' ', '_')} probe_s={out['probe_s']}")
    print("METRICS_JSON " + json.dumps(out, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
