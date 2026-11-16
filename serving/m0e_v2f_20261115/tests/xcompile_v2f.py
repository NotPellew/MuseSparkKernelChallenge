#!/usr/bin/env python3
"""V2F T10 (DECISION_fable.md 3.8): cross-compile the tree's three Triton kernels for sm_90a with this Triton (3.8.0, the
judge image's version), CPU only, with the H200 configurations of gemm.py, then ptxas -v. No GPU, no H200.

  CUDA_VISIBLE_DEVICES= .venv-judge/bin/python -I -B serving/m0e_v2f_20261115/tests/xcompile_v2f.py --tree <v2f tree> \
      --helper problems/prefill_layer/tests [--out FILE]

The helper is the repo's problems/prefill_layer/tests/xcompile.py (md5 12f11258..., checked): triton.compile with a
GPUTarget("cuda", 90), then the bundled ptxas for sm_90a. Pass rules:
  - both GEMM variants (gate/up and down) use wgmma and no mma.sync, spill nothing, and keep the grid rounding as
    cvt.rni.f32.f32 (the kernel's rintf);
  - the decoder (gate/up and down, SC6 and plain) spills nothing and stores with vector stores (st.global.v*);
  - the launch shapes fit an H200's 227 KB of shared memory per block.
Register counts and shared memory are recorded. Prints XCOMPILE_V2F <ok>/<n> OK.
"""
import argparse
import hashlib
import json
import re
import sys
import types
from pathlib import Path

HELPER_MD5 = "12f112583f1053ab010404e95ef8a5c9"
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), str(detail)[:600]))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:400]}]" if detail != "" else ""), flush=True)


def load(tree: Path):
    root = tree / "python/sglang"
    for name, path in (("sglang", root), ("sglang.srt", root / "srt"), ("sglang.srt.layers", root / "srt/layers"),
                       ("sglang.srt.layers.moe", root / "srt/layers/moe")):
        m = types.ModuleType(name)
        m.__path__ = [str(path)]
        sys.modules[name] = m
    from sglang.srt.layers.moe.muse_spark_wgs import decode, gemm  # noqa: E402
    return decode, gemm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--helper", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    helper = Path(a.helper) / "xcompile.py"
    check("T10 the cross-compile helper is the pinned file", hashlib.md5(helper.read_bytes()).hexdigest() == HELPER_MD5)
    sys.path.insert(0, str(Path(a.helper)))
    from xcompile import xcompile  # noqa: E402
    import triton  # noqa: E402

    decode, gemm = load(Path(a.tree))
    rec = {"triton": triton.__version__, "kernels": {}}
    smem_limit = 232448  # sm_90: 227 KB of dynamic shared memory per block
    for gated, cfg in ((True, gemm.GATE_UP_CONFIG), (False, gemm.DOWN_CONFIG)):
        name = "gemm gate/up" if gated else "gemm down"
        sig = dict(a_ptr="*bf16", rows_ptr="*i64" if gated else "*bf16", w_ptr="*bf16", slot_ptr="*i32", expert_ptr="*i32",
                   gs_ptr="*fp32", norm_ptr="*fp32" if gated else "*bf16", out_ptr="*bf16" if gated else "*fp32",
                   num_m="i32", slot_base="i32")
        ce = dict(K=4096, N=4096, GATED=gated, BLOCK_M=128, BLOCK_N=cfg["BLOCK_N"], BLOCK_K=cfg["BLOCK_K"],
                  GROUP_M=cfg["GROUP_M"])
        try:
            info, k = xcompile(gemm._expert_gemm_kernel, sig, ce, num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
                               nodiv=("num_m", "slot_base"))
            ptx = k.asm["ptx"]
            info["cvt_rni"] = len(re.findall(r"cvt\.rni\.f32\.f32", ptx))
            info["ex2_approx"] = len(re.findall(r"ex2\.approx", ptx))
            info["wgmma_form"] = sorted(set(re.findall(r"wgmma\.mma_async\.sync\.aligned\.(\S+)", ptx)))
        except Exception as exc:  # noqa: BLE001
            info = {"err": f"{type(exc).__name__}: {str(exc)[:300]}"}
        rec["kernels"][name] = info
        check(f"T10 {name} ({cfg}) for sm_90a: wgmma, no mma.sync, no spill, cvt.rni kept, shared memory within 227 KB",
              not info.get("err") and info.get("wgmma", 0) > 0 and info.get("mma_sync") == 0 and info.get("spill") == 0
              and info.get("cvt_rni", 0) > 0 and info.get("smem", 1 << 30) <= smem_limit, info)
    for gated in (True, False):
        for sc6 in (True, False):
            name = f"decode {'gate/up' if gated else 'down'} sc6={int(sc6)}"
            rows = 8192 if gated else 4096
            sig = dict(bank_ptr="*u8", words_ptr="*i32", rowmap_ptr="*i32", bits_ptr="*i32", out_ptr="*bf16",
                       expert_base="i32", out_row_base="i32")
            ce = dict(BLOCK_BYTES=8192 + (768 if sc6 else 1024), R=rows, K=4096, GATED=gated, SC6=sc6)
            try:
                info, k = xcompile(decode._decode_block_kernel, sig, ce, num_warps=4, num_stages=1,
                                   nodiv=("expert_base", "out_row_base"))
                ptx = k.asm["ptx"]
                info["vector_stores"] = len(re.findall(r"st\.global(?:\.\w+)*\.v[248]", ptx))
                info["scalar_stores"] = len(re.findall(r"st\.global(?:\.(?!v\d)\w+)*\.(?:b16|u16|b32)\s", ptx))
            except Exception as exc:  # noqa: BLE001
                info = {"err": f"{type(exc).__name__}: {str(exc)[:300]}"}
            rec["kernels"][name] = info
            check(f"T10 {name} for sm_90a: no spill, vector stores along K", not info.get("err") and info.get("spill") == 0
                  and info.get("vector_stores", 0) > 0, info)
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"XCOMPILE_V2F {n_ok}/{len(RESULTS)} OK  triton {triton.__version__}")
    rec["results"] = RESULTS
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
