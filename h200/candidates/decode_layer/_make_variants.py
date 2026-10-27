"""Builds the derived decode_layer candidates in this folder (h200 decode_layer track, 2026-10-24). Never touches
problems/decode_layer/ (read-only source of the pinned copies).

  f2  (10_cand_f2r2d.py): set_plans.py on cand_f1a.py with the judge's r2d sweep picks (log 6b206a1743c94c0c
      [plans_diff]), plus an `# h200:` line 2. Built once with:
        python problems/decode_layer/set_plans.py problems/decode_layer/cand_f1a.py /tmp/dl_f2_raw.py "<plans_diff>"
  *_nw: the BF16 post_expert_norm fix (orchestrator 19:10 UTC rule "BF16 weights stay BF16"; same pattern as
      cand_final_v2.py / ../moe_w4a16/cand_tune3_frozen_bf16nw.py) applied to a round-2 file: every round-2 file
      (r2a..r2e, r2s, f1a, f1b) still stores (w.float() + 1.0) as FP32 for the embedded MS combine. After the
      patch the state keeps the BF16 weight as given and moe_combine forms 1.f + w in FP32 (bit-identical output).
      The (unused in this layer: no MS mega variants are ever built) moe_mega SSQ epilogue keeps its fp32 pointer.

usage: python h200/candidates/decode_layer/_make_variants.py   (rewrites 11_cand_f2r2d_nw.py, 21_cand_f1b_nw.py, 31_cand_f1a_nw.py)
       python h200/candidates/decode_layer/_make_variants.py <in.py> <out.py> ["note"]   (paths relative to this folder or absolute)
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

KERNEL_OLD = """                                                   const float* __restrict__ y, const float* __restrict__ nw,
                                                   __nv_bfloat16* __restrict__ out, int lstart, int lcount) {"""
KERNEL_NEW = """                                                   const float* __restrict__ y, const __nv_bfloat16* __restrict__ nw,
                                                   __nv_bfloat16* __restrict__ out, int lstart, int lcount) {"""
LOAD_OLD = """  const float4 n0 = __ldg(reinterpret_cast<const float4*>(nw) + tid * 2);
  const float4 n1 = __ldg(reinterpret_cast<const float4*>(nw) + tid * 2 + 1);
"""
LOAD_NEW = """  // nw is the BF16 post_expert_norm as given (BF16 weights stay BF16); 1 + w is formed here in FP32,
  // bit-identical to the former prepare-time fp32 (w.float() + 1.0).
  const uint4 nraw = __ldg(reinterpret_cast<const uint4*>(nw) + tid);
  const __nv_bfloat162* nh = reinterpret_cast<const __nv_bfloat162*>(&nraw);
  const float2 f0 = __bfloat1622float2(nh[0]), f1 = __bfloat1622float2(nh[1]);
  const float2 f2 = __bfloat1622float2(nh[2]), f3 = __bfloat1622float2(nh[3]);
  const float4 n0 = make_float4(1.f + f0.x, 1.f + f0.y, 1.f + f1.x, 1.f + f1.y);
  const float4 n1 = make_float4(1.f + f2.x, 1.f + f2.y, 1.f + f3.x, 1.f + f3.y);
"""
HOST_OLD = """  const float* yp = y.data_ptr<float>();
  const float* np_ = nw.data_ptr<float>();
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  int ls = (int)lstart, lc = (int)lcount;
  void* args[] = {(void*)&ip, (void*)&tp, (void*)&yp, (void*)&np_, (void*)&op, &ls, &lc};
  const void* fn = pdl ? (const void*)moe::moe_combine<true> : (const void*)moe::moe_combine<false>;"""
HOST_NEW = """  const float* yp = y.data_ptr<float>();
  TORCH_CHECK(nw.scalar_type() == at::kBFloat16, "combine: post_expert_norm must be bf16");
  const __nv_bfloat16* np_ = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  int ls = (int)lstart, lc = (int)lcount;
  void* args[] = {(void*)&ip, (void*)&tp, (void*)&yp, (void*)&np_, (void*)&op, &ls, &lc};
  const void* fn = pdl ? (const void*)moe::moe_combine<true> : (const void*)moe::moe_combine<false>;"""
STATE_OLD = """        st = {"norm_w": (weights["post_expert_norm"].float() + 1.0).contiguous(),"""
STATE_NEW = """        st = {"norm_w": weights["post_expert_norm"].to(torch.bfloat16).contiguous(),  # BF16 as given; combine adds 1 in FP32"""


def patch_bf16nw(src: str, note: str) -> str:
    for old, new in ((KERNEL_OLD, KERNEL_NEW), (LOAD_OLD, LOAD_NEW), (HOST_OLD, HOST_NEW), (STATE_OLD, STATE_NEW)):
        assert src.count(old) == 1, f"pattern not found exactly once: {old[:70]!r}"
        src = src.replace(old, new)
    assert 'post_expert_norm"].float() + 1.0' not in src
    lines = src.split("\n")
    assert lines[0].startswith("# okc: problem=muse_decode_layer")
    if lines[1].startswith("# h200:"):
        lines[1] = lines[1] + " + BF16 post_expert_norm fix (_make_variants.py)"
    else:
        lines.insert(1, f"# h200: {note}")
    return "\n".join(lines)


JOBS = [  # (source in this folder, output, note)
    ("10_cand_f2r2d.py", "11_cand_f2r2d_nw.py", None),
    ("20_cand_f1b.py", "21_cand_f1b_nw.py",
     "f1b_nw = cand_f1b (check 8e003102b3c64eaf) + BF16 post_expert_norm fix (_make_variants.py); outputs bit-identical"),
    ("30_cand_f1a.py", "31_cand_f1a_nw.py",
     "f1a_nw = cand_f1a (check a5d215bdfaf24cf0) + BF16 post_expert_norm fix (_make_variants.py); outputs bit-identical"),
]

if __name__ == "__main__":
    # no args: the JOBS above; or: _make_variants.py <in.py> <out.py> "<note>"  (e.g. a freeze2.py output of r2e)
    jobs = JOBS if len(sys.argv) < 3 else [(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else
                                             f"{Path(sys.argv[2]).stem} = {Path(sys.argv[1]).name} + BF16 post_expert_norm fix")]
    for src_name, out_name, note in jobs:
        src = (HERE / src_name).read_text()
        out = patch_bf16nw(src, note or "")
        (HERE / out_name).write_text(out)
        print(f"wrote {out_name}  sha256 {hashlib.sha256(out.encode()).hexdigest()}  (from {src_name})")
    sys.exit(0)
