# Quick pre-check review: cand_keell_p.py

Reviewed 2026-11-02 10:42:28 UTC. Verdict: **BLOCKED** for this exact file/MD5.

Target MD5 verified: `7cefa8b318834f2822643cec5d549f72`. Original MD5 also verified: `1ff2d8c440ec271a895829f537bb8c83`.

## Blocker

### 1. Native Q/K and attention BF16 boundary repairs are no-ops

`cand_keell_p.py:442-444` defines:

```cpp
__device__ __forceinline__ float pr8(float x) {
  return x;
}
```

Therefore the newly added native Q/K normalization and post-RoPE calls at `cand_keell_p.py:1702`, `:1713`, `:1740`, `:1751`, `:1804`, and `:1815` perform no BF16 rounding. The same identity helper also leaves the completed-attention boundary unrounded at `:964`, `:1125-1126`, `:2876`, `:2934`, and `:3052`. This violates the team's HARD requirement to keep every SGLang BF16 activation boundary and contradicts the audit's Q/K/RoPE and attention-output PASS claims. The Triton fallback's explicit `.to(tl.bfloat16)` edits do not repair the native attention path.

**Concrete fix:** make the helper actually round to BF16 and return FP32, for example:

```cpp
__device__ __forceinline__ float pr8(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
```

Alternatively, introduce a dedicated BF16-rounding helper and use it at every required Q/K, RoPE, and completed-attention site. Rebuild the attention extension, verify the new source diff/MD5, and rerun H200 correctness before another check review.

## Residual risks

- No H200 execution was performed here. WGS at T=1/8, empty-local-route draws, PRMT/SC6 variants, and the Marlin-only fallback still need device correctness coverage. Source inspection does show that the `nj==0` guard reaches the normal final pass, which writes zero for tokens with no local routes.
- The FP32 `ybuf` store/read types match in the active WGS/B4 source, but numerical and replay behavior after the boundary changes remains unmeasured.
- Cold prepare duration (including native builds and `tvm_ffi` host linking) and total judge runtime are unknown; the 300 s prepare limit is not established by this CPU review.
- The target adds no imports relative to the original. The original imports the same `tvm_ffi` modules and has author-reported judge runs, which is positive evidence for judge dependency availability, but not a local ABI/link test.
- Per-layer MoE format keys, one-layout selection, FP32 small-T routing, and the final dispatch were source-checked; multi-layer device interleaving and CUDA-graph replay races remain untested here.
- AST parsing passed for both files and the target is 989,785 bytes. No OKC, git, GPU, install, or network command was run.
