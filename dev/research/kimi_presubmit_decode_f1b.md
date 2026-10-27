NEEDS FIX

## 1. BLOCKER — `post_expert_norm` is stored as FP32 again

**File:line:** `problems/decode_layer/cand_f1b.py:2457` (FP32 storage), `:2493` (active use), `:1854-1870` and `:2112-2118` (FP32 combine interface). The related new mega-kernel path also assumes FP32 at `:1130`, `:1574-1600`, and `:2080`.

**What is wrong:** `_ms_setup` creates `state["ms"]["norm_w"]` as `(weights["post_expert_norm"].float() + 1.0).contiguous()`. `post_expert_norm` is a BF16 weight, so this explicitly violates the rule that BF16 weights remain BF16 (or a losslessly smaller representation) in `prepare`. This is the same violation that `cand_final_v2` fixed, reintroduced by the newer MoE snapshot. It is not dead code: `_ms_fused2` passes this tensor to `ext.combine`, whose new kernel and host binding require `const float*` / `data_ptr<float>()`.

**How confirmed:** Direct inspection of the full diff and the active call chain `prepare` → `_ms_setup` (`:4571`) → `_ms_moe` (`:4050`) → `_ms_fused2` → `combine`. The check-8e003102b3c64eaf profiles show `moe::moe_combine` executing on every scored shape. By contrast, `cand_final_v2.py:2001-2002` keeps the tensor BF16, `cand_final_v2.py:1589-1597` forms `1 + w` in FP32 inside the kernel, and `cand_final_v2.py:1741` asserts the input dtype. The 13/13 numerical pass does not detect this storage-rule violation because the arithmetic is equivalent.

**Fix:** Restore the `cand_final_v2` approach: keep `norm_w` as the original BF16 `post_expert_norm`, load it as BF16 in `moe_combine`, convert and add `1.f` in FP32 inside the kernel, and restore the host-side BF16 `TORCH_CHECK`. Also adapt the retained mega-kernel/GemmArgs path to consume that same BF16 tensor (or remove that path); otherwise fixing only `moe_combine` leaves the new FP32 assumption in place. Revalidate the exact corrected file before submission.

## Validation and other requested checks

- Reviewed `cand_f1b.py` SHA-256 `952f02b79d753cb8c61b1e5e97afe3c44fcd5367164b2952a572137ba6297b01` against `cand_final_v2.py`, including the C1 attention, 128-wide FA3, MoE, plan, stream, and PDL changes, plus the supplied reference/checks/baseline/notes and all three check profiles.
- Local `sm_120` validation via `dev/gpurun` passed eager and fresh-input CUDA-graph checks for: B1 sliding ctx10; B1 full ctx3000 page1 (split/group merge); B16 verify full ctx512 page1 with `kv_scale=0.015625`; and B16 verify sliding ctx512 page1. FA3 is unavailable locally, so the 128-wide case exercised its local fallback rather than the H200 FA3 kernel. These numerical passes do not mitigate the blocker above.
- The `AD_TABLE` span guard survived at `cand_f1b.py:1084-1093`; the new `C1_TABLE` has an equivalent guard at `:2798-2809`. The 128-wide path is page-1-gated at `:3937-3938` and clears incompatible scheduler metadata at `:3761`. Both outer and embedded `TUNE` flags are false (`:144`, `:2157`); `_graph_time` remains tuning-only, while `_warm_plans` performs correctness checks, not benchmarking.
- No additional concrete violation was found in fresh-input handling, attention coverage, split/counter resets, side-stream joins, or the active `k1pdl` dependency chain. In particular, K1's `griddep_wait()` at `:1755` precedes `phase_loop()` and therefore all of its activation loads; only router metadata and weight reads overlap the upstream row norm.

No `okc` command was run, and no candidate or existing source file was modified.
