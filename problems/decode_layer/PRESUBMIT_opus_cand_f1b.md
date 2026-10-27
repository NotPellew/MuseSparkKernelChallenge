# Pre-submit review: cand_f1b.py (check 8e003102b3c64eaf, 1.493x)

Reviewer: Opus pre-submit agent, 2026-10-24 (~06:20-07:10 local).
Board file for comparison: cand_final_v2.py (scored run ad39fa0aac9c4a5f, 1.426x; content_hash da6f400d... = cand_final_v2.py, recomputed).
No okc check or submit spent. Candidate files untouched. Scratch is in /tmp/rev_f1b/ (logs, tab.py, stress.py).

## Verdict: NEEDS FIX. Do not submit cand_f1b.py as it is.
- **B1 (blocker, verified):** the BF16 post_expert_norm fix did not survive. cand_f1b stores an FP32 `(w.float() + 1.0)` copy of a BF16 weight in prepare. This is the violation that was already caught once.
- After the fix (bit-identical outputs), the file needs its own check, because it is a different file. Everything else is clean:
  - integrity;
  - span guards;
  - PDL;
  - side streams;
  - workspaces;
  - local tests, scored shapes, nearby shapes and odd shapes;
  - race stress.
- **P1 (minor, perf, verified on judge data):** verify-32 sliding is the one shape slower than the board file. It runs 1.347x vs 1.413/1.423, about -4.5%. The cause is the MS table's T256 K1 entry. The one-line fix could ride along in the same fix check.

## Hash proof: MATCH
- `python3 dev/okc_hash.py 8e003102b3c64eaf problems/decode_layer/cand_f1b.py` prints MATCH. The job is done and its content_hash is 11f07bb0...8c44.
- cand_f1a.py differs from cand_f1b.py only in DEFAULT_PLANS (the k1pdl keys). Its first 4094 lines and its tail are identical.

## Findings

### B1 BLOCKER (verified by code): FP32 copy of the BF16 post_expert_norm in prepare
- **Where in cand_f1b.py:**
  - :2457 `st = {"norm_w": (weights["post_expert_norm"].float() + 1.0).contiguous(), ...}`
  - consumed as `const float* nw` in `moe_combine` (:1855; float4 loads :1869-1870);
  - passed through `combine()` (:2112-2117, `nw.data_ptr<float>()`);
  - called from `_ms_fused2` (:2493), which is the path every bucket runs (moe=ms, T <= 1024).
- **How the board file does it:**
  - cand_final_v2.py:2001 stores `weights["post_expert_norm"].to(torch.bfloat16)`.
  - `moe_combine` loads 8 bf16 values (uint4) and forms `1.f + w` in FP32 (:1589-1596).
  - :1741 TORCH_CHECKs bf16.
  - Outputs are bit-identical: it is the same IEEE FP32 add, done at a different time.
- **Cause.** The f1b lineage is cand_r2a -> r2m -> r2c -> r2d -> patch_fix.py -> set_plans.py.
  - cand_r2a was built at 18:54 UTC, before the 19:10 UTC fix order.
  - patch_fix.py carries only F1, F2 and the h128 page gate.
- **Same defect elsewhere:** cand_f1a, r2a, r2c, r2d, r2e, r2m, r2s, cand_final, int2. Also **submission.py**, which is byte-identical to cand_final.py (sha 69962269...). Only cand_final_v2.py and cand_final_bf16nw.py are fixed.
- **Rule broken:** "BF16 weights stay BF16". SGLang itself stores BF16 (1+w) here (baseline.py `post_expert_w`).
- **Fix:**
  1. Port cand_final_v2's `moe_combine` and `combine()`: a `const __nv_bfloat16* nw` argument, a uint4 load, `1.f +` in FP32, and the TORCH_CHECK for bf16.
  2. Store `weights["post_expert_norm"].to(torch.bfloat16).contiguous()`.
  3. Delete the dead mega path: `moe_mega`, host `mega()` (`a.nw = nw.data_ptr<float>()` :2080) and the `SSQ` epilogue that reads `a.nw` as fp32 (:1130, :1588).
     - It is unreachable (`_ms_MVARIANTS[:] = []`, and the host table is a nullptr placeholder).
     - But it is an FP32-norm code path a human reviewer would flag.
  4. Then run one check on the fixed file.

### P1 minor, perf (verified across 11 judge runs): verify-32 sliding regressed by about 4.5% vs the board file
- **Numbers.** v32 sliding runs 533.4 us (1.347x) in f1b. The board file ran 510.8 us (1.413x, ad39) and 499.7 us (1.423x, 5e3d).
- **Cause:** the T256 entry of `_ms_DEFAULTS` (cand_f1b.py:2209). It is the MoE track's C3 table: K1 `(8,1,2,4,1,adapt,minb1)` at 1 CTA/SM. The board file uses C2: K1 `(8,2,2,2,1,0,2)` at 2 CTAs/SM.
- **v32s ratio, grouped by the T256 K1 variant in each profile:**

  | K1 variant | runs | mean v32s |
  |---|---|---|
  | `<8,1,2,4>` (C3, no mk1) | r2m 1.332, f1a 1.368, f1b 1.347 | **1.349** |
  | `<8,2,2,2>` (C2, or C3 + mk1) | cand_final 1.362, v2 1.413, v2 1.423, r2a 1.405, r2s 1.410, r2c 1.434, r2d 1.393, r2e 1.359 | **1.400** |

- **The in-layer sweeps agree.** All three TUNE runs (r2c, r2d, r2e) picked `mk1=((8,2,2,2,1,0,2),2)` at T256, i.e. C2's K1:
  - r2c: 450.7 -> 419.7 us, re-timed 451/452/452 vs 419/419/416;
  - r2d: 499.4 -> 496.7 us;
  - r2e: 583.8 -> 567.1 us, re-timed 584/583/584 vs 566/564/564.

  set_plans.py froze f1b with "check-2 plans", which dropped that pick.
- **v32 full** shares bucket 256. Its MoE kernels look slower too: K1 250 / K2 197 / combine 35 us, vs 219 / 150 / 19.5 in ad39. h128 hides that.
- **Fix (optional):** add `'mk1': ((8, 2, 2, 2, 1, 0, 2), 2)` to DEFAULT_PLANS[256].
  - `_ms_extra_variants` then compiles the variant automatically; (8,2,2,2,1,2,0) is in `_ms_K1_SHAPES`.
  - Estimated about +0.6-0.7% on the geo-mean, mostly from the verify-32 load.
  - It is a plan change, so only the fix check can confirm it. If the check budget allows only a pure B1 fix, leave it out.

### M1 minor (process, verified): submission.py on disk is cand_final.py, not the board file
- `sha256(submission.py) == sha256(cand_final.py)`, and that file has the FP32 norm_w. The board run ad39 is cand_final_v2.py.
- NOTES.md (Round-2 header) says "if F1b or F1a passed with a higher speedup ..., copy that file over submission.py". **That must not happen before B1 is fixed.**
- A blind `okc submit submission.py` would submit the violating cand_final.

### M2 minor (pre-existing, same as the board file): dead tuning code ships
- The dead code: `_tune`, `_graph_time` (CUDA events), `MKN_ALTS`, `_alternatives*`, `SWEEP_SHAPES`, `TUNE_BUDGET_S` and `_ms_TUNE*`.
- It is all gated off:
  - `TUNE = False` is assigned once (:144) and never reassigned;
  - `_ms_TUNE` is never read;
  - the judge log has no [tune] or [cal] lines, only the [warm] self-checks (all ok, no fallback) and [plans].
- Strip it in the fix freeze if convenient.

## Integrity / rules lens: clean apart from B1 (whole file read, 4594 lines)
- **Frozen.**
  - TUNE, SELF_CHECK_LOCAL, MS_ENABLE, C1_ENABLE and `_ms_TUNE` are each assigned once.
  - prepare does only these things: repack, Marlin bank, MS build (load_inline), C1 build (load_inline) and `_warm_plans`.
  - `_warm_plans` is a SAFE_PLAN self-check on synthetic ctx-600 inputs: no timing, nothing kept.
  - `time.time()` is used only for build-log prints.
- **No host syncs in kernel_fn.** The `synchronize()` calls are in prepare helpers, plus the dbg branch (:4071). The dbg branch is unreachable: `_snapshot` pops dbg in `finally` (:4259-4264, so F2 survived).
- **No value branching or allocation.**
  - Branches depend on T, batch, q_len, page, window, kv_scale (config) and page_table.shape.
  - The K1 and C1 split counts and early exits are device-side.
- **No caching across calls.** Counters (cnt, ad_cnt, c1_cnt) self-reset. The workspaces are written before they are read. `mom` is unused (fb=0).
- **Weights:**
  - qkv, o, pooler and unpooler are bf16 as given.
  - The router is bf16 hi + lo (allowed). router_bias is fp32 as given.
  - The (1+w) norms are BF16 as in SGLang.
  - alpha and beta are FP32 derived coefficients, as SGLang's `precompute_coefficients` makes them.
  - MS codes and scales are a lossless bit permutation. Codes in zero-scale groups are zeroed, which is value-preserving.
  - The MS global scales are fp32 x 256, an exact power of two.
  - **The only violation is B1.**
- **Activations and precision:**
  - Every q is E4M3 of the fp32 normed/roped query. That is finer than SGLang's bf16 -> e4m3.
  - The KV cache stays FP8.
  - C1 and K1 compute PV with fp16 P (FA3 uses fp8 P).
  - h128 is FA3's own FP8 path.
  - MoE inter is bf16 and y is fp32.
- **Every key is attended:**
  - C1 decode attends [max(seq-W+1, 0), seq) plus the new row.
  - Its warp sub-ranges tile the chunk (`sub*NW >= chunk`), and nsp <= grid0.
  - h128 is exact: the zero half of q gives QK = q_g.k_g, and the norm-gate reads head g's half.
- **No forbidden imports, harness access or processes.**
  - load_inline is the only build mechanism. TORCH_CUDA_ARCH_LIST is restored after the MS build. `nvfp4` is imported only on the local no-Marlin fallback.
  - Static checks: flagged [], rejected [].

## Correctness / robustness lens: all PASS
Runs used dev/gpurun (8 GB cap) on the RTX 5070 Ti. Every case got a graph capture plus a refill-and-replay on fresh inputs.

- **Span guards survived.**
  - AD_TABLE is gated at 0.8-1.25x of the tuned span (:1084-1091), with C1 heuristic else K1 heuristic outside it.
  - C1_TABLE has the same guard (:2798-2806).
  - The h128 page-1 gate is in place (:3937-3938).
- **New in f1b vs the board file:**
  - **C1 for all tp8 decode.** It uses the table at d16f, d32f and d32s, and `_heuristic_c1` for every non-table decode shape (nearby included). Previously those shapes ran the K1 heuristic.
  - **h128 FA3** on full verify, buckets 128/256, page 1.
  - **k1pdl** in every pdl bucket.
  - **The C3 MS table.**
- **k1pdl ordering is correct** (reasoned and stress-tested).
  - The side stream joins before row_norm, so row_norm has a full edge to routing. If capture makes that edge programmatic, row_norm's gdc_wait still covers it.
  - MS K1 is PDL-launched on row_norm. Before griddepcontrol.wait it reads only lids (routing, complete) and static weights, and it writes only smem.
  - x is read after the wait.
  - k1pdl is off when pdl=False (bucket 256) or MS is off (T > 1024).
- **Side streams and workspaces.**
  - The gate-row qkv on the side stream uses distinct tiles (head >= 20) of the shared ws/cnt and is joined before o.
  - The router is ATOMIC (no ws).
  - The pf stream is never forked: every prefetch knob is off.
  - The qkv skinny workspace at T <= 32 is at most 0.3M floats, against 16M.
- **Local test results:**

  | case set | result |
  |---|---|
  | 13 tests (seed 777) | ALL OK |
  | 12 scored (seed 31337) | ALL OK |
  | 7 nearby (seed 4242) | ALL OK |
  | 20 odd shapes (list below) | ALL OK |

  - Errors are 0.25-0.65x of each bound.
  - The 20 odd shapes are:
    - B129 q8 page 64 (T=1032, the Marlin path);
    - B128 q8 full;
    - B65 full;
    - B256 page 16 kv 0.25;
    - B200 page 64;
    - ctx 1 sliding and full;
    - ctx 2048 sliding and 2049 verify;
    - q_len 4 and q_len 2;
    - B3 full ctx 200K;
    - B12 full q8 kv 0.015625 (h128 + descale, local fallback);
    - B20 full q8 page 16;
    - short-context full layers B32 at ctx 2K and 10K, B16 ctx 100K, B32 sliding ctx 100K, B31 ctx 66K, B17 ctx 90K.
- **Race stress** (/tmp/rev_f1b/stress.py): 5 graphs replayed 30 rounds, interleaved with no syncs.
  - Max deviation from replay 0 is 6e-5. That is the FP32-atomic router; there were 0 route flips.
  - The eager-interleaved calls all pass the reference.
- **Local timing sanity**: graph replay, never used for tuning, on 18 nearby decode shapes, comparing f1b with cand_final_v2.
  - The worst cases are within +3% (B64 sliding ctx 20K: 769 vs 744 us). Nothing is drastically slower.
  - C1 is faster at page 16/64 (2277 vs 2479, 924 vs 988 us).
- **Not exercised on the H200** (low risk):
  - h128 with kv_scale != 1. The warm checks run full only at kv 1.0, and no test hits h128.
  - h128 at T = 65-127 or T > 256.

  Locally these ran only through the attention fallback. The FA3 call is the standard API with descale (B, 1).

## Per-shape: this check (8e00) vs the board file (ad39 / 5e3d), judge speedups

| shape | f1b | v2 ad39 | v2 5e3d | note |
|---|---|---|---|---|
| d1 s | 1.643 | 1.646 | 1.619 | tie |
| d1 f | 1.602 | 1.627 | 1.577 | tie (noise) |
| d16 s | 1.443 | 1.443 | 1.409 | tie |
| d16 f | **1.656** | 1.387 | 1.381 | +19% C1 |
| d32 s | **1.238** | 1.175 | 1.186 | +5% C1 sliding |
| d32 f | **1.616** | 1.243 | 1.303 | +27% C1 |
| v1 s | 1.743 | 1.647 | 1.686 | +4% (k1pdl; f1a 1.667) |
| v1 f | 1.657 | 1.619 | 1.624 | +2% |
| v16 s | 1.412 | 1.387 | 1.303 | + |
| v16 f | **1.358** | 1.271 | 1.240 | +8% h128 |
| v32 s | **1.347** | 1.413 | 1.423 | **-4.5%: P1** |
| v32 f | 1.351 | 1.259 | 1.247 | +8% h128 (net of the P1 MoE loss) |

**f1b vs f1a** isolates k1pdl: 1.493 vs 1.460 overall. f1b is better on 9/12 shapes: d1s +1.7%, d16s +3.1%, d32s +3.6%, v1s +4.6%, v1f +3.3%, v16s +5.3% and v16f +2.4%. k1pdl is a real gain.
