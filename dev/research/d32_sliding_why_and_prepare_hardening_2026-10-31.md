# d32 sliding: why is stack10 slower than v2bw4? Plus prepare() hardening (2026-10-31, KernelLab)

This was CPU and desk work only: no box time, no `okc check`, no `okc submit`. The 5070 Ti was used only through `dev/gpurun`, one job at a time.

Every number below names the pass it comes from:

- **FT-1 nsys** gives exclusive per-kernel times on the H200, one pass.
- **P1** gives clean CUDA-event medians on the H200.
- **Window B and Window C** give paired A/B ratios (abstat) on the H200.
- **5070 Ti** marks local evidence, which is not H200 evidence.

## Job A: d32 sliding, stack10 vs v2bw4

### The loss

| pass | d32 sliding stack10 / v2bw4 | note |
|---|---|---|
| Window B | 1.0039 [1.0018, 1.0060] | d32 full: NOISE |
| Window C | +0.354 % [+0.204, +0.504] (about +0.6 µs) | AB order +0.565 %, BA +0.143 %. Order-sensitive, but both orders are positive. |
| P1 | 163.58 vs 163.12 µs (+0.46) | d32 full 320.02 vs 317.71; d16 sliding 141.86 vs 142.51 (stack10 faster there) |

stack10's levers do nothing at T=32: RR applies only at T≤16 and O1 only at T≤8. So any T=32 difference is a side effect.

### Per-kernel deltas (FT-1 nsys, stack10 − v2bw4, µs)

| kernel | d32 sliding | d32 full | SASS instructions at T=32 (v2bw4 → stack10) |
|---|---|---|---|
| o proj (sk2 2,32,2,2,2,2,3) | +0.19 | +0.16 | 1200 → 1936 |
| pooler (sk2 2,32,2,2,2,2,5) | +0.26 | +0.35 | 1504 → 2248 |
| unpooler (sk2 2,32,4,2,2,2,3) | +0.19 | +0.16 | 1352 → 2128 |
| sum of the three | **+0.64** | **+0.67** | +49 to +61 %, mostly FFMA/BRA/FADD/SHFL |
| router (SASS-identical control) | −0.24 | −0.18 | identical |
| MoE | ≈0 | ≈0 | ±8 instructions |

The three bloated kernels add +0.64 µs, which matches the +0.6 µs paired loss. The router control is SASS-identical and still moves −0.24 µs, so single-kernel nsys deltas carry about ±0.2 µs of noise. Each kernel alone is near that noise floor. The sum is consistent across both d32 sizes and comes only from the bloated kernels. The neighbouring shape d16 sliding is not slower in P1, but RR/O1 genuinely help there, so it is not a clean control.

### Suspects

1. **(lead, confidence moderate-high)** The O1 epilogue is compiled as dead code into every non-FUSE, BF16-out, CL==1 sk2 instance.
   - stack10 restricts the O1 prologue loads with constexpr to the single o8h instance (MT1, TOKR8, NT4, NWR1, WSK4, UPW1). It does not restrict the epilogue (`if constexpr (!FUSE && sizeof(OutT)==2 && CL==1 && R4<=32 && (32%R4)==0)`).
   - As a result, the T=32 o, pooler and unpooler instances carry +49–61 % SASS. That code never runs, but it adds instruction-cache footprint and branch/issue overhead and changes scheduling.
   - Falsifier: compile stack10o, which carries only that gate, and check that the T=32 SASS returns to v2bw4's. Then A/B on the H200.
2. **(weak)** Layout or scheduling noise between modules: router and MoE moved by about ±0.2 µs with identical SASS. Falsifier: the stack10o H200 A/B. If d32 sliding stays at +0.35 % with identical T=32 SASS, suspect 1 is wrong.
3. **Ruled out:** MoE (SASS differs by about 8 instructions, no time delta) and RR/O1 runtime work (inactive at T=32).

Per Yannic's rule, none of this is based on profiler stalls or bandwidth. The evidence is per-kernel time deltas plus SASS differences.

### Falsifier result (desk, CPU build in the judge image, sm_90a SASS)

`cand_stack10o.py` (md5 360305ea) adds `&& MT==1 && TOKR==8 && NT==4 && NWR==1 && WSK==4 && UPW==1` to the epilogue constexpr and to the host hand-off, and renames the bfp module to s10o_. The bfp module was built with localwarm and compared (`/tmp/d32/sass_cmp.py`):

| instance | v2bw4 | stack10 | stack10o |
|---|---|---|---|
| T=32 o (2,32,2,2,2,2,3) | 1200 ins 78r | 1936 | **1200 ins 78r** (+2 ISETP, 1 EXIT, 1 ULDC; −4 NOP) |
| T=32 pooler (2,32,2,2,2,2,5) | 1504 78r | 2248 | **1512 78r** |
| T=32 unpooler (2,32,4,2,2,2,3) | 1352 116r | 2128 | **1352 116r** |
| o8h (1,8,4,1,4,1,4) | — | 1936 | **identical to stack10** (O1 kept) |
| other T=8 non-o8h instances | — | 1696 / 1848 | 984 / 1136 (O1 dead code removed there too) |
| TOKR=16 FUSE instance | 2424 | 5456 | 5456 (the legitimate o1f fused path, unchanged) |

Comparing stack10 with stack10o across all instances: 50 are identical and 16 differ, and every difference is in a non-o8h instance. The T=32 kernels are back to v2bw4's code. Suspect 1 now survives its compile-side falsifier.

**Still to do (H200, not run):** an A/B of stack10o vs stack10 at d32 sliding, plus a stack10o correctness check.
- Prediction: about −0.5 µs at d32 sliding and d32 full, and possibly a small gain at T≤16 from the slimmer non-o8h instances.
- If d32 sliding does not move, the cause is noise or layout (suspect 2).
- The 5070 Ti cannot falsify this, because no decode kernel runs on sm_120 (see `stack10/SKEW_README.md:99`).

**Risk in stack10o:** if any non-o8h instance ever took the O1 extras at runtime, the existing check (`sk2_o1_take() != 2`, about line 15450) raises loudly. Run stack10o through local_check on the H200 before using it.

## Job B: prepare() hardening

### The risk

- The limit: `prepare` is untimed and runs for up to 300 s (problems/decode_layer/TASK.md:27). The whole run gets 10 min including compile (TASK.md:120).
- In stack10 and v2bw4, the moe-vs-Marlin check runs before the RR/O1 checks, and its first call cold-JITs SGLang's Marlin modules.
- On the cold box run (`h200/results/s10_skew_k30/run.log`), the check ran from 22.5 s to 231.7 s. That pushed RR/O1 past NP_CHECK_S (170 s), so the run printed `O1 OFF, RR OFF` and `v18 skipped at 232s`, with prepare at 231.8 s. That is a quiet slow path, and a timeout risk if other steps are also cold.
- Judge log `stack10/profiles/cand_stack10.b51f1ab584ea41e1.log`: prepare 94.9 s.
- The judge image ships no SGLang JIT cache (`~/.cache/sglang/jit` is absent in lmsysorg/sglang:dev-muse-spark-open 8cfc5a72).
- v2bw4 (the board file) has the same block and order (lines 337–341 and 14193), so it has the same risk. Prefill board1030_hard2b has no deadlines and no Marlin, so it is not affected.

### The fix: `problems/decode_layer/stack/stack10p/`

`make_stack10p.py` produces the patched copies. It checks the base md5 and requires each patch anchor to match exactly once. stack10 is untouched (md5 1c7a451e) and v2bw4 is untouched (md5 7e60888d).

The change is host Python only. Device code, thresholds and checks are unchanged.

- **P1: prewarm child.** At prepare start, a child process compiles every SGLang JIT module on the Marlin path: `gptq_marlin_repack`, `moe_wna16_marlin(bf16, is_ep=True, no bias)`, the `silu_and_mul` activation module, and `moe_align_block_size`. It calls the leaf ops on tiny tensors, so the JIT keys are the real ones. It runs in parallel with our nvcc builds. `load_jit` flocks each build and publishes by rename, so in-process callers reuse the child's build. The loader is identical in the image and in the repo (md5 e8a3159d).
- **P2: check moved last.** The moe check now runs after the pr, RR and O1 checks, the warm-up, v18 and gld. A cold JIT can no longer switch off RR, O1 or v18.
- **P3: bounded wait.** The check waits for the child until NP_MOE_WAIT_S (240 s) and stops between T values after NP_MOE_END_S (255 s). A late child is killed (killpg) and the run prints `[deadline] moe vs Marlin check SKIPPED`. If the check disables a build, the warm-up and guards run again.
- **P4: loud skips.** Every deadline skip prints `[deadline] …`. The end of prepare prints `[np1b] PATH-DEGRADED: …` or `path complete`, and `st["np_degraded"]` holds the list.
- **Files:**
  - `cand_stack10p.py`: P only (md5 7b6865d4)
  - `cand_stack10o.py`: Job A gate only (md5 360305ea)
  - `cand_stack10po.py`: P+O (md5 3906e602)

All three pass py_compile.

### Tests (5070 Ti, judge image in docker with --gpus, empty SGLANG_JIT_CACHE_DIR and TRITON_CACHE_DIR, via dev/gpurun)

`stack10p/coldtest/pw_test.py` and `run.sh` run the candidate's own `_np_prewarm_start`, `_np_prewarm_wait`, `_np_prewarm_kill`, `_marlin_bank` and `_marlin_experts`. The logs are in `coldtest/`.

| mode | result |
|---|---|
| cold (stack10 behaviour, no child) | `_marlin_experts` first call 93.2 s; Marlin path total 102.1 s |
| prewarm, first version (repack + Marlin only) | **failed**: `SGLANG_CRASH_ON_JIT_COMPILE` raised for `sgl_kernel_jit_activation_bf16_t_true`. The activation module was not covered. This is the bug the test caught and the reason the module list was extended. |
| prewarm, final | child done at 94.9 s ("np prewarm ok"). Then the in-process path ran under `SGLANG_CRASH_ON_JIT_COMPILE=1`, so any JIT would have raised. Bank 4.7 s, `_marlin_experts` T=1 1.5 s, then T=8/32/100/512 0.0 s each, finite. **No in-process compile; total 6.2 s.** |
| kill at 30 s | killpg was clean. The in-process path then built normally (94.2 s) with no hang or lock problem. Modules the child had already published (repack, activation) were reused. |

The in-process cost of the moe check after the prewarm is about 6 s instead of about 100 s (5070 Ti, uncontended) or about 209 s (box, contended).

**Not done:**
- No full local_check of stack10p/o/po. Decode kernels are sm_90a-only and do not run on the local sm_120. Two attempts to build them also hit the gpurun memory cap (OOM at 8 G and at 12 G).
- No forced-cold run of the whole prepare on the H200.

Both need the next H200 window. Run stack10p (or stack10po) with a cleared SGLANG_JIT_CACHE_DIR and expect:
- `RR on`, `O1 on` and `v18` built
- `path complete`
- prepare of about max(about 95 s, child) + about 6 s

### Margin

| case | prepare | margin to 300 s |
|---|---|---|
| judge, typical | about 95–117 s as before, plus about 0–6 s | about 180 s |
| cold judge | about 210–220 s, all levers ON (estimated) | about 80 s |
| worst case | ≤ 255 s + one T step + re-warm, about 260 s | ≥ 40 s |

For the cold judge, stack10 measured 232 s on the box with RR, O1 and v18 OFF. stack10p's 210–220 s is an estimate: the child takes about 209 s contended and runs in parallel with everything else.

### Remaining risks

- The prewarm imports SGLang-internal names. A future image could rename them. Then the child fails, the run prints a loud skip, and the check is skipped.
- A killed child leaves a `.staging-*` directory.
- The child creates a CUDA context and competes for CPU with our nvcc builds. NP_BUILD_S is 190 s against judge builds of about 55 s.
- The RR and O1 checks now run before `np_moe_bad` is known. The runtime consumers (`_np_rr_use`, `_after_attention`) read it on every call, so the result is equivalent.
- The `ma_ok=False` path still cold-JITs Marlin at runtime, as it did before.
- v2bw4 has the same risk. A port of P to v2bw4 has not been made (it would be a new file).
