# REVIEW GUIDE — prefill `rebase/cand_vj_hard2.py` and `cand_vj_hard2b.py`

**FROZEN: `cand_vj_hard2b.py`** md5 `ee8a93c75a106333db0f57da9adab355`. Exact check not spent. Do not `okc submit`. Do not edit the file. `cand_vj_hard2.py` is not the freeze. `cand_vj_hard1.py` stays on disk; its full fence is a real 5.2% loss (job 0231) and it is not the speed-neutral candidate.

`vj_ab.py run` after commit `237abcd` (2026-10-28 03:17 UTC) deleted `AB_B_PATH` inside `_collect` whenever `run` did not pass `b_path`. Every later `run` that exported `AB_B_PATH` compared A to the default B, prefill `cand_vj_hard1.py`. Job 0231 did not set `AB_B_PATH`, so its 1.0525 is still hard1 versus base. The local tree now keeps a caller-supplied `AB_B_PATH`. That fix was not on the box for jobs 0283, 0326, 0334, 0352, or 0369. `hunks` passes `b_path` and was valid (job 0371).

Gates, job `0283-grok-h2-macro2` (2026-10-28 07:46:45–07:49:22 UTC, rc 0, 2m37s). File md5 `40c1ee27635b6f07ff6250afdbb55c98`. The first `prepare_s` was 36.096 (this source compiled). Numeric `NUMERIC_FAILS 0` / `NUMERIC_RC:0`. Soak `SOAK_FAILS 0` / `SOAK_RC:0`. Synccheck `SYNC_CLEAN`, ERROR SUMMARY 0, `SYNC_RC:0`. Those three gates call the file by path. The block A/B does not: `run_h2_macro_gate.sh` exported `AB_B_PATH` and called `vj_ab.py run`, so the logged geomean 1.0518 is base versus hard1. JSON `rebase/ab_hard2/h2macro_vs_base.json` stays as that evidence. Do not cite it as hard2's speed. Do not exact-check hard2.

The CUDA string differs from hard1 only in `rel_sync` (full `fence.proxy.async.shared::cta` replaced by `NP_READ_PROXY_FENCE`). It differs from base only by that macro and the call. Python outside the CUDA string differs only in header comments. `_build` flags match base (`-O3`, sm_90a, c++20, `--use_fast_math`). The eight `rel_sync()` call sites match base.

What the compiler sees on the judge image (okc_dev, CUDA 13.0) for this hard2 file: the macro's `#else` is `asm volatile("" ::: "memory")`. Base's `rel_sync` has no asm. That source difference is real. The 5.2% timed loss attached to it is not: it is the tool bug above, the same number as hard1's job `0231` (1.0525 [1.0515, 1.0535]). Job `0256` used the same `run` path and its 1.0519 is untrusted for the same reason.

An earlier queue of a broken copy (job `0270`, stray `}` before `if (t_mid)`, md5 `27c257ae`) did not compile. Its A/B number is discarded. The tail in this file matches hard1.

Source pin `3fa2f6b8c529a1107581dda54cfbb0b818223437`, Apache-2.0. Copyright line is in the file. The odd-iteration pairing from job `0249` is gone: that file was REAL LOSS 1.0520 vs base, and the paired empty `rel_sync` (job `0256`) was REAL LOSS 1.0519 vs base on every scored shape. This file calls `rel_sync()` on the hard1/base schedule. The only MoE release change versus base is the body of `rel_sync()`.

`NP_READ_PROXY_FENCE` is the verbatim macro from `dev/kb/infra.md` §DECISION. Judge CUDA 13.0 emits the empty asm. nvcc 13.4 lowers the read-only PTX to no instruction on sm_90a (MEASURED, Fence lowering).

## SASS order (local nvcc 13.4 sm_90a, 2026-10-28, no box)

`mbar_arrive` already has a `"memory"` clobber in base (line 1022). The "arrive has no clobber, so base sinks the stage load" claim is false.

MEASURED, `moe_fused_persistent<0>` only. Judge-equivalent `asm volatile("" ::: "memory")` in `rel_sync`: cubin md5 `5744e9a4c082580cf6cbb528493b0272`, byte-identical to base compiled the same way (83248 bytes, 168 regs, 0 spills, no C7513). PTX instructions match. The empty clobber forces no reload and no reschedule on 13.4. Job 0283's 5.2% is a CUDA 13.0 effect this compiler deletes. nvcc 13.0 is not installed here.

The 13.4 macro path (real `fence.proxy...read.cluster`, not the judge binary) keeps every other PTX instruction and adds that fence at 8 consumer arrives. ptxas emits no extra MEMBAR or FENCE (LDS 120, MEMBAR.ALL.CTA 19, FENCE.VIEW.ASYNC.S 5, both builds). It does serialize wgmma: base is 12× `DEPBAR.LE gsb0, 0x1` + 4× `0x0`; the fence build is 36× `0x0` and zero `0x1`, plus C7513, +56 instructions, +9 NOP, same 168 regs, 0 spills.

N=32 consumer, base PTX: `%r165 = slot * 43008`. `ld.shared` of `%r165` and `%r165+4608` feed wgmma, then `wgmma.wait_group 1`, then arrive of `prev` (`%r4435<<3 + bars + 32`). The `ld.shared` after that arrive are `%r165+9216` and `%r165+13824` (k-blocks 2 and 3 of the current slot, not `prev`). SASS base PC `57e0`: `DEPBAR.LE gsb0, 0x1`, then `@P1 SYNCS.ARRIVE.TRANS64.A1T0 [R20+0x20]`, then `LDS.64 [R22+UR9+0x2400]` and `LDS.128 [R23+0x2400]`, then `LDS.128 [R23+0x3600]`. No LDSM (`MOE_MMA32` is 0). hard2's 13.4 fence build has the same later-k-block LDS after its arrive (PC `55c0`, then `LDS.128 [R89+0x2400]`), with `DEPBAR 0x0` instead of `0x1`. No base-only sink of the released stage.

## Reader / writer table

Stage means the weight-ring slot between the wait and the empty arrive.

| site | generic access to the stage | decision |
|---|---|---|
| `rel_sync` in live `consumer_item` (`moe_fused_persistent`), GROUP4 and the other KPS path, and the compiled-off TRI / DEEP / MMA32 / `consumer_tile` releases | uint4/uint2 loads of codes and scales, then `convert8`. Stage X is wgmma through a shared descriptor. Epilogue stores go to `stg`, a different buffer. | READ-ONLY. `NP_READ_PROXY_FENCE` inside `rel_sync`, every existing release including the tail. |
| `slot_proxy_fence` | dead. `MOE_PROXY_FENCE` is 0. | Full fence text left in place. Not a live site. |
| fused publisher | `stmatrix` / `st.shared` into `stg`, then bulk shared-to-global | WRITE. Full `fence.proxy.async.shared::cta`. |
| two attention Q-tile fences | `st.shared` into the Q stage, then wgmma | WRITE. Full fence. |

No new GEMM1-to-GEMM2 global fence. Attention K/V stages stay wgmma operands. No cooperative launch.

## hard2b (frozen, exact check not spent)

`cand_vj_hard2b.py` md5 `ee8a93c75a106333db0f57da9adab355`. Same as hard2 except the CUDA < 13.4 branch of `NP_READ_PROXY_FENCE` is an empty `#define NP_READ_PROXY_FENCE()`, with the comment that the following arrive asm already has a `"memory"` clobber. No asm statement on that branch. The nvcc >= 13.4 fence branch and the `rel_sync` call stay. On CUDA 13.0 the call expands to a null statement. That is base plus the required macro. No `hard2c` was built: a byte copy would share the extension hash.

Frozen on the corrected speed gate (job 0371), the 0326 numeric, soak, and synccheck gates, and exact check `4ebcc12612794788`. Do not `okc submit`. Do not edit the file.

Check `4ebcc12612794788` (`okc check`, off the board), 2026-10-28 11:06Z, status ok, passed, 5/5. speedup **1.8007× [1.774, 1.828]**, score_us 215142.32, baseline_us 387403.9, prepare_s 54.035. Content hash `86eebb4de37fef1557abe77c0f02aeb067861dc7d2b99c997a39585b46dded1c`. Profile `rebase/profiles/cand_vj_hard2b.4ebcc12612794788.txt`. Base check `76bc6f9c` was 1.7917×, score_us 216219.57. hard1 check `8ea3e7d8` was 1.698×, score_us 228142.57. No flags.

The classifier in `rebase/lab/sass13_consumer.py` reproduces the 13.4 conclusion on the local cubins (base: no vector sink, DEPBAR 12× `0x1` + 4× `0x0`, no C7513; the 13.4 fence build: 36× `0x0`, C7513).

## SASS on judge nvcc 13.0 (job 0324-nw-grok-pf-sass13)

MEASURED. `nvcc` release 13.0, V13.0.88, `/usr/local/cuda/bin/nvcc`. `moe_fused_persistent<0>` only, sm_90a, `-O3 --use_fast_math -std=c++20`. rc 0, 6s, 2026-10-28 08:42:09–08:42:15Z. Report: `rebase/sass13/report.txt`.

(a) Base does not sink a released stage's vector LDS past its empty arrive. SASS and PTX agree. Post-arrive vector loads are later k-blocks of a base already loaded before the arrive. Consumer window, same shape as the 13.4 base: PC `57c0` `DEPBAR.LE gsb0, 0x1`, PC `57e0` `@P1 SYNCS.ARRIVE.TRANS64.A1T0 [R20+URZ+0x20]`, then `LDS.64 [R22+UR9+0x2400]` and `LDS.128 [R23+0x2400]`. PTX: the loads after `mbarrier.arrive` are `%r165+9216` and `%r166+9216`. DEPBAR is 12× `gsb0, 0x1` and 4× `0x0`. No C7513. 168 regs, 0 spills, 83248 bytes, 4784 instructions.

(b) The empty asm changes nothing on this compiler. base, hard2, and hard2b cubins are byte-identical, md5 `271e9b32dfafd309422cedf3604e5988`. Same DEPBAR split, same LDS counts (LDS 22, LDS.64 15, LDS.128 83), same NOP 16. This 13.0 md5 is not the local 13.4 md5 `5744e9a4`.

Job 0283's logged 1.0518 is base versus hard1 (`vj_ab.py run` dropped `AB_B_PATH`). It is not a schedule difference in this kernel, and it is not hard2's speed.

## Full-file gate (job 0326-grok-pf-h2b-gate)

MEASURED. 2026-10-28 10:02:41–10:05:22Z, rc 0, 2m41s. `NUMERIC_RC:0`, `SOAK_RC:0`, `SYNC_RC:0` (`SYNC_CLEAN`, compute-sanitizer 0 errors). Those three call `cand_vj_hard2b.py` by path and stand.

The block A/B in the same job is withdrawn. `run_h2b_gate.sh` exported `AB_B_PATH` and called `vj_ab.py run`, which deleted it. The logged geomean 1.0526 is base versus hard1. JSON `rebase/ab_hard2/h2b_vs_base.json` stays as that evidence. Do not cite it as hard2b's speed.

## Whole TU on judge nvcc 13.0 (jobs 0366, 0367)

MEASURED. `nvcc` release 13.0, V13.0.88, `/usr/local/cuda`. `load_inline` of `_CUDA_SRC + GLUE`, both `fast_scales` True (scored) and False. 49 device functions each side, both variants. `.text`, `.nv.constant*`, and `.nv.shared*` match. Report `rebase/sass13/fulltu_recompare.txt`: `FULLTU_CODE_IDENTICAL 1`.

`fulltu_report.txt`'s first answer, `FULLTU_CODE_IDENTICAL 0`, is a filename bug. Cubin names embed the extension hash, so a set compare of filenames was empty. Do not quote that line. Host, flags, names, dispatch, and `FAST_SCALES` in that file are valid.

Scored fast cubins are 1323728 bytes. Whole-file md5 differs (`3a0733415f9d272fe20097f14277ba8b` vs `422608887eb0e010a0e71b144db1b34c`) because the embedded name differs. `.so` md5 differs for the same reason (`8b21264877a6160ca428be36e570f261` vs `ee737c3b928ab54ec9c13bf7692daf8e`). Fast `moe_fused_persistent<0>` text is 76544 bytes, md5 `59cfedaf93704a19898684bacf1c2e23`, both files. Fast `<1>` is 111616 bytes, md5 `1983bea297ebac8b02b0f73a12c20ab8`, both files. Slow cubins are 1333968 bytes and also match kernel by kernel (`<0>` text 78336 bytes, md5 `58e77bf742743e88e2718dae1679dc73`).

Extension names, arch 90a: base fast `okc_prefill_moe_9514f5b444643188`, hard2b fast `okc_prefill_moe_65367cbced4ec3b2`, base slow `okc_prefill_moe_f8ee81a195bafccc`, hard2b slow `okc_prefill_moe_ead72fc2bdc6df64`. LT both `okc_prefill_lt_b671661c5171f52b`. Ninja flags match except `TORCH_EXTENSION_NAME`: `ccache /usr/local/cuda/bin/nvcc`, `-O3`, `arch=compute_90a,code=sm_90a`, `-std=c++20`, `--use_fast_math`.

`inspect.getsource` matches for `prepare`, `_build`, `_build_lt`, `kernel_fn`, `_moe_forward`, `_attn_custom`, `_attn_variant`, `_attn_class`, `_tune_lt`, `_attn_prep_old`. GLUE, CPP, and LT source match. The CUDA diff is the empty macro and the `NP_READ_PROXY_FENCE()` call inside `rel_sync` under `__CUDA_ARCH__ >= 900`. hard1's lineage added no gates, warm-up, allocations, or streams. Scored dispatch is the same table in both files. `reference.generate_weights(5353)` takes the fast path (`fast_ok=True`). `attn_fwd_sk` is off (`ATTN_SK` all 0).

## Rename A/B and the corrected hard2b A/B (job 0371)

Job `0369-grok-pf-rename-ab` used `vj_ab.py run` and is invalid. Its geomean 1.0514 is base versus hard1. Do not cite it.

Job `0371-grok-pf-rename-hunk`, `vj_ab.py hunks`, rc 0, 2026-10-28 10:54:07Z, 3m03s. A is base. A/A ±0.09% (geo 0.9999, 5 blocks).

Rename only (`okc_prefill_moe_` to `okc_prefill_moer_`, lab `rebase/lab/rename/base_renamed.py`, not a submit file): geomean B/A 0.9996 [0.9988, 1.0004]. Tool line: `VERDICT: NOISE — but REAL regressions on: b4_slide_753`. b4_slide_753 1.0014 [1.0001, 1.0026] REAL LOSS. b1_slide_753 0.9980 [0.9977, 0.9983] REAL WIN. The other six shapes are NOISE. JSON `rebase/ab_hard2/rename_hunk/rename.json`. Extension name and placement do not explain a 5.2% gap. The rename is not adopted.

hard2b versus base: geomean 1.0001 [0.9996, 1.0007]. `VERDICT: NOISE` on every scored shape (c0 0.9999, c32 1.0008, c64 1.0018, b1_full_753 1.0000, b1_slide_16384 0.9998, b1_slide_753 0.9980, b4_full_753 1.0003, b4_slide_753 1.0007). JSON `rebase/ab_hard2/rename_hunk/hard2b.json`. This supersedes the 0326 speed number.

Jobs 0334 (elect versus hard1) and 0352 (setmaxnreg off versus hard1) used the same `run` bug. Both logged numbers are hard1 versus hard1. Elect and the four `attn_fwd_sk` setmaxnreg lines were not measured. Do not edit hard1. Do not adopt either lab.
