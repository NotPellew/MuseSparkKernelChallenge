# REVIEW GUIDE — prefill `rebase/cand_vj_hard2.py`

Not frozen. No exact check. Do not `okc submit`. `cand_vj_hard1.py` stays the prefill freeze.

Gates, job `0283-grok-h2-macro2` (2026-10-28 07:46:45–07:49:22 UTC, rc 0, 2m37s). File md5 `40c1ee27635b6f07ff6250afdbb55c98`. The first `prepare_s` was 36.096 (this source compiled). Numeric `NUMERIC_FAILS 0` / `NUMERIC_RC:0`. Soak `SOAK_FAILS 0` / `SOAK_RC:0`. Synccheck `SYNC_CLEAN`, ERROR SUMMARY 0, `SYNC_RC:0`. Block A/B vs base, 5 blocks, 24 reps: **REAL LOSS** geomean B/A 1.0518 [1.0499, 1.0537], A/A ±0.13% (geo 0.9994). Every scored shape is a REAL LOSS: c0 1.0523, c32 1.0402, c64 1.0334, b1_full_753 1.0575, b1_slide_16384 1.0609, b1_slide_753 1.0704, b4_full_753 1.0339, b4_slide_753 1.0668. JSON: `rebase/ab_hard2/h2macro_vs_base.json`. Local `abstat.py` reproduces that verdict.

The CUDA string differs from hard1 only in `rel_sync` (full `fence.proxy.async.shared::cta` replaced by `NP_READ_PROXY_FENCE`). It differs from base only by that macro and the call. Python outside the CUDA string differs only in header comments. `_build` flags match base (`-O3`, sm_90a, c++20, `--use_fast_math`). The eight `rel_sync()` call sites match base. The 5.18% loss matches hard1's job `0231` loss (1.0525 [1.0515, 1.0535]).

What the compiler sees on the judge image (okc_dev, CUDA 13.0): the macro's `#else` is `asm volatile("" ::: "memory")`. Base's `rel_sync` has no asm. That memory clobber is the only executable difference. It is not a SASS fence, and it is not the job-0249 pairing. Job `0256` (pairing, no asm) was REAL LOSS 1.0519. Job `0283` (no pairing, empty asm clobber) is REAL LOSS 1.0518. Either change is enough. There is no further source difference to remove.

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

## hard2b (not frozen)

`cand_vj_hard2b.py` md5 `ee8a93c75a106333db0f57da9adab355`. Same as hard2 except the CUDA < 13.4 branch of `NP_READ_PROXY_FENCE` is an empty `#define NP_READ_PROXY_FENCE()`, with the comment that the following arrive asm already has a `"memory"` clobber. No asm statement on that branch. The nvcc >= 13.4 fence branch and the `rel_sync` call stay. On CUDA 13.0 the call expands to a null statement.

Not frozen. No exact check. Do not `okc submit`. Job 0283 measured hard2, not this file. hard1 stays the prefill freeze.

The classifier in `rebase/lab/sass13_consumer.py` reproduces the 13.4 conclusion on the local cubins (base: no vector sink, DEPBAR 12× `0x1` + 4× `0x0`, no C7513; the 13.4 fence build: 36× `0x0`, C7513).

## SASS on judge nvcc 13.0 (job 0324-nw-grok-pf-sass13)

MEASURED. `nvcc` release 13.0, V13.0.88, `/usr/local/cuda/bin/nvcc`. `moe_fused_persistent<0>` only, sm_90a, `-O3 --use_fast_math -std=c++20`. rc 0, 6s, 2026-10-28 08:42:09–08:42:15Z. Report: `rebase/sass13/report.txt`.

(a) Base does not sink a released stage's vector LDS past its empty arrive. SASS and PTX agree. Post-arrive vector loads are later k-blocks of a base already loaded before the arrive. Consumer window, same shape as the 13.4 base: PC `57c0` `DEPBAR.LE gsb0, 0x1`, PC `57e0` `@P1 SYNCS.ARRIVE.TRANS64.A1T0 [R20+URZ+0x20]`, then `LDS.64 [R22+UR9+0x2400]` and `LDS.128 [R23+0x2400]`. PTX: the loads after `mbarrier.arrive` are `%r165+9216` and `%r166+9216`. DEPBAR is 12× `gsb0, 0x1` and 4× `0x0`. No C7513. 168 regs, 0 spills, 83248 bytes, 4784 instructions.

(b) The empty asm changes nothing on this compiler. base, hard2, and hard2b cubins are byte-identical, md5 `271e9b32dfafd309422cedf3604e5988`. Same DEPBAR split, same LDS counts (LDS 22, LDS.64 15, LDS.128 83), same NOP 16. This 13.0 md5 is not the local 13.4 md5 `5744e9a4`.

Job 0283 still measured the full hard2 file at REAL LOSS 1.0518 against base. That loss is not a schedule difference in this kernel's 13.0 cubin.

## Full-file gate (job 0326-grok-pf-h2b-gate) — do not freeze

MEASURED. 2026-10-28 10:02:41–10:05:22Z, rc 0, 2m41s. `NUMERIC_RC:0`, `SOAK_RC:0`, `SYNC_RC:0` (`SYNC_CLEAN`, compute-sanitizer 0 errors). Block A/B vs base, 5 blocks, 24 reps: **REAL LOSS** geomean B/A 1.0526 [1.0505, 1.0548], A/A ±0.11% (geo 0.9996). Every scored shape is a REAL LOSS: c0 1.0530, c32 1.0408, c64 1.0330, b1_full_753 1.0603, b1_slide_16384 1.0610, b1_slide_753 1.0748, b4_full_753 1.0354, b4_slide_753 1.0636. JSON: `rebase/ab_hard2/h2b_vs_base.json`.

Same loss as hard2's empty asm (job 0283, 1.0518). On CUDA 13.0 the hard2b call expands to a null statement, and job 0324's truncated `moe_fused_persistent<0>` cubin matched base. The timed graph does not. No exact check. hard1 stays the freeze.
