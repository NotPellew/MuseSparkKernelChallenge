# Re-verdict review — prefill `rebase/cand_vj_hard2b.py` (correctness)

**Verdict: CLEAN WITH NITS. No blocker.** My one P1 is **resolved** (withdrawn as a shipping
blocker, on evidence, not on authority). The three P3s still stand, none is a blocker, and the
T=3012/16384 numeric gate (job 0326, `NUMERIC_RC:0`) is adequate for the `boundary_rc` path I
flagged. The nits are documentation-level, one of them material to a human reading this file as the
submission.

File: `problems/prefill_layer/rebase/cand_vj_hard2b.py`, md5 `ee8a93c75a106333db0f57da9adab355`
(matches the frozen md5 in `REVIEW_hard2.md`). Base: `cand_vj_base.py`, md5
`9a3884c8f5ac016e35815c6e7c337851` — the file I reviewed as `REVIEW_prefill_base_correctness_deepseek_2026-10-28.md`.

Method: read-only static audit of both files, the gate scripts, the numeric case list, `reference.py`,
`dev/kb/infra.md`, `sass13/report.txt`, `sass13/fulltu_recompare.txt`, and the A/B JSONs (recomputed,
not just cited). No `okc`, no GPU job, no edit to a frozen file. What I could not reproduce is listed
in the appendix.

---

## 1. Is the diff vs base exactly the macro and its call in `rel_sync()`? — **Yes.**

Whole-file `diff -u`: **2 hunks, 58 diff lines, 0 other changes.**

| hunk | content |
|---|---|
| `@@ -1,9 +1,29 @@` | header comment block only (hard2b provenance, reader/writer table, "not frozen" line) |
| `@@ -1042,8 +1062,19 @@` | base's 3-line comment above `rel_sync` replaced by 6 comment lines; the 5-line `NP_READ_PROXY_FENCE` definition; the 3-line `#if __CUDA_ARCH__ >= 900` call guard inside `rel_sync` |

Comment-stripped diff of the embedded `_CUDA_SRC`: **8 added code lines, 0 removed, 0 modified** —
`#if defined(__CUDACC_VER_MAJOR__) …` / `#define` (fence) / `#else` / `#define` (empty) / `#endif`,
and `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900` / `NP_READ_PROXY_FENCE();` / `#endif`.
The Python text before `_CUDA_SRC` is identical except the header comment; the text after it is
byte-identical. So the "only CUDA change" claim in `REVIEW_hard2.md` holds, and no glue, dispatch,
`_build` flag, launch site, or numeric expression moved.

Checks on the change itself:

- The fence instruction string is character-for-character `infra.md` line 186 (the measured PTX 9.4
  read-only form, `…::shared::cluster::read.cluster;`), and the 13.0 branch is the **empty** macro
  from the 08:19 **UPDATE**, not the withdrawn `asm volatile("" ::: "memory")` from the 06:48
  DECISION block.
- Call sites: 8, the same eight as base, at the same relative positions (hard2b 1399, 1768, 1780,
  1872, 1884, 1888, 1906, 1922; base 1368, 1737, 1749, 1841, 1853, 1857, 1875, 1891). Every one is
  `rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(…)`, i.e. the fence is before the
  release it is supposed to order.
- Live configuration is unchanged: `MOE_ALLLANE_RELEASE 1`, `MOE_PROXY_FENCE 0`,
  `MOE_SYNCWARP_RELEASE 0`, `MOE_TRI 0`, `MOE_MMA32 0`, `MOE_SMALL_WAIT 1` (so `DEEP` false),
  `MOE_XPF256 == MOE_XPFSMALL == 0`, `MOE_HOIST 1`, `MOE_MODE_SMALL = MOE_MODE_LARGE = "fused"`.
- Fence census: base has 6 `fence.proxy.async` sites, hard2b has those six plus the new one at 1068
  (empty on 13.0, so the judge PTX still shows 6, as `sass13/report.txt` records): 1085 dead
  `slot_proxy_fence`; 1979 `stg`→`bulk_s2g`; 2542/2614 the GEMM1→GEMM2 global handoff; 5534/5913 the
  attention Q-tile write fences. Nothing else was added or removed.

## 2. Is P1 resolved under the team's decision? — **Yes, and it is resolved on merits, not by the decision.**

I have to be precise about what does the work here, because (a) and (b) alone do not:

- (a) "NVIDIA's 13.4 lowers the read fence to nothing" is an argument about the compiler, and it cuts
  both ways: it says the fence is not needed, but also that the file does not implement the ordering
  it documents. (b) says the judge binary is identical to base — that is a *no-new-risk* statement, not
  a correctness proof; it would be equally true if base were wrong.
- What actually closes P1 is that **the WAR window is empty in this code**, which I checked this time
  and did not check before:

  1. Between the full-barrier wait and the empty arrive, every generic access to the staged slot is a
     read (`uint4 nwq`, `uint2 nsc`, consumed by `convert8`; the X tile is read by `wgmma` through a
     descriptor). The epilogue writes go to `stg`, the barriers to `bars[]`. Verified at every live
     release: 1872 (`kk == 0`, non-DEEP GROUP4), 1906 (`kk == 0, j == 0`, N > 128), 1922 (tail),
     and the dead TRI/DEEP/MMA32/`consumer_tile` sites.
  2. For the live schedule the *last* generic read of the stage released at `kk == 0` of the next
     stage was issued in that stage's `kk == 2` prefetch and is consumed by `convert8` at its
     `kk == 3` — a register data dependence, one full k-block before the release point. A load whose
     value has been consumed has completed; there is no in-flight LDS of the released stage at the
     arrive, at any release site, including the tail (`wg_wait<0>` first). `XPF` is 0, so there is no
     cross-stage prefetch that could change this.
  3. The stage's `wgmma` reads are ordered by `wgmma.wait_group` before the arrive (`wg_wait<1>` at
     the mid release returns once only the current stage's first group can be pending; `wg_wait<0>`
     before the tail), and wgmma→TMA are both async proxy, so no proxy fence is in play there either.

  i.e. both proxies' read completion is ordered ahead of the empty arrive by data dependence and
  `wgmma.wait_group`, not by a proxy fence. That is why ptxas can delete the read-only fence on
  sm_90a without creating a hole, and it is a stronger statement than the compiler measurement.

So P1 is **withdrawn**: my earlier text asserted the PTX rule ("generic reads before async writes need
`fence.proxy.async`") without showing the window could be non-empty. It cannot, on this schedule. The
same argument clears base, and it is the argument an upstream reviewer will need (nit N4).

Consistency with the measurements, which I checked and which hang together:

- Judge nvcc 13.0, whole `load_inline` TU, both `fast_scales` variants: `FULLTU_CODE_IDENTICAL 1`,
  49 device functions, `.text`/`.nv.constant*`/`.nv.shared*` equal; fast `moe_fused_persistent<0>`
  text md5 `59cfedaf…`, `<1>` `1983bea2…` on both sides (`sass13/fulltu_recompare.txt`).
- `moe_fused_persistent<0>` cubin md5 `271e9b32dfafd309422cedf3604e5988` for base, hard2 and hard2b;
  DEPBAR 12×`0x1` + 4×`0x0`; the post-arrive LDS are `%r165+9216` / `%r166+9216`, later k-blocks of a
  slot already read, not a new base for the released stage.
- 13.4: hard2's empty-asm cubin md5 `5744e9a4…` equals base's 13.4 build; the real read fence adds PTX
  at 8 arrives and ptxas emits no MEMBAR/FENCE, no C7513, same 168 regs / 0 spills.
- Consequence: the 5.25% belongs to hard1's **full** fence (job 0231, valid: no `AB_B_PATH`), not to
  the empty asm. The 0326/0283 "1.052x hard2b" numbers are the `vj_ab.py run` bug (base vs hard1);
  I recomputed both JSONs: `ab_hard2/h2b_vs_base.json` geomean **1.0526** over 40 block-shapes,
  `ab_hard2/rename_hunk/hard2b.json` geomean **1.0001** (per shape 0.9980–1.0018). Direction confirmed
  by `lab/run_rename_ab.sh`: A = base, B = hard2b, via `hunks` (which passes `b_path`; `_collect` keeps
  a caller-supplied `AB_B_PATH` in the fixed tree).

Residual exposure, for the record: the argument is schedule-specific. It must be re-made if anyone
re-enables `MOE_XPF*`/`MOE_TRI`/`DEEP`, adds a generic store into the ring, or moves a stage's
prefetch across the release. It also says nothing about what a conservative `racecheck` model will
report — that flag would be identical on base and hard2b (same cubin) and is a tool-model statement,
not a new defect.

## 3. Do the P3 items still stand, and is any a blocker? — **They all stand. None is a blocker.**

| P3 (as filed against base) | still present in hard2b | live? | blocking? |
|---|---|---|---|
| `moe_gemm_kernel`: `__syncthreads()` reached from producer and consumer role-split PCs | yes — 6 sites (1493, 1527, 1534, 1547, 1568, 1569) across the role branches | **no**: `MOE_MODE_SMALL = MOE_MODE_LARGE = "fused"` (262–263), so `moe_gemm_persistent` is the only MoE GEMM launched; `moe_gemm_persistent` itself has one block-uniform sync at 2093 | no |
| `qk_prep_kernel` reads `pos[t]` / `loc[t]` before `pdl_enter()` | yes — 3426–3428 (base 3389–3392), unchanged. **Correction to my base review:** only the position and cache-row loads precede `pdl_enter()`; `*ksc` / `*vsc` are read inside the `tid < 16` body at 3457/3467, i.e. *after* it. My earlier text listed them as pre-`pdl_enter`, which was wrong — the set is smaller, not larger. | harmless today: `OKC_PDL` is 1, but the predecessor is `_mm` (`torch.mm` or `lt_run`), neither PDL-launched; `pdl_enter()` is at 3428 | no — but it is the one that becomes a wrong-cache-slot bug if a PDL launch is ever inserted there |
| dead kernels with no `pdl_enter` / stale variants | yes — `attn_combine_kernel` (6027) unreferenced; `boundary2_kernel` (3274) unreferenced (`_boundary2` appears only in a comment, 6571) | no | no |

None of the three is touched by the diff, and none is reachable in the frozen configuration, so none
can block hard2b. P3-2 stays the one-line hardening I recommended; it is not a reason to hold a file
that is machine-identical to the base we already trust for everything else.

## 4. Is the T=3012/16384 numeric gate (job 0326) adequate for `boundary_rc`? — **Yes.**

What the gate actually runs (`run_h2b_gate.sh` → `vj_gate_h2.py numeric` → `vj_bigcheck.NUMERIC`, the
file's mtime 06:56 predates the 10:02 job, so this is the list that ran), each through `kernel_fn` —
the timed entry — and compared with `reference.check_implementation`, seed 4242:

| case | T | boundary_rc |
|---|---:|---:|
| ctx 80000 full, ctx 80000 sliding | 3012 | 0 |
| ctx 0 full | 16384 | 1 |
| ctx 32768 full, ctx 65536 full, ctx 32768 sliding | 16384 | 1 |

`rc` is `T >= BND_CUDA_MIN(1) and BND_RECOMPUTE(True) and T >= BND_RC_MIN_T(8192)`, and at 16384 the
launch takes `st["mod"].boundary_rc(…, 1, …)` then `boundary_rc(…, 2, …)`, so MODE 1 (writes
`rio[row] = r1`, skips the stream store) and MODE 2 (rebuilds `α1·s + β1·(br1·rio[row])` with
`__fmaf_rn`) are both executed end to end at the scored token count, for the full layer at three ctx
values and the sliding layer at 32768. That is precisely the gap I raised: the five TASK tests stop at
4096 and never reach the rc branch.

Why that is adequate for this risk:

- The rebuild is the same float expression as MODE 1's store (`__fmaf_rn(av, s, bv*(f*r1p))`), and the
  only coupling between the passes is `rio[row]`; the check therefore exercises the handoff, not just
  the two kernels in isolation. A wrong `r1`, a swapped `alpha1/beta1` vector, or a MODE-0-style
  expression would show as O(0.1–1) relative L2 against bounds of 0.044–0.129 — it cannot pass.
- `check_implementation` is the judge's own spec function: routing, residual-update relative L2 with
  the FP8-query-derived bound, next attention input, and the new k/v cache entries (so MODE 1's `h` is
  checked downstream through attention and the cache, not only at the boundary).
- Job 0231's table (base and hard1) shows 2.1e-2…5.5e-2 against those bounds with *identical* errors
  between the two files. hard2b is byte-identical to both on the judge, so those numbers transfer
  exactly. 0326's per-case rel-L2 lines are not on disk; it is recorded as `NUMERIC_RC:0`, i.e. the
  same six cases passed on the frozen file with the same bounds.

Residual gaps, all low and none reopening the question: only one seed/run per case (the rc path is
deterministic arithmetic, so this is the right granularity — the gate is not a race or determinism
test, and P1's closure does not rest on it); no case in `8192 ≤ T < 16384` (the path is
T-parameterised only through sizes and launch config; the final "nearby shapes" rerun may hit it); the
printed `boundary_rc=` is derived from module constants rather than the executed branch (same
constants drive `kernel_fn`, so it is accurate, but it is a proxy); page-64/outlier distributions are
soak-only at T=128, which does not touch rc.

## Nits (non-blocking)

- **N1 — stale header in a frozen file.** Lines 1, 11–14 say "Not frozen", "the empty asm was **REAL
  LOSS 1.0518**", "Until that report exists, do not exact-check", "hard1 stays the prefill freeze".
  Three of those are now false, and the 1.0518 is the withdrawn `vj_ab.py run` number (base vs hard1),
  not a property of the empty asm: on 13.0 the empty asm changed nothing (jobs 0324/0366/0367, cubin
  md5 `271e9b32…` identical). The report the header waits for exists, and its answer is "no sink".
  This is the header a human reads first when they pick up the submission. Do not edit the frozen file
  now (md5 churn); record the correction in `NOTES.md` here, and if this file ever becomes the board
  entry, re-freeze with the corrected lines and re-run 0371 plus the TU compare (cheap: the code is
  identical by construction).
- **N2 — `infra.md` still shows the expensive macro.** The §DECISION "use verbatim" block keeps
  `asm volatile("" ::: "memory")` in the `< 13.4` branch, which the 08:19 UPDATE withdraws and which
  job 0231 measured as a 5.25% prefill loss. hard2b follows the UPDATE. Update the block, or the next
  prefill file will copy the 5.2% version.
- **N3 — hard2b is a no-op on the judge.** Identical cubin, 1.0001 [0.9996, 1.0007]: its value is
  provenance/compliance, not speed, and an exact check would only reproduce base's `76bc6f9c` within
  noise (the judge-visible deltas are the extension name and a host-side print). Treat it as the new
  working base, not as an improvement, and do not let it displace a faster entry.
- **N4 — for upstreaming, document why the fence is not load-bearing.** The file requests a fence the
  judged binary does not contain; an upstream reviewer will read that as a missing fence. One sentence
  with the §2 argument ("the released stage's last generic read is consumed by `convert8` in the same
  stage, and `wgmma.wait_group` covers the async-proxy reads, so the release is already ordered") is
  what makes the comment honest and reviewable.
- **N5 — the fence's cost is compiler-dependent.** If a future nvcc stops eliding it on sm_90a, this
  file gets 5.25% slower (correctly). Re-time if the judge image changes. The `__CUDACC_VER_MAJOR__ > 13`
  branch is unverified against a PTX 10 rename — that would fail to compile, which is loud and acceptable.
- **N6 — the pending no-fence stress test cannot change this disposition.** hard2b is base's binary;
  any result is a statement about base. If it shows real corruption, it is not fixable in this file at
  all (the judge toolchain cannot assemble the fence) and would require re-examining §2 or changing the
  schedule.

## Disposition

CLEAN WITH NITS. No code change requested. P1 is closed on the §2 argument and should be recorded as
withdrawn (with the reason), not as "accepted on the team's decision". If this file is going to the
board as the entry, fix N1 first (comment-only, but it changes the md5, so re-run 0371 and the TU
compare — both cheap, the code cannot move); otherwise leave it frozen and record the correction in
`NOTES.md`. P3-2 is the only latent bug worth a line of work before anyone touches the PDL graph.
N2 is worth five minutes because the current KB block would make the next file 5.2% slower.

## Appendix — evidence

Reproduced here: md5s; the whole-file and comment-stripped diffs; the macro string vs `infra.md`; the
8 call sites and live flags; the fence census; the consumer read/consume/release order at 1690–1930
(hard2b); `rc`/`boundary_rc` launch (6480–6580) and MODE 1/MODE 2 (3488–3565); the gate scripts and
`NUMERIC` list; `reference.check_implementation`; the abstat geomeans recomputed from both A/B JSONs;
`sass13/report.txt` and `fulltu_recompare.txt` line items cited above.

Not reproduced: nvcc 13.0 is not installed on this box and I ran no GPU work, so the 13.0 SASS/cubin
comparisons and the 13.4 fence-lowering are the team's measurements, which I checked for internal
consistency and cross-consistency (13.0 identical cubins + 13.4 identical cubins + 0371 noise + 0326
numeric all agree). Job 0326's stdout is not on disk; I used the summary recorded in
`REVIEW_hard2.md`/`NOTES.md` and the gate scripts that produced it. No `okc`, no exact check.
