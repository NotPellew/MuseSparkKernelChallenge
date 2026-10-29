# Morning builds review — Kimi, 2026-10-29

Read-only review of the current files (round-3b md5s checked against the orchestrator's list). No box, okc, GPU build, or git write. I also ran CPU-only integer checks for the R1 ranges, the V3 reciprocal range predicate, and the selection tie rule.

**No BLOCKER found.** The actionable issues are decision-harness handling of invalid data and a stack9 test-coverage limitation.

## 1. MoE round 3 / round 3b

### SHOULD-FIX — a reference-failing release-diet arm can be reported as `FAIL`, not `INVALID`

- **Code:** `problems/moe_w4a16/round3/r3_run.py:531-538`; rule: `problems/moe_w4a16/round3/README.md:90-93`.
- **Failure scenario:** V1r or V1rs fails the reference check while `dcl < 0.10` at both shapes in both processes. `fail_r` becomes true, `vr` becomes `FAIL`, and the `vr != "FAIL"` guard skips the reference-failure override. This contradicts the README's unqualified “INVALID on a V1r / V1rs reference failure” and could close the idea using a broken arm.
- **Suggested fix:** apply `if refr: vr = "INVALID"` unconditionally after the GO/FAIL/INCONCLUSIVE choice. Add a synthetic case combining a reference failure with the FAIL timing/stamp condition.

The same precedence exists in IDEA1 and IDEA2 at `r3_run.py:468-471` and `r3_run.py:507-510`: a reference failure can accompany a `STOP`. Their docstrings say `INVALID (no GO)`, so this is not a literal implementation mismatch, but correctness failures should preferably invalidate every decisive verdict rather than only GO.

### NOTE — release-diet memory model: sound as written; one passing output is not race-stress evidence

- **A-credit chain:** all helper lanes' `inter` stores precede `__syncwarp()`, followed by lane 0's `red.release.gpu` at `problems/moe_w4a16/round3/r3_c1b.py:2784-2803` (macro at `r3_c1b.py:477-483`). The warp barrier orders the participating lanes' memory operations; the elected lane's GPU release then publishes everything already before it in causality order. The consumer's `ld.acquire.gpu` and warp synchronization remain unchanged at `r3_c1b.py:2434-2468`.
- **Grid-barrier chain:** helper stores are ordered by `WS_JOIN` at `r3_c1b.py:2850-2851`, then all compute threads and tid 0 execute `CTA_SYNC` before tid 0's `atom.release.gpu` at `r3_c1b.py:3913-3928`. This is cumulative for the same reason: `WS_JOIN` includes the helper and tid 0, and the later CTA barrier precedes the release. Waiting CTAs retain the acquire read and CTA barrier. The RMW chain also preserves the prior arrivals' releases.
- Thus removing the all-lane `__threadfence()` does not, in my reading, drop any lane's stores from the publication chain. This is generic global memory, not the separate async-proxy-fence question. The single reference check at `r3_run.py:207-214` is adequate for this measurement arm but is not evidence against a rare timing-dependent race; before promotion, use repeated poisoned-output replays with fresh inputs and comparison against V1n.

### Checks with no defect found

- **NW=16:** thread and arrival counts scale together: `NT=512`, `NTL=544`, `CTA_SYNC=512`, `WS_JOIN=544`, and the WS empty/ready mbarriers expect 16 compute-warp arrivals (`r3_c1b.py:578-585`, `r3_c1b.py:3697-3700`, `r3_c1b.py:3721-3724`). The 16-warp scale and weight addressing covers the intended half-slices (`r3_c1b.py:2493-2505`), and partial reductions iterate all 16 warps (`r3_c1b.py:2607-2611`, `r3_c1b.py:2761-2765`).
- **SKSM:** the dynamic allocation is aligned `sizeof(Smem)` plus only the skinny ring (`r3_c1b.py:4089-4100`), exactly where `xbuf` starts (`r3_c1b.py:3636-3639`). The larger `Smem.red` is inside that base, not overlapping the ring. The WS builds use no fat ring or second-token-tile x buffer.
- **E1–E3:** the removed stores/shuffles/atomics match the README, the value math feeds the runtime opaque sink, and ablations use separate scratch (`r3_run.py:186-203`, `r3_c1b.py:2602-2648`, `r3_c1b.py:2770-2848`). Their ABLATION signs and GO/FAIL thresholds match the README at `r3_run.py:542-550`.
- **D3:** the per-B-unit indices are disjoint, WSBL and helper epilogues both stamp, the job/pair table fits the reserved region, and decoding takes each job's last B unit before mapping it to tokens (`r3_c1b.py:2647-2648`, `r3_c1b.py:2839-2840`, `r3_c1b.py:3838-3845`; `r3_run.py:279-328`). It is info-only as registered.
- The stamps are device-side write-only diagnostics. Their overhead is measured by the unstamped/stamped A/A pairs; IDEA1 timing uses unstamped arms, while IDEA2 compares stamped with stamped.

**Verdict: OK to run — fix the RELDIET INVALID precedence before using an automated verdict, and treat any reference-failing run as invalid regardless of the printed label.**

## 2. R1-lite integer complementary cut

### SHOULD-FIX — invalid unit/reference data can still produce a decisive `STOP`

- **Code:** `problems/moe_w4a16/r1cut/r1_run.py:178-208`.
- **Failure scenario:** the unit check or a V1r/V1rs reference check fails while the timing difference exceeds a STOP threshold. `stop` is selected before the validity overrides, and both overrides explicitly preserve `STOP`. A broken cut can therefore be reported as a performance falsification rather than invalid data. The docstring's “INVALID (no GO)” makes this literal behavior consistent with that parenthetical, but it is not a safe decision rule for unattended use.
- **Suggested fix:** make `ref`, `stm`, and `units_bad` unconditionally force `INVALID`; retain the documented no-GO-only behavior for clock/spill invalidity if that pre-registration is intentional.

### Checks with no defect found

- The generated formula is at `problems/moe_w4a16/r1cut/r1_c1b.py:3783-3795`, and the compute-side override reads those same values at `r1_c1b.py:3554-3558`. The helper reads the same `S.wsr[2:4]` at `r1_c1b.py:2693-2736`. Publication is by tid 0 before `WS_JOIN`, so there is no helper/compute range skew.
- Let `F(c)=floor((nA+nB)c/G)` and `A(c)=floor(nAc/G)`. CTA c gets `[F(c)-A(c), F(c+1)-A(c+1))`. Adjacent ranges share endpoints, c=0 starts at 0, c=G ends at `nB`, and `F-A=floor(nBc/G)` is nondecreasing. Therefore every B unit occurs exactly once for every nonnegative `nA`, `nB` and positive `G`; no special alignment is required.
- I exhaustively checked `J=1..88`, `nA=512J`, `nB=256J`, for both `G=132` and local `G=70`: all 17,776 CTA ranges passed adjacency, non-overlap, total coverage, and floor/ceil A+B balance. The `muldiv_g` input bound in `make_r1.py:49-57` is below `2^24` for these cases.
- Other GO/STOP thresholds, dV signs, clock gating, and spill checks match `r1_run.py`'s pre-registered docstring.

**Verdict: OK to run — the cut is correct; override any printed STOP to INVALID when reference, stamp, or unit validation fails.**

## 3. stack9 (A2 + V3) and its stamp/bitid gates

### NOTE — `bitid.py` tests its documented tolerance gate, not complete V3 bit-identity

- **Code:** claim and checks at `problems/decode_layer/stack/stack9/bitid.py:9-15` and `bitid.py:77-98`.
- **Limitation / scenario:** B's ids may match any of three A variants rather than the corresponding A call, float outputs are accepted within `max(10*A_noise, 1e-6)`, and only B call 0 receives the reference check. A systematic B difference that happens to equal an A variant, or a routing-weight difference below the float tolerance, can print `BITID OK`. The test is eager-only and its judge-like inputs do not deliberately exercise NaN, Inf, denormal, or constructed tie cases. It therefore cannot by itself prove the broader “V3 bit-identical” claim.
- **Suggested fix:** keep this as an integration gate, but add a route-level test comparing ids and weights bitwise one call-to-one call, with explicit special values and duplicate keys. Exercise graph replays interleaved with eager launches and both O1 states in one candidate state. The existing def/soak graph gates already cover the ordinary replay path.

### Checks with no defect found — A2 epoch, ordering, and V3

- **Every launch advances the epoch.** Both O1 paths publish `qold` and each tile finalizer increments `rcnt[32]` regardless of `rr_ids` (`problems/decode_layer/stack/stack9/cand_stack9.py:10963-10989` and `cand_stack9.py:11155-11185`). The MT==2 consumer path also retains that unconditional increment (`cand_stack9.py:11186-11193`). I found no fused path that skips the quarter arrival or all-tiles increment; routing-unarmed launches still count.
- **Replay/wrap behavior:** `fused_cnt` is zero-initialized once and not reset (`cand_stack9.py:12914-12922`). A graph capture therefore does not freeze an epoch; each replay reads its own runtime `qold`. For launch L, `qold=4L+q` and `tgt=32(L+1)`, modulo 32-bit wrap. The unsigned target and signed-difference poll at `cand_stack9.py:10659-10667` remain consistent across both counter widths.
- **Acquire/release:** each tile's plain logit stores are CTA-barriered before its finalizer's `atom.add.acq_rel.gpu`; waiters use `ld.acquire.gpu` before `__ldcg` logit reads (`cand_stack9.py:10971-10989`, `cand_stack9.py:11164-11192`, `cand_stack9.py:10661-10672`). Observing this launch's 32nd RMW acquires the complete release sequence. The top finalizer's acquire side is also retained.
- **Deadlock:** only CTAs 1..T-1 can wait, and tile finalizers never wait on those CTAs. Before the MoE dependent can consume SM resources, every fused CTA must have executed `launch_dependents` or exited, which means all tile finalizers have already been scheduled. The wait does not depend on an unprovable all-128-CTA co-residency assumption. Token coverage includes the special case where the top CTA is itself in 1..T-1 (`cand_stack9.py:10647-10656`).
- **V3 special values and ties:** NaN, Inf, zero, and denormals fail `np_rcp_fast_ok` and use the original `1.f/y` path (`cand_stack9.py:10517-10527`, `cand_stack9.py:10591-10601`). The fast formula is used only in the compiler-supported normal range. The tree chooses the left/lower-j entry unless the right key is strictly greater, and the cross-lane reduction still chooses the lowest expert id (`cand_stack9.py:10607-10624`), matching stack8d including equal keys with different scores. The unchanged final weight-reduction order preserves weights once the selected scores match.

**Verdict: OK to run the R/re-stamp chain and the later gates — no A2/V3 device blocker found; do not use `bitid.py` alone as proof of exhaustive bit-identity.**
