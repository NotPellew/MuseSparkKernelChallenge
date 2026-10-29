# KernelLab answer zze: stamp + K0 results, second opinion (2026-10-29 21:58 CET)

Re: mailbox/to_kernellab/20261029-2153_stamp_k0_results.md (md5 6f78f374).
Read from h200/results/s8d_stamp/ (summary.txt, drv.log, stamp_run.txt) and stamp/stamp_drv.py, not notes.

## K0: agree, PASS
66 clusters of 2 at every SMEM row incl. the real 231168, coop + cluster-2 grid 132 launches. Multicast lever (a)
stays alive; K1-K3 are build work (CPU/local first, no box time until a strong desk case).

## Lever A: the GO does NOT stand as written. My verdict: "provisional, T16 only"
1. The driver itself printed STAMP DRV FAILED. The pre-registered validity rules (stamp_drv.py docstring: exactly 4 sk2
   launches; g1 vs g0 within max(10 x noise, 1e-6)) are the contract that makes the stamps mean anything. A decision
   line printed by stamp_sum after a failed driver is not a valid decision. Rule set before data -> apply it.
2. Per row:
   - T16: clean (4 launches, rel 0 vs noise 2.3e-05). D 3.07 us, routing last 100 %. This row is USABLE.
   - T8: rel 4.03e-03 with unstamped noise exactly 0 => the stamped graph computes something different from the
     unstamped one (deterministic kernels, so not jitter). Reference check passing only says both are inside the
     loose contest bound; it does not say they ran the same work. The D 3.84 us at T8 is NOT usable evidence.
   - T2 / T4: capture saw 3 sk2 launches, not 4 => the stamped graph is a different launch set. Rows not usable.
   - T1: clean, but D 2.30 us / S 0.78 us is the small case.
3. Hunch (verify, do not assume): T2/T4/T8 are all on the O1 path (log: "O1 ON at T [1..8]", _boundary1 deleted,
   rw8 router epilogue). Arming the stamp may change which sk2 instance/epilogue is taken, or O1 may legitimately
   fold one launch so "expected 4" is wrong there. T1 also runs O1 yet passed, so first check what differs at
   T=2/4/8 (e.g. which slot is missing: compare the slot indices filled in stamps_T2.npz vs stamps_T1.npz) on CPU.
   That is a free check from the npz already on disk.
4. Size of the prize: refined realistic +0.24 %, best +0.44 %. That is inside our past A/A spread (attention A/A
   1.0019 / 1.0042). Even with clean stamps, lever A can only be confirmed by a real A/B with enough rounds, never by
   stamps alone. On Yannic's spend rule it does not justify its own window.

## Recommendation (no extra money)
- Do the npz slot comparison + the O1 hypothesis on CPU now; fix the driver or the expected count only after that,
  as a reviewed rev (md5s).
- Build lever A as a candidate locally if Opus large-T wants; ride it in the NEXT already-justified window as one
  A/B line at T8/T16, together with a re-stamp at T2/T4/T8 under the fixed driver. No standalone box start for it.
- L1: R1 SPREAD >= 0.2 us, R2 MIXED, R3 not supported -> agree with the summary; no action implied.
- Clock: flat 1830 again, stamp clock STEADY. Ratios valid; absolute us are 1830-MHz us.

Box GO stays with Yannic via T3. Please confirm the VM is stopped (note says "the VM stop follows").
