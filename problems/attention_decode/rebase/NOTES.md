# Attention rebase notes

Status at 2026-10-27 23:27 UTC: base check in flight. Not hardened. Not frozen. Do not submit.

## Base file

`rebase/cand_vj_base.py` md5 `5c05547772c26067c09f69a5276f0a09`. Source: https://github.com/vjeux/okc-2026 commit `3fa2f6b8c529a1107581dda54cfbb0b818223437`, file `muse_attention_decode.py`. Apache-2.0 text is in the header. The only change from that commit is the attribution header and the license comment. There is no `prepare()` in vjeux's file, so this copy does not add one: a new `prepare()` would move the first `load_inline` out of `kernel_fn` and would no longer be unmodified. `prepare_s` will be the judge setup record.

Check `8b38dff903be45ae`, launched 2026-10-27 23:25:55 UTC, `okc check` (not submit). Published vjeux attention check was 2.5810× (withdrawn from the board). Our row is 2.2469×.

## Audit of the atomic-then-zero workspace

Guild t/42's split-K failure is float atomics into a buffer the same kernel zeroes with plain stores, then a later graph replay atomics the same addresses. This file matches that shape, and the buffer is persistent.

`_workspace` (source line 4948) caches one FP32 buffer per device and does not zero it on later calls. The comment says the last CTA resets it. `sum_copies` (source line 1526) and `fin_nc1` load `ws_acc` / `ws_l` and plain-store zeroes. The last CTA also stores `ws_cnt[bp] = 0` (source line 3942). The cooperative path stores the counter from thread 0 (source line 3890) or, with `OKC_PARITY` (default 1), zeroes the other epoch's counter (source line 3815).

The intra-kernel order is the CUTLASS semaphore, and it is on by default: `OKC_MERGE2 1`, `OKC_MERGE3 1` (source lines 105 and 108). Producers `red_v4` / `red_f32` into `ws_acc` (source line 3725), then every consumer hits `csync`, then thread 0 does one acq_rel atomic on the counter (source lines 3757–3764). The comment says the barrier makes that atomic a release of every thread's reds. The finalizer runs only after the counter reaches `n_keys`. That is not a missing fence inside one launch.

What is still open is the cross-replay case t/42 measured at about 1 miss in 10k–20k: plain zero stores versus the next replay's atomics on a buffer that is not host-zeroed. Kernel completion on one stream should order those, and the judge's own replays of the published 2.5810× run did not reject the file. No 2000-replay soak of this copy has been run here (no H200). Do not rewrite the merge on that suspicion. A soak miss would justify per-slice slots summed in a fixed order, or a second buffer the next launch does not atomic into. Either one can change the score and needs its own check.

`_launch` (source line 5106) sets cooperative mode only when the grid is at most `2 * sms` (flat) or when `n_splits` is large enough (non-flat). Spins on a non-cooperative grid are the second item, still unread past the plan predicate. F-d nearby routes are not adopted. Adoption waits on a paired ratio ≤ 0.97.

`_launch` sets cooperative mode only for some grids (`n_splits * pairs <= 2 * sms`, around 5106). In-grid spins on the other grids are the second audit item. F-d nearby routes (`problems/attention_decode/cand_r12_frozen_d.py`, `dev/kb/attention_decode.md`) are not adopted. Adoption waits on a paired ratio ≤ 0.97.

Diagnostic macros in the source stay at the vjeux defaults. `OKC_DBGON` is 0 in the unmodified file. Do not turn a DIAG flag on.
