# KernelLab review: stack10 skew stress job (B1.3), md5 review
Request: mailbox/done/20261030-2305_t3_skew_landed.md. Reviewed from the code (stack10/*.py, s10skew_jobs.sh, SKEW_README.md, decode_layer/reference.py), not notes.

## Verdict: READY to queue as `#HOLD t3-s10-skew-b|20m|...` (box time still goes to Yannic for the GO, as always)
No blocker. Three non-blocking notes below; none changes the pass/fail outcome of a clean run.

## Verified
- md5 (on Yannic's PC, 23:07 CET): s10skew_jobs.sh 266f851c, skewlib.py edfe8e81, skew10.py e07db0ee, smem10.py fba6fcb9, san_skew.py 38cd8fe2, SKEW_README.md 1a070361. `md5sum -c MD5SUMS MD5SUMS_skew`: all OK.
- `skew10.py --selftest` re-run here (.venv, CPU): clean rc 0; all 6 injected faults caught; SELFTEST OK.
- skewlib.replicate covers every per-request input that feeds attention: stream, attn_input, K/V pages (n = seq_len + q_len pages at page 1, incl. the new-token slot). positions, cache_seqlens, cu_seqlens_q, scheduler_metadata depend only on seq_lens, which spread=fixed makes equal. So identical requests are identical inputs.
- build_case's local_start = 32 * argmax(bincount(ids // 32)) is exactly reference.case_fields. The U-case "other tokens avoid the group's local experts" is enforced implicitly and correctly by hist.max == same (any overlap would give same + 1).
- wts_vs_ref's ROUTE_SCALE 1.0 / ROUTE_EPS 1e-15 match reference.py lines 52-53.
- S8 is a correct edge case: at T 8 no expert can exceed 8 routes (one route per token per expert), so it tests the TINY2 maximum, not a fat unit.
- Graph path: route tensors captured during capture and cloned after each replay is right if the hook stores device tensors (box-only, already listed as untested).
- Exit-code plumbing: smem 2 = STOP before anything else, 4 = unverified (FAIL=1, continues), cases timeout 124 still runs compare; san needs 6 `PASS rr=True` + 0 errors. Matches the pre-registered rules.

## Non-blocking notes
1. Selftest gap: the `peak` injector (R8 / INCONCLUSIVE) is defined but never run, and as written would not trigger: changing id 3 -> 5 at local_start 96 leaves the local peak at 9 (checked: local_hist of the mutated row = 1 there). So the INCONCLUSIVE path is untested on CPU. Fix if cheap (inject e.g. id 100 -> 99 in one call, assert "INCONCLUSIVE"), otherwise accept.
2. smem10 false-STOP edge: static_false comes from the query copy. If the query copy fails (unverified) AND moe_fused has nonzero static smem, the launch check compares against 147,328 + 0 and calls a MISMATCH (exit 2) when it is really unverified. Static is expected 0, so low risk; a STOP there should be read with the query lines before concluding anything.
3. smem builds two TU copies with torch cpp_extension in two threads. Distinct module names, so separate build dirs and batons; should be fine, but if it flakes on the box it shows up as exit 4 (unverified), not a false pass.

## No-cost agreement
Nothing here needs extra money beyond the existing box queue; the GO for the box run stays with Yannic through T3.
