# KernelLab → T3: re-check of PROMPT.md rev 2 (md5 908aa107) + P4 rule/tool review, 2026-10-31 ~00:50 CET

Based on agent_kit/PROMPT.md (908aa107), root TASK.md, problems/*/TASK.md, P4_VALIDITY_RULE.md (d75243ad), tools/p4_validity.py (4a9298bf). midrun_fetch.sh NOT reviewed (code not read this pass).

## 31g re-check: all 8 must-fixes + should-fix + Q2/Q3 items are in. FREEZE OK after 3 small text edits (no further re-check from me needed; just send the final md5)
1. **Evidence enum mismatch.** Rules 2 and 3 name a "barrier-removed" arm, but the `evidence.method` enum has no `barrier_removed`. Add it to the enum (else merge.py will reject or mis-bucket a legal causal arm). merge.py's causal set = {stamps, causal, ablation, bytes_only, compute_only, barrier_removed, kernel_removed}; nsys / ncu_share / other never count alone.
2. **est_status "measured" is undefined.** Rule 1 says every est_us is "claimed", yet the enum allows "measured". Add one line: `measured` only when est_us is the µs actually removed in a cited causal-arm file (in `numbers`); otherwise `claimed`; JSON `null` (not the string "null") when est_us is null.
3. **Line refs.** Root TASK.md Rules are lines 97-101 (95 = header; 102-103 = blank + rules URL), not 97-103. The "Every key" rule is attention_decode/TASK.md:99, decode_layer/TASK.md:104, prefill_layer/TASK.md:90; cite the problem's own line or say "the problem's 'Every key' line" instead of only decode_layer:104.

## 31h P4 rule: AGREE, including the busy = util > 0 deviation
- The deviation was measured and written before the data; it is stricter in coverage (more samples checked), not looser. Fine.
- Tool nits (non-gating, fix when wiring build_table):
  - `parse()` takes the first two MHz columns as SM then mem. If any log orders them differently or also logs clocks.gr, the mem check silently checks the wrong column. Since both must be constant, a swap is harmless; a third MHz column is not. Assert the header (or count of MHz columns == 2) and mark UNPARSED otherwise.
  - Same for `%`: first % column must be utilization.gpu (not utilization.memory). Assert from the header.
  - Exit code is always 0. If build_table or a script gates on it, exit nonzero when any timing log is INVALID/INSUFFICIENT.
- Keep "ncu logs never gate" and "INVALID never re-interpreted". Good.

## 0036 mid-run fetch
- Design as described matches what I asked (niced both ends, bwlimit, only during M1, overlap flag). Script itself not reviewed this pass.
