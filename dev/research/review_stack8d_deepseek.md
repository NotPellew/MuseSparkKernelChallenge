# Extra correctness review — stack8d (`problems/decode_layer/stack/cand_stack8d.py`)

Reviewer: DeepSeek V4.1 Flash (extra, read-only). No GPU, no okc, no compiles, no git writes; only this file written.

## What was reviewed

| item | md5 | note |
|---|---|---|
| `cand_stack8d.py` | **1c73881733467fb67222300e3d266b92** | 825518 B, mtime 12:18:29 local — this is the file on disk at the end of the review |
| `make_stack8d.py` | 56454abe02cf8c2ef8421a17e5bbd2f2 | regenerated in memory (no write): output == the file byte for byte |
| base `cand_stack8b.py` | f26366b89f5a7f2e604d225025dbbff8 | the generator's own md5 gate passes |

**The file moved while I reviewed it.** The brief names md5 `3f6bb41c`; that version was on disk when I started. It was
replaced by `72e83a3d` at 12:12 and by `1c738817` at 12:18 (generator 04502054 -> ... -> 56454abe). The delta grew in D2/D3
(see "drift" below). **All findings/verdicts below are for 1c738817 only.**

Method: `diff` vs the base, an in-memory re-run of the generator (provenance + no hidden edits), a full read of the two
changed device regions and of `_np_o1_check`/`_np_o1_static`/`_np_o1_use`, the `[path]` print, and a cross-read of
`problems/decode_layer/reference.py` (`route`, `residual_coefficients`, `check_implementation`), `checks.py`
(`compare`, `query_precision_bound`, `ROW_FACTOR`), and the sk2 instance selection / arming in the candidate.

## D1 — rw8 only with O1 on (the switch)

Verified by reading, all consistent:

1. **One predicate, both sides.** `cand_stack8d.py:10674` `const bool o1f = FUSE && MT == 1 && TOKR == 16 && o1sl != nullptr;`
   is the only `o1f` in the kernel (declared at kernel scope, before any warp split, uniform). The routing-warp gate
   `:10879 if (o1f)` and the consumer gate `:11078 if (MT == 1 && o1f)` therefore cannot disagree — the failure mode
   "rw8 running with O1 off" (or the reverse) would need two different predicates, and there is only one.
2. **Host twin.** `:11506` `const bool o1f = FUSE && MT == 1 && TOKR == 16 && g_o1f_sl != nullptr && g_rr_ids != nullptr && M <= 8;`
   gates only `Mx` (`:11507`) and whether `q4 = g_o1f_sl` is passed (`:11542-11544`). So device `o1f` <=> host `o1f`:
   `o1sl` is non-null only on a launch whose host `o1f` held, and the host `o1f` extra condition `M <= 8` is implied at
   runtime by `o1` itself (`_np_o1_use` rejects T > 8, `:15125`). `o1f` => M <= 8, so `if (o1f)` is a strict subset of the
   old `if (M <= 8)`: the O1-on path is bit-for-bit what stack8b gated, and nothing else changes.
3. **Instance selection makes it a compile-time false for the O1-off 8-token launch.** `bfp__sk2_tokr` (`:12646-12647`)
   maps m <= 8 -> 8; the O1-off launch is `:15369 bfp_fused_pooler_router(h, state["bfp"])` -> `tokr=8` ->
   `sk2_kernel<MT=1, TOKR=8, ...>`, where `TOKR == 16` is false, so the rw8 body is dead code (matches the preflight's
   `MEMBAR 18->12` = back to v2bw4's count on `sk2_kernel<1,8,...>`, and `instr 5258->5206` only on `<1,16,...>`).
   O1 uses `:15367 ... m=T, tokr=16`. T 9..16 is the same `TOKR=16` instance with `o1sl == nullptr` (never armed above
   T = 8: `:15364` is inside `if o1`, and `o1` requires T <= 8) -> `o1f` false -> v2bw4, exactly as in stack8b.
4. **Barrier bookkeeping is closed in both modes** (`NC = NW*32` compute warps, `NP_RRW*32 = 128` routing threads; the
   producer warp returns at `:10798` and the escape warps at `:10995`, neither ever touches 2/4/5):
   - bar 5: `:11080 bar.arrive 5` (consumers, inside the `o1f` branch) <-> `:10881 bar.sync 5` (routing warps, `o1f` branch).
   - bar 4: `:10851 bar.arrive 4` (routing warps, `if (o1f)` prologue) <-> `:11310 if (o1f) bar.sync 4` (consumers).
   - bar 2: `:11125 bar.arrive 2` (consumers, `if constexpr (MT==1)`, inside the **else** branch) <-> `:10929 bar.sync 2`
     (routing warps, `else`). Counts are `NC + NP_RRW*32` on both sides of each pair.
   Each barrier has a producer and a consumer in exactly the mode that uses it, and none in the other; no arrive without a
   matching sync, so no hang and no cross-mode aliasing. The consumer `else` body (`:11081-11132`: `named_bar(1,NC)`,
   `part`/`rcnt`/`outr`, `np_rtop`, verdict on bar 2) is the base's code verbatim — the generator's hunks there change only
   the comments (checked in the diff).
5. **No stale flag across calls or graph replays.** `o1f` is a per-launch kernel argument (`o1sl`), not a global. The
   one-shot `g_o1f_*` arming (`:15364`, after `sk2_set_rr` at `:15360`) is consumed and cleared by the very next fused
   launch, and `:15372 if o1 and (sk2_o1_take() != 2 or not rr): raise` makes a launch that did not take it a hard error at
   capture time. Under CUDA-graph replay the captured pointer is reused (that is the pre-existing O1 design); `o1_ok` /
   `np_rr_ok` are prepare-time only, read through the pure predicate `_np_o1_static` (`:15109-15120`). The O1-off mode
   passes `q4 = nullptr` and the O1-off instance has no rw8 code at all, so nothing can be re-armed by a previous step.
6. **Indices.** The change adds no index arithmetic. For reference: `ri = tid-(NW+1+NESC)*32` in `[0,128)`, `ri>>3` in
   `[0,16)`, `np_redr[(w*TOKS+tok+8)*8+row]` with `TOKS=16`, `w<WSK` — inside `np_redr[WSK*TOKS*8]`; `part` is
   `32*4*32*8` and `rcnt` 33 ints; `for i = ri; i < M*8` with M <= 8 only reads tokens 0..7. No OOB at T = 1..16.

Conclusion D1: the O1-off path is v2bw4's consumer finalization exactly, and the O1-on path is unchanged from the gated
stack8b. No wrong switch, no stale flag, no race, no deadlock, no OOB found.

## D2 — judge-derived check arithmetic

Verified by reading against the judge's own code:

- **`carried` (`:15218`)** `(a1 * a2 * data["stream"].double()).float()` is the judge's carried stream
  (`reference.py:651-653`: `alpha1, _ = residual_coefficients(attn_residual_gate)`, `alpha2, _ = residual_coefficients(
  ffn_residual_gate)`, `carried = alpha1*alpha2*data["stream"].float()`). `a1`/`a2` (`:15179-15182`) are
  `residual_coefficients` verbatim (temp 0.3, `clamp(..., min=1e-3)`), both `[8192]`, broadcast over `[T,8192]`; `gate2`
  exists (`:14563`) and is BF16. **This was wrong in the 3f6bb41c version** (`a2*s1`), which drops the attention branch:
  at T=1 ls=96 the selected experts are non-local, the MoE output is 0, and that denominator is ~0 -> `nan` -> O1 off.
  The version reviewed has the judge's denominator.
- **`e2` (`:15219`)** `||new[1]-ref[1]|| / ||ref[1]-carried||` is the judge's metric with the v2bw4 path as the reference
  proxy (so the numerator also contains v2bw4's own error: conservative, not lenient).
- **`ew` (`:15220-15221`)** matches the kernel's weight: `np_rr_route_warp` writes `myw / (ws + 1e-15f)` over the 8
  *unbiased* `sigmoid(logit*0.1767766952966369f)` scores (`:10580, :10601-10608`); the check gathers the same 8 ids
  (`new[2]`), normalizes by their sum with the same `+1e-15`, and compares `nwts` (the kernel's `rr_wts`). `h` is the same
  formula the kernel uses (rms eps 1e-5, `gw = 1+pre_ffn`, `rw = hi+lo`), `0.1767766952966369 == ROUTER_MULTIPLIER`
  (`reference.py:51`). Dtypes are consistent (fp64 `h @ rw.T`, `.gather(1, ids.long())`), no dtype-promotion error.
- **Thresholds** 2.0e-2 / 2.5e-2 / 2e-3 vs the judge's `query_precision_bound` (`checks.py:25-28`: `min(0.15,
  max(0.03, 2.5*e4m3_err))`, so >= 0.070 hidden / >= 0.11 update per the handoff) are conservative; `compare`'s per-row
  5x rule (`checks.py:45-54`) is looser than the whole-tensor bound, so the per-row risk is unchanged from stack8b.
- **Control flow**: `st["gate2"]` is read before the `try` but is set unconditionally in prepare (`:14563`), so no KeyError
  can escape; every miss sets `o1_ok = False` and returns; the `finally` clears `np_keep_route` / `np_route_override` /
  `np_route_last`; no NaN-producing division is possible with the corrected `carried`.

## D3 — the `[path]` line

`:14676-14679`. `o1t_` is built from `_np_o1_static` (`:15109`), i.e. the same predicate `_np_o1_use` (`:15122`) uses, so
the line reports ON only for the T where the fused O1 launch will really be taken; the wording now covers both the
agent-attention path (rw8) and the FA3 fallback ("runs O1 off with the v2bw4 consumer epilogue"), which is the case where
`kernel_fn` passes a `gate` (`:15102`) and `_np_o1_use` returns False (`:15125`). The "T 9..16 ... v2bw4" claim is
unconditional and true (rw8 needs `TOKR==16 && o1sl != nullptr`, and `o1sl` is never armed for T > 8). If the check is
skipped by the `NP_CHECK_S` budget, `o1_ok` is unset, the line says OFF, and the run really is O1 off. Nothing is printed
from the timed path: `:15402 state["np_last_path"]` is a string in `state`, read only by `repro/judge_soak.py:77`.
No mismatch between the line and the executed path found in this md5.

## Findings

**None.** No wrong switch condition, no stale flag, no check-arithmetic error, no log/executed-path mismatch, no race or
missing barrier in the changed code, and no OOB at T = 1..16, in `cand_stack8d.py` md5 `1c738817`. (The one real defect I
did find was in the earlier md5 `3f6bb41c`: `carried = a2*s1` — it is fixed in >= `72e83a3d`; see the drift note.)

## Residual risks (not findings, cannot be settled by reading)

1. `ew < 2e-3` (`:15224`) is the only new threshold with a non-obvious margin. My estimate of the natural difference
   (kernel BF16 `h` vs the check's fp64 `h`: ~2e-3 relative on the logit -> ~3.5e-4 on the score -> ~2e-4 on a ~0.125
   weight, plus the fp32-vs-fp64 `rho5`) is 2-5e-4, i.e. 4-10x margin. If the judge's weights push it over, O1 goes off and
   the run falls back to v2bw4 timing (still correct, ~1.2 % slower). The gate log's
   `[o1] O1 on (...) weights X (< 2e-3)` line will show the measured value.
2. `e1`/`e2` compare O1 against the **v2bw4 path**, not fp64, so the effective headroom vs the judge's bound is smaller
   than the nominal 3.5x/4.4x by v2bw4's own error (the measured natural difference was 5.1-5.4e-3). This is the
   stack8b design, not a new defect, and the O1 path was gated with O1 on.
3. The root cause of `29d5090c35d64521` was never identified (0612 did not reproduce it in 12000 calls). D1 removes the
   never-gated path rather than fixing a found race, so the O1-off path's evidence is "byte-identical to v2bw4" (preflight
   `MEMBAR 18->12` = v2bw4's count), not a diagnosis. That is the right trade, but it is not a proof.
4. **Drift:** the file changed three times during this review (`3f6bb41c` -> `72e83a3d` -> `1c738817`, the last two while I
   was reading). If the submitted artifact is `3f6bb41c`, its D2 `carried` is a real defect (zero-denominator case at
   T=1 ls=96). Submit the current md5, and re-run this verdict if it changes again.

## Verdict

**CLEAN** for `problems/decode_layer/stack/cand_stack8d.py` md5 `1c73881733467fb67222300e3d266b92`
(CLAIMED = verified by reading; no GPU evidence in this review).
