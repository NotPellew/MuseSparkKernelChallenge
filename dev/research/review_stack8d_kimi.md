# Independent correctness review: stack8d

**Verdict: FINDINGS**

Scope: only the stack8b -> stack8d delta. Read-only source review; no compiles, GPU runs, `okc`, or git writes. The reviewed hashes match the brief: stack8b `f26366b89f5a7f2e604d225025dbbff8`, stack8d `3f6bb41ccca03bc9324a3ca53525478d`, generator `0450205410d171fcd3a196fb50bbc515`, v2bw4 `7e60888d543edc5393147394516746db`.

## Findings

### F1 — The new residual-update metric does not use the judge's carried term

**Verified by reading:** `problems/decode_layer/stack/cand_stack8d.py:15211-15212` sets `carried = a2 * s1` and computes

`||new_s2 - ref_s2|| / ||ref_s2 - a2*s1||`.

The judge instead sets `carried = alpha1 * alpha2 * data["stream"]` at `problems/decode_layer/reference.py:651-653` and checks `compare(stream - carried, ref_stream - carried, tol)` at `problems/decode_layer/reference.py:657-662`. Thus the judge's denominator is `||ref_s2 - alpha1*alpha2*input_stream||`, not stack8d's denominator. **CLAIMED** to be “the update, as the judge measures” at `cand_stack8d.py:15212` and `make_stack8d.py:10-11`; this is false.

**Concrete failure scenario:** assume the prepare reference otherwise matches the judge, let `A = a2*(s1 - a1*input_stream)` be the attention contribution and `F = ref_s2 - a2*s1` the FFN contribution. Stack8d divides by `||F||`; the judge divides by `||A+F||`. If `A = -0.5*F`, the judge denominator is `0.5*||F||`. With `||new_s2-ref_s2|| = 0.02*||F||`, stack8d computes `e2 = 0.020 < 0.025` and leaves O1 ON, while the judge's update ratio is `0.040`, above even its minimum possible global bound of `0.03` (`reference.py:64-66`, `checks.py:25-28`). Cancellation in the opposite direction can also turn O1 OFF unnecessarily. The new threshold therefore does not establish the claimed judge-margin gate.

### F2 — The `[path]` line can report rw8 when `kernel_fn` takes consumers

**Verified by reading:** `problems/decode_layer/stack/cand_stack8d.py:14676-14678` chooses the logged T<=8 epilogue solely from `st["o1_ok"]`. Actual O1 use additionally rejects `gate is not None` at `cand_stack8d.py:15108-15121`. The FA3 path calls `_after_attention(..., gate, T)` at `cand_stack8d.py:15101`, unlike the agent-attention path's `gate=None` call at `cand_stack8d.py:15059`.

**Concrete failure scenario:** prepare passes O1 and prints `O1 ON ... router epilogue rw8`; on a later T=8 call `_decode_attention7` raises and `_kernel_fn_fa3` is selected (`cand_stack8d.py:15054-15058`), or attention is otherwise unavailable. That call supplies a non-None gate, `_np_o1_use` returns false, and the fused kernel takes the v2bw4 consumer path while the log says rw8. This is a diagnostic correctness issue, not evidence of a numerical kernel bug on the normal agent-attention path.

## Verified by reading (no additional finding)

- **O1-OFF finalization matches v2bw4 in the relevant code.** With O1 off, no fused O1 pointer is supplied (`cand_stack8d.py:11538-11546`), so device `o1f` is false (`cand_stack8d.py:10674`). The routing warps execute `bar.sync 2` followed by conditional routing at `cand_stack8d.py:10928-10930`, matching `cand_v2bw4.py:10596-10600`. Consumers execute the v2bw4 partial-store/finalization sequence at `cand_stack8d.py:11081-11125`, matching `cand_v2bw4.py:10732-10776`: consumer reduction, quarter store, release RMW, last-quarter sum in quarter order, last-tile acq_rel RMW, `np_rtop`, then `bar.arrive 2`. The rw8/barrier-5 handoff is taken only when the same `o1f` is true at `cand_stack8d.py:10879` and `cand_stack8d.py:11078`. For the 8-token instance, `TOKR == 16` in the `o1f` expression is also compile-time false. No new index error, race, or mismatched switch arm was found in this delta by reading.

- **The route-weight formula has no scaling-factor mismatch.** `cand_stack8d.py:15213-15214` gathers unbiased sigmoid scores at the selected IDs and normalizes with `1e-15`, matching `reference.py:419-424` and `reference.py:460-463`. `ROUTE_SCALE` is exactly `1.0` and `ROUTE_EPS` is `1e-15` (`reference.py:51-53`). The comparison uses the candidate weights cloned from the same selected route. **CLAIMED** as “fp64 judge weights”; more precisely, it is an FP64 evaluation using the stored BF16 hi+lo router (`cand_stack8d.py:15169`), not the original FP32 router tensor. No concrete failure from that distinction was established in this source-only review.

- **No new host-synchronized replay assumption was found.** The one-shot host setters/take counters are capture-time plumbing; captured kernel arguments retain the selected pointers. The fused router workspace/counters are allocated once at `cand_stack8d.py:12852-12854`, and the device atomics use modulo tests (`old & 3`, `old & 31`) rather than host resets at `cand_stack8d.py:11093-11118`. The delta adds only branch conditions and prepare-time Python calculations. Back-to-back unsynchronized graph replays were not run, so this source review does not experimentally clear the original failure hypothesis.
