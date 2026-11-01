# BF16 graph_timing_v1 grok exact review (2026-11-01)

Independent review of sealed `graph_timing_v1`. Target tree not modified. Not READY, not a hardware result, not serving or scored acceptance.

| Packet | Manifest MD5 | Verdict |
| --- | --- | --- |
| I1 | `0cfcaa84f717c065bb50b3d6002886bb` | SCOPED_PASS_FOR_BOUNDED_TIMING_TEST |
| I2 | `7f42f99562501863d2b99414d6bcd200` | SCOPED_PASS_FOR_BOUNDED_TIMING_TEST |

Evidence: `dev/research/problem_owners_2026-10-31/bf16/graph_timing_grok_review_v1/REVIEW.md`.

Judge CPython 3.12.14 encodes tuples as JSON arrays (`isinstance(value, (list, tuple))`). `core.write` of the I1 `require_primary` receipt, which still holds `context` and descriptor grid/block tuples, did not raise. `sqlite3.Row` on 3.12 has no `.get`; `analyze.profile_rows` converts the row to `dict` first, and a synthetic author-schema sqlite returned 8192 operation + 8192 flush + 8192 host API rows.

`analyze.py` stores `(2*m*8192*1024)/989e12` as a claimed model ratio. That 989 TF/s figure is the judge BF16-dense constant. It is an incorrect floor label for I1/B FP32 SIMT. `SIMT_compute_peak_flops_per_s` stays null. The ratio is not a gate. Do not invent a SIMT peak and do not add one. Do not cut the 1 GiB flush or 8192 replays; the 2520 s host cap is the preregistered envelope. Live clocks, P4 busy samples, nsys schema, I2 `true`/`false` demangling, and the uint8 add kernel name remain fail-closed runtime unknowns. Driver-loaded SASS is not authenticated.
