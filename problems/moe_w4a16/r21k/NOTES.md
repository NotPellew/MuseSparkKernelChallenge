# r21k working notes

## Milestone 0 — design selected (2026-10-27 ~20:00 UTC)

- Read the task/reference, r20_fc, r19/r20/wsk history, Opus DESIGN_r21, and Yannic's `dev/kl_probe/moe_feed_2026-10-27.md`.
- Selected **zgc**: existing K1 + z-producing K2 with deterministic last-arriver rstd finalization + cooperative grid-wide flat combine. It removes K3 and does not touch the GEMM mainloop, NVFP4 layout, or dequant.
- This is deliberately different from fsk (inter-column split strips + TMA consumer engine + separate combine).
- Judge-feed assumption: none beyond the existing 3.57 TB/s path. No TMA probe is required for zgc.
- The profile's 4.1/9.2/20.4/16.8 us combine spans at bs1/8/16/32 include PDL wait; they are upper bounds, not claimed net savings. Paired adopt threshold is <= 0.97.

## Checks

| id | file | md5 | score | per-shape |
|---|---|---|---|---|
| 6356224d0e744ec0 (paired lab, pending) | cand_r21k_zgc_lab.py | e729815e49a23bbd4817e31f78a06f2d | pending; timed = r20_fc | pending |

## Milestone 1 — implementation and first local harness (2026-10-27 ~20:10 UTC)

- `make_r21k.py` appends ordered posts to the unmodified r20_fc base. `zgc_post.py` patches four unique K2 variants, their host binding, dispatch, self-tests, graph validation, and exact-size cooperative-launch sweeps.
- sm_90a cubin build passes. Every zgc variant has the same REG/STACK as its baseline K2 (bs1 80/0; bs4-8 128/0; bs16 127/0; bs32 128/48). No new mainloop spill.
- First local harness (`local_tests.log`): 5/5 judge tests PASS, prepare 36.9 s on sm_120, all five zgc buckets enabled.
- Coverage fix after that run: bucket 32 dispatches through bs64, so its prepare sweep is now explicitly 23-64 (the initial 23-45 formula was wrong). Regenerated candidate and lab before the full gate.
- Current generated files: `cand_r21k_zgc.py` md5 `8f6f0e34fa214b613f912059bbe4fbdd`; `cand_r21k_zgc_lab.py` md5 `e729815e49a23bbd4817e31f78a06f2d`.
- `zgc_lab_post.py` performs paired B/Z cold-L2 graph timing, then disables zgc so the check's timed path is exact r20_fc.
- `gate_zgc.py` covers eager/graph correctness, normal/skewed and adversarial routes, scratch reset, and 300 queued replays per small-batch route. Running now; no okc checks launched.
