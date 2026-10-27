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
| 6356224d0e744ec0 (paired lab, 5/5) | cand_r21k_zgc_lab.py | e729815e49a23bbd4817e31f78a06f2d | 1.9716x (timed r20_fc) | Z/B mean ratios: bs1 1.166, bs8 1.234, bs16 1.132, bs32 1.205; all REJECT |
| f038c6832d794f45 (cluster lab, setup FAIL) | cand_r21k_zcc_lab.py | 95ce3f95852789bb640bb79b027080d2 | no score; bs64 launch failure | FULL C4/B: bs1 0.9931, bs8 0.9952, bs16 0.9972, bs32 0.9984; all REJECT |

## Milestone 1 — implementation and first local harness (2026-10-27 ~20:10 UTC)

- `make_r21k.py` appends ordered posts to the unmodified r20_fc base. `zgc_post.py` patches four unique K2 variants, their host binding, dispatch, self-tests, graph validation, and exact-size cooperative-launch sweeps.
- sm_90a cubin build passes. Every zgc variant has the same REG/STACK as its baseline K2 (bs1 80/0; bs4-8 128/0; bs16 127/0; bs32 128/48). No new mainloop spill.
- First local harness (`local_tests.log`): 5/5 judge tests PASS, prepare 36.9 s on sm_120, all five zgc buckets enabled.
- Coverage fix after that run: bucket 32 dispatches through bs64, so its prepare sweep is now explicitly 23-64 (the initial 23-45 formula was wrong). Regenerated candidate and lab before the full gate.
- Current generated files: `cand_r21k_zgc.py` md5 `8f6f0e34fa214b613f912059bbe4fbdd`; `cand_r21k_zgc_lab.py` md5 `e729815e49a23bbd4817e31f78a06f2d`.
- `zgc_lab_post.py` performs paired B/Z cold-L2 graph timing, then disables zgc so the check's timed path is exact r20_fc.
- `gate_zgc.py` covers eager/graph correctness, normal/skewed and adversarial routes, scratch reset, and 300 queued replays per small-batch route. Running now; no okc checks launched.

## Milestone 2 — first judge lab rejects zgc (2026-10-27 ~20:17 UTC)

- Local gates before the check: `ZGC GATE ALL OK` (14 graph shapes, all8/dup/hot1/nolocal, 300 bitwise replays at each of 9 small-batch cases); lean local memcheck 0 errors. Judge check itself passed 5/5 and prepare was 165.3 s.
- Paired Z/B mean ratios: normal bs1 1.1661, bs4 1.1936, bs8 1.2340, bs12 1.1883, bs16 1.1323, bs24 1.2208, bs32 1.2052, bs48 1.2199, bs64 1.2160; skewed bs16 1.2366, bs32 1.3365, bs64 1.3487. **Every zgc bucket rejected.** Timed r20_fc scored 1.9716x; full lab log is `profiles/cand_r21k_zgc_lab.6356224d0e744ec0.log`.
- Next decisive lab (`zall_lab_post.py`): B exact r20, Z rejected grid fusion, F separate z/rstd K2 + flat K3, and C2/C4 = K3-only cluster decomposition. The C routes leave K1/K2 unchanged. `zsf_post.py` and `zcc_post.py` are implemented; C-only candidate md5 `c82fec4e60cad2065e27e9be86bd43cd`; all-route lab md5 `0a16f3aebd4196777a46cc94d001a8e5`.
- No additional checks launched yet (one used of the two allotted before 00:00 UTC).

## Milestone 3 — cluster K3 locally green (2026-10-27 ~20:23 UTC)

- `gate_zcc.log`: CL4 graph correctness at all 14 small-batch cases, all8/dup/hot1/nolocal pass, and 300 bitwise replays at each of 9 cases with zero mismatch/reset failure. CL2 and CL4 both pass every prepare eager/graph/sweep test through bs64.
- sm_90a `zcc_sm90.cubin` builds. CL2 = 100 regs / 0 stack / 0 local; CL4 = 96 / 0 / 0. K1/K2 variants are unchanged.
- C-only generation reproduced byte-for-byte (md5 `c82fec4e60cad2065e27e9be86bd43cd`). All-route second lab is in local smoke now; no second check launched yet.

## Milestone 4 — combine lane closed, ptx started (2026-10-27 ~20:55 UTC)

- `f038c6832d794f45` returned C4/B FULL ratios bs1 0.9931, bs8 0.9952, bs16 0.9972, bs32 0.9984, all below the 0.97 adoption threshold; K3-isolated C4 was 0.9491/0.9569/0.9536/0.9289. The lab then failed at bs64 (`unspecified launch failure`), also reproduced locally. **zcc is rejected and will not be frozen.**
- New evidence from Opus `aa9d638b`: large TMA reads are 10-15% faster than LDG on the judge, while fsk loses in reductions/combine. `ptx_post.py` therefore leaves board tasking, full-row K2, DFL, reductions, and K3 intact; it only stage-packs the existing PT feed (one bulk per stage, per-warp empty arrivals, S2).
- Route K = PTX K2 only with DFL; route A = both GEMMs with DF off. `ptx_lab_post.py` measures FULL and K1/K2-isolated B/PTX ratios.
- Both pre-midnight checks are used. No ptx check has launched. Local PTX_S=1 twin testing is underway; default judge config is S2.
