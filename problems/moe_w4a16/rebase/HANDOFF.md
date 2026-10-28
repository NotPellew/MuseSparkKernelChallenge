# MoE rebase handoff

Updated 2026-10-28 00:52 UTC. **FROZEN.** Do not submit. Do not edit `cand_vj_base.py` or `cand_vj_hard2.py`. The 2% judge band is no longer the loss test: job `0115-ab-moe-h2` is 5 paired blocks of hard2 against the base, plus an A/A control, verdict from `dev/tools/abstat.py`. A REAL LOSS, overall or on one shape, reopens this freeze.

Frozen file: `cand_vj_hard2.py` md5 `4fdf3674fbad4ac4ddcbd160d08cc110`. Check `37b6ba05f30f4ce0` **passed 2.2984× [2.264, 2.333]**, score_us 5851.36, prepare_s **164.155**, content hash `a37b4e7cf133a6f644046c91e3a76467834573a0db955a8e90f236fa12a812b0`. −1.29% vs base reproduction 2.3283× (inside the 2% band: NEUTRAL). Review guide is the top of `NOTES.md`. Ready for one efficiency review and two correctness reviews.

Do not judge-check `cand_vj_hard.py` (md5 `d7233cb3dd6757b52feb7f07cb1b0555`): its aligned `WS_JOIN` is a real defect.

## Done

- `cand_vj_base.py` md5 `2143fae2660f8e11e967b66b2cff6fdf`. Unmodified vjeux kernel, Apache-2.0 header, `prepare_s` print. Check `8d31dd9e37164978` **passed 2.3283× [2.293, 2.364]**, prepare_s **165.658**. Matches published vjeux 2.3245× within noise. Beats our board 1.930×. Per-shape table is in `NOTES.md`.
- `cand_vj_hard.py` md5 `d7233cb3dd6757b52feb7f07cb1b0555`. Consumer `fence.proxy.async.shared::cta` at the six TMA-release sites, cooperative launch, occupancy refusal, nearby guards. `DIAG` false. Python-compiled only. No judge check. Local sm_120 cannot run the kernel.

## On okc-h200p (queued 2026-10-27 23:43 UTC, exclusive, behind the decode lane)

Remote md5 matched `d7233cb3dd6757b52feb7f07cb1b0555`. The idle-hold file was removed at 23:46 UTC. Do not touch `NO_IDLE_SHUTDOWN` again. Before every later sync or queue, run `bash h200/devbox_ensure.sh` (exit 0 ready, exit 3 daily cap: stop and tell the orchestrator). The box powers off after 20 idle minutes, so the next batch has to be queued before this one drains.

| id | state | result |
|---|---|---|
| `0024-moe-hard-soak` | done rc 0, 2m51s | 4000 reps. Same small-build mismatches. Counters clean. Guards pass. `prepare_s=164.885` cold |
| `0025-moe-hard-mag` | done rc 0, 3s | max rel L2 5.71e-5. No new class. bs16 elementwise peak 2.16e-3 |
| `0026-moe-hard-memcheck` | done rc 0, 17s | ERROR SUMMARY 0. `fallback_ms=none` |
| `0027-moe-hard-synccheck` | failed rc 1, 8s | 11744 divergent-barrier errors, then 719. Cooperative launch did not clear it |

Details are in `NOTES.md`. `fallback_ms=none`. Rel L2 between replays stayed ≤ 5.71e-5. Scored guards passed.

## hard2 (K1), queued 2026-10-28 00:00 UTC

`cand_vj_hard2.py` md5 `4fdf3674fbad4ac4ddcbd160d08cc110`. K1 from Opus `problems/decode_layer/rebase/make_h1.py`: `WS_JOIN` is `barrier.sync 2, NTL`. Extension name is `v216xk1` so the old cache is not reused. `CTA_SYNC`, barrier 7 (`bar.sync` + `bar.arrive`), and the 128-wide warpgroup barriers stay aligned: each arrival is one program counter.

| id | what |
|---|---|
| `0048-moe-h2-sync` | synccheck, 2 reps, shapes 1/8/16/32/128/256. Expect 0 divergent-barrier errors |
| `0049-moe-h2-soak` | plain soak, 40 reps, scored shapes |

`0048` synccheck done rc 0 in 2m52s, ERROR SUMMARY 0, `fallback_ms=none`, cold `prepare_s=168.635`. Every scored shape `ref_ok=True`. `0049` short soak done rc 0: same block-0 mismatches on bs 1/8/16, none on bs 32/128/256, counters clean, cached `prepare_s=0.930`.

Exact-file check `37b6ba05f30f4ce0` of `cand_vj_hard2.py` finished 2026-10-28 00:19 UTC: pass 2.2984× [2.264, 2.333], prepare_s 164.155. The scheduled check of `cand_vj_hard.py` was killed before it submitted. The file is frozen.

## Next

1. Orchestrator runs one efficiency review and two correctness reviews of `cand_vj_hard2.py`. This lane does not submit.
2. Extras stay unmeasured. Adopt r19 mkw or r20 wsk only with an in-prepare paired ratio ≤ 0.97. vjeux already won bs256 on the H200 pair. Do not share scratch with those kernels.
3. Attention hardening is the next problem in this lane (`problems/attention_decode/rebase/`). MoE post-midnight checks used: 1 of 6.

## Open risks

- Official score is 1.29% below the base reproduction. That is inside the 2% band. Per-shape medians moved by more than that at bs 1 (+5.7%) and bs 16 (+4.8%), and the other way at bs 8 (−3.2%) and bs 32 (−2.6%). One check cannot separate those from noise. Do not drop the fence or K1 to chase them.
- Cold prepare on the judge was 164.2 s. The guard list fits.
- Small-M outputs are not bitwise stable (rel L2 ≤ 5.71e-5, block 0, bs 1/8/16). Same class as the unmodified kernel. Documented, not rewritten.
- Synccheck `0027` is the rejected `cand_vj_hard.py`. `0048` on hard2 is ERROR SUMMARY 0.

## Checks used

| when | id | file | result |
|---|---|---|---|
| 2026-10-27 23:13 UTC | `8d31dd9e37164978` | `cand_vj_base.py` | 2.3283× pass, prepare 165.658 s |
| 2026-10-28 00:09 UTC | `37b6ba05f30f4ce0` | `cand_vj_hard2.py` | 2.2984× [2.264, 2.333] pass, prepare 164.155 s. NEUTRAL vs 2.3283× |

Pre-midnight MoE checks left: 0. Post-midnight used: 1 of 6, through 2026-10-29 00:00 UTC.
