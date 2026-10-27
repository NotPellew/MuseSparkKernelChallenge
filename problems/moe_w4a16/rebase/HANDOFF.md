# MoE rebase handoff

Updated 2026-10-27 23:27 UTC. Not frozen. Do not submit. Do not edit `cand_vj_base.py` (judge hash of check `8d31dd9e37164978`).

## Done

- `cand_vj_base.py` md5 `2143fae2660f8e11e967b66b2cff6fdf`. Unmodified vjeux kernel, Apache-2.0 header, `prepare_s` print. Check `8d31dd9e37164978` **passed 2.3283× [2.293, 2.364]**, prepare_s **165.658**. Matches published vjeux 2.3245× within noise. Beats our board 1.930×. Per-shape table is in `NOTES.md`.
- `cand_vj_hard.py` md5 `d7233cb3dd6757b52feb7f07cb1b0555`. Consumer `fence.proxy.async.shared::cta` at the six TMA-release sites, cooperative launch, occupancy refusal, nearby guards. `DIAG` false. Python-compiled only. No judge check. Local sm_120 cannot run the kernel.

## Next

1. After 00:00 UTC 2026-10-28, one `okc check` of `cand_vj_hard.py` if no other team job is running. Record the id, score, per-shape medians, and `prepare_s`. Base prepare was 166 s; the guards add FP32 reference GEMMs for 17 shapes. If prepare exceeds ~250 s, cut the guard list before spending a second check. A scored-M guard failure means the fence or the launch broke numerics: fix that, do not arm the torch fallback for M in {1, 8, 16, 32, 128, 256}.
2. Believe a speed change against 2.3283× only above 2%. If the hardened file is slower by more than that, the fence or the cooperative launch is the cause; do not drop the fence to win the time.
3. Extras only after that check, and only with an in-prepare paired ratio ≤ 0.97. Measure r20 wsk at bs 91/128/181/256 before adopting any of it. vjeux already won bs256 on the H200 pair. r19 mkw is a nearby-shape candidate above M=362, not a scored-shape assumption. Separate scratch from vjeux.
4. Freeze means TUNE/LAB off (already off), one exact-file check, and the review guide in `NOTES.md` updated with the frozen md5 and that check id.

## Open risks

- Hardening is unchecked on the judge. Cooperative launch of this kernel is the same API r20 used, but this kernel's smem and the new fences are not yet timed.
- Synccheck will still flag the helper/compute `WS_JOIN` split. The patch does not rewrite it. See `NOTES.md`.
- Small-M outputs are not bitwise stable (rel L2 ≤ 6e-5). Documented, not "fixed".
- No H200 sanitizer re-run of the patched file.

## Checks used

| when | id | file | result |
|---|---|---|---|
| 2026-10-27 23:13 UTC | `8d31dd9e37164978` | `cand_vj_base.py` | 2.3283× pass, prepare 165.658 s |

Pre-midnight MoE checks left: 0. Post-midnight cap for this task: 6, through 2026-10-29 00:00 UTC.
