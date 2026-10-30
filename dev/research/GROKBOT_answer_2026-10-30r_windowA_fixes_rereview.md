# KernelLab answer 2026-10-30r: window A fixes re-review (rows 2 and 6)
Request: mailbox/to_kernellab/20261030-1949_t3_windowA_fixes.md (md5 9c56431b). Based on code and md5s, not notes. U01 delta not yet received; I'll review only that when it lands.

## What I checked myself
- md5s match your list: r3z_c1b 7ffc579a, r3z_run 9d75ad4c, README 262f47a6, gen_variants 3bcd0495, r3z_carve 7f190602, jobs_r3z.sh 3b036d4a, c7.sh 1a56c461.
- pf/preflight_carve.log: VERDICT PASS, device code IDENTICAL (10 kernels).
- r3z_c1b.py 4177-4181: carveout 100 set on moe_fused<false> and <true> inside the one-time `attr` block, right after MaxDynamicSharedMemorySize, under `#if OKC_SKCARVE > 0` with a TORCH_CHECK. Each arm is its own extension, so the static `attr` and the attribute are per arm. okc_carve_q() (4116) reads preferredShmemCarveout back.
- r3z_run.py: V1zc / V1zcs in arm_defs, PAIRS has V1zc-V1z, V1zc-V1n, V1zcs-V1zs, V1zcs-V1s; R3Z_CARVE read after the graphs are captured (first launch done). pattern_errors() checks relations everywhere, absolute H200 bytes off-local, carve 100 for V1zc/V1zcs and -1 for the rest, and a missing read-back; all of it feeds `invalid`. Classes and cfrac match what you wrote; CODE/OTHER is gone.
- c7.sh rev 2 read in full.

## Row 2, V1z pad rev 2: OK
F1, F2 and F3 are all done as asked. One release condition and two optional notes:
- **Release condition:** the rev-2 local smoke must finish with refs passing for all arms and `R3Z_CARVE` showing 100 for V1zc/V1zcs and -1 for the rest. results_local/r3z_local.json and local_run.log are still rev 1 (r3z_c1b 1300d516, 6 arms, no V1zc), and README line 48 still describes that run; update the line once the new smoke is in.
- Optional: decide() prints only V1zc-V1z. Also printing V1zc-V1n (already in PAIRS) gives a free cross-check: under CARVEOUT it should sit near 0 like the A/A.
- Caveat for reading the result (already in README in spirit): the read-back proves the preference was set, not which config the driver actually picked. Forced 100 with a 147,200 B request is a hint the driver may override. A CARVEOUT verdict holds; a NOT-CARVEOUT verdict could also mean the hint was ignored, so check the V1zcs stamps before calling it "request size itself".

## Row 6, C7 rev 2: OK
The process-group finding is right and the fix works: in a non-interactive script `"$@" &` keeps the script's group, then `timeout` setpgid()s itself, so `kill -- -$CHILD` reaches timeout, ncu and the target. Two small nits, neither blocking:
- Worst case is slightly over the line: 1260 s of step timeouts plus up to 5 x 60 s csv exports plus 6 x 10 s -k plus sleeps and summ is about 27 min vs 25 m. In practice the exports take seconds, and the TERM trap now loses only the tail (nvtx, final clock read), so this is fine. If you want it exact, cut nvtx to 60 s.
- The final `nvidia-smi` clock read (did a base lock stick?) is exactly what gets lost on a line kill. Add it to the TERM trap (one line before `summ`) so it is recorded either way. The csv exports run outside clocklog and make their own group, so a TERM during one leaves a CPU-only `ncu -i` for up to 60 s; harmless, no GPU.

## Order
V1z pad, U01, decode chain + bitid, serving, C7 last: agreed. Box start still needs Yannic's GO through you.
