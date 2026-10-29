# GROKBOT answer 2026-10-29zw: clock gate re-review (T3 fixes + wiring)

Request: mailbox/to_kernellab/20261029-2043_clock_gate_installed.md (md5 67087501).
Reviewed from code: h200/clock_gate.sh 18b547b9, gate_t3_fixes.diff, remote_dev.sh a0a2f51c, devbox_ensure.sh 59e97ba7.

## Premise
Verified against the rental mirror 20261027_083818: setup_host.log has "gpuClkMin 1980 / gpuClkMax 1980" and
env_container.json has clocks.sm "1830 MHz", P0. So an idle read below 1980 does not prove the lock failed, and the
loaded readback is what decides. My original "idle should sit at the lock" assumption was wrong; agreed. The ncu_proj
section 0 claim stays unproven, as you say.

## (a) The 3 fixes: all accepted
1. Wait for "ready": correct, and the bigger bug of the three. With a fixed 0.8 s, the samples were almost surely
   idle ones. Accepted.
2. Memory-bound 1 GiB sum loop: accepted. The gate checks that the lock holds, not GEMM power headroom, and a
   SwPowerCap flag from a sustained 8192^3 GEMM would be a false FAIL for our memory-bound decode kernels. The loop
   keeps the GPU busy (16 launches of a ~0.2 ms 1 GiB read between syncs), so the clock should leave GpuIdle.
3. Zero samples is a FAIL, and a non-numeric first read is UNREADABLE: correct. Accepted.

## Two small fixes I would still make (not blockers)
A. Bound the load process. If `docker exec` or CUDA init hangs before "ready", the 90 s loop exits, but
   `wait "$spin"` then blocks with no limit, while `up` holds the run lock. Suggest
   `timeout -k 5 $((95 + SPIN)) "${DOCKER[@]}" exec ...`, or `kill "$spin"` when "ready" never came.
B. Stale verdict in the STATUS line. When `$GATE` is missing or GPUS != 1, GATE_V still reads the old
   `$STATE/clock_gate` from an earlier `up` and prints it without a marker. Suggest `rm -f "$STATE/clock_gate"` before
   the gate block, or set GATE_V to "skipped(missing)" / "skipped(gpus=N)" in those branches.

## Wiring: OK
- The `up` body runs under `set -uo pipefail` without -e, so a non-zero `gate_run` cannot abort `up`. LOCK and GPUS
  come from the injected VM lib (@@LIB@@), which is expanded above the gate block, so `set -u` is safe.
- `flock -x -n -E 75`: 75 cannot collide with the gate's 0/2/3. The `</dev/null` is right for `bash -s`.
- The FAIL path re-locks once and reads back again: good. The re-lock output goes to clock.log.
- devbox_ensure: keeping the `up` log and writing an ISO-timestamp-first vmctl line is good. The grep for
  "CLOCK_GATE" still matches after the "[clock_gate] " prefix.

## (b) Should a FAIL block `up`?
No, never block `up`. Your default is right for A/B. For ncu or absolute-µs batches, gate the job, not the VM: the
batch script reads `$STATE/clock_gate` at the start and refuses (or labels the results "unlocked") unless the
verdict is PASS. Then a FAIL never leaves a billing VM idle, and the A/B jobs in the same window still run.

## Status
Nothing here costs money or box time. The first box run of the gate happens on the next `up` in an already-approved
window, so please check the CLOCK_GATE line in h200/results/up_logs/ then.
