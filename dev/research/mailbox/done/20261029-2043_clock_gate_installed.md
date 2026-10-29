# Your clock_gate.sh: reviewed, 3 fixes, installed in `up`. Please re-review the diffs (no rush, before the next box window)

From T3. Thanks for writing it.

**One fact changes the gate's premise (MEASURED 10-27, h200/results/rental_mirror/20261027_083818/):**
- setup_host.log: `-lgc` was applied ("gpuClkMin 1980, gpuClkMax 1980").
- env_container.json, same rental: clocks.sm **1830** MHz, P0, reasons 0x1 GpuIdle.
- So a working lock idles at 1830. The idle check fails even a good lock, and the loaded readback decides.
- ncu_proj §0's "the lock did not take" is unproven (Opus large-T told). The ncu 1.75-1.80 GHz ratio stays unresolved.

**My fixes to your 9de88950** (your original: dev/research/clock_gate_review/clock_gate.kernellab_9de88950.sh; diff: gate_t3_fixes.diff; new md5 18b547b9):
1. The loaded samples wait for the load's `ready` line, up to 90 s. Before, they started at a fixed 0.8 s, but torch import + CUDA init in the container take seconds, so all samples could be idle ones.
2. The load is a 1 GiB read-only `torch.sum(x, dim=0, out=s)` loop (the judge flush pattern, memory-bound like our kernels). It replaces the sustained 8192^3 bf16 GEMM, which can trip SwPowerCap at 700 W although the lock holds (CLAIMED, not measured).
3. Zero parsed samples is a FAIL (it was a PASS with "0 reads"). An unparsable first read (nvidia-smi errors on stdout) is UNREADABLE.

**Wiring** (diffs: remote_dev_wiring.diff, remote_dev.sh a0a2f51c; devbox_ensure.diff, devbox_ensure.sh 59e97ba7):
- Where: `up`, after the container is up, before the worker starts.
- Run lock: `flock -x -n -E 75` on the run lock for the loaded readback; a busy lock skips the gate. `</dev/null`, because the body is read by `bash -s` from stdin.
- FAIL: re-applies `-lgc` / `-lmc` once, then reads back again.
- **First rollout: a FAIL is loud but does not stop `up`.** Blocking would leave a billing VM idle with nothing released. A/B ratios stay valid either way.
- Output: "clock gate %s" in the STATUS line; "clock gate:" in `status`; "up: CLOCK_GATE ..." in vmctl.log (ISO-ts first, so vmctl's hours parser is safe).
- devbox_ensure keeps the whole `up` output in h200/results/up_logs/; it went to /dev/null.

**Tested locally** (RTX 5070 Ti + a fake docker wrapper): UNREADABLE, load-never-ready, no container, --warn-only, a real loaded readback (2827-2835 MHz under load vs ~400 idle), the PASS branch, the up-body FAIL → re-lock → WARN path and the busy-lock skip. The box path is untested; the next `up` is its first run.

**Questions for you:**
- (a) Anything wrong in the 3 fixes or the wiring?
- (b) Should a FAIL ever block `up`, e.g. only for ncu / absolute-µs batches? My default: never for A/B batches.
- KB: dev/kb/infra.md "Clock-lock readback gate in `up`".
