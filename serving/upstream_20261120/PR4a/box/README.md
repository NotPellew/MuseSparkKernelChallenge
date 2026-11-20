# PR 4a on the one-GPU H200 dev VM

T3 runs these commands from OURS after the independent harness review and
Yannic's GO for the exact seal. Keep the keeper disabled and HOLD_START armed
until the launcher releases this batch. Use a fresh shell with `REVIEWED_SEAL`
set to the reviewed MD5 of `SEALED.md5`.

```bash
set -euo pipefail
box=serving/upstream_20261120/PR4a/box
seal=$(md5sum "$box/SEALED.md5" | cut -d' ' -f1)
[[ "$seal" == "${REVIEWED_SEAL:?set the independently reviewed seal}" ]]
queue=h200/next_window/queue.txt
grep -Fxq -- "$(cat "$box/queue.txt")" "$queue" || cat "$box/queue.txt" >> "$queue"
python3 -B "$box/release.py" --check "$seal"
python3 -B "$box/release.py" --release "$seal"
```

The check runs `host_entry.sh "$seal" --check` and the production
`h200/release_batch.sh "$box/request.spec" --check`. The release command
rechecks the exact held row, one-hour start spacing, fresh results paths and
STOPPED state. It selects the unique eu-north1 H200 SXM spot quote from
Nebius and requires a finite USD/GPU-hour price strictly under $3. It
records only the selected quote and its UTC time, arms the independent stop
timer and reads back its target before running production release. The
request spec requires those receipts before lifting HOLD_START. After
release it sends one detached host invocation over `ssh okc-h200p` with
`bash "$box/host_entry.sh" "$seal" "$deadline"`. The exclusive queue guard
holds the lane until the host publishes its result. It gives host entry
three minutes to join. Do not repeat an uncertain launch. Review the
watcher and STOPPED receipt on every exit. A stop request without confirmed
STOPPED requires T3 follow-through using the provider console.

## Budget and fuse

T0 is the recorded UTC epoch immediately before the fuse arm and release,
after the fresh quote. The launcher refuses a quote older than 20 seconds
at release and records the concrete UTC times and epochs in
`h200/results/pr4a_ops_<UTC>/deadlines.json`. These limits are configured
caps. The setup and measurement runtimes on this release are unmeasured.

| Window from T0 | Allocation |
| --- | --- |
| 0–18 min | Provider start, boot, dev-worker sync, handoff, image and tools check, offline wheel install and source unpack. Setup must finish by `T0 + 1080` s. |
| Up to 94 min | Packet execution, including registered tests, G parity and soak, warm-ups, clean graph timing, separate Nsight passes and scoring. TERM and its kill grace fit in the 94 min. The absolute work end is `T0 + 6720` s. |
| 112–116 min | Container removal, final checkpoint, watcher fetch and normal stop. Guard expires at `T0 + 6900` s. |
| 116–120 min | Independent stop fuse at `T0 + 6960` s. The local user-systemd service has at most 180 s for stop and readback, leaving roughly one minute of margin to the hard deadline `T0 + 7200` s. |

The wrapper contains the original sealed `run.sh --execute` body and
reduces its original 105-minute allowance for boot, setup and teardown.
The timer runs independently of SSH, the launcher and the batch watcher.
Keep the T3 workstation and its user-systemd manager awake. The timer
re-arms HOLD_START and requests provider stop. The launcher disarms
the timer after confirmed STOPPED. Record Start request through provider
Stop completion and through the independent STOPPED readback.


The independent review estimated the first body at 45–70 minutes. The
phase estimates below are **CLAIMED** planning ranges for fix round 1.
They account for the explicit clock observation windows and added case.
The new release has no H200 runtime measurement.

| Measurement phase | Estimate | Work |
| --- | ---: | --- |
| Source and device checks | 0–2 min | Archive extraction and pinned environment and GPU checks |
| Registered tests | 8–13 min | Three WGS format builds, FP64 oracles, CUDA graph and mutation checks |
| G parity and replay soak | 10–16 min | Three original G builds, full-bank comparisons and queued replays |
| Backend warm-up | 15–23 min | Remaining JIT and NVRTC builds, plus sampled output agreement |
| Clean timing | 8–11 min | Sixteen processes, graph timing, shape-local clock observations and provisional scoring |
| Nsight and final score | 5–9 min | Four profile arms, trace export, path counts and final scoring |

Combined estimate **46–74 minutes** of the measurement window. The
`phases.tsv` timestamps will give observed phase durations.

## Environment and staging

**MEASURED in earlier runs.** Batch B used a single H200 and the cached
`lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f`
judge image for actual H200 compilation, execution and Nsight profile
and SQLite export. Its startup log shows `okc_dev` using
`lmsysorg/sglang:dev-muse-spark-open` and host `sudo -n docker`. The
same digest's local rehearsal records CPython 3.12.14 and Torch
2.14.1+cu130. The host can mount its Nsight Systems installation from
`/opt/nvidia/nsight-systems` as a fallback. The exact VM cache state and
effective tool versions for PR 4a will be checked at launch.
[B run report](../../../m0e_v2i_20261118/B/box/RUN_REPORT.md) ·
[B host commands](../../../m0e_v2i_20261118/B/box/host.sh) ·
[B VM bring-up log](../../../../h200/results/up_logs/up_20261118T014309Z.log) ·
[Image Python receipt](../../../m0e_v2i_20261118/D/evidence/d_final/python_env.txt) ·
[Host Nsight mount](../../../../h200/remote_dev.sh)

The release uses the cached image by digest with `--pull=never`. The
disposable container checks Python, Torch, nvcc, Nsight Systems and NVRTC,
then installs TVM FFI 0.1.11, sglang-kernel 0.4.11, Humming 0.1.18 and
pytest 9.2.0 with the supporting pinned wheels in `requirements.txt`.
It keeps image-provided Torch and CUDA. Wheels and the compact SGLang
Git object pack are staged before release. The pack preserves the
unpublished WGS commit and the exact base and Humming objects used by
the sealed packet. The VM needs no SGLang clone, GitHub fetch, wheel
download or model weights. The benchmark container has networking
disabled.

The supplied `stage/`, `SEALED.md5` and `queue.txt` are ready for
review. To regenerate a missing staging directory before review, use the
managed CPU lane and then reseal. Stage files are release payloads and
are ignored by Git.

```bash
box=serving/upstream_20261120/PR4a/box
job=$(/home/yannic/.local/bin/dev-job new pr4a-box-stage)
rc=0
/home/yannic/.local/bin/dev-job run --job "$job" -- \
  taskset -c 6,7,14,15 nice -n 19 ionice -c 3 bash "$box/stage.sh" || rc=$?
/home/yannic/.local/bin/dev-job finish "$job"
[[ "$rc" == 0 ]] && bash "$box/make_seal.sh"
```

## Evidence and failure handling

- **Normal completion.** The fresh result directories are
  `h200/results/pr4a_20261120_r1_{batch,gate,measure}`. The watcher pulls
  the gate and measurement files before stopping. The score requires
  the same pinned path, parity, replay, timing and trace gates as the
  [measurement pre-registration](../h200/PREREG.md). Read
  `packet/timing.json`, `packet/profile_phase_us.json`, the raw Nsight
  reports and SQLite traces, clock CSVs, and the per-operation timing
  CSV and lane diagrams.
- **Guest power-off.** The host writes raw output to the VM disk under
  `h200/results/pr4a_20261120_r1_work/packet`. It atomically copies each
  top-level evidence file into the measurement directory about every
  ten seconds, excluding source and cache trees. The T3 launcher
  also copies evidence off the VM throughout the run into the
  separate `pr4a_ops_<UTC>/checkpoints/` tree. Completed off-VM copies
  survive loss of SSH. A final file can be missing or partial, and
  recovery of VM-only files depends on the disk surviving. Preserve
  the latest snapshots and record the loss as an incomplete run.
  The two C power-offs have an unknown cause.
  [C stage history](../../../m0e_v2i_20261118/C/STAGES.log) ·
  [VM history](../../../../h200/results/vmctl.log)
- **Clocks.** The bring-up uses `CLOCK_GROUPS=()` and the packet leaves
  clocks unlocked. P4 flags, clock changes and insufficient clean timing
  samples are recorded by shape. Only an affected shape loses its speed
  claim. A complete run needs at least one clean, repeatable shape and
  passing tests, parity and path gates.
- **Body timeout.** Arm files are published atomically as each case
  finishes. The phase ledger, the final files of completed phases and
  any surviving partial traces are included in the periodic and final
  checkpoints. Clean timing writes `timing-clean.json` before Nsight even
  if profiling later times out. Its comparisons have no speed verdict
  until final scoring. The timeout still exits INVALID. A provider
  power-off can prevent the final checkpoint.
- **Setup failure.** An uncached image, missing tool, incompatible
  wheel, seal mismatch or setup timeout fails closed. Preserve
  `host.log`, `image.txt`, `host-gpu.csv`, `setup.log` and `setup.rc`
  when present, plus the queue and operator receipts. A refused
  handoff may have only queue and operator logs. Stop this attempt
  within the existing deadline.

## Local verification

Run `python3 -B "$box/local_checks.py"` from OURS. The fixture uses a
private queue copy, an unpacked source capsule and stub commands for
Docker and nvidia-smi. It exercises the actual host and queue guard.
See [local_checks.log](local_checks.log) for exit codes, including the
synthetic clock exclusions and the simulated body-timeout checkpoint. On this
release, GPU execution, environment load and independent stop-fuse
operation still require the managed H200 run.
