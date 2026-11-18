# Harness review: E/box6, seal ae2caa2def5f7db4b94764948c910968 (Opus 5.5, 2026-11-18T15:24Z)

**Verdict: CLEAR TO START.** No finding in the sealed bytes meets the blocking rule (a)–(d). The start is subject to four operator conditions, C1–C4 below. They need no byte change and no new seal. Separately, **25 minutes of body time is probably not enough** (see "Body time"). An overrun gives INVALID, not a misleading verdict, but it spends about $9–10 for nothing. T3/Yannic should weigh that before releasing.

## Verified (MEASURED, this review)

- `md5sum SEALED.md5` = `ae2caa2def5f7db4b94764948c910968`. `md5sum -c SEALED.md5`: all 44 listed files OK, including B `8f97133774f5acf97cd6e2a034392291` and E `01647ff42c954b2d7920e55e8841f314`.
- `bash run.sh ae2caa2d… --check` (local, seal check only): `M0E6 VERDICT SEAL_OK`. selftest/smoke/check_image were not re-run (they are not light). I rely on LOCAL_CHECKS.md for those.
- Results directories: `h200/results/m0ee6_20261118_measure` does not exist. `/mnt/muse6` and `/mnt/results` do not exist on this PC, and the real ones are on the not-yet-created data disk / CPU machine. Every output path is created fail-closed by `mkdir --` (run.sh `$out`, offline.sh analysis dir, operator.sh `CONTROL_DIR`), and the start ledger uses `set -C`. So reusing a directory aborts before any work.
- bash runs the EXIT trap on SIGHUP (tested here; rc 129). So losing the operator session runs `stop_now`, and the systemd fuse is the backstop.
- The Nebius CLI (user profile, this PC) gives identical `profile list` output with and without `$HOME`. A systemd system unit without `User=` gets no `$HOME` (systemd 259 man page), but the CLI evidently does not need it. Not verified for root on the controller (see N3).
- The CLI has `billing pricing-policy` (`--pricing-max-price-v1-max-price`, `--compute-instance-spec-v1-platform`), `billing v1alpha1 calculator` and `instance create --spot-pricing-policy-id` (mutually exclusive with `--follows-spot-price`). Help text only; no API call.

## (a) False verdict: no blocker

- **Like for like.** All three arms run in one image, with the same `launch.json`, the same prompt bytes (sha-pinned), the same nsys flags and the same clock lock. The source manifest is checked against `installed.json` per arm. The same AST instrumentation is used for each arm (`instrument.py`). The markers wrap the whole `MuseSpark1xDecoderLayer.forward` body in both arms. The `stream` there is the residual tensor; only its `.device` is used, which is correct.
- **Ranks and layers.** `path_gate` requires TP0..TP7 log lines, and requires B/E to log `5 fast, 0 stock Marlin` plus `[row-shard] … 6 layers, TP8`. E must also log residual boundaries taken at 8704 and 16384, and B must not. `layers.intervals` requires exactly 8 devices × 60 markers, in strict begin/end order per (chunk, layer), with the NVTX chunk tag `E/chunk/{prefix}/{extend}`. `shape_gate` requires the 16384×4 + 8624 schedule, and graph=True for B/E. The scorer requires `cached=0`, the receipt window, the P4 clock and busy gates on all 8 GPUs, and the report sha.
- **Partial data cannot score.** `evaluate()` iterates over all six ORDER entries and requires every arm.json, every trace, and `stop.json` STOPPED ≤ D. Any gap raises, and no `decision.json` is written.
- **Work outside the envelope (checked in the E patch).** Per layer, B gathers at layer end (unpool gather) and E gathers at layer start (attention-input gather). Each has one gather per layer, so the per-layer envelope is symmetric. Outside the 30 envelopes, E adds a row shard before layer 0 (local slice) and one final all-gather after `self.norm`, and B does the final norm on full rows. These are once-per-model costs, correctly outside a per-layer statistic, but they are not in B/E. N5 covers how to read this.

## (b) Cost cap: no byte blocker

- **Epochs.** `window.epochs`: D = R + min(2100, floor(4500/P)), body D−600, fuse D−300. At P = 2.140: R+1500 / R+1800 / R+2100. The upper bound is 8 × 2.14 × 2100/3600 = $9.9867, at most 35 node-minutes. For any P < 3 the bound is ≤ $10.00. The guest re-derives the epochs from the same receipt (`window()`), and `timeout` kills host.sh at body end + 50 s.
- **Bid and price.** The receipt requires 0 < quote ≤ P < 3, and the quote must be ≤ 60 s older than R. A price above the bid fails before the start; only a harmless fuse unit is left behind. A spot price that rises above P during the run triggers preemption → STOP (`on_preemption=STOP`, `recovery_policy=FAIL`). So the bound uses P, not the quote. If the calculator unit were wrong, the result either fails closed (too high) or is still capped by the policy maximum (too low).
- **Single start.** The ledger `set -C` file is written before the EXIT trap and the start. `--retries 1`. No code path calls start again.
- **After the run: NOT covered by the packet → C3.** Boot and data disks are attached as *existing* disks, so deleting the instance does not delete them. The packet has no delete step or deadline for the boot disk, the data disk, the pricing policy, or the CPU staging VM. The NIC has no public IP (`ip_address:{}`), so there is no IP charge. The team's own figure for a 500 GiB disk is about $0.58/day (CLAIMED, `h200/RUNBOOK.md:30`).

## (c) Node left running: no byte blocker

- The independent fuse is a root system timer on the controller, `Persistent=yes`. It is read back (next fire epoch = fuse, and ExecStart carries the immutable VM ID and deadline) **before** the start. `provider-stop.sh` loops until it reads STOPPED, and is independent of guest, SSH and operator session.
- On the normal path, `stop_now` runs on any exit, including SSH failure, `grep` failure and INT/TERM/HUP. MEASURED reference: stopping the one-GPU VM took 42 s (`B/box/RUN_REPORT.md:7`), well within the 300 s between fuse and D.

## (d) Secrets: no finding

Provider replies pass only through `provider_fields.py`, which prints selected IDs, state, price and address. The guest gets no provider identity. `hf_hub_download(token=False)`. The receipts hold no credentials.

## Operator conditions (procedure only, no byte change)

- **C1. The prerequisites must exist, and the operator must not improvise around them.** The README needs an always-on, **non-preemptible** Nebius CPU controller on the guest's private network, a CPU staging VM, and pre-staged boot and data disks. OPS_PREP (14:57Z) recorded only the old VM in inventory and a **non-GPU vCPU quota limit of 0**, so these may be impossible as written. A controller on this PC cannot reach the private-only IP. Its SSH loop would then spin until R+1500 and burn about $8.5 for nothing (bounded, but wasted). Any change of controller location, NIC or staging method is a new procedure and needs a new review.
- **C2. Exercise the fuse in its real context before the start.** Run `provider-stop.sh <VM_ID> <far-future> <cli>` once through `systemd-run --wait` as root on the controller, against the already-STOPPED instance, and require exit 0 with `STOPPED` in the journal. This proves the unit environment (no `$HOME`, root profile) authenticates. The README's interactive check does not prove that.
- **C3. Cleanup with a deadline.** After STOPPED and the copy of the raw results: delete the instance, the boot disk and the pricing policy, and delete or snapshot the data disk. Record each ID as absent through a successful list/get. Write the deadline into the run receipt (suggested: within 24 h).
- **C4. Delete only after D, or disarm first.** If the VM is deleted before R+1800, the fuse fires later and `provider-stop.sh` loops forever on UNKNOWN. That costs nothing but spams the API. Either delete after D, or `systemctl disable --now muse-six-stop-R.timer` after the confirmed STOPPED.

## Body time: is 25 min realistic?

**Not as the expected case.** The 1,500 s body is counted from R and has to hold all of these:

| Step | Estimate | Basis |
|---|---|---|
| Start op + boot + SSH + mount (8-GPU node, 1.6 TB RAM) | 2–4 min | MEASURED 54 s start op on 1 GPU (`B/box/RUN_REPORT.md:7`); 8-GPU boot CLAIMED |
| `stage_weights --verify`: serial single-thread SHA-256 of 72.1 GB from network SSD | 1.5–5 min | CLAIMED (SHA-NI about 1.5–2 GB/s; disk throughput unknown) |
| 6 TP8 server launches (NCCL init, load, prefill graph capture 256/8704/16384 + decode graphs) | 1.5–2.5 min each, ×1.3–2 under nsys for 3 of them | CLAIMED |
| Cold JIT/extension builds: stock Marlin; B's WGS extension at `MAX_JOBS=4`; E's private JIT cache rebuilt | 2–4 min per arm | MEASURED: stock Marlin cold first call 214.9 s (`dev/kb/serving.md:224`) |
| 3 nsys finalizations (9 processes, node-level graph trace) + 6 teardowns (≤45 s each) | 2–5 min | CLAIMED |

Best case is about 18 min; the expected case is 28–40 min. **If it overruns:** the guest `timeout` ends host.sh, run.sh prints `M0E6 VERDICT INVALID`, the controller stops the node, and the scorer cannot write `decision.json`, since it needs all six entries and every marker. **The result is INVALID, not misleading.** The order stock → B → E means the cut most likely lands in warm-E or trace-E, so the decisive arm is lost. If only the E replay is short of time, it records `SKIPPED_BUDGET`; that is a declared disposition, and the B/E layer verdict stays valid.

Recommended for a v2 (new seal; non-blocking here):
- Drop the three warm-* launches. Each trace launch already sends its own warm request (seed 5300) before `E_CAPTURE`, which also fills the compile caches.
- Pre-build the WGS extension and JIT caches on the staging disk.
- Raise `MAX_JOBS` (the node has 128 vCPUs).
- Hash in parallel, or check only `stage.json` plus sizes on the guest.
- Run B and E first and stock last.
- Add a guest-readiness cap of about R+600 s.

## Non-blocking notes

- **N1.** One capture per arm, no A/A. The 3 % screen is inside plausible single-capture noise. PREREG already marks it descriptive with no stage verdict; keep it that way in the report.
- **N2.** SM clock locked ≤ 1320 MHz. This stretches compute-bound time (GEMM, attention) in both arms but not E's memory-bound norm savings. B/E is therefore diluted toward 1, which is conservative for `E_FASTER` and slightly anti-conservative for `B_FASTER`. Valid at that clock only.
- **N3.** The fuse journals "DEADLINE EXCEEDED" but alerts no one. The operator must watch the stop readback, as the README says.
- **N4.** `operator.sh` should run under tmux or `systemd-run --scope`, so that losing the session does not cut the guest run short. Cost is still bounded either way.
- **N5.** Report E's final gather and B's full-row final norm (outside the envelopes) next to B/E, using the phase/TTFT readout. They are once-per-model costs, but they belong in a TTFT story.
- **N6.** `stop.json` records the controller's read time, not provider billing. Record the billed node-seconds from provider usage, as the README says.

CLEAR TO START
