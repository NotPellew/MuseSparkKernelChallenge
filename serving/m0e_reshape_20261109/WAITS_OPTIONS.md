# Unbounded kernel waits after startup: options (not implemented)

Written 2026-11-08, `date -u` 23:55 UTC, by the implementation sub-agent (Opus 5.5) for T3. Source: Opus final review
note N3 (`serving/m0e_final_20261108/REVIEW_final_opus.md`). Any timeout or watchdog inside the kernel changes the
device code, so nothing here is applied. `P':n` is a line of the reshaped `patch.diff`. MEASURED = read in source or a
record; CLAIMED = inferred.

## Inventory (MEASURED, reshaped source)

Every wait below spins with no bound. None can return early or report a timeout.

| # | wait | where | waits for |
|---|---|---|---|
| 1 | `mbar_wait` (`mbarrier.try_wait.parity` loop) | definition P':985-989. Weights producer, slot empty / slot n−2 full: P':1473, 1475. x producer, x slot empty: P':1512. Consumers, weights / x full: P':1741, 1743 | TMA bytes landing; the consumer warps' empty arrivals |
| 2 | global flag spin with `__nanosleep(32)` | x producer, phase-A rows gathered (`xready`): P':1517. Phase-A units done (`doneAs`): P':1520. Phase-B designated finisher, split-unit share count: P':1657 | other CTAs of the same launch |
| 3 | global flag spin without sleep | final pass, per-expert completion counters: P':1105 | all phase-B units of the token's local experts, any CTA |
| 4 | named barriers `bar.sync` / `bar.arrive` | 1 (consumers), 2 (all), 3..6 (warpgroups), 7 (consumers + x producer): P':781-782, 1054, 1492, 1633-1714 | the warps of the same CTA |

Waits 2 and 3 cross CTAs. They are correct only if every CTA of the grid is resident at once. The launcher guarantees
that:
- it uses a cooperative launch: `cudaLaunchAttributeCooperative`, P':1238. A launch that cannot be co-resident fails
  with an error (TORCH_CHECK) instead of running;
- grid = SM count;
- it checks occupancy >= 1 CTA per SM with the actual dynamic shared memory, once: P':1227.

## What already bounds a hang

- **Startup.** `admission.prepare_layer` runs every startup kernel call under a per-layer deadline. A watchdog thread
  exits the process (code 70) if a call is still blocked 300 s after it (`admission.py`, `_hang_exit`). This was
  tested on the box: "hang watchdog exits the process with code 70 — rc 70 in 2.4s",
  `h200/results/m0qual_20261103T142420Z/OPERATOR_REPORT.md:111`.
- **After startup.** SGLang's own scheduler watchdog: `watchdog_timeout` (default 300 s), "If a forward batch takes
  longer than this, the server will crash to prevent hanging" (a55ab7d5
  `python/sglang/srt/arg_groups/fields/device.py:66-69`, armed in `managers/scheduler.py:1428`). A post-startup device
  hang in this kernel therefore becomes a server crash after at most 300 s, the same as for any other hung kernel.
  CLAIMED: not exercised with this kernel.

## Failure modes a bound would cover (CLAIMED)

- **A protocol bug.** A flag or barrier count off by one at some width or routing the tests never ran: the self-test's
  blind spots, `selftest.py` docstring.
- **A lost or never-written flag.** For example, an epilogue that skips its release for an empty job.
- **Scheduling the cooperative launch cannot prevent: none known.** MPS or MIG sharing makes the cooperative launch or
  the occupancy check fail (an error, not a hang). The model's side stream joins before the experts run, and the
  overlap modes that could run two MoE forwards at once are refused at load (`admission._check_serving_mode`).

M0d's soak found no hang: 28,000 queued + 672 synced + 2,000 mixed + 308 prefill replays on one GPU
(`serving/release_m0d_20261104/MANIFEST.md:34`). That soak ran without NCCL or a real server; stage 4 is the first
real-load exposure (Opus N3).

## Options

### (a) Keep the waits unbounded and document them — recommended

- No device change. A hang after startup is caught by SGLang's watchdog (≤ 300 s, then a crash and a dump if the soft
  watchdog is on).
- In the PR, state:
  - the cooperative co-residency contract;
  - the four wait kinds above;
  - that the kernel relies on the server watchdog, as other persistent kernels do (CLAIMED: a common design for
    stream-K and persistent kernels).

### (b) Bounded waits that trap

- **Mechanism.** Each wait reads `%globaltimer` and calls `__trap()` past a bound (for example 1-5 s).
- **Effect.**
  - A hang becomes an immediate CUDA error ("unspecified launch failure", sticky), within µs-s instead of 300 s.
  - The context is lost either way, so the server still crashes. The gain is diagnosability (which wait) and time to
    failure.
- **Cost (CLAIMED).**
  - It changes the SASS of every wait loop. The mbarrier loops (kind 1) sit in the wgmma pipeline under a 96-register
    cap; the source already documents ptxas serializing all wgmma when a pipeline does not fit (warnings C7510 / C7512 /
    C7513), so an extra timer read and compare per poll risks spills or serialization there.
  - It needs a timing A/B, the 2,000-replay soak and a full requalification (stages 1-4).
- **A narrower variant.** Bound only the cross-CTA flag spins (kinds 2 and 3), which are cold paths and already sleep.
  That covers the CTA-to-CTA protocol, where a lost flag would show, and leaves the hot mbarrier loops untouched. Its
  cost would still have to be measured.

### (c) A host-side per-launch watchdog (events, polling)

- It needs host synchronization or a polling thread per launch.
- It breaks CUDA-graph capture and replay (no host sync inside the forward).
- Not viable.

### (d) A device error flag checked by the next call

- Spins would set a flag and continue. That turns a hang into wrong output.
- The flag cannot be read without a host sync, so it is not graph-safe.
- Not viable.

## Recommendation

**(a)** for the scored run and for the PR text. If maintainers ask for a bound, offer (b)'s narrower variant: bounded
cross-CTA flag spins only, a generous bound, `__trap()`. Ship it only after a timing A/B and a soak on the box. It is a
device change and starts the stage sequence again.
