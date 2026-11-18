# box6b pre-start harness check (Opus 5.5, read-only)

**Verdict: BLOCK.** There is one blocking finding, under rule (c). The PC stop fuse is a *transient* systemd user timer. A reboot of this PC between Start and cleanup deletes it, and no other automatic path then stops the 8×H200 node or deletes its disks. A small fix clears it (B1 below). Yannic can also accept this residual risk explicitly for this one seal; with that waiver and the preconditions in §5, the verdict would be CLEAR TO START. I found no blocking issue under (a), (b) or (d).

Reviewed seal: `SEALED.md5` md5 **33d60d5e44e85f005926c307b9ad2096**. Checked 2026-11-18 16:39–16:45 UTC. Scope: README, PREREG, LOCAL_CHECKS, operator.sh, arm-fuse.sh, provider-stop.sh, control_provider.py, provider_fields.py, provision.sh, window.py, run.sh, host.sh, cold.py, stock_budget.py, score.py, layers.py, the gates in arm.py, offline.sh and queue.txt. I did not rerun the fixtures in LOCAL_CHECKS: provider_test.sh creates systemd units and is not light. Every number in LOCAL_CHECKS is CLAIMED.

## 1. Identity checks (MEASURED, this session)

| Check | Result |
|---|---|
| `md5sum SEALED.md5` | `33d60d5e44e85f005926c307b9ad2096` ✔ |
| `md5sum -c SEALED.md5` (75 entries) | all OK ✔ |
| E `patch.diff` | `01647ff42c954b2d7920e55e8841f314` ✔ (sealed and on disk) |
| B `patch.diff` | `8f97133774f5acf97cd6e2a034392291` ✔ (sealed and on disk) |
| Every file under box6b/ is in the manifest | yes; SEALED.md5 itself is the only exception (expected) |
| `bash run.sh 33d60d5e… --check` | `M0E6B VERDICT SEAL_OK` ✔ (only md5 checks, local, light) |
| `h200/results/m0ee6b_20261118_measure` | does not exist ✔ |
| `h200/results/.m0ee6b_start_attempt` | does not exist ✔ |
| `h200/HOLD_START` | present ✔ |
| `h200/results/.last_start_attempt` | mtime 2026-11-18T09:59:28Z, more than 1 h ago ✔ |
| User manager linger | `Linger=yes` ✔ |
| Sleep | `systemd-inhibit` "Stay-awake" (block sleep/idle/lid/power key) and T3's "Agents are working" (block) are active ✔ |
| Auto-reboot | `Unattended-Upgrade::Automatic-Reboot` commented out (default false); no `/var/run/reboot-required` ✔ |
| Old dev-box keeper/keepalive/watchdog timers | disabled and inactive ✔; `okc-devbox-capdrain.timer` is active (see N6) |

## 2. Blocking finding

**B1 (c): the stop fuse does not survive a reboot of this PC.** `arm-fuse.sh` arms the fuse with `systemd-run --user --on-calendar=… Persistent=yes`. That creates a transient unit under `/run/user/1000/systemd/transient/`, which is tmpfs and is lost on reboot; `Persistent=yes` cannot help a unit that no longer exists. If this PC reboots (crash, power blip, a manual or GUI update reboot) after the Start call at R and before `cleanup.json` exists, three things happen:
- the operator shell is gone;
- the fuse timer is gone;
- the guest has no self-stop (OPS_PREP records that none exists).

The node then bills at up to 8 × $2.14 = $17.12/h, and the boot and data disks keep billing, until a person notices. This is exactly the "what if this PC reboots" case in the brief.

A clean shutdown may not save it either. SIGTERM does run operator.sh's trap, which starts the stop service with `--no-block`, but the user manager then stops that service during shutdown, so whether the Stop call goes out is a race.

Fix. It needs a new seal and a narrow re-check of only these bytes:
1. In `arm-fuse.sh`, write the two units as files: `~/.config/systemd/user/$unit.timer` (`OnCalendar=<fuse UTC>`, `AccuracySec=1s`, `Persistent=yes`, `[Install] WantedBy=timers.target`) and `$unit.service` (same ExecStart, `Restart=on-failure`, `RestartSec=2s`; add `StartLimitIntervalSec=0`, see N4). Then run `systemctl --user daemon-reload` and `systemctl --user enable --now $unit.timer`.
2. Read back: `is-enabled` = `enabled`; `FragmentPath` is under `~/.config/systemd/user`, not `/run`; NextElapse is the fuse epoch; the ExecStart matches. Linger=yes starts the user manager at boot without a login. After a reboot, systemd fires an elapsed persistent calendar timer at once: its stamp file is created when the timer is first started.
3. In `close()`, after STOPPED, run `disable --now`, remove both unit files and `daemon-reload` before any delete. Keep the "timer still armed" readback.
4. Rerun the provider_test.sh dry-run rehearsal on the new bytes.

An optional second layer, independent of this PC: from `BOOT_IMAGE`, a guest `systemd-run --on-calendar=@<D+60> poweroff`. It caps GPU billing only if a guest poweroff leads to provider STOPPED under recovery policy FAIL. That is unverified (OPS_PREP §154), and it would not delete the disks.

Even after the fix, total loss of power or network on this PC can still delay the stop. It cannot be fixed on this PC; the human watch in §5 covers it.

## 3. Rule-by-rule

**(a) False verdict: no blocking finding.**
- **Like for like.** Both arms use the same pinned image digest, the same sealed prompt (seed 6201) and warm request (seed 5300), and the same clock lock (`nvidia-smi -lgc sm,sm`, the same value for every arm). `path_gate` checks the same server_args for TP8/EP8, chunk 16384, fa3, fp8 KV and mem 0.85. `shape_gate` requires the exact chunks [16384×4, 8624] with graphs on for B and E. Each arm runs in its own clean container and server.
- **Ranks and layers.** `layers.intervals` requires marker events from all 8 devices and exactly 60 markers per rank (6 layers × 5 chunks), in begin/end order with matching tags and streams. `path_gate` requires log lines for each of TP0–7: 5 fast-MoE layers, 6 row-sharded layers, and the E residual boundaries at 8704 and 16384 (E only).
- **Soak.** The E replay is real and mandatory: seeds 6202 and 6203 run on the same server, with chunk-log checks and the 20 s limit checked in both `host.sh` and `score.py`. As PREREG says, 10 replay chunks are not the 2,000-replay soak, and the result must not be reported as one.
- **Order bias (non-blocking).** E always runs first on the colder node: page cache, driver first use, and any JIT entries E adds to the shared `/compile` cache that B then reuses. This biases against E. An E_FASTER verdict is therefore conservative. A B_FASTER verdict could be an order artifact, and the report must say so. There is one capture per arm and no A/A, so the 3 % threshold has no measured noise band behind it (PREREG admits this). Read the result as a profile diagnostic, not an A/B.

**(b) Cost cap: no blocking finding.**
- `window.epochs`: D = R + min(2100, ⌊4500/2.14⌋ = 2102) = R+2100. The body ends at R+1500 and the fuse fires at R+1800.
- `quote()` and `window()` both require 0 < quote ≤ $2.140 policy < 3, and the quote must be at most 60 s old at R. Above $2.14 the policy reclaims the node; on preemption the instance stops.
- Compute cap: 35 min × 8 × $2.14 = **$9.987**, inside the GO (35 node-min, about $10).
- Extra cost: the 500 + 250 GiB network SSDs until deletion (cents). The dynamic public IP goes with the instance. The policy is deleted.
- The cap depends on the provider stopping the node within 300 s of the fuse; the one-GPU stop took 42 s (CLAIMED, from B/box/RUN_REPORT). If it is late, `score.py check_stop` fails, giving no verdict, and operator.sh reports the overrun.

**(c) Nothing left running: B1 blocks. The rest holds:**
- Normal end and any `set -e` failure after arming both reach `cleanup`, which starts the same service the timer uses.
- SIGKILL of the operator shell, a lost terminal, ssh, guest or Start transport: the timer fires at R+1800.
- Network loss on this PC at the fuse: the service retries every 2 s until the network returns. The stop is delayed by the length of the outage.
- A failure before arming runs `abandon`, which deletes the stopped resources.
- `confirm_stopped` re-reads the state before Delete, which handles a late RUNNING.
- The timer is disarmed before any delete.
- Every attempted ID must be absent before `cleanup.json` is written.
- Sleep is blocked now (§1). If the PC suspended anyway, the realtime timer would fire on resume, but the node bills while the PC sleeps.

**(d) Secrets: no finding.**
- Only the public key (two fields, comment dropped) goes into cloud-init, and provider output is never logged (`stderr=DEVNULL`; errors are reduced to an operation name).
- Profiles are referenced by name, and no credential goes to the guest.
- The HF range fetch sends no token (`hfrange.py:109`).
- rsync sends only the files listed in SEALED.md5. The one secret-like word in `h200/release_batch.sh` (line 12) is a comment, and the file is tracked in git.
- The ssh options are hardened: `-F /dev/null`, `IdentitiesOnly`, no agent forwarding, and a known_hosts file private to the run.

## 4. Body estimate, and how a time-out ends

**Is 12–24 min for E+B credible?** As a central range, yes. The tail past 25 min is real.

The critical path is boot (2–4) + max(weights 4.4–8, or 12 at 100 MB/s; image pull and unpack 5–10) + E (2.5–5) + B (2–4) ≈ **12–23 min nominal, about 25 if the HF fetch drops to 100 MB/s**. All inputs are CLAIMED (earlier one-GPU runs and CHEAP_PROFILE); nothing about an 8-GPU cold boot has been measured. Two points the table does not price:
- the image pull and the 72 GB fetch share the node's network and write to two network SSDs at the same time;
- TP8 server init (NCCL, graph capture) plus Nsight finalization for 8 ranks happens twice.

My estimate (CLAIMED, judgement): about a 20–30 % chance that E/B do not finish by R+1500. **Stock will almost certainly be SKIPPED_BUDGET**: it needs at least 4 min 45 s left after B READY. There is a second, smaller risk: if B's `request.nsys-rep` is large, the final copy from `body+8` to `fuse−10` (about 290 s) over this PC's home downlink may not finish. This is unmeasured; size the downlink against the report size.

**Does a time-out end as INVALID or SKIPPED, never a misleading verdict?** Yes. I checked these paths in the code:
- `run.sh` wraps cold+host in `timeout body−now`. On expiry it prints `M0E6B VERDICT INVALID`, and operator.sh then requires `guest_rc==0` and `CAPTURES_DURABLE`.
- Stock is admitted only with the measured margin, waits at most until `BODY_END−45`, and on 124 records `SKIPPED_BUDGET` with proof that it was still running. That leaves E/B valid, and `stock_budget.validate` rejects a false skip.
- `score.py` raises, and so gives no verdict, if any of these fails: BODY_COMPLETE ≤ body_end, E/B READY and capture checksums, all 8 ranks and 60 markers, the E replay, STOPPED ≤ D, or deletion ≤ STOPPED+300.
- A partial stock report is excluded from the copy, and the scorer analyses stock only if it COMPLETEd.

## 5. Exact preconditions for the operator (before the Start)

1. B1 is fixed, re-sealed and re-checked, **or** Yannic writes an explicit one-seal waiver of the PC-reboot residual for `33d60d5e44e85f005926c307b9ad2096`.
2. `md5sum SEALED.md5` equals the reviewed seal, and `bash run.sh <seal> --check` prints `SEAL_OK`.
3. `CONTROL_DIR` (`h200/results/m0ee6b_20261118_measure`) does not exist before `provision.sh`, and `h200/results/.m0ee6b_start_attempt` is absent.
4. `h200/HOLD_START` is present. `h200/results/.last_start_attempt` is at least 3600 s old at release, and no other start attempt is planned in the next hour.
5. The live eu-north1 `gpu-h200-sxm` spot quote is ≤ $2.140 (the code enforces this), and therefore under $3. Fresh capacity for the 8-GPU preset is HIGH or MEDIUM.
6. `loginctl show-user yannic -p Linger` = yes, and a block-mode sleep inhibitor is active (`systemd-inhibit --list`).
7. No reboot is pending or planned: no `/var/run/reboot-required`, auto-reboot stays off, and no update or gaming session that might reboot runs during the window. The PC stays on mains power with a stable network.
8. The old dev-box timers stay disabled; confirm that `devbox_capdrain.sh` can act only on the one-GPU dev box ID and not on `muse6b-*` (N6).
9. `provision.sh` returned "STOPPED, fresh instance…". `owned.json` lists the four IDs, and `SSH_KEY.pub` exists.
10. operator.sh runs in tmux or another persistent session, with `HOUR_AND_IDLE_CHECKED=yes` set only after items 4 and 8 were actually checked.
11. A person watches from release to `cleanup.json`, with the Nebius console open on a second device (a phone) and the four IDs from `owned.json` at hand, to stop and delete by hand if the PC or its network fails. The re-entry command is `bash provider-stop.sh "$CONTROL_DIR"`; never repeat Start.
12. This PC has enough free disk under `CONTROL_DIR` for the raw Nsight reports and the later SQLite exports.
13. Afterwards, check that `cleanup.json` lists all four IDs as absent and that a provider list shows no `muse6b-*` resource. If B1 was fixed, also check that the persistent unit files are gone.

## 6. Non-blocking notes (fix in the next version)

- **N1.** README says the body for E+B is 12–24 min. Add that stock is expected to be SKIPPED_BUDGET, so no one plans on an absolute stock attribution.
- **N2.** The guest's `timeout` kills the process group, but a running `docker` container is not in it. That does not matter here, because the node stops anyway.
- **N3.** `release()` places R 15 s after the quote, and arm-fuse plus the probe have to finish within those 15 s. On a slow user manager, `(( now <= release ))` fails closed, which costs nothing because no Start has been sent.
- **N4.** The service's Restart= depends on systemd's default start limit (5 per 10 s). With RestartSec=2s it is not reached, but `StartLimitIntervalSec=0` makes that explicit.
- **N5.** The 3 % verdict threshold rests on a single observation per arm; report it as diagnostic only (PREREG says so).
- **N6.** `okc-devbox-capdrain.timer` fires every 2 min. At the daily cap it calls `h200/vmctl.sh stop`, which acts on the configured one-GPU dev box (`devbox_capdrain.sh:21-22`). It can only stop, never start, so it adds no cost risk to the new node. I did not check that vmctl's configured instance cannot be the new `muse6b-*` ID; it should not be, because the IDs are new.
