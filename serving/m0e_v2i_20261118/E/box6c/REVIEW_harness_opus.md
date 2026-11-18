# box6c narrow pre-start re-check (Opus 5.5, read-only)

**Verdict: CLEAR TO START**, provided the operator preconditions in §5 hold.

The fix closes B1 from `box6b/REVIEW_harness_opus.md`. The fuse is now two real, enabled unit files under `~/.config/systemd/user`, and its timer has `Persistent=true`. A boot-time start of the enabled service is a second recovery path. Only the listed files changed. The measurement, guest-entry and scorer bytes are identical to box6b. I found nothing new that blocks under (a)–(d).

- **Reviewed seal:** `SEALED.md5` md5 **3fac01212ee6daa034d1b1152aa673ef**.
- **When:** checked 2026-11-18, 16:49–16:53 UTC.
- **Scope:** the diff against box6b, all of `arm-fuse.sh`, `control_provider.py` (close path), `provider-stop.sh`, `provider_test.sh`/`.py`, `operator.sh`, the README and LOCAL_CHECKS changes, and the rehearsal receipts in the dev-job.
- **Not done:** I did not run the rehearsal; it creates units.

## 1. Identity and diff (MEASURED, this session)

| Check | Result |
|---|---|
| `md5sum SEALED.md5` | `3fac01212ee6daa034d1b1152aa673ef` ✔ |
| `md5sum -c SEALED.md5` (75 entries) | all OK ✔ |
| Files in box6c vs manifest | every file is listed; the only exception is SEALED.md5 itself ✔ |
| Files in box6c vs box6b | same set, minus box6b's REVIEW file ✔ |
| Files whose bytes differ (`cmp`) | arm-fuse.sh, control_provider.py, provider_test.py, provider_test.sh, operator.sh, provider_test_e2e.sh, queue.txt, README.md, LOCAL_CHECKS.md, SEALED.md5. That is exactly the stated list ✔ |
| Manifest lines outside box6c (release_batch.sh, RUN_TEMPLATE, PINNED_MANIFEST, tensor_map, B/E tree.md5, **B patch `8f977313…`**, **E patch `01647ff4…`**) | identical md5s to box6b ✔ |
| Measurement, guest-entry and scorer bytes (run.sh, host.sh, cold.py, arm.py, trace.py, layers.py, score.py, stock_budget.py, window.py, provider_fields.py, provision.sh, provider-stop.sh, compile/fetch/cache, support/) | byte-identical to box6b ✔ |
| operator.sh, provider_test_e2e.sh, queue.txt | only `box6b`→`box6c` path strings and the `$BOX6B_SEAL`→`$BOX6C_SEAL` variable name ✔ |
| README.md | the box path, plus two prose paragraphs on the persistent units and the cleanup order. No command or limit changed ✔ |
| `bash run.sh 3fac0121… --check` | `M0E6B VERDICT SEAL_OK` ✔ |

## 2. Does the fix close B1?

**Units are real, enabled and persistent: yes.**
- `arm-fuse.sh` writes the units with `set -C` (noclobber) and `umask 077`:
  - `$unit.timer`: `OnCalendar=<fuse UTC>`, `AccuracySec=1s`, `RandomizedDelaySec=0`, `Persistent=true`, `WantedBy=timers.target`;
  - `$unit.service`: Type=oneshot, `Restart=on-failure`, `RestartSec=2s`, `StartLimitIntervalSec=0` (this also closes N4), `TimeoutStartSec=infinity`, `WantedBy=default.target`.
- It then runs `daemon-reload`, `enable` on the service and `enable --now` on the timer, and syncs the files and the `.wants` directories.
- Read-back (fail-closed under `set -e`):
  - Linger = yes;
  - both units are `enabled`, with FragmentPath equal to the file under `~/.config/systemd/user` (not `/run`);
  - the timer is active and the service is inactive;
  - Persistent = yes;
  - NextElapse equals the fuse epoch;
  - ExecStart contains `provider-stop.sh $dir`.
- The `:` prefix on ExecStart (no environment expansion) and the `%%` escaping are supported by this PC's systemd 259 (MEASURED, `systemctl --version`).

**It fires after a reboot with linger on: yes.** There are two independent paths:
1. **Persistent timer.** It catches up at manager start from its stamp file. This is CLAIMED from systemd semantics. A stop/start across the deadline is a fair proxy: LOCAL_CHECKS' missed-fire test showed it caught up and cleaned up (`artifacts/missed-fire.log`, PASS 1795020430/1795020431). A real reboot was not tested.
2. **Boot start of the service.** The enabled service is wanted by `default.target`, so it starts at boot even before the deadline. Stopping the node early on boot is the conservative outcome.

I checked that the boot start cannot hang the user manager. The user manager signals READY at `basic.target`: the string `STATUS=Reached basic.target.` is in libsystemd-core-259 (MEASURED). The service orders after basic.target by default. So a stop service still retrying, for example while the network is not yet up, does not hit `user@1000.service`'s 90 s TimeoutStart (MEASURED) and does not get killed with the manager. User `basic.target` wants `timers.target` (MEASURED).

**The service runs without the operator's session, with credentials read at run time: yes.**
- It runs in the lingering user manager and calls `owned["cli"]` by absolute path with `--profile <name>`. The CLI reads the profile's key file at call time.
- Provider stdout is parsed, never logged, and stderr goes to `DEVNULL`. Unit files carry only paths and the unit name.
- `~/.nebius/config.yaml` has one profile, `okc-vm-control`, with `auth-type: service account` and a key-file path (key names only, MEASURED). That works headless at boot.
- operator.sh line 73 probes the **control** profile in the manager context. The **provision** profile, used for the list and delete calls in the dispose step, is not probed there (see §5 item 6).

**close() order: correct.** Lines 199–237:
1. If an instance is allocated, `confirm_stopped` runs: re-read, stop if needed, loop until STOPPED and not reconciling, then save `stop.json`. When a release exists, `stop.json` is required.
2. Only then is the fuse touched:
   - Inside the fuse service (`MUSE6_FUSE_SERVICE` set by the unit), close() spawns a transient `$unit-dispose` and returns.
   - The dispose waits on `close.lock` until the service process has exited. It then re-enters close(), which confirms STOPPED again first, and runs `remove_fuse`. Outside the service, close() calls `remove_fuse` directly.
3. `remove_fuse` runs `disable --now` and unlinks both files, then `daemon-reload`. It then requires `not-found`/`inactive`/empty FragmentPath, `is-enabled` = `not-found`, and no file or `.wants` link left.
4. Only after that come the deletes. `delete_owned` re-confirms STOPPED immediately before the instance Delete.

The fixture enforces the order too: it asserts that the units and links are absent at every delete (`provider_test.py:88-93`).

**No window where the node runs without a fuse:**
- arm-fuse plus its read-back (operator.sh:77) come before the claim and the Start (88–91).
- Disarming happens only after a STOPPED read-back. The dispose path re-reads STOPPED once more before it disarms.
- Residual: a late queued Start could turn the instance RUNNING again after `remove_fuse`. The live dispose would catch that in `delete_owned`'s `confirm_stopped`. Only a PC loss at that exact moment would leave it unfused. That needs two faults at once, so it is not blocking.

**A stale unit can't block or misfire.**
- Unit names are `muse6b-<16 random hex>-stop`, fresh per provision, and `close()` re-checks them with a regex.
- arm-fuse refuses a pre-existing file or link, operator.sh refuses an existing `fuse.intent`, and a stale unit points at another CONTROL_DIR with its own owned IDs.
- A unit left behind by a failed rehearsal points at a fixture folder and a fake CLI, so it cannot touch real resources.
- MEASURED now: there are no `muse6*` unit files and no loaded `muse6*` units.
- A dispose-name collision (`systemd-run` fails because `-dispose` already exists) makes the fuse service exit non-zero and retry every 2 s. That loop is harmless and ends when the dispose stops the service.

**Rehearsal receipts** are in `/srv/dev-job/yannic/jobs/20261118T164507-box6c-persistent-fuse-ecc1b70fb086/artifacts/` (read, not rerun). They match LOCAL_CHECKS:
- `final-fuse.log`: FUSE_VERIFIED, then the enabled-after-reload PASS, then fired/STOPPED/disarmed/deleted at 1795020508.
- `final-unit-removal.log`: shows `-dispose` running and both `.wants` links removed.
- `normal-close.log`: the operator e2e PASS.
- `seal-check.log`: `SEAL_OK` and seal 3fac0121….

## 3. New findings under (a)–(d)

**No blocking finding.**
- **(a) False verdict:** none. The measurement, guest and scorer bytes are identical. The box6b notes on order bias and on the single sample per arm still apply.
- **(b) Cost cap:** none. `window.py` and `provider_fields.py` are unchanged; the cap is $9.987 on the 35 node-min window.
- **(c) Nothing left running:** B1 is closed. See N7 and N8 for the residuals that remain.
- **(d) Secrets:** none. No credential appears in units, logs or the guest.

## 4. Non-blocking notes (next version)

- **N7.** The `-dispose` unit is transient. If the PC reboots after `remove_fuse` and before the deletes finish, the node stays STOPPED, but the two disks (750 GiB network SSD) and the policy remain until someone deletes them by hand. That costs cents per hour, not GPU-hours. Precondition 13 catches it.
- **N8.** The rehearsal fuse is set at `now+6` s, and arm-fuse now does more systemd work (reloads and enables). On a loaded PC, the read-back can see the timer already elapsed and fail. That is fail-closed before release: abandon deletes the stopped resources, and a re-provision is needed. The same applies to N3, the 15 s R margin. If that happens, armed=1, and close() disposes without a Start.
- **N9.** Persistent stamp files (`~/.local/share/systemd/timers/stamp-muse6b-*.timer`) stay behind after disposal. They are harmless; tidy them later.
- **N10.** The missed-fire test stops and starts the timer within one manager. A real PC reboot has not been rehearsed. The boot start of the enabled service is the backstop if the stamp logic behaves differently.
- N1, N2, N5 and N6 from box6b carry over unchanged. N4 is fixed.

## 5. Operator preconditions (before the Start), updated from box6b

1. `md5sum serving/m0e_v2i_20261118/E/box6c/SEALED.md5` = **3fac01212ee6daa034d1b1152aa673ef**, and `bash box6c/run.sh 3fac0121… --check` prints `SEAL_OK`. Use `box=$(realpath …/box6c)`, not box6b.
2. `CONTROL_DIR` (`h200/results/m0ee6b_20261118_measure`) does not exist before `provision.sh`, and `h200/results/.m0ee6b_start_attempt` is absent. Both were MEASURED absent at 16:52 UTC.
3. `h200/HOLD_START` is present (MEASURED). `h200/results/.last_start_attempt` is at least 3600 s old at release (mtime 2026-11-18 08:59:28 UTC, MEASURED), and no other start attempt is planned within the hour.
4. The live eu-north1 `gpu-h200-sxm` spot quote is ≤ $2.140 (the code enforces this), so it is under $3. Fresh capacity for the 8-GPU preset is HIGH or MEDIUM.
5. `loginctl show-user yannic -p Linger` = yes (MEASURED yes). A block-mode sleep inhibitor is active (MEASURED: "Stay-awake" and T3's "Agents are working").
6. **New:** both `PROVISION_PROFILE` and `CONTROL_PROFILE` name profiles with `auth-type: service account` (key file), not browser or federation login. The boot-time stop and deletes then work without a login. Today only `okc-vm-control` exists, and it is a service account. If the provision profile is new, confirm its auth type by key names only.
7. **New:** `systemctl --user list-unit-files 'muse6b-*'` shows nothing before `operator.sh` (MEASURED empty now). Do not delete a leftover by hand while a run is live.
8. No reboot is pending or planned, there is no `/var/run/reboot-required` (MEASURED absent) and auto-reboot stays off. A reboot is now recovered automatically, but it still stops the run early (INVALID) and delays the stop by the boot time. Keep the PC on mains power with a stable network.
9. The old dev-box timers stay disabled. `okc-devbox-capdrain` acts only on the one-GPU dev box ID (N6).
10. `provision.sh` returned "STOPPED, fresh instance…", `owned.json` lists the four IDs, and `SSH_KEY.pub` exists.
11. Run operator.sh in tmux, with `HOUR_AND_IDLE_CHECKED=yes` set only after items 3 and 9 were actually checked.
12. A person watches from release until `cleanup.json`, with the Nebius console on a second device and the four IDs at hand. The re-entry command is `bash provider-stop.sh "$CONTROL_DIR"`; never repeat Start.
13. This PC has enough free disk under `CONTROL_DIR` for the raw Nsight reports and the later SQLite exports.
14. Afterwards:
    - `cleanup.json` lists all four IDs as absent, and a provider list shows no `muse6b-*` resource;
    - `~/.config/systemd/user/muse6b-*` and both `.wants` links are gone;
    - `systemctl --user list-units --all 'muse6b-*'` is empty, including the `-dispose` unit.

    If the PC rebooted mid-run, check the disks and policy by hand (N7).

**Verdict: CLEAR TO START** (seal 3fac01212ee6daa034d1b1152aa673ef, subject to §5).
