# M0d realprobe recovery operator report

Written 2026-11-04 15:19:19 UTC after `date -u`.

**Diagnosis: NOT BATCH-CAUSED. Batch: REALPROBE BLOCKER (15): stop the first check and go to Yannic. Launcher exit: 1.**

All observed values below are MEASURED from the named retained receipts. GPU-minutes and cost are CALCULATED from the conservative request-to-STOPPED interval and the gated price. UNKNOWN and missing records remain explicit. Serving artifacts were not edited.

## Diagnosis and sealed rule

DIAG_RULE.md MD5: `5a41526e8c61f4747e7ea87b7393f8c4`; SHA256: `2726d52ccf91ad012d52f9a213408139928f681cfdf194e2a4f3f1cc28930ce8`. The rule was written and hashed before any VM log was read; see DIAG_RULE.md5, DIAG_RULE.sha256 and operator_scripts.sha256.

Previous boot shows ACPI power-key event at 14:04:13.920549 UTC and Powering off at 14:04:13.920561, before the prior operator stop.requested receipt at 14:04:14 UTC; subsequent orderly guest shutdown terminates sshd. No OOM/oomd kill, memory exhaustion, disk-full, panic, GPU Xid, or pre-shutdown launcher/watchdog stop action is present in the retained previous-boot journal/kernel. This establishes a guest power event; preemption versus another external power requester remains UNKNOWN. Shutdown-triggered launcher cleanup is subsequent to the power event, not its cause.

`diag_previous_boot/previous_session.txt:2192`:
> 2026-11-04T14:04:13.920549+00:00 computeinstance-e00vwce8ptjwj23dad systemd-logind[1131]: Power key pressed short.

`diag_previous_boot/previous_session.txt:2193`:
> 2026-11-04T14:04:13.920561+00:00 computeinstance-e00vwce8ptjwj23dad systemd-logind[1131]: Powering off...

`diag_previous_boot/previous_session.txt:2194`:
> 2026-11-04T14:04:14.336155+00:00 computeinstance-e00vwce8ptjwj23dad systemd-logind[1131]: Power key pressed short.

`diag_previous_boot/previous_session.txt:2195`:
> 2026-11-04T14:04:14.336175+00:00 computeinstance-e00vwce8ptjwj23dad systemd-logind[1131]: Power key pressed short.

`diag_previous_boot/previous_session.txt:2294`:
> 2026-11-04T14:04:14.407860+00:00 computeinstance-e00vwce8ptjwj23dad sshd[1805]: Received signal 15; terminating.

`diag_previous_boot/previous_session.txt:2367`:
> 2026-11-04T14:04:18.707939+00:00 computeinstance-e00vwce8ptjwj23dad systemd-logind[1131]: Power key pressed short.

`diag_previous_boot/previous_session.txt:2368`:
> 2026-11-04T14:04:18.923973+00:00 computeinstance-e00vwce8ptjwj23dad systemd-logind[1131]: Power key pressed short.

`diag_previous_boot/previous_session.txt:2369`:
> 2026-11-04T14:04:23.927178+00:00 computeinstance-e00vwce8ptjwj23dad systemd-logind[1131]: Power key pressed short.

`diag_previous_boot/previous_session.txt:2402`:
> 2026-11-04T14:04:28.929828+00:00 computeinstance-e00vwce8ptjwj23dad systemd-logind[1131]: Power key pressed short.

`diag_previous_boot/previous_session.txt:2556`:
> 2026-11-04T14:04:29.413540+00:00 computeinstance-e00vwce8ptjwj23dad systemd[1]: Reached target poweroff.target - System Power Off.

The recovered journal is persistent and identifies previous boot `fcc4b43ea7e14384a6f326aba4b52d12`. Complete previous-boot kernel messages, the final 300 journal lines, targeted error scan and complete boot-time session window are in `diag_previous_boot/`. A scan of OOM/oomd kills, panic, GPU Xid and disk-full signatures had 0 hits; ordinary boot driver-loading and power-button registration lines do not count as faults. The prior operator stop.requested receipt is 14:04:14 UTC. An ACPI power event is established; cloud preemption versus another external power requester is not identified by the guest evidence.

## Session, authorization and cost

| event | value |
|---|---|
| Start requested UTC | 2026-11-04T15:00:05Z |
| SSH ready UTC | 2026-11-04T15:01:10Z |
| Diagnosis started / finished UTC | 2026-11-04T15:01:10Z / 2026-11-04T15:01:14Z |
| Launcher requested UTC | 2026-11-04T15:03:06Z |
| Launcher actual start UTC | 2026-11-04T15:03:07Z |
| Launcher finished UTC | 2026-11-04T15:13:49Z |
| Stop requested UTC | 2026-11-04T15:13:59Z |
| STOPPED observed UTC | 2026-11-04T15:14:28Z |
| Conservative VM seconds / GPU-minutes | 863.0 / 14.383333333333333 |
| Spot USD/GPU-hour | 2.258 |
| GPU cost USD at gated price, excludes other charges | 0.5412927777777777777777777777 |
| Fuse deadline UTC (47 minutes) | 2026-11-04 15:47:05 UTC |
| Launcher / operator / summary exit | 1 / 90 / 1 |
| Final VM state | STOPPED |
| HOLD_START | HOLD_START_RESTORED |
| CLEANUP_COMPLETE | True |

Exactly one VM start attempt and one launcher launch request. The start followed the 15:00:05 UTC earliest start and a fresh strict-under-$3/GPU-hour quote. Locks: /tmp/okc_devbox_ensure.lock, .testfirst_window.lock and .h200_exclusive_operations.lock; the launcher retained the service run.lock and GPU lock. Keeper/watchdog timers and services were inactive, and both timers disabled. The stop fuse was independent of the operator process.

## Pins and detached execution

| receipt | result |
|---|---|
| preparation_pins.log | ALL_PINS_VERIFIED |
| local_pins.stdout | ALL_PINS_VERIFIED |
| local_prerun_pins.stdout | ALL_PINS_VERIFIED |
| remote_pins.attempt1.stdout | ALL_PINS_VERIFIED |
| remote_postrun_pins.attempt1.stdout | see receipt / not verified |
| final_local_pins.log | ALL_PINS_VERIFIED |

The six requested MD5 identities are checked by check_pins.sh, as are all 26 PINS_v3 entries, 54 MD5SUMS_v3 entries and 5,526 base SGLang entries. The preserved 6,039-file sync inventory was independently SHA256-verified locally and on the VM; no broad up or repo sync ran.

DETACH_REVIEW.md records the source inspection: watchdog and signals bind to PID plus /proc start-time identities, with absolute deadlines and an explicit state file. setsid/nohup changes neither identity nor descendant relationship. The wrapper records exit code separately from SSH; stdin is /dev/null and logs are outside the sealed results. No batch environment override was applied.

Token-presence audit: `{"inspection_errors": 0, "presence_only": true, "token_file_present": false, "token_variable_present": false}`. No token was sent to the VM, no Hugging Face cache synced, and no weight bytes fetched to this PC.

Remote post-run pins and a second operator cleanup inspection were not reached because the final local inventory equality check rejected one stale incremental-only PID file. The launcher daemon cleanup receipt is present and verified. All pre-run identities and the final local identities passed; remote post-run pins are unverified.

## Host RAM, swap, load and process memory

```text
total        used        free      shared  buff/cache   available
Mem:          201291        2169      199737           1         943      199122
Swap:              0           0           0
nproc: 16
```

`{"first_sample_utc": "2026-11-04T15:03:07Z", "last_sample_utc": "2026-11-04T15:13:59Z", "max_sample_gap_s": 6.0, "maximum_swap_used_mib": 0, "minimum_available_mib": 184590, "nproc": "16", "peak_free_used_mib": 16701, "peak_total_minus_available_mib": 16701, "sampler_file": "remote_operator/host_memory.log", "samples": 131}`

The independent host sampler runs every 5 seconds outside the batch and results directory. It logs free -m, /proc memory/swap counters, load and the 20 largest RSS processes (command names only). The reported peak is a sampled host peak, distinct from Q5 NVML device memory. The first session had no host sampler; its true RAM peak remains unknown.

## Incremental evidence, retries and transfer

`{"completed": 10, "first_utc": "2026-11-04T15:03:09Z", "last_utc": "2026-11-04T15:13:20Z", "maximum_interval_s": 70.0}`

Each pull copied the operator memory/launcher logs and, once located, the remote results directory read-only. Per-attempt stdout/stderr and UTC/rc/duration records are retained in ops; transport failures use backoff for up to 3 minutes, with cloud-state and fuse-near exits. Boot-readiness failures below occurred before the batch. No launch or VM start was retried.

| failed attempt | UTC | rc | seconds |
|---|---|---|---|
| ssh_ready.attempt1 | 2026-11-04T15:00:45Z | 255 | 8.011 |
| ssh_ready.attempt2 | 2026-11-04T15:00:58Z | 255 | 8.006 |

`ssh_ready.attempt1.stderr`:
```text
ssh: connect to host 89.169.102.33 port 22: Connection timed out
```

`ssh_ready.attempt2.stderr`:
```text
ssh: connect to host 89.169.102.33 port 22: Connection timed out
```

HF range download (MEASURED): `{"abort": null, "bytes_used": 40572465152, "client": {"gets": 2561, "http_errors": 0, "resets": 0, "resolves": 2561}, "elapsed_s": 443.3, "items_done": 2241, "items_failed": [], "items_total": 2241, "mb_per_s": 91.52, "started_utc": "2026-11-04T15:03:08Z", "status": "complete", "updated_utc": "2026-11-04T15:10:32Z"}`

MB/s is cumulative bytes_used / elapsed_s / 1e6, including waits/retries. Range integrity rests on HTTPS content-address headers as accepted by PREREG_v3; ranges are not whole-file content-hashed.

Previous-session recovered HF state: `{"abort": null, "bytes_reserved": 51380224, "bytes_used": 30186319872, "cap_bytes": 45000000000, "client": {"gets": 915, "http_errors": 0, "resets": 0, "resolves": 916}, "deadline_epoch": 1793802408.0, "elapsed_s": 173.4, "groups": {"q1": {"bytes_done": 28991029248, "bytes_planned": 28991029248, "done": 128, "items": 128}, "q1small": {"bytes_done": 57344, "bytes_planned": 57344, "done": 20, "items": 20}, "q2scales": {"bytes_done": 884998144, "bytes_planned": 11274289152, "done": 141, "items": 1792}, "q2small": {"bytes_done": 802816, "bytes_planned": 802816, "done": 280, "items": 280}, "q3front": {"bytes_done": 306286592, "bytes_planned": 306286592, "done": 21, "items": 21}}, "items_done": 590, "items_failed": [], "items_total": 2241, "mb_per_s": 174.13, "mirror": {"repo": "unsloth/Muse-Spark-Open-816B-A42B-NVFP4", "rev": "fc6908f53c6882d4ec48fca5ba144e41d21e1f92"}, "started_utc": "2026-11-04T14:01:19Z", "status": "running", "updated_utc": "2026-11-04T14:04:13Z"}`

Fetched inventories: `{"recovered_previous_results": {"bytes": 851121, "files": 31, "verified": true}, "rerun_results": {"bytes": 5177205, "files": 83, "incremental_only_extra": ["fetch/fetcher.pid"], "operator_session_exit_remains": 90, "remote_inventory": "rerun_results_remote_inventory.sha256", "verification": "All 83 files in final remote SHA256 inventory match exactly; no missing or changed files. One incrementally fetched fetch/fetcher.pid had been deleted remotely before final inventory and was retained separately under ops/incremental_only_files.", "verified": true}}`

## Verdict, every stage and blockers

```text
REALPROBE BLOCKER (15): stop the first check and go to Yannic
```

| stage | state | rc | producer verdict | last progress |
|---|---|---|---|---|
| q5build | OK | 0 | PASS | done:q5build |
| stockwarm | OK | 0 | REPORT | done:stockwarm |
| q1 | OK | 0 | COMPLETE | done:q1 |
| q3 | OK | 0 | INCOMPLETE | done:q3 |
| q2 | OK | 0 | COMPLETE | done:q2 |
| q4 | OK | 0 | PASS | done:q4 |
| q5nonroot | CRASH | 4 | CRASH | cpu:q5nonroot:start |

B1:
- none recorded

B2:
- none recorded

B3:
- B3 fallback (full sweep, certain in serving): Q1 L1 r0: [fast-moe m0d] experts@0: stock Marlin (RuntimeError: self-test T128: rel L2 4.656e-04 (tol 0.0012), worst row 5.477e-03 (tol 0.0052) vs the stock-boundary orac
- B3 fallback (full sweep, certain in serving): Q1 L2 r0: [fast-moe m0d] experts@0: stock Marlin (RuntimeError: self-test T400: rel L2 5.342e-04 (tol 0.0012), worst row 5.978e-03 (tol 0.0052) vs the stock-boundary orac
- B3 fallback (short sweep, certain in serving): Q1 L2 r1: [fast-moe m0d] experts@32: stock Marlin (RuntimeError: self-test T128: rel L2 8.537e-04 (tol 0.0012), worst row 5.673e-03 (tol 0.0052) vs the stock-boundary ora
- B3 fallback (short sweep, certain in serving): Q1 L59 r2: [fast-moe m0d] experts@64: stock Marlin (RuntimeError: self-test iso32: local expert 17 rel L2 4.225e-03 (tol 0.0028))
- B3 fallback (full sweep, certain in serving): Q1 L1 r3: [fast-moe m0d] experts@96: stock Marlin (RuntimeError: self-test T400: rel L2 3.500e-04 (tol 0.0012), worst row 6.573e-03 (tol 0.0052) vs the stock-boundary ora
- B3 fallback (short sweep, certain in serving): Q1 L31 r3: [fast-moe m0d] experts@96: stock Marlin (RuntimeError: self-test iso32: local expert 26 rel L2 3.539e-03 (tol 0.0028))
- B3 fallback (full sweep, certain in serving): Q1 L1 r6: [fast-moe m0d] experts@192: stock Marlin (RuntimeError: self-test T400: rel L2 3.824e-04 (tol 0.0012), worst row 6.761e-03 (tol 0.0052) vs the stock-boundary or
- B3 fallback (short sweep, certain in serving): Q1 L31 r6: [fast-moe m0d] experts@192: stock Marlin (RuntimeError: self-test iso32: local expert 13 rel L2 3.772e-03 (tol 0.0028))
- B3 fallback (short sweep, certain in serving): Q1 L59 r6: [fast-moe m0d] experts@192: stock Marlin (RuntimeError: self-test T128: rel L2 7.334e-04 (tol 0.0012), worst row 5.790e-03 (tol 0.0052) vs the stock-boundary or
- B3 fallback (later-layer sweep): Q3 L1 r0
- B3 fallback (later-layer sweep): Q3 L2 r1
- B3 fallback (later-layer sweep): Q3 L31 r3
- B3 fallback (later-layer sweep): Q3 L31 r6
- B3 fallback (later-layer sweep): Q3 L59 r2
- B3 fallback (later-layer sweep): Q3 L59 r6

B4:
- none recorded

B5:
- none recorded

B6:
- none recorded

invalid:
- none

stop_tell_t3:
- none

incomplete:
- none

reports:
- non-root control (report only): CRASH; None in None s; {'uid': 1001, 'gid': 1001, 'HOME': '/nonexistent', 'build_root': '/nonexistent/.cache/torch_extensions'}
- Q5 MEASURED memory: peak 33.55 GiB of 140.4 GiB (762 NVML samples, 250 ms; before the race 1.2 GiB); 80 GB-card headroom 41.0 GiB
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L59 r0 gates ['T385'] (T385 5.252e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L31 r1 gates ['T32'] (T32 5.226e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L2 r4 gates ['T400'] (T400 5.671e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L31 r4 gates ['T256', 'T400'] (T256 6.515e-03; T400 6.052e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L59 r4 gates ['T5', 'T385', 'T400', 'T<8 pooled'] (T5 6.434e-03; T385 6.182e-03; T400 6.462e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L59 r5 gates ['T385', 'T400'] (T385 5.615e-03; T400 6.235e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L2 r7 gates ['T385'] (T385 6.222e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L31 r7 gates ['T8'] (T8 4.722e-03)
- cleanup verified by the daemon: container absent True, scratch absent True

## Q1 per layer and rank

Values below are copied from the stage record; absent values remain UNKNOWN.

| layer | rank | path / reason | build | sweep | history complete | hook s | forced full pass |
|---|---|---|---|---|---|---|---|
| 1 | 0 | FALLBACK / [fast-moe m0d] experts@0: stock Marlin (RuntimeError: self-test T128: rel L2 4.656e-04 (tol 0.0012), worst row 5.477e-03 (tol 0.0052) vs the stock-boundary oracle) | SC6 (expected; fallback) | full | True | 5.837 | False |
| 1 | 1 | FAST / admitted | SC6 | full | True | 1.267 | True |
| 1 | 2 | FAST / admitted | SC6 | full | True | 1.252 | True |
| 1 | 3 | FALLBACK / [fast-moe m0d] experts@96: stock Marlin (RuntimeError: self-test T400: rel L2 3.500e-04 (tol 0.0012), worst row 6.573e-03 (tol 0.0052) vs the stock-boundary oracle) | SC6 (expected; fallback) | full | True | 1.153 | False |
| 1 | 4 | FAST / admitted | SC6 | full | True | 1.268 | True |
| 1 | 5 | FAST / admitted | SC6 | full | True | 1.266 | True |
| 1 | 6 | FALLBACK / [fast-moe m0d] experts@192: stock Marlin (RuntimeError: self-test T400: rel L2 3.824e-04 (tol 0.0012), worst row 6.761e-03 (tol 0.0052) vs the stock-boundary oracle) | SC6 (expected; fallback) | full | True | 1.147 | False |
| 1 | 7 | FAST / admitted | SC6 | full | True | 1.264 | True |
| 2 | 0 | FALLBACK / [fast-moe m0d] experts@0: stock Marlin (RuntimeError: self-test T400: rel L2 5.342e-04 (tol 0.0012), worst row 5.978e-03 (tol 0.0052) vs the stock-boundary oracle) | SC6 (expected; fallback) | full | True | 1.12 | False |
| 2 | 1 | FALLBACK / [fast-moe m0d] experts@32: stock Marlin (RuntimeError: self-test T128: rel L2 8.537e-04 (tol 0.0012), worst row 5.673e-03 (tol 0.0052) vs the stock-boundary oracle) | SC6 (expected; fallback) | short | True | 0.369 | False |
| 2 | 2 | FAST / admitted | SC6 | short | True | 0.502 | True |
| 2 | 3 | FAST / admitted | SC6 | full | True | 1.286 | True |
| 2 | 4 | FAST / admitted | SC6 | short | True | 0.504 | False |
| 2 | 5 | FAST / admitted | SC6 | short | True | 0.504 | True |
| 2 | 6 | FAST / admitted | SC6 | full | True | 1.281 | True |
| 2 | 7 | FAST / admitted | SC6 | short | True | 0.502 | False |
| 31 | 0 | FAST / admitted | SC6 | full | False | 1.256 | True |
| 31 | 1 | FAST / admitted | SC6 | short | False | 0.504 | False |
| 31 | 2 | FAST / admitted | SC6 | short | False | 0.502 | True |
| 31 | 3 | FALLBACK / [fast-moe m0d] experts@96: stock Marlin (RuntimeError: self-test iso32: local expert 26 rel L2 3.539e-03 (tol 0.0028)) | SC6 (expected; fallback) | short | False | 0.44 | False |
| 31 | 4 | FAST / admitted | SC6 | short | False | 0.509 | False |
| 31 | 5 | FAST / admitted | SC6 | short | False | 0.507 | True |
| 31 | 6 | FALLBACK / [fast-moe m0d] experts@192: stock Marlin (RuntimeError: self-test iso32: local expert 13 rel L2 3.772e-03 (tol 0.0028)) | SC6 (expected; fallback) | short | False | 0.45 | False |
| 31 | 7 | FAST / admitted | SC6 | short | False | 0.505 | False |
| 59 | 0 | FAST / admitted | SC6 | short | False | 0.506 | False |
| 59 | 1 | FAST / admitted | SC6 | short | False | 0.506 | True |
| 59 | 2 | FALLBACK / [fast-moe m0d] experts@64: stock Marlin (RuntimeError: self-test iso32: local expert 17 rel L2 4.225e-03 (tol 0.0028)) | SC6 (expected; fallback) | short | False | 0.442 | False |
| 59 | 3 | FAST / admitted | SC6 | short | False | 0.504 | True |
| 59 | 4 | FAST / admitted | SC6 | short | False | 0.507 | False |
| 59 | 5 | FAST / admitted | SC6 | short | False | 0.506 | False |
| 59 | 6 | FALLBACK / [fast-moe m0d] experts@192: stock Marlin (RuntimeError: self-test T128: rel L2 7.334e-04 (tol 0.0012), worst row 5.790e-03 (tol 0.0052) vs the stock-boundary oracle) | SC6 (expected; fallback) | short | False | 0.371 | False |
| 59 | 7 | FAST / admitted | SC6 | short | False | 0.505 | True |

Every recomputed self-test gate follows. Positive margin = bound minus value for strict upper bounds; equality/coverage gates must match exactly. Serving vs forced-sweep scope is copied from the item's admission mode. A missing replay is UNKNOWN, not a pass. Bounds: row < 0.0052, batch < 0.0012, isolated expert < 0.0028, pooled < 0.001.

| layer | rank | gate | value / bound / margin | pass |
|---|---|---|---|---|
| 1 | 0 | T1 (serving) | row 0.00033285439 < 0.0052; margin 0.00486714561; nonfinite 0 == 0 | True |
| 1 | 0 | T2 (serving) | row 0.000222050734 < 0.0052; margin 0.00497794927; nonfinite 0 == 0 | True |
| 1 | 0 | T3 (serving) | row 0.000128418751 < 0.0052; margin 0.00507158125; nonfinite 0 == 0 | True |
| 1 | 0 | T4 (serving) | row 0.000157155696 < 0.0052; margin 0.0050428443; nonfinite 0 == 0 | True |
| 1 | 0 | T5 (serving) | row 0.000283649854 < 0.0052; margin 0.00491635015; nonfinite 0 == 0 | True |
| 1 | 0 | T6 (serving) | row 0.00017891206 < 0.0052; margin 0.00502108794; nonfinite 0 == 0 | True |
| 1 | 0 | T7 (serving) | row 0.000298361971 < 0.0052; margin 0.00490163803; nonfinite 0 == 0 | True |
| 1 | 0 | T8 (serving) | row 0.000378981258 < 0.0052; margin 0.00482101874; batch 0.000166856276 < 0.0012; margin 0.00103314372; nonfinite 0 == 0 | True |
| 1 | 0 | T16 (serving) | row 0.000445991199 < 0.0052; margin 0.0047540088; batch 0.000179510457 < 0.0012; margin 0.00102048954; nonfinite 0 == 0 | True |
| 1 | 0 | T17 (serving) | row 0.000534299198 < 0.0052; margin 0.0046657008; batch 0.000162963392 < 0.0012; margin 0.00103703661; nonfinite 0 == 0 | True |
| 1 | 0 | T32 (serving) | row 0.000973970065 < 0.0052; margin 0.00422602993; batch 0.000164391756 < 0.0012; margin 0.00103560824; nonfinite 0 == 0 | True |
| 1 | 0 | T128 (serving) | row 0.00547747687 < 0.0052; margin -0.000277476869; batch 0.000465623856 < 0.0012; margin 0.000734376144; nonfinite 0 == 0; touched_local_experts 32 == 32 | False |
| 1 | 0 | T256 (serving) | row 0.000996236204 < 0.0052; margin 0.0042037638; batch 0.000147834623 < 0.0012; margin 0.00105216538; nonfinite 0 == 0 | True |
| 1 | 0 | T385 (serving) | row 0.00443736583 < 0.0052; margin 0.000762634171; batch 0.000295889521 < 0.0012; margin 0.000904110479; nonfinite 0 == 0 | True |
| 1 | 0 | T400 (serving) | row 0.00146599175 < 0.0052; margin 0.00373400825; batch 0.000163924169 < 0.0012; margin 0.00103607583; nonfinite 0 == 0 | True |
| 1 | 0 | T<8 pooled (serving) | batch 0.000142290197 < 0.001; margin 0.000857709803; rows 28 == 28 | True |
| 1 | 0 | iso32 (serving) | row 0.000785970631 < 0.0052; margin 0.00441402937; batch 0.000241158464 < 0.0012; margin 0.000958841536; expert 0.000785970631 < 0.0028; margin 0.00201402937; nonfinite 0 == 0 | True |
| 1 | 0 | iso128 (serving) | row 0.00116545995 < 0.0052; margin 0.00403454005; batch 0.000222285882 < 0.0012; margin 0.000977714118; expert 0.000618381293 < 0.0028; margin 0.00218161871; nonfinite 0 == 0 | True |
| 1 | 0 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 1 | 1 | T1 (serving) | row 0.000221173139 < 0.0052; margin 0.00497882686; nonfinite 0 == 0 | True |
| 1 | 1 | T2 (serving) | row 0.000293826969 < 0.0052; margin 0.00490617303; nonfinite 0 == 0 | True |
| 1 | 1 | T3 (serving) | row 0.000246931348 < 0.0052; margin 0.00495306865; nonfinite 0 == 0 | True |
| 1 | 1 | T4 (serving) | row 0.000281664052 < 0.0052; margin 0.00491833595; nonfinite 0 == 0 | True |
| 1 | 1 | T5 (serving) | row 0.00029805951 < 0.0052; margin 0.00490194049; nonfinite 0 == 0 | True |
| 1 | 1 | T6 (serving) | row 0.000402544982 < 0.0052; margin 0.00479745502; nonfinite 0 == 0 | True |
| 1 | 1 | T7 (serving) | row 0.00077105246 < 0.0052; margin 0.00442894754; nonfinite 0 == 0 | True |
| 1 | 1 | T8 (serving) | row 0.000304635669 < 0.0052; margin 0.00489536433; batch 0.000207585006 < 0.0012; margin 0.000992414994; nonfinite 0 == 0 | True |
| 1 | 1 | T16 (serving) | row 0.000498770945 < 0.0052; margin 0.00470122905; batch 0.000210868116 < 0.0012; margin 0.000989131884; nonfinite 0 == 0 | True |
| 1 | 1 | T17 (serving) | row 0.000668282717 < 0.0052; margin 0.00453171728; batch 0.000201395147 < 0.0012; margin 0.000998604853; nonfinite 0 == 0 | True |
| 1 | 1 | T32 (serving) | row 0.000480362241 < 0.0052; margin 0.00471963776; batch 0.000214596149 < 0.0012; margin 0.000985403851; nonfinite 0 == 0 | True |
| 1 | 1 | T128 (serving) | row 0.00100868312 < 0.0052; margin 0.00419131688; batch 0.000241788485 < 0.0012; margin 0.000958211515; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 1 | 1 | T256 (serving) | row 0.00213460962 < 0.0052; margin 0.00306539038; batch 0.000209983371 < 0.0012; margin 0.000990016629; nonfinite 0 == 0 | True |
| 1 | 1 | T385 (serving) | row 0.00438325908 < 0.0052; margin 0.00081674092; batch 0.000372602702 < 0.0012; margin 0.000827397298; nonfinite 0 == 0 | True |
| 1 | 1 | T400 (serving) | row 0.00115147421 < 0.0052; margin 0.00404852579; batch 0.00021179164 < 0.0012; margin 0.00098820836; nonfinite 0 == 0 | True |
| 1 | 1 | T<8 pooled (serving) | batch 0.000258081786 < 0.001; margin 0.000741918214; rows 28 == 28 | True |
| 1 | 1 | iso32 (serving) | row 0.000869690699 < 0.0052; margin 0.0043303093; batch 0.000285470505 < 0.0012; margin 0.000914529495; expert 0.000869690699 < 0.0028; margin 0.0019303093; nonfinite 0 == 0 | True |
| 1 | 1 | iso128 (serving) | row 0.00190269502 < 0.0052; margin 0.00329730498; batch 0.000355391711 < 0.0012; margin 0.000844608289; expert 0.00120662085 < 0.0028; margin 0.00159337915; nonfinite 0 == 0 | True |
| 1 | 1 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 1 | 2 | T1 (serving) | row 0.000348919645 < 0.0052; margin 0.00485108036; nonfinite 0 == 0 | True |
| 1 | 2 | T2 (serving) | row 0.000140088227 < 0.0052; margin 0.00505991177; nonfinite 0 == 0 | True |
| 1 | 2 | T3 (serving) | row 0.000272063004 < 0.0052; margin 0.004927937; nonfinite 0 == 0 | True |
| 1 | 2 | T4 (serving) | row 0.000246211618 < 0.0052; margin 0.00495378838; nonfinite 0 == 0 | True |
| 1 | 2 | T5 (serving) | row 0.000542708754 < 0.0052; margin 0.00465729125; nonfinite 0 == 0 | True |
| 1 | 2 | T6 (serving) | row 0.000332959806 < 0.0052; margin 0.00486704019; nonfinite 0 == 0 | True |
| 1 | 2 | T7 (serving) | row 0.000293092523 < 0.0052; margin 0.00490690748; nonfinite 0 == 0 | True |
| 1 | 2 | T8 (serving) | row 0.000482865059 < 0.0052; margin 0.00471713494; batch 0.000225013364 < 0.0012; margin 0.000974986636; nonfinite 0 == 0 | True |
| 1 | 2 | T16 (serving) | row 0.000463703203 < 0.0052; margin 0.0047362968; batch 0.000172635296 < 0.0012; margin 0.0010273647; nonfinite 0 == 0 | True |
| 1 | 2 | T17 (serving) | row 0.000465623688 < 0.0052; margin 0.00473437631; batch 0.000187716784 < 0.0012; margin 0.00101228322; nonfinite 0 == 0 | True |
| 1 | 2 | T32 (serving) | row 0.000974253122 < 0.0052; margin 0.00422574688; batch 0.000224125889 < 0.0012; margin 0.000975874111; nonfinite 0 == 0 | True |
| 1 | 2 | T128 (serving) | row 0.00076014896 < 0.0052; margin 0.00443985104; batch 0.000197419341 < 0.0012; margin 0.00100258066; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 1 | 2 | T256 (serving) | row 0.00103603962 < 0.0052; margin 0.00416396038; batch 0.000208675884 < 0.0012; margin 0.000991324116; nonfinite 0 == 0 | True |
| 1 | 2 | T385 (serving) | row 0.00125845607 < 0.0052; margin 0.00394154393; batch 0.000212225523 < 0.0012; margin 0.000987774477; nonfinite 0 == 0 | True |
| 1 | 2 | T400 (serving) | row 0.00163760672 < 0.0052; margin 0.00356239328; batch 0.000217131334 < 0.0012; margin 0.000982868666; nonfinite 0 == 0 | True |
| 1 | 2 | T<8 pooled (serving) | batch 0.00019118188 < 0.001; margin 0.00080881812; rows 28 == 28 | True |
| 1 | 2 | iso32 (serving) | row 0.000823969283 < 0.0052; margin 0.00437603072; batch 0.000272826014 < 0.0012; margin 0.000927173986; expert 0.000823969283 < 0.0028; margin 0.00197603072; nonfinite 0 == 0 | True |
| 1 | 2 | iso128 (serving) | row 0.000653710044 < 0.0052; margin 0.00454628996; batch 0.000182697313 < 0.0012; margin 0.00101730269; expert 0.000367995064 < 0.0028; margin 0.00243200494; nonfinite 0 == 0 | True |
| 1 | 2 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 1 | 3 | T1 (serving) | row 0.000248903611 < 0.0052; margin 0.00495109639; nonfinite 0 == 0 | True |
| 1 | 3 | T2 (serving) | row 0.000162693189 < 0.0052; margin 0.00503730681; nonfinite 0 == 0 | True |
| 1 | 3 | T3 (serving) | row 0.000147872658 < 0.0052; margin 0.00505212734; nonfinite 0 == 0 | True |
| 1 | 3 | T4 (serving) | row 0.000350752879 < 0.0052; margin 0.00484924712; nonfinite 0 == 0 | True |
| 1 | 3 | T5 (serving) | row 0.00190766774 < 0.0052; margin 0.00329233226; nonfinite 0 == 0 | True |
| 1 | 3 | T6 (serving) | row 0.000268585103 < 0.0052; margin 0.0049314149; nonfinite 0 == 0 | True |
| 1 | 3 | T7 (serving) | row 0.000192762794 < 0.0052; margin 0.00500723721; nonfinite 0 == 0 | True |
| 1 | 3 | T8 (serving) | row 0.000814564171 < 0.0052; margin 0.00438543583; batch 0.000191882938 < 0.0012; margin 0.00100811706; nonfinite 0 == 0 | True |
| 1 | 3 | T16 (serving) | row 0.000508268604 < 0.0052; margin 0.0046917314; batch 0.000139210775 < 0.0012; margin 0.00106078922; nonfinite 0 == 0 | True |
| 1 | 3 | T17 (serving) | row 0.000621133077 < 0.0052; margin 0.00457886692; batch 0.000216090211 < 0.0012; margin 0.000983909789; nonfinite 0 == 0 | True |
| 1 | 3 | T32 (serving) | row 0.000425450158 < 0.0052; margin 0.00477454984; batch 0.000201884184 < 0.0012; margin 0.000998115816; nonfinite 0 == 0 | True |
| 1 | 3 | T128 (serving) | row 0.00174675945 < 0.0052; margin 0.00345324055; batch 0.000211464858 < 0.0012; margin 0.000988535142; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 1 | 3 | T256 (serving) | row 0.000867809771 < 0.0052; margin 0.00433219023; batch 0.000181971943 < 0.0012; margin 0.00101802806; nonfinite 0 == 0 | True |
| 1 | 3 | T385 (serving) | row 0.00188867932 < 0.0052; margin 0.00331132068; batch 0.000201539379 < 0.0012; margin 0.000998460621; nonfinite 0 == 0 | True |
| 1 | 3 | T400 (serving) | row 0.0065727164 < 0.0052; margin -0.0013727164; batch 0.00035004564 < 0.0012; margin 0.00084995436; nonfinite 0 == 0 | False |
| 1 | 3 | T<8 pooled (serving) | batch 0.000198484239 < 0.001; margin 0.000801515761; rows 28 == 28 | True |
| 1 | 3 | iso32 (serving) | row 0.00135082061 < 0.0052; margin 0.00384917939; batch 0.000325067869 < 0.0012; margin 0.000874932131; expert 0.00135082061 < 0.0028; margin 0.00144917939; nonfinite 0 == 0 | True |
| 1 | 3 | iso128 (serving) | row 0.00231019222 < 0.0052; margin 0.00288980778; batch 0.000288444468 < 0.0012; margin 0.000911555532; expert 0.0011871455 < 0.0028; margin 0.0016128545; nonfinite 0 == 0 | True |
| 1 | 3 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 1 | 4 | T1 (serving) | row 0.000461334542 < 0.0052; margin 0.00473866546; nonfinite 0 == 0 | True |
| 1 | 4 | T2 (serving) | row 7.96442249e-05 < 0.0052; margin 0.00512035578; nonfinite 0 == 0 | True |
| 1 | 4 | T3 (serving) | row 0.000226957525 < 0.0052; margin 0.00497304247; nonfinite 0 == 0 | True |
| 1 | 4 | T4 (serving) | row 0.0019842641 < 0.0052; margin 0.0032157359; nonfinite 0 == 0 | True |
| 1 | 4 | T5 (serving) | row 0.000655691466 < 0.0052; margin 0.00454430853; nonfinite 0 == 0 | True |
| 1 | 4 | T6 (serving) | row 0.000260011288 < 0.0052; margin 0.00493998871; nonfinite 0 == 0 | True |
| 1 | 4 | T7 (serving) | row 0.000465342334 < 0.0052; margin 0.00473465767; nonfinite 0 == 0 | True |
| 1 | 4 | T8 (serving) | row 0.000668857817 < 0.0052; margin 0.00453114218; batch 0.00018922005 < 0.0012; margin 0.00101077995; nonfinite 0 == 0 | True |
| 1 | 4 | T16 (serving) | row 0.000597281502 < 0.0052; margin 0.0046027185; batch 0.000185357495 < 0.0012; margin 0.0010146425; nonfinite 0 == 0 | True |
| 1 | 4 | T17 (serving) | row 0.000810284088 < 0.0052; margin 0.00438971591; batch 0.000349950102 < 0.0012; margin 0.000850049898; nonfinite 0 == 0 | True |
| 1 | 4 | T32 (serving) | row 0.000669135948 < 0.0052; margin 0.00453086405; batch 0.000190992475 < 0.0012; margin 0.00100900752; nonfinite 0 == 0 | True |
| 1 | 4 | T128 (serving) | row 0.00128259018 < 0.0052; margin 0.00391740982; batch 0.000216691082 < 0.0012; margin 0.000983308918; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 1 | 4 | T256 (serving) | row 0.00124264386 < 0.0052; margin 0.00395735614; batch 0.000204561543 < 0.0012; margin 0.000995438457; nonfinite 0 == 0 | True |
| 1 | 4 | T385 (serving) | row 0.00109134286 < 0.0052; margin 0.00410865714; batch 0.000199382555 < 0.0012; margin 0.00100061745; nonfinite 0 == 0 | True |
| 1 | 4 | T400 (serving) | row 0.00414431391 < 0.0052; margin 0.00105568609; batch 0.000269238125 < 0.0012; margin 0.000930761875; nonfinite 0 == 0 | True |
| 1 | 4 | T<8 pooled (serving) | batch 0.000263199673 < 0.001; margin 0.000736800327; rows 28 == 28 | True |
| 1 | 4 | iso32 (serving) | row 0.000707873933 < 0.0052; margin 0.00449212607; batch 0.000198358906 < 0.0012; margin 0.00100164109; expert 0.000707873933 < 0.0028; margin 0.00209212607; nonfinite 0 == 0 | True |
| 1 | 4 | iso128 (serving) | row 0.00132736431 < 0.0052; margin 0.00387263569; batch 0.000227175505 < 0.0012; margin 0.000972824495; expert 0.000667169281 < 0.0028; margin 0.00213283072; nonfinite 0 == 0 | True |
| 1 | 4 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 1 | 5 | T1 (serving) | row 0.000408722905 < 0.0052; margin 0.00479127709; nonfinite 0 == 0 | True |
| 1 | 5 | T2 (serving) | row 0.000288742549 < 0.0052; margin 0.00491125745; nonfinite 0 == 0 | True |
| 1 | 5 | T3 (serving) | row 0.000373068489 < 0.0052; margin 0.00482693151; nonfinite 0 == 0 | True |
| 1 | 5 | T4 (serving) | row 0.000437649711 < 0.0052; margin 0.00476235029; nonfinite 0 == 0 | True |
| 1 | 5 | T5 (serving) | row 0.00061306521 < 0.0052; margin 0.00458693479; nonfinite 0 == 0 | True |
| 1 | 5 | T6 (serving) | row 0.000285768017 < 0.0052; margin 0.00491423198; nonfinite 0 == 0 | True |
| 1 | 5 | T7 (serving) | row 0.000346786185 < 0.0052; margin 0.00485321382; nonfinite 0 == 0 | True |
| 1 | 5 | T8 (serving) | row 0.00086134761 < 0.0052; margin 0.00433865239; batch 0.000218414144 < 0.0012; margin 0.000981585856; nonfinite 0 == 0 | True |
| 1 | 5 | T16 (serving) | row 0.000586464203 < 0.0052; margin 0.0046135358; batch 0.000294810972 < 0.0012; margin 0.000905189028; nonfinite 0 == 0 | True |
| 1 | 5 | T17 (serving) | row 0.000453474587 < 0.0052; margin 0.00474652541; batch 0.000165709965 < 0.0012; margin 0.00103429003; nonfinite 0 == 0 | True |
| 1 | 5 | T32 (serving) | row 0.000531699222 < 0.0052; margin 0.00466830078; batch 0.000204056205 < 0.0012; margin 0.000995943795; nonfinite 0 == 0 | True |
| 1 | 5 | T128 (serving) | row 0.000760792624 < 0.0052; margin 0.00443920738; batch 0.000199657974 < 0.0012; margin 0.00100034203; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 1 | 5 | T256 (serving) | row 0.00209077099 < 0.0052; margin 0.00310922901; batch 0.000231815544 < 0.0012; margin 0.000968184456; nonfinite 0 == 0 | True |
| 1 | 5 | T385 (serving) | row 0.00149471642 < 0.0052; margin 0.00370528358; batch 0.000204043759 < 0.0012; margin 0.000995956241; nonfinite 0 == 0 | True |
| 1 | 5 | T400 (serving) | row 0.00401734844 < 0.0052; margin 0.00118265156; batch 0.000284623337 < 0.0012; margin 0.000915376663; nonfinite 0 == 0 | True |
| 1 | 5 | T<8 pooled (serving) | batch 0.000216384761 < 0.001; margin 0.000783615239; rows 28 == 28 | True |
| 1 | 5 | iso32 (serving) | row 0.000460934363 < 0.0052; margin 0.00473906564; batch 0.000147881775 < 0.0012; margin 0.00105211823; expert 0.000460934363 < 0.0028; margin 0.00233906564; nonfinite 0 == 0 | True |
| 1 | 5 | iso128 (serving) | row 0.000957613372 < 0.0052; margin 0.00424238663; batch 0.00020657909 < 0.0012; margin 0.00099342091; expert 0.000488111393 < 0.0028; margin 0.00231188861; nonfinite 0 == 0 | True |
| 1 | 5 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 1 | 6 | T1 (serving) | row 0.000197047254 < 0.0052; margin 0.00500295275; nonfinite 0 == 0 | True |
| 1 | 6 | T2 (serving) | row 0.000250937581 < 0.0052; margin 0.00494906242; nonfinite 0 == 0 | True |
| 1 | 6 | T3 (serving) | row 9.43422992e-05 < 0.0052; margin 0.0051056577; nonfinite 0 == 0 | True |
| 1 | 6 | T4 (serving) | row 0.000588728992 < 0.0052; margin 0.00461127101; nonfinite 0 == 0 | True |
| 1 | 6 | T5 (serving) | row 0.000426093598 < 0.0052; margin 0.0047739064; nonfinite 0 == 0 | True |
| 1 | 6 | T6 (serving) | row 0.000230576383 < 0.0052; margin 0.00496942362; nonfinite 0 == 0 | True |
| 1 | 6 | T7 (serving) | row 0.000694886148 < 0.0052; margin 0.00450511385; nonfinite 0 == 0 | True |
| 1 | 6 | T8 (serving) | row 0.000360228941 < 0.0052; margin 0.00483977106; batch 0.00017804102 < 0.0012; margin 0.00102195898; nonfinite 0 == 0 | True |
| 1 | 6 | T16 (serving) | row 0.000288055402 < 0.0052; margin 0.0049119446; batch 0.00015309141 < 0.0012; margin 0.00104690859; nonfinite 0 == 0 | True |
| 1 | 6 | T17 (serving) | row 0.000474411176 < 0.0052; margin 0.00472558882; batch 0.000215235 < 0.0012; margin 0.000984765; nonfinite 0 == 0 | True |
| 1 | 6 | T32 (serving) | row 0.00061147037 < 0.0052; margin 0.00458852963; batch 0.000239276816 < 0.0012; margin 0.000960723184; nonfinite 0 == 0 | True |
| 1 | 6 | T128 (serving) | row 0.000916439913 < 0.0052; margin 0.00428356009; batch 0.000209555128 < 0.0012; margin 0.000990444872; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 1 | 6 | T256 (serving) | row 0.00486961664 < 0.0052; margin 0.000330383358; batch 0.000284668491 < 0.0012; margin 0.000915331509; nonfinite 0 == 0 | True |
| 1 | 6 | T385 (serving) | row 0.00192983599 < 0.0052; margin 0.00327016401; batch 0.000194241549 < 0.0012; margin 0.00100575845; nonfinite 0 == 0 | True |
| 1 | 6 | T400 (serving) | row 0.00676060848 < 0.0052; margin -0.00156060848; batch 0.000382359078 < 0.0012; margin 0.000817640922; nonfinite 0 == 0 | False |
| 1 | 6 | T<8 pooled (serving) | batch 0.000178413628 < 0.001; margin 0.000821586372; rows 28 == 28 | True |
| 1 | 6 | iso32 (serving) | row 0.000861401468 < 0.0052; margin 0.00433859853; batch 0.000291194672 < 0.0012; margin 0.000908805328; expert 0.000861401468 < 0.0028; margin 0.00193859853; nonfinite 0 == 0 | True |
| 1 | 6 | iso128 (serving) | row 0.00143507376 < 0.0052; margin 0.00376492624; batch 0.000303649056 < 0.0012; margin 0.000896350944; expert 0.00099271487 < 0.0028; margin 0.00180728513; nonfinite 0 == 0 | True |
| 1 | 6 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 1 | 7 | T1 (serving) | row 0.00014855024 < 0.0052; margin 0.00505144976; nonfinite 0 == 0 | True |
| 1 | 7 | T2 (serving) | row 0.000143574895 < 0.0052; margin 0.00505642511; nonfinite 0 == 0 | True |
| 1 | 7 | T3 (serving) | row 0.000148036233 < 0.0052; margin 0.00505196377; nonfinite 0 == 0 | True |
| 1 | 7 | T4 (serving) | row 0.00023071071 < 0.0052; margin 0.00496928929; nonfinite 0 == 0 | True |
| 1 | 7 | T5 (serving) | row 0.000252833557 < 0.0052; margin 0.00494716644; nonfinite 0 == 0 | True |
| 1 | 7 | T6 (serving) | row 0.000144384383 < 0.0052; margin 0.00505561562; nonfinite 0 == 0 | True |
| 1 | 7 | T7 (serving) | row 0.000233518529 < 0.0052; margin 0.00496648147; nonfinite 0 == 0 | True |
| 1 | 7 | T8 (serving) | row 0.00151469694 < 0.0052; margin 0.00368530306; batch 0.000271377006 < 0.0012; margin 0.000928622994; nonfinite 0 == 0 | True |
| 1 | 7 | T16 (serving) | row 0.000520333778 < 0.0052; margin 0.00467966622; batch 0.00019104156 < 0.0012; margin 0.00100895844; nonfinite 0 == 0 | True |
| 1 | 7 | T17 (serving) | row 0.000488765246 < 0.0052; margin 0.00471123475; batch 0.000174606328 < 0.0012; margin 0.00102539367; nonfinite 0 == 0 | True |
| 1 | 7 | T32 (serving) | row 0.00074386869 < 0.0052; margin 0.00445613131; batch 0.000151712435 < 0.0012; margin 0.00104828757; nonfinite 0 == 0 | True |
| 1 | 7 | T128 (serving) | row 0.00106414003 < 0.0052; margin 0.00413585997; batch 0.000186825817 < 0.0012; margin 0.00101317418; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 1 | 7 | T256 (serving) | row 0.00385696753 < 0.0052; margin 0.00134303247; batch 0.000249850444 < 0.0012; margin 0.000950149556; nonfinite 0 == 0 | True |
| 1 | 7 | T385 (serving) | row 0.000963636417 < 0.0052; margin 0.00423636358; batch 0.000199780312 < 0.0012; margin 0.00100021969; nonfinite 0 == 0 | True |
| 1 | 7 | T400 (serving) | row 0.00121711751 < 0.0052; margin 0.00398288249; batch 0.000189491308 < 0.0012; margin 0.00101050869; nonfinite 0 == 0 | True |
| 1 | 7 | T<8 pooled (serving) | batch 0.000136213838 < 0.001; margin 0.000863786162; rows 28 == 28 | True |
| 1 | 7 | iso32 (serving) | row 0.000719582046 < 0.0052; margin 0.00448041795; batch 0.00021927034 < 0.0012; margin 0.00098072966; expert 0.000719582046 < 0.0028; margin 0.00208041795; nonfinite 0 == 0 | True |
| 1 | 7 | iso128 (serving) | row 0.000641542394 < 0.0052; margin 0.00455845761; batch 0.000223162852 < 0.0012; margin 0.000976837148; expert 0.000371751119 < 0.0028; margin 0.00242824888; nonfinite 0 == 0 | True |
| 1 | 7 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 2 | 0 | T1 (serving) | row 0.000475449108 < 0.0052; margin 0.00472455089; nonfinite 0 == 0 | True |
| 2 | 0 | T2 (serving) | row 0.000254462624 < 0.0052; margin 0.00494553738; nonfinite 0 == 0 | True |
| 2 | 0 | T3 (serving) | row 0.000522821859 < 0.0052; margin 0.00467717814; nonfinite 0 == 0 | True |
| 2 | 0 | T4 (serving) | row 0.000490923896 < 0.0052; margin 0.0047090761; nonfinite 0 == 0 | True |
| 2 | 0 | T5 (serving) | row 0.000566492195 < 0.0052; margin 0.00463350781; nonfinite 0 == 0 | True |
| 2 | 0 | T6 (serving) | row 0.0007689751 < 0.0052; margin 0.0044310249; nonfinite 0 == 0 | True |
| 2 | 0 | T7 (serving) | row 0.000645602836 < 0.0052; margin 0.00455439716; nonfinite 0 == 0 | True |
| 2 | 0 | T8 (serving) | row 0.000440535351 < 0.0052; margin 0.00475946465; batch 0.000350911912 < 0.0012; margin 0.000849088088; nonfinite 0 == 0 | True |
| 2 | 0 | T16 (serving) | row 0.0008056682 < 0.0052; margin 0.0043943318; batch 0.000342454848 < 0.0012; margin 0.000857545152; nonfinite 0 == 0 | True |
| 2 | 0 | T17 (serving) | row 0.000843184703 < 0.0052; margin 0.0043568153; batch 0.000373398687 < 0.0012; margin 0.000826601313; nonfinite 0 == 0 | True |
| 2 | 0 | T32 (serving) | row 0.000868902916 < 0.0052; margin 0.00433109708; batch 0.000371852626 < 0.0012; margin 0.000828147374; nonfinite 0 == 0 | True |
| 2 | 0 | T128 (serving) | row 0.0016718124 < 0.0052; margin 0.0035281876; batch 0.000400662227 < 0.0012; margin 0.000799337773; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 2 | 0 | T256 (serving) | row 0.001413099 < 0.0052; margin 0.003786901; batch 0.000406930623 < 0.0012; margin 0.000793069377; nonfinite 0 == 0 | True |
| 2 | 0 | T385 (serving) | row 0.00253614555 < 0.0052; margin 0.00266385445; batch 0.000442001354 < 0.0012; margin 0.000757998646; nonfinite 0 == 0 | True |
| 2 | 0 | T400 (serving) | row 0.00597752835 < 0.0052; margin -0.000777528354; batch 0.000534153875 < 0.0012; margin 0.000665846125; nonfinite 0 == 0 | False |
| 2 | 0 | T<8 pooled (serving) | batch 0.00040731649 < 0.001; margin 0.00059268351; rows 28 == 28 | True |
| 2 | 0 | iso32 (serving) | row 0.000654581062 < 0.0052; margin 0.00454541894; batch 0.000300283118 < 0.0012; margin 0.000899716882; expert 0.000654581062 < 0.0028; margin 0.00214541894; nonfinite 0 == 0 | True |
| 2 | 0 | iso128 (serving) | row 0.00106490589 < 0.0052; margin 0.00413509411; batch 0.00033395679 < 0.0012; margin 0.00086604321; expert 0.000769435083 < 0.0028; margin 0.00203056492; nonfinite 0 == 0 | True |
| 2 | 0 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 2 | 1 | T1 (forced only) | row 0.000127825105 < 0.0052; margin 0.00507217489; nonfinite 0 == 0 | True |
| 2 | 1 | T2 (forced only) | row 0.000576352591 < 0.0052; margin 0.00462364741; nonfinite 0 == 0 | True |
| 2 | 1 | T3 (forced only) | row 0.000582802737 < 0.0052; margin 0.00461719726; nonfinite 0 == 0 | True |
| 2 | 1 | T4 (forced only) | row 0.00059480546 < 0.0052; margin 0.00460519454; nonfinite 0 == 0 | True |
| 2 | 1 | T5 (forced only) | row 0.000612556529 < 0.0052; margin 0.00458744347; nonfinite 0 == 0 | True |
| 2 | 1 | T6 (forced only) | row 0.000580237126 < 0.0052; margin 0.00461976287; nonfinite 0 == 0 | True |
| 2 | 1 | T7 (forced only) | row 0.000761831736 < 0.0052; margin 0.00443816826; nonfinite 0 == 0 | True |
| 2 | 1 | T8 (forced only) | row 0.000547921921 < 0.0052; margin 0.00465207808; batch 0.000393835337 < 0.0012; margin 0.000806164663; nonfinite 0 == 0 | True |
| 2 | 1 | T16 (serving) | row 0.00114630502 < 0.0052; margin 0.00405369498; batch 0.000440521496 < 0.0012; margin 0.000759478504; nonfinite 0 == 0 | True |
| 2 | 1 | T17 (forced only) | row 0.000776562921 < 0.0052; margin 0.00442343708; batch 0.000398693201 < 0.0012; margin 0.000801306799; nonfinite 0 == 0 | True |
| 2 | 1 | T32 (forced only) | row 0.00393884244 < 0.0052; margin 0.00126115756; batch 0.000788546377 < 0.0012; margin 0.000411453623; nonfinite 0 == 0 | True |
| 2 | 1 | T128 (serving) | row 0.00567345443 < 0.0052; margin -0.000473454433; batch 0.000853726656 < 0.0012; margin 0.000346273344; nonfinite 0 == 0; touched_local_experts 32 == 32 | False |
| 2 | 1 | T256 (forced only) | row 0.00664587903 < 0.0052; margin -0.00144587903; batch 0.000665781991 < 0.0012; margin 0.000534218009; nonfinite 0 == 0 | False |
| 2 | 1 | T385 (forced only) | row 0.00173776071 < 0.0052; margin 0.00346223929; batch 0.00047327941 < 0.0012; margin 0.00072672059; nonfinite 0 == 0 | True |
| 2 | 1 | T400 (forced only) | row 0.00249338301 < 0.0052; margin 0.00270661699; batch 0.000481282836 < 0.0012; margin 0.000718717164; nonfinite 0 == 0 | True |
| 2 | 1 | T<8 pooled (forced only) | batch 0.000404092214 < 0.001; margin 0.000595907786; rows 28 == 28 | True |
| 2 | 1 | iso32 (serving) | row 0.00146385071 < 0.0052; margin 0.00373614929; batch 0.000469869789 < 0.0012; margin 0.000730130211; expert 0.00146385071 < 0.0028; margin 0.00133614929; nonfinite 0 == 0 | True |
| 2 | 1 | iso128 (serving) | row 0.00214412488 < 0.0052; margin 0.00305587512; batch 0.000430999568 < 0.0012; margin 0.000769000432; expert 0.00108062964 < 0.0028; margin 0.00171937036; nonfinite 0 == 0 | True |
| 2 | 1 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 2 | 2 | T1 (forced only) | row 0.000191818375 < 0.0052; margin 0.00500818163; nonfinite 0 == 0 | True |
| 2 | 2 | T2 (forced only) | row 0.000145353979 < 0.0052; margin 0.00505464602; nonfinite 0 == 0 | True |
| 2 | 2 | T3 (forced only) | row 0.000561233953 < 0.0052; margin 0.00463876605; nonfinite 0 == 0 | True |
| 2 | 2 | T4 (forced only) | row 0.000915055231 < 0.0052; margin 0.00428494477; nonfinite 0 == 0 | True |
| 2 | 2 | T5 (forced only) | row 0.000622089498 < 0.0052; margin 0.0045779105; nonfinite 0 == 0 | True |
| 2 | 2 | T6 (forced only) | row 0.000705557863 < 0.0052; margin 0.00449444214; nonfinite 0 == 0 | True |
| 2 | 2 | T7 (forced only) | row 0.00110371083 < 0.0052; margin 0.00409628917; nonfinite 0 == 0 | True |
| 2 | 2 | T8 (forced only) | row 0.000525038742 < 0.0052; margin 0.00467496126; batch 0.000402830096 < 0.0012; margin 0.000797169904; nonfinite 0 == 0 | True |
| 2 | 2 | T16 (serving) | row 0.000539819302 < 0.0052; margin 0.0046601807; batch 0.00033775405 < 0.0012; margin 0.00086224595; nonfinite 0 == 0 | True |
| 2 | 2 | T17 (forced only) | row 0.000933683162 < 0.0052; margin 0.00426631684; batch 0.000405272953 < 0.0012; margin 0.000794727047; nonfinite 0 == 0 | True |
| 2 | 2 | T32 (forced only) | row 0.0035463582 < 0.0052; margin 0.0016536418; batch 0.000766118727 < 0.0012; margin 0.000433881273; nonfinite 0 == 0 | True |
| 2 | 2 | T128 (serving) | row 0.000826389965 < 0.0052; margin 0.00437361004; batch 0.00040674081 < 0.0012; margin 0.00079325919; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 2 | 2 | T256 (forced only) | row 0.00468744967 < 0.0052; margin 0.000512550331; batch 0.000604400475 < 0.0012; margin 0.000595599525; nonfinite 0 == 0 | True |
| 2 | 2 | T385 (forced only) | row 0.00381773693 < 0.0052; margin 0.00138226307; batch 0.00049498119 < 0.0012; margin 0.00070501881; nonfinite 0 == 0 | True |
| 2 | 2 | T400 (forced only) | row 0.00398037879 < 0.0052; margin 0.00121962121; batch 0.000502387674 < 0.0012; margin 0.000697612326; nonfinite 0 == 0 | True |
| 2 | 2 | T<8 pooled (forced only) | batch 0.000484219977 < 0.001; margin 0.000515780023; rows 28 == 28 | True |
| 2 | 2 | iso32 (serving) | row 0.00129213766 < 0.0052; margin 0.00390786234; batch 0.000452225413 < 0.0012; margin 0.000747774587; expert 0.00129213766 < 0.0028; margin 0.00150786234; nonfinite 0 == 0 | True |
| 2 | 2 | iso128 (serving) | row 0.00185741996 < 0.0052; margin 0.00334258004; batch 0.000408674531 < 0.0012; margin 0.000791325469; expert 0.000935883886 < 0.0028; margin 0.00186411611; nonfinite 0 == 0 | True |
| 2 | 2 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 2 | 3 | T1 (serving) | row 0.000446815656 < 0.0052; margin 0.00475318434; nonfinite 0 == 0 | True |
| 2 | 3 | T2 (serving) | row 0.00050563884 < 0.0052; margin 0.00469436116; nonfinite 0 == 0 | True |
| 2 | 3 | T3 (serving) | row 0.000406944012 < 0.0052; margin 0.00479305599; nonfinite 0 == 0 | True |
| 2 | 3 | T4 (serving) | row 0.000618508702 < 0.0052; margin 0.0045814913; nonfinite 0 == 0 | True |
| 2 | 3 | T5 (serving) | row 0.000572937608 < 0.0052; margin 0.00462706239; nonfinite 0 == 0 | True |
| 2 | 3 | T6 (serving) | row 0.000584787621 < 0.0052; margin 0.00461521238; nonfinite 0 == 0 | True |
| 2 | 3 | T7 (serving) | row 0.000641968797 < 0.0052; margin 0.0045580312; nonfinite 0 == 0 | True |
| 2 | 3 | T8 (serving) | row 0.000719791787 < 0.0052; margin 0.00448020821; batch 0.000445286468 < 0.0012; margin 0.000754713532; nonfinite 0 == 0 | True |
| 2 | 3 | T16 (serving) | row 0.00109809325 < 0.0052; margin 0.00410190675; batch 0.000392445787 < 0.0012; margin 0.000807554213; nonfinite 0 == 0 | True |
| 2 | 3 | T17 (serving) | row 0.000618114869 < 0.0052; margin 0.00458188513; batch 0.000349014674 < 0.0012; margin 0.000850985326; nonfinite 0 == 0 | True |
| 2 | 3 | T32 (serving) | row 0.00118315302 < 0.0052; margin 0.00401684698; batch 0.000382480311 < 0.0012; margin 0.000817519689; nonfinite 0 == 0 | True |
| 2 | 3 | T128 (serving) | row 0.00343021823 < 0.0052; margin 0.00176978177; batch 0.00049736271 < 0.0012; margin 0.00070263729; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 2 | 3 | T256 (serving) | row 0.00405181048 < 0.0052; margin 0.00114818952; batch 0.000485043359 < 0.0012; margin 0.000714956641; nonfinite 0 == 0 | True |
| 2 | 3 | T385 (serving) | row 0.00105316264 < 0.0052; margin 0.00414683736; batch 0.000390682991 < 0.0012; margin 0.000809317009; nonfinite 0 == 0 | True |
| 2 | 3 | T400 (serving) | row 0.00148420349 < 0.0052; margin 0.00371579651; batch 0.000396270359 < 0.0012; margin 0.000803729641; nonfinite 0 == 0 | True |
| 2 | 3 | T<8 pooled (serving) | batch 0.000405936015 < 0.001; margin 0.000594063985; rows 28 == 28 | True |
| 2 | 3 | iso32 (serving) | row 0.0015855906 < 0.0052; margin 0.0036144094; batch 0.000480650858 < 0.0012; margin 0.000719349142; expert 0.0015855906 < 0.0028; margin 0.0012144094; nonfinite 0 == 0 | True |
| 2 | 3 | iso128 (serving) | row 0.00192878754 < 0.0052; margin 0.00327121246; batch 0.000443863832 < 0.0012; margin 0.000756136168; expert 0.0011595327 < 0.0028; margin 0.0016404673; nonfinite 0 == 0 | True |
| 2 | 3 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 2 | 4 | T1 (forced only) | row 0.000335772772 < 0.0052; margin 0.00486422723; nonfinite 0 == 0 | True |
| 2 | 4 | T2 (forced only) | row 0.000430185356 < 0.0052; margin 0.00476981464; nonfinite 0 == 0 | True |
| 2 | 4 | T3 (forced only) | row 0.00109740219 < 0.0052; margin 0.00410259781; nonfinite 0 == 0 | True |
| 2 | 4 | T4 (forced only) | row 0.000372715103 < 0.0052; margin 0.0048272849; nonfinite 0 == 0 | True |
| 2 | 4 | T5 (forced only) | row 0.000893286931 < 0.0052; margin 0.00430671307; nonfinite 0 == 0 | True |
| 2 | 4 | T6 (forced only) | row 0.000804718723 < 0.0052; margin 0.00439528128; nonfinite 0 == 0 | True |
| 2 | 4 | T7 (forced only) | row 0.000809000798 < 0.0052; margin 0.0043909992; nonfinite 0 == 0 | True |
| 2 | 4 | T8 (forced only) | row 0.000500331464 < 0.0052; margin 0.00469966854; batch 0.000318062177 < 0.0012; margin 0.000881937823; nonfinite 0 == 0 | True |
| 2 | 4 | T16 (serving) | row 0.00094842239 < 0.0052; margin 0.00425157761; batch 0.000404581472 < 0.0012; margin 0.000795418528; nonfinite 0 == 0 | True |
| 2 | 4 | T17 (forced only) | row 0.000972001475 < 0.0052; margin 0.00422799853; batch 0.000482706756 < 0.0012; margin 0.000717293244; nonfinite 0 == 0 | True |
| 2 | 4 | T32 (forced only) | row 0.000954289623 < 0.0052; margin 0.00424571038; batch 0.000423059557 < 0.0012; margin 0.000776940443; nonfinite 0 == 0 | True |
| 2 | 4 | T128 (serving) | row 0.00152643145 < 0.0052; margin 0.00367356855; batch 0.000432923919 < 0.0012; margin 0.000767076081; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 2 | 4 | T256 (forced only) | row 0.00448866106 < 0.0052; margin 0.000711338942; batch 0.000533488542 < 0.0012; margin 0.000666511458; nonfinite 0 == 0 | True |
| 2 | 4 | T385 (forced only) | row 0.00407622151 < 0.0052; margin 0.00112377849; batch 0.000487685826 < 0.0012; margin 0.000712314174; nonfinite 0 == 0 | True |
| 2 | 4 | T400 (forced only) | row 0.00567110086 < 0.0052; margin -0.000471100859; batch 0.000700215859 < 0.0012; margin 0.000499784141; nonfinite 0 == 0 | False |
| 2 | 4 | T<8 pooled (forced only) | batch 0.000538116449 < 0.001; margin 0.000461883551; rows 28 == 28 | True |
| 2 | 4 | iso32 (serving) | row 0.000704523992 < 0.0052; margin 0.00449547601; batch 0.000293189018 < 0.0012; margin 0.000906810982; expert 0.000704523992 < 0.0028; margin 0.00209547601; nonfinite 0 == 0 | True |
| 2 | 4 | iso128 (serving) | row 0.00371446605 < 0.0052; margin 0.00148553395; batch 0.000514860776 < 0.0012; margin 0.000685139224; expert 0.00183137054 < 0.0028; margin 0.000968629465; nonfinite 0 == 0 | True |
| 2 | 4 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 2 | 5 | T1 (forced only) | row 0.000835134631 < 0.0052; margin 0.00436486537; nonfinite 0 == 0 | True |
| 2 | 5 | T2 (forced only) | row 0.000302795598 < 0.0052; margin 0.0048972044; nonfinite 0 == 0 | True |
| 2 | 5 | T3 (forced only) | row 0.000601106461 < 0.0052; margin 0.00459889354; nonfinite 0 == 0 | True |
| 2 | 5 | T4 (forced only) | row 0.000659562478 < 0.0052; margin 0.00454043752; nonfinite 0 == 0 | True |
| 2 | 5 | T5 (forced only) | row 0.000645079867 < 0.0052; margin 0.00455492013; nonfinite 0 == 0 | True |
| 2 | 5 | T6 (forced only) | row 0.00155839867 < 0.0052; margin 0.00364160133; nonfinite 0 == 0 | True |
| 2 | 5 | T7 (forced only) | row 0.000956516909 < 0.0052; margin 0.00424348309; nonfinite 0 == 0 | True |
| 2 | 5 | T8 (forced only) | row 0.000736358031 < 0.0052; margin 0.00446364197; batch 0.000487457367 < 0.0012; margin 0.000712542633; nonfinite 0 == 0 | True |
| 2 | 5 | T16 (serving) | row 0.000747348768 < 0.0052; margin 0.00445265123; batch 0.000440351626 < 0.0012; margin 0.000759648374; nonfinite 0 == 0 | True |
| 2 | 5 | T17 (forced only) | row 0.000941515676 < 0.0052; margin 0.00425848432; batch 0.000401273189 < 0.0012; margin 0.000798726811; nonfinite 0 == 0 | True |
| 2 | 5 | T32 (forced only) | row 0.00142030965 < 0.0052; margin 0.00377969035; batch 0.000501824507 < 0.0012; margin 0.000698175493; nonfinite 0 == 0 | True |
| 2 | 5 | T128 (serving) | row 0.00261948566 < 0.0052; margin 0.00258051434; batch 0.000492170713 < 0.0012; margin 0.000707829287; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 2 | 5 | T256 (forced only) | row 0.00256622441 < 0.0052; margin 0.00263377559; batch 0.000476128678 < 0.0012; margin 0.000723871322; nonfinite 0 == 0 | True |
| 2 | 5 | T385 (forced only) | row 0.00289537498 < 0.0052; margin 0.00230462502; batch 0.000495232293 < 0.0012; margin 0.000704767707; nonfinite 0 == 0 | True |
| 2 | 5 | T400 (forced only) | row 0.00395325577 < 0.0052; margin 0.00124674423; batch 0.000507038515 < 0.0012; margin 0.000692961485; nonfinite 0 == 0 | True |
| 2 | 5 | T<8 pooled (forced only) | batch 0.000514814683 < 0.001; margin 0.000485185317; rows 28 == 28 | True |
| 2 | 5 | iso32 (serving) | row 0.00174283851 < 0.0052; margin 0.00345716149; batch 0.000411854772 < 0.0012; margin 0.000788145228; expert 0.00174283851 < 0.0028; margin 0.00105716149; nonfinite 0 == 0 | True |
| 2 | 5 | iso128 (serving) | row 0.00209876871 < 0.0052; margin 0.00310123129; batch 0.000504984856 < 0.0012; margin 0.000695015144; expert 0.00110622728 < 0.0028; margin 0.00169377272; nonfinite 0 == 0 | True |
| 2 | 5 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 2 | 6 | T1 (serving) | row 0.000161683125 < 0.0052; margin 0.00503831688; nonfinite 0 == 0 | True |
| 2 | 6 | T2 (serving) | row 0.00034776584 < 0.0052; margin 0.00485223416; nonfinite 0 == 0 | True |
| 2 | 6 | T3 (serving) | row 0.000221376579 < 0.0052; margin 0.00497862342; nonfinite 0 == 0 | True |
| 2 | 6 | T4 (serving) | row 0.000363553114 < 0.0052; margin 0.00483644689; nonfinite 0 == 0 | True |
| 2 | 6 | T5 (serving) | row 0.000791769857 < 0.0052; margin 0.00440823014; nonfinite 0 == 0 | True |
| 2 | 6 | T6 (serving) | row 0.000677123081 < 0.0052; margin 0.00452287692; nonfinite 0 == 0 | True |
| 2 | 6 | T7 (serving) | row 0.000774571514 < 0.0052; margin 0.00442542849; nonfinite 0 == 0 | True |
| 2 | 6 | T8 (serving) | row 0.00052595368 < 0.0052; margin 0.00467404632; batch 0.000355685417 < 0.0012; margin 0.000844314583; nonfinite 0 == 0 | True |
| 2 | 6 | T16 (serving) | row 0.000851965836 < 0.0052; margin 0.00434803416; batch 0.000386072873 < 0.0012; margin 0.000813927127; nonfinite 0 == 0 | True |
| 2 | 6 | T17 (serving) | row 0.00429430822 < 0.0052; margin 0.000905691776; batch 0.00102875869 < 0.0012; margin 0.000171241308; nonfinite 0 == 0 | True |
| 2 | 6 | T32 (serving) | row 0.000932824655 < 0.0052; margin 0.00426717535; batch 0.000411243964 < 0.0012; margin 0.000788756036; nonfinite 0 == 0 | True |
| 2 | 6 | T128 (serving) | row 0.00122419083 < 0.0052; margin 0.00397580917; batch 0.000400135994 < 0.0012; margin 0.000799864006; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 2 | 6 | T256 (serving) | row 0.00433471682 < 0.0052; margin 0.000865283182; batch 0.000539389999 < 0.0012; margin 0.000660610001; nonfinite 0 == 0 | True |
| 2 | 6 | T385 (serving) | row 0.0030809742 < 0.0052; margin 0.0021190258; batch 0.000434761478 < 0.0012; margin 0.000765238522; nonfinite 0 == 0 | True |
| 2 | 6 | T400 (serving) | row 0.00155644525 < 0.0052; margin 0.00364355475; batch 0.000432180068 < 0.0012; margin 0.000767819932; nonfinite 0 == 0 | True |
| 2 | 6 | T<8 pooled (serving) | batch 0.00039230101 < 0.001; margin 0.00060769899; rows 28 == 28 | True |
| 2 | 6 | iso32 (serving) | row 0.00243823459 < 0.0052; margin 0.00276176541; batch 0.000547682384 < 0.0012; margin 0.000652317616; expert 0.00243823459 < 0.0028; margin 0.000361765407; nonfinite 0 == 0 | True |
| 2 | 6 | iso128 (serving) | row 0.00165273622 < 0.0052; margin 0.00354726378; batch 0.000397886958 < 0.0012; margin 0.000802113042; expert 0.000884736621 < 0.0028; margin 0.00191526338; nonfinite 0 == 0 | True |
| 2 | 6 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 2 | 7 | T1 (forced only) | row 0.00057589876 < 0.0052; margin 0.00462410124; nonfinite 0 == 0 | True |
| 2 | 7 | T2 (forced only) | row 0.000216723808 < 0.0052; margin 0.00498327619; nonfinite 0 == 0 | True |
| 2 | 7 | T3 (forced only) | row 0.000537657161 < 0.0052; margin 0.00466234284; nonfinite 0 == 0 | True |
| 2 | 7 | T4 (forced only) | row 0.000555717659 < 0.0052; margin 0.00464428234; nonfinite 0 == 0 | True |
| 2 | 7 | T5 (forced only) | row 0.000582513796 < 0.0052; margin 0.0046174862; nonfinite 0 == 0 | True |
| 2 | 7 | T6 (forced only) | row 0.000644292059 < 0.0052; margin 0.00455570794; nonfinite 0 == 0 | True |
| 2 | 7 | T7 (forced only) | row 0.00111263118 < 0.0052; margin 0.00408736882; nonfinite 0 == 0 | True |
| 2 | 7 | T8 (forced only) | row 0.000958571922 < 0.0052; margin 0.00424142808; batch 0.000614689183 < 0.0012; margin 0.000585310817; nonfinite 0 == 0 | True |
| 2 | 7 | T16 (serving) | row 0.00104555761 < 0.0052; margin 0.00415444239; batch 0.000402235095 < 0.0012; margin 0.000797764905; nonfinite 0 == 0 | True |
| 2 | 7 | T17 (forced only) | row 0.000896594412 < 0.0052; margin 0.00430340559; batch 0.000405511818 < 0.0012; margin 0.000794488182; nonfinite 0 == 0 | True |
| 2 | 7 | T32 (forced only) | row 0.00117004043 < 0.0052; margin 0.00402995957; batch 0.000409359222 < 0.0012; margin 0.000790640778; nonfinite 0 == 0 | True |
| 2 | 7 | T128 (serving) | row 0.0016704499 < 0.0052; margin 0.0035295501; batch 0.000455747227 < 0.0012; margin 0.000744252773; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 2 | 7 | T256 (forced only) | row 0.00175083076 < 0.0052; margin 0.00344916924; batch 0.000429126982 < 0.0012; margin 0.000770873018; nonfinite 0 == 0 | True |
| 2 | 7 | T385 (forced only) | row 0.00622172202 < 0.0052; margin -0.00102172202; batch 0.000598125345 < 0.0012; margin 0.000601874655; nonfinite 0 == 0 | False |
| 2 | 7 | T400 (forced only) | row 0.00293720284 < 0.0052; margin 0.00226279716; batch 0.000457736808 < 0.0012; margin 0.000742263192; nonfinite 0 == 0 | True |
| 2 | 7 | T<8 pooled (forced only) | batch 0.000431042934 < 0.001; margin 0.000568957066; rows 28 == 28 | True |
| 2 | 7 | iso32 (serving) | row 0.000891978075 < 0.0052; margin 0.00430802193; batch 0.000312984937 < 0.0012; margin 0.000887015063; expert 0.000891978075 < 0.0028; margin 0.00190802193; nonfinite 0 == 0 | True |
| 2 | 7 | iso128 (serving) | row 0.00225123392 < 0.0052; margin 0.00294876608; batch 0.000448385315 < 0.0012; margin 0.000751614685; expert 0.00114465847 < 0.0028; margin 0.00165534153; nonfinite 0 == 0 | True |
| 2 | 7 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 31 | 0 | T1 (serving) | row 0.0002494374 < 0.0052; margin 0.0049505626; nonfinite 0 == 0 | True |
| 31 | 0 | T2 (serving) | row 0.000491817781 < 0.0052; margin 0.00470818222; nonfinite 0 == 0 | True |
| 31 | 0 | T3 (serving) | row 0.000735556357 < 0.0052; margin 0.00446444364; nonfinite 0 == 0 | True |
| 31 | 0 | T4 (serving) | row 0.00136112459 < 0.0052; margin 0.00383887541; nonfinite 0 == 0 | True |
| 31 | 0 | T5 (serving) | row 0.000909135095 < 0.0052; margin 0.0042908649; nonfinite 0 == 0 | True |
| 31 | 0 | T6 (serving) | row 0.000721604688 < 0.0052; margin 0.00447839531; nonfinite 0 == 0 | True |
| 31 | 0 | T7 (serving) | row 0.000767172125 < 0.0052; margin 0.00443282788; nonfinite 0 == 0 | True |
| 31 | 0 | T8 (serving) | row 0.000762444441 < 0.0052; margin 0.00443755556; batch 0.000533574464 < 0.0012; margin 0.000666425536; nonfinite 0 == 0 | True |
| 31 | 0 | T16 (serving) | row 0.000887628295 < 0.0052; margin 0.0043123717; batch 0.000483010223 < 0.0012; margin 0.000716989777; nonfinite 0 == 0 | True |
| 31 | 0 | T17 (serving) | row 0.00056409524 < 0.0052; margin 0.00463590476; batch 0.000403214866 < 0.0012; margin 0.000796785134; nonfinite 0 == 0 | True |
| 31 | 0 | T32 (serving) | row 0.00104509849 < 0.0052; margin 0.00415490151; batch 0.000510610249 < 0.0012; margin 0.000689389751; nonfinite 0 == 0 | True |
| 31 | 0 | T128 (serving) | row 0.00414926276 < 0.0052; margin 0.00105073724; batch 0.00059693448 < 0.0012; margin 0.00060306552; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 31 | 0 | T256 (serving) | row 0.00138208991 < 0.0052; margin 0.00381791009; batch 0.000483607262 < 0.0012; margin 0.000716392738; nonfinite 0 == 0 | True |
| 31 | 0 | T385 (serving) | row 0.00149080498 < 0.0052; margin 0.00370919502; batch 0.000483438701 < 0.0012; margin 0.000716561299; nonfinite 0 == 0 | True |
| 31 | 0 | T400 (serving) | row 0.00271281979 < 0.0052; margin 0.00248718021; batch 0.000483517474 < 0.0012; margin 0.000716482526; nonfinite 0 == 0 | True |
| 31 | 0 | T<8 pooled (serving) | batch 0.000503771367 < 0.001; margin 0.000496228633; rows 28 == 28 | True |
| 31 | 0 | iso32 (serving) | row 0.00141122741 < 0.0052; margin 0.00378877259; batch 0.0005590263 < 0.0012; margin 0.0006409737; expert 0.00141122741 < 0.0028; margin 0.00138877259; nonfinite 0 == 0 | True |
| 31 | 0 | iso128 (serving) | row 0.00131439468 < 0.0052; margin 0.00388560532; batch 0.000445248799 < 0.0012; margin 0.000754751201; expert 0.000742346172 < 0.0028; margin 0.00205765383; nonfinite 0 == 0 | True |
| 31 | 0 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 31 | 1 | T1 (forced only) | row 0.000871094656 < 0.0052; margin 0.00432890534; nonfinite 0 == 0 | True |
| 31 | 1 | T2 (forced only) | row 0.000299403816 < 0.0052; margin 0.00490059618; nonfinite 0 == 0 | True |
| 31 | 1 | T3 (forced only) | row 0.000528980924 < 0.0052; margin 0.00467101908; nonfinite 0 == 0 | True |
| 31 | 1 | T4 (forced only) | row 0.000583391304 < 0.0052; margin 0.0046166087; nonfinite 0 == 0 | True |
| 31 | 1 | T5 (forced only) | row 0.000703453351 < 0.0052; margin 0.00449654665; nonfinite 0 == 0 | True |
| 31 | 1 | T6 (forced only) | row 0.000795904883 < 0.0052; margin 0.00440409512; nonfinite 0 == 0 | True |
| 31 | 1 | T7 (forced only) | row 0.000966237184 < 0.0052; margin 0.00423376282; nonfinite 0 == 0 | True |
| 31 | 1 | T8 (forced only) | row 0.00119913567 < 0.0052; margin 0.00400086433; batch 0.000565507143 < 0.0012; margin 0.000634492857; nonfinite 0 == 0 | True |
| 31 | 1 | T16 (serving) | row 0.000923769181 < 0.0052; margin 0.00427623082; batch 0.000443856966 < 0.0012; margin 0.000756143034; nonfinite 0 == 0 | True |
| 31 | 1 | T17 (forced only) | row 0.00112236748 < 0.0052; margin 0.00407763252; batch 0.000569139202 < 0.0012; margin 0.000630860798; nonfinite 0 == 0 | True |
| 31 | 1 | T32 (forced only) | row 0.00522617776 < 0.0052; margin -2.61777638e-05; batch 0.000876584329 < 0.0012; margin 0.000323415671; nonfinite 0 == 0 | False |
| 31 | 1 | T128 (serving) | row 0.00295949828 < 0.0052; margin 0.00224050172; batch 0.000565408827 < 0.0012; margin 0.000634591173; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 31 | 1 | T256 (forced only) | row 0.00119205649 < 0.0052; margin 0.00400794351; batch 0.000495360102 < 0.0012; margin 0.000704639898; nonfinite 0 == 0 | True |
| 31 | 1 | T385 (forced only) | row 0.00281935858 < 0.0052; margin 0.00238064142; batch 0.000526964457 < 0.0012; margin 0.000673035543; nonfinite 0 == 0 | True |
| 31 | 1 | T400 (forced only) | row 0.004783377 < 0.0052; margin 0.000416623002; batch 0.000567923991 < 0.0012; margin 0.000632076009; nonfinite 0 == 0 | True |
| 31 | 1 | T<8 pooled (forced only) | batch 0.000517503572 < 0.001; margin 0.000482496428; rows 28 == 28 | True |
| 31 | 1 | iso32 (serving) | row 0.00147456274 < 0.0052; margin 0.00372543726; batch 0.00052855047 < 0.0012; margin 0.00067144953; expert 0.00147456274 < 0.0028; margin 0.00132543726; nonfinite 0 == 0 | True |
| 31 | 1 | iso128 (serving) | row 0.00269348558 < 0.0052; margin 0.00250651442; batch 0.000547668853 < 0.0012; margin 0.000652331147; expert 0.00137030694 < 0.0028; margin 0.00142969306; nonfinite 0 == 0 | True |
| 31 | 1 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 31 | 2 | T1 (forced only) | row 0.000671533071 < 0.0052; margin 0.00452846693; nonfinite 0 == 0 | True |
| 31 | 2 | T2 (forced only) | row 0.000765154664 < 0.0052; margin 0.00443484534; nonfinite 0 == 0 | True |
| 31 | 2 | T3 (forced only) | row 0.000456997869 < 0.0052; margin 0.00474300213; nonfinite 0 == 0 | True |
| 31 | 2 | T4 (forced only) | row 0.00064904375 < 0.0052; margin 0.00455095625; nonfinite 0 == 0 | True |
| 31 | 2 | T5 (forced only) | row 0.000705254885 < 0.0052; margin 0.00449474511; nonfinite 0 == 0 | True |
| 31 | 2 | T6 (forced only) | row 0.000714484387 < 0.0052; margin 0.00448551561; nonfinite 0 == 0 | True |
| 31 | 2 | T7 (forced only) | row 0.000617402294 < 0.0052; margin 0.00458259771; nonfinite 0 == 0 | True |
| 31 | 2 | T8 (forced only) | row 0.000667410555 < 0.0052; margin 0.00453258945; batch 0.000416892303 < 0.0012; margin 0.000783107697; nonfinite 0 == 0 | True |
| 31 | 2 | T16 (serving) | row 0.00105803471 < 0.0052; margin 0.00414196529; batch 0.000520387129 < 0.0012; margin 0.000679612871; nonfinite 0 == 0 | True |
| 31 | 2 | T17 (forced only) | row 0.000727245737 < 0.0052; margin 0.00447275426; batch 0.000482309087 < 0.0012; margin 0.000717690913; nonfinite 0 == 0 | True |
| 31 | 2 | T32 (forced only) | row 0.000908744841 < 0.0052; margin 0.00429125516; batch 0.000444326635 < 0.0012; margin 0.000755673365; nonfinite 0 == 0 | True |
| 31 | 2 | T128 (serving) | row 0.00468760055 < 0.0052; margin 0.000512399452; batch 0.000647752457 < 0.0012; margin 0.000552247543; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 31 | 2 | T256 (forced only) | row 0.00358964182 < 0.0052; margin 0.00161035818; batch 0.000505984944 < 0.0012; margin 0.000694015056; nonfinite 0 == 0 | True |
| 31 | 2 | T385 (forced only) | row 0.00424927874 < 0.0052; margin 0.000950721256; batch 0.000506082103 < 0.0012; margin 0.000693917897; nonfinite 0 == 0 | True |
| 31 | 2 | T400 (forced only) | row 0.00431655632 < 0.0052; margin 0.00088344368; batch 0.000520434096 < 0.0012; margin 0.000679565904; nonfinite 0 == 0 | True |
| 31 | 2 | T<8 pooled (forced only) | batch 0.000433231286 < 0.001; margin 0.000566768714; rows 28 == 28 | True |
| 31 | 2 | iso32 (serving) | row 0.00113549382 < 0.0052; margin 0.00406450618; batch 0.000392652584 < 0.0012; margin 0.000807347416; expert 0.00113549382 < 0.0028; margin 0.00166450618; nonfinite 0 == 0 | True |
| 31 | 2 | iso128 (serving) | row 0.0015041624 < 0.0052; margin 0.0036958376; batch 0.00047610517 < 0.0012; margin 0.00072389483; expert 0.000890090796 < 0.0028; margin 0.0019099092; nonfinite 0 == 0 | True |
| 31 | 2 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 31 | 3 | T1 (forced only) | row 0.000528646049 < 0.0052; margin 0.00467135395; nonfinite 0 == 0 | True |
| 31 | 3 | T2 (forced only) | row 0.000491972172 < 0.0052; margin 0.00470802783; nonfinite 0 == 0 | True |
| 31 | 3 | T3 (forced only) | row 0.000604924785 < 0.0052; margin 0.00459507522; nonfinite 0 == 0 | True |
| 31 | 3 | T4 (forced only) | row 0.000530976629 < 0.0052; margin 0.00466902337; nonfinite 0 == 0 | True |
| 31 | 3 | T5 (forced only) | row 0.000973015682 < 0.0052; margin 0.00422698432; nonfinite 0 == 0 | True |
| 31 | 3 | T6 (forced only) | row 0.000713149552 < 0.0052; margin 0.00448685045; nonfinite 0 == 0 | True |
| 31 | 3 | T7 (forced only) | row 0.000625006208 < 0.0052; margin 0.00457499379; nonfinite 0 == 0 | True |
| 31 | 3 | T8 (forced only) | row 0.000694546005 < 0.0052; margin 0.004505454; batch 0.000509622333 < 0.0012; margin 0.000690377667; nonfinite 0 == 0 | True |
| 31 | 3 | T16 (serving) | row 0.00076237361 < 0.0052; margin 0.00443762639; batch 0.000429456701 < 0.0012; margin 0.000770543299; nonfinite 0 == 0 | True |
| 31 | 3 | T17 (forced only) | row 0.00394386034 < 0.0052; margin 0.00125613966; batch 0.00101647108 < 0.0012; margin 0.000183528925; nonfinite 0 == 0 | True |
| 31 | 3 | T32 (forced only) | row 0.00068307562 < 0.0052; margin 0.00451692438; batch 0.000415507451 < 0.0012; margin 0.000784492549; nonfinite 0 == 0 | True |
| 31 | 3 | T128 (serving) | row 0.00116045208 < 0.0052; margin 0.00403954792; batch 0.000468288978 < 0.0012; margin 0.000731711022; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 31 | 3 | T256 (forced only) | row 0.00417015049 < 0.0052; margin 0.00102984951; batch 0.00053879447 < 0.0012; margin 0.00066120553; nonfinite 0 == 0 | True |
| 31 | 3 | T385 (forced only) | row 0.00601980938 < 0.0052; margin -0.000819809382; batch 0.000612592809 < 0.0012; margin 0.000587407191; nonfinite 0 == 0 | False |
| 31 | 3 | T400 (forced only) | row 0.00655680883 < 0.0052; margin -0.00135680883; batch 0.000671503491 < 0.0012; margin 0.000528496509; nonfinite 0 == 0 | False |
| 31 | 3 | T<8 pooled (forced only) | batch 0.000475725356 < 0.001; margin 0.000524274644; rows 28 == 28 | True |
| 31 | 3 | iso32 (serving) | row 0.00353865958 < 0.0052; margin 0.00166134042; batch 0.000798037688 < 0.0012; margin 0.000401962312; expert 0.00353865958 < 0.0028; margin -0.000738659581; nonfinite 0 == 0 | False |
| 31 | 3 | iso128 (serving) | row 0.00208849619 < 0.0052; margin 0.00311150381; batch 0.000498427715 < 0.0012; margin 0.000701572285; expert 0.00108688008 < 0.0028; margin 0.00171311992; nonfinite 0 == 0 | True |
| 31 | 3 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 31 | 4 | T1 (forced only) | row 0.000384812613 < 0.0052; margin 0.00481518739; nonfinite 0 == 0 | True |
| 31 | 4 | T2 (forced only) | row 0.000566125751 < 0.0052; margin 0.00463387425; nonfinite 0 == 0 | True |
| 31 | 4 | T3 (forced only) | row 0.000388763859 < 0.0052; margin 0.00481123614; nonfinite 0 == 0 | True |
| 31 | 4 | T4 (forced only) | row 0.00111021096 < 0.0052; margin 0.00408978904; nonfinite 0 == 0 | True |
| 31 | 4 | T5 (forced only) | row 0.000749546767 < 0.0052; margin 0.00445045323; nonfinite 0 == 0 | True |
| 31 | 4 | T6 (forced only) | row 0.000723552047 < 0.0052; margin 0.00447644795; nonfinite 0 == 0 | True |
| 31 | 4 | T7 (forced only) | row 0.000692649464 < 0.0052; margin 0.00450735054; nonfinite 0 == 0 | True |
| 31 | 4 | T8 (forced only) | row 0.000922702208 < 0.0052; margin 0.00427729779; batch 0.000546223674 < 0.0012; margin 0.000653776326; nonfinite 0 == 0 | True |
| 31 | 4 | T16 (serving) | row 0.00062588274 < 0.0052; margin 0.00457411726; batch 0.000396567248 < 0.0012; margin 0.000803432752; nonfinite 0 == 0 | True |
| 31 | 4 | T17 (forced only) | row 0.000649220901 < 0.0052; margin 0.0045507791; batch 0.000443844859 < 0.0012; margin 0.000756155141; nonfinite 0 == 0 | True |
| 31 | 4 | T32 (forced only) | row 0.000941524105 < 0.0052; margin 0.00425847589; batch 0.000397715428 < 0.0012; margin 0.000802284572; nonfinite 0 == 0 | True |
| 31 | 4 | T128 (serving) | row 0.0038696938 < 0.0052; margin 0.0013303062; batch 0.000551807649 < 0.0012; margin 0.000648192351; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 31 | 4 | T256 (forced only) | row 0.00651474282 < 0.0052; margin -0.00131474282; batch 0.00082592083 < 0.0012; margin 0.00037407917; nonfinite 0 == 0 | False |
| 31 | 4 | T385 (forced only) | row 0.00247434676 < 0.0052; margin 0.00272565324; batch 0.000474030265 < 0.0012; margin 0.000725969735; nonfinite 0 == 0 | True |
| 31 | 4 | T400 (forced only) | row 0.00605186137 < 0.0052; margin -0.000851861367; batch 0.00062132472 < 0.0012; margin 0.00057867528; nonfinite 0 == 0 | False |
| 31 | 4 | T<8 pooled (forced only) | batch 0.000470272092 < 0.001; margin 0.000529727908; rows 28 == 28 | True |
| 31 | 4 | iso32 (serving) | row 0.00114478296 < 0.0052; margin 0.00405521704; batch 0.0004123127 < 0.0012; margin 0.0007876873; expert 0.00114478296 < 0.0028; margin 0.00165521704; nonfinite 0 == 0 | True |
| 31 | 4 | iso128 (serving) | row 0.00284399094 < 0.0052; margin 0.00235600906; batch 0.000538140791 < 0.0012; margin 0.000661859209; expert 0.00151494979 < 0.0028; margin 0.00128505021; nonfinite 0 == 0 | True |
| 31 | 4 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 31 | 5 | T1 (forced only) | row 0.000203357813 < 0.0052; margin 0.00499664219; nonfinite 0 == 0 | True |
| 31 | 5 | T2 (forced only) | row 0.000386934542 < 0.0052; margin 0.00481306546; nonfinite 0 == 0 | True |
| 31 | 5 | T3 (forced only) | row 0.000610819002 < 0.0052; margin 0.004589181; nonfinite 0 == 0 | True |
| 31 | 5 | T4 (forced only) | row 0.00050463349 < 0.0052; margin 0.00469536651; nonfinite 0 == 0 | True |
| 31 | 5 | T5 (forced only) | row 0.000602665006 < 0.0052; margin 0.00459733499; nonfinite 0 == 0 | True |
| 31 | 5 | T6 (forced only) | row 0.000804826805 < 0.0052; margin 0.0043951732; nonfinite 0 == 0 | True |
| 31 | 5 | T7 (forced only) | row 0.000895413606 < 0.0052; margin 0.00430458639; nonfinite 0 == 0 | True |
| 31 | 5 | T8 (forced only) | row 0.000861246879 < 0.0052; margin 0.00433875312; batch 0.000517735446 < 0.0012; margin 0.000682264554; nonfinite 0 == 0 | True |
| 31 | 5 | T16 (serving) | row 0.000927344528 < 0.0052; margin 0.00427265547; batch 0.00044255325 < 0.0012; margin 0.00075744675; nonfinite 0 == 0 | True |
| 31 | 5 | T17 (forced only) | row 0.00106842738 < 0.0052; margin 0.00413157262; batch 0.000498682935 < 0.0012; margin 0.000701317065; nonfinite 0 == 0 | True |
| 31 | 5 | T32 (forced only) | row 0.000881785959 < 0.0052; margin 0.00431821404; batch 0.000498958601 < 0.0012; margin 0.000701041399; nonfinite 0 == 0 | True |
| 31 | 5 | T128 (serving) | row 0.00112533103 < 0.0052; margin 0.00407466897; batch 0.000468444353 < 0.0012; margin 0.000731555647; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 31 | 5 | T256 (forced only) | row 0.00255239722 < 0.0052; margin 0.00264760278; batch 0.000480220603 < 0.0012; margin 0.000719779397; nonfinite 0 == 0 | True |
| 31 | 5 | T385 (forced only) | row 0.00384359767 < 0.0052; margin 0.00135640233; batch 0.000515378553 < 0.0012; margin 0.000684621447; nonfinite 0 == 0 | True |
| 31 | 5 | T400 (forced only) | row 0.00477070554 < 0.0052; margin 0.000429294458; batch 0.000581032535 < 0.0012; margin 0.000618967465; nonfinite 0 == 0 | True |
| 31 | 5 | T<8 pooled (forced only) | batch 0.000449786567 < 0.001; margin 0.000550213433; rows 28 == 28 | True |
| 31 | 5 | iso32 (serving) | row 0.00104274752 < 0.0052; margin 0.00415725248; batch 0.000341472961 < 0.0012; margin 0.000858527039; expert 0.00104274752 < 0.0028; margin 0.00175725248; nonfinite 0 == 0 | True |
| 31 | 5 | iso128 (serving) | row 0.00279198879 < 0.0052; margin 0.00240801121; batch 0.000575436009 < 0.0012; margin 0.000624563991; expert 0.00136767606 < 0.0028; margin 0.00143232394; nonfinite 0 == 0 | True |
| 31 | 5 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 31 | 6 | T1 (forced only) | row 0.00057475456 < 0.0052; margin 0.00462524544; nonfinite 0 == 0 | True |
| 31 | 6 | T2 (forced only) | row 0.000555052966 < 0.0052; margin 0.00464494703; nonfinite 0 == 0 | True |
| 31 | 6 | T3 (forced only) | row 0.000736454327 < 0.0052; margin 0.00446354567; nonfinite 0 == 0 | True |
| 31 | 6 | T4 (forced only) | row 0.000717880608 < 0.0052; margin 0.00448211939; nonfinite 0 == 0 | True |
| 31 | 6 | T5 (forced only) | row 0.000655401821 < 0.0052; margin 0.00454459818; nonfinite 0 == 0 | True |
| 31 | 6 | T6 (forced only) | row 0.000450225074 < 0.0052; margin 0.00474977493; nonfinite 0 == 0 | True |
| 31 | 6 | T7 (forced only) | row 0.000958889684 < 0.0052; margin 0.00424111032; nonfinite 0 == 0 | True |
| 31 | 6 | T8 (forced only) | row 0.000983428279 < 0.0052; margin 0.00421657172; batch 0.000568167725 < 0.0012; margin 0.000631832275; nonfinite 0 == 0 | True |
| 31 | 6 | T16 (serving) | row 0.000740266922 < 0.0052; margin 0.00445973308; batch 0.000455369159 < 0.0012; margin 0.000744630841; nonfinite 0 == 0 | True |
| 31 | 6 | T17 (forced only) | row 0.000954782355 < 0.0052; margin 0.00424521765; batch 0.000384478431 < 0.0012; margin 0.000815521569; nonfinite 0 == 0 | True |
| 31 | 6 | T32 (forced only) | row 0.000912010805 < 0.0052; margin 0.0042879892; batch 0.000468676559 < 0.0012; margin 0.000731323441; nonfinite 0 == 0 | True |
| 31 | 6 | T128 (serving) | row 0.00246820805 < 0.0052; margin 0.00273179195; batch 0.000474005292 < 0.0012; margin 0.000725994708; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 31 | 6 | T256 (forced only) | row 0.0041221293 < 0.0052; margin 0.0010778707; batch 0.000513770467 < 0.0012; margin 0.000686229533; nonfinite 0 == 0 | True |
| 31 | 6 | T385 (forced only) | row 0.00483659845 < 0.0052; margin 0.000363401549; batch 0.000533626338 < 0.0012; margin 0.000666373662; nonfinite 0 == 0 | True |
| 31 | 6 | T400 (forced only) | row 0.0016575505 < 0.0052; margin 0.0035424495; batch 0.000457009623 < 0.0012; margin 0.000742990377; nonfinite 0 == 0 | True |
| 31 | 6 | T<8 pooled (forced only) | batch 0.000465122791 < 0.001; margin 0.000534877209; rows 28 == 28 | True |
| 31 | 6 | iso32 (serving) | row 0.00377177844 < 0.0052; margin 0.00142822156; batch 0.000823671202 < 0.0012; margin 0.000376328798; expert 0.00377177844 < 0.0028; margin -0.000971778444; nonfinite 0 == 0 | False |
| 31 | 6 | iso128 (serving) | row 0.00317046601 < 0.0052; margin 0.00202953399; batch 0.00059992063 < 0.0012; margin 0.00060007937; expert 0.00155868589 < 0.0028; margin 0.00124131411; nonfinite 0 == 0 | True |
| 31 | 6 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 31 | 7 | T1 (forced only) | row 0.000544738394 < 0.0052; margin 0.00465526161; nonfinite 0 == 0 | True |
| 31 | 7 | T2 (forced only) | row 0.000470397803 < 0.0052; margin 0.0047296022; nonfinite 0 == 0 | True |
| 31 | 7 | T3 (forced only) | row 0.000543544912 < 0.0052; margin 0.00465645509; nonfinite 0 == 0 | True |
| 31 | 7 | T4 (forced only) | row 0.000621661754 < 0.0052; margin 0.00457833825; nonfinite 0 == 0 | True |
| 31 | 7 | T5 (forced only) | row 0.000606469331 < 0.0052; margin 0.00459353067; nonfinite 0 == 0 | True |
| 31 | 7 | T6 (forced only) | row 0.00062057794 < 0.0052; margin 0.00457942206; nonfinite 0 == 0 | True |
| 31 | 7 | T7 (forced only) | row 0.000773153277 < 0.0052; margin 0.00442684672; nonfinite 0 == 0 | True |
| 31 | 7 | T8 (forced only) | row 0.00472216545 < 0.0052; margin 0.000477834548; batch 0.00157063234 < 0.0012; margin -0.000370632343; nonfinite 0 == 0 | False |
| 31 | 7 | T16 (serving) | row 0.000606258345 < 0.0052; margin 0.00459374165; batch 0.000306774015 < 0.0012; margin 0.000893225985; nonfinite 0 == 0 | True |
| 31 | 7 | T17 (forced only) | row 0.00166238902 < 0.0052; margin 0.00353761098; batch 0.000549720492 < 0.0012; margin 0.000650279508; nonfinite 0 == 0 | True |
| 31 | 7 | T32 (forced only) | row 0.00171801645 < 0.0052; margin 0.00348198355; batch 0.000510115931 < 0.0012; margin 0.000689884069; nonfinite 0 == 0 | True |
| 31 | 7 | T128 (serving) | row 0.00108470225 < 0.0052; margin 0.00411529775; batch 0.000447795635 < 0.0012; margin 0.000752204365; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 31 | 7 | T256 (forced only) | row 0.00129527018 < 0.0052; margin 0.00390472982; batch 0.000437870228 < 0.0012; margin 0.000762129772; nonfinite 0 == 0 | True |
| 31 | 7 | T385 (forced only) | row 0.00380251807 < 0.0052; margin 0.00139748193; batch 0.000491984941 < 0.0012; margin 0.000708015059; nonfinite 0 == 0 | True |
| 31 | 7 | T400 (forced only) | row 0.0041428018 < 0.0052; margin 0.0010571982; batch 0.000494738 < 0.0012; margin 0.000705262; nonfinite 0 == 0 | True |
| 31 | 7 | T<8 pooled (forced only) | batch 0.000488494403 < 0.001; margin 0.000511505597; rows 28 == 28 | True |
| 31 | 7 | iso32 (serving) | row 0.000959315246 < 0.0052; margin 0.00424068475; batch 0.000357214175 < 0.0012; margin 0.000842785825; expert 0.000959315246 < 0.0028; margin 0.00184068475; nonfinite 0 == 0 | True |
| 31 | 7 | iso128 (serving) | row 0.00367277459 < 0.0052; margin 0.00152722541; batch 0.000578089667 < 0.0012; margin 0.000621910333; expert 0.00182995359 < 0.0028; margin 0.00097004641; nonfinite 0 == 0 | True |
| 31 | 7 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 59 | 0 | T1 (forced only) | row 0.000345910979 < 0.0052; margin 0.00485408902; nonfinite 0 == 0 | True |
| 59 | 0 | T2 (forced only) | row 0.000438479804 < 0.0052; margin 0.0047615202; nonfinite 0 == 0 | True |
| 59 | 0 | T3 (forced only) | row 0.000318055023 < 0.0052; margin 0.00488194498; nonfinite 0 == 0 | True |
| 59 | 0 | T4 (forced only) | row 0.000411269697 < 0.0052; margin 0.0047887303; nonfinite 0 == 0 | True |
| 59 | 0 | T5 (forced only) | row 0.000588142173 < 0.0052; margin 0.00461185783; nonfinite 0 == 0 | True |
| 59 | 0 | T6 (forced only) | row 0.000435136691 < 0.0052; margin 0.00476486331; nonfinite 0 == 0 | True |
| 59 | 0 | T7 (forced only) | row 0.0028154743 < 0.0052; margin 0.0023845257; nonfinite 0 == 0 | True |
| 59 | 0 | T8 (forced only) | row 0.00048736608 < 0.0052; margin 0.00471263392; batch 0.000340693673 < 0.0012; margin 0.000859306327; nonfinite 0 == 0 | True |
| 59 | 0 | T16 (serving) | row 0.000714145653 < 0.0052; margin 0.00448585435; batch 0.00033810952 < 0.0012; margin 0.00086189048; nonfinite 0 == 0 | True |
| 59 | 0 | T17 (forced only) | row 0.000720894329 < 0.0052; margin 0.00447910567; batch 0.000334210979 < 0.0012; margin 0.000865789021; nonfinite 0 == 0 | True |
| 59 | 0 | T32 (forced only) | row 0.00104415751 < 0.0052; margin 0.00415584249; batch 0.000472452849 < 0.0012; margin 0.000727547151; nonfinite 0 == 0 | True |
| 59 | 0 | T128 (serving) | row 0.00115369058 < 0.0052; margin 0.00404630942; batch 0.000377646491 < 0.0012; margin 0.000822353509; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 59 | 0 | T256 (forced only) | row 0.00121421046 < 0.0052; margin 0.00398578954; batch 0.000380242764 < 0.0012; margin 0.000819757236; nonfinite 0 == 0 | True |
| 59 | 0 | T385 (forced only) | row 0.00525205695 < 0.0052; margin -5.2056945e-05; batch 0.000515711871 < 0.0012; margin 0.000684288129; nonfinite 0 == 0 | False |
| 59 | 0 | T400 (forced only) | row 0.00337355818 < 0.0052; margin 0.00182644182; batch 0.000425342669 < 0.0012; margin 0.000774657331; nonfinite 0 == 0 | True |
| 59 | 0 | T<8 pooled (forced only) | batch 0.000460410747 < 0.001; margin 0.000539589253; rows 28 == 28 | True |
| 59 | 0 | iso32 (serving) | row 0.00206581754 < 0.0052; margin 0.00313418246; batch 0.000546881941 < 0.0012; margin 0.000653118059; expert 0.00206581754 < 0.0028; margin 0.000734182464; nonfinite 0 == 0 | True |
| 59 | 0 | iso128 (serving) | row 0.0035452552 < 0.0052; margin 0.0016547448; batch 0.000527991442 < 0.0012; margin 0.000672008558; expert 0.00179907938 < 0.0028; margin 0.00100092062; nonfinite 0 == 0 | True |
| 59 | 0 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 59 | 1 | T1 (forced only) | row 0.000310595659 < 0.0052; margin 0.00488940434; nonfinite 0 == 0 | True |
| 59 | 1 | T2 (forced only) | row 0.000336302376 < 0.0052; margin 0.00486369762; nonfinite 0 == 0 | True |
| 59 | 1 | T3 (forced only) | row 0.000444714039 < 0.0052; margin 0.00475528596; nonfinite 0 == 0 | True |
| 59 | 1 | T4 (forced only) | row 0.000613793569 < 0.0052; margin 0.00458620643; nonfinite 0 == 0 | True |
| 59 | 1 | T5 (forced only) | row 0.000592084439 < 0.0052; margin 0.00460791556; nonfinite 0 == 0 | True |
| 59 | 1 | T6 (forced only) | row 0.00308514776 < 0.0052; margin 0.00211485224; nonfinite 0 == 0 | True |
| 59 | 1 | T7 (forced only) | row 0.000848670422 < 0.0052; margin 0.00435132958; nonfinite 0 == 0 | True |
| 59 | 1 | T8 (forced only) | row 0.000489684862 < 0.0052; margin 0.00471031514; batch 0.000383372231 < 0.0012; margin 0.000816627769; nonfinite 0 == 0 | True |
| 59 | 1 | T16 (serving) | row 0.000850358822 < 0.0052; margin 0.00434964118; batch 0.000424685961 < 0.0012; margin 0.000775314039; nonfinite 0 == 0 | True |
| 59 | 1 | T17 (forced only) | row 0.000951309443 < 0.0052; margin 0.00424869056; batch 0.000422061209 < 0.0012; margin 0.000777938791; nonfinite 0 == 0 | True |
| 59 | 1 | T32 (forced only) | row 0.000777711402 < 0.0052; margin 0.0044222886; batch 0.000393775387 < 0.0012; margin 0.000806224613; nonfinite 0 == 0 | True |
| 59 | 1 | T128 (serving) | row 0.00483945865 < 0.0052; margin 0.000360541355; batch 0.00052394208 < 0.0012; margin 0.00067605792; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 59 | 1 | T256 (forced only) | row 0.00450450924 < 0.0052; margin 0.000695490763; batch 0.000503519449 < 0.0012; margin 0.000696480551; nonfinite 0 == 0 | True |
| 59 | 1 | T385 (forced only) | row 0.00346590921 < 0.0052; margin 0.00173409079; batch 0.000483843892 < 0.0012; margin 0.000716156108; nonfinite 0 == 0 | True |
| 59 | 1 | T400 (forced only) | row 0.00424465396 < 0.0052; margin 0.000955346042; batch 0.000467591015 < 0.0012; margin 0.000732408985; nonfinite 0 == 0 | True |
| 59 | 1 | T<8 pooled (forced only) | batch 0.000552068284 < 0.001; margin 0.000447931716; rows 28 == 28 | True |
| 59 | 1 | iso32 (serving) | row 0.00139095057 < 0.0052; margin 0.00380904943; batch 0.000441071436 < 0.0012; margin 0.000758928564; expert 0.00139095057 < 0.0028; margin 0.00140904943; nonfinite 0 == 0 | True |
| 59 | 1 | iso128 (serving) | row 0.00188414482 < 0.0052; margin 0.00331585518; batch 0.000436731309 < 0.0012; margin 0.000763268691; expert 0.000944421827 < 0.0028; margin 0.00185557817; nonfinite 0 == 0 | True |
| 59 | 1 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 59 | 2 | T1 (forced only) | row 0.000386071136 < 0.0052; margin 0.00481392886; nonfinite 0 == 0 | True |
| 59 | 2 | T2 (forced only) | row 0.000497088264 < 0.0052; margin 0.00470291174; nonfinite 0 == 0 | True |
| 59 | 2 | T3 (forced only) | row 0.000654078152 < 0.0052; margin 0.00454592185; nonfinite 0 == 0 | True |
| 59 | 2 | T4 (forced only) | row 0.000666547686 < 0.0052; margin 0.00453345231; nonfinite 0 == 0 | True |
| 59 | 2 | T5 (forced only) | row 0.000621464905 < 0.0052; margin 0.00457853509; nonfinite 0 == 0 | True |
| 59 | 2 | T6 (forced only) | row 0.000813216916 < 0.0052; margin 0.00438678308; nonfinite 0 == 0 | True |
| 59 | 2 | T7 (forced only) | row 0.00061331706 < 0.0052; margin 0.00458668294; nonfinite 0 == 0 | True |
| 59 | 2 | T8 (forced only) | row 0.000667169028 < 0.0052; margin 0.00453283097; batch 0.000405884783 < 0.0012; margin 0.000794115217; nonfinite 0 == 0 | True |
| 59 | 2 | T16 (serving) | row 0.00119147758 < 0.0052; margin 0.00400852242; batch 0.000396343923 < 0.0012; margin 0.000803656077; nonfinite 0 == 0 | True |
| 59 | 2 | T17 (forced only) | row 0.000713969001 < 0.0052; margin 0.004486031; batch 0.000433435146 < 0.0012; margin 0.000766564854; nonfinite 0 == 0 | True |
| 59 | 2 | T32 (forced only) | row 0.00330144631 < 0.0052; margin 0.00189855369; batch 0.000554042376 < 0.0012; margin 0.000645957624; nonfinite 0 == 0 | True |
| 59 | 2 | T128 (serving) | row 0.00112192196 < 0.0052; margin 0.00407807804; batch 0.000425148883 < 0.0012; margin 0.000774851117; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 59 | 2 | T256 (forced only) | row 0.00125850337 < 0.0052; margin 0.00394149663; batch 0.000383011034 < 0.0012; margin 0.000816988966; nonfinite 0 == 0 | True |
| 59 | 2 | T385 (forced only) | row 0.00239485371 < 0.0052; margin 0.00280514629; batch 0.000411523398 < 0.0012; margin 0.000788476602; nonfinite 0 == 0 | True |
| 59 | 2 | T400 (forced only) | row 0.00349748312 < 0.0052; margin 0.00170251688; batch 0.000440213871 < 0.0012; margin 0.000759786129; nonfinite 0 == 0 | True |
| 59 | 2 | T<8 pooled (forced only) | batch 0.000394204967 < 0.001; margin 0.000605795033; rows 28 == 28 | True |
| 59 | 2 | iso32 (serving) | row 0.00422535156 < 0.0052; margin 0.000974648444; batch 0.000887549144 < 0.0012; margin 0.000312450856; expert 0.00422535156 < 0.0028; margin -0.00142535156; nonfinite 0 == 0 | False |
| 59 | 2 | iso128 (serving) | row 0.0013850244 < 0.0052; margin 0.0038149756; batch 0.000402611495 < 0.0012; margin 0.000797388505; expert 0.000755588523 < 0.0028; margin 0.00204441148; nonfinite 0 == 0 | True |
| 59 | 2 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 59 | 3 | T1 (forced only) | row 0.000208251813 < 0.0052; margin 0.00499174819; nonfinite 0 == 0 | True |
| 59 | 3 | T2 (forced only) | row 0.000409278508 < 0.0052; margin 0.00479072149; nonfinite 0 == 0 | True |
| 59 | 3 | T3 (forced only) | row 0.000837788043 < 0.0052; margin 0.00436221196; nonfinite 0 == 0 | True |
| 59 | 3 | T4 (forced only) | row 0.000412145821 < 0.0052; margin 0.00478785418; nonfinite 0 == 0 | True |
| 59 | 3 | T5 (forced only) | row 0.000804113563 < 0.0052; margin 0.00439588644; nonfinite 0 == 0 | True |
| 59 | 3 | T6 (forced only) | row 0.00065932574 < 0.0052; margin 0.00454067426; nonfinite 0 == 0 | True |
| 59 | 3 | T7 (forced only) | row 0.000662412587 < 0.0052; margin 0.00453758741; nonfinite 0 == 0 | True |
| 59 | 3 | T8 (forced only) | row 0.000949031411 < 0.0052; margin 0.00425096859; batch 0.000540903081 < 0.0012; margin 0.000659096919; nonfinite 0 == 0 | True |
| 59 | 3 | T16 (serving) | row 0.000944778771 < 0.0052; margin 0.00425522123; batch 0.000385090884 < 0.0012; margin 0.000814909116; nonfinite 0 == 0 | True |
| 59 | 3 | T17 (forced only) | row 0.000862356596 < 0.0052; margin 0.0043376434; batch 0.000432252288 < 0.0012; margin 0.000767747712; nonfinite 0 == 0 | True |
| 59 | 3 | T32 (forced only) | row 0.000870745692 < 0.0052; margin 0.00432925431; batch 0.000378244792 < 0.0012; margin 0.000821755208; nonfinite 0 == 0 | True |
| 59 | 3 | T128 (serving) | row 0.00145776534 < 0.0052; margin 0.00374223466; batch 0.000417433717 < 0.0012; margin 0.000782566283; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 59 | 3 | T256 (forced only) | row 0.00103846293 < 0.0052; margin 0.00416153707; batch 0.000419876458 < 0.0012; margin 0.000780123542; nonfinite 0 == 0 | True |
| 59 | 3 | T385 (forced only) | row 0.00389350241 < 0.0052; margin 0.00130649759; batch 0.000470634204 < 0.0012; margin 0.000729365796; nonfinite 0 == 0 | True |
| 59 | 3 | T400 (forced only) | row 0.00393860584 < 0.0052; margin 0.00126139416; batch 0.000472449468 < 0.0012; margin 0.000727550532; nonfinite 0 == 0 | True |
| 59 | 3 | T<8 pooled (forced only) | batch 0.000455675799 < 0.001; margin 0.000544324201; rows 28 == 28 | True |
| 59 | 3 | iso32 (serving) | row 0.00166914222 < 0.0052; margin 0.00353085778; batch 0.000473956509 < 0.0012; margin 0.000726043491; expert 0.00166914222 < 0.0028; margin 0.00113085778; nonfinite 0 == 0 | True |
| 59 | 3 | iso128 (serving) | row 0.00197862066 < 0.0052; margin 0.00322137934; batch 0.00043299093 < 0.0012; margin 0.00076700907; expert 0.001033859 < 0.0028; margin 0.001766141; nonfinite 0 == 0 | True |
| 59 | 3 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 59 | 4 | T1 (forced only) | row 0.000218923918 < 0.0052; margin 0.00498107608; nonfinite 0 == 0 | True |
| 59 | 4 | T2 (forced only) | row 0.000217092709 < 0.0052; margin 0.00498290729; nonfinite 0 == 0 | True |
| 59 | 4 | T3 (forced only) | row 0.000374832047 < 0.0052; margin 0.00482516795; nonfinite 0 == 0 | True |
| 59 | 4 | T4 (forced only) | row 0.000725612464 < 0.0052; margin 0.00447438754; nonfinite 0 == 0 | True |
| 59 | 4 | T5 (forced only) | row 0.006433894 < 0.0052; margin -0.001233894; nonfinite 0 == 0 | False |
| 59 | 4 | T6 (forced only) | row 0.0007392626 < 0.0052; margin 0.0044607374; nonfinite 0 == 0 | True |
| 59 | 4 | T7 (forced only) | row 0.00513353685 < 0.0052; margin 6.64631487e-05; nonfinite 0 == 0 | True |
| 59 | 4 | T8 (forced only) | row 0.000596922622 < 0.0052; margin 0.00460307738; batch 0.000358463955 < 0.0012; margin 0.000841536045; nonfinite 0 == 0 | True |
| 59 | 4 | T16 (serving) | row 0.000868908722 < 0.0052; margin 0.00433109128; batch 0.000438562019 < 0.0012; margin 0.000761437981; nonfinite 0 == 0 | True |
| 59 | 4 | T17 (forced only) | row 0.000627019508 < 0.0052; margin 0.00457298049; batch 0.000382933789 < 0.0012; margin 0.000817066211; nonfinite 0 == 0 | True |
| 59 | 4 | T32 (forced only) | row 0.000868414197 < 0.0052; margin 0.0043315858; batch 0.000342381505 < 0.0012; margin 0.000857618495; nonfinite 0 == 0 | True |
| 59 | 4 | T128 (serving) | row 0.00100817506 < 0.0052; margin 0.00419182494; batch 0.000380262331 < 0.0012; margin 0.000819737669; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 59 | 4 | T256 (forced only) | row 0.00117380992 < 0.0052; margin 0.00402619008; batch 0.000366941637 < 0.0012; margin 0.000833058363; nonfinite 0 == 0 | True |
| 59 | 4 | T385 (forced only) | row 0.00618207576 < 0.0052; margin -0.000982075762; batch 0.00056305853 < 0.0012; margin 0.00063694147; nonfinite 0 == 0 | False |
| 59 | 4 | T400 (forced only) | row 0.00646162617 < 0.0052; margin -0.00126162617; batch 0.000539845361 < 0.0012; margin 0.000660154639; nonfinite 0 == 0 | False |
| 59 | 4 | T<8 pooled (forced only) | batch 0.00178525969 < 0.001; margin -0.000785259687; rows 28 == 28 | False |
| 59 | 4 | iso32 (serving) | row 0.00125657987 < 0.0052; margin 0.00394342013; batch 0.000490698928 < 0.0012; margin 0.000709301072; expert 0.00125657987 < 0.0028; margin 0.00154342013; nonfinite 0 == 0 | True |
| 59 | 4 | iso128 (serving) | row 0.0044354694 < 0.0052; margin 0.000764530595; batch 0.000687387523 < 0.0012; margin 0.000512612477; expert 0.00237422106 < 0.0028; margin 0.000425778937; nonfinite 0 == 0 | True |
| 59 | 4 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 59 | 5 | T1 (forced only) | row 0.000473128466 < 0.0052; margin 0.00472687153; nonfinite 0 == 0 | True |
| 59 | 5 | T2 (forced only) | row 0.000329001728 < 0.0052; margin 0.00487099827; nonfinite 0 == 0 | True |
| 59 | 5 | T3 (forced only) | row 0.000988759125 < 0.0052; margin 0.00421124088; nonfinite 0 == 0 | True |
| 59 | 5 | T4 (forced only) | row 0.000744606485 < 0.0052; margin 0.00445539351; nonfinite 0 == 0 | True |
| 59 | 5 | T5 (forced only) | row 0.000706787425 < 0.0052; margin 0.00449321258; nonfinite 0 == 0 | True |
| 59 | 5 | T6 (forced only) | row 0.000883389373 < 0.0052; margin 0.00431661063; nonfinite 0 == 0 | True |
| 59 | 5 | T7 (forced only) | row 0.000440776425 < 0.0052; margin 0.00475922358; nonfinite 0 == 0 | True |
| 59 | 5 | T8 (forced only) | row 0.000868766821 < 0.0052; margin 0.00433123318; batch 0.000455039355 < 0.0012; margin 0.000744960645; nonfinite 0 == 0 | True |
| 59 | 5 | T16 (serving) | row 0.000670419586 < 0.0052; margin 0.00452958041; batch 0.000398173311 < 0.0012; margin 0.000801826689; nonfinite 0 == 0 | True |
| 59 | 5 | T17 (forced only) | row 0.000636894876 < 0.0052; margin 0.00456310512; batch 0.000349499932 < 0.0012; margin 0.000850500068; nonfinite 0 == 0 | True |
| 59 | 5 | T32 (forced only) | row 0.00107818129 < 0.0052; margin 0.00412181871; batch 0.000379179456 < 0.0012; margin 0.000820820544; nonfinite 0 == 0 | True |
| 59 | 5 | T128 (serving) | row 0.00104130094 < 0.0052; margin 0.00415869906; batch 0.000431764634 < 0.0012; margin 0.000768235366; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 59 | 5 | T256 (forced only) | row 0.00370240041 < 0.0052; margin 0.00149759959; batch 0.000468314909 < 0.0012; margin 0.000731685091; nonfinite 0 == 0 | True |
| 59 | 5 | T385 (forced only) | row 0.00561516432 < 0.0052; margin -0.000415164319; batch 0.000561590179 < 0.0012; margin 0.000638409821; nonfinite 0 == 0 | False |
| 59 | 5 | T400 (forced only) | row 0.00623456965 < 0.0052; margin -0.00103456965; batch 0.000587229242 < 0.0012; margin 0.000612770758; nonfinite 0 == 0 | False |
| 59 | 5 | T<8 pooled (forced only) | batch 0.000432735342 < 0.001; margin 0.000567264658; rows 28 == 28 | True |
| 59 | 5 | iso32 (serving) | row 0.00171976978 < 0.0052; margin 0.00348023022; batch 0.000449996721 < 0.0012; margin 0.000750003279; expert 0.00171976978 < 0.0028; margin 0.00108023022; nonfinite 0 == 0 | True |
| 59 | 5 | iso128 (serving) | row 0.00160586718 < 0.0052; margin 0.00359413282; batch 0.000373405897 < 0.0012; margin 0.000826594103; expert 0.0008324957 < 0.0028; margin 0.0019675043; nonfinite 0 == 0 | True |
| 59 | 5 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 59 | 6 | T1 (forced only) | row 0.000505453291 < 0.0052; margin 0.00469454671; nonfinite 0 == 0 | True |
| 59 | 6 | T2 (forced only) | row 0.000452297163 < 0.0052; margin 0.00474770284; nonfinite 0 == 0 | True |
| 59 | 6 | T3 (forced only) | row 0.000569566179 < 0.0052; margin 0.00463043382; nonfinite 0 == 0 | True |
| 59 | 6 | T4 (forced only) | row 0.000619596699 < 0.0052; margin 0.0045804033; nonfinite 0 == 0 | True |
| 59 | 6 | T5 (forced only) | row 0.000339452142 < 0.0052; margin 0.00486054786; nonfinite 0 == 0 | True |
| 59 | 6 | T6 (forced only) | row 0.000604936773 < 0.0052; margin 0.00459506323; nonfinite 0 == 0 | True |
| 59 | 6 | T7 (forced only) | row 0.000868139179 < 0.0052; margin 0.00433186082; nonfinite 0 == 0 | True |
| 59 | 6 | T8 (forced only) | row 0.00042116419 < 0.0052; margin 0.00477883581; batch 0.000316667957 < 0.0012; margin 0.000883332043; nonfinite 0 == 0 | True |
| 59 | 6 | T16 (serving) | row 0.000713018707 < 0.0052; margin 0.00448698129; batch 0.000438109599 < 0.0012; margin 0.000761890401; nonfinite 0 == 0 | True |
| 59 | 6 | T17 (forced only) | row 0.00417555548 < 0.0052; margin 0.00102444452; batch 0.00101100825 < 0.0012; margin 0.000188991746; nonfinite 0 == 0 | True |
| 59 | 6 | T32 (forced only) | row 0.000843810307 < 0.0052; margin 0.00435618969; batch 0.000440009122 < 0.0012; margin 0.000759990878; nonfinite 0 == 0 | True |
| 59 | 6 | T128 (serving) | row 0.00578993079 < 0.0052; margin -0.000589930787; batch 0.000733448329 < 0.0012; margin 0.000466551671; nonfinite 0 == 0; touched_local_experts 32 == 32 | False |
| 59 | 6 | T256 (forced only) | row 0.00296923088 < 0.0052; margin 0.00223076912; batch 0.000437258009 < 0.0012; margin 0.000762741991; nonfinite 0 == 0 | True |
| 59 | 6 | T385 (forced only) | row 0.00389765391 < 0.0052; margin 0.00130234609; batch 0.000462016059 < 0.0012; margin 0.000737983941; nonfinite 0 == 0 | True |
| 59 | 6 | T400 (forced only) | row 0.00407878396 < 0.0052; margin 0.00112121604; batch 0.000476521907 < 0.0012; margin 0.000723478093; nonfinite 0 == 0 | True |
| 59 | 6 | T<8 pooled (forced only) | batch 0.000387170984 < 0.001; margin 0.000612829016; rows 28 == 28 | True |
| 59 | 6 | iso32 (serving) | row 0.000808098273 < 0.0052; margin 0.00439190173; batch 0.000279491675 < 0.0012; margin 0.000920508325; expert 0.000808098273 < 0.0028; margin 0.00199190173; nonfinite 0 == 0 | True |
| 59 | 6 | iso128 (serving) | row 0.00175648394 < 0.0052; margin 0.00344351606; batch 0.000452559412 < 0.0012; margin 0.000747440588; expert 0.000920161539 < 0.0028; margin 0.00187983846; nonfinite 0 == 0 | True |
| 59 | 6 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |
| 59 | 7 | T1 (forced only) | row 0.000739473048 < 0.0052; margin 0.00446052695; nonfinite 0 == 0 | True |
| 59 | 7 | T2 (forced only) | row 0.000621672187 < 0.0052; margin 0.00457832781; nonfinite 0 == 0 | True |
| 59 | 7 | T3 (forced only) | row 0.000691063309 < 0.0052; margin 0.00450893669; nonfinite 0 == 0 | True |
| 59 | 7 | T4 (forced only) | row 0.000723336158 < 0.0052; margin 0.00447666384; nonfinite 0 == 0 | True |
| 59 | 7 | T5 (forced only) | row 0.0010022611 < 0.0052; margin 0.0041977389; nonfinite 0 == 0 | True |
| 59 | 7 | T6 (forced only) | row 0.00094652178 < 0.0052; margin 0.00425347822; nonfinite 0 == 0 | True |
| 59 | 7 | T7 (forced only) | row 0.000752758781 < 0.0052; margin 0.00444724122; nonfinite 0 == 0 | True |
| 59 | 7 | T8 (forced only) | row 0.000921287866 < 0.0052; margin 0.00427871213; batch 0.000431861615 < 0.0012; margin 0.000768138385; nonfinite 0 == 0 | True |
| 59 | 7 | T16 (serving) | row 0.000974281036 < 0.0052; margin 0.00422571896; batch 0.000574851212 < 0.0012; margin 0.000625148788; nonfinite 0 == 0 | True |
| 59 | 7 | T17 (forced only) | row 0.000593617175 < 0.0052; margin 0.00460638282; batch 0.000414765899 < 0.0012; margin 0.000785234101; nonfinite 0 == 0 | True |
| 59 | 7 | T32 (forced only) | row 0.000858404942 < 0.0052; margin 0.00434159506; batch 0.000478661506 < 0.0012; margin 0.000721338494; nonfinite 0 == 0 | True |
| 59 | 7 | T128 (serving) | row 0.00317332747 < 0.0052; margin 0.00202667253; batch 0.000546619193 < 0.0012; margin 0.000653380807; nonfinite 0 == 0; touched_local_experts 32 == 32 | True |
| 59 | 7 | T256 (forced only) | row 0.00478509852 < 0.0052; margin 0.000414901484; batch 0.000735092754 < 0.0012; margin 0.000464907246; nonfinite 0 == 0 | True |
| 59 | 7 | T385 (forced only) | row 0.00294938527 < 0.0052; margin 0.00225061473; batch 0.000498382776 < 0.0012; margin 0.000701617224; nonfinite 0 == 0 | True |
| 59 | 7 | T400 (forced only) | row 0.00265931771 < 0.0052; margin 0.00254068229; batch 0.000500154087 < 0.0012; margin 0.000699845913; nonfinite 0 == 0 | True |
| 59 | 7 | T<8 pooled (forced only) | batch 0.000521051671 < 0.001; margin 0.000478948329; rows 28 == 28 | True |
| 59 | 7 | iso32 (serving) | row 0.000880082341 < 0.0052; margin 0.00431991766; batch 0.000379708466 < 0.0012; margin 0.000820291534; expert 0.000880082341 < 0.0028; margin 0.00191991766; nonfinite 0 == 0 | True |
| 59 | 7 | iso128 (serving) | row 0.00169929669 < 0.0052; margin 0.00350070331; batch 0.000512092337 < 0.0012; margin 0.000687907663; expert 0.00106374735 < 0.0028; margin 0.00173625265; nonfinite 0 == 0 | True |
| 59 | 7 | empty (serving) | local_ids=False == False; max_abs=0 == 0 | True |

Q1 named CONDITIONAL and forced-sweep items:
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L59 r0 gates ['T385'] (T385 5.252e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L31 r1 gates ['T32'] (T32 5.226e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L2 r4 gates ['T400'] (T400 5.671e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L31 r4 gates ['T256', 'T400'] (T256 6.515e-03; T400 6.052e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L59 r4 gates ['T5', 'T385', 'T400', 'T<8 pooled'] (T5 6.434e-03; T385 6.182e-03; T400 6.462e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L59 r5 gates ['T385', 'T400'] (T385 5.615e-03; T400 6.235e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L2 r7 gates ['T385'] (T385 6.222e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L31 r7 gates ['T8'] (T8 4.722e-03)

## Q2 all layers and ranks

Counts below are derived from recorded layer/rank entries. Missing entries do not pass.

`{"expected_guards": 480, "expected_layers": 60, "guard_records": 480, "guard_refusals": [], "header_failures": [], "lut_layers": [], "measured_layers": 60, "prmt_not_sc6_layers": [], "sampled_experts_sum": 4608, "scale_rank_layer_records": 480, "scale_sampled_pairs": 480, "scale_uncovered_pairs": 0}`

| layer | status | guards recorded / passed | header | norm inexact | scale pairs sampled |
|---|---|---|---|---|---|
| 1 | MEASURED | 8 / 8 | True | 0 | 8 |
| 2 | MEASURED | 8 / 8 | True | 0 | 8 |
| 3 | MEASURED | 8 / 8 | True | 0 | 8 |
| 4 | MEASURED | 8 / 8 | True | 0 | 8 |
| 5 | MEASURED | 8 / 8 | True | 0 | 8 |
| 6 | MEASURED | 8 / 8 | True | 0 | 8 |
| 7 | MEASURED | 8 / 8 | True | 0 | 8 |
| 8 | MEASURED | 8 / 8 | True | 0 | 8 |
| 9 | MEASURED | 8 / 8 | True | 0 | 8 |
| 10 | MEASURED | 8 / 8 | True | 0 | 8 |
| 11 | MEASURED | 8 / 8 | True | 0 | 8 |
| 12 | MEASURED | 8 / 8 | True | 0 | 8 |
| 13 | MEASURED | 8 / 8 | True | 0 | 8 |
| 14 | MEASURED | 8 / 8 | True | 0 | 8 |
| 15 | MEASURED | 8 / 8 | True | 0 | 8 |
| 16 | MEASURED | 8 / 8 | True | 0 | 8 |
| 17 | MEASURED | 8 / 8 | True | 0 | 8 |
| 18 | MEASURED | 8 / 8 | True | 0 | 8 |
| 19 | MEASURED | 8 / 8 | True | 0 | 8 |
| 20 | MEASURED | 8 / 8 | True | 0 | 8 |
| 21 | MEASURED | 8 / 8 | True | 0 | 8 |
| 22 | MEASURED | 8 / 8 | True | 0 | 8 |
| 23 | MEASURED | 8 / 8 | True | 0 | 8 |
| 24 | MEASURED | 8 / 8 | True | 0 | 8 |
| 25 | MEASURED | 8 / 8 | True | 0 | 8 |
| 26 | MEASURED | 8 / 8 | True | 0 | 8 |
| 27 | MEASURED | 8 / 8 | True | 0 | 8 |
| 28 | MEASURED | 8 / 8 | True | 0 | 8 |
| 29 | MEASURED | 8 / 8 | True | 0 | 8 |
| 30 | MEASURED | 8 / 8 | True | 0 | 8 |
| 31 | MEASURED | 8 / 8 | True | 0 | 8 |
| 32 | MEASURED | 8 / 8 | True | 0 | 8 |
| 33 | MEASURED | 8 / 8 | True | 0 | 8 |
| 34 | MEASURED | 8 / 8 | True | 0 | 8 |
| 35 | MEASURED | 8 / 8 | True | 0 | 8 |
| 36 | MEASURED | 8 / 8 | True | 0 | 8 |
| 37 | MEASURED | 8 / 8 | True | 0 | 8 |
| 38 | MEASURED | 8 / 8 | True | 0 | 8 |
| 39 | MEASURED | 8 / 8 | True | 0 | 8 |
| 40 | MEASURED | 8 / 8 | True | 0 | 8 |
| 41 | MEASURED | 8 / 8 | True | 0 | 8 |
| 42 | MEASURED | 8 / 8 | True | 0 | 8 |
| 43 | MEASURED | 8 / 8 | True | 0 | 8 |
| 44 | MEASURED | 8 / 8 | True | 0 | 8 |
| 45 | MEASURED | 8 / 8 | True | 0 | 8 |
| 46 | MEASURED | 8 / 8 | True | 0 | 8 |
| 47 | MEASURED | 8 / 8 | True | 0 | 8 |
| 48 | MEASURED | 8 / 8 | True | 0 | 8 |
| 49 | MEASURED | 8 / 8 | True | 0 | 8 |
| 50 | MEASURED | 8 / 8 | True | 0 | 8 |
| 51 | MEASURED | 8 / 8 | True | 0 | 8 |
| 52 | MEASURED | 8 / 8 | True | 0 | 8 |
| 53 | MEASURED | 8 / 8 | True | 0 | 8 |
| 54 | MEASURED | 8 / 8 | True | 0 | 8 |
| 55 | MEASURED | 8 / 8 | True | 0 | 8 |
| 56 | MEASURED | 8 / 8 | True | 0 | 8 |
| 57 | MEASURED | 8 / 8 | True | 0 | 8 |
| 58 | MEASURED | 8 / 8 | True | 0 | 8 |
| 59 | MEASURED | 8 / 8 | True | 0 | 8 |
| 60 | MEASURED | 8 / 8 | True | 0 | 8 |

## Q3 per width: conditional proxy, report only

Q3 cannot establish serving acceptance, exact-token agreement or a token-flip bound. M0d-vs-stock and stock A/A are paired on the same case below. FP32 stream proxies, approximate routing differences, serial eight-rank summation and omitted attention / residual boundaries remain as preregistered.

| layer | case / width | M0d-stock batch | stock A/A batch | M0d-stock row | stock A/A row | M0d-stock bit share | stock A/A bit share | M0d-oracle | nonfinite |
|---|---|---|---|---|---|---|---|---|---|

No eight-rank sums available; Q3 could not be answered.

## Q4 per width against qualification bounds

Missing records are unmeasured; a zero mismatch count only has meaning with the accompanying executed-output count.

`{"cases": 322, "numerics": "PASS", "queued_bits_differ": 0, "queued_outputs": 8400, "soak": "PASS", "soak_runs": 28, "synced_bits_differ": 0, "synced_outputs": 672}`

Per-case bounds: vs oracle batch <= 0.0012, row <= 0.0052; vs stock batch <= max(0.0015, 4 x paired A/A), row <= max(0.0075, 4 x paired A/A); bit share >= A/A - 0.10; independent reference bit share == 1. Per-configuration median vs stock <= 0.001. Below, stock ratios <= 1 and bit margin >= 0 pass. All per-case raw values and bounds are retained in Q4_cases.csv.

| width | cases | max oracle <=.0012 | max oracle row <=.0052 | max stock batch/bound <=1 | max stock row/bound <=1 | min bit margin >=0 | independent exact cases | soaks pass | queued outputs | synced outputs | bit mismatches |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 24 | 23 | 0.000674211421 | 0.00222194719 | 0.423998022 | 0.226683181 | 0.0796651602 | 23 | 2/2 | 600 | 48 | 0 |
| 40 | 23 | 0.000767488359 | 0.00220206657 | 0.448422626 | 0.292894143 | 0.0742187858 | 23 | 2/2 | 600 | 48 | 0 |
| 48 | 23 | 0.000679950175 | 0.00171858644 | 0.381363916 | 0.229144858 | 0.0827423096 | 23 | 2/2 | 600 | 48 | 0 |
| 56 | 23 | 0.000763106181 | 0.00207667762 | 0.424166433 | 0.255978558 | 0.0781014919 | 23 | 2/2 | 600 | 48 | 0 |
| 80 | 23 | 0.000682819346 | 0.00302596455 | 0.374081054 | 0.402762775 | 0.0814850092 | 23 | 2/2 | 600 | 48 | 0 |
| 96 | 23 | 0.000700903708 | 0.00267308698 | 0.380573494 | 0.357313398 | 0.0812037349 | 23 | 2/2 | 600 | 48 | 0 |
| 112 | 23 | 0.000717423537 | 0.00225873161 | 0.407162962 | 0.233936016 | 0.0824502468 | 23 | 2/2 | 600 | 48 | 0 |
| 144 | 23 | 0.000708373333 | 0.00240045757 | 0.36581135 | 0.272610255 | 0.0840630293 | 23 | 2/2 | 600 | 48 | 0 |
| 160 | 23 | 0.000635351211 | 0.00218632729 | 0.359110782 | 0.234822207 | 0.0850723147 | 23 | 2/2 | 600 | 48 | 0 |
| 176 | 23 | 0.000722068699 | 0.0020030179 | 0.376272494 | 0.254423951 | 0.0850047827 | 23 | 2/2 | 600 | 48 | 0 |
| 192 | 23 | 0.000667445331 | 0.00240337325 | 0.382622276 | 0.282432275 | 0.0856732488 | 23 | 2/2 | 600 | 48 | 0 |
| 208 | 23 | 0.00066857714 | 0.00255180737 | 0.366761896 | 0.288718539 | 0.0845146537 | 23 | 2/2 | 600 | 48 | 0 |
| 224 | 23 | 0.000703833365 | 0.00340850476 | 0.367747538 | 0.316587465 | 0.0846202731 | 23 | 2/2 | 600 | 48 | 0 |
| 240 | 23 | 0.000687981357 | 0.00335923158 | 0.373956754 | 0.4451291 | 0.0841156602 | 23 | 2/2 | 600 | 48 | 0 |

| config | median vs stock | bound |
|---|---|---|
| default | 0.000484153683 | 0.001 |
| swapped | 0.000528790441 | 0.001 |

Soak bounds: max_vs_synced <= 0.001; max_vs_oracle <= 0.0018; synced_vs_oracle_max <= 0.0012; synced_spread_max <= 0.001; queued/synced differing outputs == 0; K=8, synced=3, N>=300.

| config | T | N / K / synced | vs synced | vs oracle | synced vs oracle | synced spread | queued / synced differences | pass |
|---|---|---|---|---|---|---|---|---|
| default | 24 | 300 / 8 / 3 | 0 | 0.000748049648 | 0.000748049648 | 0 | 0 / 0 | True |
| default | 40 | 300 / 8 / 3 | 0 | 0.000689999797 | 0.000689999797 | 0 | 0 / 0 | True |
| default | 48 | 300 / 8 / 3 | 0 | 0.00068113768 | 0.00068113768 | 0 | 0 / 0 | True |
| default | 56 | 300 / 8 / 3 | 0 | 0.000765430346 | 0.000765430346 | 0 | 0 / 0 | True |
| default | 80 | 300 / 8 / 3 | 0 | 0.000779160453 | 0.000779160453 | 0 | 0 / 0 | True |
| default | 96 | 300 / 8 / 3 | 0 | 0.000725905786 | 0.000725905786 | 0 | 0 / 0 | True |
| default | 112 | 300 / 8 / 3 | 0 | 0.000781053346 | 0.000781053346 | 0 | 0 / 0 | True |
| default | 144 | 300 / 8 / 3 | 0 | 0.000791256148 | 0.000791256148 | 0 | 0 / 0 | True |
| default | 160 | 300 / 8 / 3 | 0 | 0.00083488452 | 0.00083488452 | 0 | 0 / 0 | True |
| default | 176 | 300 / 8 / 3 | 0 | 0.000788234422 | 0.000788234422 | 0 | 0 / 0 | True |
| default | 192 | 300 / 8 / 3 | 0 | 0.000807741746 | 0.000807741746 | 0 | 0 / 0 | True |
| default | 208 | 300 / 8 / 3 | 0 | 0.000800365608 | 0.000800365608 | 0 | 0 / 0 | True |
| default | 224 | 300 / 8 / 3 | 0 | 0.000795110474 | 0.000795110474 | 0 | 0 / 0 | True |
| default | 240 | 300 / 8 / 3 | 0 | 0.000796294901 | 0.000796294901 | 0 | 0 / 0 | True |
| swapped | 24 | 300 / 8 / 3 | 0 | 0.000748049648 | 0.000748049648 | 0 | 0 / 0 | True |
| swapped | 40 | 300 / 8 / 3 | 0 | 0.000689999797 | 0.000689999797 | 0 | 0 / 0 | True |
| swapped | 48 | 300 / 8 / 3 | 0 | 0.00068113768 | 0.00068113768 | 0 | 0 / 0 | True |
| swapped | 56 | 300 / 8 / 3 | 0 | 0.000765430346 | 0.000765430346 | 0 | 0 / 0 | True |
| swapped | 80 | 300 / 8 / 3 | 0 | 0.000779160453 | 0.000779160453 | 0 | 0 / 0 | True |
| swapped | 96 | 300 / 8 / 3 | 0 | 0.000725905786 | 0.000725905786 | 0 | 0 / 0 | True |
| swapped | 112 | 300 / 8 / 3 | 0 | 0.000781053346 | 0.000781053346 | 0 | 0 / 0 | True |
| swapped | 144 | 300 / 8 / 3 | 0 | 0.000791256148 | 0.000791256148 | 0 | 0 / 0 | True |
| swapped | 160 | 300 / 8 / 3 | 0 | 0.00083488452 | 0.00083488452 | 0 | 0 / 0 | True |
| swapped | 176 | 300 / 8 / 3 | 0 | 0.000788234422 | 0.000788234422 | 0 | 0 / 0 | True |
| swapped | 192 | 300 / 8 / 3 | 0 | 0.000807741746 | 0.000807741746 | 0 | 0 / 0 | True |
| swapped | 208 | 300 / 8 / 3 | 0 | 0.000800365608 | 0.000800365608 | 0 | 0 / 0 | True |
| swapped | 224 | 300 / 8 / 3 | 0 | 0.000795110474 | 0.000795110474 | 0 | 0 / 0 | True |
| swapped | 240 | 300 / 8 / 3 | 0 | 0.000796294901 | 0.000796294901 | 0 | 0 / 0 | True |

## Q5 judge-default build and non-root control

Judge-default root build and report-only non-root control; values copied from retained stage records.

`{"build_failure_ranks": [], "build_root": "/root/.cache/torch_extensions", "builds_selected": ["SC6"], "ended_utc": "2026-11-04T15:07:08Z", "libraries": ["/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a.so", "/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a.so"], "libraries_under_build_root": true, "memory": {"free_before_gib": 139.2, "peak_over_baseline_gib": 32.34, "peak_used_gib": 33.55, "samples": 762, "total_gib": 140.4, "used_before_gib": 1.2}, "memory_gate": {"free_gib": 139.2, "need_gib": 48.0}, "oom_ranks": [], "ranks": [{"build": "SC6", "defines": [["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1", "-DOKC_MRND=2", "-DOKC_DET=1"], ["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1", "-DOKC_WGSDAI=0", "-DOKC_MRND=2", "-DOKC_DET=1"]], "env": {"capability": [9, 0], "device": "NVIDIA H200", "local": false, "module_md5": {"m0": "76df71b3c0562e147f51eee0a17da80d", "m0b": "bd7e7e948ad5f02ce33ad3707b19d6b6", "m0c": "52478b9e2cb8161ff7a35a3ddf0698f2", "m0d": "36e9d2b9711455b78be3d1de0f9525e4"}, "patch_md5": "d3dc7926f67935872d8a0234ffd25c6b", "sglang_environ": "/tmp/rp_tree_fl1xie/python/sglang/srt/environ.py", "torch": "2.14.1+cu130", "tree_module": "/tmp/rp_tree_fl1xie/python/sglang/srt/layers/moe/muse_spark_fast_moe.py", "utc": "2026-11-04T15:03:36Z"}, "forwards": [{"T": 1, "nonfinite": 0, "shape": [1, 4096]}, {"T": 8, "nonfinite": 0, "shape": [8, 4096]}, {"T": 32, "nonfinite": 0, "shape": [32, 4096]}, {"T": 256, "nonfinite": 0, "shape": [256, 4096]}], "give_up": [], "hook_s": 165.309, "hook_wall_s": 165.31, "libraries": ["/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a.so", "/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a.so"], "log": ["[fast-moe m0d] experts@0: fast path, prmt=1 sc6=1 eager_done_a=1/0 (chunks outside/inside 4..32 tokens) stock_rounding=2 det=1, build 153.8s, repack 1.60s, test 9.92s, bank 0.8203 GiB, self-test T1:r1.1e-03 T2:r1.0e-03 T3:r9.3e-04 T4:r7.6e-04 T5:r1.2e-03 T6:r1.4e-03 T7:r1.0e-03 T8:8.6e-04/r1.3e-03 T16:8.0e-04/r1.3e-03 T17:8.5e-04/r1.1e-03 T32:7.3e-04/r1.2e-03 T128:7.8e-04/r1.7e-03 T256:7.7e-04/r1.4e-03 T385:7.9e-04/r1.8e-03 T400:7.7e-04/r1.7e-03 T<8x28:7.5e-04 iso32:5.5e-04/r1.4e-03/e1.4e-03 iso128:5.0e-04/r2.4e-03/e1.2e-03 empty:0"], "memory_gib": {"max_allocated": 2.764, "max_reserved": 3.371}, "module_file": "/tmp/rp_tree_fl1xie/python/sglang/srt/layers/moe/muse_spark_fast_moe.py", "module_seconds": {"build": 153.8, "repack": 1.6, "test": 9.92}, "natives_freed": ["gate_up_proj", "gate_up_proj_weight_scale", "gate_up_proj_weight_scale_2", "down_proj", "down_proj_weight_scale", "down_proj_weight_scale_2"], "oom": false, "path": "FAST", "pid": 160, "rank": 0, "rc": 0, "selftest_logged": "T1:r1.1e-03 T2:r1.0e-03 T3:r9.3e-04 T4:r7.6e-04 T5:r1.2e-03 T6:r1.4e-03 T7:r1.0e-03 T8:8.6e-04/r1.3e-03 T16:8.0e-04/r1.3e-03 T17:8.5e-04/r1.1e-03 T32:7.3e-04/r1.2e-03 T128:7.8e-04/r1.7e-03 T256:7.7e-04/r1.4e-03 T385:7.9e-04/r1.8e-03 T400:7.7e-04/r1.7e-03 T<8x28:7.5e-04 iso32:5.5e-04/r1.4e-03/e1.4e-03 iso128:5.0e-04/r2.4e-03/e1.2e-03 empty:0", "server_flags": {"enable_pdmux": false, "enable_single_batch_overlap": false, "enable_two_batch_overlap": false, "moe_runner_backend": "MoeRunnerBackend.MARLIN", "published": "explicit --quantization modelopt_fp4 --moe-runner-backend marlin"}, "stage": "q5rank", "t_end": 1793804803.2323925, "t_hook_end": 1793804803.2042937, "t_hook_start": 1793804637.895025, "t_start": 1793804616.2515104, "verdict": "OK", "wall_s": 188.36}, {"build": "SC6", "defines": [["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1", "-DOKC_MRND=2", "-DOKC_DET=1"], ["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1", "-DOKC_WGSDAI=0", "-DOKC_MRND=2", "-DOKC_DET=1"]], "env": {"capability": [9, 0], "device": "NVIDIA H200", "local": false, "module_md5": {"m0": "76df71b3c0562e147f51eee0a17da80d", "m0b": "bd7e7e948ad5f02ce33ad3707b19d6b6", "m0c": "52478b9e2cb8161ff7a35a3ddf0698f2", "m0d": "36e9d2b9711455b78be3d1de0f9525e4"}, "patch_md5": "d3dc7926f67935872d8a0234ffd25c6b", "sglang_environ": "/tmp/rp_tree_fl1xie/python/sglang/srt/environ.py", "torch": "2.14.1+cu130", "tree_module": "/tmp/rp_tree_fl1xie/python/sglang/srt/layers/moe/muse_spark_fast_moe.py", "utc": "2026-11-04T15:03:36Z"}, "forwards": [{"T": 1, "nonfinite": 0, "shape": [1, 4096]}, {"T": 8, "nonfinite": 0, "shape": [8, 4096]}, {"T": 32, "nonfinite": 0, "shape": [32, 4096]}, {"T": 256, "nonfinite": 0, "shape": [256, 4096]}], "give_up": [], "hook_s": 165.333, "hook_wall_s": 165.33, "libraries": ["/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a.so", "/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a.so"], "log": ["[fast-moe m0d] experts@32: fast path, prmt=1 sc6=1 eager_done_a=1/0 (chunks outside/inside 4..32 tokens) stock_rounding=2 det=1, build 153.9s, repack 1.51s, test 9.89s, bank 0.8203 GiB, self-test T1:r4.6e-04 T2:r8.4e-04 T3:r1.1e-03 T4:r1.2e-03 T5:r1.0e-03 T6:r1.1e-03 T7:r1.1e-03 T8:9.6e-04/r1.4e-03 T16:8.3e-04/r1.2e-03 T17:8.4e-04/r1.2e-03 T32:6.6e-04/r1.4e-03 T128:7.5e-04/r1.4e-03 T256:7.5e-04/r1.4e-03 T385:8.2e-04/r1.9e-03 T400:7.6e-04/r1.7e-03 T<8x28:7.7e-04 iso32:5.3e-04/r1.5e-03/e1.5e-03 iso128:5.1e-04/r2.3e-03/e1.1e-03 empty:0"], "memory_gib": {"max_allocated": 2.764, "max_reserved": 3.373}, "module_file": "/tmp/rp_tree_fl1xie/python/sglang/srt/layers/moe/muse_spark_fast_moe.py", "module_seconds": {"build": 153.9, "repack": 1.51, "test": 9.89}, "natives_freed": ["gate_up_proj", "gate_up_proj_weight_scale", "gate_up_proj_weight_scale_2", "down_proj", "down_proj_weight_scale", "down_proj_weight_scale_2"], "oom": false, "path": "FAST", "pid": 161, "rank": 1, "rc": 0, "selftest_logged": "T1:r4.6e-04 T2:r8.4e-04 T3:r1.1e-03 T4:r1.2e-03 T5:r1.0e-03 T6:r1.1e-03 T7:r1.1e-03 T8:9.6e-04/r1.4e-03 T16:8.3e-04/r1.2e-03 T17:8.4e-04/r1.2e-03 T32:6.6e-04/r1.4e-03 T128:7.5e-04/r1.4e-03 T256:7.5e-04/r1.4e-03 T385:8.2e-04/r1.9e-03 T400:7.6e-04/r1.7e-03 T<8x28:7.7e-04 iso32:5.3e-04/r1.5e-03/e1.5e-03 iso128:5.1e-04/r2.3e-03/e1.1e-03 empty:0", "server_flags": {"enable_pdmux": false, "enable_single_batch_overlap": false, "enable_two_batch_overlap": false, "moe_runner_backend": "MoeRunnerBackend.MARLIN", "published": "explicit --quantization modelopt_fp4 --moe-runner-backend marlin"}, "stage": "q5rank", "t_end": 1793804803.2555752, "t_hook_end": 1793804803.2282126, "t_hook_start": 1793804637.8948102, "t_start": 1793804616.2342935, "verdict": "OK", "wall_s": 188.38}, {"build": "SC6", "defines": [["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1", "-DOKC_MRND=2", "-DOKC_DET=1"], ["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1", "-DOKC_WGSDAI=0", "-DOKC_MRND=2", "-DOKC_DET=1"]], "env": {"capability": [9, 0], "device": "NVIDIA H200", "local": false, "module_md5": {"m0": "76df71b3c0562e147f51eee0a17da80d", "m0b": "bd7e7e948ad5f02ce33ad3707b19d6b6", "m0c": "52478b9e2cb8161ff7a35a3ddf0698f2", "m0d": "36e9d2b9711455b78be3d1de0f9525e4"}, "patch_md5": "d3dc7926f67935872d8a0234ffd25c6b", "sglang_environ": "/tmp/rp_tree_fl1xie/python/sglang/srt/environ.py", "torch": "2.14.1+cu130", "tree_module": "/tmp/rp_tree_fl1xie/python/sglang/srt/layers/moe/muse_spark_fast_moe.py", "utc": "2026-11-04T15:03:36Z"}, "forwards": [{"T": 1, "nonfinite": 0, "shape": [1, 4096]}, {"T": 8, "nonfinite": 0, "shape": [8, 4096]}, {"T": 32, "nonfinite": 0, "shape": [32, 4096]}, {"T": 256, "nonfinite": 0, "shape": [256, 4096]}], "give_up": [], "hook_s": 165.315, "hook_wall_s": 165.32, "libraries": ["/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a.so", "/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a.so"], "log": ["[fast-moe m0d] experts@64: fast path, prmt=1 sc6=1 eager_done_a=1/0 (chunks outside/inside 4..32 tokens) stock_rounding=2 det=1, build 153.8s, repack 1.60s, test 9.92s, bank 0.8203 GiB, self-test T1:r6.2e-04 T2:r1.1e-03 T3:r1.2e-03 T4:r8.4e-04 T5:r9.1e-04 T6:r1.3e-03 T7:r1.2e-03 T8:9.1e-04/r1.8e-03 T16:9.0e-04/r1.5e-03 T17:7.6e-04/r1.2e-03 T32:7.4e-04/r1.2e-03 T128:7.7e-04/r1.5e-03 T256:7.6e-04/r1.4e-03 T385:7.9e-04/r1.6e-03 T400:7.9e-04/r1.6e-03 T<8x28:7.7e-04 iso32:5.3e-04/r1.6e-03/e1.6e-03 iso128:5.3e-04/r2.3e-03/e1.2e-03 empty:0"], "memory_gib": {"max_allocated": 2.766, "max_reserved": 3.371}, "module_file": "/tmp/rp_tree_fl1xie/python/sglang/srt/layers/moe/muse_spark_fast_moe.py", "module_seconds": {"build": 153.8, "repack": 1.6, "test": 9.92}, "natives_freed": ["gate_up_proj", "gate_up_proj_weight_scale", "gate_up_proj_weight_scale_2", "down_proj", "down_proj_weight_scale", "down_proj_weight_scale_2"], "oom": false, "path": "FAST", "pid": 162, "rank": 2, "rc": 0, "selftest_logged": "T1:r6.2e-04 T2:r1.1e-03 T3:r1.2e-03 T4:r8.4e-04 T5:r9.1e-04 T6:r1.3e-03 T7:r1.2e-03 T8:9.1e-04/r1.8e-03 T16:9.0e-04/r1.5e-03 T17:7.6e-04/r1.2e-03 T32:7.4e-04/r1.2e-03 T128:7.7e-04/r1.5e-03 T256:7.6e-04/r1.4e-03 T385:7.9e-04/r1.6e-03 T400:7.9e-04/r1.6e-03 T<8x28:7.7e-04 iso32:5.3e-04/r1.6e-03/e1.6e-03 iso128:5.3e-04/r2.3e-03/e1.2e-03 empty:0", "server_flags": {"enable_pdmux": false, "enable_single_batch_overlap": false, "enable_two_batch_overlap": false, "moe_runner_backend": "MoeRunnerBackend.MARLIN", "published": "explicit --quantization modelopt_fp4 --moe-runner-backend marlin"}, "stage": "q5rank", "t_end": 1793804803.2377682, "t_hook_end": 1793804803.2093456, "t_hook_start": 1793804637.8943346, "t_start": 1793804616.156851, "verdict": "OK", "wall_s": 188.36}, {"build": "SC6", "defines": [["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1", "-DOKC_MRND=2", "-DOKC_DET=1"], ["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1", "-DOKC_WGSDAI=0", "-DOKC_MRND=2", "-DOKC_DET=1"]], "env": {"capability": [9, 0], "device": "NVIDIA H200", "local": false, "module_md5": {"m0": "76df71b3c0562e147f51eee0a17da80d", "m0b": "bd7e7e948ad5f02ce33ad3707b19d6b6", "m0c": "52478b9e2cb8161ff7a35a3ddf0698f2", "m0d": "36e9d2b9711455b78be3d1de0f9525e4"}, "patch_md5": "d3dc7926f67935872d8a0234ffd25c6b", "sglang_environ": "/tmp/rp_tree_fl1xie/python/sglang/srt/environ.py", "torch": "2.14.1+cu130", "tree_module": "/tmp/rp_tree_fl1xie/python/sglang/srt/layers/moe/muse_spark_fast_moe.py", "utc": "2026-11-04T15:03:36Z"}, "forwards": [{"T": 1, "nonfinite": 0, "shape": [1, 4096]}, {"T": 8, "nonfinite": 0, "shape": [8, 4096]}, {"T": 32, "nonfinite": 0, "shape": [32, 4096]}, {"T": 256, "nonfinite": 0, "shape": [256, 4096]}], "give_up": [], "hook_s": 165.34, "hook_wall_s": 165.34, "libraries": ["/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a.so", "/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a.so"], "log": ["[fast-moe m0d] experts@96: fast path, prmt=1 sc6=1 eager_done_a=1/0 (chunks outside/inside 4..32 tokens) stock_rounding=2 det=1, build 153.9s, repack 1.52s, test 9.90s, bank 0.8203 GiB, self-test T1:r1.0e-03 T2:r1.1e-03 T3:r5.9e-04 T4:r9.3e-04 T5:r1.3e-03 T6:r1.2e-03 T7:r7.5e-04 T8:7.7e-04/r9.8e-04 T16:6.9e-04/r1.1e-03 T17:8.3e-04/r1.2e-03 T32:6.9e-04/r1.3e-03 T128:7.5e-04/r1.4e-03 T256:7.6e-04/r1.7e-03 T385:8.0e-04/r1.9e-03 T400:7.7e-04/r1.8e-03 T<8x28:6.9e-04 iso32:5.4e-04/r1.5e-03/e1.5e-03 iso128:5.2e-04/r2.4e-03/e1.2e-03 empty:0"], "memory_gib": {"max_allocated": 2.765, "max_reserved": 3.371}, "module_file": "/tmp/rp_tree_fl1xie/python/sglang/srt/layers/moe/muse_spark_fast_moe.py", "module_seconds": {"build": 153.9, "repack": 1.52, "test": 9.9}, "natives_freed": ["gate_up_proj", "gate_up_proj_weight_scale", "gate_up_proj_weight_scale_2", "down_proj", "down_proj_weight_scale", "down_proj_weight_scale_2"], "oom": false, "path": "FAST", "pid": 163, "rank": 3, "rc": 0, "selftest_logged": "T1:r1.0e-03 T2:r1.1e-03 T3:r5.9e-04 T4:r9.3e-04 T5:r1.3e-03 T6:r1.2e-03 T7:r7.5e-04 T8:7.7e-04/r9.8e-04 T16:6.9e-04/r1.1e-03 T17:8.3e-04/r1.2e-03 T32:6.9e-04/r1.3e-03 T128:7.5e-04/r1.4e-03 T256:7.6e-04/r1.7e-03 T385:8.0e-04/r1.9e-03 T400:7.7e-04/r1.8e-03 T<8x28:6.9e-04 iso32:5.4e-04/r1.5e-03/e1.5e-03 iso128:5.2e-04/r2.4e-03/e1.2e-03 empty:0", "server_flags": {"enable_pdmux": false, "enable_single_batch_overlap": false, "enable_two_batch_overlap": false, "moe_runner_backend": "MoeRunnerBackend.MARLIN", "published": "explicit --quantization modelopt_fp4 --moe-runner-backend marlin"}, "stage": "q5rank", "t_end": 1793804803.2602248, "t_hook_end": 1793804803.2342503, "t_hook_start": 1793804637.8942034, "t_start": 1793804616.2283654, "verdict": "OK", "wall_s": 188.39}, {"build": "SC6", "defines": [["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1", "-DOKC_MRND=2", "-DOKC_DET=1"], ["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1", "-DOKC_WGSDAI=0", "-DOKC_MRND=2", "-DOKC_DET=1"]], "env": {"capability": [9, 0], "device": "NVIDIA H200", "local": false, "module_md5": {"m0": "76df71b3c0562e147f51eee0a17da80d", "m0b": "bd7e7e948ad5f02ce33ad3707b19d6b6", "m0c": "52478b9e2cb8161ff7a35a3ddf0698f2", "m0d": "36e9d2b9711455b78be3d1de0f9525e4"}, "patch_md5": "d3dc7926f67935872d8a0234ffd25c6b", "sglang_environ": "/tmp/rp_tree_fl1xie/python/sglang/srt/environ.py", "torch": "2.14.1+cu130", "tree_module": "/tmp/rp_tree_fl1xie/python/sglang/srt/layers/moe/muse_spark_fast_moe.py", "utc": "2026-11-04T15:03:36Z"}, "forwards": [{"T": 1, "nonfinite": 0, "shape": [1, 4096]}, {"T": 8, "nonfinite": 0, "shape": [8, 4096]}, {"T": 32, "nonfinite": 0, "shape": [32, 4096]}, {"T": 256, "nonfinite": 0, "shape": [256, 4096]}], "give_up": [], "hook_s": 165.275, "hook_wall_s": 165.28, "libraries": ["/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a.so", "/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a.so"], "log": ["[fast-moe m0d] experts@128: fast path, prmt=1 sc6=1 eager_done_a=1/0 (chunks outside/inside 4..32 tokens) stock_rounding=2 det=1, build 153.6s, repack 1.59s, test 10.05s, bank 0.8203 GiB, self-test T1:r4.6e-04 T2:r1.0e-03 T3:r9.2e-04 T4:r1.1e-03 T5:r7.3e-04 T6:r1.4e-03 T7:r1.1e-03 T8:7.5e-04/r1.0e-03 T16:8.2e-04/r1.3e-03 T17:8.0e-04/r1.3e-03 T32:7.9e-04/r1.3e-03 T128:7.2e-04/r1.6e-03 T256:7.7e-04/r1.5e-03 T385:7.9e-04/r1.9e-03 T400:7.7e-04/r1.8e-03 T<8x28:7.6e-04 iso32:5.3e-04/r1.6e-03/e1.6e-03 iso128:5.2e-04/r2.4e-03/e1.2e-03 empty:0"], "memory_gib": {"max_allocated": 2.765, "max_reserved": 3.371}, "module_file": "/tmp/rp_tree_fl1xie/python/sglang/srt/layers/moe/muse_spark_fast_moe.py", "module_seconds": {"build": 153.6, "repack": 1.59, "test": 10.05}, "natives_freed": ["gate_up_proj", "gate_up_proj_weight_scale", "gate_up_proj_weight_scale_2", "down_proj", "down_proj_weight_scale", "down_proj_weight_scale_2"], "oom": false, "path": "FAST", "pid": 164, "rank": 4, "rc": 0, "selftest_logged": "T1:r4.6e-04 T2:r1.0e-03 T3:r9.2e-04 T4:r1.1e-03 T5:r7.3e-04 T6:r1.4e-03 T7:r1.1e-03 T8:7.5e-04/r1.0e-03 T16:8.2e-04/r1.3e-03 T17:8.0e-04/r1.3e-03 T32:7.9e-04/r1.3e-03 T128:7.2e-04/r1.6e-03 T256:7.7e-04/r1.5e-03 T385:7.9e-04/r1.9e-03 T400:7.7e-04/r1.8e-03 T<8x28:7.6e-04 iso32:5.3e-04/r1.6e-03/e1.6e-03 iso128:5.2e-04/r2.4e-03/e1.2e-03 empty:0", "server_flags": {"enable_pdmux": false, "enable_single_batch_overlap": false, "enable_two_batch_overlap": false, "moe_runner_backend": "MoeRunnerBackend.MARLIN", "published": "explicit --quantization modelopt_fp4 --moe-runner-backend marlin"}, "stage": "q5rank", "t_end": 1793804803.2107604, "t_hook_end": 1793804803.1745534, "t_hook_start": 1793804637.8988736, "t_start": 1793804616.183658, "verdict": "OK", "wall_s": 188.34}, {"build": "SC6", "defines": [["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1", "-DOKC_MRND=2", "-DOKC_DET=1"], ["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1", "-DOKC_WGSDAI=0", "-DOKC_MRND=2", "-DOKC_DET=1"]], "env": {"capability": [9, 0], "device": "NVIDIA H200", "local": false, "module_md5": {"m0": "76df71b3c0562e147f51eee0a17da80d", "m0b": "bd7e7e948ad5f02ce33ad3707b19d6b6", "m0c": "52478b9e2cb8161ff7a35a3ddf0698f2", "m0d": "36e9d2b9711455b78be3d1de0f9525e4"}, "patch_md5": "d3dc7926f67935872d8a0234ffd25c6b", "sglang_environ": "/tmp/rp_tree_fl1xie/python/sglang/srt/environ.py", "torch": "2.14.1+cu130", "tree_module": "/tmp/rp_tree_fl1xie/python/sglang/srt/layers/moe/muse_spark_fast_moe.py", "utc": "2026-11-04T15:03:36Z"}, "forwards": [{"T": 1, "nonfinite": 0, "shape": [1, 4096]}, {"T": 8, "nonfinite": 0, "shape": [8, 4096]}, {"T": 32, "nonfinite": 0, "shape": [32, 4096]}, {"T": 256, "nonfinite": 0, "shape": [256, 4096]}], "give_up": [], "hook_s": 165.264, "hook_wall_s": 165.26, "libraries": ["/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a.so", "/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a.so"], "log": ["[fast-moe m0d] experts@160: fast path, prmt=1 sc6=1 eager_done_a=1/0 (chunks outside/inside 4..32 tokens) stock_rounding=2 det=1, build 153.5s, repack 1.55s, test 10.20s, bank 0.8203 GiB, self-test T1:r5.1e-04 T2:r1.1e-03 T3:r1.0e-03 T4:r9.3e-04 T5:r1.2e-03 T6:r6.6e-04 T7:r9.5e-04 T8:7.9e-04/r1.4e-03 T16:8.9e-04/r1.5e-03 T17:7.2e-04/r9.7e-04 T32:6.6e-04/r1.1e-03 T128:7.7e-04/r1.7e-03 T256:7.5e-04/r1.6e-03 T385:8.2e-04/r2.2e-03 T400:7.9e-04/r2.2e-03 T<8x28:7.4e-04 iso32:5.6e-04/r1.6e-03/e1.6e-03 iso128:5.1e-04/r2.3e-03/e1.2e-03 empty:0"], "memory_gib": {"max_allocated": 2.765, "max_reserved": 3.371}, "module_file": "/tmp/rp_tree_fl1xie/python/sglang/srt/layers/moe/muse_spark_fast_moe.py", "module_seconds": {"build": 153.5, "repack": 1.55, "test": 10.2}, "natives_freed": ["gate_up_proj", "gate_up_proj_weight_scale", "gate_up_proj_weight_scale_2", "down_proj", "down_proj_weight_scale", "down_proj_weight_scale_2"], "oom": false, "path": "FAST", "pid": 165, "rank": 5, "rc": 0, "selftest_logged": "T1:r5.1e-04 T2:r1.1e-03 T3:r1.0e-03 T4:r9.3e-04 T5:r1.2e-03 T6:r6.6e-04 T7:r9.5e-04 T8:7.9e-04/r1.4e-03 T16:8.9e-04/r1.5e-03 T17:7.2e-04/r9.7e-04 T32:6.6e-04/r1.1e-03 T128:7.7e-04/r1.7e-03 T256:7.5e-04/r1.6e-03 T385:8.2e-04/r2.2e-03 T400:7.9e-04/r2.2e-03 T<8x28:7.4e-04 iso32:5.6e-04/r1.6e-03/e1.6e-03 iso128:5.1e-04/r2.3e-03/e1.2e-03 empty:0", "server_flags": {"enable_pdmux": false, "enable_single_batch_overlap": false, "enable_two_batch_overlap": false, "moe_runner_backend": "MoeRunnerBackend.MARLIN", "published": "explicit --quantization modelopt_fp4 --moe-runner-backend marlin"}, "stage": "q5rank", "t_end": 1793804803.2056127, "t_hook_end": 1793804803.1582904, "t_hook_start": 1793804637.8940847, "t_start": 1793804616.2522433, "verdict": "OK", "wall_s": 188.33}, {"build": "SC6", "defines": [["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1", "-DOKC_MRND=2", "-DOKC_DET=1"], ["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1", "-DOKC_WGSDAI=0", "-DOKC_MRND=2", "-DOKC_DET=1"]], "env": {"capability": [9, 0], "device": "NVIDIA H200", "local": false, "module_md5": {"m0": "76df71b3c0562e147f51eee0a17da80d", "m0b": "bd7e7e948ad5f02ce33ad3707b19d6b6", "m0c": "52478b9e2cb8161ff7a35a3ddf0698f2", "m0d": "36e9d2b9711455b78be3d1de0f9525e4"}, "patch_md5": "d3dc7926f67935872d8a0234ffd25c6b", "sglang_environ": "/tmp/rp_tree_fl1xie/python/sglang/srt/environ.py", "torch": "2.14.1+cu130", "tree_module": "/tmp/rp_tree_fl1xie/python/sglang/srt/layers/moe/muse_spark_fast_moe.py", "utc": "2026-11-04T15:03:36Z"}, "forwards": [{"T": 1, "nonfinite": 0, "shape": [1, 4096]}, {"T": 8, "nonfinite": 0, "shape": [8, 4096]}, {"T": 32, "nonfinite": 0, "shape": [32, 4096]}, {"T": 256, "nonfinite": 0, "shape": [256, 4096]}], "give_up": [], "hook_s": 165.321, "hook_wall_s": 165.32, "libraries": ["/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a.so", "/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a.so"], "log": ["[fast-moe m0d] experts@192: fast path, prmt=1 sc6=1 eager_done_a=1/0 (chunks outside/inside 4..32 tokens) stock_rounding=2 det=1, build 153.7s, repack 1.61s, test 10.02s, bank 0.8203 GiB, self-test T1:r9.0e-04 T2:r8.5e-04 T3:r1.0e-03 T4:r7.3e-04 T5:r8.7e-04 T6:r8.7e-04 T7:r9.9e-04 T8:7.3e-04/r9.8e-04 T16:8.6e-04/r1.2e-03 T17:7.0e-04/r1.2e-03 T32:7.4e-04/r1.2e-03 T128:7.4e-04/r1.5e-03 T256:7.6e-04/r1.5e-03 T385:8.0e-04/r2.1e-03 T400:7.7e-04/r1.6e-03 T<8x28:7.1e-04 iso32:5.2e-04/r1.4e-03/e1.4e-03 iso128:5.2e-04/r2.4e-03/e1.3e-03 empty:0"], "memory_gib": {"max_allocated": 2.765, "max_reserved": 3.371}, "module_file": "/tmp/rp_tree_fl1xie/python/sglang/srt/layers/moe/muse_spark_fast_moe.py", "module_seconds": {"build": 153.7, "repack": 1.61, "test": 10.02}, "natives_freed": ["gate_up_proj", "gate_up_proj_weight_scale", "gate_up_proj_weight_scale_2", "down_proj", "down_proj_weight_scale", "down_proj_weight_scale_2"], "oom": false, "path": "FAST", "pid": 166, "rank": 6, "rc": 0, "selftest_logged": "T1:r9.0e-04 T2:r8.5e-04 T3:r1.0e-03 T4:r7.3e-04 T5:r8.7e-04 T6:r8.7e-04 T7:r9.9e-04 T8:7.3e-04/r9.8e-04 T16:8.6e-04/r1.2e-03 T17:7.0e-04/r1.2e-03 T32:7.4e-04/r1.2e-03 T128:7.4e-04/r1.5e-03 T256:7.6e-04/r1.5e-03 T385:8.0e-04/r2.1e-03 T400:7.7e-04/r1.6e-03 T<8x28:7.1e-04 iso32:5.2e-04/r1.4e-03/e1.4e-03 iso128:5.2e-04/r2.4e-03/e1.3e-03 empty:0", "server_flags": {"enable_pdmux": false, "enable_single_batch_overlap": false, "enable_two_batch_overlap": false, "moe_runner_backend": "MoeRunnerBackend.MARLIN", "published": "explicit --quantization modelopt_fp4 --moe-runner-backend marlin"}, "stage": "q5rank", "t_end": 1793804803.24387, "t_hook_end": 1793804803.2153454, "t_hook_start": 1793804637.8942888, "t_start": 1793804616.1998577, "verdict": "OK", "wall_s": 188.37}, {"build": "SC6", "defines": [["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1", "-DOKC_MRND=2", "-DOKC_DET=1"], ["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1", "-DOKC_WGSDAI=0", "-DOKC_MRND=2", "-DOKC_DET=1"]], "env": {"capability": [9, 0], "device": "NVIDIA H200", "local": false, "module_md5": {"m0": "76df71b3c0562e147f51eee0a17da80d", "m0b": "bd7e7e948ad5f02ce33ad3707b19d6b6", "m0c": "52478b9e2cb8161ff7a35a3ddf0698f2", "m0d": "36e9d2b9711455b78be3d1de0f9525e4"}, "patch_md5": "d3dc7926f67935872d8a0234ffd25c6b", "sglang_environ": "/tmp/rp_tree_fl1xie/python/sglang/srt/environ.py", "torch": "2.14.1+cu130", "tree_module": "/tmp/rp_tree_fl1xie/python/sglang/srt/layers/moe/muse_spark_fast_moe.py", "utc": "2026-11-04T15:03:36Z"}, "forwards": [{"T": 1, "nonfinite": 0, "shape": [1, 4096]}, {"T": 8, "nonfinite": 0, "shape": [8, 4096]}, {"T": 32, "nonfinite": 0, "shape": [32, 4096]}, {"T": 256, "nonfinite": 0, "shape": [256, 4096]}], "give_up": [], "hook_s": 165.245, "hook_wall_s": 165.25, "libraries": ["/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a.so", "/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a.so"], "log": ["[fast-moe m0d] experts@224: fast path, prmt=1 sc6=1 eager_done_a=1/0 (chunks outside/inside 4..32 tokens) stock_rounding=2 det=1, build 153.6s, repack 1.47s, test 10.22s, bank 0.8203 GiB, self-test T1:r8.4e-04 T2:r8.6e-04 T3:r8.7e-04 T4:r9.2e-04 T5:r1.3e-03 T6:r1.2e-03 T7:r1.1e-03 T8:8.6e-04/r1.2e-03 T16:7.2e-04/r1.3e-03 T17:7.0e-04/r1.1e-03 T32:7.3e-04/r1.1e-03 T128:7.4e-04/r1.3e-03 T256:7.7e-04/r1.7e-03 T385:8.0e-04/r1.7e-03 T400:7.8e-04/r1.6e-03 T<8x28:7.7e-04 iso32:5.5e-04/r1.6e-03/e1.6e-03 iso128:5.1e-04/r2.5e-03/e1.3e-03 empty:0"], "memory_gib": {"max_allocated": 2.765, "max_reserved": 3.371}, "module_file": "/tmp/rp_tree_fl1xie/python/sglang/srt/layers/moe/muse_spark_fast_moe.py", "module_seconds": {"build": 153.6, "repack": 1.47, "test": 10.22}, "natives_freed": ["gate_up_proj", "gate_up_proj_weight_scale", "gate_up_proj_weight_scale_2", "down_proj", "down_proj_weight_scale", "down_proj_weight_scale_2"], "oom": false, "path": "FAST", "pid": 167, "rank": 7, "rc": 0, "selftest_logged": "T1:r8.4e-04 T2:r8.6e-04 T3:r8.7e-04 T4:r9.2e-04 T5:r1.3e-03 T6:r1.2e-03 T7:r1.1e-03 T8:8.6e-04/r1.2e-03 T16:7.2e-04/r1.3e-03 T17:7.0e-04/r1.1e-03 T32:7.3e-04/r1.1e-03 T128:7.4e-04/r1.3e-03 T256:7.7e-04/r1.7e-03 T385:8.0e-04/r1.7e-03 T400:7.8e-04/r1.6e-03 T<8x28:7.7e-04 iso32:5.5e-04/r1.6e-03/e1.6e-03 iso128:5.1e-04/r2.5e-03/e1.3e-03 empty:0", "server_flags": {"enable_pdmux": false, "enable_single_batch_overlap": false, "enable_two_batch_overlap": false, "moe_runner_backend": "MoeRunnerBackend.MARLIN", "published": "explicit --quantization modelopt_fp4 --moe-runner-backend marlin"}, "stage": "q5rank", "t_end": 1793804803.2064557, "t_hook_end": 1793804803.1394656, "t_hook_start": 1793804637.8944643, "t_start": 1793804616.24812, "verdict": "OK", "wall_s": 188.33}], "ranks_wall_s": 190.83, "ready_ranks": [0, 1, 2, 3, 4, 5, 6, 7], "started_utc": "2026-11-04T15:03:16Z", "t_go": 1793804637.8779886, "verdict": "PASS"}`

| rank | rc / verdict | path / build | hook start | hook wall s | module build / repack / test s | give-up / reason | libraries |
|---|---|---|---|---|---|---|---|
| 0 | 0 / OK | FAST / SC6 | 1793804637.895025 | 165.31 | `{"build": 153.8, "repack": 1.6, "test": 9.92}` | `null` | `["/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a.so", "/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a.so"]` |
| 1 | 0 / OK | FAST / SC6 | 1793804637.8948102 | 165.33 | `{"build": 153.9, "repack": 1.51, "test": 9.89}` | `null` | `["/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a.so", "/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a.so"]` |
| 2 | 0 / OK | FAST / SC6 | 1793804637.8943346 | 165.32 | `{"build": 153.8, "repack": 1.6, "test": 9.92}` | `null` | `["/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a.so", "/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a.so"]` |
| 3 | 0 / OK | FAST / SC6 | 1793804637.8942034 | 165.34 | `{"build": 153.9, "repack": 1.52, "test": 9.9}` | `null` | `["/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a.so", "/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a.so"]` |
| 4 | 0 / OK | FAST / SC6 | 1793804637.8988736 | 165.28 | `{"build": 153.6, "repack": 1.59, "test": 10.05}` | `null` | `["/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a.so", "/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a.so"]` |
| 5 | 0 / OK | FAST / SC6 | 1793804637.8940847 | 165.26 | `{"build": 153.5, "repack": 1.55, "test": 10.2}` | `null` | `["/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a.so", "/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a.so"]` |
| 6 | 0 / OK | FAST / SC6 | 1793804637.8942888 | 165.32 | `{"build": 153.7, "repack": 1.61, "test": 10.02}` | `null` | `["/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a.so", "/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a.so"]` |
| 7 | 0 / OK | FAST / SC6 | 1793804637.8944643 | 165.25 | `{"build": 153.6, "repack": 1.47, "test": 10.22}` | `null` | `["/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a.so", "/root/.cache/torch_extensions/py312_cu130/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a/sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_wgsdai0_okc_mrnd2_okc_det1_okc_dq71_sm90a.so"]` |

q5nonroot (report only): `{"ended_utc": "2026-11-04T15:13:42Z", "error": "PermissionError: [Errno 13] Permission denied: '/nonexistent'", "process": {"HOME": "/nonexistent", "build_root": "/nonexistent/.cache/torch_extensions", "gid": 1001, "uid": 1001}, "stage": "q5nonroot", "started_utc": "2026-11-04T15:13:40Z", "traceback": "Traceback (most recent call last):\n  File \"/home/okc/MuseSparkKernelChallenge/serving/m0_20261104_realprobe/box/realprobe.py\", line 231, in stage_main\n    res = fn(a, out, res)\n          ^^^^^^^^^^^^^^^\n  File \"/home/okc/MuseSparkKernelChallenge/serving/m0_20261104_realprobe/box/realprobe.py\", line 623, in stage_q5nonroot\n    res[\"env\"] = pins_check(B)\n                 ^^^^^^^^^^^^^\n  File \"/home/okc/MuseSparkKernelChallenge/serving/m0_20261104_realprobe/box/realprobe.py\", line 117, in pins_check\n    info = B.env_check()\n           ^^^^^^^^^^^^^\n  File \"/home/okc/MuseSparkKernelChallenge/serving/m0_20261103/box/m0_box.py\", line 309, in env_check\n    spec = importlib.util.find_spec(\"sglang.srt.layers.moe.muse_spark_fast_moe\")\n           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"<frozen importlib.util>\", line 92, in find_spec\n  File \"/tmp/rp_tree_fl1xie/python/sglang/__init__.py\", line 21, in <module>\n    from sglang.srt.utils.hf_transformers_patches import apply_all as _apply_hf_patches\n  File \"/tmp/rp_tree_fl1xie/python/sglang/srt/utils/__init__.py\", line 2, in <module>\n    from sglang.srt.utils.common import *\n  File \"/tmp/rp_tree_fl1xie/python/sglang/srt/utils/common.py\", line 113, in <module>\n    from sglang.srt.utils.video_decoder import _BACKEND, VideoDecoderWrapper\n  File \"/tmp/rp_tree_fl1xie/python/sglang/srt/utils/video_decoder.py\", line 11, in <module>\n    from torchcodec.decoders import VideoDecoder\n  File \"/opt/sglang/lib/python3.12/site-packages/torchcodec/__init__.py\", line 13, in <module>\n    from . import decoders, encoders, samplers, transforms  # noqa\n    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/opt/sglang/lib/python3.12/site-packages/torchcodec/decoders/__init__.py\", line 7, in <module>\n    from .._core import AudioStreamMetadata, VideoStreamMetadata\n  File \"/opt/sglang/lib/python3.12/site-packages/torchcodec/_core/__init__.py\", line 8, in <module>\n    from ._metadata import (\n  File \"/opt/sglang/lib/python3.12/site-packages/torchcodec/_core/_metadata.py\", line 15, in <module>\n    from torchcodec._core.ops import (\n  File \"/opt/sglang/lib/python3.12/site-packages/torchcodec/_core/ops.py\", line 44, in <module>\n    create_from_file = torch._dynamo.disallow_in_graph(\n                       ^^^^^^^^^^^^^\n  File \"/opt/sglang/lib/python3.12/site-packages/torch/__init__.py\", line 3404, in __getattr__\n    return importlib.import_module(f\".{name}\", __name__)\n           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/lib/python3.12/importlib/__init__.py\", line 90, in import_module\n    return _bootstrap._gcd_import(name[level:], package, level)\n           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/opt/sglang/lib/python3.12/site-packages/torch/_dynamo/__init__.py\", line 13, in <module>\n    from . import (\n  File \"/opt/sglang/lib/python3.12/site-packages/torch/_dynamo/aot_compile.py\", line 19, in <module>\n    from torch._dynamo.package import SystemInfo\n  File \"/opt/sglang/lib/python3.12/site-packages/torch/_dynamo/package.py\", line 1299, in <module>\n    DynamoCache = DiskDynamoCache(os.path.join(cache_dir(), \"dynamo\"))\n                                               ^^^^^^^^^^^\n  File \"/opt/sglang/lib/python3.12/site-packages/torch/_dynamo/package.py\", line 1296, in cache_dir\n    return cache_dir()\n           ^^^^^^^^^^^\n  File \"/opt/sglang/lib/python3.12/site-packages/torch/_inductor/runtime/cache_dir_utils.py\", line 20, in cache_dir\n    os.makedirs(cache_dir, exist_ok=True)\n  File \"<frozen os>\", line 215, in makedirs\n  File \"<frozen os>\", line 215, in makedirs\n  File \"<frozen os>\", line 215, in makedirs\n  File \"<frozen os>\", line 225, in makedirs\nPermissionError: [Errno 13] Permission denied: '/nonexistent'\n", "verdict": "CRASH"}`

## Q4 explicit bit-exact output counts

| width | queued exact / total | synced exact / total |
|---|---|---|
| 24 | 600/600 | 48/48 |
| 40 | 600/600 | 48/48 |
| 48 | 600/600 | 48/48 |
| 56 | 600/600 | 48/48 |
| 80 | 600/600 | 48/48 |
| 96 | 600/600 | 48/48 |
| 112 | 600/600 | 48/48 |
| 144 | 600/600 | 48/48 |
| 160 | 600/600 | 48/48 |
| 176 | 600/600 | 48/48 |
| 192 | 600/600 | 48/48 |
| 208 | 600/600 | 48/48 |
| 224 | 600/600 | 48/48 |
| 240 | 600/600 | 48/48 |

Q5 stage wall seconds (started_utc to ended_utc): 232.0. Build-hook race wall seconds: 190.83. The NVML peak is sampled device memory and includes all processes, with baseline and sample count in the Q5 record.

## Q3 per-width witnesses among available ranks (conditional proxy, report only)

No layer had all eight ranks FAST in Q3, so no eight-rank layer sums were produced. This table reports, at each width, the largest measured M0d-vs-stock batch error among available per-rank R/E cases and that exact case’s paired stock A/A. It does not replace an eight-rank proxy, and it establishes no serving or token-agreement bound. All per-rank cases are retained in Q3_rank_cases.csv.

| width | cases | witness layer/rank/case | M0d-stock batch | paired stock A/A batch | M0d-stock row | paired A/A row | M0d-stock bit share | paired A/A bit share |
|---|---|---|---|---|---|---|---|---|
| 1 | 52 | 31/1/E1 | 0.000536332748 | 0 | 0.000536332748 | 0 | 0.980224609 | 1 |
| 4 | 52 | 2/5/R4 | 0.000614966795 | 0 | 0.000857569837 | 0 | 0.976867676 | 1 |
| 8 | 52 | 59/1/R8 | 0.000937075232 | 0 | 0.00162849977 | 0 | 0.964508057 | 1 |
| 16 | 52 | 31/5/R16 | 0.000803324233 | 0 | 0.0024254976 | 0 | 0.976867676 | 1 |
| 24 | 52 | 59/5/R24 | 0.0010159467 | 0 | 0.00520161728 | 0 | 0.973225951 | 1 |
| 32 | 52 | 1/6/R32 | 0.000563005876 | 0 | 0.00169132678 | 0 | 0.987190247 | 1 |
| 40 | 52 | 59/0/E40 | 0.00128908615 | 0 | 0.00514731322 | 0 | 0.975408971 | 1 |
| 48 | 52 | 59/1/R48 | 0.000657252782 | 0 | 0.00188763665 | 0 | 0.983072937 | 1 |
| 56 | 52 | 59/4/R56 | 0.00112556065 | 0 | 0.00475355247 | 0 | 0.976218104 | 1 |
| 64 | 52 | 59/3/R64 | 0.000752122529 | 0 | 0.00453289674 | 0 | 0.990131378 | 1 |
| 80 | 52 | 31/4/R80 | 0.000846586777 | 0 | 0.0052185606 | 0 | 0.981719971 | 1 |
| 96 | 52 | 59/3/E96 | 0.000579096417 | 0 | 0.00474508145 | 0 | 0.990137756 | 1 |
| 112 | 52 | 31/5/R112 | 0.000738956901 | 0 | 0.00468625902 | 0 | 0.985153258 | 1 |
| 128 | 52 | 31/5/E128 | 0.000815587208 | 0 | 0.00511696239 | 0 | 0.983856201 | 1 |
| 144 | 52 | 31/5/R144 | 0.000689958444 | 0 | 0.00412447808 | 0 | 0.990210652 | 1 |
| 160 | 52 | 59/7/E160 | 0.00064538236 | 0 | 0.00338790812 | 0 | 0.985108972 | 1 |
| 176 | 52 | 31/5/E176 | 0.000741443316 | 0 | 0.00511505024 | 0 | 0.985859275 | 1 |
| 192 | 52 | 31/5/E192 | 0.000725676755 | 0 | 0.00511690402 | 0 | 0.986166656 | 1 |
| 208 | 52 | 31/5/E208 | 0.000685219907 | 0 | 0.00511654038 | 0 | 0.985819936 | 1 |
| 224 | 52 | 31/5/E224 | 0.000662870754 | 0 | 0.00511654038 | 0 | 0.986112356 | 1 |
| 240 | 52 | 31/5/E240 | 0.000635348722 | 0 | 0.00510557291 | 0 | 0.987873375 | 1 |
| 256 | 52 | 31/5/E256 | 0.000650652905 | 0 | 0.00511689634 | 0 | 0.984754562 | 1 |

Q3 FAST items: 26/32. Fallback items (named, exactly as recorded): `[{"layer": 1, "prepare_log": ["[fast-moe m0d] experts@0: stock Marlin (RuntimeError: self-test T128: rel L2 4.656e-04 (tol 0.0012), worst row 5.477e-03 (tol 0.0052) vs the stock-boundary oracle)"], "rank": 0, "status": "FALLBACK"}, {"layer": 2, "prepare_log": ["[fast-moe m0d] experts@32: stock Marlin (RuntimeError: self-test T128: rel L2 8.537e-04 (tol 0.0012), worst row 5.673e-03 (tol 0.0052) vs the stock-boundary oracle)"], "rank": 1, "status": "FALLBACK"}, {"layer": 31, "prepare_log": ["[fast-moe m0d] experts@96: stock Marlin (RuntimeError: self-test iso32: local expert 26 rel L2 3.539e-03 (tol 0.0028))"], "rank": 3, "status": "FALLBACK"}, {"layer": 31, "prepare_log": ["[fast-moe m0d] experts@192: stock Marlin (RuntimeError: self-test iso32: local expert 13 rel L2 3.772e-03 (tol 0.0028))"], "rank": 6, "status": "FALLBACK"}, {"layer": 59, "prepare_log": ["[fast-moe m0d] experts@64: stock Marlin (RuntimeError: self-test iso32: local expert 17 rel L2 4.225e-03 (tol 0.0028))"], "rank": 2, "status": "FALLBACK"}, {"layer": 59, "prepare_log": ["[fast-moe m0d] experts@192: stock Marlin (RuntimeError: self-test T128: rel L2 7.334e-04 (tol 0.0012), worst row 5.790e-03 (tol 0.0052) vs the stock-boundary oracle)"], "rank": 6, "status": "FALLBACK"}]`. All eight-rank proxy sums remain unavailable.

Q1 CONDITIONAL items: none. Named forced-full-sweep-only failures: 8.

## Cleanup sizes and verification

Old batch cleanup (exact name/path only): `{"container": "rp_2501_1793800879", "container_absent": true, "container_existed": true, "container_size_rc": 0, "container_sizes_rw_rootfs": "1023226441 57423159074", "inspection_only_before_delete": true, "scratch": "/var/tmp/rp_weights_MaHJFz", "scratch_absent": true, "scratch_existed": false, "scratch_inventory_files": 0, "scratch_size_before_delete": null, "verified": true}`

Old scratch receipt recovered from the first session:
```text
scratch_bytes_before_delete=30267060224
scratch_removed=yes
```

The old scratch was already absent when inspected in this session; the old launcher receipt reports its prior apparent bytes before deletion. Container SizeRw is its writable layer; SizeRootFs includes shared image data and is not the number of bytes newly freed. No unrelated container, image, cache or scratch was removed.

New launcher cleanup receipt: `{"by": "launcher", "checked_utc": "2026-11-04T15:13:49Z", "container": "rp_3044_1793804588", "container_absent": true, "scratch": "/var/tmp/rp_weights_ihC3IQ", "scratch_absent": true, "verified": true}`

Independent operator post-run cleanup inspection: NOT PERFORMED after the inventory assertion; the launcher itself verified container and scratch absence against the daemon/filesystem at 15:13:49 UTC

New scratch deletion receipt:
```text
scratch_bytes_before_delete=40572465152
scratch_removed=yes
```

## Abnormal outcomes, limits and artifact locations

- Operator abnormality: FINAL_FETCH_INVENTORY_MISMATCH_rerun_results
- The operator session exit is 90, separate from launcher exit 1: incremental rsync retained fetch/fetcher.pid after the launcher deleted it remotely. The final SHA256 inventory had 83 files; local fetch had those exact 83 (no missing or changed hashes) plus that stale PID file. It was preserved under ops/incremental_only_files, and the 83-file fetched tree was then verified locally. No VM restart, source change or batch rerun was needed. See final_fetch_mismatch_audit.json and rerun_results_fetch_verified.json.
- The launcher logged a missing fetcher.pid on its second stop_fetcher cleanup call. Its daemon/filesystem cleanup receipt still verified both container and scratch absent. The report-only q5nonroot control crashed with PermissionError at /nonexistent (exit 4).
- Previous-session result files were recovered intact (SHA256 inventory) after the initial fetch loss. Its interrupted Q5 stage does not establish a build pass; its offline summary is separate from this rerun.
- Local summary regeneration, if the frozen validator output was absent: previous_summary_regenerated. Regenerated copies are separate from the verified raw fetches.
- No second start, no batch retry, no patch, no local Docker action, no install, no okc, no Git action and no child agent.
- This diagnostic does not establish real activations, full-model TP8/EP8, exact-token agreement, DFlash acceptance, TTFT or throughput. Q3 is a conditional proxy and report-only per PREREG_v3; no token-flip bound is estimable. Q1 only numerically samples four layers; guards/scales do not numerically qualify the other 56, unsampled scale outliers or layers 0/61.
- Previous cloud power requester remains UNKNOWN; guest evidence establishes the orderly power-key event rather than a specific cloud cause.
- Local results: /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/realprobe2_20261104T141417Z
- Ops and diagnosis: /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/realprobe2_ops_20261104T141417Z
- New remote results: /home/okc/MuseSparkKernelChallenge/h200/results/realprobe_20261104T150307Z_x7raRM
- Previous remote results: /home/okc/MuseSparkKernelChallenge/h200/results/realprobe_20261104T140118Z_yLLquZ
- Remote operator logs: /var/tmp/realprobe2_operator_20261104T141417Z
- Q1 gate margins, Q2 guards/scales, Q3 rank cases/sums, Q4 numerics/soaks and host-memory samples are exported by this script as CSVs when records exist.

## Local weight exclusion and largest files

| bytes | largest fetched/generated file before this report |
|---|---|
| 2082029 | rerun_results/fetch/fetch_requests.jsonl |
| 983531 | rerun_results/03_q3/run/stage_q3.json |
| 709418 | recovered_previous_results/fetch/fetch_requests.jsonl |
| 709418 | previous_summary_regenerated/fetch/fetch_requests.jsonl |
| 656247 | rerun_results/05_q4/run/stage_q4.json |
| 453579 | Q3_rank_cases.csv |
| 343437 | rerun_results/02_q1/run/stage_q1.json |
| 302897 | Q4_cases.csv |
| 289067 | rerun_results/04_q2/run/stage_q2.json |
| 183323 | rerun_results/01_q5build/clk_q5build.csv |

Final local_results_safety.json includes the finished report and the final largest-file inventory. No .safetensors and no file above 200,000,000 bytes are permitted.

Final VM state: **STOPPED**; **HOLD_START_RESTORED**. Keeper/watchdog timers remain disabled and inactive.

