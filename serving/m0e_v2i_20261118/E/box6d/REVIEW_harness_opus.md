# box6d narrow pre-start diff check (Opus 5.5, read-only)

**Verdict: CLEAR TO START**, with the operator preconditions in §4.

box6d is box6c re-sealed for one more Start attempt. Only the five named files and SEALED.md5 changed, and the only changes are names and the campaign marker. The measurement, guest, scorer, fuse and epoch bytes are identical to box6c. The new marker allows exactly one box6d Start, and the shared one-hour rule still applies. I found nothing new that blocks under (a)–(d).

- **Reviewed seal:** `SEALED.md5` md5 **f9d87620f53cbbaf6dce8581aa2cdc6a**.
- **When:** checked 2026-11-18, 19:04–19:06 UTC.
- **Not done:** I did not run `provider_test_e2e.sh`. It needs a dev-job scratch, and this was a read-only check. Its diff is names only (§1).

## 1. Seal and diff (MEASURED, this session)

| Check | Result |
|---|---|
| `md5sum SEALED.md5` | `f9d87620f53cbbaf6dce8581aa2cdc6a` ✔ |
| `md5sum -c --quiet SEALED.md5` (75 entries) | all OK, rc 0 ✔ |
| Files in box6d vs manifest | every file is listed; the only exception is SEALED.md5 itself ✔ |
| `bash run.sh f9d87620… --check` | `M0E6B VERDICT SEAL_OK` ✔ |
| `diff -rq box6c box6d` | differ: README.md, operator.sh, provider_test_e2e.sh, queue.txt, request.spec, SEALED.md5. Only in box6c: RESOURCE_IDS.md, REVIEW_harness_opus.md, RUN_REPORT.md (attempt-1 outputs, correctly not copied). Exactly the stated list ✔ |
| Manifest diff (box path normalised) | only the 5 changed lines. Every other entry has the same md5 as in box6c, including release_batch.sh, RUN_TEMPLATE, PINNED_MANIFEST, tensor_map, B/E tree.md5, B patch `8f977313…` and E patch `01647ff4…` ✔ |
| Measurement, guest, scorer, fuse and epoch bytes (run.sh, host.sh, arm.py, trace.py, score.py, window.py, provider_fields.py, arm-fuse.sh, provider-stop.sh, control_provider.py, provision.sh, support/ and the rest) | byte-identical to box6c ✔ |
| operator.sh | `relbox` box6c→box6d (line 8); campaign marker `.m0ee6b_start_attempt`→`.m0ee6d_start_attempt` (line 68). Nothing else ✔ |
| provider_test_e2e.sh | the box path, the `box6d/SEALED.md5` grep, and the marker the test asserts. Nothing else ✔ |
| queue.txt | the `m0ee6d` group name, the box6d paths and `$BOX6D_SEAL`. The guest result path stays `m0ee6b_20261118_measure`, which matches the unchanged run.sh ✔ |
| request.spec | NAME, GRP and RDIRS renamed to `m0ee6d` ✔ |
| README.md | the box path, `CONTROL_DIR=…/m0ee6d_20261118_measure`, and one sentence on the extra attempt before 21:00 UTC ✔ |

## 2. Start guard

- **One Start for box6d.** `operator.sh:69` refuses if `.m0ee6d_start_attempt` exists. Line 85 checks again right before the claim. Line 87 creates the marker with `set -C`; in a subshell under `set -e`, a lost race aborts before `start`. The marker is written before `ctl start` (line 91), so a failed or lost Start reply still burns the attempt. The e2e fixture asserts that a repeated release is refused and that exactly one `start` call is made (lines 63–65). The marker is repo-global, not per CONTROL_DIR, so a second box6d run from a fresh control directory is also refused. MEASURED: `.m0ee6d_start_attempt` does not exist yet.
- **One-hour rule.** The rule is enforced at lines 69–70 and again at line 86, on the shared `h200/results/.last_start_attempt`, which is touched at line 89. MEASURED: its mtime is 2026-11-18 18:45:07Z (attempt 1), so the earliest box6d Start is **19:45:07Z**.
- **Attempt 1 left alone.** box6c's operator still refuses, because `.m0ee6b_start_attempt` exists and holds `3fac0121… 1795027507`. box6b's operator uses the same marker, so it is blocked too. box6c's seal still verifies (`md5sum -c` rc 0, seal `3fac0121…`). No box6d byte writes to box6c or to `h200/results/m0ee6b_20261118_measure/`. That PC directory also cannot be reused: provision.sh needs `! -e $dir`, and operator.sh:13 refuses a directory that holds `release.json`, which it does.
- **No name collisions.**
  - The control directory is new (`m0ee6d_20261118_measure`; MEASURED absent).
  - The fuse unit is `muse6b-<16 random hex>-stop`, from `uuid4` in `control_provider.py:74`, and `arm-fuse.sh:21` refuses an existing unit file.
  - The guest path, the `muse6b-image-pull` unit and the `M0E6B VERDICT` strings keep their old names, because those bytes are frozen. They live only on the fresh guest, and attempt 1's instance and disks were deleted.

## 3. (a)–(d)

- **(a) False verdict:** none new. The measurement, guest and scorer bytes are identical, and the box6c notes still apply.
- **(b) Cost cap:** none new. `window.py` and `provider_fields.py` are unchanged (35 node-min window, the same price policy).
- **(c) Nothing left running:** none new. The fuse, stop and cleanup bytes are identical to box6c, and attempt 1 MEASURED this path end to end (STOPPED, then all four IDs deleted within 33 s).
- **(d) Secrets:** none. The diffs carry names only.

## 4. Operator preconditions and notes (non-blocking)

- **P1:** release no earlier than 19:45:07Z (the code enforces this). The **21:00 UTC limit is not in code.** T3 must start release before then. If Yannic meant that the run should *end* by 21:00, the latest release is about 20:25Z, because the window is 35 node-min.
- **P2:** use a fresh `CONTROL_DIR=$PWD/h200/results/m0ee6d_20261118_measure`, as the README says, and pass the seal `f9d87620f53cbbaf6dce8581aa2cdc6a`.
- **N1:** the guard allows one Start per marker name, not one per campaign. A later re-seal with yet another marker would get a new attempt. That is a procedural limit, the same as before, and Yannic's approval covers this one attempt only.
- **N2:** the `#HOLD` line in queue.txt is informational; operator.sh does not read it.

**CLEAR TO START**
