# LOCAL REHEARSAL of stage 2b on the RTX 5070 Ti: NOT a stage 2b pass

Yannic's GO, 2026-11-06 (AskUserQuestion): one local rehearsal, once only, above the 8 GB local cap (a 16 GB container
and about 9.8 GB VRAM). It is never recorded in `STAGES.log` as a stage result.

**What it is.** v3's real stage 2b code, run end to end against real SGLang in the judge image (`lmsysorg/sglang:dev-muse-spark-open`):
- `box/flow.sh` `flow_main`;
- the stage 2b step functions, `cleanup()` and `final_verdicts()`, taken verbatim from `box/run_m0e.sh` (`funcs.sh` here
  is the exact text that ran);
- the launcher's own tree-building lines (`tree.sh`) and its base-list check;
- the real `stage2b_arm.py`, `make_overlay_m0e.py`, `stage2b_score.py`, `stage2b_handoff.py` and `verdicts.py`;
- the real tiny tools, built fresh with `make_tiny.py`.

**What it is not:**
- not the H200;
- other fused kernels (forced Triton);
- smaller memory pools;
- no drafter;
- on a non-SM90 card the patch's hook does not run, so the patched arm is stock arithmetic and logs no `[fast-moe]` line.

**Local deviations, each expected to show up as a scorer finding or to be harmless:**

| # | deviation | expected effect |
|---|---|---|
| 1 | `docker run` via a shim adding `--memory=16g --memory-swap=16g -e SGLANG_FORCE_FUSED_OP_BACKEND=triton` | none on the verdict |
| 2 | the arm driver's test-only `--launcher`: a wrapper that runs `launch_tiny.sh` plus `--cuda-graph-max-bs-prefill 2048 --mem-fraction-static 0.6 --hicache-ratio 0.2` (the flags of `serving/tools/verification_20261106/inner.sh`) | scorer: "launcher ... is not the pinned launch_tiny.sh" on every arm |
| 3 | `s3_run` is a stub | stage 3 never runs; it is not reachable anyway, because stage 2b cannot pass here |
| 4 | no watchdog; the idle guard's flag points into the work dir | none |
| 5 | a `chown` of the results from inside container 2b before its teardown (no passwordless sudo on this PC) | none |
| - | non-SM90 card | scorer: no per-layer refusals and no summary in the patched log |
| - | a 29 GB PC | handoff: MemAvailable below the box's 180,000 MiB threshold |

**Expected verdict: STAGE 2 FAIL with exactly those findings.** Any other finding, crash or wrong record is a bug.
`run_local_rehearsal.sh` is the harness. The receipts are `rehearsal.log`, `precheck.txt`, `monitor.csv`,
`postcheck.txt` and `results/`.

## Result (MEASURED, 2026-11-06; receipts in this directory)

**Attempt 1 (07:24:38 UTC) stopped in the harness's own setup.** No container started and the GPU was not used:
- the harness's constant-extraction regex skipped `S2B_TD_MD5=` (digits), so `set -u` stopped (`attempt1_harness_bug.log`);
- fixed, and counted as no GPU run.

**The rehearsal (07:25:27 to 07:28:39 UTC, once):**
- **Pre-checks:** no GPU compute process; no running container; MemAvailable 25,762 MiB; no other job of mine; 14 GB free
  on `/var/tmp`.
- **Base and tree:**
  - the pinned 5,526-file base list passed on this PC's `serving/sglang`;
  - the v3 tree fix removed M0d's extra module (1 file) and restored the three a55ab7d5 originals;
  - the exact 5,530-path list matched; the patch applied; `tree_m0e.md5` passed.
- **Setup:**
  - container 2b ran;
  - the image package is at `/sgl-workspace/sglang-muse-spark/python/sglang`;
  - `make_tiny` and `verify_tiny` passed; the model was unchanged after the run;
  - the overlay (the image's real package + the patch) matched the reviewed tree with **0 differences**; its four `.so`
    files equal the image's; its import check names the overlay.
- **Arm stock_a**, a fresh server in a cold container:
  - healthy after 127 s (prefill capture 2.79 s);
  - client c=1 3 of 3 and c=4 12 of 12 turns ok, 0 bad, 220 ids each;
  - package proof: the server's own maps show the TreeCore `.so` under the image's package root, no PYTHONPATH;
  - no `[fast-moe]` line (stock);
  - stopped after TERM in 6 s (SGLang ends its own tree with SIGKILL, so server rc -9); port closed; GPU back to 319 MiB.
- **The gate failed** on stock_a's single finding, the rehearsal's own non-pinned launcher (deviation 2). By design no
  later arm started, so stock_b and the patched arm did **not** run.
- **Teardown and handoff:**
  - the container was removed;
  - no SGLang process was left;
  - handoff findings: only MemAvailable < 180,000 MiB (expected on this PC);
  - two new `/dev/shm` entries were recorded (32 B and 16 KB, SGLang's under `--ipc=host`). They were removed afterwards with
    a one-off container, since this PC has no passwordless sudo.
- **Verdicts:** "STAGE 2 FAIL (output match: no comparison; not agreement evidence)", stage 3 NOT RUN, job exit 20.
  `cleanup()` and `rp_verify_cleanup` verified: the container is gone and the scratch removed.
- **Memory:** MemAvailable never fell below 20,156 MiB; swap used 3,509 to 3,721 MiB, mostly there before. **GPU memory
  peaked at 12,489 MiB, about 12.2 GB above the desktop's 319 MiB, more than the about 9.8 GB the GO named.** No abort.
- **Post:** no container of mine, no GPU process, work dir removed.

**Bugs found:**
- **B1 (harness, mine):** the regex above.
- **B2 (harness design, mine):** the rehearsal's own deviation fails the production gate, so fail-fast stops after arm 1.
  stock_b, the patched arm and the agreement step were not exercised on real SGLang.
- **B3 (v3 code, `box/stage2b_arm.py`):** the package-file filter `"/sglang/" in path` also matched the image's venv at
  `/opt/sglang/`. It recorded and hashed 276 unrelated files beside the 1 real package file. The verdict was unaffected,
  because the scorer checks by root. Fixed: package roots plus `python|site-packages|dist-packages/sglang/` paths, and the
  scorer now also fails a third sglang package. Covered by fixture N6f and arm test A3.
- **No bug in the patch or the stage 3 files.**
