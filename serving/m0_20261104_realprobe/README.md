# M0d real-weight probe on one H200 (`serving/m0_20261104_realprobe/`), ROUND 3

Round 1 built 2026-11-04 09:00-10:10 UTC, round 2 10:42-11:40 UTC, round 3 after 11:45 UTC (sealed time in T3's reply; `date -u`), by the
implementation sub-agent for T3; reviews: `REVIEW_*.md` (round 1), `REVIEW2_*.md` (round 2), all BLOCKED. Local only: no VM,
no `okc`, no git write, no install, no child agent. The frozen patch / module and `serving/m0_20261103/`,
`serving/release_m0d_20261104/` are untouched (imported by pinned md5 only). Round 2 is frozen in `reviewed_r2/` (its
`MD5SUMS_v2` verifies there), round 1 in `reviewed_r1/`; their top-level seals (`PREREG.md`, `PINS.md5`, `MD5SUMS`,
`PREREG_v2.md`, `PINS_v2.md5`, `MD5SUMS_v2`) are kept unedited and no longer verify at top level. **Rules: `PREREG_v3.md`
(sealed; its md5 is in `PINS_v3.md5`, which the launcher checks first).** Labels: MEASURED / CLAIMED.

## 1. The box command

On the already-started H200 host, in the synced repo (after the operator's price gate, one start attempt, `HOLD_START`
handling and the `up` sync of `SYNC_FILES.txt`; stop the VM afterwards):

```bash
bash serving/m0_20261104_realprobe/box/run_realprobe.sh --fix-perms
```

- `--mode-check` checks the pins and the GPU and stops; `--keep-scratch` keeps the weight scratch ON THE VM.
- Needs: an H200; docker with `lmsysorg/sglang:dev-muse-spark-open` present (never pulled); outbound HTTPS to
  `huggingface.co` and `*.hf.co` (no token); >= 50 GB free on `/var/tmp`, >= 5 GB on the repo and `/tmp`;
  `serving/sglang/python/sglang` = base a55ab7d5 (checked file by file); `pgrep`, `flock`, `timeout`.
- **Time:** the launcher ends by `HARD_END` = launch + 38 min, enforced (stages by `HARD_END - 150 s`; cleanup, Docker steps
  and summary clipped to `HARD_END`; an independent watchdog). The operator's fuse stays the outer guard.
- **Exit:** 0 no blocker and complete (cleanup verified); 1 BLOCKER or INVALID evidence (stop the first check; go to Yannic /
  T3); 3 INCOMPLETE (not a pass); 4 the fetch failed closed (tell T3); 2 preflight refused (nothing ran); 143 stopped by a
  signal; **6 cleanup NOT verified: check the VM for the container `rp_<pid>_<epoch>` and `/var/tmp/rp_weights_*` FIRST**
  (`cleanup_receipt.json` says which), then read the summary.
- Results: `h200/results/realprobe_<UTC>_<id>/`: `REPORT.md`, `SUMMARY.json`, `summary.log`; per stage `0X_<stage>/`
  (`<stage>.log`, `exitcode`, `clk_<stage>.csv`, `p4.txt`, `run/stage_<stage>.json`, `run/progress.txt`; Q5 also
  `run/rank_<r>.{json,log}`); `fetch/`; `batch_env.txt`, `image_config.json`, `container_env.txt`,
  `container_writes_after_q5.txt`, `container_caches.txt`, `scratch_removed.txt`, `cleanup_receipt.json` (the daemon's and
  the filesystem's answer), `WATCHDOG.txt` (only if it acted), `.cleanup_done` (only when verified). No weight byte is ever
  written there.
- Re-run the summary offline (stdlib only): `python3 -I serving/m0_20261104_realprobe/box/rp_summary.py --results <dir>`.

Operator checklist: exit 6 -> check the VM first; fetch the results; confirm `cleanup_receipt.json` says `"verified": true`;
send T3 the path and `REPORT.md`'s first line (its per-question tables follow).

## 2. Stages and CLAIMED time (order = decision value)

| # | stage | nominal cap | CLAIMED wall | basis |
|---|---|---|---|---|
| 0 | preflight (pins incl. 5,526-file base tree, GPU, docker, disk, tree copy, container) | - | ~0.5 min | cp of 84 MB, md5 of ~90 MB |
| 1 | `q5build` | 420 s | **3-3.5 min** | parent writes the synthetic layer (~0.3 min); 8 rank imports (~0.5 min); the two default builds raced: 125.9 s MEASURED in the qualification (`h200/results/m0qual_20261104T001640Z/01_build/run/stage_build.json`, MAX_JOBS=2; default MAX_JOBS here); full self-test ~5 s; forwards |
| 1b | `stockwarm` (beside q1) | 600 s | ~3.7 min | MEASURED 214.9 s cold T1 + 10.4 s prepare (same file) |
| 2 | `q1` (32 items, serving order 1, 2, 31, 59) | 660 s | **~5 min** if data keeps up | layer 1: full-sweep prepare MEASURED 4.4-4.8 s + recomputation ~4 s; later layers: short sweep ~0.5 s + recomputation ~4 s; 864 MiB load each; Q1's 28.99 GB download overlaps q5build |
| 3 | `q3` (32 items) | 540 s | ~4.5 min | ~46 cases x 0.1-0.2 s + 2 stock preps per item; the qualification ran 453+ cases in ~2 min (MEASURED span of its P4 log) |
| 4 | `q2` | 180 s | ~1 min | 60 layers x 8 guard checks; <= 11.3 GB of sampled scale bytes read back |
| 5 | `q4` | 360 s | ~3 min | 322 cases (~0.25 s incl. 2 independent references) + 28 soak runs of 300 replays |
| 6 | `q5nonroot` | 120 s | ~0.5 min | imports + a build that fails at once on the unwritable directory (CLAIMED) |
| 7 | cleanup + summary | (150 s reserve) | ~0.5 min | scratch rm, chown, container rm, summary < 5 s |

**GPU-minutes (CLAIMED):** VM start to SSH ~1.1 min (MEASURED last session), sync ~1 min, launcher ~18-19 min if the
download keeps up (>= ~100 MB/s), fetch-back + stop ~1.5 min: **~22 GPU-min expected** (~$0.35 at the $0.90 spot quoted by
T3, ~$1.1 at $3). **Worst case: ~42 GPU-min** = the enforced 38-min launcher end + ~4 min boot / sync / fetch / stop
(operator steps, CLAIMED). The unknown is HF throughput from the VM: the plan is 40.57 GB (Q1 28.99 GB); at 30 MB/s Q1 is
cut by its cap (INCOMPLETE) and Q2 gets fewer samples.

## 3. Files

- `box/run_realprobe.sh` launcher (pins, deadline, early identity-bound watchdog, container, stages, verified cleanup);
  `box/rp_lib.sh` (stage runner, `clip` / `bounded`, identity helpers, `rp_verify_cleanup`, `watchdog`, P4 logger);
  `box/realprobe.py` GPU stages (round 3: one builder per record type, also called by the CPU control); `box/hfrange.py`
  stdlib fetcher; `box/rp_summary.py` the ONE strict validator (PREREG_v3 section 3).
- `manifest/`: `PINNED_MANIFEST.json` (128 official LFS files), `fetch_plan.json` (round 3: 2,241 items, 40.57 GB, cap 45e9,
  Q1 in serving order 1, 2, 31, 59; `local/make_plan.py`), `tensor_map.json`, `official/`, `compare.json`, `sglang_base_tree.md5`, ...
- `tests/control_from_producer.py` (host venv torch, CPU: the producer-generated complete control and its admission
  variants, `tests/out/control_*`), `tests/fixtures_cpu.py` (host), `tests/reviewers_regress.py` (rounds 1 and 2 reviewers'
  cases, on merit + verbatim), `tests/reviewers/`, `tests/reviewers2/` (verbatim, `VERBATIM.md5`), `tests/docker_cleanup_real.py`
  (the REAL Docker daemon), `tests/judge_image_cpu.{py,sh}` (judge image, CPU, no network); logs and receipts in `tests/out/`.
- `PREREG_v3.md`, `PINS_v3.md5` (what the launcher checks), `MD5SUMS_v3` (every file here except `reviewed_r*/`, `tests/out/`
  and the earlier seals), `SYNC_FILES.txt`.

## 4. MEASURED on the dev PC (2026-11-04)

- Official listing with the local token (09:19 UTC): commit `4239e4db…`, gated=manual, 128 LFS files, 533.039 GB; both
  mirrors match every oid / size / Xet hash and the 4 small official files' git blobs. The token went only to
  `huggingface.co` for that repo; no token-like string in this directory.
- Content addressing works as checked: resolve 302 with `x-linked-etag` = the official oid, `x-linked-size`, `x-xet-hash`;
  CDN 206 with `etag` = the Xet hash and `content-range`. All 127 headers read through `box/hfrange.py`; the live fixture
  repeats a header-only fetch through the executor (L1).
- Judge image defaults (`docker image inspect`): no `User` (root), no `TORCH_EXTENSIONS_DIR` / `MAX_JOBS` / `TRITON_CACHE_DIR`
  / `HOME`; default build root `/root/.cache/torch_extensions`.
- Serving's router path (source, SGLang a55ab7d5): `ROUTER_GEMM_MAX_TOKENS = 8`; `_use_split_bf16_router` true above 8 on
  SM90; the fused boundary's router input is the BF16 pre-FFN output cast to FP32; `bf16_gemm_dispatch` with backend
  `auto` on SM90 = `F.linear`.

## 5. Local tests (round 3; counts in T3's reply and the logs in `tests/out/`)

- `.venv/bin/python -I serving/m0_20261104_realprobe/tests/control_from_producer.py --variant all`: the clean control exits 0;
  variants `prmt_l2_l31` 0 (layer 2 caches a second key, layer 31 runs the later-layer sweep), `conditional_l31` 0 (named
  CONDITIONAL), `certain_l2` 1 (B3), `forced_l59` 0 (named forced-full-sweep failure).
- `python3 -I serving/m0_20261104_realprobe/tests/fixtures_cpu.py [--live]` (`tests/out/fixtures_cpu.log`): fetcher, plan,
  the validator on the producer control and its variants plus must-FAIL mutations for every blocker / INVALID class,
  stage caps, the watchdog and cleanup with stub Dockers, the two `rp_verify_cleanup` copies identical.
- `python3 -I serving/m0_20261104_realprobe/tests/reviewers_regress.py` (`tests/out/reviewers_regress.log`): rounds 1 and 2.
- `python3 -I serving/m0_20261104_realprobe/tests/docker_cleanup_real.py` (`tests/out/docker_cleanup_real.log`, receipts
  `tests/out/docker_real/*.json`): the launcher's own segments against the real daemon (normal, hung stage, watchdog firing,
  identity, unverified -> exit 6); every container it creates is removed and checked.
- `bash serving/m0_20261104_realprobe/tests/judge_image_cpu.sh` (`tests/out/judge_image_cpu.log`): the real SGLang class and
  hook in the judge image with test stand-ins.

## 6. Not testable locally (first exercised on the box)

- Any sm_90a kernel (M0d, stock Marlin): every Q1 / Q3 / Q4 / Q5 number, the real self-tests, the soak.
- The judge-default cold build and the 8-rank race on a real GPU; stock Marlin's JIT; the measured memory peak.
- `forward_split2` and `bf16_gemm_dispatch` on CUDA (the CPU fixture needed stand-ins); `stage_q3`, `stage_q4`,
  `stage_q5build`, `stockwarm`, `q5nonroot` end to end (their helpers ran on the CPU; `stage_q1` ran end to end with a stub).
- HF throughput / reset rate and CDN edge headers from the VM; `sudo docker` on the VM (the dev PC's daemon runs without sudo).

## 7. Accepted limits (T3 decision 9) and what stays open

- **Range bytes are not content-hashed (Kimi R5):** a range cannot be hashed against a whole-file sha256 without the whole
  file; checking it against the Xet hash needs the Xet chunk-reconstruction protocol. Integrity rests on the per-request
  content-address headers of HTTPS endpoints under huggingface.co / hf.co (accepted limit).
- **Operator duties (Kimi R6):** price gate, one start attempt, `HOLD_START`, sync, fetch-back, VM stop and its fuse; the
  launcher bounds itself only (38 min, enforced).
- **Stays uncovered:** 56 NVFP4 layers are not run through prepare_layer (guards + sampled scale bytes only); scale outliers
  in unsampled experts; whole-model / mixed-rank latch behaviour; layers 0 / 61; real activations; the judge's user, mounts
  and CPU quota (the non-root control is report-only).

## 8. Pins

See `PINS_v3.md5` (launcher-checked) and `MD5SUMS_v3`; T3's reply lists the md5s.
