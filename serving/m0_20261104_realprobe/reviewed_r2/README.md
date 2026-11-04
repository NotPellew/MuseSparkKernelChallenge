# M0d real-weight probe on one H200 (`serving/m0_20261104_realprobe/`), ROUND 2

Round 1 built 2026-11-04 09:00-10:10 UTC; reviews `REVIEW_sol.md` and `REVIEW_kimi.md` (both BLOCKED); round 2 built
10:42-11:40 UTC (`date -u`) by the implementation sub-agent for T3. Local only: no VM, no `okc`, no git write, no install, no
child agent. The frozen patch / module and `serving/m0_20261103/`, `serving/release_m0d_20261104/` are untouched (imported
by pinned md5 only). Round 1 is frozen in `reviewed_r1/` (its `MD5SUMS` verifies there; the top-level `PREREG.md`,
`PINS.md5` and `MD5SUMS` are round 1's seals, kept unedited; the top-level `MD5SUMS` no longer verifies because round 2
changed the files it lists). **Rules: `PREREG_v2.md` (sealed; its md5 is in `PINS_v2.md5`, which the launcher checks first).**
Labels: MEASURED / CLAIMED.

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
- **Exit:** 0 no blocker and complete; 1 BLOCKER or INVALID evidence (stop the first check; go to Yannic / T3); 3
  INCOMPLETE (not a pass); 4 the fetch failed closed (tell T3); 2 preflight refused (nothing ran); 143 stopped by the
  watchdog or a signal.
- Results: `h200/results/realprobe_<UTC>_<id>/`: `REPORT.md`, `SUMMARY.json`, `summary.log`; per stage `0X_<stage>/`
  (`<stage>.log`, `exitcode`, `clk_<stage>.csv`, `p4.txt`, `run/stage_<stage>.json`, `run/progress.txt`; Q5 also
  `run/rank_<r>.{json,log}`); `fetch/`; `batch_env.txt`, `image_config.json`, `container_env.txt`,
  `container_writes_after_q5.txt`, `container_caches.txt`, `scratch_removed.txt`, `WATCHDOG.txt` (only if it fired),
  `.cleanup_done`. No weight byte is ever written there.
- Re-run the summary offline (stdlib only): `python3 -I serving/m0_20261104_realprobe/box/rp_summary.py --results <dir>`.

Operator checklist: fetch the results; confirm `scratch_removed=yes`; send T3 the path and `REPORT.md`'s first line.

## 2. Stages and CLAIMED time (order = decision value)

| # | stage | nominal cap | CLAIMED wall | basis |
|---|---|---|---|---|
| 0 | preflight (pins incl. 5,526-file base tree, GPU, docker, disk, tree copy, container) | - | ~0.5 min | cp of 84 MB, md5 of ~90 MB |
| 1 | `q5build` | 420 s | **3-3.5 min** | parent writes the synthetic layer (~0.3 min); 8 rank imports (~0.5 min); the two default builds raced: 125.9 s MEASURED in the qualification (`h200/results/m0qual_20261104T001640Z/01_build/run/stage_build.json`, MAX_JOBS=2; default MAX_JOBS here); full self-test ~5 s; forwards |
| 1b | `stockwarm` (beside q1) | 600 s | ~3.7 min | MEASURED 214.9 s cold T1 + 10.4 s prepare (same file) |
| 2 | `q1` (32 items) | 660 s | **~5 min** if data keeps up | layer 1: full-sweep prepare MEASURED 4.4-4.8 s + recomputation ~4 s; later layers: short sweep ~0.5 s + recomputation ~4 s; 864 MiB load each; Q1's 28.99 GB download overlaps q5build |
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

- `box/run_realprobe.sh` launcher (pins, deadline, container, stages, bounded cleanup); `box/rp_lib.sh` (stage runner,
  `clip` / `bounded`, `watchdog`, P4 logger); `box/realprobe.py` GPU stages; `box/hfrange.py` stdlib fetcher; `box/rp_summary.py`
  fail-closed summary (sealed constants, re-derivation).
- `manifest/`: `PINNED_MANIFEST.json` (128 official LFS files), `fetch_plan.json` (round 2: 2,241 items, 40.57 GB, cap 45e9,
  `local/make_plan.py`), `tensor_map.json`, `official/`, `official_tree.json`, `mirror_trees.json`, `compare.json`,
  `pin_manifest.log`, `header_requests.jsonl`, `sglang_base_tree.md5`.
- `tests/fixtures_cpu.py` (host), `tests/reviewers_regress.py` (the reviewers' adversarial cases, adapted on merit + run
  verbatim), `tests/reviewers/` (the reviewers' files, verbatim, `VERBATIM.md5`), `tests/judge_image_cpu.{py,sh}` (judge
  image, CPU, no network); logs in `tests/out/`.
- `PREREG_v2.md`, `PINS_v2.md5` (what the launcher checks), `MD5SUMS_v2` (every file here except `reviewed_r1/` and the
  round-1 seals), `SYNC_FILES.txt`; round 1: `PREREG.md`, `PINS.md5`, `MD5SUMS`, `reviewed_r1/`.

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

## 5. Local tests (round 2)

- `python3 -I serving/m0_20261104_realprobe/tests/fixtures_cpu.py --live`: **105/105 OK** (`tests/out/fixtures_cpu.log`):
  fetcher (fail-closed cases, resume, 429, cap incl. A20 "a 503 body is never read", deadline, SIGTERM by pid, guards);
  the round-2 plan; the summary on a GENUINELY complete control (C0 exit 0), round 1's partial control now rejected (C0c),
  must-FAIL cases for B1-B6, INVALID evidence, INCOMPLETE (incl. Q5 OOM / not fast / no memory peak), fetch failed closed,
  report-only paths (PRMT; a named forced-full-sweep failure on a later layer); stage caps against `STAGE_END`; **D5: a hung
  foreground step + a Docker that hangs on every call: the watchdog TERMs at STAGE_END, KILLs at HARD_END - 15, removes
  the scratch and finishes before HARD_END; D6: the launcher's own cleanup with a hanging Docker ends by HARD_END**; live
  header-only fetch.
- `python3 -I serving/m0_20261104_realprobe/tests/reviewers_regress.py`: **42/42 OK** (`tests/out/reviewers_regress.log`):
  every Sol / Kimi adversarial mutation applied to the complete control exits nonzero (and the control exits 0); verbatim:
  Sol's set "UNREJECTED 0 of 17", Sol's Q5-OOM case nonzero, Kimi's set fail-open only on the one case T3's decision 4
  inverted (all-stock Q5 now nonzero), Sol's error-budget script no longer reproduces the over-read, Sol's cleanup-bound
  script shows no overrun.
- `bash serving/m0_20261104_realprobe/tests/judge_image_cpu.sh`: **28/28 OK** (`tests/out/judge_image_cpu.log`; judge image,
  CPU, no network, test-only stand-ins as listed in the file): the real class / hook on both paths; layer 1 FAST under the
  full sweep and L59 FAST under serving's later-layer sweep seeded by layer 1's key, both recomputations reproducing the
  module's logged strings; a forced self-test failure falling back on layer 1 and (not cached) on L59 under the full
  sweep; the summary turning real producer records into B3 / INVALID correctly; Q2 finding exactly the planted defects;
  the Q3 front end through SGLang's own router (FP32 at T <= 8, split2 above, with SM90's rule), routing op and GEMM entry.
- Compile-only checks: none needed (Q5 builds the qualification's defines; nothing new is compiled).

## 6. Not testable locally (first exercised on the box)

- Any sm_90a kernel (M0d, stock Marlin): every Q1 / Q3 / Q4 / Q5 number, the real self-tests, the soak.
- The judge-default cold build and the 8-rank race on a real GPU; stock Marlin's JIT; the measured memory peak.
- `forward_split2` and `bf16_gemm_dispatch` on CUDA (the CPU fixture needed stand-ins); `stage_q3`, `stage_q4`,
  `stage_q5build`, `stockwarm`, `q5nonroot` end to end (their helpers ran on the CPU; `stage_q1` ran end to end with a stub).
- HF throughput / reset rate and CDN edge headers from the VM; the watchdog against a real Docker daemon.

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

See `PINS_v2.md5` (launcher-checked) and `MD5SUMS_v2`; T3's reply lists the md5s.
