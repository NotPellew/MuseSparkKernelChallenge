# M0d real-weight probe on one H200 (`serving/m0_20261104_realprobe/`)

Built 2026-11-04 (09:00-10:10 UTC, `date -u`) by the implementation sub-agent for T3. Local only: no VM, no `okc`, no
git write, no install, no child agent; the frozen patch / module and `serving/m0_20261103/`, `serving/release_m0d_20261104/`
are untouched (read and imported by pinned md5 only). Rules and blockers: **`PREREG.md`** (sealed; md5 in `PINS.md5`,
`MD5SUMS` and section 7 below). Labels: MEASURED (file / command) / CLAIMED (basis).

## 1. The box command

On the already-started H200 host, in the synced repo (after the operator's usual price gate (< $3/GPU-h), one start
attempt, `up` sync of `SYNC_FILES.txt`, and `HOLD_START` handling; stop the VM afterwards):

```bash
bash serving/m0_20261104_realprobe/box/run_realprobe.sh --fix-perms
```

- `--fix-perms` applies only the two non-recursive chowns of the 11-02 fix if `h200/results` is not writable.
- `--mode-check` checks pins and the GPU and stops. `--keep-scratch` keeps the weight scratch ON THE VM (default: deleted).
- Needs on the box: an H200, docker with the judge image `lmsysorg/sglang:dev-muse-spark-open` already present (never
  pulled), outbound HTTPS to `huggingface.co` and `*.hf.co` (no token), >= 45 GB free on `/var/tmp`, >= 5 GB on the repo
  and `/tmp`, `serving/sglang/python/sglang` = base a55ab7d5 (checked file by file against `manifest/sglang_base_tree.md5`).
- Exit: 0 no blocker, complete; 3 no blocker, incomplete; 4 the fetch failed closed (tell T3); 1 BLOCKER (stop the first
  check, go to Yannic); 2 preflight refused (nothing ran).
- Results: `h200/results/realprobe_<UTC>_<id>/` with `REPORT.md`, `SUMMARY.json`, `summary.log`, per stage
  `0X_<stage>/{<stage>.log, exitcode, clk_<stage>.csv, p4.txt, run/stage_<stage>.json, run/progress.txt}`, `fetch/`
  (`fetch_state.json`, `fetch_requests.jsonl`, `fetcher.log`, `FETCH_ABORT.json` if any), `batch_env.txt`,
  `image_config.json`, `container_env.txt`, `container_writes_after_q5.txt`, `container_caches.txt`,
  `scratch_removed.txt`. No weight byte is ever written there.
- Re-run the summary offline (stdlib only): `python3 -I serving/m0_20261104_realprobe/box/rp_summary.py --results <dir>`.

Operator checklist after the run: fetch the results dir; confirm `scratch_removed=yes`; read `REPORT.md`'s first line
(BLOCKER / FETCH FAILED CLOSED / INCOMPLETE / NO BLOCKER) and send T3 the exact path.

## 2. What runs (order = decision value; details and rules in PREREG.md)

| # | stage | question | nominal cap | CLAIMED wall (basis) |
|---|---|---|---|---|
| 0 | preflight: pins, base tree md5s, GPU, docker, disk, results dir, tree copy, long-lived default-env container | - | - | ~0.5 min (cp of the 84 MB tree; `docker run -d`) |
| 1 | `q5build`: 8 racing ranks, judge-default env, real class + real hook, cold build | Q5 | 420 s | **2.5-3.5 min**: the qualification's 8 racing ranks built the same two default builds in 125.9 s (MEASURED `h200/results/m0qual_20261104T001640Z/01_build/run/stage_build.json`, with MAX_JOBS=2 and fresh dirs) + ~30 s imports / weight generation per rank + a 4.4 s full self-test |
| 1b | `stockwarm` (beside q1): stock Marlin first calls | report | 600 s | ~3.7 min (MEASURED 214.9 s cold T1 + 10.4 s prepare, same file) |
| 2 | `q1`: layers 59, 2, 31 x 8 offsets, real hook, full sweep forced, full-precision gate replay | Q1 | 660 s | **~4-5 min of GPU work** (24 items x ~10-12 s: full-sweep prepare MEASURED 4.4-4.8 s, the replay about the same, 864 MiB load) **if the data has arrived**; bounded by the download of 21.7 GB, which overlaps q5build |
| 3 | `q3`: M0d vs stock vs stock A/A, 22 widths x 2 families + isolation, per rank and 8-rank sums | Q3 | 540 s | ~3-4 min (24 items x ~8 s: ~46 cases at ~0.1-0.2 s, the qualification ran 453+ numerics cases in ~2 min, MEASURED `02_numerics` P4 log span 00:27:42-00:29:37) |
| 4 | `q2`: 60 layers x 8 ranks guards, norm exactness, sampled scale bytes | Q2 | 180 s | ~0.5-1.5 min (CLAIMED: <= 11.5 GB of sampled scale bytes read back from local disk) |
| 5 | `q4`: 14 widths, synthetic weights, qualification numerics rules + 300-replay bit-exact soak x 2 configurations | Q4 | 360 s | ~2.5-4 min (CLAIMED: 322 cases at ~0.25 s incl. two independent references; 28 soak runs of 300 replays) |
| 6 | cleanup (chown, container removal, scratch deletion), summary | - | - | ~0.5 min |

**GPU-minutes (CLAIMED):** VM start to SSH ~1.1 min (MEASURED in the last session: 00:16:53 -> 00:17:58), sync ~1 min,
the launcher ~16-20 min when the download keeps up, fetch-back and stop ~1 min: **~20 GPU-min expected, about $1** at
< $3/GPU-h. **Worst case:** the launcher's hard end clips every stage to 38 min after launch, plus ~4 min boot / sync /
fetch / stop = **~42 GPU-min** (< 45). The unknown is HF download throughput from the VM (not measured on the box): the
plan is 33.45 GB (Q1 21.74 GB, Q3 front end 0.23 GB, Q2 small 0.001 GB, Q2 samples 11.48 GB); at 100 MB/s that is
~5.6 min, at 30 MB/s Q1 is cut by its cap (INCOMPLETE, not a blocker) and Q2 gets fewer samples.

## 3. Files

- `box/run_realprobe.sh` host launcher; `box/rp_lib.sh` its stage runner (caps inside and outside the container, the
  batch hard end, P4 logger); `box/realprobe.py` the GPU stages (imports `serving/m0_20261103/box/m0_box.py` by pinned
  md5 for its pins check, synthetic weights, stock Marlin comparator, metrics, `numerics_verdict`, `soak_one`); `box/hfrange.py`
  the stdlib fetcher (also used on the dev PC); `box/rp_summary.py` the stdlib summary (PREREG rules).
- `manifest/`: `PINNED_MANIFEST.json` (128 official LFS files: path, size, oid, Xet hash; the box mirror and its commit),
  `fetch_plan.json` (2,236 items, deterministic, `local/make_plan.py`), `tensor_map.json` (2,360 tensors from all 127
  headers), `official/` (the official `config.json`, `hf_quant_config.json`, `model.safetensors.index.json`,
  `generation_config.json`, git-blob verified), `official_tree.json`, `mirror_trees.json`, `compare.json`,
  `pin_manifest.log`, `header_requests.jsonl`, `sglang_base_tree.md5`.
- `local/pin_manifest.py` (dev PC only, token), `local/make_plan.py`.
- `tests/fixtures_cpu.py` (host), `tests/judge_image_cpu.py` + `.sh` (judge image, CPU, no network); logs in `tests/out/`.
- `PREREG.md`, `PINS.md5` (what the launcher checks), `MD5SUMS` (every file here), `SYNC_FILES.txt`.

## 4. MEASURED on the dev PC (2026-11-04)

- Official listing with the local token (09:19 UTC): commit `4239e4db19376904f2e82c167e78f70abb5455fe`, gated=manual,
  128 LFS files, 533.039 GB. The token went only into the Authorization header of requests to `huggingface.co` for that
  repo (no redirect followed); a scan of this directory finds no token-like string.
- Both mirrors (`unsloth@fc6908f5`, `ml-resources@bf74c89d`) match every official LFS oid, size and Xet hash, and the 4
  small official files' git blobs (`manifest/compare.json`: MATCH).
- The content address is real: the mirror's resolve answers 302 with `x-linked-etag` = the official oid,
  `x-linked-size`, `x-xet-hash`; the CDN (`us.aws.cdn.hf.co`) answers a range with 206, `etag` = the Xet hash and
  `content-range` with the full size. All 127 headers (304,752 B, 254 resolves) were read through `box/hfrange.py`
  with every check on; the index and the headers agree on all 2,360 tensor names.
- Layout facts used by the plan: per NVFP4 layer `gate_up_proj` U8 [256, 8192, 2048], `gate_up_proj_weight_scale` F8_E4M3
  [256, 8192, 256], `down_proj` U8 [256, 4096, 2048], `down_proj_weight_scale` F8_E4M3 [256, 4096, 256], scale_2 F32 [256, 2]
  / [256], input scales, `post_expert_norm.weight` BF16 [4096], router `gate.weight` **F32** [256, 8192] + bias; layers 0
  and 61 hold BF16 experts; a rank's 32 experts are one contiguous byte range per tensor (864 MiB per rank-layer).
- Judge image defaults (`docker image inspect`, dev PC): no `User` (root), no `TORCH_EXTENSIONS_DIR` / `MAX_JOBS` /
  `TRITON_CACHE_DIR` / `HOME` in `Config.Env`, WorkingDir `/sgl-workspace/sglang-muse-spark`; torch's default build
  root resolves to `/root/.cache/torch_extensions` (fixture J23).

## 5. Local tests

- `python3 -I serving/m0_20261104_realprobe/tests/fixtures_cpu.py --live`: **72/72 OK** (`tests/out/fixtures_cpu.log`):
  - fetcher: clean fetch; 12 fail-closed cases (wrong / missing X-Linked-Etag, wrong / missing X-Xet-Hash, wrong size,
    missing / wrong CDN ETag, wrong Content-Range, no redirect, range ignored, 404, disallowed redirect host); resume
    after resets with no byte counted twice; persistent resets; 429; the cap (plan refusal with no request sent,
    reservation, received bytes, an oversize single request); deadline; plan / manifest / leftover-scratch guards; SIGTERM to the fetcher's own pid (as the launcher
    stops it) ends it cleanly; no token in the fetcher;
  - the real pinned plan (8 checks);
  - the summary: positive control plus 22 must-FAIL blocker cases (B1 crash / hang / illegal text / Q5 rank crash / a Q1
    or Q3 item that raised, B2 at
    Q1 forward, Q1 replay, Q3, Q4, Q5, B3 at Q1 / Q3 / Q2 guard / header / eps, B4 at Q1 / Q2, B5 bound / bit-exact, B6
    build failure / missing ranks) and the non-blocker paths (capped while waiting, fetch failed closed -> exit 4,
    plain-PRMT report-only, Q4 inventory-only shortfall, skipped stage);
  - stage caps through `box/rp_lib.sh` with a stub container: killed at the cap (rc 124), hard-end clipping, skip with no
    time, HANG vs CAPPED-WAITING attribution;
  - live: the executor on the real mirror for header bytes only (8 resolves, every check on), bytes equal the pinned
    header md5s.
- `bash serving/m0_20261104_realprobe/tests/judge_image_cpu.sh`: **27/27 OK** (`tests/out/judge_image_cpu.log`), in the judge
  image, CPU only, no network, CUDA hidden, with test-only stand-ins (an SM90 / 132-SM device report, CPU parameters that
  claim CUDA as `check_d2_real_layer.py` did, a sentinel or stub build, a no-op stock repack): the qualification's
  `env_check` on the M0d tree; the judge flags; the real `MuseSpark1xFp4Experts` taking the rank slices; the real hook's
  fallback branch (reason, latch, stock's alias branch); the real hook's FAST path with the stub (SC6 selected, natives
  freed) and the full-precision replay reproducing the module's logged self-test string exactly; the real class forward;
  Q2's whole stage on a fake 60-layer scratch finding exactly the 4 planted defects (zero global scale -> one rank
  refused; inexact norm gain -> all 8 ranks; a 0x05 byte -> LUT; a 0x3F byte -> plain PRMT) and the summary turning that
  record into B3 x2, B4 x1 and one report flag; the Q3 front end; the Q5 helpers; and `stage_q1` END TO END on the
  fake scratch with the stub (L59 r3 FAST / SC6 / replay = log / 3 finite forwards; 23 items NO DATA, INCOMPLETE), then
  with the module's pooled gate made to fail: FALLBACK with the module's reason, the rebuilt FastMoe's replay showing the
  failing gate, and the summary calling it a B3 blocker.
- Compile-only checks: none run (not needed: Q5 builds exactly the defines the qualification built and the r13 preflight
  compiled; nothing new is compiled).

## 6. Not testable locally (first exercised on the box)

- Any sm_90a kernel (M0d, stock Marlin): Q1 / Q3 / Q4 / Q5 numbers, the real self-test on real weights, the soak.
- The judge-default cold build itself (nvcc in the image, torch's build lock under 8 real racing processes) and stock
  Marlin's JIT.
- The real-class path on a real GPU (the CPU fixture used stand-ins for the CUDA device checks); `publish_judge` with a
  real GPU visible (if the explicit flags are refused it publishes the qualification's default config, where 'auto'
  resolves to Marlin on SM90, and records which); `stage_q3` / `stage_q4` / `stage_q5build` / `stockwarm` end to end
  (they call stock Marlin, the board's CUDA weight generator or real builds; their own helpers were exercised on the CPU,
  `stage_q1` ran end to end with a stub kernel).
- HF download throughput and reset rate from the VM; whether the box's CDN edge also sends the Xet-hash ETag (if not,
  the fetch fails closed by design and the batch reports exit 4 after Q5 and Q4).
- Memory headroom of 8 rank processes on one H200 (CLAIMED ~60 GB peak while each generates the board's 256-expert
  weights before slicing 32).

## 7. Pins

- **`PREREG.md` md5 `3297043f6d2ed7504f8e6e39415bd620`** (sealed 2026-11-04 ~10:05 UTC; also in `PINS.md5`, which the launcher checks first).
- `PINS.md5` md5 `a6442c8d3298aff6aa2bc4b39e60a745` (26 files); `MD5SUMS` covers every file in this directory.
- Frozen inputs (checked by `PINS.md5` before anything runs): patch `d3dc7926…`, M0d overlay files (`b01e23c9…`,
  `c810cff8…`, `83f62721…`, `36e9d2b9…`), the M0 / M0b / M0c modules (`76df71b3…`, `bd7e7e94…`, `52478b9e…`), `m0_box.py`
  `65a867d7…`, `h200/replica_core.py` `bd3aaa32…`, `p4_validity.py` `d6ec8217…`, `problems/moe_w4a16/{reference,checks,
  nvfp4}.py` (`987a603e…`, `18be7875…`, `ccb2e4ca…`), plus every probe script and manifest file.
