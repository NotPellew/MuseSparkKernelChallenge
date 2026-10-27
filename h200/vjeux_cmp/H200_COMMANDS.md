# H200 commands — ours vs team vjeux (one queue job per problem)

Everything runs inside `okc_dev` from the repo root, through the FIFO queue of `h200/remote_dev.sh` (RUNBOOK §10a:
`queue | jobs | wait ID | log ID | cancel ID`). The five timing+trace jobs are **exclusive** (default lane: timing +
CUPTI must not share the GPU). Queue all five at once — they run FIFO, so the GPU never waits for a human turn.

What one job does per file of the problem, each file in its own process (decode prepare can hold >100 GiB):

1. `reference.generate_weights` → `prepare()` (import + prepare time recorded);
2. the scored shapes, judge-style: one CUDA graph per shape, **256 MB cold-L2 flush by read + 300 µs gate before every
   replay**, event median of 40 replays minus the measured replay overhead, and a numerics check through
   `reference.check_implementation` after the first and after the last replay;
3. a CUPTI trace of one replay at the 3 representative shapes (smallest / mid / largest scored): every kernel per call
   with duration, launch count, grid, block, registers, smem;
4. `results/<problem>.json` + `results/<problem>.md` (per-shape µs ours vs vjeux, ratios, kernel lists side by side).

Assume the session's `up` already ran (clock lock 1980 MHz, DCGM stopped, repo synced once).

## 1. Sync (once, ~30 s)

```bash
bash h200/remote_dev.sh sync okc-h200 \
  h200/vjeux_cmp h200/replica_core.py h200/profile_one.py \
  dev/r12/cand_r12_a.py \
  problems/attention_decode/cand_r12_frozen_d.py \
  problems/moe_w4a16/cand_r19_fc.py problems/moe_w4a16/r20/cand_r20_fc.py \
  problems/decode_layer/cand_o11a_cz_frozen.py problems/decode_layer/cand_o12b_frozen.py \
  problems/prefill_layer/r10/cand_r10_f5.py
```

`h200/vjeux_cmp` carries the five read-only vjeux copies (`vjeux/`, Apache-2.0, see `vjeux/ATTRIBUTION.md`), the
harness, and the scripts. `replica_core.py` / `profile_one.py` are the timing + prepare plumbing the harness reuses.
No `okc` command is used anywhere.

## 2. Timing + kernel trace — one queue job per problem (order: decode, MoE, attention, prefill, bf16)

```bash
bash h200/remote_dev.sh queue okc-h200 --timeout 25m --label cmp-decode -- \
  python3 h200/vjeux_cmp/cmp.py --problem decode

bash h200/remote_dev.sh queue okc-h200 --timeout 20m --label cmp-moe -- \
  python3 h200/vjeux_cmp/cmp.py --problem moe

bash h200/remote_dev.sh queue okc-h200 --timeout 15m --label cmp-attention -- \
  python3 h200/vjeux_cmp/cmp.py --problem attention

bash h200/remote_dev.sh queue okc-h200 --timeout 20m --label cmp-prefill -- \
  python3 h200/vjeux_cmp/cmp.py --problem prefill

bash h200/remote_dev.sh queue okc-h200 --timeout 15m --label cmp-bf16 -- \
  python3 h200/vjeux_cmp/cmp.py --problem bf16 && python3 h200/vjeux_cmp/summarize.py
```

Watch with `bash h200/remote_dev.sh jobs okc-h200`; read one with `log okc-h200 0007 --tail 60`. The worker prints
`[problem/role] ...` lines per shape and `ABORT`/`sm_90a_only` on a file that cannot run; a `--timeout` kill still
leaves a partial `results/<problem>.json` (it is checkpointed after every shape).

| order | label | files timed | expected | worst case (`--timeout`) |
|---|---|---|---|---|
| 1 | `cmp-decode` | o11a, o12b, vjeux decode | 8–12 min (first builds ~3 min) | 25 min |
| 2 | `cmp-moe` | r19_fc, r20_fc, vjeux moe | 6–9 min | 20 min |
| 3 | `cmp-attention` | r12_frozen_d, vjeux attention | 4–6 min | 15 min |
| 4 | `cmp-prefill` | r10_f5, vjeux prefill | 6–9 min | 20 min |
| 5 | `cmp-bf16` | r12_a, vjeux bf16 | 4–6 min | 15 min |

Expected total **≈ 28–42 min** of exclusive GPU time (the ranges are build-cache dependent: the first job on a fresh
container pays for its own extensions only; `/okc_cache` keeps them for later jobs). If the session is short, drop a
problem: `cancel okc-h200 0005` (queued only) or run with `--files ours-o11a` to time just one file.

Optional subsets inside a job (same command, cheaper):

```bash
# only the reference side of a problem (useful when only vjeux changed)
python3 h200/vjeux_cmp/cmp.py --problem moe --files vjeux
# fewer replays (a smoke test; never compare numbers from it with a full run)
python3 h200/vjeux_cmp/cmp.py --problem attention --quick
```

## 3. Optional ncu pass — top-3 kernels per file (exclusive lane, +10–15 min per problem)

`cmp_ncu.sh` reads `results/<problem>.json` (so run step 2 first), takes the top-3 kernels by traced time per file at
the chosen shapes, and profiles the **eager** `kernel_fn` with `h200/profile_one.py` under
`--profile-from-start off --clock-control none`, following `h200/ncu.sh` conventions. Metrics: duration, DRAM
throughput %, achieved occupancy, inst issued/cycle, registers/thread, smem/block, grid, block, and the full warp-stall
breakdown.

```bash
bash h200/remote_dev.sh queue okc-h200 --timeout 30m --label cmp-ncu-decode -- \
  bash h200/vjeux_cmp/cmp_ncu.sh --problem decode --shapes 4 --top 3

bash h200/remote_dev.sh queue okc-h200 --timeout 25m --label cmp-ncu-moe -- \
  bash h200/vjeux_cmp/cmp_ncu.sh --problem moe --shapes 5 --top 3
```

Each (file, shape) re-runs import + prepare inside ncu (that, not the counting, is the cost: expect 3–5 min per file
for decode, 1–2 min for the rest). Add `--files ours-o11a,ours-o12b` to profile only our side. Fold the CSVs into the
problem JSON/MD afterwards (CPU only, seconds):

```bash
bash h200/remote_dev.sh run okc-h200 -- python3 h200/vjeux_cmp/cmp.py --problem decode --ncu-parse
bash h200/remote_dev.sh run okc-h200 -- python3 h200/vjeux_cmp/summarize.py
```

If ncu reports `ERR_NVGPUCTRPERM` / "driver resource was unavailable", counters are blocked (DCGM running, or the
container started with `--no-privileged`): restart with `bash h200/remote_dev.sh up okc-h200 --force` (privileged) and
`sudo dcgmi profile --pause`. The script exits 3 in that case.

## 4. Fetch (once, ~5 s)

```bash
bash h200/remote_dev.sh fetch okc-h200 h200/vjeux_cmp/results h200/vjeux_cmp
bash h200/remote_dev.sh fetch okc-h200 h200/vjeux_cmp/RESULTS.md h200/vjeux_cmp
```

That brings back `h200/vjeux_cmp/results/` (per-problem JSON + MD, kernel traces, full error logs, ncu CSVs) and
`RESULTS.md` (the one-page summary `summarize.py` writes; regenerate locally with
`python3 h200/vjeux_cmp/summarize.py` after any fetch).

## 5. Reading the result

- `results/<problem>.md` — per-shape µs for every file, `ours/vjeux` ratio per shape (>1 = vjeux faster), the
  judge-shaped ratio (weighted sums per load, geomean over loads), then the per-call kernel list of each side and the
  ncu summary if step 3 ran.
- `results/<problem>.json` — everything above plus raw replay arrays (`runs_ns`), check messages, timer settings,
  `error_file` pointing at `results/logs/<problem>__<role>.err.txt` for a file that failed.
- Kernel traces (chrome trace JSON, open in `chrome://tracing` or `perfetto`): `results/traces/<problem>__<role>__s<idx>.json`.

## 6. What can go wrong on the VM (and what the harness does)

| risk | handled how |
|---|---|
| vjeux decode `prepare()` holds >100 GiB | one file per process; the parent holds no GPU memory; shapes are timed and freed one at a time. Keep the GPU idle otherwise during `cmp-decode`. |
| a candidate OOMs or crashes the context | that worker's JSON is written up to the last finished shape; the other files still run; the queue continues. |
| a build error at import/first call | recorded as `sm_90a_only` (wgmma/TMA/sm_90a markers) or `failed`, with the full ninja/ptxas log in `results/logs/`. On the H200 nothing should hit this; if something does, it is a real portability bug worth knowing. |
| `--timeout` fires | SIGTERM → the worker checkpoints and exits; the partial JSON/MD is fetched as usual. |
| first job's compile time | caches live on `/okc_cache` (shared with our own extensions); the second run of the same problem is minutes faster. |
| ncu counters blocked | `cmp_ncu.sh` exits 3 with the reason; timing results are unaffected. |
| `/okc_cache` fills up | the vjeux files add a few GB of extensions (decode builds the most); check with `df -h /okc_cache` before the session if it was close last time. |
| different file hash from the judge run | all five copies are byte-identical to public commit `3fa2f6b` (sha256 in `vjeux/SHA256SUMS`); timings are ours-vs-theirs on the same node, so node-to-node drift cannot explain a gap. |
| extra GPU work sneaks in | `cmp.py` refuses to time a file whose `DIAG` / `GEMM_DIAG` / `DIAG_BW` / `DIAG_LAYERS` switches are on. All published values are off and the copies are unmodified. |

## 7. Smoke status (local RTX 5070 Ti, sm_120; 2026-10-27 evening)

Run as `OKC_MEM=10G dev/gpurun timeout 1200 .venv-judge/bin/python h200/vjeux_cmp/cmp.py --problem <p> --quick`:

| problem | our file | result | vjeux file |
|---|---|---|---|
| decode | o11a: prepare 2.5 s, 3/3 scored shapes pass numerics, 13 kernels/call | ok | not attempted in that run |
| moe | r19 prepare 32 s / r20 prepare 3 s, 3/3 shapes pass, 3 kernels/call (2× `moe_gemm` + `moe_combine`) | ok | `sm_90a_only` (ptxas: wgmma … not supported on `sm_120`) |
| attention | r12_frozen_d: 3/3 shapes pass, 1 kernel/call | ok | `sm_90a_only` (same ptxas cause), recorded after one attempt |
| bf16 | r12_a: 3/3 shapes pass, 1 kernel/call | ok | `sm_90a_only` (wgmma in the `_120a` build) |
| prefill | r10_f5: prepare 30 s, shape 0 (753 tok) 76 ms; 3012/16K shapes OOM on the 16 GB card | partial (harness recorded the OOMs and kept going) | not attempted |

The harness itself (weights → prepare → graph capture → 256 MB-flush event timing → numerics → CUPTI trace →
per-problem JSON/MD → `summarize.py`) is exercised end to end. ncu: `cmp_ncu.sh` resolved the plan and launched
`profile_one.py` under `ncu` with `--profile-from-start off --clock-control none`, then stopped at the expected local
`ERR_NVGPUCTRPERM` (counters need root; exit 3). The CSV post-processing (`--ncu-parse`) was validated on a synthetic
ncu raw CSV: name matching is prefix-based on the metric name, and a "No kernels were profiled" retry strips template
arguments from the kernel names (ncu's demangled base prints `(bool)0` where Python's trace says `false`). On the VM,
pass `PY=python3` is unnecessary; outside the container set `PY=.venv-judge/bin/python`.
