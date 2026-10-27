# `h200/multi8` — handoff (agent-to-agent)

Last updated: 2026-10-27 ~20:15 UTC. Read this first after a restart; `README.md` is the human-facing plan, this is the
state of the work.

## Status

**Built and locally tested; never run on the real 8×H200 node.** Nothing here has touched a GPU beyond `nvidia-smi`,
no ssh, no `okc`. The only download was a ~0.5 MB slice of `hf-internal-testing/tiny-random-gpt2`; the real 543 GB
checkpoint was never fetched. Everything below is ready for a first run on the node.

Deliverables are in this directory plus the multi-GPU extension in `h200/remote_dev.sh`:

| file | what it is |
|---|---|
| `README.md` | purpose, minute-by-minute 2 h plan, timings/cost, preemption playbook, script reference, troubleshooting |
| `setup.sh` | preflight (8× H200 SXM, driver ≥ 580, MIG/NVL refusal, disk), image pull, detached download, verification |
| `download.py` | resumable parallel HF download + per-file oid verification + index shard check (runs in the image) |
| `lib.sh` | one source of the judge flags, paths, docker/nsys/token helpers, server start/stop/status, dry guards |
| `run_stock.sh` | server in `okc_srv_stock` from the pristine image, judge flags verbatim |
| `run_patched.sh` | same server in `okc_srv_patch` with `pip install -e serving/sglang/python --no-deps` (or `patch.diff`) |
| `bench.sh` + `bench_client.py` | agentic multi-turn load at c=1/4/16/32, exactly 220 output tokens, TTFT/per-user metrics |
| `compare.py` | exact-answer match + first divergence, throughput/TTFT/user ratios, gates, `comparison.json` |
| `nsys_step.sh` + `nsys_attr.py` | nsys window + torch-profiler VERIFY/DRAFT window, attribution table |
| `sync.sh` | rsync push loop / pull one-shot; no `--delete` |
| `lanes.sh` | 8-lane wrapper: `up/queue/sweep/wait-all/status/jobs/down` |
| `test_lanes.sh` | the local 27-assertion suite for the N-lane queue (fake docker + fake GPUs) |

`h200/remote_dev.sh` now supports `up --gpus N` and `run/queue --gpu SPEC` (`any`, `N`, `N-M`, comma list, `all`).
N=1 is the default and keeps the old single `run.lock` and the old `jobs`/`status` output.

## What has been verified locally

Run these from the repo root. The suite takes ~50 s per pass; give it a 400 s timeout (the shell tool's 120 s default
killed a 3-pass loop once).

```bash
bash h200/multi8/test_lanes.sh            # 27 passed / 0 failed, run 5× after the clock fix (see below)
for f in h200/multi8/*.sh; do bash -n "$f"; done
for f in h200/multi8/*.py; do python3 -m py_compile "$f"; done
python3 h200/multi8/nsys_attr.py --selftest
python3 h200/multi8/bench_client.py --selftest
```

* Queue: 7 cases — N=1 strict FIFO and old formats; 8 `any` jobs one per lane; pinned lane 3 waits and stays alone;
  `--gpu all` drains then blocks the queue head-of-line; `--gpu 0-1` two lanes, `--gpu 9` refused; `jobs`/`status`
  formats; `run` in a lane and N=1 unchanged.
* Downloader: plan/fetch/verify, idempotent re-run, truncate → rc 1, repair, bad repo → rc 2, real-repo dry run
  (533.0 GB/141 files checkpoint, 9.8 GB/4 files drafter).
* Bench/compare against two local mock `/generate` servers: identical answers → all gates pass; one flipped token →
  0% match, first divergence at char 39/40, rc 1; `--resume` skips a finished rung. Uses `/tmp/opencode/hfvenv` for
  `aiohttp` (`PATH=/tmp/opencode/hfvenv/bin:$PATH`), mock servers on ports 31001/31002.
* Dry runs: `setup.sh --dry-run`, `run_stock.sh --dry-run`, `run_patched.sh --dry-run` (their `server-*.argv` are
  byte-identical, 34 lines), `nsys_step.sh --dry-run` (full `nsys profile` command line),
  `lanes.sh --dry-run up/queue/sweep`, `sync.sh once` to a local mirror + a 2 s loop.
* `nsys_step.sh` finds a host install (`/opt/nvidia/nsight-systems/<ver>`) and mounts it at `/opt/m8-nsys`; on this
  box `m8_nsys_host_dir` correctly resolves to `/opt/nvidia/nsight-systems/2026.3.2` (the `/usr/local/cuda-13.4/bin/nsys`
  file is a 743-byte wrapper script, so the resolver reads the install it points at instead of mounting `cuda-13.4`).

**Not tested:** the image and its SGLang build, the real weights, `/start_profile` behaviour on the node, nsys capture
with real CUDA graphs, real throughput/TTFT, and whether the torch-profiler spans are named as expected. Treat the
first node run as bring-up, not as a benchmark.

## Decisions and why

* **Extend `remote_dev.sh` instead of a second queue.** One worker, one FIFO and one job list serve both modes; N=1
  remains the default so existing agents are unaffected. Locks live in fds 20+i and are inherited by the job child
  (`( exec_job "$d" ) 200>&- &`), so a lane is held exactly as long as the job. `--shared` in multi-GPU mode takes a
  whole lane (deliberate difference); stale compile-lock cleanup only runs when `GPUS == 1`.
* **Pinned/whole-node jobs block the queue head-of-line** (`any` jobs skip lanes reserved by earlier queued jobs).
  This guarantees a `--gpu all` server is never starved by a stream of single-GPU jobs.
* **Two containers for the A/B.** `okc_srv_stock` is the pristine image; `okc_srv_patch` has the editable install.
  Starting one stops the other's server (and any nsys server) because one node can run one 8-GPU server.
* **Judge flags verbatim**, generated once in `lib.sh`; only `--model-path`/`--speculative-draft-model-path` point at
  the verified local copy (`M8_USE_HUB_IDS=1` passes repo ids instead). The two `.argv` files are byte-identical.
* **Weights on local NVMe** (`M8_ROOT=/data/multi8`, 620 GB free minimum). A network disk would turn a 3-min load into
  20+ and compete with the download. The downloader runs in a detached `okc_dl` container because the image has
  `huggingface_hub`; the host may not.
* **Profiles never share files.** Quick results go to `<run>/bench/`, `--like-judge` to `<run>/bench-judge/`. Without
  this the judge-shaped c=16 run would overwrite the quick profile's `c16_rep0.jsonl` in the same server run dir and
  make a later compare mix two different conversation shapes.
* **Attribution = nsys + torch spans.** nsys alone cannot separate verify from draft (same kernel families); the torch
  spans `step[VERIFY bs=…]`/`step[DRAFT bs=…]` are the only reliable split. nsys gives GPU idle and `scheduler.*` NVTX.
* **Gates are strict by default.** `--min-match 1.0` (the judge's tolerance is uncalibrated), TTFT ≤ 2.00× on p50 and
  p90, per-user rate < 0.90× fails and 0.90–1.00× warns.
* **Keep the lanes up during serving.** `lanes.sh up` applies the 1980 MHz clock lock and turns DCGM off; those are
  the conditions the judge sees. `lanes.sh down` restores clocks/DCGM and stops the worker — teardown only.

## Dead ends and traps already hit (do not redo)

* `docker image inspect -f '{{.Size}}' <missing>` prints `0` on this Docker; test existence separately.
* `compgen -G` with `**` needed `shopt -s globstar nullglob`; the README example uses `round*/*.py` (30 files), not a
  nested `**` glob.
* `bash compare.py` is wrong (it is Python); the README uses `python3 h200/multi8/compare.py`.
* `bench.sh --dry-run` still needs a `launch-<mode>.json` from a server run; it is not a substitute for starting one.
* The nsys host binary may be a wrapper script; mount the install tree (`.../2026.3.2`), not the CUDA `bin` dir.
* **Flaky test root cause: this host's clock steps backwards.** `date +%s%3N` went 952866 → 953695 → 953272 within
  0.4 s, which made serial jobs look overlapped in `analyze`/`overlap_free`. The ledger is now read in **append order**
  (O_APPEND is ordered; the lock only lets the next probe start after the previous `end`), never by timestamps.
  `reset` also waits for the worker to die before deleting state. 5× 27/27 since.
* Do **not** run `remote_dev.sh down` in local tests: it calls `nvidia-smi -rgc/-rmc` on the real GPU. Kill
  `$STATE/jobs/worker.pid` instead.
* All multi8 tests are CPU-only; run them outside `dev/gpurun` (or with `OKC_NOLOCK=1`). `dev/gpurun` now caps jobs at
  2700 s and watches for hangs.

## Exact next steps on the node

First run (bring-up; stop after step 4 if anything looks wrong):

```bash
cd ~/MuseSparkKernelChallenge && export M8_ROOT=/data/multi8
bash h200/multi8/setup.sh --check                     # refuses NVL/MIG/driver<580/<620 GB free
bash h200/multi8/setup.sh --dry-run                   # print the pull/download plan
bash h200/multi8/setup.sh --background                # pull (2–5 min), then detached okc_dl download
bash h200/multi8/setup.sh --status
```

Then the 2 h plan from `README.md` §1 (T+ times): `lanes.sh up` → `lanes.sh sweep` (kernel work while the NIC is
busy) → `lanes.sh wait-all` → `run_stock.sh` → `bench.sh --mode stock` → `run_patched.sh` → `bench.sh --mode patch` →
`compare.py` → `nsys_step.sh --mode patch --concurrency 16,32` → `nsys_attr.py`/attribution → judge-shaped c=16 →
`sync.sh once` → `run_patched.sh --stop; lanes.sh down`.

Restart after preemption: `setup.sh --background` (finished shards skipped, verification re-hashes only new files);
kernel results already written per file; bench `.done` markers are per run dir (`bench/` or `bench-judge/`), and after a
node loss the new run dir re-runs the 3–5 min quick profile. Sync the laptop mirror before teardown.

## Open risks

* The first node run is unproven: image SGLang version, CUDA-graph capture, `/start_profile` on rank 0, nsys CUPTI
  permissions, and the torch span names. Budget one bring-up cycle; do not trust the first timing.
* Answer tolerance is uncalibrated. `--min-match 1.0` is deliberately strict; if the scored judge tolerates
  "as well as stock agrees with itself", one diverging token may not zero the score. Only a scored `okc serve check`
  can tell.
* HF rate limits/egress (public repos, token only raises limits); a 200 MB/s link puts verification at ~T+0:50 and
  shifts the A/B; the README has the 60-min and slow-download variants.
* Preemption loses local NVMe and the 543 GB download; a persistent volume at `M8_ROOT` is the only real fix.
* Clock instability on this laptop only affected the local test, not the node; it is fixed in the test by reading the
  ledger in append order.
* `--gpu all` blocks the queue behind it by design; do not queue a server through `lanes.sh` while kernel jobs are
  queued — use `wait-all` first, as the plan does.
