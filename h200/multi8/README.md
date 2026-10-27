# `h200/multi8` — the 8×H200 serving A/B, and 8 kernel lanes while the weights download

Two jobs, one directory:

1. **The serving A/B.** Bring up the judge image's own SGLang (`stock`) and the same server with our checkout installed
   in a second container (`patch`), both with the judge's flags verbatim (`serving/RULES.md`), drive identical
   multi-turn agentic conversations at c=1/4/16/32 with exactly 220 output tokens, and diff the answers. The output is
   the two numbers that decide a serving submission: **throughput ratio** (the score) and **exact-answer match rate**
   (the gate that can zero it), plus the TTFT ratio (must be ≤ 2× at every load).
2. **The kernel lanes.** The checkpoint is 533 GB and the download is network-bound; the node has 8 idle GPUs for the
   first 15–45 minutes. `lanes.sh` turns `h200/remote_dev.sh` into 8 exclusive GPU lanes (one flock per GPU,
   `CUDA_VISIBLE_DEVICES=<i>` per job), so a kernel sweep runs one job per GPU while the weights land, then the queue
   drains and the whole node goes to the server.

Nothing here calls `okc` or `okc serve`: scored serving runs are limited, and this is the rehearsal that makes the one
scored run count.

```
setup.sh       preflight, image pull, resumable parallel download, per-shard verification (533 GB + 9.8 GB)
run_stock.sh   the stock server in okc_srv_stock (pristine image; nothing is installed into it)
run_patched.sh the patched server in okc_srv_patch (pip install -e serving/sglang/python --no-deps)
bench.sh       the A/B load: 4 rungs, exact-220 requests, text kept for the diff
compare.py     match rate + first divergence, throughput / TTFT / per-user ratios, pass/fail gates
nsys_step.sh   c=16 and c=32 under nsys (kernel timeline, GPU idle, scheduler NVTX) + torch spans (VERIFY vs DRAFT)
nsys_attr.py   the attribution table; --selftest runs offline
sync.sh        rsync results off the node every N minutes (push), or pull them onto the laptop
lanes.sh       8-GPU lanes: up / queue / sweep / wait-all / status / down
lib.sh         paths, docker, the judge flag list (one source), health/start/stop helpers
download.py    the downloader (runs inside the image, which has huggingface_hub)
bench_client.py the load generator (aiohttp; runs inside the container)
HANDOFF.md     agent handoff: what is built/tested, decisions, traps, exact restart steps
```

Facts this is built on (measured from the Hub API, 2026-10-27): the checkpoint is **141 files / 533.0 GB (127
safetensors shards, 8–17 GB each)**, the drafter **4 files / 9.8 GB**. Both repos are public and ungated.

---

## 0. One-time setup

The scripts run **on the node**. Get the repo there with `h200/remote_dev.sh` (it rsyncs the checkout), and give the
node a token if you have one — the repos are public, so it only raises the rate limit:

```bash
# on the node (or through remote_dev.sh): token, never committed, never printed by these scripts
printf '%s' '<HF token>' > /data/multi8/hf_token && chmod 600 /data/multi8/hf_token
export M8_ROOT=/data/multi8          # the scripts' default; exported so the run-dir paths below expand
```

`M8_ROOT` defaults to `/data/multi8`; every run dir lands in `$M8_ROOT/results/<stamp>_<mode>`. **Put it on the local NVMe** (`df -h /data`, `lsblk -dno NAME,ROTA`): 543 GB of
weights on a network disk turns a 3-minute load into 20+, and the download would compete with the server's reads.

---

## 1. The 2-hour plan, minute by minute

Assumes the node is up at T+0:00, the repo is synced, and `M8_ROOT` is on local NVMe. The plan is built so that
**nothing waits on the download**: the kernel sweep fills every GPU while the NIC is busy, and the server starts the
minute verification passes.

| time | action | command | expected |
|---|---|---|---|
| T+0:00 | hardware/disk check (30 s), then start the pull+download detached | `bash h200/multi8/setup.sh --check && bash h200/multi8/setup.sh --background` | preflight ~30 s; the image pull (24 GB) blocks inside `--background` for 2–5 min, then it returns |
| T+0:05 | 8 lanes up (checks, clock lock 1980, DCGM off, container) | `bash h200/multi8/lanes.sh up` | 2–3 min |
| T+0:08 | queue a kernel sweep, one job per GPU (30 candidates in rounds 10–13; `--max 8` queues one batch) | `bash h200/multi8/lanes.sh sweep --files 'h200/candidates/moe_w4a16/round*/*.py' --template 'mkdir -p out && timeout 1200 python3 h200/judge_replica.py {} --problem moe --nearby --json out/$(basename {}).json' --max 8` | jobs start within ~10 s, one per lane |
| T+0:08–0:35 | **download and kernel sweep run together** (network vs GPU). Check progress at T+0:15/0:25 | `bash h200/multi8/setup.sh --status; bash h200/multi8/lanes.sh status` | download ETA printed every 10 s; 8 jobs 10–20 min each |
| T+0:15 (1 GB/s) → T+0:32 (400 MB/s) → T+0:50 (200 MB/s) | weights downloaded + verified | `setup.sh --status` shows `verified: <date>` for both repos | 543 GB; verify adds 3–5 min |
| T+0:35 | drain the lanes; **do not queue more** | `bash h200/multi8/lanes.sh wait-all --timeout 1200` | waits for the last jobs |
| T+0:40 | stock server (judge flags, stock image) | `bash h200/multi8/run_stock.sh` | 5–8 min to `ready` |
| T+0:48 | stock bench, quick profile (c=1/4/16/32, 1 rep, ~17K-token contexts) | `bash h200/multi8/bench.sh --mode stock` | 3–5 min |
| T+0:53 | patched server (stock is stopped automatically; editable install) | `bash h200/multi8/run_patched.sh` | 5–8 min |
| T+1:01 | patched bench, identical load | `bash h200/multi8/bench.sh --mode patch` | 3–5 min |
| T+1:06 | **the decision** | `python3 h200/multi8/compare.py --stock "$(ls -td "$M8_ROOT"/results/*_stock | head -1)" --patch "$(ls -td "$M8_ROOT"/results/*_patch | head -1)"` | 10 s |
| T+1:08 | nsys at c=16, then c=32 (one server start each) | `bash h200/multi8/nsys_step.sh --mode patch --concurrency 16,32` | 15–20 min |
| T+1:28 | read the attribution, pick the next patch | `cat "$(ls -td "$M8_ROOT"/results/*_nsys-patch | head -1)"/attribution.json` | 5 min |
| T+1:33 | judge-shaped number on the noisiest rung | `bash h200/multi8/bench.sh --mode patch --like-judge --concurrency 16 --reps 1` | 3–5 min |
| T+1:45 | final sync + snapshot the evidence | `bash h200/multi8/sync.sh once --dest <mirror>` | 10 s |
| T+1:50 | stop servers, restore clocks/DCGM, stop the VM | `bash h200/multi8/run_patched.sh --stop; bash h200/multi8/lanes.sh down` | 1–2 min |

**If you only get 60 minutes:** T+0:00 setup `--background`, T+0:05 lanes + sweep, T+0:30 `wait-all`, T+0:32 stock
server, T+0:40 stock bench, T+0:46 patched server, T+0:54 patched bench, T+1:00 compare. Skip nsys — a correct A/B
with a decision is worth more than a trace you cannot act on.

**If the download is the slow part** (200 MB/s → T+0:50): let the kernel sweep run to T+0:45 instead of draining at
T+0:35, and start the stock server the moment `setup.sh --status` says verified. The A/B then lands at T+1:10 and
there is time for one nsys rung (c=16), not two. The order of value is: exact-answer A/B → throughput at c=16/32 →
attribution.

### What runs while the checkpoint downloads

The download is network-bound and the kernel sweep is GPU-bound, so they overlap cleanly. Two rules:

* The sweep must not outlive the download by much: keep each job ≤ 20 min (`timeout` inside the template), queue at
  most 8 at a time, and `wait-all` before starting the server. A job still running when the server wants all 8 GPUs
  would be the one thing that forces a choice; `--gpu all` blocks the queue behind it, but the server is not in the
  queue.
* The lanes use the same judge image and the same repo, so the sweep is also a free smoke test of the image and of the
  compile caches. `--cpu` jobs (builds) can run 3 at a time and need no lane.

The image pull is the only serial part: `setup.sh --background` waits for it (2–5 min) before detaching the download,
and `lanes.sh up` needs the same image. If the pull is slow, the lanes start at T+0:08 instead of T+0:05; the rest of
the plan shifts by the same amount.

---

## 2. Preemption: what survives, what to re-run

The node's local NVMe dies with a preemption; the laptop mirror does not. `sync.sh` is the insurance policy: start it
once (`bash h200/multi8/sync.sh start --dest <user>@<laptop>:/data/multi8-mirror --interval 300`) and every result
directory, server log and launch record is mirrored every 5 minutes.

| preempted during | what is lost | restart |
|---|---|---|
| image pull / download | the unfinished shards (huggingface_hub keeps `.incomplete` staging, so a shard resumes where it stopped) | `bash h200/multi8/setup.sh --background` — finished files are skipped, verification re-hashes only new/changed files |
| verification | seconds of hashing | `bash h200/multi8/setup.sh --verify-only` |
| kernel sweep | the running jobs only (results already written per file) | re-queue the files whose `out/<name>.json` is missing: `lanes.sh sweep --files '<same glob>' ...` |
| server start | the container and its load | re-run `run_stock.sh` / `run_patched.sh`; the weights are already verified, so it is 5–8 min, not a re-download |
| bench | the running rung; completed rungs in the same run dir have `.done` markers (after a node loss the new run dir re-runs the 3–5 min quick profile) | `bash h200/multi8/bench.sh --mode ... --resume` |
| nsys | the capture in flight (the `.nsys-rep` is written when the server exits) | `bash h200/multi8/nsys_step.sh --mode ... --concurrency 32` for just that rung |
| after a preemption, on a **new** node | everything on the old NVMe | the 533 GB download again (12–50 min) unless the provider gives a persistent volume — this is the strongest argument for keeping the mirror and for doing the A/B before the deep profiling |

If the provider supports a persistent disk, mount it at `M8_ROOT` and a preemption costs only the server start.

---

## 3. Timings and cost

Download (543 GB total; the rate is the real HF-to-node rate, not the NIC's headline):

| link | checkpoint | verify | total |
|---|---|---|---|
| 1.0 GB/s | 9 min | 3–5 min | 12–14 min |
| 600 MB/s | 15 min | 3–5 min | 18–20 min |
| 400 MB/s | 23 min | 3–5 min | 26–28 min |
| 200 MB/s | 45 min | 3–5 min | 48–50 min |

Other numbers: image pull 2–5 min (24 GB compressed); server start 5–8 min (533 GB from local NVMe + CUDA-graph
capture for bs ≤ 32); quick bench 3–5 min per mode; `--like-judge` bench 15–25 min per mode (60–80K-token contexts,
prefill-dominated); nsys 15–20 min for two rungs.

Cost, at the provider's on-demand **$5.40/GPU-h** (`h200/PROVIDER_NOTES.md`): **$43.20/h for 8 GPUs, ~$86 for the
2-hour plan**. Preemptible/spot H200 capacity is typically 40–60% cheaper ($2.2–3.8/GPU-h → **$36–60** for the two
hours), at the price of the download repeating after a preemption. The image and HF egress are free. Only stopping or
deleting the VM ends billing — `down` restores clocks/DCGM but does not stop the VM.

---

## 4. Gates and how to read the comparison

`compare.py` applies the rules from `serving/RULES.md` literally:

* **Answers must match stock's.** It reports the exact-text match rate and, for the first mismatches, the conversation,
  turn and character offset of the first divergence. `--min-match` defaults to `1.0`: the judge's tolerance is
  described as "as well as stock agrees with itself", and stock is deterministic on a fixed node, so treat anything
  below 1.0 as a risk until an `okc serve check` calibrates it.
* **Exactly 220 tokens.** `bench_client.py` sets `ignore_eos`, and compare flags any request whose
  `completion_tokens != 220` on either side.
* **TTFT ≤ 2× stock at each load**, on both p50 and p90. A rung whose TTFT ratio exceeds 2.00× fails the gate.
* **Per-user token rate ≥ stock's** (below 0.90× fails; 0.90–1.00× is a warning). This is the "at stock's
  interactivity" part of the metric: buying throughput by making each user slower does not count.
* **Throughput ratio** is reported per rung and as a median. That is the score, not a gate.

Noise, from the stock table in `serving/RECON_2026-10-27.md`: run-to-run spread is **4.6% at c=1** and **0.68% at
c=16**. Do not chase a 2% c=1 win on one rep; c=16/32 are where a 1–3% change is measurable. The default quick profile
uses 1 rep per rung — enough for a go/no-go, not enough to certify a 1% win; add `--reps 3` at c=16 when it matters.

What this does **not** prove: the judge's conversations are its own. The synthetic load reproduces their shape (long
code-like prefixes, ~8% new tokens per turn, 220-token answers, cache hit ~0.92) but not their exact prompts, so use
the ratios for the A/B and not as an absolute leaderboard prediction. The one scored `okc serve` run remains the only
calibration of the answer-match tolerance.

---

## 5. Script reference

### `setup.sh`

```
setup.sh                     # preflight + pull + download + verify (foreground)
setup.sh --background        # same, download detached as container okc_dl (returns after the pull)
setup.sh --check             # preflight only: 8× H200 SXM, driver ≥ 580, MIG off, docker/rsync/curl, free disk
setup.sh --pull-only         # image only
setup.sh --download-only     # no verification pass (verify before the server: run_* refuses unverified trees)
setup.sh --verify-only       # re-verify (cheap: unchanged files are not re-hashed)
setup.sh --status            # bytes on disk, verified markers, free space, downloader log
```

Env: `M8_ROOT` (default `/data/multi8`), `M8_IMAGE`, `M8_MIN_FREE_GB` (620), `M8_WORKERS` (8 streams),
`M8_HF_CKPT`/`M8_HF_DRAFT`, `M8_SKIP_HOST_CHECKS=1` (no GPU on this box), `HF_TOKEN` or `$M8_ROOT/hf_token`.

The downloader verifies every file against the Hub's oid (sha256 for LFS, git-blob sha1 for the small json/md), records
the result in `.m8_verify.jsonl` keyed by size+mtime, and checks that every shard the safetensors index references is
present. Exit codes: 0 ok, 1 verification failure, 2 HTTP/usage, 3 some download failed. `--dry-run` prints the plan and
downloads nothing (used by the offline test).

### `run_stock.sh` / `run_patched.sh`

```
run_stock.sh [--status|--logs|--stop|--restart|--dry-run] [--port N] [--timeout S]
run_patched.sh ... [--reinstall]        # --reinstall forces the editable install
```

Both start one server with the judge's 17 flags verbatim; only `--model-path` and
`--speculative-draft-model-path` point at the verified local copy (`M8_USE_HUB_IDS=1` passes the Hub ids instead).
Stock and patch live in **different containers** (`okc_srv_stock`, `okc_srv_patch`), so the stock image is never
contaminated by the editable install. Starting one stops the other's server: one node, one 8-GPU server.

Each run directory records `server-<mode>.argv`, `.env`, `server-<mode>.log`, `server-<mode>.pid` and
`launch-<mode>.json` (image digest, port, startup seconds, checkout commit, patch-diff hash, dirty-file count). A
`--dry-run` prints the exact `docker exec` command; the judge-flag list is generated in one place (`lib.sh`) and the
two modes' `.argv` files are byte-identical.

### `bench.sh`

```
bench.sh --mode stock|patch [--concurrency 1,4,16,32] [--reps N] [--turns N] [--convos-per-slot N]
         [--base-blocks N] [--block-lines N] [--turn-lines N] [--max-tokens 220] [--warmup N]
         [--resume] [--run-dir DIR] [--status] [--like-judge] [--dry-run]
```

Default profile: c=1/4/16/32, 1 rep, 6 turns, ~17K-token contexts, ~8% new tokens per turn. `--like-judge` selects the
judge's shape (3 reps at c≤16, 2 conversations per slot, 8 turns, ~60K-token contexts) and costs 15–25 min per mode.
Results: `$M8_ROOT/results/<stamp>_<mode>/bench/c<N>_rep<R>.jsonl` (one metadata line + one text line per request, then a
summary), `.done` markers for `--resume`, and `summaries.jsonl`. `--like-judge` writes to a separate `bench-judge/`
directory so the two profiles never overwrite each other's files or `.done` markers.

The client sends greedy (`temperature 0`), seeded prompts, `ignore_eos` with `max_new_tokens 220`, streams, and records
TTFT (first non-empty chunk), end-to-end latency, prompt/cached tokens and `spec_accept_length` from `meta_info`.

### `compare.py`

```
compare.py --stock DIR --patch DIR [--out FILE] [--min-match 1.0] [--ttft-gate 2.0] [--user-gate 0.90]
           [--print-divergences N] [--json] [--lenient]
```

`DIR` is a run dir (containing `bench/`) or a bench dir. Exit 0 only when every gate passes. Writes
`comparison.json` (default: in the patch bench dir) with every rung, every divergence and the gate list.

### `nsys_step.sh` / `nsys_attr.py`

```
nsys_step.sh --mode stock|patch [--concurrency 16,32] [--max-tokens 24] [--steps 6]
             [--no-torch-profile] [--run-dir DIR] [--analyze-only] [--dry-run]
```

Per rung it starts the server under `nsys profile -t cuda,nvtx,osrt --cuda-graph-trace=node
--capture-range=cudaProfilerApi --capture-range-end=stop`, opens the capture with
`POST /start_profile {"activities":["CUDA_PROFILER"]}` (which calls `cudaProfilerStart()` on rank 0), runs a short
workload, stops it, then runs a second window with the **torch profiler** (`activities ["CPU","GPU"]`, `num_steps=N`).
The nsys report gives the kernel timeline, GPU idle per device and the `scheduler.*` NVTX shares; the torch traces give
the only reliable **verify vs draft** split, because the spans are `step[VERIFY bs=…]` and `step[DRAFT bs=…]`
(`srv/utils/profile_utils.py:build_step_span_name`), and the drafter and the target run the same kernel families.

`nsys_attr.py --dir DIR` reduces a session into `attribution.json` and prints, per rung: GPU idle (median over the 8
devices), kernel-time buckets (moe / attention / norm / gemm / sampling / memcpy / unclassified), scheduler stage
shares and the torch span split with its kernel-coverage. The buckets are a **name heuristic** — the top-kernel table
is there so you can refine them (`--buckets file.json`); the torch split is the authoritative one.

If the image has no `nsys`, the host's install (e.g. `/usr/local/cuda-13.4/bin/nsys`) is mounted read-only at
`/opt/m8-nsys` and used from there; `M8_NSYS_BIN` overrides the path. nsys needs CUPTI but not GPU performance
counters, so `RmProfilingAdminOnly=1` is fine.

### `sync.sh`

```
sync.sh start --dest user@host:/path [--interval 300]     # on the node (push)
sync.sh once  --dest /local/mirror                         # one cycle, local dir also works
sync.sh status | stop
sync.sh pull HOST [--interval 300] [--local-dest DIR]      # on the laptop (pull)
```

Mirrors `M8_RESULTS` (every run dir), `M8_LOGS` and the state markers. `--all` also copies `*.nsys-rep` and
`torchprof/` (hundreds of MB); by default they are skipped and can be pulled once explicitly. No `--delete`: a mirror
never deletes because the node lost a file.

### `lanes.sh` (the 8-GPU queue)

```
lanes.sh up [HOST] [--gpus 8]        # default 8; N=1 is the old single-lock behaviour
lanes.sh status | jobs | down
lanes.sh queue [HOST] --gpu any|3|0-3|all [--timeout 20m] [--label L] -- CMD...
lanes.sh sweep [HOST] --files 'GLOB' --template 'CMD with {}' [--gpu any] [--max N]
lanes.sh wait-all [HOST] [--timeout 3600] [--interval 30]
```

Semantics are `h200/remote_dev.sh`'s (RUNBOOK §10/§10a): one worker, one FIFO, one exclusive flock per lane, jobs
inherit the lock until they exit, `--gpu any` skips lanes pinned by earlier queued jobs, `all`/`0-3` block the queue
behind them (head-of-line) so a whole-node server is never starved. `--cpu` jobs take no lane. `down` stops the worker
and `okc_dev` and restores clocks/DCGM — **keep the lanes up but idle during the serving A/B**, because the judge runs
at the 1980 MHz clock lock that `up` applies.

---

## 6. Troubleshooting

| symptom | cause / fix |
|---|---|
| `docker: permission denied` | `up` uses `sudo -n docker` when the user is not in the docker group; check `sudo -n true` |
| download exits 2 with HTTP 401/403 | rate limit or a bad token: unset `HF_TOKEN` (public repos) or replace `$M8_ROOT/hf_token` |
| download exit 3 | transient; re-run the same command — completed files are skipped, partial shards resume |
| `run_*`: "checkpoint not verified yet" | `setup.sh --verify-only` (or `--skip-verify` was used) |
| `run_*`: "port already in use" | a server survived a crash: `run_stock.sh --stop` / `run_patched.sh --stop`, or `ss -ltnp \| grep 3000` |
| `run_*`: "the server died at startup" | read `$M8_ROOT/results/<stamp>_<mode>/server-<mode>.log`; 8 GPUs are required (`--tp-size 8`), and the weights must be the verified copy |
| patched run warns "imports sglang from …" | the editable install did not take: `run_patched.sh --reinstall`; it must print `…/serving/sglang/python/sglang` |
| bench: `errors > 0` | look at the `.jsonl` `err` field; usually OOM (a second server still holds the GPUs) or the context exceeds 131072 |
| compare: match below 1.0 | numerical difference in a kernel; the first divergence and its char offset say whether it is a rounding difference (same prefix, different token) or a structural bug |
| nsys: no report | the server must exit for the report to be written; `m8_server_stop` sends SIGTERM and waits 240 s, then SIGKILL (which can truncate the report) |
| `attribution.json` has no torch spans | the torch window was skipped (`--no-torch-profile`), the trace export is slow, or `/start_profile` was refused because profiling was already on |

---

## 7. What was tested, and what needs the node

Tested locally (no H200, no GPU beyond trivial checks, nothing downloaded beyond a 12 MB public test repo):

* the multi-GPU queue: `bash h200/multi8/test_lanes.sh` — 27 assertions across 7 cases (N=1 unchanged, 8 lanes, pinned
  lanes, whole-node head-of-line, multi-GPU specs, `jobs`/`status` formats, `run` vs `queue`), with a fake `docker` and
  a fake GPU count. All pass.
* the downloader on `hf-internal-testing/tiny-random-gpt2` (~0.5 MB selected): plan/fetch/verify, a second run that
  skips everything, a truncated file that fails verification (exit 1), repair, a bad repo (exit 2), `--dry-run`.
* the client and comparison against two local mock `/generate` servers: identical answers → all gates pass; a single
  flipped token → 0% match, the right divergence at char 39, exit 1; `--resume` skips a finished rung.
* the layer-1 dry runs: `setup.sh --dry-run`, `run_stock.sh --dry-run`, `run_patched.sh --dry-run` (the two `.argv`
  files are identical), `nsys_step.sh --dry-run` (the full nsys command line), `bench.sh --dry-run`, `sync.sh` push to a
  local mirror and a 2-second loop.
* `nsys_attr.py --selftest`: synthetic nsys CSVs + a synthetic chrome trace; bucket shares, GPU idle, NVTX totals and
  the `step[VERIFY]` correlation mapping.

Needs the 8×H200 node (cannot be tested elsewhere): the image, the real checkpoint, the servers, real throughput, and
the nsys/torch traces. The first run on a node should be `setup.sh --check` — it refuses H200 NVL, MIG, a driver below
580, or a disk that cannot hold 543 GB.
