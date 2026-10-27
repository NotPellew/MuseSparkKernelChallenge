# H200 rental runbook (the next session: 60 or 120 minutes, whenever there is time)

The plan with times, commands and decision rules: **`h200/PLAN_NEXT.md`** (plan `next`, refreshed 2026-10-24 ~16:30
UTC for the round-4 board files listed in `h200/BOARD.json`). `PLAN_SATURDAY.md` / `PLAN_SUNDAY_DRAFT.md` are
superseded (their failure tables still apply). This file is the reference for the tool itself.

One command runs a session: `bash h200/go.sh 58 --reserve 3 --day next` (58 = minutes of rental left when you start
it, 3 = minutes kept at the end for the tarball; `--day next` is also the default when `--day` is omitted, `--day
none` = the old 60/120 phase scheduler). It runs unattended in the day's order (`h200/order_<day>.txt`),
saves every result as soon as it exists, stops itself before the deadline, and leaves one tarball to download.
Never run `okc check` / `okc submit` on the rental (the rental is measurement only; `okc` is not even installed there).

## 1. The machine

Booked: **Nebius** VM `gpu-h200-sxm`, preset 1 GPU / 16 vCPU / 200 GiB **RAM**, boot image family
`ubuntu24.04-cuda13.0` (driver 580.x, CUDA 13.0, Docker + NVIDIA Container Toolkit). The Create-VM form, step by step,
is in `h200/PROVIDER_NOTES.md`: **boot disk >= 250 GiB network SSD** (the preset's 200 GB is RAM), public IP, user name
**`okc`** with the key from `bash h200/ssh_setup.sh` (Nebius logs in as that cloud-init user, with passwordless sudo,
and refuses `root`). Alternatives and per-provider gotchas: `h200/PROVIDER_NOTES.md`.

Must hold (checked in step 3, `go.sh` refuses anything else unless `--force`):
- `nvidia-smi` says `NVIDIA H200` (not `H200 NVL`), 1 GPU, MIG off, driver >= 580 (the judge runs 580.159.03);
- `docker info` or `sudo -n docker info` works (the `okc` user has passwordless sudo; the scripts use `sudo -n`);
- >= 100 GB free on the Docker root (150 recommended; the judge image is ~24 GB compressed, ~60 GB unpacked);
- `rsync` on the VM (Ubuntu images have it);
- counters: `grep RmProfilingAdminOnly /proc/driver/nvidia/params` = 1 is fine (we run ncu as root in a
  `--cap-add SYS_ADMIN` container). Avoid Confidential-Computing SKUs (counters disabled).

**Billing ends only when the VM is stopped (or deleted) in the Nebius console / CLI. Powering off from inside
(`poweroff`, `shutdown`) does NOT end billing.** A stopped VM keeps its boot disk (~$0.58/day): the judge image, the
compile caches (`h200/results/.cache`) and the first session's results are still there for a second one, if Nebius
has capacity to restart it. Delete the VM after the last session.

## 2. Before the clock starts (at home, ~3 min)

```bash
cd ~/Documents/Repos/MuseSparkKernelChallenge
bash h200/ssh_setup.sh                                               # once: ~/.ssh/okc_h200 + its public key
bash h200/prep_rental.sh --day next --minutes 60 --reserve 3         # exit 1 if preflight fails (120: --minutes 120)
# create the VM (PROVIDER_NOTES.md: >= 250 GiB disk, user okc, that public key); once it is "Running":
bash h200/ssh_setup.sh --host <public-ip>                            # ~/.ssh/config alias okc-h200 + login test
```

`prep_rental.sh` (local only, read-only towards okc): runs `okc status <job> --json` for the five board files' scored
runs (`NEXT_JOBS`; their profiles land in the track's `profiles/` folders and go up with the rsync; the old round-2/3
jobs only with `--day saturday|sunday`), refreshes prefill's `check_state.json`, prints the BOARD.json pins (sha256 OK,
source changed?, which profile) and the round-5 drop zones, runs `preflight.sh` (syntax, manifests, BOARD pins, frozen
calibration copies, replica statistics vs every okc JSON, the next plan at 46 / 106 min) and prints the plan.
**Board refresh (2026-10-24):** a board file changes -> pin it byte-identically under `candidates/<track>/`, edit
`BOARD.json` (path, sha256, profile globs), run preflight; nothing else changes (entry names are `<track>.nx.*.board`).
The paragraphs below describe the superseded round-3 Saturday state. Round-3 checks it also shows
(attention 916f5b4e, MoE 22f682fd, decode R3-2 61dea5d6 were queued at 07:45 UTC) change decision rules, not the
plan; `--no-fetch` skips the okc status calls. The two
optional manual builds of the earlier plan (attention `_build_f2.sh`, decode f3) are not needed: r2d 1.556x and r2e
1.476x both came back below the files they would have challenged.

Round 3 (2026-10-24 ~08:00 UTC): the round-3 drop zones (`candidates/<track>/round3/`, `candidates/bf16_r3/round3/`)
and the runnable research tests are in the manifests and `order_saturday.txt` (PLAN_SATURDAY.md section 1 has the
order and the minutes). New scripts: `candidates/prefill_layer/tools/quack_w4_probe.py` (prefill H1 probe, runs only
where quack is installed, i.e. in the judge image) and `candidates/bf16_proj/tools/t5_fit.py` (fits the bf16 T5
bandwidth lines). The MoE r6/r7 hybrids with the K3 PDL bug are in `candidates/moe_w4a16/buggy_k3pdl/`;
`moe.lab.sat_selftest_diag` (tail item) still bisects the old hybrid (`DIAG` lines; by hand on the rental:
`bash h200/gpu.sh sudo -n docker exec okc_h200_<stamp> python3 h200/candidates/moe_w4a16/lab/selftest_diag.py
--cand h200/candidates/moe_w4a16/buggy_k3pdl/10_hyb_r6_c6big.py --out /tmp/diag`). The decode submit file as checked
(3b1b9218) is pinned byte-identical as `candidates/decode_layer/22_cand_f1b_bf16nw.py`. Start commands are unchanged.

## 3. Start (first 3 minutes of the rental)

All of it in one command from your machine (VM checks, pull, rsync, go.sh detached on the VM, then the mirror):

```bash
bash h200/rental_start.sh okc-h200 --day next --minutes 60              # or --minutes 120; --dry-run prints the commands
```

`--minutes` = minutes from now until you will stop the VM. The VM checks run first and the pull starts only if all
hard checks pass (H200 SXM unless `--force`, passwordless sudo, docker, rsync, >= 100 GB free); a FATAL line ends the
script. `--prep` runs `prep_rental.sh` after the pull has started (better: run it before the VM exists). go.sh gets
`--privileged --stop-agents` (opt out: `--no-privileged`, `--no-stop-agents`). The same steps by hand (what the
orchestrator runs over SSH):

```bash
H=okc-h200                             # ~/.ssh/config alias (ssh_setup.sh); or H=okc@<ip> plus -i ~/.ssh/okc_h200
# 1. VM checks + start the 24 GB image pull FIRST (it is the long pole; go.sh later waits for this pull)
ssh $H 'nvidia-smi --query-gpu=name,driver_version,mig.mode.current,memory.total --format=csv,noheader;
        df -h /var/lib/docker / | tail -2; grep RmProfilingAdminOnly /proc/driver/nvidia/params; sudo -n true && echo sudo-ok;
        D=docker; docker info >/dev/null 2>&1 || D="sudo -n docker"; $D info >/dev/null && echo "docker-ok ($D)";
        systemctl list-units --type=service --state=running --no-legend | grep -iE "dcgm|observ|monitor|nebius";
        setsid nohup $D pull lmsysorg/sglang:dev-muse-spark-open > ~/okc_pull.log 2>&1 < /dev/null &'
# 2. the repo (~20 MB; no venvs, no local results; --delete drops files removed locally, never the VM's results)
rsync -az --delete --exclude .venv --exclude .venv-judge --exclude __pycache__ --exclude 'h200/results/*' \
    ~/Documents/Repos/MuseSparkKernelChallenge/ $H:MuseSparkKernelChallenge/
# 3. the day's run (detaches; Ctrl-C only stops watching)
#    58 = minutes left until you stop the VM (60 planned, ~2 used so far); `timeout 25` only ends the log tail
ssh $H 'cd ~/MuseSparkKernelChallenge && timeout 25 bash h200/go.sh 58 --reserve 3 --day next --privileged --stop-agents'
# 4. second local terminal: mirror results every 60 s (insurance if the VM vanishes)
bash h200/pull_loop.sh $H
```

`docker login` is optional (Docker Hub's anonymous limit is per IP; one pull of one image is fine): `sudo docker login`
on the VM (the `okc` user is not in the docker group; go.sh uses `sudo -n docker`).

`go.sh` detaches itself (nohup + setsid) and tails its log: Ctrl-C or an SSH drop stops only the watching.
Reconnect and watch with `ssh $H tail -f MuseSparkKernelChallenge/h200/results/<stamp>/progress.log`.

## 4. What go.sh does

`go.sh N` sets a hard deadline at N - reserve minutes after its start (reserve default 8, 12 for N >= 90; pass
`--reserve 3` when `pull_loop.sh` is running, the tarball takes seconds). No experiment starts unless its estimate
fits before the deadline, and a running one is killed at the deadline + 30 s (it keeps what it measured).

1. **Host** (`setup.sh --host`, ~30 s): GPU name / SMs / clocks / driver / ECC / MIG, `nvidia-smi -lgc 1980,1980`
   (the judge's SM clock), RmProfilingAdminOnly, DCGM profiling pause, processes with libdcgm loaded
   (`dcgm_users.txt`; `--stop-agents` stops their units -> `stopped_agents.txt`), ncu / nsys / nvcc presence; starts
   `docker pull` in the background unless one is already running (step 3 started it).
2. **Pull wait**: logs progress every 20 s; falls back to bare mode if less than 20 min of budget would remain.
3. **Container** (`docker run --gpus all --cap-add SYS_ADMIN --ipc=host`, or `--privileged`; repo mounted at the
   same path; compile caches on the host in `h200/results/.cache`: Triton, torch extensions, `TMPDIR` (the
   candidates' load_inline build dirs, 40-80 s per MoE / decode build) and new `~/.cache` files (copied out at the end,
   back in at the next start); host Nsight installs mounted, `OKC_NCU` / `OKC_NSYS` exported): `setup.sh --container`
   (library versions vs the judge's, nsys smoke, ncu smoke before any timing, background apt install of a missing
   ncu / nsys), then `run_all.py`.
4. **run_all with `--day D`** (= `--plan-name D --order h200/order_D.txt`): P0 env probes in full (stats self-test,
   GPU microbenchmarks vs the judge: replay overhead 4.06 us, 512 MB flush 126 us, copy 4.33 TB/s, SM clock under
   load; Triton smoke), then every experiment the order file lists in file order (an item that does not fit is
   skipped and the next one tried), then anything selected but unlisted in the normal phase order. Without `--day`
   go.sh uses `next`; `--day none`: the phase scheduler (P1 calibration up to half the time, then P2 / P3 shares,
   sweep, extras, P4) over the entries tagged for plan `60` / `120` (= the next-session entries since the refresh).
5. **collect.sh**: `results/okc_h200_<stamp>.tar.gz`, prints the scp command.

The planner shows exactly what will run: `bash h200/go.sh 49 --reserve 3 --day next --dry-run` (49 = 58 minus ~9 min
of pull + setup = a 46-minute run_all budget; `go.sh 109 ...` for the 120-minute rental; `prep_rental.sh` does this
for you).

## 5. Watch, steer, stop

```bash
R=~/MuseSparkKernelChallenge/h200/results/$(ls -t ~/MuseSparkKernelChallenge/h200/results | grep ^20 | head -1)
tail -f $R/progress.log          # one line per experiment start / end, with its key metrics
cat $R/progress.md               # table of everything so far;  cat $R/STATUS.json  (current, time left)
less $R/logs/<experiment>.log    # full output of one experiment;  $R/exp/<experiment>/ = its files (replica.json ...)
bash h200/stop.sh                # stop after the current experiment (graceful)
bash h200/stop.sh --now          # kill the current one too (recorded "interrupted", reruns on resume)
bash h200/go.sh 40 --resume --day next                  # continue the same run: finished experiments are skipped
bash h200/go.sh 40 --resume --day next -- --skip 'moe.nx.lab.*'           # ... without some (run_all filters)
bash h200/go.sh 40 --resume --day next -- --only 'bf16.*,moe.*'
```

`--only` / `--skip` take comma-separated names, fnmatch patterns or track names. `--retry-failed` re-runs failed /
timed-out ones. Skipped ones (missing capability, no budget) are retried automatically on resume.

Ad-hoc work while the batch runs: `bash h200/gpu.sh docker exec okc_h200_<stamp> python3 h200/judge_replica.py ...`
waits for the current experiment and holds the GPU lock, so the batch and you never time each other's kernels.
After the batch: `docker run --rm -it --gpus all --cap-add SYS_ADMIN --ipc=host -v $PWD:$PWD -w $PWD
lmsysorg/sglang:dev-muse-spark-open bash`, then for example:

```bash
python3 h200/judge_replica.py submission.py --problem bf16 --compare profiles/submission.4b1fbcd40e464cb7.json
python3 h200/judge_replica.py h200/candidates/bf16_proj/20_r2g2.py --vs h200/candidates/bf16_proj/10_r2g.py --no-tests
bash h200/ncu.sh --cand submission.py --problem bf16 --index 0 --out /tmp/ncu --name qkv1   # index = scored shape
bash h200/nsys.sh --cand submission.py --problem bf16 --index 0 --out /tmp/nsys --name qkv1
python3 h200/profile_one.py submission.py --index 0 --list   # kernel names of one replay (pick an ncu --kernel regex)
```

## 6. Download, stop the VM, report

`go.sh` ends with `collect.sh`; `pull_loop.sh` already has the same files in `h200/results/rental_mirror/`. Then:

```bash
scp okc-h200:MuseSparkKernelChallenge/h200/results/okc_h200_<stamp>.tar.gz h200/results/
#   -> STOP THE VM NOW in the Nebius console (Compute -> Virtual machines -> ... -> Stop), not from inside
python3 h200/analyze.py h200/results/okc_h200_<stamp>.tar.gz      # -> h200/results/rental/<stamp>/REPORT.md
```

The report: environment vs judge, P0 microbenchmarks vs judge, P1 calibration (rental vs judge per track, worst
shapes), tournaments (rankings, duels, what beat the submitted file), paired `--vs` duels and probe verdicts, nearby
robustness, ncu / nsys summaries (time, DRAM TB/s, SM %, occupancy, registers, SASS size, no_instruction stalls, top
stalls), failures, actual vs estimated time per experiment. `.ncu-rep` / `.nsys-rep` files open in the GUIs.

## 7. Fallbacks (automatic unless noted)

| problem | what happens / what to do |
|---|---|
| **image pull slow** | go.sh waits (log every 20 s, `~/okc_pull.log` shows layers); the order file puts the most valuable items first, so a late start cuts from the bottom. Below 20 min of budget it falls back to bare mode. If the pull is still far off at T+15, `stop.sh`, wait for the pull, then `go.sh <minutes left> --resume --day next` |
| **pull failed** (Docker Hub 429 / auth) | `docker login` (Yannic's Docker Hub account), re-run the pull, `go.sh N --resume --day D` |
| **no docker** | mode `bare`: `bare_env.sh` pip-installs torch 2.14.1 cu130 + Triton 3.8 (2-3 min). No SGLang baselines (the replica uses the judge's SGLang times from the okc profiles, "standin"); candidates needing FA3 / sgl_kernel fall back or fail. Only bf16 and Triton-only work is meaningful |
| **ncu blocked** (ERR_NVGPUCTRPERM) | ncu experiments are recorded "skipped (needs ncu)", nsys still runs. `rental_start.sh` already passes `--privileged`; if go.sh was started without it: `bash h200/stop.sh --now; bash h200/go.sh N --resume --day D --privileged` (builds stay warm: TMPDIR / caches are on the host) |
| ncu "driver resource was unavailable" | DCGM profiling holds the counters (ncu_status.json `blocked_dcgm`): setup.sh pauses a standalone hostengine and, with `--stop-agents`, stops every unit whose process has libdcgm loaded (`dcgm_users.txt`). Still blocked: `systemctl list-units --type=service --state=running \| grep -iE 'dcgm\|observ\|monitor'`, `sudo systemctl stop <unit>`, resume |
| ncu / nsys missing in the image | installed in the background from NVIDIA's apt repo (CUDA 13.0 build first; nsys on its own when only nsys is missing); `env.ncu_smoke` / `env.nsys_smoke` (listed before the first ncu / nsys item) wait for it |
| clocks cannot be locked | recorded in env.json; P0 measures the SM clock under load (H200 SXM boosts to 1980 MHz anyway) |
| **an experiment crashes / times out** | it is recorded failed / timeout with its log tail; the runner continues with the next item. A CUDA fault (illegal address, Xid) triggers a GPU health check; if the GPU is broken the remaining GPU items are skipped: collect, then a new VM and `--resume` |
| a test fails inside a tournament / duel | recorded per file (`tests` column, exit 1); that candidate is out, the decision rule says what follows (PLAN_SATURDAY.md section 3) |
| SSH drops | nothing stops; reconnect and `tail -f .../progress.log` |
| VM vanishes | everything finished is on disk as it finishes (results.jsonl fsynced per line) and in `pull_loop.sh`'s mirror |

## 8. Files (h200/)

| file | what |
|---|---|
| `go.sh` | the one command (detach, setup, mode choice, docker run, deadline, collect); `--day`, `--dry-run`, `--force`, `--resume` |
| `remote_dev.sh` | interactive dev session (§10): `up` / `sync` / `run` / `queue` / `jobs` / `wait` / `log` / `cancel` / `fetch` / `down` / `status`; exclusive + shared + cpu lanes |
| `prep_rental.sh` | local pre-rsync step: read-only okc status of the board runs, BOARD pins + drop zones, preflight, plan |
| `rental_start.sh` | local one-command start: VM checks (hard stops before the pull), image pull, optional prep, rsync, go.sh on the VM, results mirror |
| `ssh_setup.sh` | local: SSH key `~/.ssh/okc_h200` + its public key for the VM form; `--host IP` writes the `okc-h200` alias and tests the login |
| `peek.py` | per-shape view of one experiment / `--list` of all results (rental, container or the local mirror) |
| `order_next.txt` | THE run order of the next session with `@cut` marks at 46 / 53 / 106 min (run_all `--order`) |
| `PLAN_NEXT.md` | the next session's plan: start, board files, dry-run totals, sequence, top 10, decision rules, obsolete items |
| `BOARD.json` | the five board files (pinned path, sha256, okc profile globs): every `*.nx.*.board` entry follows it |
| `experiments/next_session.py` | the plan-`next` manifest (39 entries; reads BOARD.json, the round-5 drop zones) |
| `order_saturday.txt`, `order_sunday.txt`, `PLAN_SATURDAY.md`, `PLAN_SUNDAY_DRAFT.md` | SUPERSEDED day plans (still runnable with `--day saturday|sunday`) |
| `setup.sh` / `env_probe.py` | idempotent probes + clock lock + image pull + ncu smoke/install -> `results/<stamp>/env.json` |
| `judge_replica.py` / `replica_core.py` | judge-faithful tests + timing for any problem and any file (see --help) |
| `selftest_stats.py` | proves the replica's statistics reproduce every okc JSON in the repo |
| `run_all.py` | checkpointed runner (order file or phases, budget, resume, timeouts, tournaments, live progress) |
| `experiments/*.py` | manifests (`experiments/README.md`): `next_session.py` = the next session; the per-track round-2/3 files are Saturday/Sunday only; old track files are empty stubs |
| `candidates/<track folder>/` | pinned candidate files per track (`candidates/README.md`) |
| `calib/` + `freeze_calib.py` | frozen copies of the files the judge timed, for P1 calibration |
| `ncu.sh`, `nsys.sh`, `profile_one.py`, `ncu_summary.py`, `sass_sizes.py` | profiling of one file x one shape + CSV summaries |
| `probe_gpu.py`, `smoke_triton.py` | P0 microbenchmarks / smoke |
| `collect.sh`, `analyze.py`, `pull_loop.sh`, `stop.sh`, `gpu.sh`, `inside.sh`, `bare_env.sh`, `preflight.sh` | tarball, report, mirror, stop, ad-hoc GPU lock, container entry, no-docker fallback, local pre-check |

## 9. How faithful is the replica?

Verified against the judge's own data: for all okc profile JSONs in the repo, feeding the judge's raw repetitions
into the replica's statistics reproduces okc's per-shape paired ratio, shape time and problem speedup to 1e-7
(`selftest_stats.py`). Timing mirrors the judge: one CUDA graph per shape replayed on fresh inputs copied into its
static buffers; before every timed replay a ~300 us spin "gate" and a 512 MB L2-flush read; event timing; overhead =
2 x one - two tiny-kernel graphs (judge ~4.06 us); repetitions = the judge's (60; MoE 100; decode 20, 60 for
decode-1; prefill 6); swapped order per pair; same CI floor (+-1.5%) in `speedup_ci`. Paired `--vs` duels also report
`speedup_ci_raw` (the same bootstrap without the floor; `ci_raw_lo` in progress.log): the duel rules read that one,
since the floored CI can only confirm gains of >= ~1.5%. Not mirrored: the judge's secret weight / input
seeds, decode / prefill router-load targets (we use the default router and compute case_fields per input like the
judge, cached in `results/fields_cache`), the judge (probably) running ours and SGLang in separate processes, the
exact flush buffer size. P1 calibration measures what these leave over.

## 10. Interactive development session (remote_dev.sh)

For a dev session instead of a batch: one long-lived container `okc_dev` from the judge image, driven from this
machine. `h200/remote_dev.sh` = `up` / `sync` / `run` / `queue` / `jobs` / `wait` / `log` / `cancel` / `fetch` /
`down` / `status`; HOST defaults to `okc-h200` (the `h200/ssh_setup.sh` alias). `--dry-run` prints the ssh / rsync /
docker commands instead of running them, and `bash h200/remote_dev.sh <command> --help` prints that command's usage.

```bash
bash h200/remote_dev.sh up okc-h200                       # checks, clock lock 1980 MHz, DCGM stop, rsync, okc_dev + worker
bash h200/remote_dev.sh sync okc-h200 problems/moe_w4a16  # only those paths (no PATH: the whole repo, with --delete)
bash h200/remote_dev.sh run okc-h200 -- python3 h200/judge_replica.py dev/r11/x.py --problem moe --shapes 0,3
bash h200/remote_dev.sh run okc-h200 --timeout 20m -- python3 h200/profile_one.py dev/r11/x.py --problem moe --index 0
bash h200/remote_dev.sh run okc-h200 -- ncu --version     # any command: docker exec, cwd = the repo, go.sh's env
bash h200/remote_dev.sh fetch okc-h200 h200/results/dev/replica.json   # -> h200/results/dev_<date>/replica.json
bash h200/remote_dev.sh status okc-h200                   # container, GPU, clock lock, lane + lock holder, worker, queue
bash h200/remote_dev.sh down okc-h200                     # stop worker + okc_dev, clocks -rgc, DCGM agents back
```

- Runs are serialised by a flock on the VM (`~/okc_dev/run.lock`): a second `run` prints one line about the holder and
  waits (`OKC_DEV_LOCK_WAIT=S` gives up instead). `status` shows the lane, the holder and the last run.
- **Three lanes.** Exclusive (`flock -x`, the default) is for anything timed: `judge_replica.py`, `ncu`, `nsys`,
  tournaments. Shared (`--shared`, `flock -s`) is for correctness-only work that may share the GPU: compute-sanitizer,
  every-rep-checked replays. Any number of shared jobs can run together in principle, but the queue starts at most 2,
  and an exclusive job never overlaps a shared one. Cpu (`--cpu`) takes **no** GPU lock: builds only (nvcc /
  `load_inline` / cache warm-up), never kernels that are timed. It exists to pre-build extension caches while the GPU
  runs something else.
- Caches are go.sh's: `h200/results/.cache` (Triton, torch extensions, TMPDIR) mounted at `/okc_cache`, plus the host
  nsight mounts; a killed build's stale lock files are cleared at the start of the next *exclusive* run (as `inside.sh`
  does) — never for a shared or cpu run, where another build may be in flight.
- `run` returns the command's exit code (`124` = `--timeout` fired); stdin is not forwarded — for a shell use
  `ssh okc-h200 docker exec -it okc_dev bash`. `--env K=V` adds env for one run.
- `ncu` needs `--privileged` (the default) and the DCGM agents stopped; `up` does both, the way `setup.sh` does.
- `down` does not stop the VM: only the Nebius console/CLI ends billing.

### 10a. The FIFO queue (the GPU must not idle between jobs)

`queue` returns at once with a job id; a detached VM-side worker runs the jobs in id order inside `okc_dev`, under the
same run lock as `run`. The point: an agent queues the next two or three commands, then reads the previous result.

```bash
ID=$(bash h200/remote_dev.sh queue okc-h200 --label moe-r20 -- python3 h200/judge_replica.py dev/r20/x.py --problem moe)
      # -> 0007-moe-r20 on stdout; one "queued ... position 2 of 3 queued" line on stderr
bash h200/remote_dev.sh queue okc-h200 --shared --label sanitize -- compute-sanitizer --tool memcheck python3 dev/r20/san.py
bash h200/remote_dev.sh queue okc-h200 --cpu --label prebuild -- python3 dev/r20/build_only.py   # no GPU lock
bash h200/remote_dev.sh jobs okc-h200            # id, state, lane, duration, position, exit code, label
bash h200/remote_dev.sh wait okc-h200 "$ID" --timeout 900   # blocks, prints the log tail, exits with the job's code
bash h200/remote_dev.sh log okc-h200 "$ID" --tail 40        # --tail 0: the whole log
bash h200/remote_dev.sh cancel okc-h200 0007     # queued only; --force kills a running one
```

- **State** lives on the VM under `~/okc_dev/jobs/`: one directory per job (`state` = `queued` / `running` / `done` /
  `failed` / `cancelled`, `rc`, `started`, `ended`, `log` = stdout + stderr, `cmd`, `env`, `lane`, `timeout`,
  `label`), plus `seq` (the id counter), `worker.sh`, `worker.pid`, `worker.log`. Ids are monotonic (`0007-moe-r20`),
  and `wait` / `log` / `cancel` take the full id or a unique prefix (`0007`).
- **Ordering, precisely.** The worker takes the queue head in id order. A `--cpu` job starts immediately, next to
  whatever runs (up to 3 at once) and is *not* ordered against GPU jobs. A GPU job starts only when the run lock can be
  taken in its mode; after starting a `--shared` job it also starts the next queued job when that one is `--shared`
  too (never a third, never an exclusive one), then waits for both. Everything else is strict FIFO: an exclusive job
  starts only when the GPU is idle, so a shared pair is never split, and no shared job starts while an exclusive one
  runs. The worker checks every 0.5 s.
- `run` is **not** in the FIFO: it waits for the lock directly (simple and robust). It waits for whatever holds the
  lock, but since it is not queued it can win a free lock ahead of a job that is also waiting. For strict order use
  `queue`; `run` is for the interactive case where you are already watching the output.
- The worker survives ssh disconnects (`setsid` + `nohup`). A job that crashes, is killed or times out (97/124) never
  stops the loop: the worker records it and continues with the next one. `down` stops the worker; jobs still queued
  then stay queued (they run after the next `up`) — `cancel ID` drops them. If a worker is lost mid-job, the next one
  adopts or closes out that job and continues (an orphan that still runs keeps the lock, so nothing overlaps it).
- A `--cpu` job must not launch kernels that are timed. It is meant for `load_inline` / nvcc builds while the GPU
  runs a timing job, so the next real run finds the extension cache warm.


> **Lesson 2026-10-27 (rental #2):** do not pair compute-sanitizer jobs in the `--shared` lane: one sanitizer + torch allocator can take ~135–150 GB of the 140 GB, so the partner OOMs. Run sanitizers exclusive; use `--shared` only for light correctness jobs.
