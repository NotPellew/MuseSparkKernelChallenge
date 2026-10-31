#!/usr/bin/env bash
# Interactive development session on the rented H200: one long-lived container (okc_dev) from the judge image, driven
# from here. Agents edit locally, then sync -> run (compile / test / time / profile inside the judge image) -> fetch;
# no go.sh batch in between, and never `okc`. GPU work is serialised by a flock on the VM, so several agents can share
# the GPU without timing each other's kernels: exclusive (timing / ncu / nsys, the default), shared (correctness-only,
# up to 2 together) and --cpu (builds, no lock at all). `queue` puts a command in a FIFO that a detached VM-side worker
# drains, so the GPU stays busy while an agent reads the last result.
#
# Multi-GPU node (h200/multi8): `up --gpus 8` turns the same queue into N lanes, one flock per GPU
# (~/okc_dev/run-gpu<i>.lock) with CUDA_VISIBLE_DEVICES=<i> per job, so N jobs run at once on N GPUs. A job asks for
# `--gpu any` (default), `--gpu 3` (that lane), `--gpu 0-3` or `--gpu all` (whole node). N = 1 (the default) is the
# single-GPU behaviour of RUNBOOK §10a, unchanged: one lock, no CUDA_VISIBLE_DEVICES.
#
# usage: bash h200/remote_dev.sh <command> [HOST] [...]      HOST defaults to okc-h200 (the h200/ssh_setup.sh alias)
#   up       [HOST] [--no-privileged] [--force]         checks, clock lock, DCGM stop, rsync, start/reuse okc_dev, clock gate, worker
#   sync     [HOST] [PATH...]                           fast rsync of repo-relative paths, or the whole repo
#   run      [HOST] [--timeout S] [--shared|--cpu] [--env K=V] -- CMD...  docker exec now, under the GPU run lock
#   queue    [HOST] [--timeout S] [--shared|--cpu] [--env K=V] [--label L] -- CMD...  FIFO job, prints its id
#   jobs     [HOST] [--all]                             the job queue: state, lane, duration, position
#   wait     [HOST] ID [--timeout S]                    block for a job, print its log tail, exit with its code
#   log      [HOST] ID [--tail N]                       a job's log (--tail 0: everything)
#   cancel   [HOST] ID [--force]                        drop a queued job (--force: kill a running one)
#   fetch    [HOST] RELPATH [DEST]                      rsync results back (default h200/results/dev_<date>/)
#   down     [HOST] [--force]                           stop worker + okc_dev, restore clocks + DCGM agents (VM bills)
#   status   [HOST]                                     container, GPU, clock lock, lock lane + holder, queue, last run
#   <command> --help     the usage of that command (the text lives in usage() below, one place)
#   --dry-run            print every ssh / rsync / docker command instead of running it (all commands)
# env: OKC_DEV_IMAGE (judge image), OKC_DEV_NAME (okc_dev), OKC_DEV_REPO (MuseSparkKernelChallenge),
#      OKC_DEV_STATE (VM-side state dir, default ~/okc_dev), OKC_DEV_LOCK_WAIT (s to wait for the run lock; default:
#      wait forever), OKC_SSH_KEY (~/.ssh/okc_h200 when it exists), OKC_SSH_PORT (22),
#      OKC_DEV_LOCAL=1 (execute the VM half on this machine: already on the VM / in an image pod, or for tests)
# The remote half is a bash script piped over ssh stdin (`bash -s -- ARGS`), so every body below is literal text and
# all values arrive as arguments: no quoting layers. --dry-run prints that exact command and the body.
set -uo pipefail
H200="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$H200")"

usage() {
  case "${1:-all}" in
    up) cat <<'EOS'
up [HOST] [--gpus N] [--no-privileged] [--force]
  Host checks (whole H200 SXM, passwordless sudo, docker, rsync), clock lock (nvidia-smi -lgc 1980,1980, the way
  setup.sh --lock-clocks does it) and the DCGM/monitoring agents stopped (setup.sh --stop-agents), rsync the repo
  (rental_start.sh's --delete and excludes), then start the long-lived container okc_dev from the judge image with
  go.sh's docker-mode mounts, envs and caches: the repo at the same absolute path, /okc_cache (triton, torch_ext,
  TMPDIR, ~/.cache), host nsight mounts, --gpus all, --ipc=host. A running okc_dev is reused. Prints one status line.
  --gpus N         run the queue as N independent GPU lanes (default 1 = the single-GPU behaviour of RUNBOOK §10a).
                   N is recorded in ~/okc_dev/gpus and must match this host's GPU count (--force overrides). With
                   N > 1 every GPU job gets its own flock (~/okc_dev/run-gpu<i>.lock) and CUDA_VISIBLE_DEVICES=<i>
                   (see `queue --gpu`). N = 1 keeps the old single lock (~/okc_dev/run.lock) and no CUDA_VISIBLE_DEVICES.
  --no-privileged  --cap-add SYS_ADMIN instead of --privileged (ncu can then be blocked on the GPU counters)
  --force          accept a GPU that is not a whole H200 SXM (plumbing / profiling only: timings not comparable),
                   or a --gpus N that does not match the GPU count
EOS
      ;;
    sync) cat <<'EOS'
sync [HOST] [PATH...]
  rsync into the VM's repo copy (~/MuseSparkKernelChallenge). Without PATH: the whole repo, with rental_start.sh's
  --delete and excludes (no .venv / .venv-judge / __pycache__, no local h200/results). With PATHs (repo-relative
  files or directories): only those, no --delete, so a partial sync can never remove other agents' files.
  HOST is recognised as okc-h200, user@host, an IP or localhost; otherwise use --host HOST (a bare name such as
  `submission.py` is a path, not a host).
EOS
      ;;
    run) cat <<'EOS'
run [HOST] [--timeout S] [--env K=V] [--shared|--cpu] [--gpu SPEC] -- CMD...
  docker exec in okc_dev with cwd = the repo and go.sh's container env (TRITON_CACHE_DIR / TORCH_EXTENSIONS_DIR /
  TMPDIR on /okc_cache, OKC_HOME_CACHE, PYTHONUNBUFFERED, OKC_NCU / OKC_NSYS when the host has them). Streams
  stdout/stderr and returns CMD's exit code. Holds the VM's GPU run lock (flock on ~/okc_dev/run.lock) for the whole
  command and prints one line while it waits, so two timing runs never overlap on the GPU.
  --timeout S      kill CMD inside the container after S seconds (exit 124; S accepts 90, 5m, 1h)
  --env K=V        extra env for this run (repeatable; the container's env is fixed at `up`)
  --gpu SPEC       which GPU lane to take (only when `up --gpus N` set N > 1; with N = 1 the single lock is used):
                     any        the first free GPU (default); waits until one is free
                     3          that GPU only
                     0-3,6      exactly those GPUs (the command gets several)
                     all        every GPU of the node (a whole-node server / a 8-GPU run); blocks the node
                   CUDA_VISIBLE_DEVICES is set to the chosen lane, so the command sees only its own GPU(s)
  --shared         take the lane lock with flock -s (shared). Correctness-only work (compute-sanitizer, every-rep-
                   checked replays) then runs next to another --shared job, but never next to an exclusive one.
                   Do not use it for a timing, ncu or nsys run: those need the GPU alone (exclusive is the default)
  --cpu            take no GPU lock at all and run next to anything: builds only (nvcc / load_inline, warming the
                   torch_ext + triton caches). It must not launch kernels that are timed
  OKC_DEV_LOCK_WAIT=S  give up waiting for the lock after S seconds (exit 98) instead of waiting forever
  `run` is not in the FIFO: it waits for the lock directly (simple and robust). It waits for the jobs running or
  queued ahead of it in the lock's wait queue, but a job queued later can occasionally start first. For strict
  order, use `queue` (see queue --help).
  The command needs the '--'. stdin is not forwarded: for an interactive shell use
    ssh okc-h200 docker exec -it okc_dev bash
EOS
      ;;
    queue) cat <<'EOS'
queue [HOST] [--timeout S] [--env K=V] [--label L] [--shared|--cpu] [--gpu SPEC] [--after-ok ID] -- CMD...
  --after-ok ID: fail-stop chaining. The worker starts this job only after job ID ended with rc 0; if ID failed, was
  cancelled or is missing, this job is cancelled (rc 130) without running. Stored as OKC_AFTER_OK=ID in its env.
  Enqueue CMD on the VM and return at once: the job id (0007-<label>) goes to stdout, one status line to stderr.
  A detached VM-side worker (started by `up` or the first `queue`, survives the ssh session that queued the job,
  stopped by `down`) runs the jobs strictly in id order inside okc_dev, under the same run lock as `run`.
  Lanes:
    (default)  exclusive (flock -x): one at a time. Timing, ncu, nsys.
    --shared   shared (flock -s): the worker may start up to 2 *consecutive* shared jobs at the head of the queue
               together. An exclusive job starts only when no shared job runs, and a shared job never starts while
               an exclusive one runs. Shared jobs are correctness-only (compute-sanitizer, every-rep-checked runs)
    --cpu      no GPU lock at all: up to 3 run at once, next to whatever is running. Builds only (nvcc /
               load_inline / triton cache warm-up) - it must not launch kernels that are timed. --cpu jobs are
               not ordered against GPU jobs: they start as soon as the worker sees them
  --gpu SPEC       which GPU lane the job takes when the queue runs as N > 1 lanes (`up --gpus N`):
                     any        the first free GPU, skipping GPUs an earlier queued job pinned (default)
                     3          that GPU only; the job waits for it
                     0-3        exactly those GPUs (one job over several lanes)
                     all        the whole node; stops the queue until the node is idle and nothing else starts
                   The job gets CUDA_VISIBLE_DEVICES=<lane>; one job never shares a lane with another GPU job.
                   With N = 1 (the default) every GPU job takes the one lock and no CUDA_VISIBLE_DEVICES is set.
  Ordering, precisely: the worker looks at the head of the queue in id order. A cpu job starts immediately. A gpu
  job starts only when the run lock can be taken in its mode; after a shared job it takes the *next* job too when
  that one is also shared (never a third, never an exclusive one), then waits for both to finish. Everything after
  that waits. So the queue is FIFO for GPU jobs, except that a shared pair may be started together.
  With N > 1 lanes: every queued GPU job is tried in id order against the free lanes, so up to N run at once; a job
  that wants several GPUs (`all`, `0-3`) blocks the queue behind it until it has them, and `--shared` takes a
  whole lane (no pairing next to a running job).
  State, exit code, start/end and the log (stdout + stderr) live in ~/okc_dev/jobs/<id>/ (log: <id>/log).
  --label L        the readable part of the id (default: the command's first word); [A-Za-z0-9_.-], 24 chars
  --timeout S      as run's: kill CMD after S seconds (the job then fails with 124)
  --env K=V        extra env for this job (repeatable)
  Exit code 0 means "queued"; the job's own code comes from `wait ID` (or `jobs`).
EOS
      ;;
    jobs) cat <<'EOS'
jobs [HOST] [--all]
  The queue: worker, active lane(s) and the run lock, then one line per job with its id, state (queued / running /
  done / failed / cancelled), lane (excl / shared / cpu), GPU lane (when `up --gpus N` set N > 1), duration,
  position in the queue, exit code and label. Queued and running jobs plus the last 15 finished; --all lists
  every job of the session.
EOS
      ;;
    wait) cat <<'EOS'
wait [HOST] ID [--timeout S]
  Block until job ID (the full id or a unique prefix such as 0007) is done / failed / cancelled, then print its log
  tail (last 40 lines, on stdout) and exit with the job's own exit code. --timeout S gives up after S seconds with
  exit 124 (the job keeps running; `cancel ID` stops it). A "still queued/running" line goes to stderr every 60 s.
EOS
      ;;
    log) cat <<'EOS'
log [HOST] ID [--tail N]
  Print a job's log (stdout + stderr of the command, with its start / end lines). --tail N shows the last N lines
  (default 200); --tail 0 shows all of it.
EOS
      ;;
    cancel) cat <<'EOS'
cancel [HOST] ID [--force]
  Cancel a job that is still queued: state cancelled, exit code 130, nothing ran. A running job is never touched
  without --force; --force kills its process group (rc 143) and the worker continues with the next job.
EOS
      ;;
    fetch) cat <<'EOS'
fetch [HOST] RELPATH [DEST]
  rsync one repo-relative path (file or directory, relative to the VM's repo) back here. DEST defaults to
  h200/results/dev_<UTC date>/ and keeps the basename, e.g.
    bash h200/remote_dev.sh fetch okc-h200 h200/results/dev/run1.json
      -> h200/results/dev_20261027/run1.json
EOS
      ;;
    down) cat <<'EOS'
down [HOST] [--force]
  Stop the job worker, stop and remove okc_dev, restore the clocks (nvidia-smi -rgc / -rmc) and restart the
  DCGM/monitoring agents that `up` stopped (setup.sh's stopped_agents.txt list, kept in ~/okc_dev/). Jobs still
  queued stay queued (they run after the next `up`; `cancel ID` drops them). It does NOT stop the VM: only stopping
  (or deleting) it in the Nebius console/CLI ends billing.
  --force          tear down even while a run holds the run lock (that run dies with the container)
EOS
      ;;
    status) cat <<'EOS'
status [HOST]
  Container state (running / exited / absent, image, started), GPU utilisation / memory / temperature / clocks, the
  clock lock recorded by `up`, the run lock (exclusive or shared) and, with `up --gpus N`, one line per GPU lane
  (free / held + holder), the active lanes, the job worker and queue counts, and the last run (`run` writes it),
  the cache size.
EOS
      ;;
    *) cat <<'EOS'
usage: bash h200/remote_dev.sh <command> [HOST] [options] [-- CMD...]      HOST defaults to okc-h200

  up       [HOST] [--gpus N] [--no-privileged] [--force]   checks, clock lock, DCGM stop, rsync, start/reuse okc_dev + worker
  sync     [HOST] [PATH...]                           fast rsync of repo-relative paths, or the whole repo
  run      [HOST] [--timeout S] [--gpu SPEC] [--env K=V] [--shared|--cpu] -- CMD...  docker exec now, in a GPU lane
  queue    [HOST] [--timeout S] [--gpu SPEC] [--env K=V] [--label L] [--shared|--cpu] -- CMD...  FIFO job, prints its id
  jobs     [HOST] [--all]                             the job queue: state, lane, GPU, duration, position
  wait     [HOST] ID [--timeout S]                    block for a job, print its log tail, exit with its code
  log      [HOST] ID [--tail N]                       a job's log (--tail 0: everything)
  cancel   [HOST] ID [--force]                        drop a queued job (--force: kill a running one)
  fetch    [HOST] RELPATH [DEST]                      rsync results back (default h200/results/dev_<date>/)
  down     [HOST] [--force]                           stop worker + okc_dev, restore clocks + DCGM agents
  status   [HOST]                                     container, GPU, clock lock, lane locks + holders, queue, last run

  --dry-run        print every ssh / rsync / docker command and run nothing. The commands are printed at
                   column 0, ready to paste (the remote shell scripts come as a heredoc on the ssh line); the
                   "[dev ...]" lines are the annotations.
  --host HOST      name the VM explicitly (otherwise a HOST argument is recognised as okc-h200, user@host, an IP
                   or localhost; anything else is a repo path)
  <command> --help the usage of one command
  Anywhere: OKC_DEV_LOCAL=1 runs the VM half on this machine (already on the VM / in an image pod, or for tests).
  Anywhere: OKC_DEV_GPUS=N is `up --gpus N` without the flag (one lane per GPU; default 1).

  Start:      bash h200/remote_dev.sh up okc-h200
  Loop:       bash h200/remote_dev.sh sync okc-h200 problems/moe_w4a16
              bash h200/remote_dev.sh run okc-h200 -- python3 h200/judge_replica.py my_file.py --problem moe
              bash h200/remote_dev.sh fetch okc-h200 h200/results/dev/replica.json
  Queue:      ID=$(bash h200/remote_dev.sh queue okc-h200 --label moe -- python3 h200/judge_replica.py my_file.py --problem moe)
              bash h200/remote_dev.sh jobs okc-h200
              bash h200/remote_dev.sh wait okc-h200 "$ID" --timeout 900
  8 lanes:    bash h200/remote_dev.sh up okc-h200 --gpus 8
              bash h200/remote_dev.sh queue okc-h200 --gpu 3 -- python3 h200/judge_replica.py f.py --problem moe
              bash h200/multi8/lanes.sh sweep okc-h200 --problem moe --files a.py,b.py,...   (one job per lane)
  End:        bash h200/remote_dev.sh down okc-h200 && stop the VM in the Nebius console
EOS
      ;;
  esac
}

die() { echo "remote_dev.sh: $*" >&2; exit 1; }
log() { echo "[dev $(date -u +%H:%M:%S)] $*"; }

DRY=0
LOCAL="${OKC_DEV_LOCAL:-0}"
HOST=""
IMAGE="${OKC_DEV_IMAGE:-lmsysorg/sglang:dev-muse-spark-open}"
NAME="${OKC_DEV_NAME:-okc_dev}"
REPO_DIR="${OKC_DEV_REPO:-MuseSparkKernelChallenge}"
STATE="${OKC_DEV_STATE:-}"
PRIV=1 FORCE=0 TIMEOUT="" ENVS=() RCMD=() PATHS=() REL="" DEST=""
LANE=x LABEL="" TAIL=200 JOBARG="" ALL=0 GPUS="${OKC_DEV_GPUS:-}" GPUSPEC=""

SSHO=(-p "${OKC_SSH_PORT:-22}" -o ConnectTimeout=15 -o ServerAliveInterval=30 -o StrictHostKeyChecking=accept-new)
KEY="${OKC_SSH_KEY:-$HOME/.ssh/okc_h200}"
[[ -f "$KEY" ]] && SSHO+=(-i "$KEY" -o IdentitiesOnly=yes)
RSH=(ssh "${SSHO[@]}")
RSH_STR="ssh ${SSHO[*]}"
# rental_start.sh's rsync: no venvs, no __pycache__, no local results (a partial `sync` never passes --delete)
EXCLUDES=(--exclude .venv --exclude .venv-judge --exclude __pycache__ --exclude 'h200/results/*')

looks_host() {  # "okc-h200" / user@host / IPv4 / localhost; anything else is a repo path (e.g. submission.py)
  [[ "$1" == *@* || "$1" == localhost || "$1" =~ ^okc-h[0-9]+[a-z]*$ || "$1" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]   # okc-h200 / okc-h200p / okc-h100 (2026-10-29)
}

gpu_spec_check() {  # $1 command name, $2 spec (local, syntactic only: the VM checks the lane count)
  local c="$1" s="$2"
  [[ -n "$s" ]] || return 0
  [[ "$s" == any || "$s" == all ]] && return 0
  if [[ ! "$s" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]]; then
    die "$c: --gpu '$s' is not one of: any, all, N, N-M or a comma list such as 0,2-3"
  fi
}

qq() {  # one argument, shell-quoted for printing / for the remote shell (readable when possible)
  local s="$1"
  if [[ -z "$s" ]]; then printf "''"; return; fi
  if [[ "$s" =~ ^[A-Za-z0-9_./:=@%+,-]+$ ]]; then printf '%s' "$s"; return; fi
  printf "'%s'" "${s//\'/\'\\\'\'}"
}
qjoin() {  # all arguments, space-separated
  local out="" a
  for a in "$@"; do out+="$(qq "$a") "; done
  printf '%s' "${out% }"
}

run_it() {  # execute (or print, --dry-run) a local command such as rsync
  if [[ $DRY == 1 ]]; then qjoin "$@"; printf '\n'; return 0; fi
  "$@"
}

ssh_script() {  # $@ = arguments of the remote script; the script body is in $BODY
  local -a rargs=("$@") quoted=()
  local a rcmd="bash -s"
  # a body that still has one of these was assembled without its library / worker: fail loudly, never run it
  if [[ "$BODY" == *"@@LIB@@"* || "$BODY" == *"@@WORKER@@"* ]]; then
    die "internal: unsubstituted marker in the remote body of '$cmd' (bug in remote_dev.sh)"
  fi
  for a in "${rargs[@]}"; do quoted+=("$(qq "$a")"); done
  (( ${#quoted[@]} )) && rcmd+=" -- ${quoted[*]}"
  if [[ $DRY == 1 ]]; then
    # what is printed is what runs: ssh, `bash -s -- ARGS`, the body on stdin (paste it as it is)
    if [[ $LOCAL == 1 ]]; then printf 'bash -s'; else printf 'ssh %s %s bash -s' "${SSHO[*]}" "$HOST"; fi
    (( ${#quoted[@]} )) && printf ' -- %s' "${quoted[*]}"
    printf " <<'EOS_OKC'\n%s\nEOS_OKC\n" "$BODY"
    return 0
  fi
  if [[ $LOCAL == 1 ]]; then
    bash -s -- "${rargs[@]}" <<<"$BODY"
  else
    "${RSH[@]}" "$HOST" "$rcmd" <<<"$BODY"
  fi
}

# --- the VM-side FIFO worker ---------------------------------------------------------------------------------------
# One detached bash process on the VM (setsid + nohup, so an ssh drop cannot kill it) drains $STATE/jobs/<id>/ in id
# order. It is rewritten atomically by every `up` / `queue` (a running worker keeps its own copy) and started by `up`
# or the first `queue`; `down` stops it. Lanes: x = exclusive (run.lock with flock -x), s = shared (flock -s),
# cpu = no lock at all. Job files: state (queued/running/done/failed/cancelled), rc, started, ended, log, cmd (one
# argument per line), env, lane, label, timeout, cancel (requested), _exit (rc of the finished child), pid.
WORKER_SH="$(cat <<'WEOS'
#!/usr/bin/env bash
# okc_dev FIFO job worker, written by h200/remote_dev.sh (do not edit: `up` / `queue` rewrite it).
# Runs $STATE/jobs/<id>/ jobs in id order: exclusive one at a time, up to 2 consecutive shared together, up to 3 cpu
# next to anything. A crashed or failed job never stops the loop. Stopped by SIGTERM (`remote_dev.sh down`).
set -uo pipefail
REPO="${1:-$HOME/MuseSparkKernelChallenge}" STATE="${2:-$HOME/okc_dev}" NAME="${3:-okc_dev}"
JOBS="$STATE/jobs" LOCK="$STATE/run.lock" WLOG="$JOBS/worker.log" ENQ="$JOBS/enq.lock"
CACHE="$REPO/h200/results/.cache"
mkdir -p "$JOBS"
logw() { echo "[worker $(date -u +%FT%TZ)] $*" >>"$WLOG"; }
DOCKER=()
if command -v docker >/dev/null 2>&1; then
  if docker info >/dev/null 2>&1; then DOCKER=(docker)
  elif sudo -n docker info >/dev/null 2>&1; then DOCKER=(sudo -n docker); fi
fi
trap 'logw "SIGTERM: worker $$ stops (a running job dies with the container on down)"; exit 0' TERM
trap '' HUP
exec 200>>"$JOBS/worker.lock"
flock -n 200 || { logw "another worker holds $JOBS/worker.lock: $$ exits"; exit 0; }
echo $$ >"$JOBS/worker.pid"
set -m  # every background job becomes its own process group, so `cancel --force` can kill the whole job tree
logw "started pid $$ repo=$REPO container=$NAME docker=${DOCKER[*]:-none}"

job_dirs() { local d; for d in "$JOBS"/[0-9][0-9][0-9][0-9]-*; do [[ -d "$d" ]] && printf '%s\n' "$d"; done; }
# --- GPU lanes: N=1 is the single lock of RUNBOOK §10a; N>1 is one lock per GPU, pinned with CUDA_VISIBLE_DEVICES ----
GPUS=1
if [[ -s "$STATE/gpus" ]]; then G="$(cat "$STATE/gpus" 2>/dev/null)"; [[ "$G" =~ ^[1-9][0-9]*$ ]] && GPUS="$G"; fi
gpu_path() { if (( GPUS == 1 )); then printf '%s' "$LOCK"; else printf '%s/run-gpu%s.lock' "$STATE" "$1"; fi; }
gpu_fd()   { printf '%s' $((20 + $1)); }
job_gpu()  { local g; g="$(cat "$1/gpu" 2>/dev/null)"; printf '%s' "${g:-any}"; }
gpu_try() {  # $1 index, $2 x|s: 0 when the lock is now held on fd 20+$1
  local fd p; fd="$(gpu_fd "$1")"; p="$(gpu_path "$1")"
  eval "exec ${fd}>>\"\$p\""
  if [[ "$2" == s ]]; then flock -n -s "$fd" 2>/dev/null; else flock -n -x "$fd" 2>/dev/null; fi
  local rc=$?
  (( rc == 0 )) || eval "exec ${fd}>&-"
  return $rc
}
gpu_drop_all() {
  local i fd
  for i in "${HELD[@]:-}"; do [[ -n "$i" ]] || continue; fd="$(gpu_fd "$i")"; eval "exec ${fd}>&-"; done
  HELD=()
}
gpu_spec_list() {  # "all" | "0-3,6" -> indices, one per line
  local spec="$1" p a b i
  local -a parts=()
  if [[ "$spec" == all ]]; then for ((i=0;i<GPUS;i++)); do echo "$i"; done; return 0; fi
  IFS=',' read -r -a parts <<<"$spec"
  for p in "${parts[@]}"; do
    p="${p//[[:space:]]/}"
    [[ -n "$p" ]] || continue
    if [[ "$p" == *-* ]]; then
      a="${p%-*}"; b="${p#*-}"
      [[ "$a" =~ ^[0-9]+$ && "$b" =~ ^[0-9]+$ ]] || return 1
      (( a <= b )) || return 1
      for ((i=a;i<=b;i++)); do echo "$i"; done
    else
      [[ "$p" =~ ^[0-9]+$ ]] || return 1
      echo "$p"
    fi
  done | awk '!seen[$0]++'
}
gpu_reserved() {  # $1 dir: lanes that an *earlier, still queued* job pinned, so an "any" job leaves them alone
  local d st spec g
  while IFS= read -r d; do
    [[ "$(basename "$d")" < "$(basename "$1")" ]] || break   # job_dirs is in id order
    [[ "$(cat "$d/state" 2>/dev/null)" == queued ]] || continue
    spec="$(job_gpu "$d")"
    [[ "$spec" == any || "$spec" == all ]] && continue
    while IFS= read -r g; do echo "$g"; done < <(gpu_spec_list "$spec" 2>/dev/null)
  done < <(job_dirs)
}
take_gpus() {  # $1 dir, $2 x|s -> 0 with HELD=(lanes); 1 when the lane(s) are busy now
  local d="$1" lane="$2" spec g reserved=" "
  spec="$(job_gpu "$d")"
  HELD=()
  if [[ "$spec" == any ]]; then
    reserved=" $(gpu_reserved "$d" | tr '\n' ' ')"
    for ((g=0;g<GPUS;g++)); do
      [[ "$reserved" == *" $g "* ]] && continue
      if gpu_try "$g" "$lane"; then HELD=("$g"); return 0; fi
    done
    # every free lane is pinned by a queued job: take one anyway rather than idle the node
    for ((g=0;g<GPUS;g++)); do
      if gpu_try "$g" "$lane"; then HELD=("$g"); return 0; fi
    done
    return 1
  fi
  local -a want=()
  while IFS= read -r g; do want+=("$g"); done < <(gpu_spec_list "$spec")
  (( ${#want[@]} )) || { logw "job $(basename "$d"): bad gpu spec '$spec'"; return 1; }
  for g in "${want[@]}"; do
    if (( g >= GPUS )); then gpu_drop_all; logw "job $(basename "$d"): gpu $g >= $GPUS lanes"; return 1; fi
    if ! gpu_try "$g" "$lane"; then gpu_drop_all; return 1; fi
    HELD+=("$g")
  done
  return 0
}
scan() {  # one pass over the queue: Q_GPU/Q_CPU = first queued job of that kind, N_GPU/N_SH/N_CPU = running counts
  Q_GPU="" Q_CPU="" N_GPU=0 N_SH=0 N_CPU=0
  local d st lane
  while IFS= read -r d; do
    st="$(cat "$d/state" 2>/dev/null)"
    [[ "$st" == running || "$st" == queued ]] || continue
    lane="$(cat "$d/lane" 2>/dev/null)"
    if [[ "$st" == running ]]; then
      if [[ "$lane" == cpu ]]; then N_CPU=$((N_CPU + 1))
      else N_GPU=$((N_GPU + 1)); [[ "$lane" == s ]] && N_SH=$((N_SH + 1)); fi
    elif [[ "$lane" == cpu ]]; then [[ -z "$Q_CPU" ]] && Q_CPU="$d"
    else [[ -z "$Q_GPU" ]] && Q_GPU="$d"; fi
  done < <(job_dirs)
}
claim() {  # queued -> running under the enqueue lock, so a `cancel` never loses a race silently
  local d="$1" st
  exec 7>>"$ENQ"
  flock -w 20 7 || { exec 7>&-; return 2; }
  st="$(cat "$d/state" 2>/dev/null)"
  if [[ "$st" != queued ]]; then exec 7>&-; return 1; fi
  # fail-stop chaining (queue --after-ok ID, stored as OKC_AFTER_OK=ID in env): start only after that job ended with
  # rc 0 (state done); if it failed / was cancelled / is missing, this job is cancelled (rc 130) without running
  local dep dd dst m dk mk
  local -a dms=()
  dep="$(sed -n 's/^OKC_AFTER_OK=//p' "$d/env" 2>/dev/null | head -1)"
  if [[ -n "$dep" ]]; then
    for m in "$JOBS/$dep"*; do [[ -d "$m" ]] && dms+=("$m"); done
    if (( ${#dms[@]} > 1 )); then dst="ambiguous (${#dms[@]} jobs match)"   # KernelLab 29zk: never pick one silently
    else
      dd="${dms[0]:-}"; dst="$(cat "$dd/state" 2>/dev/null)"
      # head-of-line guard (29zk): a dependency still queued at or after this job's id can never run first, but only
      # within one kind (29zl): scan() offers the first queued cpu job and the first queued gpu job independently
      if [[ "$dst" == queued && ! "$(basename "$dd")" < "$(basename "$d")" ]]; then
        [[ "$(cat "$dd/lane" 2>/dev/null)" == cpu ]] && dk=cpu || dk=gpu
        [[ "$(cat "$d/lane" 2>/dev/null)" == cpu ]] && mk=cpu || mk=gpu
        [[ "$dk" == "$mk" ]] && dst="queued after this job"
      fi
    fi
    case "$dst" in
      done) : ;;
      queued|running) exec 7>&-; return 1 ;;
      *) echo "[job] not run: dependency $dep is '${dst:-missing}' (queue --after-ok)" >>"$d/log"
         date -u +%FT%TZ >"$d/ended"; date -u +%s >"$d/_t1"; echo 130 >"$d/rc"; echo cancelled >"$d/state"
         exec 7>&-; logw "job $(basename "$d") cancelled: dependency $dep is ${dst:-missing}"; return 1 ;;
    esac
  fi
  date -u +%FT%TZ >"$d/started"; date -u +%s >"$d/_t0"
  echo running >"$d/state"
  exec 7>&-
}
finalize() {  # $1 dir, $2 rc
  local d="$1" rc="$2" st
  [[ -s "$d/_tend" ]] || { date -u +%FT%TZ >"$d/ended"; date -u +%s >"$d/_tend"; }
  cp -f "$d/_tend" "$d/_t1" 2>/dev/null || date -u +%s >"$d/_t1"
  echo "$rc" >"$d/rc"
  if [[ -f "$d/cancel" ]]; then st=cancelled
  elif [[ "$rc" == 0 ]]; then st=done
  else st=failed; fi
  echo "$st" >"$d/state"
  rm -f "$d/pid"
  logw "job $(basename "$d") $st rc=$rc"
}
exec_job() {  # $1 dir: the whole job in this process; appends to $d/log, writes $d/_exit
  local d="$1" lane to rc=1 l
  lane="$(cat "$d/lane" 2>/dev/null)"; to="$(cat "$d/timeout" 2>/dev/null)"
  local -a envs=() cmd=()
  if [[ -s "$d/env" ]]; then while IFS= read -r l; do envs+=(-e "$l"); done <"$d/env"; fi
  # the lane the scheduler took for this job (only written when GPUS > 1)
  if [[ -s "$d/cuda_visible" ]]; then envs+=(-e "CUDA_VISIBLE_DEVICES=$(cat "$d/cuda_visible")"); fi
  # tag every process of this job inside okc_dev: killing the docker exec client does not kill them, so
  # `cancel --force` finds them by this tag (0392, 2026-10-28: a cancelled job kept 16 GB and the GPU busy)
  envs+=(-e "OKC_JOB_ID=$(basename "$d")")
  while IFS= read -r l; do cmd+=("$l"); done <"$d/cmd"
  {
    echo "===== $(basename "$d") lane=$lane gpu=$(cat "$d/cuda_visible" 2>/dev/null || echo all) timeout=${to:-none} start $(date -u +%FT%TZ) host=$(hostname)"
    printf 'cmd: %s\n' "$(printf '%q ' "${cmd[@]}")"
  } >>"$d/log"
  if [[ ${#DOCKER[@]} -eq 0 ]]; then
    echo "[job] docker is not usable on $(hostname)" >>"$d/log"; rc=97
  elif ! "${DOCKER[@]}" inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null | grep -qx true; then
    echo "[job] container $NAME is not running: bash h200/remote_dev.sh up" >>"$d/log"; rc=97
  else
    # stale compile locks of a killed build (inside.sh clears them too): only in the exclusive lane, where nothing
    # else can be building - a shared or cpu job next to us may well be building right now
    if [[ "$lane" == x ]]; then
      [[ -d "$CACHE/torch_ext" ]] && find "$CACHE/torch_ext" -maxdepth 3 -name lock -type f -delete 2>/dev/null
      [[ -d "$CACHE/tmp" ]] && find "$CACHE/tmp" -mindepth 2 -maxdepth 3 -name lock -type f -delete 2>/dev/null
    fi
    if [[ -n "$to" ]]; then
      "${DOCKER[@]}" exec -w "$REPO" "${envs[@]}" "$NAME" timeout -s TERM -k 10 "$to" "${cmd[@]}" >>"$d/log" 2>&1
    else
      "${DOCKER[@]}" exec -w "$REPO" "${envs[@]}" "$NAME" "${cmd[@]}" >>"$d/log" 2>&1
    fi
    rc=$?
    if [[ -n "$to" ]]; then
      case $rc in 124|137|143) echo "[job] timed out (--timeout $to, rc=$rc)" >>"$d/log" ;; esac
    fi
  fi
  echo "===== $(basename "$d") end $(date -u +%FT%TZ) rc=$rc" >>"$d/log"
  date -u +%FT%TZ >"$d/ended"; date -u +%s >"$d/_tend"
  echo "$rc" >"$d/_exit.tmp"; mv -f "$d/_exit.tmp" "$d/_exit"
  return "$rc"
}
start_job() {  # $1 dir -> 0 started, 1 not now (lock held elsewhere or the job was cancelled)
  local d="$1" lane pid vis=""
  lane="$(cat "$d/lane" 2>/dev/null)"
  if (( GPUS > 1 )); then
    # multi-GPU node: take this job's lane(s) first, then claim it under the enqueue lock
    if [[ "$lane" != cpu ]]; then
      take_gpus "$d" "$lane" || return 1
      vis="$(printf '%s,' "${HELD[@]}")"; vis="${vis%,}"
    fi
    if ! claim "$d"; then gpu_drop_all; return 1; fi
    [[ -n "$vis" ]] && printf '%s\n' "$vis" >"$d/cuda_visible"
    ( exec_job "$d" ) 200>&- &          # inherits the lane fds 20..27: the lock lives as long as this child
    pid=$!
    printf '%s\n' "$pid" >"$d/pid"
    logw "start $(basename "$d") lane=$lane gpu=${vis:-none} pid=$pid"
    gpu_drop_all                           # the parent's copies go; the child keeps the locks
    return 0
  fi
  if [[ "$lane" != cpu ]]; then
    exec 9>>"$LOCK"
    if [[ "$lane" == s ]]; then
      flock -n -s 9 2>/dev/null || { exec 9>&-; return 1; }
    else
      flock -n -x 9 2>/dev/null || { exec 9>&-; return 1; }
    fi
  fi
  if ! claim "$d"; then exec 9>&- 2>/dev/null; return 1; fi
  ( exec_job "$d" ) 200>&- &          # inherits fd 9: the lock lives as long as this child, and no longer
  pid=$!
  printf '%s\n' "$pid" >"$d/pid"
  logw "start $(basename "$d") lane=$lane pid=$pid"
  exec 9>&-
  return 0
}
reap() {
  local d st rc pid
  while IFS= read -r d; do
    st="$(cat "$d/state" 2>/dev/null)"; [[ "$st" == running ]] || continue
    pid="$(cat "$d/pid" 2>/dev/null || true)"
    if [[ -f "$d/_exit" ]]; then
      rc="$(cat "$d/_exit" 2>/dev/null)"; [[ "$rc" =~ ^[0-9]+$ ]] || rc=1
      [[ -n "$pid" ]] && wait "$pid" 2>/dev/null
      finalize "$d" "$rc"; continue
    fi
    # no _exit: killed from outside (cancel --force) or died a hard death. The job's process group is gone, so the
    # queue must not stop here. `wait` still has the recorded status (SIGTERM -> 143).
    if [[ -n "$pid" ]] && ! kill -0 -- "-$pid" 2>/dev/null; then
      if wait "$pid" 2>/dev/null; then rc=0; else rc=$?; fi
      [[ "$rc" =~ ^[0-9]+$ ]] || rc=143
      echo "===== $(basename "$d") end $(date -u +%FT%TZ) rc=$rc (no exit record: killed?)" >>"$d/log"
      finalize "$d" "$rc"
    fi
  done < <(job_dirs)
}
recover() {  # a previous worker may have died with jobs in flight
  local d st pid
  while IFS= read -r d; do
    st="$(cat "$d/state" 2>/dev/null)"; [[ "$st" == running ]] || continue
    if [[ -f "$d/_exit" ]]; then finalize "$d" "$(cat "$d/_exit")"; continue; fi
    pid="$(cat "$d/pid" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 -- "-$pid" 2>/dev/null; then
      logw "job $(basename "$d") still runs as pid $pid (orphan of an earlier worker): it keeps the run lock"
    else
      echo "[job] the worker restarted while this job was in flight and its process is gone (rc 96)" >>"$d/log"
      finalize "$d" 96
    fi
  done < <(job_dirs)
}
recover
while :; do
  reap
  scan
  while (( N_CPU < 3 )) && [[ -n "$Q_CPU" ]]; do
    start_job "$Q_CPU" || break
    scan
  done
  if (( GPUS > 1 )); then
    # N lanes: try every queued GPU job in id order; a job that wants several lanes blocks what is behind it, so a
    # whole-node job (a server) is never starved by a stream of single-GPU jobs
    while IFS= read -r d; do
      [[ "$(cat "$d/state" 2>/dev/null)" == queued ]] || continue
      [[ "$(cat "$d/lane" 2>/dev/null)" == cpu ]] && continue
      spec="$(job_gpu "$d")"
      start_job "$d" && continue
      [[ "$spec" == any ]] || break
    done < <(job_dirs)
  else
    while [[ -n "$Q_GPU" ]]; do
      if (( N_GPU == 0 )); then start_job "$Q_GPU" || break; scan; continue; fi
      # one shared job running and the next one is shared too: start them as a pair, then stop
      if (( N_GPU == 1 && N_SH == 1 )) && [[ "$(cat "$Q_GPU/lane" 2>/dev/null)" == s ]]; then
        start_job "$Q_GPU" || break
        scan
      fi
      break
    done
  fi
  if (( N_GPU + N_CPU > 0 )); then sleep 0.5; else sleep 1; fi
done
WEOS
)"

# --- the bits of the VM side that queue / jobs / wait / log / cancel / status / up / down share ----------------------
# Expects REPO, STATE and (where the worker is started) NAME to be set; uses DOCKER only through the worker.
VM_LIB="$(cat <<'LEOS'
JOBS="$STATE/jobs" LOCK="$STATE/run.lock" WLOG="$JOBS/worker.log" ENQ="$JOBS/enq.lock"
mkdir -p "$JOBS"
# GPU lanes (see the worker): N = 1 keeps the single run.lock; N > 1 is one lock file per GPU
GPUS=1
if [[ -s "$STATE/gpus" ]]; then G="$(cat "$STATE/gpus" 2>/dev/null)"; [[ "$G" =~ ^[1-9][0-9]*$ ]] && GPUS="$G"; fi
gpu_path() { if (( GPUS == 1 )); then printf '%s' "$LOCK"; else printf '%s/run-gpu%s.lock' "$STATE" "$1"; fi; }
gpu_spec_list() {  # "all" | "0-3,6" -> lane indices, one per line (same as the worker's)
  local spec="$1" p a b i
  local -a parts=()
  if [[ "$spec" == all ]]; then for ((i=0;i<GPUS;i++)); do echo "$i"; done; return 0; fi
  IFS=',' read -r -a parts <<<"$spec"
  for p in "${parts[@]}"; do
    p="${p//[[:space:]]/}"
    [[ -n "$p" ]] || continue
    if [[ "$p" == *-* ]]; then
      a="${p%-*}"; b="${p#*-}"
      [[ "$a" =~ ^[0-9]+$ && "$b" =~ ^[0-9]+$ ]] || return 1
      (( a <= b )) || return 1
      for ((i=a;i<=b;i++)); do echo "$i"; done
    else
      [[ "$p" =~ ^[0-9]+$ ]] || return 1
      echo "$p"
    fi
  done | awk '!seen[$0]++'
}
job_dirs() { local d; for d in "$JOBS"/[0-9][0-9][0-9][0-9]-*; do [[ -d "$d" ]] && printf '%s\n' "$d"; done; }
job_state() { cat "$1/state" 2>/dev/null; }
job_lane() { cat "$1/lane" 2>/dev/null; }
job_resolve() {  # $1 = id or unique prefix -> its dir; fails if unknown or ambiguous
  local a="$1" d n=0 hit=""
  while IFS= read -r d; do
    [[ "$(basename "$d")" == "$a" || "$(basename "$d")" == "$a"* ]] || continue
    n=$((n + 1)); hit="$d"
  done < <(job_dirs)
  (( n == 1 )) || return 1
  printf '%s\n' "$hit"
}
job_count() {  # $1 = state
  local d n=0
  while IFS= read -r d; do [[ "$(job_state "$d")" == "$1" ]] && n=$((n + 1)); done < <(job_dirs)
  echo "$n"
}
durfmt() {
  local s="${1:-0}"
  if (( s < 60 )); then echo "${s}s"
  elif (( s < 3600 )); then printf '%dm%02ds\n' $((s / 60)) $((s % 60))
  else printf '%dh%02dm\n' $((s / 3600)) $(((s % 3600) / 60)); fi
}
lane_now() {  # the GPU lane(s) in use right now, from the running jobs: idle | exclusive x1 [gpu 3] | cpu x1
  local d lane st nx=0 ns=0 nc=0 vis gpus=" " out=""
  while IFS= read -r d; do
    st="$(job_state "$d")"; [[ "$st" == running ]] || continue
    lane="$(job_lane "$d")"
    case "$lane" in cpu) nc=$((nc + 1)) ;; s) ns=$((ns + 1)) ;; *) nx=$((nx + 1)) ;; esac
    if [[ "$lane" != cpu ]]; then
      vis="$(cat "$d/cuda_visible" 2>/dev/null)"; [[ -n "$vis" ]] && gpus+="$vis "
    fi
  done < <(job_dirs)
  (( nx )) && out+="exclusive x$nx"
  (( ns )) && out+="${out:+, }shared x$ns"
  (( nc )) && out+="${out:+, }cpu x$nc"
  [[ "$gpus" != " " ]] && out+=" [gpu ${gpus// /,}]"
  printf '%s\n' "${out:-idle}"
}
gpu_lock_line() {  # $1 lane -> "free" / "HELD exclusive (pid 123 bash)"
  local mode="" pid="" cmd="" p
  p="$(gpu_path "$1")"
  if command -v flock >/dev/null 2>&1 && ! flock -n "$p" true 2>/dev/null; then
    read -r cmd pid mode < <(lslocks --raw --output COMMAND,PID,MODE,PATH 2>/dev/null | awk -v x="$p" '$4 == x {print $1" "$2" "$3; exit}')
    printf 'HELD %s (pid %s %s)' "$([[ "$mode" == READ ]] && echo shared || echo exclusive)" "${pid:-?}" "${cmd:-?}"
  else
    printf 'free'
  fi
}
lock_line() { gpu_lock_line 0; }   # the single lock (GPUS=1) or lane 0
any_gpu_held() { local i; for ((i=0;i<GPUS;i++)); do [[ "$(gpu_lock_line "$i")" == free ]] || return 0; done; return 1; }
worker_pid() {
  local p
  [[ -s "$JOBS/worker.pid" ]] || return 1
  p="$(cat "$JOBS/worker.pid" 2>/dev/null)"
  [[ "$p" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$p" 2>/dev/null || return 1
  # a recycled pid must not count as a worker (the state dir can outlive a reboot)
  if [[ -r "/proc/$p/cmdline" ]] && ! tr '\0' ' ' <"/proc/$p/cmdline" 2>/dev/null | grep -q 'jobs/worker\.sh'; then
    return 1
  fi
  printf '%s\n' "$p"
}
worker_write() {  # atomically: a running worker keeps reading its old inode
  cat >"$JOBS/.worker.$$" <<'WORKER_SH_EOF'
@@WORKER@@
WORKER_SH_EOF
  chmod +x "$JOBS/.worker.$$" && mv -f "$JOBS/.worker.$$" "$JOBS/worker.sh"
}
worker_start() {
  local p i
  worker_write
  if p="$(worker_pid)"; then echo "[remote_dev] job worker running (pid $p)" >&2; return 0; fi
  setsid nohup bash "$JOBS/worker.sh" "$REPO" "$STATE" "$NAME" >>"$WLOG" 2>&1 </dev/null &
  for i in 1 2 3 4 5 6 7 8 9 10; do
    sleep 0.2
    p="$(worker_pid)" && { echo "[remote_dev] job worker started (pid $p, log $WLOG)" >&2; return 0; }
  done
  echo "[remote_dev] WARN job worker did not come up (see $WLOG)" >&2
  return 1
}
worker_stop() {
  local p i
  if ! p="$(worker_pid)"; then rm -f "$JOBS/worker.pid"; echo "[remote_dev] no job worker was running" >&2; return 0; fi
  kill -TERM "$p" 2>/dev/null
  for i in $(seq 1 30); do kill -0 "$p" 2>/dev/null || break; sleep 0.2; done
  kill -0 "$p" 2>/dev/null && kill -KILL "$p" 2>/dev/null
  rm -f "$JOBS/worker.pid"
  echo "[remote_dev] stopped the job worker (pid $p)" >&2
}
LEOS
)"
# ${var//pat/repl} treats & in repl as the match: escape it, or every && in the library would come back as the marker
WORKER_ESC="${WORKER_SH//&/\\&}"
VM_LIB="${VM_LIB//@@WORKER@@/$WORKER_ESC}"
LIB_ESC="${VM_LIB//&/\\&}"

while [[ $# -gt 0 && "$1" == "--dry-run" ]]; do DRY=1; shift; done
cmd="${1:-}"
case "$cmd" in
  up|sync|run|fetch|down|status|queue|jobs|wait|log|cancel) shift ;;
  ""|-h|--help|help) usage all; exit 0 ;;
  *) die "unknown command '$cmd' (try --help)" ;;
esac

# --- argument parsing (per command; --dry-run and -h/--help work everywhere) --------------------------------------
case "$cmd" in
  up)
    while [[ $# -gt 0 ]]; do case "$1" in
      --dry-run) DRY=1; shift ;;
      --no-privileged) PRIV=0; shift ;;
      --force) FORCE=1; shift ;;
      --gpus) [[ $# -ge 2 ]] || die "up: --gpus needs a number"; GPUS="$2"; shift 2 ;;
      --gpus=*) GPUS="${1#*=}"; shift ;;
      -h|--help) usage up; exit 0 ;;
      --host) [[ $# -ge 2 ]] || die "$cmd: --host needs a value"; HOST="$2"; shift 2 ;;
      -*) die "up: unknown option $1 (see: bash h200/remote_dev.sh up --help)" ;;
      *) [[ -z "$HOST" ]] || die "up: unexpected argument $1"; HOST="$1"; shift ;;
    esac; done
    [[ -z "$GPUS" || "$GPUS" =~ ^[1-9][0-9]*$ ]] || die "up: --gpus needs a positive whole number (got '$GPUS')"
    ;;
  down)
    while [[ $# -gt 0 ]]; do case "$1" in
      --dry-run) DRY=1; shift ;;
      --force) FORCE=1; shift ;;
      -h|--help) usage down; exit 0 ;;
      --host) [[ $# -ge 2 ]] || die "$cmd: --host needs a value"; HOST="$2"; shift 2 ;;
      -*) die "down: unknown option $1 (see: bash h200/remote_dev.sh down --help)" ;;
      *) [[ -z "$HOST" ]] || die "down: unexpected argument $1"; HOST="$1"; shift ;;
    esac; done
    ;;
  status)
    while [[ $# -gt 0 ]]; do case "$1" in
      --dry-run) DRY=1; shift ;;
      -h|--help) usage status; exit 0 ;;
      --host) [[ $# -ge 2 ]] || die "$cmd: --host needs a value"; HOST="$2"; shift 2 ;;
      -*) die "status: unknown option $1 (see: bash h200/remote_dev.sh status --help)" ;;
      *) [[ -z "$HOST" ]] || die "status: unexpected argument $1"; HOST="$1"; shift ;;
    esac; done
    ;;
  sync)
    while [[ $# -gt 0 ]]; do case "$1" in
      --dry-run) DRY=1; shift ;;
      -h|--help) usage sync; exit 0 ;;
      --host) [[ $# -ge 2 ]] || die "$cmd: --host needs a value"; HOST="$2"; shift 2 ;;
      -*) die "sync: unknown option $1 (see: bash h200/remote_dev.sh sync --help)" ;;
      *) if [[ -z "$HOST" && ${#PATHS[@]} -eq 0 ]] && looks_host "$1"; then HOST="$1"; shift
         else PATHS+=("$1"); shift; fi ;;
    esac; done
    ;;
  fetch)
    while [[ $# -gt 0 ]]; do case "$1" in
      --dry-run) DRY=1; shift ;;
      -h|--help) usage fetch; exit 0 ;;
      --host) [[ $# -ge 2 ]] || die "$cmd: --host needs a value"; HOST="$2"; shift 2 ;;
      -*) die "fetch: unknown option $1 (see: bash h200/remote_dev.sh fetch --help)" ;;
      *) if [[ -z "$HOST" && -z "$REL" ]] && looks_host "$1"; then HOST="$1"; shift
         elif [[ -z "$REL" ]]; then REL="$1"; shift
         elif [[ -z "$DEST" ]]; then DEST="$1"; shift
         else die "fetch: unexpected argument $1"; fi ;;
    esac; done
    [[ -n "$REL" ]] || die "fetch needs a repo-relative path (see: bash h200/remote_dev.sh fetch --help)"
    [[ "$REL" == /* || "$REL" == ..* ]] && die "fetch: '$REL' must be relative to the repo (h200/results/... or similar)"
    ;;
  run)
    while [[ $# -gt 0 ]]; do case "$1" in
      --dry-run) DRY=1; shift ;;
      --timeout) [[ $# -ge 2 ]] || die "run: --timeout needs a value"; TIMEOUT="$2"; shift 2 ;;
      --timeout=*) TIMEOUT="${1#*=}"; shift ;;
      --env) [[ $# -ge 2 && "$2" == *=* ]] || die "run: --env needs K=V"; ENVS+=("$2"); shift 2 ;;
      --env=*) [[ "${1#*=}" == *=* ]] || die "run: --env needs K=V"; ENVS+=("${1#*=}"); shift ;;
      --shared) LANE=s; shift ;;
      --cpu) LANE=cpu; shift ;;
      --gpu) [[ $# -ge 2 && -n "$2" ]] || die "$cmd: --gpu needs a value (any, 3, 0-3, all)"; GPUSPEC="$2"; shift 2 ;;
      --gpu=*) GPUSPEC="${1#*=}"; shift ;;
      -h|--help) usage run; exit 0 ;;
      --host) [[ $# -ge 2 ]] || die "$cmd: --host needs a value"; HOST="$2"; shift 2 ;;
      --) shift; RCMD=("$@"); break ;;
      -*) die "run: unknown option $1 (see: bash h200/remote_dev.sh run --help)" ;;
      *) [[ -z "$HOST" ]] || die "run: put the command after '--' (e.g. run $HOST -- python3 h200/judge_replica.py ...)"
         HOST="$1"; shift ;;
    esac; done
    (( ${#RCMD[@]} )) || die "run needs a command after '--' (see: bash h200/remote_dev.sh run --help)"
    if [[ -n "$TIMEOUT" && ! "$TIMEOUT" =~ ^[0-9]+[smhd]?$ ]]; then die "run: --timeout needs seconds (90, 5m, 1h)"; fi
    gpu_spec_check "$cmd" "$GPUSPEC"
    ;;
  queue)
    while [[ $# -gt 0 ]]; do case "$1" in
      --dry-run) DRY=1; shift ;;
      --timeout) [[ $# -ge 2 ]] || die "queue: --timeout needs a value"; TIMEOUT="$2"; shift 2 ;;
      --timeout=*) TIMEOUT="${1#*=}"; shift ;;
      --env) [[ $# -ge 2 && "$2" == *=* ]] || die "queue: --env needs K=V"; ENVS+=("$2"); shift 2 ;;
      --env=*) [[ "${1#*=}" == *=* ]] || die "queue: --env needs K=V"; ENVS+=("${1#*=}"); shift ;;
      --label) [[ $# -ge 2 && -n "$2" ]] || die "queue: --label needs a value"; LABEL="$2"; shift 2 ;;
      --label=*) LABEL="${1#*=}"; shift ;;
      --shared) LANE=s; shift ;;
      --cpu) LANE=cpu; shift ;;
      --gpu) [[ $# -ge 2 && -n "$2" ]] || die "queue: --gpu needs a value (any, 3, 0-3, all)"; GPUSPEC="$2"; shift 2 ;;
      --gpu=*) GPUSPEC="${1#*=}"; shift ;;
      --after-ok) [[ $# -ge 2 && -n "$2" ]] || die "queue: --after-ok needs a job id"; ENVS+=("OKC_AFTER_OK=$2"); shift 2 ;;
      --after-ok=*) [[ -n "${1#*=}" ]] || die "queue: --after-ok needs a job id"; ENVS+=("OKC_AFTER_OK=${1#*=}"); shift ;;
      -h|--help) usage queue; exit 0 ;;
      --host) [[ $# -ge 2 ]] || die "$cmd: --host needs a value"; HOST="$2"; shift 2 ;;
      --) shift; RCMD=("$@"); break ;;
      -*) die "queue: unknown option $1 (see: bash h200/remote_dev.sh queue --help)" ;;
      *) [[ -z "$HOST" ]] || die "queue: put the command after '--' (e.g. queue $HOST -- python3 h200/judge_replica.py ...)"
         HOST="$1"; shift ;;
    esac; done
    (( ${#RCMD[@]} )) || die "queue needs a command after '--' (see: bash h200/remote_dev.sh queue --help)"
    if [[ -n "$TIMEOUT" && ! "$TIMEOUT" =~ ^[0-9]+[smhd]?$ ]]; then die "queue: --timeout needs seconds (90, 5m, 1h)"; fi
    gpu_spec_check "$cmd" "$GPUSPEC"
    LABEL="$(printf '%s' "${LABEL:-$(basename "${RCMD[0]:-job}")}" | tr -c 'A-Za-z0-9_.-' '-' | cut -c1-24)"
    LABEL="${LABEL:-job}"
    ;;
  jobs)
    while [[ $# -gt 0 ]]; do case "$1" in
      --dry-run) DRY=1; shift ;;
      --all) ALL=1; shift ;;
      -h|--help) usage jobs; exit 0 ;;
      --host) [[ $# -ge 2 ]] || die "$cmd: --host needs a value"; HOST="$2"; shift 2 ;;
      -*) die "jobs: unknown option $1 (see: bash h200/remote_dev.sh jobs --help)" ;;
      *) [[ -z "$HOST" ]] || die "jobs: unexpected argument $1 (a job id belongs to: wait/log/cancel)"; HOST="$1"; shift ;;
    esac; done
    ;;
  wait)
    while [[ $# -gt 0 ]]; do case "$1" in
      --dry-run) DRY=1; shift ;;
      --timeout) [[ $# -ge 2 ]] || die "wait: --timeout needs a value"; TIMEOUT="$2"; shift 2 ;;
      --timeout=*) TIMEOUT="${1#*=}"; shift ;;
      -h|--help) usage wait; exit 0 ;;
      --host) [[ $# -ge 2 ]] || die "$cmd: --host needs a value"; HOST="$2"; shift 2 ;;
      -*) die "wait: unknown option $1 (see: bash h200/remote_dev.sh wait --help)" ;;
      *) if [[ -z "$HOST" && -z "$JOBARG" ]] && looks_host "$1"; then HOST="$1"; shift
         elif [[ -z "$JOBARG" ]]; then JOBARG="$1"; shift
         else die "wait: unexpected argument $1"; fi ;;
    esac; done
    [[ -n "$JOBARG" ]] || die "wait needs a job id (see: bash h200/remote_dev.sh jobs)"
    TIMEOUT="${TIMEOUT:-0}"
    [[ "$TIMEOUT" =~ ^[0-9]+$ ]] || die "wait: --timeout needs whole seconds"
    ;;
  log)
    while [[ $# -gt 0 ]]; do case "$1" in
      --dry-run) DRY=1; shift ;;
      --tail) [[ $# -ge 2 ]] || die "log: --tail needs a number"; TAIL="$2"; shift 2 ;;
      --tail=*) TAIL="${1#*=}"; shift ;;
      -h|--help) usage log; exit 0 ;;
      --host) [[ $# -ge 2 ]] || die "$cmd: --host needs a value"; HOST="$2"; shift 2 ;;
      -*) die "log: unknown option $1 (see: bash h200/remote_dev.sh log --help)" ;;
      *) if [[ -z "$HOST" && -z "$JOBARG" ]] && looks_host "$1"; then HOST="$1"; shift
         elif [[ -z "$JOBARG" ]]; then JOBARG="$1"; shift
         else die "log: unexpected argument $1"; fi ;;
    esac; done
    [[ -n "$JOBARG" ]] || die "log needs a job id (see: bash h200/remote_dev.sh jobs)"
    [[ "$TAIL" =~ ^[0-9]+$ ]] || die "log: --tail needs a whole number (0 = everything)"
    ;;
  cancel)
    while [[ $# -gt 0 ]]; do case "$1" in
      --dry-run) DRY=1; shift ;;
      --force) FORCE=1; shift ;;
      -h|--help) usage cancel; exit 0 ;;
      --host) [[ $# -ge 2 ]] || die "$cmd: --host needs a value"; HOST="$2"; shift 2 ;;
      -*) die "cancel: unknown option $1 (see: bash h200/remote_dev.sh cancel --help)" ;;
      *) if [[ -z "$HOST" && -z "$JOBARG" ]] && looks_host "$1"; then HOST="$1"; shift
         elif [[ -z "$JOBARG" ]]; then JOBARG="$1"; shift
         else die "cancel: unexpected argument $1"; fi ;;
    esac; done
    [[ -n "$JOBARG" ]] || die "cancel needs a job id (see: bash h200/remote_dev.sh jobs)"
    ;;
esac
HOST="${HOST:-okc-h200}"
if [[ "$LOCAL" != 1 && "$HOST" == localhost ]]; then LOCAL=1; fi
WAIT="${OKC_DEV_LOCK_WAIT:-0}"
[[ "$WAIT" =~ ^[0-9]+$ ]] || die "OKC_DEV_LOCK_WAIT needs whole seconds (0 = wait forever)"
# the VM-side repo: default $HOME/MuseSparkKernelChallenge (expanded on the VM); with OKC_DEV_LOCAL=1, this checkout
RREPO=""
[[ "$LOCAL" == 1 ]] && RREPO="$REPO"

sync_repo() {  # the whole repo, rental_start.sh's way
  local -a rs=(rsync -az)
  [[ $DRY == 1 ]] && rs+=(-n)
  rs+=(-e "$RSH_STR" --delete "${EXCLUDES[@]}" "$REPO/" "$HOST:$REPO_DIR/")
  run_it "${rs[@]}"; local rc=$?
  # rc 24 = "some source files vanished before they could be transferred": a file deleted locally during the copy (e.g. a git
  # tmp_pack from a concurrent commit / push; window C start 2026-10-31 06:53Z failed on exactly that). Everything that still
  # exists was copied, so it is not a sync failure. Every other non-zero rc stays fatal.
  if [[ $rc == 24 ]]; then echo "[remote_dev] rsync rc 24 (source files vanished during the copy, e.g. git temp packs): treated as OK" >&2; rc=0; fi
  return $rc
}

case "$cmd" in
  # --- up --------------------------------------------------------------------------------------------------------
  up)
    BODY="$(cat <<'EOS'
set -uo pipefail
IMAGE="$1" NAME="$2" FORCE="$3" REPOARG="${4:-}" STATEARG="${5:-}" WANTGPUS="${6:-}"
REPO="${REPOARG:-$HOME/MuseSparkKernelChallenge}"
STATE="${STATEARG:-$HOME/okc_dev}"
mkdir -p "$STATE"
SUDO=(); [[ $(id -u) -ne 0 ]] && { command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null && SUDO=(sudo -n); }
log() { echo "[remote_dev $(date -u +%H:%M:%S)] $*"; }
fatal() { echo "FATAL:   $*" >&2; echo "VERDICT: FATAL"; exit 2; }
docker_cmd() {  # as setup.sh / go.sh: "docker" or "sudo -n docker"
  if command -v docker >/dev/null 2>&1; then
    if docker info >/dev/null 2>&1; then echo "docker"; return; fi
    if [[ ${#SUDO[@]} -gt 0 ]] && "${SUDO[@]}" docker info >/dev/null 2>&1; then echo "sudo -n docker"; return; fi
  fi
}
log "host checks on $(hostname) (repo $REPO, container $NAME)"

# 1) whole H200 SXM: the judge's GPU (NVL / other / MIG -> timings are not comparable)
GPU="$(nvidia-smi --query-gpu=name,mig.mode.current --format=csv,noheader 2>&1 | head -1)"
echo "gpu:     ${GPU:-nvidia-smi shows nothing}"
[[ -n "$GPU" && "$GPU" != *rror* ]] || fatal "nvidia-smi shows no GPU here"
NGPU="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')"
if [[ "$GPU" != *H200* || "$GPU" == *NVL* || "$GPU" == *", Enabled"* ]]; then
  [[ "$FORCE" == 1 ]] || fatal "GPU is '$GPU', not a whole H200 SXM (--force: plumbing/profiling only)"
  log "WARN --force: GPU is '$GPU', timings will not be judge-comparable"
fi
# 1b) GPU lanes: N=1 (default) is the single-lock queue of RUNBOOK §10a; N>1 is one lock per GPU
if [[ -n "$WANTGPUS" ]]; then
  [[ "$WANTGPUS" =~ ^[1-9][0-9]*$ ]] || fatal "--gpus '$WANTGPUS' is not a positive whole number"
  if [[ "$WANTGPUS" != "$NGPU" ]]; then
    [[ "$FORCE" == 1 ]] || fatal "--gpus $WANTGPUS but nvidia-smi lists $NGPU GPU(s) (--force to accept)"
    log "WARN --force: --gpus $WANTGPUS with $NGPU visible GPU(s)"
  fi
  if [[ "$WANTGPUS" == 1 ]]; then rm -f "$STATE/gpus"; else printf '%s\n' "$WANTGPUS" >"$STATE/gpus"; fi
fi
GPUSFILE="$(cat "$STATE/gpus" 2>/dev/null || true)"
echo "gpus:    ${NGPU} visible, queue lanes: ${GPUSFILE:-1}$([[ "${GPUSFILE:-1}" == 1 ]] && echo ' (single lock, RUNBOOK §10a)' || echo " (one lock per GPU: $STATE/run-gpu<i>.lock)")"

# 2) passwordless sudo (clock lock, DCGM units) - rental_start.sh refuses without it
if [[ $(id -u) -ne 0 ]]; then
  [[ ${#SUDO[@]} -gt 0 ]] || fatal "no passwordless sudo for $(id -un) (cloud-init: sudo: ALL=(ALL) NOPASSWD:ALL)"
fi
echo "sudo:    ${SUDO[*]:-root, no sudo needed}"

# 3) docker + rsync
DOCKER=(); read -ra DOCKER <<<"$(docker_cmd)"
[[ ${#DOCKER[@]} -gt 0 ]] || fatal "docker not usable (neither 'docker' nor 'sudo -n docker')"
echo "docker:  ${DOCKER[*]}"
command -v rsync >/dev/null 2>&1 || fatal "no rsync on the VM: sudo apt-get install -y rsync"

# 4) clock lock, as env_probe.py --lock-clocks (setup.sh --host --lock-clocks): persistence, SM 1980 MHz, mem 3201 MHz
if "${SUDO[@]}" nvidia-smi -pm 1 >>"$STATE/clock.log" 2>&1; then log "nvidia-smi -pm 1 (persistence mode)"
else log "nvidia-smi -pm 1 failed (not fatal)"; fi
if "${SUDO[@]}" nvidia-smi -lgc 1980,1980 >"$STATE/lgc.out" 2>&1 && ! grep -qi "not" "$STATE/lgc.out"; then
  echo "lgc 1980,1980 (and lmc 3201,3201) applied $(date -u +%FT%TZ)" >"$STATE/clock_lock"
  log "SM clocks locked to 1980 MHz"
else
  rm -f "$STATE/clock_lock"
  log "SM clock lock FAILED (timings will drift): $(tail -2 "$STATE/lgc.out" 2>/dev/null | tr '\n' ' ')"
fi
if "${SUDO[@]}" nvidia-smi -lmc 3201,3201 >>"$STATE/clock.log" 2>&1; then log "memory clock locked to 3201 MHz"
else log "nvidia-smi -lmc 3201,3201 failed (not fatal)"; fi

# 5) DCGM / monitoring agents hold the profiling counters (ncu: resource unavailable) and sample the GPU during
#    timings. Exactly setup.sh --stop-agents: pause a standalone hostengine, then stop the systemd units of processes
#    that have libdcgm loaded; the list goes to $STATE/stopped_agents.txt for `down` to restart.
if command -v dcgmi >/dev/null 2>&1; then
  if "${SUDO[@]}" dcgmi profile --pause >>"$STATE/dcgm.log" 2>&1; then log "paused DCGM profiling (dcgmi profile --pause)"
  else log "dcgmi profile --pause failed (no standalone hostengine running?)"; fi
fi
DCGM_PIDS="$("${SUDO[@]}" bash -c 'grep -l libdcgm /proc/[0-9]*/maps 2>/dev/null' | awk -F/ '{print $3}' | sort -u | tr '\n' ' ')"
if [[ -n "${DCGM_PIDS// /}" ]]; then
  rm -f "$STATE/dcgm_users.txt"
  for pid in $DCGM_PIDS; do
    u="$(ps -o unit= -p "$pid" 2>/dev/null | tr -d ' ')"
    log "DCGM user: pid $pid $(ps -o comm= -p "$pid" 2>/dev/null) unit=${u:-?}"
    echo "$pid ${u:-?} $(ps -o args= -p "$pid" 2>/dev/null | cut -c1-150)" >>"$STATE/dcgm_users.txt"
  done
  for u in $(awk '{print $2}' "$STATE/dcgm_users.txt" | grep -E '\.service$' | sort -u); do
    case "$u" in user@*|session-*|ssh*|systemd-*|*getty*|cloud-init*|containerd*|docker*|nvidia-persistenced*|nvidia-fabricmanager*)
      log "not stopping $u (libdcgm loaded, but not a monitoring unit)"; continue ;; esac
    if ! grep -qiE 'dcgm|hostengine|monitor|observ|agent|exporter|telemetry|metric|otel|telegraf|prometheus|nebius' <<<"$u"; then
      log "not stopping $u (libdcgm loaded; name does not look like a monitoring unit)"; continue
    fi
    if "${SUDO[@]}" systemctl stop "$u" 2>>"$STATE/dcgm.log"; then
      log "stopped $u (restart: sudo systemctl start $u; 'down' does it for you)"; echo "$u" >>"$STATE/stopped_agents.txt"
    else log "could not stop $u"; fi
  done
else
  log "no process has libdcgm loaded (no DCGM / monitoring agent to stop)"
fi

# 6) the judge image should already be on the disk (the rental pulls it once)
if ! "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null 2>&1; then
  log "WARN judge image $IMAGE is not on this VM yet: docker run will pull it (~24 GB) and take a while"
fi
echo "VERDICT: OK"
EOS
)"
    log "1/3 host checks, clock lock + DCGM on $HOST"
    uargs=("$IMAGE" "$NAME" "$FORCE")
    [[ -n "$RREPO" || -n "$STATE" ]] && uargs+=("$RREPO" "$STATE")
    uargs+=("$GPUS")
    ssh_script "${uargs[@]}"
    rc=$?
    if [[ $rc -eq 2 ]]; then die "a host check failed (the FATAL line above): fix it (or up --force), then retry"; fi
    if [[ $rc -ne 0 && $rc -ne 255 ]]; then log "host checks ended with rc=$rc"; fi
    if [[ $rc -eq 255 ]]; then die "ssh to $HOST failed (rc 255): is the VM up? key $KEY? alias from h200/ssh_setup.sh?"; fi
    log "2/3 rsync the repo (no venvs, no local results)"
    if [[ "$LOCAL" == 1 ]]; then log "local mode: no rsync, the repo here is the one that runs"
    else sync_repo || die "rsync failed"; fi
    BODY="$(cat <<'EOS'
set -uo pipefail
IMAGE="$1" NAME="$2" PRIV="$3" REPOARG="${4:-}" STATEARG="${5:-}"
REPO="${REPOARG:-$HOME/MuseSparkKernelChallenge}"
STATE="${STATEARG:-$HOME/okc_dev}"
CACHE="$REPO/h200/results/.cache"
SUDO=(); [[ $(id -u) -ne 0 ]] && sudo -n true 2>/dev/null && SUDO=(sudo -n)
DOCKER=()  # as setup.sh / go.sh: "docker" or "sudo -n docker"
if command -v docker >/dev/null 2>&1; then
  if docker info >/dev/null 2>&1; then DOCKER=(docker)
  elif "${SUDO[@]}" docker info >/dev/null 2>&1; then DOCKER=(sudo -n docker); fi
fi
[[ ${#DOCKER[@]} -gt 0 ]] || { echo "FATAL:   docker not usable on $(hostname)" >&2; exit 2; }
log() { echo "[remote_dev $(date -u +%H:%M:%S)] $*"; }
mkdir -p "$STATE" "$CACHE"
STATE_RUN="$("${DOCKER[@]}" inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)"
if [[ "$STATE_RUN" == "true" ]]; then
  log "container $NAME is already running: reusing it (its mounts are the ones it was started with)"
else
  if [[ -n "$STATE_RUN" ]]; then log "removing stopped container $NAME"; "${DOCKER[@]}" rm -f "$NAME" >/dev/null 2>&1; fi
  mkdir -p "$CACHE/triton" "$CACHE/torch_ext" "$CACHE/tmp" "$CACHE/home_cache"
  MOUNTS=(-v "$REPO:$REPO" -v "$CACHE:/okc_cache")
  ENVS=(-e PYTHONUNBUFFERED=1 -e TRITON_CACHE_DIR=/okc_cache/triton -e TORCH_EXTENSIONS_DIR=/okc_cache/torch_ext
        -e TMPDIR=/okc_cache/tmp -e OKC_HOME_CACHE=/okc_cache/home_cache)
  for d in /opt/nvidia/nsight-compute /opt/nvidia/nsight-systems; do [[ -d "$d" ]] && MOUNTS+=(-v "$d:$d:ro"); done
  HNCU="$(ls -d /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | sort -V | tail -1)"
  [[ -n "$HNCU" ]] && ENVS+=(-e "OKC_NCU=$HNCU")
  HNSYS="$(ls -d /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | sort -V | tail -1)"
  [[ -n "$HNSYS" ]] && ENVS+=(-e "OKC_NSYS=$HNSYS")
  CAPS=(--privileged); [[ "$PRIV" == 0 ]] && CAPS=(--cap-add SYS_ADMIN)
  log "docker run -d --name $NAME --gpus all ${CAPS[*]} ... $IMAGE sleep infinity"
  "${DOCKER[@]}" run -d --name "$NAME" --gpus all "${CAPS[@]}" --ipc=host --ulimit memlock=-1 \
      "${MOUNTS[@]}" "${ENVS[@]}" -w "$REPO" "$IMAGE" sleep infinity >/dev/null
  rc=$?
  if [[ $rc -eq 125 || $rc -eq 126 || $rc -eq 127 ]]; then
    log "docker run failed (rc=$rc; nvidia-container-toolkit missing?): retrying with --runtime=nvidia"
    "${DOCKER[@]}" run -d --name "$NAME" --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all "${CAPS[@]}" --ipc=host \
        "${MOUNTS[@]}" "${ENVS[@]}" -w "$REPO" "$IMAGE" sleep infinity >/dev/null || { echo "FATAL: docker run failed"; exit 2; }
  elif [[ $rc -ne 0 ]]; then
    echo "FATAL:   docker run failed (rc=$rc): $("${DOCKER[@]}" logs --tail 3 "$NAME" 2>&1 | tr '\n' ' ')" >&2; exit 2
  fi
fi
GPU_IN="$("${DOCKER[@]}" exec "$NAME" nvidia-smi --query-gpu=name --format=csv,noheader 2>&1 | head -1)"
[[ "$GPU_IN" == *H200* ]] || log "WARN nvidia-smi inside $NAME: ${GPU_IN:-no output}"
MISSING="$("${DOCKER[@]}" exec "$NAME" sh -c 'for t in timeout python3 flock; do command -v $t >/dev/null || printf "%s " $t; done' 2>/dev/null)"
[[ -n "$MISSING" ]] && log "WARN missing in the container: $MISSING"
CLK="$(nvidia-smi --query-gpu=clocks.sm --format=csv,noheader 2>/dev/null | head -1 | tr -dc '0-9.')"
MAX="$(nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader 2>/dev/null | head -1 | tr -dc '0-9.')"
# the FIFO worker: started here so the first queued job never pays for it, stopped by `down`
@@LIB@@
# clock gate (h200/clock_gate.sh, KernelLab + T3 2026-10-29): read the lock back from the driver. A low idle read gets
# a loaded readback inside $NAME, under the run lock so it never runs next to a timing job (a busy lock skips the
# gate). A FAIL re-applies the lock once and reads again. First rollout: a FAIL is loud (here, $STATE/clock_gate,
# `status`) but does not stop `up`: A/B ratios stay valid, absolute timings are then not judge-comparable.
GATE="$REPO/h200/clock_gate.sh" GRC=""
gate_run() {  # -> the gate's rc (0 PASS, 2 UNREADABLE, 3 FAIL), 75 when the run lock is busy
  # </dev/null: this body is read by `bash -s` from stdin, so nothing it starts may read stdin
  flock -x -n -E 75 "$LOCK" bash "$GATE" --state "$STATE" --container "$NAME" --docker "${DOCKER[*]}" </dev/null 2>&1 \
    | sed 's/^/[clock_gate] /'
  return "${PIPESTATUS[0]}"
}
# a skipped gate replaces the old verdict, so `status` never shows a stale PASS (KernelLab zw B)
gate_skip() { log "$1"; echo "CLOCK_GATE SKIPPED $(date -u +%FT%TZ) $(hostname): $1" >"$STATE/clock_gate"; }
if [[ ! -f "$GATE" ]]; then gate_skip "WARN $GATE is missing on the VM: clock lock not read back"
elif (( GPUS != 1 )); then gate_skip "clock gate skipped: $GPUS GPU lanes (the loaded readback covers one GPU)"
else
  gate_run; GRC=$?
  if [[ $GRC == 3 ]]; then
    log "clock gate FAIL: re-applying -lgc 1980,1980 / -lmc 3201,3201 once, then reading back again"
    "${SUDO[@]}" nvidia-smi -lgc 1980,1980 >>"$STATE/clock.log" 2>&1
    "${SUDO[@]}" nvidia-smi -lmc 3201,3201 >>"$STATE/clock.log" 2>&1
    gate_run; GRC=$?
  fi
  case $GRC in
    0) ;;
    75) log "clock gate skipped: a job holds the run lock (last: $(cat "$STATE/clock_gate" 2>/dev/null || echo none))" ;;
    *) log "WARN clock gate rc=$GRC: $(cat "$STATE/clock_gate" 2>/dev/null || echo 'no verdict line') (absolute timings are not judge-comparable)" ;;
  esac
fi
GATE_V="$(awk '{print $2}' "$STATE/clock_gate" 2>/dev/null)"
[[ $GRC == 75 ]] && GATE_V="${GATE_V:-none}(skipped)"
worker_start || true
printf 'STATUS %s up on %s: container running (%s), GPU %s, SM clock %s / %s MHz, clock gate %s, repo %s, caches %s; next: bash h200/remote_dev.sh run -- python3 h200/judge_replica.py FILE --problem P\n' \
  "$NAME" "$(hostname)" "$IMAGE" "${GPU_IN:-?}" "${CLK:-?}" "${MAX:-?}" "${GATE_V:-?}" "$REPO" "$CACHE"
EOS
)"
    BODY="${BODY//@@LIB@@/$LIB_ESC}"
    log "3/3 container $NAME"
    uargs=("$IMAGE" "$NAME" "$PRIV")
    [[ -n "$RREPO" || -n "$STATE" ]] && uargs+=("$RREPO" "$STATE")
    ssh_script "${uargs[@]}"
    exit $?
    ;;

  # --- sync ------------------------------------------------------------------------------------------------------
  sync)
    [[ "$LOCAL" == 1 ]] && die "sync needs a remote HOST (OKC_DEV_LOCAL=1 runs the VM half here)"
    if (( ${#PATHS[@]} == 0 )); then
      log "rsync the whole repo -> $HOST:$REPO_DIR/ (--delete; no venvs, no local results)"
      sync_repo || die "rsync failed"
    else
      for p in "${PATHS[@]}"; do [[ -e "$REPO/$p" ]] || die "no such path in the repo: $p"; done
      sargs=(rsync -az)
      [[ $DRY == 1 ]] && sargs+=(-n)
      sargs+=(-R -e "$RSH_STR" "${PATHS[@]}" "$HOST:$REPO_DIR/")
      log "rsync ${PATHS[*]} -> $HOST:$REPO_DIR/ (no --delete)"
      ( cd "$REPO" && run_it "${sargs[@]}" ) || die "rsync failed"
    fi
    ;;

  # --- run -------------------------------------------------------------------------------------------------------
  run)
    BODY="$(cat <<'EOS'
set -uo pipefail
REPOARG="$1" STATEARG="$2" NAME="$3" TIMEOUT="$4" WAIT="$5" LANE="$6" GPUSPEC="$7" NENV="$8"
shift 8
EXEC_ENVS=()
for ((i = 0; i < NENV; i++)); do EXEC_ENVS+=(-e "$1"); shift; done
(( $# > 0 )) || { echo "[remote_dev] run: no command" >&2; exit 1; }
CMD=("$@")
REPO="${REPOARG:-$HOME/MuseSparkKernelChallenge}"
STATE="${STATEARG:-$HOME/okc_dev}"
LOCK="$STATE/run.lock" LAST="$STATE/run.last" CACHE="$REPO/h200/results/.cache"
mkdir -p "$STATE"
@@LIB@@
DOCKER=()  # as setup.sh / go.sh: "docker" or "sudo -n docker"
if command -v docker >/dev/null 2>&1; then
  if docker info >/dev/null 2>&1; then DOCKER=(docker)
  elif sudo -n docker info >/dev/null 2>&1; then DOCKER=(sudo -n docker); fi
fi
[[ ${#DOCKER[@]} -gt 0 ]] || { echo "[remote_dev] docker not usable on $(hostname)" >&2; exit 97; }
if ! "${DOCKER[@]}" inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null | grep -qx true; then
  echo "[remote_dev] container $NAME is not running on $(hostname): bash h200/remote_dev.sh up" >&2
  exit 97
fi
cd "$REPO" || { echo "[remote_dev] no repo at $REPO on $(hostname)" >&2; exit 97; }
# lanes: x = exclusive (timing / ncu / nsys, the default), s = shared (correctness only), cpu = no GPU lock (builds)
FLAGS=(-x); [[ "$LANE" == s ]] && FLAGS=(-s)
SEEN=""    # the lane(s) taken, for CUDA_VISIBLE_DEVICES and $LAST
holder() { lslocks --raw --output COMMAND,PID,MODE,PATH 2>/dev/null | awk -v p="$1" '$4 == p {print "pid " $2 " (" $1 ", " ($3 == "READ" ? "shared" : "exclusive") ")"; exit}'; }
if [[ "$LANE" == cpu ]]; then
  echo "[remote_dev] --cpu: no GPU lock (build only: do not launch timed kernels)" >&2
elif ! command -v flock >/dev/null 2>&1; then
  echo "[remote_dev] WARN no flock on $(hostname) (util-linux): running WITHOUT the GPU lock" >&2
elif (( GPUS == 1 )); then
  # --- the single GPU (RUNBOOK §10a): one lock, no CUDA_VISIBLE_DEVICES -------------------------------------------
  exec 9>"$LOCK"
  if ! flock -n "${FLAGS[@]}" 9 2>/dev/null; then
    echo "[remote_dev] waiting for the GPU run lock ($([[ "$LANE" == s ]] && echo shared || echo exclusive); $(hostname):$LOCK) ..." >&2
    echo "[remote_dev] held by: $(holder "$LOCK")" >&2
    echo "[remote_dev] last run: $(head -1 "$LAST" 2>/dev/null)" >&2
    if [[ "$WAIT" != 0 ]]; then
      flock -w "$WAIT" "${FLAGS[@]}" 9 || { echo "[remote_dev] still held after ${WAIT}s (OKC_DEV_LOCK_WAIT): giving up" >&2; exit 98; }
    else
      flock "${FLAGS[@]}" 9
    fi
  fi
else
  # --- N lanes: take the requested GPU lane(s); "any" waits for the first free one ---------------------------------
  SPEC="${GPUSPEC:-any}"
  pick_one() {  # 0 with SEEN=<lane> when some lane was taken
    local i
    for ((i = 0; i < GPUS; i++)); do
      exec 9>"$(gpu_path "$i")"
      if flock -n "${FLAGS[@]}" 9 2>/dev/null; then SEEN="$i"; return 0; fi
      exec 9>&-
    done
    return 1
  }
  if [[ "$SPEC" == any ]]; then
    if ! pick_one; then
      echo "[remote_dev] waiting for a free GPU lane ($([[ "$LANE" == s ]] && echo shared || echo exclusive); $(hostname):$STATE/run-gpu*.lock) ..." >&2
      echo "[remote_dev] last run: $(head -1 "$LAST" 2>/dev/null)" >&2
      T_WAIT=0
      until pick_one; do
        sleep 2; T_WAIT=$((T_WAIT + 2))
        if [[ "$WAIT" != 0 ]] && (( T_WAIT >= WAIT )); then
          echo "[remote_dev] no free lane after ${WAIT}s (OKC_DEV_LOCK_WAIT): giving up" >&2; exit 98
        fi
      done
    fi
  else
    WANT="$(gpu_spec_list "$SPEC")" || { echo "[remote_dev] run: bad --gpu '$SPEC'" >&2; exit 2; }
    N=0
    for g in $WANT; do
      (( g < GPUS )) || { echo "[remote_dev] run: --gpu $g but the queue has $GPUS lanes" >&2; exit 2; }
      fd=$((30 + N))
      eval "exec ${fd}>\"\$(gpu_path $g)\""
      if ! flock -n "${FLAGS[@]}" "$fd" 2>/dev/null; then
        echo "[remote_dev] waiting for GPU lane $g ($(hostname):$STATE/run-gpu$g.lock; held by $(holder "$(gpu_path "$g")")) ..." >&2
        if [[ "$WAIT" != 0 ]]; then
          flock -w "$WAIT" "${FLAGS[@]}" "$fd" || { echo "[remote_dev] lane $g still held after ${WAIT}s: giving up" >&2; exit 98; }
        else
          flock "${FLAGS[@]}" "$fd"
        fi
      fi
      SEEN="${SEEN:+$SEEN,}$g"
      N=$((N + 1))
    done
  fi
  [[ -n "$SEEN" ]] && EXEC_ENVS+=(-e "CUDA_VISIBLE_DEVICES=$SEEN")
fi
# shellcheck disable=SC2034  # T0 is read by the trap below
T0=$(date +%s); RC=1
printf 'started %s host=%s pid=%s lane=%s gpu=%s cmd=%s\n' "$(date -u +%FT%TZ)" "$(hostname)" "$$" "$LANE" "${SEEN:-all}" "$(printf '%s ' "${CMD[@]}")" >"$LAST"
trap 'printf "finished %s rc=%s %ss\n" "$(date -u +%FT%TZ)" "$RC" "$(( $(date +%s) - T0 ))" >>"$LAST"' EXIT
# stale compile locks from a killed build (inside.sh clears them at every go.sh start): only with a single GPU lane,
# where nothing else can be building; with N lanes another lane's job is very likely building right now
if [[ "$LANE" == x ]] && (( GPUS == 1 )); then
  if [[ -d "$CACHE/torch_ext" ]]; then find "$CACHE/torch_ext" -maxdepth 3 -name lock -type f -delete 2>/dev/null; fi
  if [[ -d "$CACHE/tmp" ]]; then find "$CACHE/tmp" -mindepth 2 -maxdepth 3 -name lock -type f -delete 2>/dev/null; fi
fi
echo "[remote_dev] $(hostname):$REPO\$ docker exec $NAME ${CMD[*]}" >&2
if [[ -n "$TIMEOUT" ]]; then
  "${DOCKER[@]}" exec -w "$REPO" "${EXEC_ENVS[@]}" "$NAME" timeout -s TERM -k 10 "$TIMEOUT" "${CMD[@]}"
else
  "${DOCKER[@]}" exec -w "$REPO" "${EXEC_ENVS[@]}" "$NAME" "${CMD[@]}"
fi
RC=$?
if [[ -n "$TIMEOUT" ]]; then
  case $RC in 124|137|143) echo "[remote_dev] timed out (--timeout ${TIMEOUT}, rc=$RC): ${CMD[*]}" >&2 ;; esac
fi
exit $RC
EOS
)"
    BODY="${BODY//@@LIB@@/$LIB_ESC}"
    ssh_script "$RREPO" "$STATE" "$NAME" "$TIMEOUT" "$WAIT" "$LANE" "$GPUSPEC" "${#ENVS[@]}" "${ENVS[@]}" "${RCMD[@]}"
    rc=$?
    case $rc in
      97) die "the container is not running: run 'bash h200/remote_dev.sh up' first" ;;
      98) die "gave up waiting for the run lock (another agent's run holds it)" ;;
      255) [[ $LOCAL == 1 ]] || echo "remote_dev.sh: rc 255: ssh failed (is the VM up? key $KEY?) or the command exited 255" >&2 ;;
    esac
    exit $rc
    ;;

  # --- fetch -----------------------------------------------------------------------------------------------------
  fetch)
    [[ "$LOCAL" == 1 ]] && die "fetch needs a remote HOST (OKC_DEV_LOCAL=1 runs the VM half here)"
    if [[ -z "$DEST" ]]; then DEST="$H200/results/dev_$(date -u +%Y%m%d)"; fi
    if [[ $DRY == 1 ]]; then printf 'mkdir -p %s\n' "$(qq "$DEST")"; else mkdir -p "$DEST" || die "cannot create $DEST"; fi
    fargs=(rsync -az)
    [[ $DRY == 1 ]] && fargs+=(-n)
    fargs+=(-e "$RSH_STR" "$HOST:$REPO_DIR/${REL#./}" "$DEST/")
    run_it "${fargs[@]}" || die "rsync failed (does $REL exist on $HOST?)"
    [[ $DRY == 1 ]] || log "fetched $HOST:$REPO_DIR/$REL -> $DEST/$(basename "$REL")"
    ;;

  # --- down ------------------------------------------------------------------------------------------------------
  down)
    BODY="$(cat <<'EOS'
set -uo pipefail
NAME="$1" FORCE="$2" STATEARG="${3:-}"
STATE="${STATEARG:-$HOME/okc_dev}"
SUDO=(); [[ $(id -u) -ne 0 ]] && sudo -n true 2>/dev/null && SUDO=(sudo -n)
DOCKER=()  # as setup.sh / go.sh: "docker" or "sudo -n docker"
if command -v docker >/dev/null 2>&1; then
  if docker info >/dev/null 2>&1; then DOCKER=(docker)
  elif "${SUDO[@]}" docker info >/dev/null 2>&1; then DOCKER=(sudo -n docker); fi
fi
log() { echo "[remote_dev $(date -u +%H:%M:%S)] $*"; }
mkdir -p "$STATE"
@@LIB@@
# 0) never tear down under a running job unless --force. The worker stops only after this check: a refused `down`
#    leaves the session exactly as it was.
if command -v flock >/dev/null 2>&1 && any_gpu_held; then
  [[ "$FORCE" == 1 ]] || { echo "remote_dev: a run is active (lane lock under $(hostname):$STATE): wait, or 'down --force'" >&2; exit 97; }
  log "WARN --force: a run is active, stopping the container kills it"
fi
worker_stop >&2 || true
if [[ "$(job_count queued)" != 0 ]]; then
  log "WARN $(job_count queued) job(s) still queued in $JOBS: they stay queued and run after the next 'up' (cancel ID: drop)"
fi
# 2) the container
if [[ -n "$("${DOCKER[@]}" inspect -f '{{.Name}}' "$NAME" 2>/dev/null)" ]]; then
  "${DOCKER[@]}" stop -t 15 "$NAME" >/dev/null && log "stopped container $NAME"
  "${DOCKER[@]}" rm -f "$NAME" >/dev/null 2>&1 && log "removed container $NAME (it is recreated by 'up')"
else
  log "container $NAME not present"
fi
# 3) clocks back to the driver's default range (up locked SM 1980 / mem 3201)
if "${SUDO[@]}" nvidia-smi -rgc >>"$STATE/clock.log" 2>&1; then log "nvidia-smi -rgc: SM clocks back to the default range"
else log "nvidia-smi -rgc failed (check: nvidia-smi -q -d CLOCK)"; fi
if "${SUDO[@]}" nvidia-smi -rmc >>"$STATE/clock.log" 2>&1; then log "nvidia-smi -rmc: memory clocks back to the default range"
else log "nvidia-smi -rmc failed (not fatal)"; fi
rm -f "$STATE/clock_lock"
# 4) the DCGM / monitoring units up stopped (setup.sh's stopped_agents.txt, kept here so it survives --delete)
if [[ -s "$STATE/stopped_agents.txt" ]]; then
  while read -r u; do
    [[ -n "$u" ]] || continue
    if "${SUDO[@]}" systemctl start "$u" 2>>"$STATE/dcgm.log"; then log "restarted $u"; else log "could not restart $u"; fi
  done <"$STATE/stopped_agents.txt"
  mv -f "$STATE/stopped_agents.txt" "$STATE/stopped_agents.restarted"
else
  log "no stopped DCGM / monitoring agents recorded (nothing to restart)"
fi
echo "NOTE:   the VM is still running and still billing. Only stopping (or deleting) it in the Nebius console/CLI ends that."
EOS
)"
    BODY="${BODY//@@LIB@@/$LIB_ESC}"
    dargs=("$NAME" "$FORCE")
    [[ -n "$STATE" ]] && dargs+=("$STATE")
    ssh_script "${dargs[@]}"
    rc=$?
    [[ $rc -eq 97 ]] && die "a run is active: wait for it, or 'down --force'"
    [[ $rc -eq 255 ]] && die "ssh to $HOST failed (rc 255): is the VM up?"
    exit $rc
    ;;

  # --- status ----------------------------------------------------------------------------------------------------
  status)
    BODY="$(cat <<'EOS'
set -uo pipefail
NAME="$1" REPOARG="${2:-}" STATEARG="${3:-}"
REPO="${REPOARG:-$HOME/MuseSparkKernelChallenge}"
STATE="${STATEARG:-$HOME/okc_dev}"
SUDO=(); [[ $(id -u) -ne 0 ]] && sudo -n true 2>/dev/null && SUDO=(sudo -n)
DOCKER=()  # as setup.sh / go.sh: "docker" or "sudo -n docker"
if command -v docker >/dev/null 2>&1; then
  if docker info >/dev/null 2>&1; then DOCKER=(docker)
  elif "${SUDO[@]}" docker info >/dev/null 2>&1; then DOCKER=(sudo -n docker); fi
fi
@@LIB@@
me="$(id -un)@$(hostname)"
echo "host:       $me ($(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1))"
info="$("${DOCKER[@]}" inspect -f '{{.State.Status}}|{{.Config.Image}}|{{.State.StartedAt}}' "$NAME" 2>/dev/null)"
if [[ -z "$info" ]]; then
  echo "container:  $NAME absent (bash h200/remote_dev.sh up)"
else
  IFS='|' read -r st img started <<<"$info"
  echo "container:  $NAME $st, image $img, started ${started%%.*}Z"
fi
echo "gpu:        $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.sm,clocks.max.sm --format=csv,noheader 2>/dev/null | head -1)"
if [[ -s "$STATE/clock_lock" ]]; then echo "clock lock: $(cat "$STATE/clock_lock")"
else echo "clock lock: none recorded (bash h200/remote_dev.sh up; unlocked clocks drift between runs)"; fi
if [[ -s "$STATE/clock_gate" ]]; then echo "clock gate: $(cat "$STATE/clock_gate")"
else echo "clock gate: none recorded (h200/clock_gate.sh runs in 'up')"; fi
if (( GPUS == 1 )); then
  echo "run lock:   $(gpu_lock_line 0) ($STATE/run.lock)"
  echo "lane:       $(lane_now)  (exclusive = timing / ncu / nsys, shared = correctness only, cpu = no GPU lock)"
else
  echo "gpu lanes:  $GPUS (one lock per GPU: $STATE/run-gpu<i>.lock)"
  for ((i = 0; i < GPUS; i++)); do echo "  gpu $i:     $(gpu_lock_line "$i")"; done
  echo "lane:       $(lane_now)  (each lane is exclusive; --shared still pairs on one lane)"
fi
if p="$(worker_pid)"; then
  echo "job worker: running (pid $p, log $JOBS/worker.log)"
else
  echo "job worker: not running (started by 'up' or the next 'queue')"
fi
echo "queue:      $(job_count queued) queued, $(job_count running) running, $(job_count done) done, $(job_count failed) failed, $(job_count cancelled) cancelled (bash h200/remote_dev.sh jobs)"
[[ -s "$STATE/run.last" ]] && sed 's/^/last run:   /' "$STATE/run.last"
PROCS="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | tr '\n' ';' | sed 's/;$//')"
echo "gpu procs:  ${PROCS:-none}"
if [[ -d "$REPO" ]]; then
  echo "repo:       $REPO ($(du -sh "$REPO" 2>/dev/null | cut -f1), h200/results/.cache $(du -sh "$REPO/h200/results/.cache" 2>/dev/null | cut -f1))"
else
  echo "repo:       $REPO MISSING (bash h200/remote_dev.sh up)"
fi
EOS
)"
    BODY="${BODY//@@LIB@@/$LIB_ESC}"
    if [[ $DRY == 1 ]]; then log "status of $HOST"; fi
    stargs=("$NAME")
    [[ -n "$RREPO" || -n "$STATE" ]] && stargs+=("$RREPO" "$STATE")
    ssh_script "${stargs[@]}"
    rc=$?
    [[ $rc -eq 255 ]] && die "ssh to $HOST failed (rc 255): is the VM up?"
    exit $rc
    ;;

  # --- queue -----------------------------------------------------------------------------------------------------
  queue)
    BODY="$(cat <<'EOS'
set -uo pipefail
REPOARG="$1" STATEARG="$2" NAME="$3" LANE="$4" LABEL="$5" TIMEOUT="$6" GPUSPEC="$7" NENV="$8"
shift 8
ENVPAIRS=()
for ((i = 0; i < NENV; i++)); do ENVPAIRS+=("$1"); shift; done
(( $# > 0 )) || { echo "[remote_dev] queue: no command" >&2; exit 1; }
REPO="${REPOARG:-$HOME/MuseSparkKernelChallenge}"
STATE="${STATEARG:-$HOME/okc_dev}"
DOCKER=()  # as setup.sh / go.sh: "docker" or "sudo -n docker"
if command -v docker >/dev/null 2>&1; then
  if docker info >/dev/null 2>&1; then DOCKER=(docker)
  elif sudo -n docker info >/dev/null 2>&1; then DOCKER=(sudo -n docker); fi
fi
mkdir -p "$STATE"
@@LIB@@
# 1) the id: monotonic, 0001-<label>, allocated under the enqueue lock (same lock `cancel` and the worker take)
exec 8>>"$ENQ"
flock -w 20 8 || { echo "[remote_dev] queue: cannot take $ENQ" >&2; exit 1; }
N="$(cat "$JOBS/seq" 2>/dev/null || true)"
[[ "$N" =~ ^[0-9]+$ ]] || N=0
# never reuse an existing id (a wiped seq file, or jobs left over from an earlier session)
MAXID=0
while IFS= read -r d; do
  X="${d##*/}"; X="${X%%-*}"
  [[ "$X" =~ ^[0-9]+$ ]] && (( 10#$X > MAXID )) && MAXID=$((10#$X))
done < <(job_dirs)
(( N < MAXID )) && N=$MAXID
N=$((N + 1)); printf '%s\n' "$N" >"$JOBS/seq"
ID="$(printf '%04d' "$N")-$LABEL"
D="$JOBS/$ID"
mkdir -p "$D"
printf '%s\n' "$LANE" >"$D/lane"
printf '%s\n' "$LABEL" >"$D/label"
printf '%s\n' "$TIMEOUT" >"$D/timeout"
printf '%s\n' "${GPUSPEC:-any}" >"$D/gpu"
printf '%s\n' "$(date -u +%FT%TZ)" >"$D/submitted"
printf '%s\n' "$@" >"$D/cmd"
if (( NENV > 0 )); then printf '%s\n' "${ENVPAIRS[@]}" >"$D/env"; fi
echo queued >"$D/state"
# where it stands: the queue as the enqueue lock sees it (before the worker can start anything)
POS=0; Q=0
while IFS= read -r d; do
  [[ "$(job_state "$d")" == queued ]] || continue
  Q=$((Q + 1)); [[ "$(basename "$d")" == "$ID" ]] && POS=$Q
done < <(job_dirs)
exec 8>&-
# 2) the worker must exist even if `up` never started it (this also rewrites worker.sh with the local version)
worker_start || true
if [[ ${#DOCKER[@]} -eq 0 ]] || ! "${DOCKER[@]}" inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null | grep -qx true; then
  echo "[remote_dev] WARN container $NAME is not running: $ID will fail with rc 97 (bash h200/remote_dev.sh up)" >&2
fi
echo "[remote_dev] queued $ID (lane $LANE, gpu ${GPUSPEC:-any}, position $POS of $Q queued)" >&2
printf '%s\n' "$ID"
EOS
)"
    BODY="${BODY//@@LIB@@/$LIB_ESC}"
    qargs=("$RREPO" "$STATE" "$NAME" "$LANE" "$LABEL" "$TIMEOUT" "$GPUSPEC" "${#ENVS[@]}" "${ENVS[@]}" "${RCMD[@]}")
    if [[ $DRY == 1 ]]; then log "queue on $HOST (nothing is queued by --dry-run)"; ssh_script "${qargs[@]}"; exit 0; fi
    qid="$(ssh_script "${qargs[@]}")"
    rc=$?
    if [[ $rc -eq 255 ]]; then die "ssh to $HOST failed (rc 255): is the VM up?"; fi
    [[ $rc -eq 0 && -n "$qid" ]] || die "queue failed (rc=$rc)"
    printf '%s\n' "$qid"
    ;;

  # --- jobs ------------------------------------------------------------------------------------------------------
  jobs)
    BODY="$(cat <<'EOS'
set -uo pipefail
NAME="$1" REPOARG="${2:-}" STATEARG="${3:-}" ALL="${4:-0}"
REPO="${REPOARG:-$HOME/MuseSparkKernelChallenge}"
STATE="${STATEARG:-$HOME/okc_dev}"
@@LIB@@
if p="$(worker_pid)"; then echo "worker:     running (pid $p, log $WLOG)"
else echo "worker:     not running (started by 'up' or the next 'queue')"; fi
echo "lane:       $(lane_now)"
if (( GPUS == 1 )); then
  echo "run lock:   $(lock_line)"
else
  for ((i = 0; i < GPUS; i++)); do echo "gpu $i:      $(gpu_lock_line "$i")"; done
fi
echo "queue:      $(job_count queued) queued, $(job_count running) running, $(job_count done) done, $(job_count failed) failed, $(job_count cancelled) cancelled"
echo ""
if (( GPUS > 1 )); then
  printf '%-22s %-10s %-7s %-6s %8s %4s %-4s %s\n' id state lane gpu duration pos rc label
else
  printf '%-22s %-10s %-7s %8s %4s %-4s %s\n' id state lane duration pos rc label
fi
FIN_TOTAL=$(( $(job_count done) + $(job_count failed) + $(job_count cancelled) ))
FIN_SEEN=0 POS=0 SHOWN=0
while IFS= read -r d; do
  ID="$(basename "$d")"; ST="$(job_state "$d")"; LN="$(job_lane "$d")"
  case "$LN" in s) LN=shared ;; cpu) LN=cpu ;; *) LN=excl ;; esac
  if [[ "$ST" != queued && "$ST" != running && "$ALL" != 1 ]]; then
    FIN_SEEN=$((FIN_SEEN + 1))
    (( FIN_SEEN <= FIN_TOTAL - 15 )) && continue
  fi
  P="-"; [[ "$ST" == queued ]] && { POS=$((POS + 1)); P="$POS"; }
  T0="$(cat "$d/_t0" 2>/dev/null || true)"; T1="$(cat "$d/_t1" 2>/dev/null || true)"
  if [[ -n "$T0" ]]; then
    [[ -n "$T1" ]] || T1="$(date -u +%s)"
    DUR="$(durfmt $((T1 - T0)))"
  else DUR="-"; fi
  RC="$(cat "$d/rc" 2>/dev/null || true)"
  LABEL="$(cat "$d/label" 2>/dev/null || true)"
  CMDLINE="$(tr '\n' ' ' <"$d/cmd" 2>/dev/null | cut -c1-64)"
  if (( GPUS > 1 )); then
    GP="$(cat "$d/cuda_visible" 2>/dev/null || true)"
    [[ -n "$GP" ]] || GP="$(cat "$d/gpu" 2>/dev/null || echo any)"
    printf '%-22s %-10s %-7s %-6s %8s %4s %-4s %s\n' "$ID" "$ST" "$LN" "$GP" "$DUR" "$P" "${RC:--}" "${LABEL:-?}: ${CMDLINE}"
  else
    printf '%-22s %-10s %-7s %8s %4s %-4s %s\n' "$ID" "$ST" "$LN" "$DUR" "$P" "${RC:--}" "${LABEL:-?}: ${CMDLINE}"
  fi
  SHOWN=$((SHOWN + 1))
done < <(job_dirs)
(( SHOWN )) || echo "(empty: queue a job with: bash h200/remote_dev.sh queue -- python3 h200/judge_replica.py FILE --problem P)"
echo ""
echo "wait ID (blocks, prints the log tail, exits with the job's code) | log ID [--tail N] | cancel ID [--force]"
EOS
)"
    BODY="${BODY//@@LIB@@/$LIB_ESC}"
    if [[ $DRY == 1 ]]; then log "jobs on $HOST"; fi
    jargs=("$NAME")
    [[ -n "$RREPO" || -n "$STATE" || "$ALL" == 1 ]] && jargs+=("$RREPO" "$STATE" "$ALL")
    ssh_script "${jargs[@]}"
    rc=$?
    [[ $rc -eq 255 ]] && die "ssh to $HOST failed (rc 255): is the VM up?"
    exit $rc
    ;;

  # --- wait ------------------------------------------------------------------------------------------------------
  wait)
    BODY="$(cat <<'EOS'
set -uo pipefail
NAME="$1" REPOARG="${2:-}" STATEARG="${3:-}" JOBARG="$4" TIMEOUT="$5"
REPO="${REPOARG:-$HOME/MuseSparkKernelChallenge}"
STATE="${STATEARG:-$HOME/okc_dev}"
@@LIB@@
D="$(job_resolve "$JOBARG")" || { echo "[remote_dev] wait: no such job, or '$JOBARG' matches several (bash h200/remote_dev.sh jobs)" >&2; exit 2; }
ID="$(basename "$D")"
T0="$(date -u +%s)"; LAST=$T0
while :; do
  ST="$(job_state "$D")"
  [[ -n "$ST" ]] || { echo "[remote_dev] wait: $ID has no state file ($D/state)" >&2; exit 2; }
  case "$ST" in queued|running) ;; *) break ;; esac
  NOW="$(date -u +%s)"; EL=$((NOW - T0))
  if [[ "$TIMEOUT" != 0 ]] && (( EL >= TIMEOUT )); then
    echo "[remote_dev] wait: $ID is still $ST after ${TIMEOUT}s; it keeps running (bash h200/remote_dev.sh wait $ID --timeout S | cancel $ID)" >&2
    exit 124
  fi
  if (( NOW - LAST >= 60 )); then echo "[remote_dev] wait: $ID still $ST (${EL}s)" >&2; LAST=$NOW; fi
  sleep 1
done
RC="$(cat "$D/rc" 2>/dev/null || true)"
[[ "$RC" =~ ^[0-9]+$ ]] || RC=1
T1="$(cat "$D/_t1" 2>/dev/null || true)"; T0S="$(cat "$D/_t0" 2>/dev/null || true)"
DUR=""; [[ -n "$T0S" && -n "$T1" ]] && DUR=" ($(durfmt $((T1 - T0S))))"
echo "--- $ID $ST rc=$RC$DUR: log tail ($D/log; bash h200/remote_dev.sh log $ID) ---"
tail -n 40 "$D/log" 2>/dev/null || echo "(no log)"
echo "--- end $ID ---"
echo "[remote_dev] $ID $ST rc=$RC" >&2
exit "$RC"
EOS
)"
    BODY="${BODY//@@LIB@@/$LIB_ESC}"
    if [[ $DRY == 1 ]]; then log "wait for $JOBARG on $HOST"; fi
    ssh_script "$NAME" "$RREPO" "$STATE" "$JOBARG" "$TIMEOUT"
    rc=$?
    case $rc in
      2) exit 2 ;;
      255) [[ $LOCAL == 1 ]] || echo "remote_dev.sh: rc 255: ssh failed (is the VM up?) or the job exited 255" >&2 ;;
    esac
    exit $rc
    ;;

  # --- log -------------------------------------------------------------------------------------------------------
  log)
    BODY="$(cat <<'EOS'
set -uo pipefail
NAME="$1" REPOARG="${2:-}" STATEARG="${3:-}" JOBARG="$4" TAIL="$5"
REPO="${REPOARG:-$HOME/MuseSparkKernelChallenge}"
STATE="${STATEARG:-$HOME/okc_dev}"
@@LIB@@
D="$(job_resolve "$JOBARG")" || { echo "[remote_dev] log: no such job, or '$JOBARG' matches several (bash h200/remote_dev.sh jobs)" >&2; exit 2; }
if [[ ! -s "$D/log" ]]; then
  echo "[remote_dev] $(basename "$D") is $(job_state "$D"): no output yet (log: $D/log)" >&2
  exit 0
fi
if [[ "$TAIL" == 0 ]]; then cat "$D/log"; else tail -n "$TAIL" "$D/log"; fi
EOS
)"
    BODY="${BODY//@@LIB@@/$LIB_ESC}"
    if [[ $DRY == 1 ]]; then log "log of $JOBARG on $HOST"; fi
    ssh_script "$NAME" "$RREPO" "$STATE" "$JOBARG" "$TAIL"
    rc=$?
    [[ $rc -eq 2 ]] && exit 2
    [[ $rc -eq 255 ]] && die "ssh to $HOST failed (rc 255): is the VM up?"
    exit $rc
    ;;

  # --- cancel ----------------------------------------------------------------------------------------------------
  cancel)
    BODY="$(cat <<'EOS'
set -uo pipefail
NAME="$1" REPOARG="${2:-}" STATEARG="${3:-}" JOBARG="$4" FORCE="$5"
REPO="${REPOARG:-$HOME/MuseSparkKernelChallenge}"
STATE="${STATEARG:-$HOME/okc_dev}"
@@LIB@@
D="$(job_resolve "$JOBARG")" || { echo "[remote_dev] cancel: no such job, or '$JOBARG' matches several (bash h200/remote_dev.sh jobs)" >&2; exit 2; }
ID="$(basename "$D")"
ST="$(job_state "$D")"
if [[ "$ST" == queued ]]; then
  # under the enqueue lock: either we drop it, or the worker has claimed it and it is running now
  exec 8>>"$ENQ"
  flock -w 20 8 || { echo "[remote_dev] cancel: cannot take $ENQ" >&2; exit 1; }
  ST="$(job_state "$D")"
  if [[ "$ST" == queued ]]; then
    : >"$D/cancel"
    date -u +%FT%TZ >"$D/ended"; date -u +%s >"$D/_t1"; echo 130 >"$D/rc"; echo cancelled >"$D/state"
    exec 8>&-
    echo "[remote_dev] cancelled $ID (it was queued: nothing ran)" >&2
    exit 0
  fi
  exec 8>&-
fi
if [[ "$ST" == running ]]; then
  if [[ "$FORCE" != 1 ]]; then
    echo "[remote_dev] $ID is running (pid $(cat "$D/pid" 2>/dev/null)): not touching it (--force kills it)" >&2
    exit 3
  fi
  PID="$(cat "$D/pid" 2>/dev/null || true)"
  : >"$D/cancel"
  if [[ -n "$PID" ]]; then
    kill -TERM -- "-$PID" 2>/dev/null || kill -TERM "$PID" 2>/dev/null
    for i in $(seq 1 40); do
      case "$(job_state "$D")" in running|queued) sleep 0.25 ;; *) break ;; esac
    done
    case "$(job_state "$D")" in
      running|queued) kill -KILL -- "-$PID" 2>/dev/null || kill -KILL "$PID" 2>/dev/null ;;
    esac
  fi
  # the in-container processes outlive the killed docker exec client: kill everything tagged OKC_JOB_ID=$ID
  SUDO=(); [[ $(id -u) -ne 0 ]] && sudo -n true 2>/dev/null && SUDO=(sudo -n)
  LEFT="$("${SUDO[@]}" bash -c '
    for p in /proc/[0-9]*; do
      tr "\0" "\n" 2>/dev/null <"$p/environ" | grep -qx "OKC_JOB_ID=$1" && echo "${p#/proc/}"
    done' _ "$ID" | tr '\n' ' ')"
  if [[ -n "${LEFT// /}" ]]; then
    "${SUDO[@]}" kill -TERM $LEFT 2>/dev/null; sleep 3; "${SUDO[@]}" kill -KILL $LEFT 2>/dev/null
    echo "[remote_dev] also killed the job's in-container processes: $LEFT" >&2
  fi
  echo "[remote_dev] killed $ID (--force, pid ${PID:-?}); the worker continues with the next job" >&2
  exit 0
fi
echo "[remote_dev] $ID is already $ST (rc $(cat "$D/rc" 2>/dev/null || echo '?')): nothing to cancel" >&2
exit 0
EOS
)"
    BODY="${BODY//@@LIB@@/$LIB_ESC}"
    if [[ $DRY == 1 ]]; then log "cancel $JOBARG on $HOST"; fi
    ssh_script "$NAME" "$RREPO" "$STATE" "$JOBARG" "$FORCE"
    rc=$?
    [[ $rc -eq 2 ]] && exit 2
    if [[ $rc -eq 3 ]]; then echo "remote_dev.sh: $JOBARG is running: 'cancel --force $JOBARG' kills it (a running timing run should be left alone)" >&2; exit 3; fi
    [[ $rc -eq 255 ]] && die "ssh to $HOST failed (rc 255): is the VM up?"
    exit $rc
    ;;
esac
