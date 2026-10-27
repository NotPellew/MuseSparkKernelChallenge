#!/usr/bin/env bash
# ONE command from YOUR machine once the rented VM answers on SSH: VM checks -> start the judge-image pull -> (prep,
# local, while the image downloads) -> rsync the repo -> start go.sh on the VM (detached there) -> mirror results here
# every 60 s until Ctrl-C (the run continues).
#   bash h200/rental_start.sh okc@<ip> --day next --minutes 60 [--reserve 3] [-p PORT] [-i KEY] [--prep]
#     --day      next (default since the 2026-10-24 refresh: the board files, PLAN_NEXT.md) | saturday | sunday
#                             [--dry-run] [--force] [--no-privileged] [--no-stop-agents]
#     HOST       Nebius: the cloud-init user from the Create-VM form (we use `okc`; Nebius refuses root / admin), or
#                the `okc-h200` alias that `h200/ssh_setup.sh --host <ip>` writes into ~/.ssh/config
#     -i KEY     SSH key (default ~/.ssh/okc_h200 when it exists; made by h200/ssh_setup.sh)
#     --minutes  minutes of rental from NOW until you will stop the VM (go.sh deadline = minutes - reserve - ~1)
#     --prep     run h200/prep_rental.sh (okc status of the pending checks + preflight + plan, ~1-2 min) AFTER the
#                pull has started (better: run it before the VM exists and leave --prep off)
#     --dry-run  print the commands only
#     --force    GPU is not an H200 SXM: profiling only, timings not judge-comparable (passed on to go.sh)
#     --no-privileged   go.sh without --privileged (default here: --privileged, so ncu is never blocked by missing
#                       capabilities and no --privileged resume with cold rebuilds is needed; timing is unaffected)
#     --no-stop-agents  go.sh without --stop-agents (default here: stop processes with libdcgm loaded = DCGM /
#                       monitoring agents, which hold the profiling counters; logged in results/<stamp>/)
# Refuses to go on (before the pull) when: not an H200 SXM, no passwordless sudo for a non-root user, docker not
# usable, no rsync on the VM, < 100 GB free for the image (24 GB compressed + ~60 GB unpacked).
# Afterwards (same terminal after Ctrl-C, or another one):
#   python3 h200/peek.py --list --results h200/results/rental_mirror      # what has finished, key metrics
# When go.sh has finished (progress.log: "run_all finished", or the deadline): STOP THE VM IN THE NEBIUS CONSOLE.
set -uo pipefail
H200="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$H200")"
HOST="${1:?usage: rental_start.sh user@host|okc-h200 --day next --minutes 60 [--reserve 3] [-p PORT] [-i KEY] [--prep] [--dry-run]}"
shift
DAY=next MIN=60 RESERVE=3 PORT=22 PREP=0 DRY=0 FORCE="" KEY="" PRIV="--privileged" STOPAG="--stop-agents"
IMAGE="lmsysorg/sglang:dev-muse-spark-open"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --day) DAY="$2"; shift 2 ;;
    --minutes) MIN="$2"; shift 2 ;;
    --reserve) RESERVE="$2"; shift 2 ;;
    -p) PORT="$2"; shift 2 ;;
    -i) KEY="$2"; shift 2 ;;
    --prep) PREP=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --force) FORCE="--force"; shift ;;
    --no-privileged) PRIV=""; shift ;;
    --no-stop-agents) STOPAG=""; shift ;;
    *) echo "rental_start.sh: unknown arg $1"; exit 1 ;;
  esac
done
[[ -z "$KEY" && -f "$HOME/.ssh/okc_h200" ]] && KEY="$HOME/.ssh/okc_h200"
SSHO=(-p "$PORT" -o ConnectTimeout=15 -o ServerAliveInterval=30 -o StrictHostKeyChecking=accept-new)
[[ -n "$KEY" ]] && SSHO+=(-i "$KEY" -o IdentitiesOnly=yes)
SSH=(ssh "${SSHO[@]}" "$HOST")
T0=$(date +%s)
say() { echo "[start +$(( ($(date +%s) - T0) ))s] $*"; }
run() { if [[ $DRY == 1 ]]; then printf '  %q' "$@"; echo; else "$@"; fi; }
if [[ "$HOST" == root@* ]]; then
  say "NOTE: Nebius refuses root logins (cloud-init user only, e.g. okc@<ip>); fine for providers that allow root"
fi

# --- 1. VM checks; the pull starts only when every hard check passed --------------------------------------------
read -r -d '' CHECK <<'EOS'
set -u
IMAGE="$1"; FORCE="$2"; MINFREE=100; WARNFREE=150; fatal=0
GPU="$(nvidia-smi --query-gpu=name,driver_version,mig.mode.current,memory.total --format=csv,noheader 2>&1 | head -1)"
echo "gpu:     $GPU"
if [[ "$GPU" != *H200* || "$GPU" == *NVL* || "$GPU" == *", Enabled"* ]]; then
  if [[ "$FORCE" == 1 ]]; then echo "WARN:    not a whole H200 SXM (--force)"
  else echo "FATAL:   not a whole H200 SXM: release this VM (or --force for profiling only)"; fatal=1; fi
fi
echo "count:   $(grep -h RmProfilingAdminOnly /proc/driver/nvidia/params 2>/dev/null)"
if [[ $(id -u) -ne 0 ]]; then
  if sudo -n true 2>/dev/null; then echo "sudo:    passwordless ok (user $(id -un))"
  else echo "FATAL:   user $(id -un) has no passwordless sudo (cloud-init: sudo: ALL=(ALL) NOPASSWD:ALL)"; fatal=1; fi
fi
D=""
if docker info >/dev/null 2>&1; then D="docker"; elif sudo -n docker info >/dev/null 2>&1; then D="sudo -n docker"; fi
if [[ -n "$D" ]]; then echo "docker:  ok ($D)"; else echo "FATAL:   docker not usable (neither docker nor sudo -n docker)"; fatal=1; fi
if command -v rsync >/dev/null 2>&1; then echo "rsync:   ok"
else echo "FATAL:   no rsync on the VM: sudo apt-get install -y rsync, then re-run"; fatal=1; fi
command -v python3 >/dev/null 2>&1 || echo "WARN:    no python3 on the host (host probes reduced to nvidia-smi)"
HAVE=0
[[ -n "$D" ]] && $D image inspect "$IMAGE" >/dev/null 2>&1 && HAVE=1
ROOT=/var/lib/docker
[[ -n "$D" ]] && ROOT="$($D info -f '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)"
[[ -e "$ROOT" ]] || ROOT=/
FREE="$(df -BG --output=avail "$ROOT" 2>/dev/null | tail -1 | tr -dc 0-9)"
echo "disk:    ${FREE:-?} GB free on $ROOT (filesystem $(df -h --output=size "$ROOT" 2>/dev/null | tail -1 | tr -d ' '))"
if [[ $HAVE == 0 && -n "$FREE" ]]; then
  if (( FREE < MINFREE )); then
    echo "FATAL:   < $MINFREE GB free for the judge image (~24 GB compressed + ~60 GB unpacked): recreate the VM with a"
    echo "         >= 250 GiB network-SSD boot disk (the preset's 200 GB is RAM, not disk)"; fatal=1
  elif (( FREE < WARNFREE )); then echo "WARN:    < $WARNFREE GB free: the image fits, little room for caches"; fi
fi
AG="$(systemctl list-units --type=service --state=running --no-legend 2>/dev/null | awk '{print $1}' \
      | grep -iE 'dcgm|hostengine|observ|monitor|nebius|otel' | tr '\n' ' ')"
echo "agents:  ${AG:-none}  (go.sh --stop-agents stops only the ones with libdcgm loaded)"
if (( fatal )); then echo "VERDICT: FATAL (no pull started)"; exit 2; fi
if [[ $HAVE == 1 ]]; then echo "image:   already present (no pull)"
elif pgrep -f "^([^ ]*/)?docker pull " >/dev/null; then echo "image:   pull already running"
else setsid nohup $D pull "$IMAGE" > ~/okc_pull.log 2>&1 < /dev/null & echo "image:   pull started -> ~/okc_pull.log"; fi
echo "VERDICT: OK"
EOS
say "1/4 VM checks + background image pull on $HOST"
FFLAG=0; [[ -n "$FORCE" ]] && FFLAG=1
# the script goes to a file first and runs with stdin = /dev/null: under `bash -s` any command that reads stdin
# would swallow the rest of the script
RCMD="cat > /tmp/okc_vmcheck.sh && bash /tmp/okc_vmcheck.sh $IMAGE $FFLAG < /dev/null"
if [[ $DRY == 1 ]]; then
  echo "  ${SSH[*]} '$RCMD' <<< '<VM checks; docker pull if they pass>'"
else
  "${SSH[@]}" "$RCMD" <<<"$CHECK"
  rc=$?
  if [[ $rc -eq 2 ]]; then say "a hard VM check failed (lines marked FATAL): fix it, or release the VM"; exit 1; fi
  if [[ $rc -ne 0 ]]; then
    say "ssh failed (rc $rc). Nebius: log in as the cloud-init user (not root), key ${KEY:-<none>}; see h200/ssh_setup.sh"
    exit 1
  fi
fi

# --- 2. prep (local, read-only okc status + preflight + plan) while the image downloads --------------------------
if [[ $PREP == 1 ]]; then
  say "2/4 prep (local; the pull is already running on the VM)"
  run bash "$H200/prep_rental.sh" --day "$DAY" --minutes "$MIN" --reserve "$RESERVE" \
    || { say "prep failed (PREFLIGHT FAILED?): fix it locally, then re-run without --prep; the pull keeps going"; exit 1; }
fi

# --- 3. rsync (--delete: files renamed / removed locally must not linger in the VM's candidate globs; excluded paths,
#        i.e. the VM's results, caches and venvs, are never deleted) ----------------------------------------------
say "3/4 rsync the repo (no venvs, no local results)"
run rsync -az --delete --exclude .venv --exclude .venv-judge --exclude __pycache__ --exclude 'h200/results/*' \
    -e "ssh ${SSHO[*]}" "$REPO/" "$HOST:MuseSparkKernelChallenge/" || { say "rsync failed"; exit 1; }

ELAPSED=$(( ($(date +%s) - T0 + 59) / 60 ))
GOMIN=$(( MIN - ELAPSED ))
GOARGS="$GOMIN --reserve $RESERVE --day $DAY $PRIV $STOPAG $FORCE"
say "4/4 go.sh $GOARGS on the VM (detached; showing its first 25 s)"
if [[ $DRY == 1 ]]; then
  echo "  ${SSH[*]} 'cd ~/MuseSparkKernelChallenge && timeout 25 bash h200/go.sh $GOARGS'"
else
  "${SSH[@]}" "cd ~/MuseSparkKernelChallenge && timeout 25 bash h200/go.sh $GOARGS"
  rc=$?
  [[ $rc -ne 0 && $rc -ne 124 ]] && { say "go.sh refused to start (rc $rc): read the lines above"; exit 1; }
fi

say "mirroring results to h200/results/rental_mirror every 60 s (Ctrl-C stops the mirror, not the run)"
say "    the run ends by $(date -d "@$(( T0 + (MIN - RESERVE) * 60 ))" +%H:%M 2>/dev/null) local; then STOP THE VM in the Nebius console"
PL=("$HOST" -p "$PORT"); [[ -n "$KEY" ]] && PL+=(-i "$KEY")
if [[ $DRY == 1 ]]; then echo "  bash $H200/pull_loop.sh ${PL[*]}"; exit 0; fi
exec bash "$H200/pull_loop.sh" "${PL[@]}"
