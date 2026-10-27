#!/usr/bin/env bash
# Idempotent environment bring-up + probes for the H200 rental. Writes h200/results/<stamp>/env_*.json and env.json.
#
#   bash h200/setup.sh --stamp S --host        on the rental host: GPU / driver / ECC / MIG / clocks probes, try to lock
#                                              SM clocks to 1980 MHz, RmProfilingAdminOnly, ncu/nsys presence, and
#                                              start `docker pull` of the judge image in the background
#   bash h200/setup.sh --stamp S --container   inside the judge image (or bare): library versions vs the judge's,
#                                              nsys smoke, ncu install (background, if missing) + smoke profile
#   bash h200/setup.sh --stamp S               both (the pod itself is the judge image)
# options: --image IMG  --no-pull  --no-ncu-install  --no-lock
#          --stop-agents   (host) stop the systemd units of every process that has libdcgm loaded (nv-hostengine,
#                          dcgm-exporter, a provider monitoring agent with embedded DCGM): DCGM profiling holds the
#                          counters (ncu "resource unavailable") and samples them during our timings. Logged in
#                          results/<stamp>/stopped_agents.txt; restart with `sudo systemctl start <unit>` if wanted.
# Nothing here is fatal: every probe records what it found.
set -uo pipefail
H200="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python3}"
STAMP="" DO_HOST=0 DO_CONT=0 IMAGE="lmsysorg/sglang:dev-muse-spark-open" PULL=1 NCU_INSTALL=1 LOCK=1 STOPAG=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stamp) STAMP="$2"; shift 2 ;;
    --host) DO_HOST=1; shift ;;
    --container) DO_CONT=1; shift ;;
    --image) IMAGE="$2"; shift 2 ;;
    --no-pull) PULL=0; shift ;;
    --no-ncu-install) NCU_INSTALL=0; shift ;;
    --no-lock) LOCK=0; shift ;;
    --stop-agents) STOPAG=1; shift ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "setup.sh: unknown arg $1" >&2; exit 1 ;;
  esac
done
[[ $DO_HOST == 0 && $DO_CONT == 0 ]] && { DO_HOST=1; DO_CONT=1; }
STAMP="${STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
RES="$H200/results/$STAMP"
mkdir -p "$RES"
log() { echo "[setup $(date -u +%H:%M:%S)] $*"; }
SUDO=""
[[ $(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null && SUDO="sudo -n"

docker_cmd() {  # prints a working docker invocation ("docker" or "sudo -n docker"), or nothing
  if command -v docker >/dev/null 2>&1; then
    if docker info >/dev/null 2>&1; then echo "docker"; return; fi
    if [[ -n "$SUDO" ]] && $SUDO docker info >/dev/null 2>&1; then echo "$SUDO docker"; return; fi
  fi
}

install_nsight() {  # $1 = compute|systems ; apt from NVIDIA's CUDA repo, CUDA-13.0 build first (driver 580)
  local what="$1" pkg=""
  command -v apt-get >/dev/null 2>&1 || { log "no apt-get: cannot install nsight-$what"; return 1; }
  if ! grep -rqs "developer.download.nvidia.com" /etc/apt/sources.list /etc/apt/sources.list.d/ 2>/dev/null; then
    # shellcheck disable=SC1091
    . /etc/os-release
    local repo="ubuntu${VERSION_ID//./}" arch
    arch="$(uname -m)"; [[ "$arch" == aarch64 ]] && arch=sbsa
    log "adding NVIDIA CUDA apt repo ($repo/$arch)"
    curl -fsSL -o /tmp/cuda-keyring.deb \
      "https://developer.download.nvidia.com/compute/cuda/repos/$repo/$arch/cuda-keyring_1.1-1_all.deb" \
      && $SUDO dpkg -i /tmp/cuda-keyring.deb >/dev/null
  fi
  $SUDO apt-get update -qq >/dev/null 2>&1 || true
  for cand in "cuda-nsight-$what-13-0" "nsight-$what-2025.3"; do
    pkg="$(apt-cache search --names-only "^${cand}" 2>/dev/null | awk '{print $1}' | sort -V | tail -1)"
    [[ -n "$pkg" ]] && break
  done
  [[ -z "$pkg" ]] && pkg="$(apt-cache search --names-only "^nsight-$what-20[0-9.]+$" 2>/dev/null | awk '{print $1}' | sort -V | tail -1)"
  [[ -z "$pkg" ]] && { log "no nsight-$what package found"; return 1; }
  log "installing $pkg"
  DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y --no-install-recommends "$pkg" >/dev/null 2>&1 || return 1
  local bin tool
  [[ "$what" == compute ]] && tool=ncu || tool=nsys
  bin="$(ls -d /opt/nvidia/nsight-"$what"/*/"$tool" /opt/nvidia/nsight-"$what"/*/bin/"$tool" \
          /usr/local/cuda*/nsight-"$what"-*/"$tool" /usr/local/cuda*/bin/"$tool" 2>/dev/null | sort -V | tail -1)"
  [[ -n "$bin" ]] && $SUDO ln -sf "$bin" /usr/local/bin/"$tool" && log "$tool -> $bin"
  command -v "$tool" >/dev/null 2>&1
}

if [[ $DO_HOST == 1 ]]; then
  log "host probes -> $RES/env_host.json"
  OKC_DOCKER="$(docker_cmd)"; export OKC_DOCKER
  args=(--section host --out "$RES/env_host.json")
  [[ $LOCK == 1 ]] && args+=(--lock-clocks)
  if command -v python3 >/dev/null 2>&1; then
    python3 "$H200/env_probe.py" "${args[@]}" 2>&1 | tee "$RES/setup_host.log"
  else
    log "no python3 on the host: nvidia-smi only"; nvidia-smi | tee "$RES/setup_host.log"
  fi
  grep -i "RmProfilingAdminOnly" /proc/driver/nvidia/params 2>/dev/null | tee -a "$RES/setup_host.log"
  # DCGM profiling (dcgm-exporter / nv-hostengine / a monitoring agent with embedded DCGM) holds the counters and
  # makes ncu fail ("resource unavailable"). 1) pause it through a standalone hostengine (harmless if there is none);
  # 2) list every process that has libdcgm loaded (an embedded DCGM cannot be paused with dcgmi); 3) --stop-agents:
  # stop those processes' systemd units (Nebius images ship DCGM + a monitoring agent).
  if command -v dcgmi >/dev/null 2>&1; then
    if $SUDO dcgmi profile --pause >>"$RES/setup_host.log" 2>&1; then log "paused DCGM profiling (dcgmi profile --pause)"
    else log "dcgmi profile --pause failed (no standalone hostengine running?)"; fi
  fi
  if [[ $(id -u) -eq 0 || -n "$SUDO" ]]; then
    DCGM_PIDS="$($SUDO bash -c 'grep -l libdcgm /proc/[0-9]*/maps 2>/dev/null' | awk -F/ '{print $3}' | sort -u | tr '\n' ' ')"
    if [[ -n "${DCGM_PIDS// /}" ]]; then
      for pid in $DCGM_PIDS; do
        u="$(ps -o unit= -p "$pid" 2>/dev/null | tr -d ' ')"
        log "DCGM user: pid $pid $(ps -o comm= -p "$pid" 2>/dev/null) unit=${u:-?}"
        echo "$pid ${u:-?} $(ps -o args= -p "$pid" 2>/dev/null | cut -c1-150)" >>"$RES/dcgm_users.txt"
      done
      if [[ $STOPAG == 1 ]]; then
        for u in $(awk '{print $2}' "$RES/dcgm_users.txt" | grep -E '\.service$' | sort -u); do
          # only monitoring-type system units; never the user manager (user@N), sessions, sshd, docker, nvidia daemons
          case "$u" in user@*|session-*|ssh*|systemd-*|*getty*|cloud-init*|containerd*|docker*|nvidia-persistenced*|nvidia-fabricmanager*)
            log "not stopping $u (libdcgm loaded, but not a monitoring unit)"; continue ;; esac
          if ! grep -qiE 'dcgm|hostengine|monitor|observ|agent|exporter|telemetry|metric|otel|telegraf|prometheus|nebius' <<<"$u"; then
            log "not stopping $u (libdcgm loaded; name does not look like a monitoring unit): stop it by hand if ncu stays blocked"
            continue
          fi
          if $SUDO systemctl stop "$u" 2>>"$RES/setup_host.log"; then
            log "stopped $u (DCGM user; restart: sudo systemctl start $u)"; echo "$u" >>"$RES/stopped_agents.txt"
          else log "could not stop $u"; fi
        done
      else
        log "processes with libdcgm loaded (see dcgm_users.txt): if ncu says blocked_dcgm, re-run with --stop-agents"
      fi
    fi
  fi
  DOCKER="$(docker_cmd)"
  if [[ -n "$DOCKER" && $PULL == 1 ]] && ! $DOCKER image inspect "$IMAGE" >/dev/null 2>&1; then
    if [[ -f "$RES/docker_pull.pid" ]] && kill -0 "$(cat "$RES/docker_pull.pid")" 2>/dev/null; then
      log "docker pull already running"
    elif pgrep -f "^([^ ]*/)?docker pull " >/dev/null 2>&1; then
      log "a docker pull started before go.sh is running (RUNBOOK step 3): waiting for it, not starting another"
      pgrep -f "^([^ ]*/)?docker pull " | head -1 >"$RES/docker_pull.pid"
      if [[ -f "$HOME/okc_pull.log" ]]; then ln -sf "$HOME/okc_pull.log" "$RES/docker_pull.log"  # go.sh shows its tail
      else echo "(pull started outside go.sh; its log is wherever you sent it)" >"$RES/docker_pull.log"; fi
    else
      log "starting docker pull $IMAGE in the background (~24 GB compressed) -> $RES/docker_pull.log"
      nohup $DOCKER pull "$IMAGE" >"$RES/docker_pull.log" 2>&1 &
      echo $! >"$RES/docker_pull.pid"
    fi
  elif [[ -n "$DOCKER" ]]; then
    log "judge image present (or --no-pull)"
  else
    log "docker not usable here"
  fi
fi

if [[ $DO_CONT == 1 ]]; then
  log "container probes ($PY) -> $RES/env_container.json"
  "$PY" "$H200/env_probe.py" --section container --smoke-nsys --out "$RES/env_container.json" 2>&1 \
    | tee "$RES/setup_container.log"
  # ncu: if present (host-mounted via OKC_NCU or in PATH), smoke it NOW, before any timing (GPU work must not overlap
  # calibration). If missing, install it in the background (CPU / network only, no GPU); the GPU smoke then runs as
  # the first P3 experiment (env.ncu_smoke), and P3's ncu experiments wait for it.
  have_tool() { "$PY" -c "import sys; sys.path.insert(0, '$H200'); import env_probe as e; sys.exit(0 if e.find_tool('$1') else 1)"; }
  if [[ -n "${OKC_NCU:-}" && -x "${OKC_NCU}" ]]; then ln -sf "$OKC_NCU" /usr/local/bin/ncu 2>/dev/null || true; fi
  if [[ -n "${OKC_NSYS:-}" && -x "${OKC_NSYS}" ]] && ! command -v nsys >/dev/null 2>&1; then
    ln -sf "$OKC_NSYS" /usr/local/bin/nsys 2>/dev/null || true
  fi
  if [[ -f "$RES/ncu_status.json" ]] && grep -q '"status": "ok"' "$RES/ncu_status.json"; then
    log "ncu already OK"
  elif have_tool ncu; then
    log "ncu smoke (before any timing) -> $RES/ncu_status.json"
    "$PY" "$H200/env_probe.py" --ncu-status "$RES/ncu_status.json" 2>&1 | tail -2
  elif [[ $NCU_INSTALL == 1 ]]; then
    rm -f "$RES/ncu_install.done"
    (
      install_nsight compute
      have_tool nsys || install_nsight systems
      touch "$RES/ncu_install.done" "$RES/nsys_install.done"
    ) >"$RES/ncu_install.log" 2>&1 9>&- &
    echo $! >"$RES/ncu_install.pid"
    log "ncu missing: installing in the background (pid $!, CPU/network only) -> $RES/ncu_install.log;" \
        "smoke = first P3 experiment"
  else
    log "ncu missing (--no-ncu-install)"
  fi
  # nsys on its own (the judge image ships ncu, probably not nsys; the host's nsight-systems is mounted when present):
  # background install when it is missing and the combined installer above is not running; env.nsys_smoke waits for it
  combined_running() { [[ -f "$RES/ncu_install.pid" ]] && kill -0 "$(cat "$RES/ncu_install.pid")" 2>/dev/null; }
  if [[ $NCU_INSTALL == 1 ]] && ! combined_running && ! have_tool nsys; then
    if [[ -f "$RES/nsys_install.pid" ]] && kill -0 "$(cat "$RES/nsys_install.pid")" 2>/dev/null; then
      log "nsys install already running"
    else
      rm -f "$RES/nsys_install.done"
      ( install_nsight systems; touch "$RES/nsys_install.done" ) >"$RES/nsys_install.log" 2>&1 9>&- &
      echo $! >"$RES/nsys_install.pid"
      log "nsys missing: installing in the background (pid $!) -> $RES/nsys_install.log; smoke = env.nsys_smoke"
    fi
  fi
fi
"${PY}" "$H200/env_probe.py" --merge "$RES" 2>/dev/null || python3 "$H200/env_probe.py" --merge "$RES" 2>/dev/null || true
log "env -> $RES/env.json"
