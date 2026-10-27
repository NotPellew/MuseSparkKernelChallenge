#!/usr/bin/env bash
# Shared helpers for the 8xH200 serving A/B (h200/multi8). Sourced by setup.sh, run_stock.sh, run_patched.sh,
# bench.sh, nsys_step.sh, sync.sh, lanes.sh. Nothing here touches a GPU by itself.
#
# Layout on the node (all overridable, one place):
#   M8_ROOT    /data/multi8                          data root (put this on the local NVMe; >= 700 GB free)
#   M8_MODELS  $M8_ROOT/models                       the checkpoint + the drafter, as HF snapshots
#   M8_RESULTS $M8_ROOT/results                       every run dir; this is what sync.sh mirrors
#   M8_LOGS    $M8_ROOT/logs                          downloader / bench logs outside a run dir
#   M8_STATE   $M8_ROOT/state                         locks, pids, the token file location
# env:
#   M8_IMAGE           judge image            (default lmsysorg/sglang:dev-muse-spark-open)
#   M8_ROOT            data root              (default /data/multi8)
#   HF_TOKEN / HUGGING_FACE_HUB_TOKEN / $M8_ROOT/hf_token   the token; never printed, never written by us
#   M8_REPO            the repo on the node   (default: this checkout's absolute path)
#   M8_PORT_STOCK      30000                  host port the stock server is reachable on
#   M8_PORT_PATCH      30001                  host port the patched server is reachable on
#   M8_SHM             host /dev/shm size     (default 512g; SGLang's radix cache lives there)
set -uo pipefail

M8_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
M8_REPO="${M8_REPO:-$(cd "$M8_DIR/../.." && pwd)}"
M8_ROOT="${M8_ROOT:-/data/multi8}"
M8_MODELS="$M8_ROOT/models"
M8_RESULTS="$M8_ROOT/results"
M8_LOGS="$M8_ROOT/logs"
M8_STATE="$M8_ROOT/state"
M8_IMAGE="${M8_IMAGE:-lmsysorg/sglang:dev-muse-spark-open}"
M8_PORT_STOCK="${M8_PORT_STOCK:-30000}"
M8_PORT_PATCH="${M8_PORT_PATCH:-30001}"
M8_SHM="${M8_SHM:-512g}"

# the two HF repos (public, ungated; a token only raises the rate limit)
M8_HF_CKPT="${M8_HF_CKPT:-meta-models/Muse-Spark-Open-816B-A42B-NVFP4}"
M8_HF_DRAFT="${M8_HF_DRAFT:-RadixArk/Muse-Spark-Open-DFlash2}"
M8_CKPT_REV="${M8_CKPT_REV:-main}"
M8_DRAFT_REV="${M8_DRAFT_REV:-main}"
M8_CKPT_DIR="$M8_MODELS/${M8_HF_CKPT##*/}"
M8_DRAFT_DIR="$M8_MODELS/${M8_HF_DRAFT##*/}"

DRY="${M8_DRY:-0}"
m8_log()  { echo "[multi8 $(date -u +%H:%M:%S)] $*" >&2; }
m8_die()  { echo "multi8: $*" >&2; exit 1; }
m8_run()  {  # execute, or print under --dry-run
  if (( DRY )); then
    if [[ "${1:-}" == m8_dk ]]; then shift; printf '+ %s %s\n' "${M8_DOCKER[*]:-docker}" "$*"
    else printf '+ %s\n' "$*"; fi
    return 0
  fi
  "$@"
}

# --- docker --------------------------------------------------------------------------------------------------------
m8_docker_init() {
  M8_DOCKER=()
  if command -v docker >/dev/null 2>&1; then
    if docker info >/dev/null 2>&1; then M8_DOCKER=(docker)
    elif sudo -n docker info >/dev/null 2>&1; then M8_DOCKER=(sudo -n docker); fi
  fi
  if [[ ${#M8_DOCKER[@]} -eq 0 ]]; then
    if (( DRY )); then M8_DOCKER=(docker); m8_log "docker not usable here; --dry-run prints plain 'docker' commands"; return 0; fi
    m8_die "docker not usable on $(hostname) (neither 'docker' nor 'sudo -n docker')"
  fi
}
m8_dk() { "${M8_DOCKER[@]}" "$@"; }

# nsys lives either in the image or (more often) only on the host: resolve the host install root and mount it into
# containers we create, so `nsys_step.sh` works without installing anything in the image.
m8_nsys_host_dir() {
  local n c r root
  # a real install tree first: the binary and its libs stay together when mounted
  for c in /opt/nvidia/nsight-systems/*/; do
    [[ -x "${c}bin/nsys" ]] && { printf '%s\n' "${c%/}"; return 0; }
  done
  n="${OKC_NSYS:-}"
  [[ -n "$n" && -x "$n" ]] || n="$(command -v nsys 2>/dev/null || true)"
  [[ -n "$n" ]] || return 0
  r="$(readlink -f "$n")"
  root="$(dirname "$(dirname "$r")")"
  case "$root" in /|/usr) root="$(dirname "$r")" ;; esac
  # a small file is a wrapper script (the CUDA one): read the install it points at
  if [[ $(stat -c%s "$r" 2>/dev/null || echo 0) -lt 4096 ]]; then
    c="$(grep -ohE '/opt/nvidia/nsight-systems(-cli)?/[0-9][^"/[:space:]]*' "$r" 2>/dev/null | head -1)"
    [[ -n "$c" ]] && { printf '%s\n' "$c"; return 0; }
  fi
  printf '%s\n' "$root"
}
m8_nsys_mounted() {  # $1 = container: /opt/m8-nsys/{bin/nsys,nsys}, or nothing
  m8_dk exec "$1" bash -lc 'for c in /opt/m8-nsys/bin/nsys /opt/m8-nsys/nsys; do [ -x "$c" ] && { echo "$c"; break; }; done' \
    2>/dev/null | tr -d '\r' | tail -1
}
m8_nsys_in_container() {  # $1 = container: echoes a usable nsys path inside it, or nothing
  m8_dk exec "$1" bash -lc 'command -v nsys || ls -1 /opt/m8-nsys/bin/nsys /opt/m8-nsys/nsys /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | tail -1 || true' \
    2>/dev/null | tr -d '\r' | tail -1
}

# run python3 where the packages are (in the container); M8_EXEC_LOCAL=1 is for the offline mock-server test
m8_py() {  # $1 = container, rest = args to python3
  local c="$1"; shift
  if [[ "${M8_EXEC_LOCAL:-0}" == 1 ]]; then python3 "$@"; else m8_dk exec -w "$M8_REPO" "$c" python3 "$@"; fi
}
m8_json_get() {  # $1 file, $2 dotted key
  python3 - "$1" "$2" <<'PY' 2>/dev/null
import json, sys
d = json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."):
    d = d[int(k)] if isinstance(d, list) else d[k]
print(d)
PY
}

# --- the token: env first, then files; never echoed ---------------------------------------------------------------
m8_token() {
  local f
  if [[ -n "${HF_TOKEN:-}" ]]; then printf '%s' "$HF_TOKEN"; return 0; fi
  if [[ -n "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then printf '%s' "$HUGGING_FACE_HUB_TOKEN"; return 0; fi
  for f in "${M8_TOKEN_FILE:-}" "$M8_ROOT/hf_token" "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token"; do
    [[ -n "$f" && -s "$f" ]] || continue
    tr -d '[:space:]' <"$f"
    return 0
  done
  return 0   # the repos are public; an empty token is a valid state (lower rate limits)
}
m8_token_state() {
  if [[ -n "$(m8_token)" ]]; then printf 'token: set'; else printf 'token: none (public repos, lower rate limit)'; fi
}

# --- the judge's flags, verbatim (serving/RULES.md) ---------------------------------------------------------------
# Only the two path values differ from the judge: they point at the verified local copy of the same bytes
# (M8_USE_HUB_IDS=1 passes the repo ids exactly as the judge does, i.e. straight from the HF cache).
m8_judge_flags() {  # $1 = ckpt path or repo id, $2 = drafter path or repo id; prints one flag per line
  cat <<EOF
--model-path
$1
--speculative-draft-model-path
$2
--tp-size
8
--ep-size
8
--quantization
modelopt_fp4
--moe-runner-backend
marlin
--mem-fraction-static
0.85
--speculative-algorithm
DFLASH
--speculative-num-draft-tokens
8
--enable-hierarchical-cache
--chunked-prefill-size
16384
--context-length
131072
--enable-cache-report
--incremental-streaming-output
--random-seed
1234
--max-running-requests
32
--cuda-graph-max-bs-decode
32
EOF
}
m8_paths() {  # sets M8_ARG_CKPT / M8_ARG_DRAFT
  if [[ "${M8_USE_HUB_IDS:-0}" == 1 ]]; then M8_ARG_CKPT="$M8_HF_CKPT"; M8_ARG_DRAFT="$M8_HF_DRAFT"
  else M8_ARG_CKPT="$M8_CKPT_DIR"; M8_ARG_DRAFT="$M8_DRAFT_DIR"; fi
}
m8_judge_env() { printf '%s\n' SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 SGLANG_TIMEOUT_KEEP_ALIVE=1800; }

# --- run dirs / containers -----------------------------------------------------------------------------------------
m8_stamp() { date -u +%Y%m%dT%H%M%SZ; }
m8_run_dir() {  # $1 = mode (stock|patch|nsys-stock|nsys-patch); echoes a fresh dir and creates it
  local d="$M8_RESULTS/$(m8_stamp)_$1"
  mkdir -p "$d"
  printf '%s\n' "$d"
}
m8_container() {  # $1 = stock|patch|nsys-stock|nsys-patch
  case "$1" in
    stock)      printf 'okc_srv_stock' ;;
    patch)      printf 'okc_srv_patch' ;;
    nsys-stock) printf 'okc_srv_nsys_stock' ;;
    nsys-patch) printf 'okc_srv_nsys_patch' ;;
    *) m8_die "unknown mode '$1' (stock|patch)" ;;
  esac
}
m8_port() { [[ "$1" == stock || "$1" == nsys-stock ]] && printf '%s' "$M8_PORT_STOCK" || printf '%s' "$M8_PORT_PATCH"; }

m8_ensure_container() {  # $1 = container name, $2 = 1 to install the patched checkout
  local name="$1" patched="${2:-0}"
  local -a extra=()
  if (( DRY )); then
    m8_log "would ensure container $name from $M8_IMAGE (--gpus all, --network host, --ipc=host)"
    [[ "$patched" == 1 ]] && m8_install_patch "$name"
    return 0
  fi
  [[ -n "${M8_NSYS_DIR:-}" ]] && extra+=(-v "$M8_NSYS_DIR:/opt/m8-nsys:ro")
  m8_docker_init
  if [[ "$(m8_dk inspect -f '{{.State.Running}}' "$name" 2>/dev/null)" == true ]]; then
    m8_log "container $name is already running (reused)"
  else
    [[ -n "$(m8_dk inspect -f '{{.Name}}' "$name" 2>/dev/null)" ]] && m8_dk rm -f "$name" >/dev/null 2>&1
    m8_log "starting container $name from $M8_IMAGE (--gpus all, --network host, --ipc=host)"
    m8_run m8_dk run -d --name "$name" --gpus all --network host --ipc=host --shm-size "$M8_SHM" \
      --ulimit memlock=-1 --ulimit stack=67108864 --privileged "${extra[@]}" \
      -v "$M8_REPO:$M8_REPO" -v "$M8_ROOT:$M8_ROOT" -v "${HF_HOME_HOST:-$HOME/.cache/huggingface}:/hf_cache" \
      -e HF_HOME=/hf_cache -e HF_HUB_CACHE=/hf_cache/hub -e PYTHONUNBUFFERED=1 \
      -e "HF_TOKEN=$(m8_token)" -e "HUGGING_FACE_HUB_TOKEN=$(m8_token)" \
      -w "$M8_REPO" "$M8_IMAGE" sleep infinity >/dev/null || m8_die "docker run failed for $name"
  fi
  if [[ "$patched" == 1 ]]; then m8_install_patch "$name"; fi
}

m8_install_patch() {  # $1 = container: editable install of the pinned checkout (idempotent, ~10 s)
  local name="$1" mode="${M8_PATCH_MODE:-editable}" cur
  if (( DRY )); then
    printf '+ docker exec -w %s %s python3 -m pip install -e serving/sglang/python --no-deps -q  (if not already active)\n' "$M8_REPO" "$name"
    return 0
  fi
  case "$mode" in
    editable)
      cur="$(m8_dk exec -w "$M8_REPO" "$name" python3 - <<'PY' 2>/dev/null | tail -1
import sglang, os
print(os.path.dirname(os.path.dirname(os.path.abspath(sglang.__file__))))
PY
)"
      if [[ "$cur" == "$M8_REPO/serving/sglang/python" && "${M8_FORCE_REINSTALL:-0}" != 1 ]]; then
        m8_log "patched checkout already installed in $name ($cur)"
      else
        m8_log "installing the patched checkout in $name: pip install -e serving/sglang/python --no-deps"
        local -a pipargs=(-m pip install -e serving/sglang/python --no-deps -q)
        [[ "${M8_FORCE_REINSTALL:-0}" == 1 ]] && pipargs+=(--force-reinstall)
        m8_run m8_dk exec -w "$M8_REPO" "$name" python3 "${pipargs[@]}" \
          || m8_die "pip install -e failed in $name"
        m8_log "patched checkout installed; the image's SGLang is shadowed for this container only"
      fi
      ;;
    diff)
      [[ -s "$M8_REPO/serving/patch.diff" ]] || m8_die "M8_PATCH_MODE=diff but serving/patch.diff is empty/missing"
      m8_log "applying serving/patch.diff inside $name"
      m8_run m8_dk exec -w "$M8_REPO/serving/sglang" "$name" git apply -v "$M8_REPO/serving/patch.diff" \
        || m8_die "git apply failed in $name (already applied? set M8_PATCH_MODE=editable)"
      ;;
    *) m8_die "M8_PATCH_MODE must be editable or diff (got '$mode')" ;;
  esac
  # record what exactly is patched: commit + diff size, into each run dir by the caller
}

m8_patch_fingerprint() {  # echoes "commit=<sha> diff=<sha256|none> dirty=<n files>" (best effort)
  local g="$M8_REPO/serving/sglang" sha diff d=missing n=0
  sha="$(git -C "$g" rev-parse --short HEAD 2>/dev/null || echo '?')"
  if [[ -s "$M8_REPO/serving/patch.diff" ]]; then
    d="$(sha256sum "$M8_REPO/serving/patch.diff" | cut -c1-12)"
  fi
  n="$(git -C "$g" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
  printf 'commit=%s diff=%s dirty=%s' "$sha" "$d" "$n"
}

# --- HTTP ---------------------------------------------------------------------------------------------------------
m8_http_ok() {  # $1 = port; 0 when the server answers
  curl -sf -m 5 "http://127.0.0.1:$1/health_generate" >/dev/null 2>&1 && return 0
  curl -sf -m 5 "http://127.0.0.1:$1/get_model_info" >/dev/null 2>&1
}
m8_wait_ready() {  # $1 port, $2 timeout s, $3 log file, $4 label
  local port="$1" timeout="$2" log="$3" label="${4:-server}" t0 elapsed last=0
  t0=$(date +%s)
  while :; do
    if m8_http_ok "$port"; then
      elapsed=$(( $(date +%s) - t0 ))
      m8_log "$label is ready on port $port after ${elapsed}s"
      return 0
    fi
    elapsed=$(( $(date +%s) - t0 ))
    (( elapsed >= timeout )) && { m8_log "$label did not become ready within ${timeout}s"; return 1; }
    # every 30 s: one line of evidence, plus a warning when the 90 min judge budget gets close
    if (( elapsed - last >= 30 )); then
      last=$elapsed
      m8_log "$label not ready yet (${elapsed}s); last log line: $(tail -1 "$log" 2>/dev/null | cut -c1-140)"
      if (( elapsed > 3600 )); then m8_log "WARN ${elapsed}s elapsed: the judge's whole run is capped at 90 min"; fi
    fi
    sleep 5
  done
}

# --- server lifetime ----------------------------------------------------------------------------------------------
m8_server_pid() {  # $1 = container -> pid of the launch_server process inside it (empty when none)
  (( DRY )) && return 0
  m8_dk exec "$1" bash -c "pgrep -f 'sglang.launch_server' | head -1" 2>/dev/null | tr -d '\r'
}
m8_server_stop() {  # $1 = container, $2 = grace s
  local name="$1" grace="${2:-120}" pid
  pid="$(m8_server_pid "$name")"
  [[ -n "$pid" ]] || { m8_log "no server running in $name"; return 0; }
  m8_log "stopping the server in $name (pid $pid, grace ${grace}s)"
  m8_run m8_dk exec "$name" kill -TERM "$pid" 2>/dev/null || true
  local t=0
  while (( t < grace )); do
    [[ -z "$(m8_server_pid "$name")" ]] && { m8_log "server stopped after ${t}s"; return 0; }
    sleep 2; t=$((t + 2))
  done
  m8_log "server did not exit in ${grace}s: SIGKILL"
  m8_run m8_dk exec "$name" bash -c "pkill -9 -f 'sglang.launch_server'" 2>/dev/null || true
}

m8_start_server() {  # $1 container, $2 port, $3 run dir, $4 label; uses M8_SERVER_CMD (array) + M8_SERVER_ENV
  local name="$1" port="$2" rd="$3" label="$4"
  local log="$rd/server-$label.log" pidf="$rd/server-$label.pid"
  local -a envs=() e
  for e in "${M8_SERVER_ENV[@]}"; do envs+=(-e "$e"); done
  m8_log "$label: launching with the judge's flags (log: $log)"
  printf '%s\n' "${M8_SERVER_CMD[@]}" >"$rd/server-$label.argv"
  printf '%s\n' "${M8_SERVER_ENV[@]}" >"$rd/server-$label.env"
  if (( DRY )); then
    printf '+ %s exec -d -w %s %s %s bash -c "echo \\$\\$ > %s; exec %s > %s 2>&1"\n' \
      "${M8_DOCKER[*]:-docker}" "$M8_REPO" "${envs[*]}" "$name" "$pidf" "${M8_SERVER_CMD[*]}" "$log"
    return 0
  fi
  m8_dk exec -d -w "$M8_REPO" "${envs[@]}" "$name" bash -c \
    "echo \$\$ > '$pidf'; exec $(printf '%q ' "${M8_SERVER_CMD[@]}") >'$log' 2>&1"
  sleep 2
  if [[ -z "$(m8_server_pid "$name")" && -z "$(cat "$pidf" 2>/dev/null)" ]]; then
    tail -20 "$log" 2>/dev/null >&2
    m8_die "$label: the server died at startup (log above)"
  fi
}

m8_gpu_free_check() {  # refuses to start a server while something else holds the GPUs
  local used n
  (( DRY )) && return 0
  n="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')"
  used="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')"
  if (( used > 0 )); then
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/  /' >&2
    [[ "${M8_FORCE:-0}" == 1 ]] || m8_die "$used process(es) already use the GPUs (M8_FORCE=1 to start anyway)"
  fi
  [[ "$n" == 8 ]] || m8_log "WARN nvidia-smi lists $n GPU(s), the judge's node has 8 (tp-size 8 will fail below 8)"
}

m8_require_setup() {  # the checkpoint + drafter are verified before anything tries to load them
  [[ -f "$M8_STATE/ckpt.verified" ]] || m8_die "checkpoint not verified yet: run 'bash h200/multi8/setup.sh' ($M8_CKPT_DIR)"
  [[ -f "$M8_STATE/draft.verified" ]] || m8_die "drafter not verified yet: run 'bash h200/multi8/setup.sh'"
  [[ -f "$M8_CKPT_DIR/config.json" ]] || m8_die "no config.json in $M8_CKPT_DIR (incomplete download?)"
  [[ -f "$M8_DRAFT_DIR/config.json" ]] || m8_die "no config.json in $M8_DRAFT_DIR (incomplete download?)"
}

# --- one server per mode: bring up / stop / status ----------------------------------------------------------------
m8_port_in_use() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null && { exec 3>&-; return 0; } || return 1; }

m8_bring_up() {  # $1 = stock|patch, $2 = run dir; honours M8_START_TIMEOUT, M8_EXTRA_ENV, M8_FORCE
  local mode="$1" rd="$2"
  local container port
  container="$(m8_container "$mode")"
  port="$(m8_port "$mode")"
  m8_require_setup
  m8_docker_init
  [[ "${M8_FORCE:-0}" == 1 ]] || m8_gpu_free_check
  # only one 8-GPU server can run on the node: stop any server in the other containers first
  local other
  for other in "$(m8_container stock)" "$(m8_container patch)" "$(m8_container nsys-stock)" "$(m8_container nsys-patch)"; do
    [[ "$other" == "$container" ]] && continue
    if [[ -n "$(m8_server_pid "$other" 2>/dev/null)" ]]; then
      m8_log "stopping the server in $other first (one node, one server)"
      m8_server_stop "$other" 180
    fi
  done
  if (( ! DRY )) && m8_port_in_use "$port"; then
    m8_die "port $port is already in use on the host (another server? ss -ltnp | grep $port)"
  fi
  m8_ensure_container "$container" "$([[ "$mode" == patch ]] && echo 1 || echo 0)"
  m8_paths
  local -a cmd=()
  [[ -n "${M8_SERVER_PREFIX+x}" ]] && cmd+=("${M8_SERVER_PREFIX[@]}")
  cmd+=(python3 -m sglang.launch_server)
  while IFS= read -r l; do cmd+=("$l"); done < <(m8_judge_flags "$M8_ARG_CKPT" "$M8_ARG_DRAFT")
  M8_SERVER_CMD=("${cmd[@]}")
  M8_SERVER_ENV=()
  while IFS= read -r l; do M8_SERVER_ENV+=("$l"); done < <(m8_judge_env)
  local e; for e in ${M8_EXTRA_ENV:-}; do M8_SERVER_ENV+=("$e"); done
  date +%s >"$rd/server-$mode.start"
  m8_start_server "$container" "$port" "$rd" "$mode"
  if (( DRY )); then m8_log "dry run: not waiting for the $mode server"; return 0; fi
  m8_wait_ready "$port" "${M8_START_TIMEOUT:-2400}" "$rd/server-$mode.log" "$mode server" || {
    m8_log "startup failed; last 30 lines of $rd/server-$mode.log:"
    tail -30 "$rd/server-$mode.log" 2>/dev/null >&2 || true
    return 1
  }
  m8_write_launch_json "$mode" "$container" "$port" "$rd"
  return 0
}

m8_write_launch_json() {  # $1 mode, $2 container, $3 port, $4 run dir
  local mode="$1" container="$2" port="$3" rd="$4" ready load img
  ready="$(date -u +%FT%TZ)"; load=""
  if [[ -s "$rd/server-$mode.start" ]]; then
    load="$(( $(date +%s) - $(cat "$rd/server-$mode.start") ))s"
  fi
  img="$(m8_dk image inspect -f '{{index .RepoDigests 0}}' "$M8_IMAGE" 2>/dev/null || echo '?')"
  python3 - "$rd/launch-$mode.json" <<PY
import json, os, sys
argv = open(os.path.join("$rd", "server-$mode.argv")).read().splitlines()
env = [l for l in open(os.path.join("$rd", "server-$mode.env")).read().splitlines() if l]
sys.stdout = sys.stderr
json.dump({
    "mode": "$mode", "container": "$container", "image": "$M8_IMAGE", "image_id": "$img",
    "port": int("$port"), "ready_utc": "$ready", "startup_seconds": "$load",
    "checkpoint": os.path.basename("$M8_ARG_CKPT"), "drafter": os.path.basename("$M8_ARG_DRAFT"),
    "model_path": "$M8_ARG_CKPT", "draft_path": "$M8_ARG_DRAFT",
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
    "argv": argv, "env": env, "patch": "$(m8_patch_fingerprint)",
    "note": "judge flags verbatim (serving/RULES.md); only the two path values point at the verified local copy",
}, open(sys.argv[1], "w"), indent=2)
PY
  printf '%s\n' "$rd" >"$M8_STATE/current-$mode"
  m8_log "launch record: $rd/launch-$mode.json"
}

m8_server_state() {  # $1 = mode
  local container port pid
  container="$(m8_container "$1")"; port="$(m8_port "$1")"
  m8_docker_init
  pid="$(m8_server_pid "$container" 2>/dev/null)"
  if [[ -n "$pid" ]]; then
    local health="not answering yet"
    m8_http_ok "$port" && health="healthy"
    echo "running (container $container, pid $pid, port $port, $health)"
    m8_dk exec "$container" ps -o etime=,rss=,args= -p "$pid" 2>/dev/null | cut -c1-160 | sed 's/^/  /'
  else
    echo "not running (container $container)"
  fi
}
