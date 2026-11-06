#!/usr/bin/env bash
# LOCAL REHEARSAL 3 of M0e v3 stage 2b on the RTX 5070 Ti. NOT a stage 2b pass; never recorded in STAGES.log.
# Yannic's GO 2026-11-06 (AskUserQuestion): a third run, once only, all three arms and the output match; 16 GB container,
# about 12.5 GB VRAM, at least 14 GB free on the root disk at start. Identical to rehearsal 2 (same exact-match tolerance,
# same 2-GiB disk floor) plus a disk logger: root free space, work dir, container writable layer, /var/tmp, and the sizes
# of the other writers seen in rehearsal 2 (T3's state db + WAL, OpenCode's db, the repo's git packs).
# Same as rehearsal 1 (tests/out/local_rehearsal/), plus ONE harness-only tolerance: an arm whose real gate fails only on
# the rehearsal's own launcher-wrapper finding, matched exactly (tolerant_gate.py), continues; any other finding stops it.
# The sealed packet is checked with md5sum -c MD5SUMS_m0e before (refuse) and after. GPU memory above 13,500 MiB aborts.
# Runs v3's REAL stage 2b code: box/flow.sh's flow_main with the stage 2b step functions, cleanup() and final_verdicts()
# taken verbatim from box/run_m0e.sh, the real arm driver, overlay builder, scorer, handoff checks and verdicts.
# Local deviations (all recorded in README.md here): a docker shim adding --memory=16g --memory-swap=16g and
# SGLANG_FORCE_FUSED_OP_BACKEND=triton to `docker run`; the arm driver's test-only --launcher pointing at a wrapper that
# appends the PC flags of serving/tools/verification_20261106/inner.sh (the scorer flags it as non-pinned, as it must);
# s3_run is a stub (stage 3 never runs here); no watchdog / idle guard (IDLE_FLAG points into the work dir); a chown from
# inside container 2b before its teardown (this PC has no passwordless sudo). Pre-checks and a memory monitor guard the PC.
#   OKC_MEM=6G dev/gpurun bash serving/m0e_20261105_v3/tests/out/local_rehearsal_3/run_local_rehearsal_3.sh
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
cd "$REPO" || exit 2
M0E="serving/m0e_20261105_v3"; RPB="serving/m0_20261104_realprobe"; TINYT="serving/tools/tiny_muse"
IMAGE=lmsysorg/sglang:dev-muse-spark-open
OUT="$REPO/$M0E/tests/out/local_rehearsal_3"
HERE2="$OUT"
LOG="$OUT/rehearsal.log"
exec > >(tee -a "$LOG") 2>&1
say() { echo "[rehearsal $(date -u +%H:%M:%S)] $*"; }
say "LOCAL REHEARSAL 3 (not a stage 2b pass) start; repo $REPO"
( cd "$M0E" && md5sum -c --quiet MD5SUMS_m0e ) > "$OUT/md5sums_before.txt" 2>&1 \
  && say "sealed packet: md5sum -c MD5SUMS_m0e OK (before)" || { say "REFUSED: the sealed packet does not verify"; exit 3; }
ls /dev/shm > "$OUT/dev_shm_before.txt" 2>/dev/null

# ---------------------------------------------------------------- pre-checks (Yannic's conditions)
apps="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1)"
running="$(docker ps --format '{{.Names}} {{.Image}}' 2>&1)"
memk=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
others="$(pgrep -af 'm0e_20261105_v3/tests/[a-z_]+\.py' 2>/dev/null)"
freeg=$(df -BG --output=avail /var/tmp | tail -1 | tr -dc 0-9)
say "pre: GPU compute apps [${apps}] | running containers [${running}] | MemAvailable $((memk / 1024)) MiB | other jobs [${others}] | /var/tmp free ${freeg} GB"
{ echo "gpu_apps=$apps"; echo "containers=$running"; echo "mem_available_kib=$memk"; echo "other_jobs=$others"; echo "var_tmp_free_gb=$freeg"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; } > "$OUT/precheck.txt" 2>&1
[[ -z "$apps" ]] || { say "REFUSED: a process is on the GPU"; exit 3; }
[[ -z "$running" ]] || { say "REFUSED: a container is running"; exit 3; }
(( memk >= 20 * 1024 * 1024 )) || { say "REFUSED: MemAvailable below 20 GiB"; exit 3; }
[[ -z "$others" ]] || { say "REFUSED: another job of mine runs"; exit 3; }
(( freeg >= 14 )) || { say "REFUSED: under 14 GB free on /var/tmp (the root disk)"; exit 3; }

# ---------------------------------------------------------------- work dir, real code
W="$(mktemp -d /var/tmp/m0e3reh_XXXXXX)"
trap 'rm -rf "$W"' EXIT
export IDLE_FLAG="$W/NO_IDLE_SHUTDOWN"
python3 -I - "$M0E/box/run_m0e.sh" "$W/funcs.sh" "$W/consts.sh" "$W/tree.sh" <<'EOF'
import re, sys
src = open(sys.argv[1]).read().splitlines()
want = ["stop_fetcher", "cleanup", "s2b_setup", "s2b_arm", "s2b_gate_arm", "s2b_skip_rest", "s2b_teardown", "s2b_score_final",
        "s3_not_run", "s3_handoff_ok", "final_cleanup", "final_verdicts", "c2b", "c2a"]
out, i = [], 0
while i < len(src):
    m = re.match(r"^([a-z0-9_]+)\(\) \{", src[i])
    if m and m.group(1) in want:
        if src[i].rstrip().endswith("}"):
            out.append(src[i]); want.remove(m.group(1)); i += 1; continue
        j = next(k for k in range(i + 1, len(src)) if src[k] == "}")
        out += src[i:j + 1]; want.remove(m.group(1)); i = j + 1; continue
    i += 1
assert not want, f"not found in run_m0e.sh: {want}"
text = "\n".join(out) + "\n"
old = '"${extra[@]}" > "$D2B/$arm.driver.log" 2>&1'
assert text.count(old) == 1
text = text.replace(old, '"${extra[@]}" --launcher "$REH_LAUNCHER" > "$D2B/$arm.driver.log" 2>&1')   # deviation 2
open(sys.argv[2], "w").write(text)
consts = [l for l in src if re.match(r"^(S2B_[A-Z0-9_]+=|STAGE2B_CAP=)", l)]
open(sys.argv[3], "w").write("\n".join(consts) + "\n")
a = next(k for k, l in enumerate(src) if l.startswith('bounded 120 cp -r serving/sglang/python/sglang "$TREE/python/"'))
b = next(k for k, l in enumerate(src) if l.startswith('cp "$M0E/manifest/tree_m0e.md5" "$RESULTS/tree_m0e.md5"'))
open(sys.argv[4], "w").write("\n".join(src[a:b + 1]) + "\n")
print("EXTRACTED", len(out), "lines of functions,", len(consts), "constant lines,", b - a + 1, "tree lines")
EOF
[[ $? == 0 ]] || { say "REFUSED: could not extract the real functions"; rm -rf "$W"; exit 3; }
cp "$W/funcs.sh" "$W/consts.sh" "$W/tree.sh" "$OUT/"   # receipts: exactly what ran

# shellcheck source=/dev/null
source "$RPB/box/rp_lib.sh"
# shellcheck source=/dev/null
source "$W/consts.sh"
printf '#!/usr/bin/env bash\n# LOCAL REHEARSAL docker shim: only `docker run` gains the 16-GB limit and the Triton fused-op env\nif [[ "$1" == run ]]; then shift; exec docker run --memory=16g --memory-swap=16g -e SGLANG_FORCE_FUSED_OP_BACKEND=triton "$@"; fi\nexec docker "$@"\n' > "$W/docker_shim.sh"
chmod 755 "$W/docker_shim.sh"
DOCKER=("$W/docker_shim.sh")
START=$(date +%s); HARD_END=$(( START + STAGE2B_CAP + 960 )); STAGE_END=$(( HARD_END - 120 )); KEEP=0
RESULTS="$OUT/results"; rm -rf "$RESULTS"; mkdir -p "$RESULTS/fetch" "$RESULTS/02b_tiny"
TREE="$W/tree"; SCRATCH="$W/scratch"; S2B="$SCRATCH/stage2b"; mkdir -p "$TREE/python" "$S2B"
WD_STATE="$W/wd_state"; : > "$WD_STATE"
stop_watchdog() { :; }
say "base: the launcher's section 0 check of serving/sglang/python against the pinned 5,526-file a55ab7d5 list"
bounded 180 md5sum -c --quiet "$RPB/manifest/sglang_base_tree.md5" > "$OUT/base_tree_check.txt" 2>&1 \
  && say "base list ok" || { say "base list FAILED (see base_tree_check.txt)"; exit 4; }
say "tree: the launcher's own section 2 lines (base restore against this PC's working tree, which carries the M0d overlay)"
# shellcheck source=/dev/null
source "$W/tree.sh" || { say "tree build refused"; rm -rf "$W"; exit 4; }
say "tree ok: $(wc -l < "$RESULTS/tree_files_removed.txt") file(s) removed, list exact, patch applied, tree_m0e.md5 ok"
C2B="m0e2b_reh_$$_$(date +%s)"; CNAME="$C2B"; D2B="$RESULTS/02b_tiny"
T2B_END=$(( $(date +%s) + STAGE2B_CAP )); T2B_ARMS_END=$(( T2B_END - S2B_TEARDOWN - S2B_SCORE ))
X2B=("${DOCKER[@]}" exec "$C2B"); S3_RAN=0; CLEANUP_VERIFIED=0
# shellcheck source=/dev/null
source "$W/funcs.sh"
# shellcheck source=/dev/null
source "$M0E/box/flow.sh"
REH_LAUNCHER="$S2B/launch_rehearsal.sh"
printf '#!/usr/bin/env bash\n# LOCAL REHEARSAL ONLY: launch_tiny.sh + the RTX 5070 Ti flags of serving/tools/verification_20261106/inner.sh\nexec bash %s/serving/tools/tiny_muse/launch_tiny.sh --cuda-graph-max-bs-prefill 2048 --mem-fraction-static 0.6 --hicache-ratio 0.2 "$@"\n' "$REPO" > "$REH_LAUNCHER"
REH_MD5="$(md5sum "$REH_LAUNCHER" | cut -c1-32)"
eval "$(declare -f s2b_gate_arm | sed '1s/s2b_gate_arm/s2b_gate_arm_real/')"
s2b_gate_arm() {  # REHEARSAL 2 tolerance: only the wrapper's own launcher finding, matched exactly (tolerant_gate.py)
  s2b_gate_arm_real "$1" && return 0
  if python3 -I "$HERE2/tolerant_gate.py" --gate "$D2B/$1.gate.json" --arm "$1" --launcher "$REH_LAUNCHER" --md5 "$REH_MD5" >> "$D2B/$1.tolerance.log" 2>&1; then
    say "arm $1: its gate failed only on the rehearsal launcher wrapper: tolerated (rehearsal only)"; return 0
  fi
  say "arm $1: its gate failed on a finding the rehearsal does not tolerate: stop"; return 1
}
eval "$(declare -f s2b_teardown | sed '1s/s2b_teardown/s2b_teardown_real/')"
s2b_teardown() {   # deviation 5: this PC has no passwordless sudo, so give root's files back before the container goes
  "${X2B[@]}" chown -R "$(id -u):$(id -g)" "$RESULTS" >/dev/null 2>&1 || true
  s2b_teardown_real
}
s3_run() {   # deviation 3: stage 3 never runs in a rehearsal
  say "s3_run REACHED (stage 3 is never run in a local rehearsal)"
  mkdir -p "$RESULTS/30_stage3"; echo "not run: local rehearsal" > "$RESULTS/30_stage3/not_run"
}

# ---------------------------------------------------------------- memory monitor (abort before the PC swaps)
( while [[ ! -e "$W/monitor_stop" ]]; do
    m=$(awk '/MemAvailable/{print $2}' /proc/meminfo); g=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    sw=$(awk '/SwapFree/{f=$2} /SwapTotal/{t=$2} END{print t-f}' /proc/meminfo)
    echo "$(date -u +%H:%M:%S),$((m / 1024)),${g:-NA},$((sw / 1024)),$(df -m --output=avail /var/tmp | tail -1 | tr -dc 0-9)" >> "$OUT/monitor.csv"
    if (( m < 4 * 1024 * 1024 )); then
      echo "ABORT $(date -u +%H:%M:%S): MemAvailable $((m / 1024)) MiB < 4 GiB: killing $C2B" >> "$OUT/ABORTED_MEMORY"
      docker kill "$C2B" > /dev/null 2>&1
    fi
    dk=$(df -k --output=avail /var/tmp | tail -1 | tr -dc 0-9)
    if (( dk < 2 * 1024 * 1024 )); then
      echo "ABORT $(date -u +%H:%M:%S): /var/tmp has $((dk / 1024)) MiB free < 2 GiB: killing $C2B" >> "$OUT/ABORTED_DISK"
      docker kill "$C2B" > /dev/null 2>&1
    fi
    if [[ "${g:-0}" =~ ^[0-9]+$ ]] && (( g > 13500 )); then
      echo "ABORT $(date -u +%H:%M:%S): GPU memory ${g} MiB > 13,500 MiB: killing $C2B" >> "$OUT/ABORTED_GPU"
      docker kill "$C2B" > /dev/null 2>&1
    fi
    sleep 2
  done ) &
MON=$!
echo "utc,mem_available_mib,gpu_used_mib,swap_used_mib,var_tmp_free_mib" > "$OUT/monitor.csv"
# ---- disk logger (who writes the root disk?): fast sizes every 2 s, the container layer every 4 s, /var/tmp every 10 s
sz() { stat -c %s "$1" 2>/dev/null || echo 0; }
echo "utc,root_free_mib,workdir_mib,t3_db_mib,t3_wal_mib,opencode_db_mib,git_pack_mib" > "$OUT/disk_fast.csv"
( while [[ ! -e "$W/monitor_stop" ]]; do
    echo "$(date -u +%H:%M:%S),$(df -m --output=avail / | tail -1 | tr -dc 0-9),$(du -sm "$W" 2>/dev/null | cut -f1),$(( $(sz "$HOME/.t3/userdata/statev2.sqlite") >> 20 )),$(( $(sz "$HOME/.t3/userdata/statev2.sqlite-wal") >> 20 )),$(( $(sz "$HOME/.local/share/opencode/opencode.db") >> 20 )),$(du -sm "$REPO/.git/objects/pack" 2>/dev/null | cut -f1)" >> "$OUT/disk_fast.csv"
    sleep 2
  done ) &
DFAST=$!
echo "utc,container_size,var_tmp_mib" > "$OUT/disk_slow.csv"
( n=0; while [[ ! -e "$W/monitor_stop" ]]; do
    cs="$(timeout 10 docker ps -s --filter "name=^${C2B}\$" --format '{{.Size}}' 2>/dev/null | tr ',' ';')"
    vt=""; (( n % 3 == 0 )) && vt="$(timeout 20 du -sm /var/tmp 2>/dev/null | cut -f1)"
    echo "$(date -u +%H:%M:%S),${cs:-none},${vt}" >> "$OUT/disk_slow.csv"
    n=$((n + 1)); sleep 4
  done ) &
DSLOW=$!

# ---------------------------------------------------------------- the real flow (in a subshell: final_verdicts exits)
say "flow_main start (stage 2b cap ${STAGE2B_CAP}s)"
( flow_main ); FLOW_RC=$?
say "flow_main exit $FLOW_RC"
touch "$W/monitor_stop"; wait "$MON" "$DFAST" "$DSLOW" 2>/dev/null

# ---------------------------------------------------------------- post-checks, cleanup of everything this run made
docker rm -f "$C2B" > /dev/null 2>&1
left="$(docker ps -a --filter "name=^${C2B}\$" -q)"
apps="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1)"
pkill -f "$REPO/$M0E/box/idle_guard.sh release 900" 2>/dev/null
ls /dev/shm > "$OUT/dev_shm_after.txt" 2>/dev/null
newshm="$(comm -13 <(sort "$OUT/dev_shm_before.txt") <(sort "$OUT/dev_shm_after.txt") | grep -E '^(sem\.mp-|sglang_)' || true)"
if [[ -n "$newshm" ]]; then   # SGLang's leftovers under --ipc=host (rehearsal 1), root-owned: removed with a one-off container
  echo "$newshm" > "$OUT/dev_shm_removed.txt"
  docker run --rm -v /dev/shm:/dev/shm --entrypoint rm "$IMAGE" -f $(sed 's#^#/dev/shm/#' "$OUT/dev_shm_removed.txt") > /dev/null 2>&1
fi
( cd "$M0E" && md5sum -c --quiet MD5SUMS_m0e ) > "$OUT/md5sums_after.txt" 2>&1 \
  && say "sealed packet: md5sum -c MD5SUMS_m0e OK (after)" || say "sealed packet: md5sum -c MD5SUMS_m0e FAILED (after)"
{ echo "flow_rc=$FLOW_RC"; echo "container_left=[$left]"; echo "gpu_apps_after=[$apps]"; echo "mem_available_mib=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1024 ))"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader; } > "$OUT/postcheck.txt" 2>&1
rm -rf "$W"
say "post: container left [$left], GPU compute apps [$apps], work dir removed: $([[ -e "$W" ]] && echo NO || echo yes)"
say "LOCAL REHEARSAL 3 end (not a stage 2b pass)"
exit "$FLOW_RC"
