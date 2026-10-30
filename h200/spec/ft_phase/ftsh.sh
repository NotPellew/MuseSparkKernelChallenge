#!/usr/bin/env bash
# Shared shell helpers of ft2.sh / phase.sh (source it; never run it). Pattern from h200/spec/c7_ncuclock/c7.sh:
#   the worker kills a job with `timeout -s TERM -k 10`; GNU `timeout` makes its OWN process group, so every step runs
#   in the background + `wait` (a trapped TERM interrupts `wait` at once) and the trap kills the step's whole group.
# Needs: REPO (repo root), OUT (result dir), PY (python, default python3). Sets: CHILD LOGGER NCU NSYS.
PY=${PY:-python3}
CHILD=""; LOGGER=""; NCU=""; NSYS=""
ft_cleanup() {
  if [[ -n "$CHILD" ]]; then kill -TERM -- "-$CHILD" 2>/dev/null; kill -TERM "$CHILD" 2>/dev/null; fi
  [[ -n "$LOGGER" ]] && kill "$LOGGER" 2>/dev/null
  kill $(jobs -p) 2>/dev/null
}
ft_trap() {   # ft_trap <summary-command...>: partial summary + exit 143 on TERM / INT
  FT_ON_TERM=("$@")
  trap 'echo "FT TERM/INT at $(date -u +%T): partial summary"; ft_cleanup; "${FT_ON_TERM[@]}" || true; exit 143' TERM INT
  trap ft_cleanup EXIT
}
ft_step() {   # ft_step <name> <timeout-s> <cmd...>: logs to $OUT/<name>.log, never aborts the script, returns the rc
  local n=$1 to=$2; shift 2
  echo "== step $n (timeout ${to}s) $(date -u +%T)"
  timeout -k 10 "$to" "$@" > "$OUT/$n.log" 2>&1 &
  CHILD=$!
  wait $CHILD; local rc=$?
  CHILD=""
  echo "   $n rc=$rc"; [[ $rc != 0 ]] && tail -4 "$OUT/$n.log" | cut -c1-240 | sed 's/^/   | /'
  return $rc
}
ft_step_smi() {   # ft_step_smi <name> <timeout-s> <cmd...>: like ft_step with a 100 ms nvidia-smi log alongside (P4)
  local n=$1
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,utilization.gpu,power.draw --format=csv,noheader -lms 100 > "$OUT/smi_$n.csv" 2>&1 &
  LOGGER=$!
  sleep 0.5
  ft_step "$@"; local rc=$?
  sleep 0.5; kill $LOGGER 2>/dev/null; wait $LOGGER 2>/dev/null; LOGGER=""
  return $rc
}
ft_find_tools() {
  if [[ -n "${OKC_NCU:-}" && -x "${OKC_NCU}" ]]; then NCU=$OKC_NCU
  elif command -v ncu >/dev/null 2>&1; then NCU=$(command -v ncu)
  else for c in /usr/local/cuda/bin/ncu /usr/local/cuda-*/bin/ncu /opt/nvidia/nsight-compute/*/ncu; do [[ -x "$c" ]] && { NCU=$c; break; }; done; fi
  if [[ -n "${OKC_NSYS:-}" && -x "${OKC_NSYS}" ]]; then NSYS=$OKC_NSYS
  elif command -v nsys >/dev/null 2>&1; then NSYS=$(command -v nsys)
  else for c in /usr/local/cuda/bin/nsys /usr/local/cuda-*/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys; do [[ -x "$c" ]] && { NSYS=$c; break; }; done; fi
}
ft_cand() {   # ft_cand <BOARD.json key>: prints the candidate file after checking its sha256 against BOARD.json
  $PY - "$REPO/h200/BOARD.json" "$1" "$REPO" <<'PYEOF'
import hashlib, json, sys
b = json.load(open(sys.argv[1]))[sys.argv[2]]
f = sys.argv[3] + "/" + b["file"]
h = hashlib.sha256(open(f, "rb").read()).hexdigest()
if h != b["sha256"]:
    print("SHA MISMATCH", f, h, b["sha256"], file=sys.stderr); sys.exit(1)
print(f)
PYEOF
}
ft_done() { touch "$OUT/.done_$1"; }
ft_is_done() { [[ -f "$OUT/.done_$1" && "${FORCE:-0}" != 1 ]]; }
ft_export_ncu() {   # ft_export_ncu <rep-prefix> <log>: raw / source / details exports of a report (each failure is recorded, not fatal)
  local p=$1 log=$2
  [[ -f "$p.ncu-rep" ]] || { echo "   no report $p.ncu-rep"; return 1; }
  timeout 300 $NCU -i "$p.ncu-rep" --page raw --csv --print-units base > "$p.raw.csv" 2>>"$log"
  timeout 600 $NCU -i "$p.ncu-rep" --page source --print-source sass --csv > "$p.sass.csv" 2>>"$log"
  [[ "${NCU_DETAILS:-0}" == 1 ]] && timeout 300 $NCU -i "$p.ncu-rep" --page details > "$p.details.txt" 2>>"$log"
  echo "   exported $(wc -l < "$p.raw.csv" 2>/dev/null) raw lines, $(wc -l < "$p.sass.csv" 2>/dev/null) sass lines"
}
