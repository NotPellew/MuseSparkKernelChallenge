#!/usr/bin/env bash
# FT-1 full timing run (README.md). One group per queue line; every step is resumable (a step whose .done_<step> marker
# exists is skipped unless FT1_FORCE=1) and writes only under $R/<problem>/<pass>/.
#   bash h200/spec/ft1/ft1.sh p0                                   capability probe (~2-3 min, on MoE c1b bs1)
#   bash h200/spec/ft1/ft1.sh <dec|moe|att>-<p1|p1s|p2|p3>         p1 clean timing (3 processes: main + SGLang + checks,
#                                                                  A/A, poller OFF), p1s in-graph stamps (decode, MoE),
#                                                                  p2 nsys per side + gpu-metrics, p3 ncu node / graph / base
#   bash h200/spec/ft1/ft1.sh report                               the CSVs + report.md (CPU)
# Every step but the poller-OFF one runs with an nvidia-smi 100 ms log (P4) beside its log: clk_<step>.csv.
# Steps run in the background + `wait` with a TERM trap that kills the step's process group: GNU timeout makes its own
# group, so the worker's outer `timeout -s TERM -k 10` would not reach ncu / nsys / python otherwise (c7.sh rev 2).
# Exit 1 if any step failed (failures are recorded; later steps still run). Never exits early on a profiler failure.
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=h200/spec/ft1
R=${FT1_RES:-h200/results/ft1}
G=${1:?group}
(cd $D && md5sum -c --quiet MD5SUMS) || { echo "FT1 MD5 MISMATCH vs $D/MD5SUMS"; exit 1; }
LOGGER=""; CHILD=""; FAIL=0; BASECLK=0
# must-fix 4 (KernelLab zw, T3 2026-10-31): a KILLED `--clock-control base` run may leave the SM clock at base for the next
# jobs (C7 lesson). While the base subset runs BASECLK=1, and every exit path (normal, TERM / INT trap, EXIT) re-applies the
# box's standard lock from `remote_dev.sh up` (-lgc 1980,1980 / -lmc 3201,3201; idempotent) and logs the clocks after it.
restore_clocks() {
  local a b
  a=$(nvidia-smi -lgc 1980,1980 2>&1 | tail -1); b=$(nvidia-smi -lmc 3201,3201 2>&1 | tail -1)
  echo "clock restore after the base subset: -lgc: ${a:0:120} | -lmc: ${b:0:120}"
  nvidia-smi --query-gpu=clocks.sm,clocks.mem,clocks_event_reasons.active --format=csv,noheader 2>&1 | tail -1 | sed 's/^/clocks after restore (IDLE read, not a lock readback; the next group'"'"'s P4 log shows the clock under load): /'
  BASECLK=0
}
cleanup() { if [[ -n "$CHILD" ]]; then kill -TERM -- "-$CHILD" 2>/dev/null; kill -TERM "$CHILD" 2>/dev/null; fi
            [[ -n "$LOGGER" ]] && kill "$LOGGER" 2>/dev/null; kill $(jobs -p) 2>/dev/null
            [[ $BASECLK == 1 ]] && restore_clocks; }
trap cleanup EXIT
trap 'echo "FT1 $G TERM/INT at $(date -u +%T): partial results kept"; cleanup
      nvidia-smi --query-gpu=clocks.sm,clocks.mem,clocks_event_reasons.active --format=csv 2>&1 | tail -1; exit 143' TERM INT
NSYS=""; NCU=""
[[ -n "${OKC_NSYS:-}" && -x "${OKC_NSYS}" ]] && NSYS=$OKC_NSYS
[[ -z "$NSYS" ]] && NSYS=$(command -v nsys || true)
if [[ -z "$NSYS" ]]; then for c in /usr/local/cuda/bin/nsys /usr/local/cuda-*/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys; do [[ -x "$c" ]] && { NSYS=$c; break; }; done; fi
[[ -n "${OKC_NCU:-}" && -x "${OKC_NCU}" ]] && NCU=$OKC_NCU
[[ -z "$NCU" ]] && NCU=$(command -v ncu || true)
if [[ -z "$NCU" ]]; then for c in /usr/local/cuda/bin/ncu /usr/local/cuda-*/bin/ncu /opt/nvidia/nsight-compute/*/ncu; do [[ -x "$c" ]] && { NCU=$c; break; }; done; fi
DRV="python3 $D/ft1_drv.py"
MET="gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,sm__cycles_elapsed.avg,sm__cycles_active.avg,dram__bytes_read.sum,dram__bytes_write.sum"
echo "FT1 $G start $(date -u +%FT%TZ) nsys=${NSYS:-MISSING} ncu=${NCU:-MISSING}"
md5sum $D/*.py $D/*.sh | cut -c1-8 | tr '\n' ' '; echo
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem,power.limit,clocks_event_reasons.active --format=csv,noheader

cap() {   # cap <key> -> the P0 value (empty when P0 has not run: then every tool is tried and a failure is the result)
  python3 -c "import json,sys; print(json.load(open('$R/p0/capability.json')).get('$1',''))" 2>/dev/null
}
step() {  # step <name> <timeout s> <poll 0|1> <out dir> <cmd...>
  local n=$1 to=$2 poll=$3 out=$4; shift 4
  mkdir -p "$out"
  if [[ -f "$out/.done_$n" && "${FT1_FORCE:-0}" != 1 ]]; then echo "== $n: done before (skip; FT1_FORCE=1 reruns)"; return 0; fi
  echo "== $n (timeout ${to}s, poller $poll) $(date -u +%T)"
  if [[ "$poll" == 1 ]]; then
    nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,utilization.gpu,power.draw,temperature.gpu \
      --format=csv,noheader -lms 100 > "$out/clk_$n.csv" 2>&1 &
    LOGGER=$!; sleep 0.5
  fi
  timeout -k 10 "$to" "$@" > "$out/$n.log" 2>&1 & CHILD=$!
  wait $CHILD; local rc=$?; CHILD=""
  if [[ -n "$LOGGER" ]]; then sleep 0.5; kill $LOGGER 2>/dev/null; wait $LOGGER 2>/dev/null; LOGGER=""; fi
  grep -E "FT1_|STAMP DRV|STP_DONE|STP_REF_FAIL|ERR_NVGPUCTRPERM|==ERROR==|Traceback|LaunchFailed" "$out/$n.log" | head -8 | cut -c1-220
  if [[ $rc == 0 ]] && ! grep -q "Traceback" "$out/$n.log"; then touch "$out/.done_$n"; echo "   rc=0"
  else echo "   STEP $n FAILED rc=$rc"; tail -4 "$out/$n.log" | cut -c1-220; FAIL=1; fi
  return $rc
}
nsys_side() {   # nsys_side <prob> <side> <out> [extra nsys args] : P2 kernel trace of one side, all shapes, NSYS_REPS replays
  local p=$1 s=$2 o=$3; shift 3
  [[ -n "$NSYS" ]] || { echo "nsys missing: $s skipped"; FAIL=1; return 3; }
  step nsys_$s 900 1 $o "$NSYS" profile -t cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --force-overwrite true "$@" -o $o/nsys_$s \
       $DRV prof --problem $p --sides $s --range single --plan $o/plan_$s.json
  [[ -f $o/nsys_$s.nsys-rep && ! -f $o/nsys_$s.sqlite ]] && timeout 600 "$NSYS" export --type sqlite --force-overwrite true \
       -o $o/nsys_$s.sqlite $o/nsys_$s.nsys-rep > $o/nsys_${s}_export.log 2>&1
  [[ -f $o/nsys_$s.sqlite ]] && echo "   sqlite ok" || { echo "   NO SQLITE for $s"; FAIL=1; }
}
ncu_run() {   # ncu_run <name> <timeout> <out> <regex> <set args...> -- <driver args...>
  local n=$1 to=$2 o=$3 rx=$4; shift 4
  local sa=(); while [[ $# -gt 0 && "$1" != "--" ]]; do sa+=("$1"); shift; done; shift
  [[ -n "$NCU" ]] || { echo "ncu missing: $n skipped"; FAIL=1; return 3; }
  [[ "$(cap counters_blocked)" == True ]] && { echo "counters blocked (P0): $n skipped"; FAIL=1; return 3; }
  step $n "$to" 1 $o "$NCU" --profile-from-start off --target-processes all --cache-control all --kernel-name-base demangled \
       --kernel-name "$rx" "${sa[@]}" -f -o $o/$n $DRV prof "$@" --iters 1 --range per --plan $o/plan_$n.json
  [[ -f $o/$n.ncu-rep ]] && timeout 300 "$NCU" -i $o/$n.ncu-rep --csv --page raw --print-units base > $o/$n.csv 2>> $o/$n.log
  grep -q "ERR_NVGPUCTRPERM" $o/$n.log && echo "   COUNTERS BLOCKED"
  echo "   report=$([[ -f $o/$n.ncu-rep ]] && echo yes || echo NO) csv rows=$([[ -f $o/$n.csv ]] && wc -l < $o/$n.csv || echo 0)"
}
install_decode_ext() {   # staged judge-image builds (as s10_jobs.sh) + the stamp builds
  local X=${TORCH_EXTENSIONS_DIR:-/okc_cache/torch_ext} L=problems/decode_layer S=problems/decode_layer/stack
  for d in $S/stack10/ext_cache/*/ $S/stack9/ext_cache/*/ $S/ext_cache/*/ $L/v2b_t16/ext_cache/*/ $L/o1_nobarrier/ext_cache/*/ \
           $L/np2rr_v2b/ext_cache/*/ $S/stamp/ext_cache/*/ $D/ext_cache/*/; do
    [[ -d "$d" ]] || continue
    n=$(basename $d); [[ -d $X/$n ]] || { cp -a $d $X/$n && rm -f $X/$n/lock && echo "installed $n"; }
  done
}
p_of() { case $1 in dec) echo decode ;; moe) echo moe ;; att) echo attn ;; esac; }
ncu_shapes() { python3 -c "import sys; sys.path.insert(0,'$D'); import ft1_common as C; print(','.join(map(str, C.NCU_SHAPES['$1'])))"; }

case $G in
  p0)
    O=$R/p0; mkdir -p $O
    { "$NSYS" --version; "$NCU" --version | tail -1; nvidia-smi -q -d PERFORMANCE,CLOCK,POWER; } > $O/versions.txt 2>&1
    step gm 240 1 $O "$NSYS" profile -t cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node --gpu-metrics-devices=0 --gpu-metrics-frequency=100000 \
         --force-overwrite true -o $O/gm_probe $DRV prof --problem moe --sides board --shapes 0 --iters 5 --range single --plan $O/plan_gm.json
    [[ -f $O/gm_probe.nsys-rep ]] && timeout 300 "$NSYS" export --type sqlite --force-overwrite true -o $O/gm_probe.sqlite $O/gm_probe.nsys-rep > $O/gm_export.log 2>&1
    for k in node graph; do
      step ncu_full_$k 240 1 $O "$NCU" --profile-from-start off --target-processes all --clock-control none --cache-control all \
           --graph-profiling $k --kernel-name-base demangled --kernel-name "regex:moe" --launch-count 1 --set full --import-source yes \
           -f -o $O/ncu_full_$k $DRV prof --problem moe --sides board --shapes 0 --iters 1 --range per --plan $O/plan_ncu_$k.json
      [[ -f $O/ncu_full_$k.ncu-rep ]] && timeout 120 "$NCU" -i $O/ncu_full_$k.ncu-rep --csv --page raw --print-units base > $O/ncu_full_$k.csv 2>> $O/ncu_full_$k.log
    done
    [[ -f $O/ncu_full_node.ncu-rep ]] && timeout 120 "$NCU" -i $O/ncu_full_node.ncu-rep --csv --page source --print-source sass > $O/ncu_source.csv 2>> $O/ncu_full_node.log
    python3 $D/ft1_cap.py $O || FAIL=1 ;;
  dec-p1|moe-p1|att-p1)
    P=$(p_of ${G%%-*}); O=$R/$P/p1
    [[ $P == decode ]] && install_decode_ext
    SIDES=board; [[ $P == decode ]] && SIDES=board,cand
    step main 1500 1 $O $DRV time --problem $P --sides $SIDES,sglang --check --out $O/time_main.json --tag main
    step aa 900 1 $O $DRV time --problem $P --sides $SIDES --out $O/time_aa.json --tag aa
    nvidia-smi --query-gpu=timestamp,clocks.sm,clocks_event_reasons.active,power.draw --format=csv,noheader > $O/nopoll_smi_before.txt 2>&1
    step nopoll 900 0 $O $DRV time --problem $P --sides $SIDES --out $O/time_nopoll.json --tag nopoll
    nvidia-smi --query-gpu=timestamp,clocks.sm,clocks_event_reasons.active,power.draw --format=csv,noheader > $O/nopoll_smi_after.txt 2>&1 ;;
  dec-p1s)
    O=$R/decode/p1; install_decode_ext
    if [[ -f $D/cand_s10_stamp.py ]]; then
      step stamps_s10 900 1 $O python3 problems/decode_layer/stack/stamp/stamp_drv.py $D/cand_s10_stamp.py $O/stamps_s10 --reps 30
    fi
    if [[ ! -f $O/.done_stamps_s10 ]]; then   # proxy: the stack9 stamp copy (stack10 = stack9 + V1z: MoE TINY2 / MID differ)
      step stamps_s9 900 1 $O python3 problems/decode_layer/stack/stamp/stamp_drv.py problems/decode_layer/stack/stamp/cand_s9_stamp.py $O/stamps_s9 --reps 30
    fi ;;
  moe-p1s)
    O=$R/moe/p1
    for k in ft1a ft1b; do
      step stp_$k 900 1 $O env STP_PROC=$k STP_ROUNDS=60 python3 -u problems/moe_w4a16/round2/stp_run.py
      [[ -f h200/results/round2_opus1/stp_h200_p$k.json ]] && cp h200/results/round2_opus1/stp_h200_p$k.json $O/stp_$k.json
    done ;;
  att-p1s) echo "attention has no stamp build: totals only (README)" ;;
  dec-p2|moe-p2|att-p2)
    P=$(p_of ${G%%-*}); O=$R/$P/p2
    [[ $P == decode ]] && install_decode_ext
    nsys_side $P board $O
    [[ $P == decode ]] && nsys_side $P cand $O
    [[ $P != attn ]] && nsys_side $P sglang $O
    if [[ "$(cap nsys_gpu_metrics)" != False ]]; then
      GS=board; [[ $P == decode ]] && GS=board,cand
      step gm 900 1 $O "$NSYS" profile -t cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node --gpu-metrics-devices=0 --gpu-metrics-frequency=100000 \
           --force-overwrite true -o $O/gm $DRV prof --problem $P --sides $GS --range single --plan $O/plan_gm.json
      [[ -f $O/gm.nsys-rep ]] && timeout 600 "$NSYS" export --type sqlite --force-overwrite true -o $O/gm.sqlite $O/gm.nsys-rep > $O/gm_export.log 2>&1
    else echo "gpu-metrics unavailable (P0): P2b skipped"; fi ;;
  dec-p3|moe-p3|att-p3)
    P=$(p_of ${G%%-*}); O=$R/$P/p3; mkdir -p $O
    [[ $P == decode ]] && install_decode_ext
    SIDES=board; [[ $P == decode ]] && SIDES=board,cand
    SH=$(ncu_shapes $P)
    RX=$(python3 $D/ft1_pick.py $P --res $R 2>$O/pick.err | tail -1); [[ -n "$RX" ]] || RX="regex:."
    echo "pick: $RX ($(python3 -c "import json; print(json.load(open('$O/pick.json'))['source'])" 2>/dev/null))"
    FULL=(--set full --import-source yes); [[ "$(cap ncu_full_node)" == False ]] && FULL=(--metrics "$MET")
    GFULL=(--set full); [[ "$(cap ncu_full_graph)" == False ]] && GFULL=(--metrics "$MET")
    ncu_run ncu_node 1500 $O "$RX" --clock-control none --graph-profiling node "${FULL[@]}" -- --problem $P --sides $SIDES --shapes $SH
    ncu_run ncu_graph 900 $O "regex:_ft1_marker|." --clock-control none --graph-profiling graph "${GFULL[@]}" -- --problem $P --sides $SIDES --shapes $SH
    # base-clock subset LAST (a killed --clock-control base run may leave clocks locked: C7 lesson), first P3 shape only
    BASECLK=1
    ncu_run ncu_base 600 $O "$RX" --clock-control base --graph-profiling node --metrics "$MET" -- --problem $P --sides $SIDES --shapes ${SH%%,*}
    nvidia-smi --query-gpu=clocks.sm,clocks.mem,clocks_event_reasons.active --format=csv,noheader | sed 's/^/clocks after base: /'
    restore_clocks ;;
  report)
    for P in decode moe attn; do python3 $D/ft1_report.py $P --res $R || FAIL=1; done
    # KernelLab zze R1 (window B Option 2): a phase job the guard SKIPPED relies on this P3's node report for its desk phase
    # split; flag every such key whose P3 has no finished ncu_node report, so the desk knows at once (never silent)
    for k in attention:attn moe:moe decode:decode stack10:decode; do
      key=${k%%:*}; P=${k##*:}; gt=${PHASE_RES:-h200/results/ft_phase}/$key/guard.txt
      if [[ -f $gt ]] && grep -q "SKIP" $gt && [[ ! -f $R/$P/p3/.done_ncu_node || ! -f $R/$P/p3/ncu_node.ncu-rep ]]; then
        echo "PHASE DATA MISSING: $key (its phase job was skipped by the FT-1 guard: $(grep -o 'SKIP.*' $gt | cut -c1-80); FT-1 P3 $P has no finished ncu_node report)"
        FAIL=1
      fi
    done ;;
  *) echo "unknown group $G"; exit 2 ;;
esac
echo "FT1 $G DONE $(date -u +%FT%TZ) fail=$FAIL"
exit $FAIL
