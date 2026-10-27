#!/usr/bin/env bash
# Local pre-check gate for a FROZEN r20 candidate (wsk engine), modelled on r19/rev/gate_fb.sh. It runs on a TWIN of the
# frozen file (r20/rev/mk_twin.py appends MKW_LOCAL_S=4, WSK_LOCAL_S=3, WSK_LOCAL_KPS=1 so the H200-sized rings fit the
# local 99 KB shared memory; the table keys are unchanged). The sections:
#   G1 r20/t_wsk.py        eager + graph (3 fresh inputs) vs the fp32 reference and vs the r19 path, 30 sizes x normal/skewed;
#                          also flags a vacuous run (a table bucket that did not use wsk because its self-test failed)
#   G2 r18/rev/jl_rev.py   judge-like replays: static buffers, fresh inputs, cold L2, reference after every replay, rdy 0
#   G3 r20/poison_wsk.py   DFL poison gate, CTRL=0 must give 0 poisoned, CTRL=1 (understated k1_need) must poison
#   G4 r20/rev/latefail_wsk.py  late wsk failures (build after 45 s / repack / self-test): prepare finishes, ws empty, rdy 0, correct
#   G5 compute-sanitizer memcheck + synccheck of the fused entries (r20/rev/san_fused.py, --kernel-name regex=wsk)
# The script takes NO lock itself (do not nest dev/gpurun): run the whole script under ONE gpurun.
# usage (from problems/moe_w4a16):
#   python3 r20/rev/mk_twin.py <frozen.py> r20/rev/<name>_twin.py
#   OKC_MEM=10G ../../dev/gpurun bash r20/rev/gate_frozen.sh r20/rev/<name>_twin.py 2>&1 | tee r20/logs/gate_frozen_<name>.log
# env: RAW = dir for the raw per-section outputs (default /tmp/gate_frozen_raw_<twin name>), G3_SIZES = poison sizes
set -u
if [ $# -ne 1 ]; then echo "usage: bash r20/rev/gate_frozen.sh <twin.py>" >&2; exit 2; fi
TW=$(readlink -f "$1")
P=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
cd "$P" || exit 2
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
NAME=$(basename "$TW" .py)
RAW=${RAW:-/tmp/gate_frozen_raw_$NAME}
mkdir -p "$RAW"
FAIL=0
RES=""
NOISE1='^\[regs\]\|^\[build\]\|^\[prepare\]'
NOISE="$NOISE1\|^\[mkw\] bucket"   # the [mkw] bucket fallbacks (local shared memory) are printed once, in G1

echo "=== gate_frozen on $TW"
md5sum "$TW"
date +"%T start"
grep -q "LOCAL TEST TWIN" "$TW" || { echo "REFUSING: $TW is not a twin (run r20/rev/mk_twin.py first)"; exit 2; }
# the twin's own tables as python literals (never typed in by hand)
lit() { $PY -c "import sys; sys.path.insert(0,'$P'); import harness_local as H; m=H.load_module(sys.argv[1]); print('LIT', $1)" "$TW" 2>/dev/null | grep '^LIT ' | tail -1 | cut -c5-; }
WSV=$(lit "repr(list(m.WSK_VARIANTS))")
WST=$(lit "repr(dict(m.WS_TABLE))")
WSB=$(lit "' '.join(str(b) for b in sorted(m.WS_TABLE))")
WSM=$(lit "repr(dict(getattr(m, 'WS_MINBS', {})))")
[ -z "$WSM" ] && WSM="{}"
echo "WS_MINBS=$WSM"
echo "WSK_VARIANTS=$WSV"
echo "WS_TABLE=$WST"
if [ -z "$WSV" ] || [ -z "$WST" ] || [ -z "$WSB" ]; then echo "FATAL: could not read WSK_VARIANTS / WS_TABLE from the twin"; exit 2; fi

# ---------------------------------------------------------------------------------------------------------------- G1
echo "=== G1 eager + graph (3 fresh inputs) + vs r19 path, normal + skewed (the twin's own WS_TABLE)"
SZ=1,2,3,4,5,6,8,11,12,16,20,22,23,24,32,33,40,45,46,48,64,90,91,96,128,129,181,182,256,257
env -u WSV -u WST -u DISTS WSK_LOCAL_S=3 timeout 3000 $PY r20/t_wsk.py "$TW" $SZ > "$RAW/g1.txt" 2>&1
echo "exit=$? (raw: $RAW/g1.txt)"
grep -v "$NOISE1" "$RAW/g1.txt" | grep "^prepare\|\[wsk\]\|^bs\|ALL OK\|FAILURES\|Error\|Traceback"
$PY - "$RAW/g1.txt" "$WSB" "$WSM" <<'PYEOF'
import ast, re, sys
txt = open(sys.argv[1]).read()
tab = {int(b) for b in sys.argv[2].split()}
minbs = ast.literal_eval(sys.argv[3])   # r20 fb: sizes below a bucket's WS_MINBS run the r19 path by design
rows = re.findall(r"^bs\s*(\d+) (\w+)\s+bucket\s+(\d+) ws=(.*?) ok=(\w+) \((.*?)\) vs_r19=(\S+) graph3=(\w+) rdy=(\d+)", txt, re.M)
bad = vac = wsk = 0
for bs, dist, b, ws, ok, msg, rd, g3, rdy in rows:
    if ok != "True" or g3 != "True" or float(rd) > 5e-3 or int(rdy) != 0:
        bad += 1
    if int(b) in tab and int(bs) >= minbs.get(int(b), 0):
        if ws == "None":
            vac += 1
        else:
            wsk += 1
final = re.findall(r"^(ALL OK|FAILURES \d+)\s*$", txt, re.M)
errs = len(re.findall(r"Traceback|^\[wsk\] unavailable|^\[wsk\] off", txt, re.M))
ok = bool(rows) and len(rows) == 60 and bad == 0 and vac == 0 and final == ["ALL OK"] and errs == 0
print(f"G1 SUMMARY: {'ALL OK' if ok else 'PROBLEM'} (t_wsk: {final[-1] if final else 'NO FINAL LINE'}; rows={len(rows)}/60 bad={bad} "
      f"wsk-active rows={wsk} table-bucket rows that fell back to r19={vac} tracebacks/errors={errs})")
sys.exit(0 if ok else 1)
PYEOF
r=$?; [ $r -ne 0 ] && FAIL=$((FAIL+1)); RES="$RES G1=$([ $r -eq 0 ] && echo ok || echo FAIL)"

# ---------------------------------------------------------------------------------------------------------------- G2
echo "=== G2 judge-like replays (fresh inputs, cold L2, reference every replay, rdy 0 after each)"
SH="1:normal,8:normal,16:normal,32:normal,33:normal,64:normal,128:normal,129:normal,256:normal,257:normal,512:normal,1024:normal,1:skewed,16:skewed,32:skewed,128:skewed,8:all8,33:dup,128:hot1,257:nolocal"
REV_VERBOSE=1 timeout 3600 $PY r18/rev/jl_rev.py "$TW" 6 "$SH" > "$RAW/g2.txt" 2>&1
echo "exit=$? (raw: $RAW/g2.txt)"
grep -v "$NOISE" "$RAW/g2.txt" | grep "^prepare\|\[wsk\] prepare\|\[wsk\] bucket\|\[wsk\] unavailable\|\[wsk\] off\|^bs\|ALL OK\|FAILED\|Error\|Traceback"
$PY - "$RAW/g2.txt" "$WSB" <<'PYEOF'
import re, sys
txt = open(sys.argv[1]).read()
rows = re.findall(r"^bs(\d+) (\w+): (\d+)/(\d+) pass, rdy!=0 after (\d+) replays", txt, re.M)
short = sum(int(p) != int(n) for _, _, p, n, _ in rows)
rdy = sum(int(r) != 0 for *_, r in rows)
final = re.findall(r"^(ALL OK|FAILED \d+ shapes)\s*$", txt, re.M)
wsk = re.findall(r"\[wsk\] prepare .*buckets (\[[^\]]*\])", txt)
tab = {int(b) for b in sys.argv[2].split()}
miss = sorted(tab - set(eval(wsk[-1]))) if wsk else sorted(tab)
note = f" NOTE: table bucket(s) {miss} NOT active (ran the r19 path)" if miss else ""
errs = len(re.findall(r"Traceback|^\[wsk\] unavailable|^\[wsk\] off", txt, re.M))
ok = len(rows) == 20 and short == 0 and rdy == 0 and final == ["ALL OK"] and errs == 0 and bool(wsk) and wsk[-1] != "[]"
print(f"G2 SUMMARY: {'ALL OK' if ok else 'PROBLEM'} (jl_rev: {final[-1] if final else 'NO FINAL LINE'}; shapes={len(rows)}/20 "
      f"shapes with failing replays={short} shapes with rdy!=0={rdy} wsk buckets={wsk[-1] if wsk else 'NO [wsk] prepare LINE'} errors={errs}){note}")
sys.exit(0 if ok else 1)
PYEOF
r=$?; [ $r -ne 0 ] && FAIL=$((FAIL+1)); RES="$RES G2=$([ $r -eq 0 ] && echo ok || echo FAIL)"

# ---------------------------------------------------------------------------------------------------------------- G3
echo "=== G3 DFL poison (REAL: expect poisoned 0 and rdy 0; CONTROL k1_need understated: expect poisoned > 0)"
G3S=${G3_SIZES:-1,2,3,6,8,11,12,16,22,24,33,46,64,91,128,181}
for C in 0 1; do
  env -u SLOW -u SIZES WSK_LOCAL_S=3 WSV="$WSV" WST="$WST" CTRL=$C SIZES="$G3S" timeout 2400 $PY r20/poison_wsk.py "$TW" > "$RAW/g3_ctrl$C.txt" 2>&1
  echo "CTRL=$C exit=$? (raw: $RAW/g3_ctrl$C.txt)"
  grep -v "$NOISE" "$RAW/g3_ctrl$C.txt" | grep "^ws \|^bs\|REAL\|CONTROL\|Error\|Traceback" | head -$([ $C -eq 1 ] && echo 6 || echo 40)
  $PY - "$RAW/g3_ctrl$C.txt" "$C" "$WSB" <<'PYEOF'
import re, sys
txt = open(sys.argv[1]).read()
ctrl = sys.argv[2] == "1"
m = re.findall(r"^(REAL|CONTROL) slow=(\d+)us: poisoned (\d+)/(\d+), rdy nonzero after (\d+) calls", txt, re.M)
errs = len(re.findall(r"Traceback|^\[wsk\] unavailable|^\[wsk\] off", txt, re.M))
wl = re.findall(r"^ws (\{.*\})", txt, re.M)
tab = {int(b) for b in sys.argv[3].split()}
miss = sorted(tab - set(eval(wl[-1]))) if wl else sorted(tab)
note = f" NOTE: table bucket(s) {miss} NOT active (ran the r19 path)" if miss else ""
if not m:
    print(f"G3 CTRL={int(ctrl)} SUMMARY: PROBLEM (no result line; errors={errs})"); sys.exit(1)
kind, slow, p, t, rd = m[-1]
p, t, rd = int(p), int(t), int(rd)
if ctrl:
    ok = p > 0 and errs == 0     # the control must be detected, otherwise the gate proves nothing
    print(f"G3 CTRL=1 SUMMARY: {'OK (control detected)' if ok else 'PROBLEM (control NOT detected: the gate is blind)'} (poisoned {p}/{t}, rdy nonzero after {rd} calls){note}")
else:
    ok = p == 0 and rd == 0 and t > 0 and errs == 0
    print(f"G3 CTRL=0 SUMMARY: {'ALL OK' if ok else 'PROBLEM'} (poisoned {p}/{t}, rdy nonzero after {rd} calls){note}")
sys.exit(0 if ok else 1)
PYEOF
  r=$?; [ $r -ne 0 ] && FAIL=$((FAIL+1)); RES="$RES G3c$C=$([ $r -eq 0 ] && echo ok || echo FAIL)"
done

# ---------------------------------------------------------------------------------------------------------------- G4
echo "=== G4 late failures (prepare must finish on the board path: ws empty, rdy 0, kernel_fn correct)"
for LF in "build 45" "repack" "selftest"; do
  set -- $LF
  timeout 900 $PY r20/rev/latefail_wsk.py "$TW" $LF > "$RAW/g4_$1.txt" 2>&1
  r=$?
  echo "$1 exit=$r (raw: $RAW/g4_$1.txt)"
  grep -v "$NOISE" "$RAW/g4_$1.txt" | grep "^  PASS\|^  FAIL\|LATEFAIL_WSK\|\[wsk\] unavailable\|\[wsk\] bucket\|Traceback\|Error" | head -40
  grep -q "^LATEFAIL_WSK .*: ALL OK" "$RAW/g4_$1.txt" && [ $r -eq 0 ] || { FAIL=$((FAIL+1)); RES="$RES G4$1=FAIL"; continue; }
  RES="$RES G4$1=ok"
done
echo "G4 SUMMARY: $(grep -h '^LATEFAIL_WSK' "$RAW"/g4_build.txt "$RAW"/g4_repack.txt "$RAW"/g4_selftest.txt | tr '\n' ';')"

# ---------------------------------------------------------------------------------------------------------------- G5
echo "=== G5 compute-sanitizer memcheck + synccheck of the fused entries (bounded spin 31; only kernels named wsk are instrumented)"
CS="compute-sanitizer --print-limit 3 --kernel-name regex=wsk"
for TOOL in memcheck synccheck; do
  date +%T
  timeout 3000 $CS --tool $TOOL $PY r20/rev/san_fused.py "$TW" > "$RAW/g5_$TOOL.txt" 2>&1
  r=$?
  echo "$TOOL exit=$r (raw: $RAW/g5_$TOOL.txt)"
  grep "^SAN_FUSED\|^bs[0-9]\|ERROR SUMMARY\|Traceback\|Error\|assert\|Killed\|killed" "$RAW/g5_$TOOL.txt" | head -40
  $PY - "$RAW/g5_$TOOL.txt" "$TOOL" "$r" <<'PYEOF'
import re, sys
txt = open(sys.argv[1]).read()
tool, rc = sys.argv[2], int(sys.argv[3])
es = re.findall(r"ERROR SUMMARY: (\d+) errors?", txt)
sm = re.findall(r"SAN_FUSED_SUMMARY entries=(\d+) items=(\d+) wrong=(\d+) rdy_nonzero=(\d+)", txt)
ok = bool(es) and es[-1] == "0" and bool(sm) and sm[-1][2] == "0" and sm[-1][3] == "0" and int(sm[-1][1]) > 0 and rc == 0
print(f"G5 {tool} SUMMARY: {'ALL OK' if ok else 'PROBLEM'} (ERROR SUMMARY {es[-1] if es else 'MISSING'} errors; "
      f"driver {'entries=%s items=%s wrong=%s rdy_nonzero=%s' % sm[-1] if sm else 'NO SUMMARY LINE'}; exit={rc})")
sys.exit(0 if ok else 1)
PYEOF
  r=$?; [ $r -ne 0 ] && FAIL=$((FAIL+1)); RES="$RES G5$TOOL=$([ $r -eq 0 ] && echo ok || echo FAIL)"
done
date +"%T end"
echo "GATE_FROZEN_RESULT $NAME: $([ $FAIL -eq 0 ] && echo ALL_SECTIONS_OK || echo "FAILED_SECTIONS=$FAIL") |$RES"
echo GATE_FROZEN_DONE
[ $FAIL -eq 0 ]
