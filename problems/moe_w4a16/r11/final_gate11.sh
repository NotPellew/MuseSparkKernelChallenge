#!/usr/bin/env bash
# Local gate for an r10/r11 frozen candidate: eager all shapes x2, graph all, duplicate experts, judge-like replays
# (captured once, fresh inputs + cold L2 + reference check every replay), racecheck, sm_90 build + PDL-order SASS audit
# + SASS sizes / registers. usage: r11/final_gate11.sh cand.py [reps]
set -u
c=$1
reps=${2:-60}
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
R=../../dev/gpurun
PY=../../.venv-judge/bin/python
head -1 $c
grep -n "^TUNE\|^FEATURES\|^XLD2\|^LAB_EXPS\|_lab_run\|^    [0-9]*: ((" $c | head -20
echo "== eager all x2"; timeout 900 $R $PY harness_local.py $c --shapes all --seeds 2 2>&1 | grep -v "^\[regs\]" | grep "FAIL\|ALL\|prepare\]\|WARN" | head -5
echo "== graph all x2"; timeout 900 $R $PY dev_graphcheck.py $c --shapes all --seeds 2 2>&1 | grep -v "^\[regs\]" | grep "FAIL\|ALL\|prepare \|WARN" | head -5
echo "== dup experts"; timeout 900 $R $PY r11/dup_test.py $c 2>&1 | tail -1
echo "== judge-like replays x$reps"; timeout 1800 $R $PY r11/judgelike.py $c 1,2,5,8,12,16,24,33,40,64,128:skewed,200,257,600,1100 $reps 2>&1 | grep -v "^\[" | tail -17
echo "== racecheck"; timeout 1800 $R compute-sanitizer --tool racecheck --kernel-name kns=moe ../../.venv-judge/bin/python r11/race_run.py $c 1,16,33,130 2>&1 | grep "RACECHECK SUMMARY\|True\|False" | tail -6
echo "== sm_90 build"; MOE_ARCH=9.0 OKC_NOLOCK=1 timeout 900 $R $PY dev_compile.py $c 2>&1 | tail -1
$PY r10/sass_dep10.py $c | tail -1
h=$(MOE_ARCH=9.0 OKC_NOLOCK=1 $R $PY -c "
import importlib.util,sys,hashlib
sys.path.insert(0,'.')
sp=importlib.util.spec_from_file_location('c','$c'); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
src=m.build_source(m.VARIANTS, m.MVARIANTS, getattr(m,'FEATURES',None))
print(hashlib.sha1((src+'90').encode()).hexdigest()[:12])")
d=/tmp/moe_w4a16_$h; echo "build dir $d"
cuobjdump -sass $d/*.so > /tmp/gate11.sass 2>/dev/null
awk '/Function :/{if(name)print n, name; name=$3; n=0; next} /\/\*[0-9a-f]{4,}\*\//{n++} END{print n, name}' /tmp/gate11.sass | sed 's/_ZN3moe8moe_gemmI//' | awk '{printf "%6.1fKB %s\n", $1*16/1024, $2}'
cuobjdump --dump-resource-usage $d/*.so 2>/dev/null | grep -o "REG:[0-9]* STACK:[0-9]*" | sort | uniq -c
