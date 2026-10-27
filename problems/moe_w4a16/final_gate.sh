#!/usr/bin/env bash
# Local gate for a frozen candidate: correctness (eager all shapes x2 seeds, graph replay all shapes, duplicate experts),
# sm_90 compile + SASS sizes. usage: ./final_gate.sh cand.py
set -u
c=$1
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
R=../../dev/gpurun
PY=../../.venv-judge/bin/python
head -1 $c
grep -n "^TUNE\|^FEATURES\|^LAB_EXPS\|_lab_run" $c | head
echo "== eager all x2"; timeout 900 $R $PY harness_local.py $c --shapes all --seeds 2 2>&1 | grep -v "^\[regs\]" | grep "FAIL\|ALL\|prepare\]" | head -5
echo "== graph all x2"; timeout 900 $R $PY dev_graphcheck.py $c --shapes all --seeds 2 2>&1 | grep -v "^\[regs\]" | grep "FAIL\|ALL\|prepare " | head -5
echo "== dup experts"; timeout 900 $R $PY /tmp/moe_dup0.py $c 2>&1 | tail -1
echo "== sm_90 build"; MOE_ARCH=9.0 OKC_NOLOCK=1 timeout 900 $R $PY dev_compile.py $c 2>&1 | tail -1
h=$(MOE_ARCH=9.0 OKC_NOLOCK=1 $R $PY -c "
import importlib.util,sys,hashlib
sys.path.insert(0,'.')
sp=importlib.util.spec_from_file_location('c','$c'); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
src=m.build_source(m.VARIANTS, m.MVARIANTS, getattr(m,'FEATURES',None)) if 'features' in m.build_source.__code__.co_varnames else m.build_source(m.VARIANTS, m.MVARIANTS)
print(hashlib.sha1((src+'90').encode()).hexdigest()[:12])")
d=/tmp/moe_w4a16_$h; echo "build dir $d"
cuobjdump -sass $d/*.so > /tmp/gate.sass 2>/dev/null
awk '/Function :/{if(name)print n, name; name=$3; n=0; next} /\/\*[0-9a-f]{4,}\*\//{n++} END{print n, name}' /tmp/gate.sass | sed 's/_ZN3moe8moe_gemmI//' | awk '{printf "%6.1fKB %s\n", $1*16/1024, $2}'
cuobjdump --dump-resource-usage $d/*.so 2>/dev/null | grep -o "REG:[0-9]* STACK:[0-9]*" | sort | uniq -c
