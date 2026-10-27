#!/usr/bin/env bash
# local gate for r18/cand_r18_fb.py (one GPU-lock hold via dev/gpurun). Hooked copy fb_hook.py (make_hooked.py).
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r18/rev
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
P=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
FA=$P/r18/cand_r18_fb.py
CS="compute-sanitizer --print-limit 8"
md5sum $FA
date -u +"%H:%M:%S start"
echo "=== E1 eager all shapes x2"; (cd $P && timeout 900 $PY harness_local.py $FA --shapes all --seeds 2 2>&1 | grep -v "^\[regs\]" | grep "FAIL\|ALL\|WARN\|fallback\|prepare\]" | head -12)
echo "=== E2 graph all shapes x2"; (cd $P && timeout 900 $PY dev_graphcheck.py $FA --shapes all --seeds 2 2>&1 | grep -v "^\[regs\]" | grep "FAIL\|ALL\|WARN\|fallback" | head -12)
echo "=== P1 poison SLOW (polls on; expect 0 poisoned, exact counts)"
MOE_REVSLOW=1 timeout 900 $PY poison_rev.py fb_hook.py 3,5,6,8,11,12,16,24,32,33,48,64,65,96,130,160,181 5 normal 2>&1 | grep -v "^\[regs\]"
MOE_REVSLOW=1 timeout 600 $PY poison_rev.py fb_hook.py 8,24,33,48,130 5 skewed 2>&1 | grep "runs poisoned\|POISON\|mode"
MOE_REVSLOW=1 timeout 600 $PY poison_rev.py fb_hook.py 8,33,48,130 3 hot1 2>&1 | grep "runs poisoned\|POISON"
MOE_REVSLOW=1 timeout 600 $PY poison_rev.py fb_hook.py 8,33,130 3 all8 2>&1 | grep "runs poisoned\|POISON"
echo "=== P3 NEGATIVE CONTROL SLOW + NOPOLL (expect poisoned)"
MOE_REVSLOW=1 MOE_REVNOPOLL=1 timeout 600 $PY poison_rev.py fb_hook.py 8,33,48,130 5 normal 2>&1 | grep "runs poisoned\|POISON\|mode"
echo "=== P4 slow non-0 warps' stores, barrier on (expect 0 poisoned)"
MOE_REVSLOWW=1 timeout 600 $PY poison_rev.py fb_hook.py 8,33,48,130 5 normal 2>&1 | grep "runs poisoned\|POISON\|mode"
echo "=== P5 NEGATIVE CONTROL slow stores + NOBAR (expect poisoned)"
MOE_REVSLOWW=1 MOE_REVNOBAR=1 timeout 600 $PY poison_rev.py fb_hook.py 8,33,48,130 5 normal 2>&1 | grep "runs poisoned\|POISON\|mode"
date -u +"%H:%M:%S poison done"
echo "=== R1 judge-like replays, exact FA, normal + skewed x10"
S=""
for b in 1 4 5 8 11 12 16 24 32 33 48 64 65 96 128 129 160 181 182 256 257 512 1024 1100; do S="$S$b:normal,$b:skewed,"; done
timeout 2400 $PY jl_rev.py $FA 10 ${S%,} 2>&1 | grep -v "^\[regs\]"
echo "=== R2 judge-like replays x30 at the changed buckets"
timeout 1800 $PY jl_rev.py $FA 30 8:normal,32:normal,33:normal,48:normal,64:normal,128:normal,128:skewed,160:normal 2>&1 | grep -v "^\[regs\]"
echo "=== R3 adversarial routings x3"
S=""
for b in 1 8 24 33 48 64 128 257; do for r in hot1 hot4 all8 sparse1 nolocal dup; do S="$S$b:$r,"; done; done
timeout 1800 $PY jl_rev.py $FA 3 ${S%,} 2>&1 | grep -v "^\[regs\]"
date -u +"%H:%M:%S replays done"
echo "=== S1 racecheck exact FA (moe_gemm)"
timeout 1500 $CS --tool racecheck --kernel-name kns=moe_gemm $PY san_rev.py $FA 8,32,33:skewed,48,130 2>&1 | grep -v "^\[regs\]" | tail -10
echo "=== S2 synccheck exact FA (moe_gemm)"
timeout 1500 $CS --tool synccheck --kernel-name kns=moe_gemm $PY san_rev.py $FA 8,32,33:skewed,48,130 2>&1 | grep -v "^\[regs\]" | tail -10
echo "=== S3 memcheck exact FA (all kernels)"
timeout 1500 $CS --tool memcheck $PY san_rev.py $FA 4,8,33,48,130,1100 2>&1 | grep -v "^\[regs\]" | tail -10
echo "=== C1 POSITIVE CONTROL racecheck with the x-ring barrier removed (expect hazards)"
MOE_REVNOXBAR=1 timeout 900 $CS --tool racecheck --kernel-name kns=moe_gemm $PY san_rev.py fb_hook.py 32 2>&1 | grep -v "^\[regs\]" | tail -6
echo "=== C2 POSITIVE CONTROLS tiny kernels (expect errors)"
for t in sync mem race; do
  tool=$([ $t = sync ] && echo synccheck || ([ $t = mem ] && echo memcheck || echo racecheck))
  timeout 120 $CS --tool $tool ./san_ctrl $t 2>&1 | tail -3
done
date -u +"%H:%M:%S gate done"
echo GATE_DONE
