#!/usr/bin/env bash
# review gate for cand_r17_fe.py (one GPU-lock hold). Logs -> /tmp/rev_moe_r17fe/gate.log
set -u
cd /tmp/rev_moe_r17fe
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
FE=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r17_fe.py
CS="compute-sanitizer --print-limit 8"
md5sum $FE
date -u +"%H:%M:%S start"
echo "=== P1 poison SLOW (polls on; expect 0 poisoned, exact counts)"
MOE_REVSLOW=1 timeout 900 $PY poison_rev.py fe_hook.py 3,8,12,16,24,33,48,64,96,130,181 5 normal 2>&1 | grep -v "^\[regs\]"
MOE_REVSLOW=1 timeout 600 $PY poison_rev.py fe_hook.py 8,33,130 5 skewed 2>&1 | grep "runs poisoned\|POISON\|mode"
MOE_REVSLOW=1 timeout 600 $PY poison_rev.py fe_hook.py 16,33,130 3 hot1 2>&1 | grep "runs poisoned\|POISON"
MOE_REVSLOW=1 timeout 600 $PY poison_rev.py fe_hook.py 16,130 3 all8 2>&1 | grep "runs poisoned\|POISON"
echo "=== P2 poison SLOW a4-forced (a4 DFL K1 at buckets 8/32, bs <= 38)"
MOE_REVSLOW=1 timeout 600 $PY poison_rev.py fe_hook_a4s.py 4,8,24,33,38 5 normal 2>&1 | grep "runs poisoned\|POISON\|mode"
MOE_REVSLOW=1 timeout 600 $PY poison_rev.py fe_hook_a4s.py 8,33 3 skewed 2>&1 | grep "runs poisoned\|POISON"
MOE_REVSLOW=1 timeout 600 $PY poison_rev.py fe_hook_a4s.py 24,33 3 all8 2>&1 | grep "runs poisoned\|POISON"
echo "=== P3 NEGATIVE CONTROL SLOW + NOPOLL (expect poisoned)"
MOE_REVSLOW=1 MOE_REVNOPOLL=1 timeout 600 $PY poison_rev.py fe_hook.py 16,130 5 normal 2>&1 | grep "runs poisoned\|POISON\|mode"
MOE_REVSLOW=1 MOE_REVNOPOLL=1 timeout 600 $PY poison_rev.py fe_hook_a4s.py 33 5 normal 2>&1 | grep "runs poisoned\|POISON"
echo "=== P4 slow non-0 warps' stores, barrier on (expect 0 poisoned)"
MOE_REVSLOWW=1 timeout 600 $PY poison_rev.py fe_hook.py 8,33,130 5 normal 2>&1 | grep "runs poisoned\|POISON\|mode"
MOE_REVSLOWW=1 timeout 600 $PY poison_rev.py fe_hook_a4s.py 24,33 5 normal 2>&1 | grep "runs poisoned\|POISON"
echo "=== P5 NEGATIVE CONTROL slow non-0 warps' stores + NOBAR (expect poisoned)"
MOE_REVSLOWW=1 MOE_REVNOBAR=1 timeout 600 $PY poison_rev.py fe_hook.py 8,33,130 5 normal 2>&1 | grep "runs poisoned\|POISON\|mode"
MOE_REVSLOWW=1 MOE_REVNOBAR=1 timeout 600 $PY poison_rev.py fe_hook_a4s.py 33 5 normal 2>&1 | grep "runs poisoned\|POISON"
date -u +"%H:%M:%S poison done"
echo "=== R1 judge-like replays, exact FE, normal + skewed x10"
S=""
for b in 1 8 16 32 33 64 128 129 200 256 257 384 512 700 1024 1100; do S="$S$b:normal,$b:skewed,"; done
timeout 1800 $PY jl_rev.py $FE 10 ${S%,} 2>&1 | grep -v "^\[regs\]"
echo "=== R2 judge-like replays, exact FE, adversarial routings x3"
S=""
for b in 1 8 33 128 257 512 1100; do for r in hot1 hot4 all8 sparse1 nolocal dup; do S="$S$b:$r,"; done; done
timeout 1800 $PY jl_rev.py $FE 3 ${S%,} 2>&1 | grep -v "^\[regs\]"
echo "=== R3 judge-like replays, a4-forced copy (a4 DFL at bs 3-11 / 23-38)"
S=""
for b in 3 5 8 11 24 32 33 38; do S="$S$b:normal,$b:skewed,"; done
for b in 8 24 33; do for r in hot1 hot4 all8 dup; do S="$S$b:$r,"; done; done
timeout 1200 $PY jl_rev.py fe_hook_a4s.py 10 ${S%,} 2>&1 | grep -v "^\[regs\]"
date -u +"%H:%M:%S replays done"
echo "=== S1 racecheck exact FE (moe_gemm)"
timeout 1500 $CS --tool racecheck --kernel-name kns=moe_gemm $PY san_rev.py $FE 1,8,16,33,33:skewed,64,130,200 2>&1 | grep -v "^\[regs\]" | tail -12
echo "=== S2 synccheck exact FE (moe_gemm)"
timeout 1500 $CS --tool synccheck --kernel-name kns=moe_gemm $PY san_rev.py $FE 1,8,16,33,33:skewed,64,130,200 2>&1 | grep -v "^\[regs\]" | tail -12
echo "=== S3 memcheck exact FE (all kernels)"
timeout 1500 $CS --tool memcheck $PY san_rev.py $FE 1,8,33,130,257,700,1100 2>&1 | grep -v "^\[regs\]" | tail -12
echo "=== S4 a4-forced racecheck / synccheck / memcheck"
timeout 900 $CS --tool racecheck --kernel-name kns=moe_gemm $PY san_rev.py fe_hook_a4s.py 8,24,33,33:skewed 2>&1 | grep -v "^\[regs\]" | tail -6
timeout 900 $CS --tool synccheck --kernel-name kns=moe_gemm $PY san_rev.py fe_hook_a4s.py 8,24,33,33:skewed 2>&1 | grep -v "^\[regs\]" | tail -6
timeout 900 $CS --tool memcheck $PY san_rev.py fe_hook_a4s.py 8,24,33,33:skewed 2>&1 | grep -v "^\[regs\]" | tail -6
echo "=== C1 POSITIVE CONTROL racecheck on FE with the x-ring barrier removed (expect hazards)"
MOE_REVNOXBAR=1 timeout 900 $CS --tool racecheck --kernel-name kns=moe_gemm $PY san_rev.py fe_hook.py 16 2>&1 | grep -v "^\[regs\]" | tail -6
echo "=== C2 POSITIVE CONTROLS tiny kernels (expect errors)"
for t in sync mem race; do
  tool=$([ $t = sync ] && echo synccheck || ([ $t = mem ] && echo memcheck || echo racecheck))
  timeout 120 $CS --tool $tool ./san_ctrl $t 2>&1 | tail -3
done
date -u +"%H:%M:%S gate done"
echo GATE_DONE
