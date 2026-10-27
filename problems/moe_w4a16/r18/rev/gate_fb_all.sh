#!/usr/bin/env bash
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r18/rev
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
P=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
echo "=== B1 bit-exact FA (L11) vs FB (L13), eager"
S=""
for b in 1 2 4 5 8 11 12 16 24 32 33 48 64 65 96 128 160 181 182 256 257 300 512 1024 1100; do S="$S$b:normal,$b:skewed,"; done
for b in 8 33 128; do for r in hot1 all8 dup nolocal; do S="$S$b:$r,"; done; done
timeout 1200 $PY bitexact.py $P/r18/cand_r18_fa.py $P/r18/cand_r18_fb.py ${S%,} 2>&1 | grep -v "^\[regs\]" | grep -v "identical=True"
bash gate_fb.sh
