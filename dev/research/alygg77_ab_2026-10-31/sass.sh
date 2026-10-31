#!/usr/bin/env bash
# Compile-only (CPU) sm_90a WGS MoE build of both files and their SASS op counts. Nothing is launched.
set -e; cd "$(dirname "$0")"; R=../../..
for n in stack10:problems/decode_layer/stack/stack10/cand_stack10.py alygg77:problems/decode_layer/ext/alygg77/cand_alygg77_decode.py; do
  t=${n%%:*}; OKC_NOLOCK=1 OKC_MEM=6G $R/dev/gpurun env CUDA_VISIBLE_DEVICES="" $R/.venv-judge/bin/python moe_sass.py $R/${n#*:} /tmp/aly_ab/sass_$t
done
cp -r /tmp/aly_ab/sass_alygg77 /tmp/aly_ab/sass_alygg77_b4
sed -i 's#-DOKC_DQ7=1#-DOKC_DQ7=1 -DOKC_B4FIN=1#; s#sass_alygg77/#sass_alygg77_b4/#g' /tmp/aly_ab/sass_alygg77_b4/nvcc.sh
for t in stack10 alygg77 alygg77_b4; do sed -i 's/-std=c++17/-std=c++20/' /tmp/aly_ab/sass_$t/nvcc.sh
  OKC_NOLOCK=1 OKC_MEM=6G $R/dev/gpurun bash /tmp/aly_ab/sass_$t/nvcc.sh; cuobjdump -sass /tmp/aly_ab/sass_$t/moe_main.cubin > /tmp/aly_ab/sass_$t/moe.sass; done
python3 sass_stats.py /tmp/aly_ab/sass_{stack10,alygg77,alygg77_b4}/moe.sass
