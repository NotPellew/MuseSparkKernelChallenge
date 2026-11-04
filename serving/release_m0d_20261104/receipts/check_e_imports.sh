#!/usr/bin/env bash
# Receipt script (check e): byte-compile + fresh-interpreter CPU imports of the 4 changed files / the model, in the judge image, no GPU.
set -u
S=/tmp/opencode/rel_m0d_apply/base
echo "== host python: $(python3 --version)"
for f in python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py python/sglang/srt/layers/moe/muse_spark_fast_moe.py; do
  python3 -B -c "import sys; compile(open(sys.argv[1]).read(), sys.argv[1], 'exec'); print('host compile OK', sys.argv[1])" $S/$f || echo "HOST COMPILE FAILED $f"
done
cat > /tmp/opencode/rel_m0d_apply/chk/imports_inner.sh <<'IN'
set -u
python3 --version
for f in python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py python/sglang/srt/layers/moe/muse_spark_fast_moe.py; do
  python3 -B -W error::SyntaxWarning -c "import sys; compile(open(sys.argv[1]).read(), sys.argv[1], 'exec'); print('image compile OK', sys.argv[1])" /sgl/$f || echo "IMAGE COMPILE FAILED $f"
done
for m in sglang.srt.environ sglang.srt.layers.quantization.muse_spark_nvfp4_moe sglang.srt.layers.muse_spark_fp4_moe sglang.srt.layers.moe.muse_spark_fast_moe sglang.srt.models.muse_spark; do
  python3 -B -c "import importlib,sys; m=importlib.import_module(sys.argv[1]); print('fresh import OK', sys.argv[1], m.__file__)" $m 2>&1 | grep -v "^$" | tail -3 || true
done
IN
echo "== image (CPU only, read-only mounts)"
docker run --rm --pull=never --network none --memory 8g --cpus 4 --read-only --tmpfs /tmp:rw,size=512m -e HOME=/tmp -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/sgl/python -v $S:/sgl:ro -v /tmp/opencode/rel_m0d_apply/chk:/chk:ro lmsysorg/sglang:dev-muse-spark-open bash /chk/imports_inner.sh 2>&1 | grep -v "^==========\|^== CUDA\|^CUDA Version\|^Container image\|^This container\|^By pulling\|^A copy of\|^WARNING: The NVIDIA\|Use the NVIDIA Container\|nvidia-deep-learning\|developer.nvidia\|^$"
