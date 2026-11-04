set -u
python3 --version
for f in python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py python/sglang/srt/layers/moe/muse_spark_fast_moe.py; do
  python3 -B -W error::SyntaxWarning -c "import sys; compile(open(sys.argv[1]).read(), sys.argv[1], 'exec'); print('image compile OK', sys.argv[1])" /sgl/$f || echo "IMAGE COMPILE FAILED $f"
done
for m in sglang.srt.environ sglang.srt.layers.quantization.muse_spark_nvfp4_moe sglang.srt.layers.muse_spark_fp4_moe sglang.srt.layers.moe.muse_spark_fast_moe sglang.srt.models.muse_spark; do
  python3 -B -c "import importlib,sys; m=importlib.import_module(sys.argv[1]); print('fresh import OK', sys.argv[1], m.__file__)" $m 2>&1 | grep -v "^$" | tail -3 || true
done
