# Running the GPU companion test (not run here)

`test/registered/kernels/ops/moe/test_muse_spark_wgs.py` needs one SM90 GPU: H100 or H200, capability (9, 0). On
any other device, or without CUDA, all 141 cases skip with "the WGS kernel is sm_90a only" (MEASURED here: CPU, CUDA
hidden). Whether and when it runs on an H200 is T3's decision. Nothing below has been executed.

## Setup

An SGLang checkout at a55ab7d5 with patch `cc8c9b82` applied and this directory's `test/` tree copied in at the same
paths. The judge or serving image's Python, with SGLang installed from that checkout, must import
`sglang.srt.layers.moe.muse_spark_wgs`. nvcc must be reachable for `load_inline`. A cold build matches CI's first run;
use a fresh extension cache for it.

## Command

From the checkout root, the file runs as CI's runner would run it:

```bash
export CUDA_VISIBLE_DEVICES=0
export TORCH_EXTENSIONS_DIR="$(mktemp -d)"   # cold build, as in a fresh CI runner
python3 test/registered/kernels/ops/moe/test_muse_spark_wgs.py -f 2>&1 | tee gpu_companion.log
echo "rc=${PIPESTATUS[0]}"
```

With a JUnit record kept for the results directory:

```bash
python3 -m pytest -v -p no:cacheprovider --junitxml=gpu_companion.xml \
  test/registered/kernels/ops/moe/test_muse_spark_wgs.py
```

The same image can also run the seven CPU files against the real SGLang modules. That closes the local
stand-in gap (README, "Unverified") and takes seconds:

```bash
CUDA_VISIBLE_DEVICES= python3 -m pytest -v -p no:cacheprovider --junitxml=cpu_companion.xml \
  test/registered/unit/layers/moe/muse_spark_wgs \
  test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py
```

## Expected

- **GPU:** 141 cases, `rc=0`. Per scale format (`lut`, `prmt`, `sc6`) there are 47 cases:
  - 18 reference widths;
  - 15 decode cases (T = 1, 2, 3, 4, 8 by 1, 3 or 8 live local routes);
  - 7 replay widths, 6 new-input replay widths, and 1 negative control.
- **CPU:** 72 passed.

## Runtime and cost (CLAIMED)

| part | estimate | basis |
|---|---|---|
| three cold extension builds (LUT, PRMT, SC6) | about 3.3 min | about 65 s per cold build, MEASURED on an H200 for this source's predecessor (v2 `companion_tests/README.md`); not measured for these bytes |
| three synthetic layers: generation, repack, verification | 15-30 s | about 0.84 GB of codes and scales per layer, generated on the GPU |
| about 35 FP64 reference evaluations per format | 30-100 s | each dequantizes up to 32 experts in FP64 |
| graph capture, 200 replays at 7 widths, 20 new-input replays at 6 widths, per format | under 30 s | |
| **total** | **about 5-7 min cold, 2-4 min with cached builds** | `est_time=360` is registered |
| peak GPU memory | about 3-4 GB | one layer and its banks at a time (module-scoped fixture), plus 165 MB of scratch |

At the current cap (under $3 per GPU-hour), a 15-minute slot including setup costs under $1.

## If it fails

Look first at the checks that have never run on real hardware:
- **Negative control, clean side.** It asserts that clean block 0 is within the load-time bounds. Those bounds were
  calibrated on real weights, and this layer is synthetic.
- **LUT layer.** Its subnormal scale bytes (0x05) are the only exercise of that decode here.
- **Bit-equality between graph replays and eager runs.** It relies on the protocol's launch-parity reset; M0d's
  historical 2,000-replay soak saw exact equality.

Report a failure as written; do not widen a bound to pass.
