#!/usr/bin/env bash
# Does ptxas keep setmaxnreg? (2026-10-27) Builds one warp-specialized test kernel with and without
# __launch_bounds__ and greps the sm_90a SASS for SETMAXREG. Local CUDA 13.4: kept WITH launch bounds,
# dropped WITHOUT them (ptxas info C7508 "'setmaxnreg' ignored; unable to determine register count at entry", rc=0).
# Run inside the judge image to confirm for the judge toolchain:
#   bash h200/remote_dev.sh run okc-h200 --timeout 2m -- bash dev/tools/setmaxnreg_check.sh
set -uo pipefail
NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
CUOBJ=$(dirname "$NVCC")/cuobjdump
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
cat > "$T/smr.cu" <<'CU'
template <int R> __device__ __forceinline__ void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(R)); }
template <int R> __device__ __forceinline__ void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(R)); }
__device__ __forceinline__ void body(float* out, const float* in) {
  int wg = threadIdx.x / 128;
  if (wg == 0) { reg_dec<40>(); out[threadIdx.x] = in[threadIdx.x]; }
  else { reg_inc<232>(); float a = in[threadIdx.x]; for (int i = 0; i < 64; ++i) a = a * 1.0001f + in[(threadIdx.x + i) & 255]; out[threadIdx.x] = a; }
}
extern "C" __global__ void __launch_bounds__(384, 1) with_lb(float* out, const float* in) { body(out, in); }
extern "C" __global__ void no_lb(float* out, const float* in) { body(out, in); }
CU
"$NVCC" --version | tail -1
for f in "" "--use_fast_math"; do
  "$NVCC" -arch=sm_90a -cubin $f -o "$T/smr.cubin" "$T/smr.cu" 2>&1 | grep -i setmaxnreg
  echo "flags='$f':"; "$CUOBJ" -sass "$T/smr.cubin" | awk '/Function :/{fn=$3} /SETMAXREG/{c[fn]++} END{for(k in c) print "  " k " SETMAXREG x" c[k]; if(length(c)==0) print "  none"}'
done
