"""Device check of the B7 prefix decoder. Bit-exact against codec_b7_prefix.

Not a timing lab and not an okc candidate. One warp per (16, 64) block loads
the 256-entry table into smem, prefix-sums the 32 lane lengths, and peeks 8 bits.
"""
import math
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codec_b7_prefix as pf

_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

__device__ __forceinline__ uint32_t ld4(const uint8_t* p) {
  uint32_t v;
  memcpy(&v, p, 4);
  return v;
}

__global__ void b7_decode(const uint8_t* __restrict__ flat, const int64_t* __restrict__ block_off,
                          const uint8_t* __restrict__ lane_bytes, const uint32_t* __restrict__ table,
                          uint8_t* __restrict__ out, int nblocks) {
  const int block = blockIdx.x;
  const int lane = threadIdx.x;
  __shared__ uint32_t tab[256];
  for (int i = lane; i < 256; i += 32) tab[i] = table[i];
  __syncthreads();

  // Inclusive warp scan of the stream lengths, then drop this lane's own length.
  int off = lane_bytes[(size_t)block * 32 + lane];
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    const int other = __shfl_up_sync(0xffffffffu, off, m);
    if (lane >= m) off += other;
  }
  off -= lane_bytes[(size_t)block * 32 + lane];

  const uint8_t* p = flat + block_off[block] + off;
  uint8_t* dst = out + ((size_t)block * 32 + lane) * 32;
  int bit = 0;
#pragma unroll 1
  for (int s = 0; s < 32; ++s) {
    const uint32_t w = ld4(p + (bit >> 3));
    const uint32_t e = tab[(w >> (bit & 7)) & 0xFF];
    dst[s] = (uint8_t)e;
    bit += (int)(e >> 8);
  }
}

int64_t b7_decode_launch(int64_t flat, int64_t block_off, int64_t lane_bytes, int64_t table,
                         int64_t out, int64_t nblocks, int64_t stream) {
  if (nblocks <= 0) return 0;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)nblocks, 1, 1);
  cfg.blockDim = dim3(32, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaError_t e = cudaLaunchKernelEx(&cfg, b7_decode, (const uint8_t*)flat, (const int64_t*)block_off,
                                     (const uint8_t*)lane_bytes, (const uint32_t*)table, (uint8_t*)out,
                                     (int)nblocks);
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}
"""

_CPP = """
int64_t b7_decode_launch(int64_t flat, int64_t block_off, int64_t lane_bytes, int64_t table,
                         int64_t out, int64_t nblocks, int64_t stream);
"""


def build():
    import hashlib
    from torch.utils.cpp_extension import load_inline

    cc = torch.cuda.get_device_capability()
    arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
    tag = hashlib.sha1(_SRC.encode()).hexdigest()[:10]
    bdir = os.path.join(tempfile.gettempdir(), f"okc_b7_{arch}_{tag}")
    os.makedirs(bdir, exist_ok=True)
    mod = load_inline(
        f"okc_b7_{tag}", _CPP, cuda_sources=_SRC, functions=["b7_decode_launch"],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
        build_directory=bdir, with_cuda=True, verbose=False,
    )
    print(f"LABB7 built sm_{arch} dir={bdir}", flush=True)
    return mod


def _check(mod, w, label):
    blob = pf.encode_prefix(w)
    if blob is None:
        raise SystemExit(f"{label}: encode returned None")
    sym = pf.symbols_of(w)["sym"]
    nblocks = blob["nblocks"]
    out = torch.empty(nblocks, 32, 32, dtype=torch.uint8, device=w.device)
    err = mod.b7_decode_launch(
        blob["flat"].data_ptr(), blob["block_off"].data_ptr(), blob["lane_bytes"].data_ptr(),
        blob["table"].data_ptr(), out.data_ptr(), nblocks,
        torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise SystemExit(f"{label}: cuda {err}")
    got = out.view(*blob["lead"], 32, 32)
    if not torch.equal(got, sym):
        bad = int((got != sym).sum())
        raise SystemExit(f"{label}: mismatch {bad}")
    print(f"LABB7 {label} bit-exact blocks={nblocks} q={blob['q']} maxlane={blob['max_lane']}", flush=True)


def main():
    torch.manual_seed(0)
    print(f"LABB7 device {torch.cuda.get_device_name(0)} sms={torch.cuda.get_device_properties(0).multi_processor_count}",
          flush=True)
    mod = build()
    g = torch.Generator(device="cuda").manual_seed(5151)
    w = (torch.randn(256, 8192, generator=g, device="cuda") / math.sqrt(8192)).to(torch.bfloat16)
    _check(mod, w, "gauss256")
    # Every code, plus lanes of only symbol 0. This bypasses the lzk window on purpose.
    sym = torch.zeros(1, 32, 32, dtype=torch.uint8, device="cuda")
    sym[0, 0, :] = torch.arange(32, device="cuda") % 16
    freq = torch.bincount(sym.reshape(-1).long(), minlength=16)
    book = pf.build_book(freq.tolist())
    blob = pf.pack_symbols(sym, book)
    out = torch.empty(1, 32, 32, dtype=torch.uint8, device="cuda")
    err = mod.b7_decode_launch(
        blob["flat"].data_ptr(), blob["block_off"].data_ptr(), blob["lane_bytes"].data_ptr(),
        blob["table"].data_ptr(), out.data_ptr(), 1, torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise SystemExit(f"adversarial cuda {err}")
    if not torch.equal(out, sym):
        raise SystemExit("adversarial mismatch")
    print("LABB7 adversarial bit-exact", flush=True)
    print("DECISION B7 prefix-decode numerics-ok", flush=True)
    print("LABB7 GREEN", flush=True)


if __name__ == "__main__":
    main()
