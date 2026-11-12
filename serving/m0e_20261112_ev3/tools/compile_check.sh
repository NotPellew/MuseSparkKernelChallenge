#!/usr/bin/env bash
# CPU-only compile check in the judge image (nvcc 13.0, --network none, no GPU): the assembled WGS CUDA source of a tree
# (build.cuda_source(), exactly as load_inline compiles it, with build._cuda_cflags for sm_90a and the SC6 defines) and
# its C++ binding compile to an object; prints the source's sha256 and the object's size. MAX_JOBS=1, one compile at a time.
#   bash serving/m0e_20261112_ev3/tools/compile_check.sh TREE OUTDIR
# Used for the patched tree (sha b3a158ce...) and the NC tree (c7966bbe...): the negative control must build, so its
# failure on the H200 can only come from its numerics.
set -euo pipefail
TREE="$1"; OUT="$2"
IMG=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
mkdir -p "$OUT"; chmod 777 "$OUT"
timeout -s KILL 1200 docker run -i --rm --pull=never --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e MAX_JOBS=1 \
  -e PYTHONPATH="$TREE/python" -e PYTHONDONTWRITEBYTECODE=1 -v "$TREE:$TREE:ro" -v "$OUT:$OUT" -w "$OUT" "$IMG" python3 - "$OUT" <<'PY'
import hashlib, subprocess, sys, sysconfig, time
from pathlib import Path
import torch.utils.cpp_extension as ce
import sglang.srt.layers.moe.muse_spark_wgs.build as b
out = Path(sys.argv[1])
src = b.cuda_source()
(out / "wgs.cu").write_text(src)
defines = b.kernel_defines(prmt=True, sc6=True)
inc = [f"-I{p}" for p in ce.include_paths(device_type="cuda")] + [f"-I{sysconfig.get_paths()['include']}"]
# torch's own nvcc flags for an extension (cpp_extension.COMMON_NVCC_FLAGS, C++20 as torch 2.14 requires), then build.py's
cmd = ["/usr/local/cuda/bin/nvcc", "-c", "wgs.cu", "-o", "wgs.o", "-std=c++20", "-Xcompiler", "-fPIC", "-DTORCH_EXTENSION_NAME=wgs_check",
       "-DTORCH_API_INCLUDE_EXTENSION_H", *ce.COMMON_NVCC_FLAGS, *b._cuda_cflags(defines, "90a"), *inc]
t0 = time.time()
r = subprocess.run(cmd, cwd=out, capture_output=True, text=True)
(out / "nvcc.log").write_text(" ".join(cmd) + "\n" + r.stdout + r.stderr)
print(f"sha256 {hashlib.sha256(src.encode()).hexdigest()}")
print(f"nvcc rc {r.returncode} seconds {time.time() - t0:.1f} object_bytes {(out / 'wgs.o').stat().st_size if (out / 'wgs.o').exists() else 0}")
sys.exit(r.returncode if (out / "wgs.o").exists() or r.returncode else 9)
PY
[[ -s "$OUT/wgs.o" ]] || { echo "COMPILE_CHECK_FAILED: no object" >&2; exit 1; }
echo "COMPILE_CHECK_OK $(sha256sum < "$OUT/wgs.cu" | cut -c1-16) $(stat -c %s "$OUT/wgs.o") B"
