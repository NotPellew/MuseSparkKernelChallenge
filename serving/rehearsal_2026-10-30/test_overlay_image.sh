#!/usr/bin/env bash
# make_overlay.py inside the judge image on this PC (CPU, no GPU), plus the three controls. Prints TEST_OVERLAY OK|BAD.
#   bash serving/rehearsal_2026-10-30/test_overlay_image.sh      (scratch: a fresh /tmp/rh_ovl.XXXX, removed as root
#   inside the container; log: out/overlay_check.log)
set -uo pipefail
cd "$(dirname "$0")/../.."
OVL=$(mktemp -d /tmp/rh_ovl.XXXX)
docker run --rm --memory=6g --memory-swap=6g -v "$PWD":/work:ro -v "$OVL":/ovl -w /work lmsysorg/sglang:dev-muse-spark-open bash -c '
R=serving/rehearsal_2026-10-30; P=$R/out/patch_c1b.diff; bad=0
python3 $R/make_overlay.py --patch $P --out /ovl/o1 | tee /tmp/o1.txt; grep -q "^OVERLAY_OK .*IMPORTS_OK" /tmp/o1.txt || bad=$((bad+1))
python3 $R/make_overlay.py --patch $P --out /ovl/o1 | grep -q "(reused)" || { echo "BAD reuse"; bad=$((bad+1)); }
echo "control A: the source-only tree (box job 0671) must fail to load the TreeCore"
(cd / && PYTHONPATH=/work/serving/sglang/python python3 -c "from sglang.srt.mem_cache.rust_tree_core.extension import bindings" 2>&1 | tail -1) | tee /tmp/a.txt
grep -q "not bundled or cached" /tmp/a.txt || { echo "BAD control A"; bad=$((bad+1)); }
echo "control B: the image STOCK package without its bundled .so (no patch) fails too: not patch-specific"
mkdir -p /tmp/stock/python && cp -a /sgl-workspace/sglang-muse-spark/python/sglang /tmp/stock/python/ && find /tmp/stock/python/sglang -name "*.so" -delete
(cd / && PYTHONPATH=/tmp/stock/python python3 -c "from sglang.srt.mem_cache.rust_tree_core.extension import bindings" 2>&1 | tail -1) | tee /tmp/b.txt
grep -qE "Error" /tmp/b.txt || { echo "BAD control B"; bad=$((bad+1)); }
echo "control C: a truncated patch is refused and leaves nothing behind"
head -c 2000 $P > /tmp/bad.diff
python3 $R/make_overlay.py --patch /tmp/bad.diff --out /ovl/bad; [[ $? == 1 && ! -e /ovl/bad && ! -e /ovl/bad.tmp ]] || { echo "BAD control C"; bad=$((bad+1)); }
echo "TEST_OVERLAY $([[ $bad == 0 ]] && echo OK || echo "BAD $bad")"
rm -rf /ovl/* /ovl/.[!.]* 2>/dev/null
' 2>&1 | grep -vE "NVIDIA|cloud-native|NGC|Toolkit|license|^=+$|^\s*$|CUDA Version|Container image|governed|By pulling|A copy of|WARNING: The NVIDIA|Use the NVIDIA" | tee serving/rehearsal_2026-10-30/out/overlay_check.log
rmdir "$OVL" 2>/dev/null
grep -q "TEST_OVERLAY OK" serving/rehearsal_2026-10-30/out/overlay_check.log
