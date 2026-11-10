#!/usr/bin/env bash
# Negative controls for tests/prove_device_code.py and tools/run_tests_rebase.sh. Each control MUST fail; the script
# exits 0 only if every one did, and writes one line per control to <log dir>/NEGATIVE_SUMMARY.txt.
#   SGL_REPO=<git repo with 297e54fd> bash serving/m0e_rebase_297e54fd_20261110/tools/negative_controls_proof.sh <good tree> <work dir> <log dir>
# <good tree>: a tree from tests/make_tree.sh of patch.diff (the proof passes on it); <work dir>: empty scratch dir.
#   N1 one changed CUDA byte: a copy of the good tree, one byte of csrc/wgs_kernel.cuh's compiled body changed
#      (the first "__global__" after the header line becomes "__gaobal__": one byte, l -> a), so build.cuda_source() differs by exactly one byte
#   N2 the stale two-build contract: frozen b40bb0c6 (serving/m0e_final_20261108/patch.diff, main + small builds per
#      family) applied to its own base, a55ab7d5 (git archive from serving/sglang, read only)
#   N3 the stale test itself: v4's prove_device_code.py (md5 77bf4edf, kept in evidence/) on the GOOD tree
#   N4 the runner when its Python suites cannot run (PY=/nonexistent): it must exit non-zero
set -uo pipefail
GOOD="$1"; W="$2"; LOG="$3"; mkdir -p "$W" "$LOG"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"; P="$REPO/serving/m0e_rebase_297e54fd_20261110"
PY="${PY:-$REPO/.venv-judge/bin/python}"
export CUDA_VISIBLE_DEVICES=
cd "$REPO"
OK=1
expect_fail() {  # NAME REQUIRED_REGEX_OR_EMPTY CMD...: the command must exit non-zero (and print REQUIRED_REGEX if given)
  local name="$1" need="$2" rc seen=yes
  shift 2
  "$@" > "$LOG/$name.log" 2>&1
  rc=$?
  if [[ -n "$need" ]]; then grep -qE "$need" "$LOG/$name.log" || seen=no; fi
  if [[ $rc != 0 && $seen == yes ]]; then echo "$name rc=$rc required_text=$seen CAUGHT" | tee -a "$LOG/NEGATIVE_SUMMARY.txt"
  else echo "$name rc=$rc required_text=$seen NOT CAUGHT" | tee -a "$LOG/NEGATIVE_SUMMARY.txt"; OK=0; fi
}
# N1
cp -a "$GOOD/python" "$W/n1_tree_python" && mkdir -p "$W/n1" && mv "$W/n1_tree_python" "$W/n1/python"
K="$W/n1/python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_kernel.cuh"
python3 -I - "$K" <<'EOF' > "$LOG/N1_mutation.txt"
import sys
p = sys.argv[1]; b = open(p, "rb").read()
head = b.index(b"// clang-format off\n") + len(b"// clang-format off\n")
i = b.index(b"__global__", head)
nb = b[:i + 3] + b"a" + b[i + 4:]
assert len(nb) == len(b) and sum(x != y for x, y in zip(b, nb)) == 1
open(p, "wb").write(nb)
print(f"changed byte {i + 3} of {p.split('/muse_spark_wgs/')[1]}: {b[i + 3:i + 4]!r} -> b'a' (compiled body, after the header line)")
EOF
expect_fail N1_one_cuda_byte '"verdict": "DIFFERENT"' "$PY" -I -B "$P/tests/prove_device_code.py" --tree "$W/n1" --out "$LOG/N1_proof.json"
# N2
mkdir -p "$W/n2"
git -C "$REPO/serving/sglang" archive a55ab7d5 python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py \
  python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py | tar -x -C "$W/n2"
(cd "$W/n2" && git apply --whitespace=error-all "$REPO/serving/m0e_final_20261108/patch.diff") > "$LOG/N2_apply.log" 2>&1
echo "b40bb0c6 apply rc=$? md5=$(md5sum < "$REPO/serving/m0e_final_20261108/patch.diff" | cut -c1-32)" >> "$LOG/N2_apply.log"
expect_fail N2_stale_two_build_tree '"verdict": "DIFFERENT"' "$PY" -I -B "$P/tests/prove_device_code.py" --tree "$W/n2" --out "$LOG/N2_proof.json"
# N3 (run in place: evidence/ has the same depth below the repo as tests/, so its REPO and M0D paths resolve as they did)
expect_fail N3_stale_test_on_good_tree '"verdict": "DIFFERENT"' "$PY" -I -B "$P/evidence/prove_device_code_old_77bf4edf.py.txt" --tree "$GOOD" --out "$LOG/N3_proof.json"
# N4 (the runner refuses a non-empty log dir, so give it its own)
mkdir -p "$W/n4_tree" "$LOG/N4_runner_logs"
expect_fail N4_runner_without_python 'STAGE1_SUITES FAIL' env PY=/nonexistent/python SGL_REPO="${SGL_REPO:-}" bash "$P/tools/run_tests_rebase.sh" "$W/n4_tree" "$LOG/N4_runner_logs"
if ((OK)); then echo "NEGATIVE_CONTROLS ALL CAUGHT" | tee -a "$LOG/NEGATIVE_SUMMARY.txt"; exit 0; fi
echo "NEGATIVE_CONTROLS FAILED" | tee -a "$LOG/NEGATIVE_SUMMARY.txt"; exit 1
