#!/usr/bin/env bash
# Negative controls for v2's stage 1 checks. Each control MUST fail; exit 0 only if every one did. One line per control in
# <log dir>/NEGATIVE_SUMMARY.txt. Runs on the private copy and trees a finished tools/run_tests_v2.sh left in its work dir.
#   bash serving/m0e_v2_20261111/tools/negative_controls_v2.sh <runner work dir> <empty scratch dir> <empty log dir>
#   (LINT_BIN as for the runner; serving/sglang, an a55ab7d5 clone, is only read with git archive for N3)
# Device proof (tests/prove_device_code.py):
#   N1 one changed byte of compiled CUDA (wgs_kernel.cuh's first "__global__" after its header line -> "__gaobal__")
#   N2 one changed byte of a host file the build does not compile (runner.py: a comment's first letter); the compiled
#      input is unchanged, so only the V2 byte-identity check of the build and launch files can see it
#   N3 the stale two-build contract: frozen b40bb0c6 applied to a55ab7d5 (as the rebase packet's N2)
# Fixtures (tests/fixtures_cpu.py --quick; each must exit 1 AND print the named FAIL lines):
#   N4 the 79ee7d9d tree with its own patch: the old update policy, no ROCm guard, the full NOTICE
#   MU1 v2 without the lift in admission._prepare: stock-only layers keep the refusal
#   MU2 v2 with the EP-local global-scale check inside check_layer: that value then lifts the refusal on one rank
#   MU3 v2 whose hook marks only layers admitted fast (a per-rank outcome): fallen-back layers and ranks allow updates
#   MU4 v2 whose restore refuses whenever the fast path may run (79ee7d9d's rule): stock-only layers lose restore
#   MR1 v2 without the ROCm guard in the hook's _fast_moe_may_run
#   MR2 v2 without the ROCm guard in admission.check_layer
# Lint and runner:
#   N5 tools/lint_v2.sh on the 79ee7d9d tree (ruff-format finding at selftest.py's _MIXED_TOKENS)
#   N6 the runner when its Python cannot run (PY=/nonexistent): it must exit non-zero
set -uo pipefail
RW="$(cd "$1" && pwd)"; W="$2"; LOG="$3"
mkdir -p "$W" "$LOG"
[[ -z "$(ls -A "$W")" && -z "$(ls -A "$LOG")" ]] || { echo "want empty scratch and log dirs" >&2; exit 2; }
SRC="$(cd "$(dirname "$0")/../../.." && pwd)"
R="$RW/repo"; V="$R/serving/m0e_v2_20261111"; RB="$R/serving/m0e_rebase_297e54fd_20261110"
TV="$RW/tree_v2"; TR="$RW/tree_ref"; PY="$R/.venv-judge/bin/python"
export CUDA_VISIBLE_DEVICES= OKC_SKIP_STALE_LOCK_CLEANUP=1
cd "$R"
OK=1
expect_fail() {  # NAME "REGEX1|REGEX2..." CMD...: CMD must exit non-zero and its log must match every listed regex
  local name="$1" need="$2" rc seen=yes
  shift 2
  "$@" > "$LOG/$name.log" 2>&1
  rc=$?
  if [[ -n "$need" ]]; then
    IFS='|' read -ra pats <<< "$need"
    for p in "${pats[@]}"; do grep -qE -- "$p" "$LOG/$name.log" || { seen=no; echo "missing: $p" >> "$LOG/$name.missing"; }; done
  fi
  if [[ $rc != 0 && $seen == yes ]]; then echo "$name rc=$rc required_text=$seen CAUGHT" | tee -a "$LOG/NEGATIVE_SUMMARY.txt"
  else echo "$name rc=$rc required_text=$seen NOT CAUGHT" | tee -a "$LOG/NEGATIVE_SUMMARY.txt"; OK=0; fi
}
mutate() {  # NAME FILE(relative to the tree) OLD NEW: copy the v2 tree to $W/NAME, replace OLD (must occur once) by NEW
  local name="$1" rel="$2"
  cp -a "$TV" "$W/$name" && python3 -I - "$W/$name/$rel" "$3" "$4" <<'EOF'
import sys
p, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
t = open(p).read()
assert t.count(old) == 1, f"{p}: {t.count(old)} occurrences"
open(p, "w").write(t.replace(old, new, 1))
EOF
}
proof() { env OKC_NOLOCK=1 OKC_MEM=6G dev/gpurun "$PY" -I -B "$V/tests/prove_device_code.py" --tree "$1" --ref-tree "$TR" --out "$LOG/$2_proof.json"; }
fixtures() { env OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun "$PY" -I -B "$V/tests/fixtures_cpu.py" --tree "$1" --patch "$2" --quick; }
ADM=python/sglang/srt/layers/moe/muse_spark_wgs/admission.py
HOOK=python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py
# N1
cp -a "$TV" "$W/n1"
python3 -I - "$W/n1/python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_kernel.cuh" <<'EOF' > "$LOG/N1_mutation.txt"
import sys
p = sys.argv[1]; b = open(p, "rb").read()
head = b.index(b"// clang-format off\n") + len(b"// clang-format off\n")
i = b.index(b"__global__", head)
nb = b[:i + 3] + b"a" + b[i + 4:]
assert len(nb) == len(b) and sum(x != y for x, y in zip(b, nb)) == 1
open(p, "wb").write(nb)
print(f"changed byte {i + 3}: {b[i + 3:i + 4]!r} -> b'a' (compiled body, after the header line)")
EOF
expect_fail N1_one_cuda_byte '"verdict": "DIFFERENT"|"cuda_sha256_pinned": false' proof "$W/n1" N1
# N2
mutate n2 python/sglang/srt/layers/moe/muse_spark_wgs/runner.py "# Not registered as a submodule" "# not registered as a submodule"
expect_fail N2_one_host_launcher_byte '"verdict": "DIFFERENT"|"build_and_launch_files_byte_identical_to_79ee7d9d": false|"cuda_sha256_pinned": true' proof "$W/n2" N2
# N3
mkdir -p "$W/n3"
git -C "$SRC/serving/sglang" archive a55ab7d5 python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py \
  python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py | tar -x -C "$W/n3"
(cd "$W/n3" && git apply --whitespace=error-all "$SRC/serving/m0e_final_20261108/patch.diff") > "$LOG/N3_apply.log" 2>&1
echo "b40bb0c6 apply rc=$? md5=$(md5sum < "$SRC/serving/m0e_final_20261108/patch.diff" | cut -c1-32)" >> "$LOG/N3_apply.log"
expect_fail N3_stale_two_build_tree '"verdict": "DIFFERENT"' proof "$W/n3" N3
# N4: the 79ee7d9d tree (a fresh copy: the fixtures edit csrc files of their tree temporarily)
cp -a "$TR" "$W/n4"
expect_fail N4_fixtures_on_79ee7d9d '^FAIL U1 \(V2\)|^FAIL U4 \(V2\)|^FAIL R1 \(V2\)|^FAIL R2 \(V2\)|^FAIL K2 with ROCm|^FAIL K3 \(V2\)|^FAIL J4b \(V2\)|^FAIL J4d \(V2\)' \
  fixtures "$W/n4" "$RB/patch.diff"
# MU1-MU4, MR1-MR2
mutate mu1 "$ADM" "        layer._derived_weight_cache_error = None
" "        pass
"
expect_fail MU1_no_lift '^FAIL U1 \(V2\)|^FAIL U4 \(V2\)' fixtures "$W/mu1" "$V/patch.diff"
mutate mu2 "$ADM" "        or _check_serving_mode()
    )" "        or _check_serving_mode()
        or _check_global_scales(layer)
    )"
expect_fail MU2_values_decide '^FAIL U5 \(V2\)' fixtures "$W/mu2" "$V/patch.diff"
mutate mu3 "$HOOK" "            layer._derived_weight_cache_error = _FAST_MOE_UPDATE_ERROR
            # Must run before the Marlin repack: it reads the checkpoint layout.
            fast_moe = _prepare_fast_moe(layer, group_size=self.quant_config.group_size)
            if fast_moe is not None:
                layer.fast_moe = fast_moe
" "            # Must run before the Marlin repack: it reads the checkpoint layout.
            fast_moe = _prepare_fast_moe(layer, group_size=self.quant_config.group_size)
            if fast_moe is not None:
                layer.fast_moe = fast_moe
                layer._derived_weight_cache_error = _FAST_MOE_UPDATE_ERROR
"
expect_fail MU3_outcome_marking '^FAIL U2 \(V2\)|^FAIL U4 \(V2\)' fixtures "$W/mu3" "$V/patch.diff"
mutate mu4 "$HOOK" '        reason = getattr(layer, "_derived_weight_cache_error", None)
        if reason is not None:
            raise RuntimeError(reason)
' '        if _fast_moe_may_run():
            raise RuntimeError(_FAST_MOE_UPDATE_ERROR)
'
expect_fail MU4_unconditional_restore_refusal '^FAIL U1 \(V2\)|^FAIL K3 \(V2\)' fixtures "$W/mu4" "$V/patch.diff"
mutate mr1 "$HOOK" "        and torch.version.hip is None
" ""
expect_fail MR1_no_rocm_guard_hook '^FAIL R1 \(V2\)|^FAIL K2 with ROCm' fixtures "$W/mr1" "$V/patch.diff"
mutate mr2 "$ADM" '    if torch.version.hip is not None:
        return "needs CUDA: ROCm is not supported (gfx90a also reports compute capability 9.0)"
' ""
expect_fail MR2_no_rocm_guard_admission '^FAIL R2 \(V2\)' fixtures "$W/mr2" "$V/patch.diff"
# N5, N6
expect_fail N5_lint_on_79ee7d9d '^ruff_format rc=1$|^LINT FAIL$' bash "$V/tools/lint_v2.sh" "$TR" "$LOG/N5_lint"
mkdir -p "$W/n6_work" "$LOG/N6_runner_logs"
expect_fail N6_runner_without_python 'STAGE1_SUITES FAIL' env PY=/nonexistent/python SGL_REPO="${SGL_REPO:-}" LINT_BIN="${LINT_BIN:-}" \
  bash "$SRC/serving/m0e_v2_20261111/tools/run_tests_v2.sh" "$W/n6_work" "$LOG/N6_runner_logs"
if ((OK)); then echo "NEGATIVE_CONTROLS ALL CAUGHT (12 of 12)" | tee -a "$LOG/NEGATIVE_SUMMARY.txt"; exit 0; fi
echo "NEGATIVE_CONTROLS FAILED" | tee -a "$LOG/NEGATIVE_SUMMARY.txt"; exit 1
