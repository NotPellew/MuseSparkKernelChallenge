#!/usr/bin/env bash
# Negative controls for v2c's stage 1 checks (port of serving/m0e_v2b_20261111/tools/negative_controls_v2b.sh). Each control
# MUST fail; exit 0 only if every one did. One line per control in <log dir>/NEGATIVE_SUMMARY.txt. Runs on the private
# copy and trees a finished tools/run_tests_v2c.sh left in its work dir. V2C: the summary count is derived from the controls
# that ran (Sol: v2b's script printed a hard-coded 15 for its 14 controls).
#   bash serving/m0e_v2c_20261111/tools/negative_controls_v2c.sh <runner work dir> <empty scratch dir> <empty log dir>
#   (LINT_BIN and SGL_REPO as for the runner; serving/sglang, an a55ab7d5 clone, is only read with git archive for N3)
# Device proof (tests/prove_device_code.py):
#   N1 one changed byte of compiled CUDA; N2 one changed byte of runner.py (not compiled); N3 the stale two-build tree
# Fixtures (tests/fixtures_cpu.py --quick; each must exit 1 AND print the named FAIL lines):
#   N4 the 79ee7d9d tree with its own patch
#   N7 the v2 tree (b581a51e) with its own patch: Sol's four sites S1-S4 (the fail-first cases), U4, U4b, U8, J13
#   N8 the v2b tree (5714677b) with its own patch: Sol's mixed-architecture case X1 (fail-first), K2 on SM80, R1, J13
#   MC1 v2c whose policy reads the device again (_fast_moe_may_run back in _fast_moe_eligible, v2b's rule): X1, J13, K2
#   MB1 v2c with v2's lift back in admission._prepare (a check_layer refusal clears the mark): S2, S3
#   MB2 v2c whose hook marks only layers admitted fast (a per-rank outcome): U2, U4, S2, S3
#   MB3 v2c whose policy ignores the EP size (EP1 counts as eligible): U1, U4, S1, S4, U8
#   MB4 v2c without the guard against a fast state on an ineligible layer: U8
#   MU4 v2c whose restore refuses whenever the fast path may run (79ee7d9d's rule): U1, K3
#   MR1 / MR2 v2c without the ROCm guard in the hook / in admission.check_layer: R1 + K2-ROCm / R2
# Lint and runner: N5 tools/lint_v2.sh on the 79ee7d9d tree; N6 the runner when its Python cannot run
set -uo pipefail
RW="$(cd "$1" && pwd)"; W="$2"; LOG="$3"
mkdir -p "$W" "$LOG"
[[ -z "$(ls -A "$W")" && -z "$(ls -A "$LOG")" ]] || { echo "want empty scratch and log dirs" >&2; exit 2; }
SRC="$(cd "$(dirname "$0")/../../.." && pwd)"
R="$RW/repo"; V="$R/serving/m0e_v2c_20261111"; RB="$R/serving/m0e_rebase_297e54fd_20261110"
TV="$RW/tree_v2"; TR="$RW/tree_ref"; PY="$R/.venv-judge/bin/python"
export CUDA_VISIBLE_DEVICES= OKC_SKIP_STALE_LOCK_CLEANUP=1
cd "$R"
OK=1
RAN=0
CAUGHT=0
expect_fail() {  # NAME "REGEX1|REGEX2..." CMD...: CMD must exit non-zero and its log must match every listed regex
  local name="$1" need="$2" rc seen=yes
  shift 2
  "$@" > "$LOG/$name.log" 2>&1
  rc=$?
  if [[ -n "$need" ]]; then
    IFS='|' read -ra pats <<< "$need"
    for p in "${pats[@]}"; do grep -qE -- "$p" "$LOG/$name.log" || { seen=no; echo "missing: $p" >> "$LOG/$name.missing"; }; done
  fi
  RAN=$((RAN + 1))
  if [[ $rc != 0 && $seen == yes ]]; then CAUGHT=$((CAUGHT + 1)); echo "$name rc=$rc required_text=$seen CAUGHT" | tee -a "$LOG/NEGATIVE_SUMMARY.txt"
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
more() {  # DIR FILE(relative) OLD NEW: one more replacement (must occur once) in an existing mutant tree
  python3 -I - "$1/$2" "$3" "$4" <<'EOF'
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
expect_fail N4_fixtures_on_79ee7d9d '^FAIL U1 \(V2B\)|^FAIL U4 \(V2B\)|^FAIL S1 \(V2B\)|^FAIL S4 \(V2B\)|^FAIL U8 \(V2B\)|^FAIL J13 \(V2C\)|^FAIL X1 \(V2C\)|^FAIL R1 \(V2C\)|^FAIL R2 \(V2\)|^FAIL K2 \(V2C\) with ROCm|^FAIL K3 \(V2\)|^FAIL J4b \(V2\)|^FAIL J4d \(V2\)' \
  fixtures "$W/n4" "$RB/patch.diff"
# N7: the v2 tree, the fail-first cases for Sol's four sites
mkdir -p "$W/n7" && SGL_REPO="$SGL_REPO" bash "$V/tests/make_tree.sh" "$W/n7" "$R/serving/m0e_v2_20261111/patch.diff" > "$LOG/N7_make_tree.log" 2>&1
echo "v2 tree rc=$? patch md5=$(md5sum < "$R/serving/m0e_v2_20261111/patch.diff" | cut -c1-32)" >> "$LOG/N7_make_tree.log"
expect_fail N7_fixtures_on_v2 '^FAIL S1 \(V2B\)|^FAIL S2 \(V2B\)|^FAIL S3 \(V2B\)|^FAIL S4 \(V2B\)|^FAIL U4 \(V2B\)|^FAIL U4b \(V2B|^FAIL U8 \(V2B\)|^FAIL J13 \(V2C\)' \
  fixtures "$W/n7" "$R/serving/m0e_v2_20261111/patch.diff"
# N8: the v2b tree, the fail-first case for Sol's mixed-architecture reproduction
mkdir -p "$W/n8" && SGL_REPO="$SGL_REPO" bash "$V/tests/make_tree.sh" "$W/n8" "$R/serving/m0e_v2b_20261111/patch.diff" > "$LOG/N8_make_tree.log" 2>&1
echo "v2b tree rc=$? patch md5=$(md5sum < "$R/serving/m0e_v2b_20261111/patch.diff" | cut -c1-32)" >> "$LOG/N8_make_tree.log"
expect_fail N8_fixtures_on_v2b '^FAIL X1 \(V2C\)|^FAIL K2 \(V2C\) with a non-SM90 GPU|^FAIL R1 \(V2C\)|^FAIL J13 \(V2C\)' \
  fixtures "$W/n8" "$R/serving/m0e_v2b_20261111/patch.diff"
# MB1-MB4, MU4, MR1-MR2
mutate mb1 "$ADM" '    reason = check_layer(layer, group_size=group_size)
    if reason is not None:
        raise selftest.AdmissionRejected(reason, kind="precondition")
' '    reason = check_layer(layer, group_size=group_size)
    if reason is not None:
        layer._derived_weight_cache_error = None
        raise selftest.AdmissionRejected(reason, kind="precondition")
'
expect_fail MB1_lift_on_check_layer_refusal '^FAIL S2 \(V2B\)|^FAIL S3 \(V2B\)' fixtures "$W/mb1" "$V/patch.diff"
mutate mb2 "$HOOK" '        if eligible:
            layer._derived_weight_cache_error = _FAST_MOE_UPDATE_ERROR
' ''
more "$W/mb2" "$HOOK" '                layer.fast_moe = fast_moe
' '                layer.fast_moe = fast_moe
                layer._derived_weight_cache_error = _FAST_MOE_UPDATE_ERROR
'
expect_fail MB2_outcome_marking '^FAIL U2 \(V2\)|^FAIL U4 \(V2B\)|^FAIL S2 \(V2B\)|^FAIL S3 \(V2B\)' fixtures "$W/mb2" "$V/patch.diff"
mutate mb3 "$HOOK" '        and n_global >= 2 * n_local
' ''
expect_fail MB3_policy_ignores_ep_size '^FAIL U1 \(V2B\)|^FAIL U4 \(V2B\)|^FAIL S1 \(V2B\)|^FAIL S4 \(V2B\)|^FAIL U8 \(V2B\)' fixtures "$W/mb3" "$V/patch.diff"
mutate mb4 "$HOOK" "                if not eligible:  # admission's preconditions imply eligibility; never serve it unmarked
                    raise RuntimeError(
                        \"[fast-moe] admission took a layer the update policy calls ineligible\"
                    )
" ''
expect_fail MB4_no_ineligible_guard '^FAIL U8 \(V2B\)' fixtures "$W/mb4" "$V/patch.diff"
mutate mc1 "$HOOK" '        envs.SGLANG_ENABLE_MUSE_SPARK_FAST_MOE.get()
        and group_size == _FAST_MOE_GROUP_SIZE
' '        _fast_moe_may_run()
        and group_size == _FAST_MOE_GROUP_SIZE
'
expect_fail MC1_policy_reads_the_device '^FAIL X1 \(V2C\)|^FAIL J13 \(V2C\)|^FAIL K2 \(V2C\) with a non-SM90 GPU' fixtures "$W/mc1" "$V/patch.diff"
mutate mu4 "$HOOK" '        reason = getattr(layer, "_derived_weight_cache_error", None)
        if reason is not None:
            raise RuntimeError(reason)
' '        if _fast_moe_may_run():
            raise RuntimeError(_FAST_MOE_UPDATE_ERROR)
'
expect_fail MU4_unconditional_restore_refusal '^FAIL U1 \(V2B\)|^FAIL K3 \(V2\)' fixtures "$W/mu4" "$V/patch.diff"
mutate mr1 "$HOOK" "        and torch.version.hip is None
" ""
expect_fail MR1_no_rocm_guard_hook '^FAIL R1 \(V2C\)|^FAIL K2 \(V2C\) with ROCm' fixtures "$W/mr1" "$V/patch.diff"
mutate mr2 "$ADM" '    if torch.version.hip is not None:
        return "needs CUDA: ROCm is not supported (gfx90a also reports compute capability 9.0)"
' ""
expect_fail MR2_no_rocm_guard_admission '^FAIL R2 \(V2\)' fixtures "$W/mr2" "$V/patch.diff"
# N5, N6
expect_fail N5_lint_on_79ee7d9d '^ruff_format rc=1$|^LINT FAIL$' bash "$V/tools/lint_v2.sh" "$TR" "$LOG/N5_lint"
mkdir -p "$W/n6_work" "$LOG/N6_runner_logs"
expect_fail N6_runner_without_python 'STAGE1_SUITES FAIL' env PY=/nonexistent/python SGL_REPO="${SGL_REPO:-}" LINT_BIN="${LINT_BIN:-}" \
  bash "$SRC/serving/m0e_v2c_20261111/tools/run_tests_v2c.sh" "$W/n6_work" "$LOG/N6_runner_logs"
n_calls=$(grep -c '^expect_fail ' "$0")
if ((OK)) && [[ $CAUGHT == "$RAN" && $RAN == "$n_calls" ]]; then
  echo "NEGATIVE_CONTROLS ALL CAUGHT ($CAUGHT of $RAN run; $n_calls in this script)" | tee -a "$LOG/NEGATIVE_SUMMARY.txt"; exit 0
fi
echo "NEGATIVE_CONTROLS FAILED ($CAUGHT caught of $RAN run; $n_calls in this script)" | tee -a "$LOG/NEGATIVE_SUMMARY.txt"; exit 1
