#!/usr/bin/env bash
# Stage 1 (serving/tools/STAGES.md) of the rebased patch in one command: every offline test, in order.
#   SGL_REPO=<git repo with commit 297e54fd> bash serving/m0e_rebase_297e54fd_20261110/tools/run_tests_rebase.sh <empty dir> <log dir>
# Suites:
#   patch_md5             patch.diff is the reviewed bytes (79ee7d9d)
#   check_patch_selftest  serving/tools/check_patch.py --selftest
#   check_patch           serving/tools/check_patch.py patch.diff (CLEAN)
#   make_tree             tests/make_tree.sh into <empty dir> (full 297e54fd archive, strict git apply), then every
#                         patched file's md5 against evidence/tree_m0e.md5
#   fixtures_cpu          tests/fixtures_cpu.py (all fixtures, no --quick)
#   dryrun_probe_cpu      tests/dryrun_probe_cpu.py
#   schema_vs_dryrun      tests/schema_vs_dryrun.py (reads the dry run's record)
#   prove_device_code     tests/prove_device_code.py (the one-build device-code identity proof)
# A suite passes only if its command exits 0 AND its log has its pass line (so a suite that did not run, or stopped
# early with exit 0, fails). Exit 0 only if every suite passed; SUMMARY.txt in <log dir> has one line per suite.
# Python: .venv-judge (torch 2.14.1+cu130 git 5c488690, triton 3.8.0, the new judge image's versions) unless PY is set.
# CPU only: CUDA hidden, dev/gpurun memory caps without the GPU lock, no stale-lock housekeeping.
set -uo pipefail
TREE="$1"; LOG="$2"; mkdir -p "$LOG"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"; P="$REPO/serving/m0e_rebase_297e54fd_20261110"
PY="${PY:-$REPO/.venv-judge/bin/python}"
PATCH_MD5=79ee7d9d931d8658f699fa49fed5a5e9
cd "$REPO"
export CUDA_VISIBLE_DEVICES= OKC_SKIP_STALE_LOCK_CLEANUP=1
[[ -z "$(ls -A "$LOG")" ]] || { echo "want an empty log dir: $LOG" >&2; exit 2; }
rm -f "$P"/tests/out/fixtures_cpu.json "$P"/tests/out/dryrun_probe_cpu.json "$P"/tests/out/device_code_proof.json
date -u > "$LOG/started_utc.txt"
"$PY" -c 'import sys, torch, triton; print(sys.version.split()[0], torch.__version__, torch.version.git_version, triton.__version__)' > "$LOG/python_env.txt" 2>&1
FAILED=0
suite() {  # NAME PASS_REGEX CMD...: run CMD (log NAME.log), then require rc 0 and one line matching PASS_REGEX
  local name="$1" pass="$2" rc marker
  shift 2
  "$@" > "$LOG/$name.log" 2>&1
  rc=$?
  if python3 -I -c 'import re, sys; sys.exit(0 if re.search(sys.argv[1], open(sys.argv[2], errors="replace").read(), re.M) else 1)' \
      "$pass" "$LOG/$name.log"; then marker=yes; else marker=no; fi
  if [[ $rc == 0 && $marker == yes ]]; then
    echo "$name rc=$rc pass_line=$marker PASS" | tee -a "$LOG/SUMMARY.txt"
  else
    echo "$name rc=$rc pass_line=$marker FAIL" | tee -a "$LOG/SUMMARY.txt"
    FAILED=1
  fi
}
suite patch_md5 "^$PATCH_MD5\$" bash -c "md5sum < '$P/patch.diff' | cut -c1-32"
suite check_patch_selftest '^selftest: PASS$' python3 -I serving/tools/check_patch.py --selftest
suite check_patch '^result +CLEAN$' python3 -I serving/tools/check_patch.py "$P/patch.diff"
suite make_tree '^TREE_MD5_OK 14$' bash -c "bash '$P/tests/make_tree.sh' '$TREE' '$P/patch.diff' && cd '$TREE' && md5sum -c --quiet '$P/evidence/tree_m0e.md5' && echo TREE_MD5_OK \$(wc -l < '$P/evidence/tree_m0e.md5')"
suite fixtures_cpu '^M0E_FIXTURES (9[3-9]|[1-9][0-9]{2,})/\1 OK' env OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun "$PY" -I -B "$P/tests/fixtures_cpu.py" --tree "$TREE"
cp "$P/tests/out/fixtures_cpu.json" "$LOG/" 2>/dev/null
suite dryrun_probe_cpu '^DRYRUN OK: ' env OKC_NOLOCK=1 OKC_MEM=12G dev/gpurun "$PY" -I -B "$P/tests/dryrun_probe_cpu.py" --tree "$TREE"
cp "$P/tests/out/dryrun_probe_cpu.json" "$LOG/" 2>/dev/null
suite schema_vs_dryrun '^M0E_SCHEMA_VS_DRYRUN 8/8 OK$' python3 -I -B "$P/tests/schema_vs_dryrun.py"
suite prove_device_code '^ "verdict": "IDENTICAL",$' env OKC_NOLOCK=1 OKC_MEM=6G dev/gpurun "$PY" -I -B "$P/tests/prove_device_code.py" --tree "$TREE" --out "$LOG/device_code_proof.json"
n=$(wc -l < "$LOG/SUMMARY.txt")
[[ $n == 8 ]] || { echo "only $n of 8 suites recorded" | tee -a "$LOG/SUMMARY.txt"; FAILED=1; }
date -u > "$LOG/finished_utc.txt"
if ((FAILED)); then echo "STAGE1_SUITES FAIL" | tee -a "$LOG/SUMMARY.txt"; exit 1; fi
echo "STAGE1_SUITES PASS (8 of 8)" | tee -a "$LOG/SUMMARY.txt"
exit 0
