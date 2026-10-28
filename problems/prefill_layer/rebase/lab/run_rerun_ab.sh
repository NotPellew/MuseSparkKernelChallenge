#!/bin/bash
# Rerun the A/Bs whose vj_ab.py run dropped AB_B_PATH.
# New JSON only. The old files stay as evidence of the bad pairs.
# 1. MoE hard5 vs base
# 2. MoE elect vs hard5
# 3. Prefill elect vs hard1
# 4. Prefill setmaxnreg-off vs hard1
cd "$(dirname "$0")/../../../.."
date -u
echo "RERUN_AB_START $(date -u +%FT%TZ)"

expect=6b35cb9b782eaa47ebb95681ee1d6aa9
got=$(md5sum dev/tools/vj_ab.py | awk '{print $1}')
echo "VJ_AB_MD5 $got"
if [ "$got" != "$expect" ]; then
  echo "VJ_AB_MD5_MISMATCH"
  exit 2
fi
python3 - << 'PY'
from pathlib import Path
t = Path("dev/tools/vj_ab.py").read_text()
assert 'del env["AB_B_PATH"]' not in t
assert "Do not drop a caller-supplied AB_B_PATH" in t
print("VJ_AB_KEEPS_B")
PY
keep=$?
if [ "$keep" != 0 ]; then
  echo "VJ_AB_STILL_DROPS_B"
  exit 2
fi

md5sum \
  problems/moe_w4a16/rebase/cand_vj_base.py \
  problems/moe_w4a16/rebase/cand_vj_hard5.py \
  problems/moe_w4a16/rebase/lab/h5elect/elect.py \
  problems/prefill_layer/rebase/cand_vj_hard1.py \
  problems/prefill_layer/rebase/lab/h1elect/elect.py \
  problems/prefill_layer/rebase/lab/h1smnr/nosmnr.py

python3 - << 'PY'
import hashlib
from pathlib import Path
want = {
    "problems/moe_w4a16/rebase/cand_vj_base.py": "2143fae2660f8e11e967b66b2cff6fdf",
    "problems/moe_w4a16/rebase/cand_vj_hard5.py": "b5569bc70a0da5ef1d3fef82457d7996",
    "problems/moe_w4a16/rebase/lab/h5elect/elect.py": "82f825f21a20ebc63bbf1da9f4c8ddc8",
    "problems/prefill_layer/rebase/cand_vj_hard1.py": "56236d80a81850936abf15f13f369334",
    "problems/prefill_layer/rebase/lab/h1elect/elect.py": "faa642e0d24818498ba3f20ca567a837",
    "problems/prefill_layer/rebase/lab/h1smnr/nosmnr.py": "46a894ba6b479a22a139b8864ea9b389",
}
for path, md5 in want.items():
    got = hashlib.md5(Path(path).read_bytes()).hexdigest()
    if got != md5:
        raise SystemExit(f"MD5_MISMATCH {path} {got}")
print("CANDIDATE_MD5_OK")
PY
files=$?
if [ "$files" != 0 ]; then
  exit 2
fi

mkdir -p problems/moe_w4a16/rebase/ab_hard5/rerun \
  problems/prefill_layer/rebase/ab_hard1/rerun

fail=0
run_one() {
  name=$1
  problem=$2
  out=$3
  echo "RERUN_ONE $name $(date -u +%FT%TZ)"
  echo "AB_A_PATH=${AB_A_PATH-<unset>}"
  echo "AB_B_PATH=${AB_B_PATH-<unset>}"
  echo "AB_AA_OLD=${AB_AA_OLD-<unset>}"
  python3 -u dev/tools/vj_ab.py run "$problem" --blocks 5 --reps 24 --out "$out"
  rc=$?
  echo "AB_RC:$name:$rc"
  if [ -f "$out" ]; then
    python3 dev/tools/abstat.py "$out"
  fi
  if [ "$rc" != 0 ]; then
    fail=1
  fi
}

unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/moe_w4a16/rebase/cand_vj_base.py"
export AB_B_PATH="$PWD/problems/moe_w4a16/rebase/cand_vj_hard5.py"
run_one h5_vs_base moe problems/moe_w4a16/rebase/ab_hard5/rerun/h5_vs_base.json

unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/moe_w4a16/rebase/cand_vj_hard5.py"
export AB_B_PATH="$PWD/problems/moe_w4a16/rebase/lab/h5elect/elect.py"
export AB_AA_OLD="okc_moe_w4a16_v216h5_"
export AB_AA_NEW="okc_moe_w4a16_v216h5aa_"
run_one h5_elect moe problems/moe_w4a16/rebase/ab_hard5/rerun/elect_vs_hard5.json

unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/prefill_layer/rebase/cand_vj_hard1.py"
export AB_B_PATH="$PWD/problems/prefill_layer/rebase/lab/h1elect/elect.py"
export AB_AA_OLD="okc_prefill_moe_"
export AB_AA_NEW="okc_prefill_moeaa_"
run_one h1_elect prefill problems/prefill_layer/rebase/ab_hard1/rerun/elect_vs_hard1.json

unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/prefill_layer/rebase/cand_vj_hard1.py"
export AB_B_PATH="$PWD/problems/prefill_layer/rebase/lab/h1smnr/nosmnr.py"
export AB_AA_OLD="okc_prefill_moe_"
export AB_AA_NEW="okc_prefill_moeaa_"
run_one h1_smnr prefill problems/prefill_layer/rebase/ab_hard1/rerun/smnr_off_vs_hard1.json

unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
echo "RERUN_AB_END $(date -u +%FT%TZ) fail=$fail"
date -u
exit "$fail"
