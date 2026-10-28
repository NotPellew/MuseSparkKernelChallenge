#!/bin/bash
# Rerun the constant-lane A/Bs whose verdicts are INVALID because vj_ab.py run
# dropped a caller-exported AB_B_PATH (window 2026-10-28 03:17Z .. ~11:00Z).
# Every pair measured "hard5 vs hard2" instead of the design. Fixed tool:
# md5 6b35cb9b782eaa47ebb95681ee1d6aa9. New JSON only, under results/rerun/,
# so the old (lost/bad) names stay reserved. Candidate bytes are read-only here.
# Last pair is the never-measured MoE hard5 no-fence twin (audit section 3.2).
cd "$(dirname "$0")/../../.."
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
  problems/moe_w4a16/constant/cand_const_base.py \
  problems/moe_w4a16/constant/cand_const_fast3.py \
  problems/moe_w4a16/constant/cand_const_route1.py \
  problems/moe_w4a16/constant/cand_const_wgspre.py \
  problems/moe_w4a16/constant/cand_const_tinyfix.py \
  problems/moe_w4a16/constant/cand_const_readyall.py \
  problems/moe_w4a16/constant/cand_const_wgsbalance.py \
  problems/moe_w4a16/rebase/cand_vj_hard5.py \
  problems/moe_w4a16/rebase/cand_vj_h5_nofence.py

python3 - << 'PY'
# The A/A copy renames exactly one anchor in the A file; fail before compiling
# anything if the anchor is not unique there.
from pathlib import Path
for a, old in (
    ("problems/moe_w4a16/constant/cand_const_base.py", "okc_moe_w4a16_v216h5_"),
    ("problems/moe_w4a16/rebase/cand_vj_hard5.py", "okc_moe_w4a16_v216h5_"),
):
    n = Path(a).read_text().count(old)
    print(f"ANCHOR_COUNT {a} {old} {n}")
    if n != 1:
        raise SystemExit(f"ANCHOR_COUNT_BAD {a} {n}")
print("ANCHORS_OK")
PY
anchors=$?
if [ "$anchors" != 0 ]; then
  exit 2
fi

mkdir -p problems/moe_w4a16/constant/results/rerun \
  problems/moe_w4a16/rebase/ab_hard5/rerun

fail=0
# run_one NAME PROBLEM A_PATH B_PATH AA_OLD AA_NEW OUT
run_one() {
  name=$1
  problem=$2
  # ONLY_ARMS="a b": run just these arms (re-running the leftovers after a hang)
  if [ -n "${ONLY_ARMS:-}" ] && ! [[ " $ONLY_ARMS " == *" $name "* ]]; then
    echo "RERUN_SKIP $name (ONLY_ARMS=$ONLY_ARMS)"
    return 0
  fi
  unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
  export AB_A_PATH="$PWD/$3"
  export AB_B_PATH="$PWD/$4"
  export AB_AA_OLD="$5"
  export AB_AA_NEW="$6"
  out=$7
  echo "RERUN_ONE $name $(date -u +%FT%TZ)"
  echo "AB_A_PATH=$AB_A_PATH"
  echo "AB_B_PATH=$AB_B_PATH"
  echo "AB_AA_OLD=$AB_AA_OLD AB_AA_NEW=$AB_AA_NEW"
  # per-arm cap: 0392 hung 2h19m on route1 block 0 (one hang must not hold the box)
  timeout -k 30 "${ARM_TIMEOUT_S:-1800}" python3 -u dev/tools/vj_ab.py run "$problem" --blocks 5 --reps 24 --out "$out"
  rc=$?
  echo "AB_RC:$name:$rc"
  if [ -f "$out" ]; then
    python3 dev/tools/abstat.py "$out"
  fi
  if [ "$rc" != 0 ]; then
    fail=1
  fi
}

C=problems/moe_w4a16/constant
R=$C/results/rerun
A=$C/cand_const_base.py
H5OLD="okc_moe_w4a16_v216h5_"
CAA="okc_moe_w4a16_constaa_"

# Highest design weight first, so a timeout cannot cost the evidence that matters.
# route1 HANGS (MEASURED 0392, see HANDOFF 2026-10-28 16:40): skipped
# run_one route1     moe "$A" $C/cand_const_route1.py     "$H5OLD" "$CAA" $R/route1_ab.json
run_one wgsbalance moe "$A" $C/cand_const_wgsbalance.py "$H5OLD" "$CAA" $R/wgsbalance_ab.json
run_one fast3      moe "$A" $C/cand_const_fast3.py      "$H5OLD" "$CAA" $R/fast3_ab.json
run_one wgspre     moe "$A" $C/cand_const_wgspre.py     "$H5OLD" "$CAA" $R/wgspre_ab.json
# tinyready bytes predate the 0343 generation fix; tinyfix is tinyready + that
# fix (job 0351 SOAK_ALL_OK), so this arm measures the design on fixed bytes.
run_one tinyready  moe "$A" $C/cand_const_tinyfix.py    "$H5OLD" "$CAA" $R/tinyready_ab.json
# readyall is already the fixed generation (md5 d12998770...).
# readyall HANGS (MEASURED 0412: B check at bs32 never returned, GPU 100 %, see HANDOFF 2026-10-28 17:20): skipped
# run_one readyall   moe "$A" $C/cand_const_readyall.py   "$H5OLD" "$CAA" $R/readyall_ab.json

# Audit section 3.2: hard5 vs its no-fence twin, never measured (0250b was invalid).
run_one h5_nofence moe problems/moe_w4a16/rebase/cand_vj_hard5.py \
  problems/moe_w4a16/rebase/cand_vj_h5_nofence.py \
  "$H5OLD" "okc_moe_w4a16_v216h5aa_" \
  problems/moe_w4a16/rebase/ab_hard5/rerun/h5_nofence.json

echo "RERUN_AB_END $(date -u +%FT%TZ) fail=$fail"
date -u
exit "$fail"
