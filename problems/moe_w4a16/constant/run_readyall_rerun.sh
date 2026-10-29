#!/bin/bash
# Finish the one constant-lane arm that has no verdict: readyall
# (cand_const_readyall.py md5 d12998770..., i.e. the fixed WS-helper generation).
#
# History, so the two stages make sense: 0412 printed one block's medians
# (bs1 1.0225, bs8 1.0255, bs16 1.0058) and was force-cancelled at 17:19:20Z
# while still inside its first block. The 17:20 note called that a HANG; the
# 17:31 note walked it back (the process was killed, so it was never observed
# to not return). Stage 1 settles that with a 7 min cap on one scored block;
# stage 2 only runs if stage 1 finishes, so a real wedge costs 7 min, not 30.
#
# A = cand_const_base.py (= hard5, md5 b5569bc7), B = cand_const_readyall.py.
# A/A anchors are the constant-lane ones; without them _aa_copy mismatches.
cd "$(dirname "$0")/../../.."
date -u
echo "READYALL_RERUN_START $(date -u +%FT%TZ)"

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
[ $? = 0 ] || { echo "VJ_AB_STILL_DROPS_B"; exit 2; }

md5sum problems/moe_w4a16/constant/cand_const_base.py \
       problems/moe_w4a16/constant/cand_const_readyall.py \
       problems/moe_w4a16/rebase/cand_vj_hard5.py

unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/moe_w4a16/constant/cand_const_base.py"
export AB_B_PATH="$PWD/problems/moe_w4a16/constant/cand_const_readyall.py"
export AB_AA_OLD="okc_moe_w4a16_v216h5_"
export AB_AA_NEW="okc_moe_w4a16_constaa_"
export AB_REPS=24
echo "AB_A_PATH=$AB_A_PATH"
echo "AB_B_PATH=$AB_B_PATH"
echo "AB_AA_OLD=$AB_AA_OLD AB_AA_NEW=$AB_AA_NEW AB_REPS=$AB_REPS"

R=problems/moe_w4a16/constant/results/rerun
mkdir -p "$R"

echo "STAGE1 block moe ab 0 $(date -u +%FT%TZ)"
timeout -k 20 420 python3 -u dev/tools/vj_ab.py block moe ab 0 2>&1 | tee "$R/readyall_block0.log"
s1=${PIPESTATUS[0]}
echo "STAGE1_RC $s1 $(date -u +%FT%TZ)"
grep -c "^AB_SHAPE" "$R/readyall_block0.log" | sed 's/^/STAGE1_SHAPES /'
if [ "$s1" != 0 ]; then
  echo "READYALL_BLOCK0_STUCK: no full block in 420 s; the arm has no scored verdict"
  echo "READYALL_RERUN_END $(date -u +%FT%TZ) stall=1"
  exit 0
fi

echo "STAGE2 run moe 5x24 $(date -u +%FT%TZ)"
timeout -k 30 1800 python3 -u dev/tools/vj_ab.py run moe --blocks 5 --reps 24 --out "$R/readyall_ab.json"
rc=$?
echo "AB_RC:readyall:$rc"
if [ -f "$R/readyall_ab.json" ]; then
  python3 dev/tools/abstat.py "$R/readyall_ab.json"
fi
echo "READYALL_RERUN_END $(date -u +%FT%TZ) rc=$rc"
exit "$rc"
