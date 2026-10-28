#!/bin/bash
# Prefill elect.sync vs hard1, after the helper moved out of the sm_90-only block.
# The first copy failed nvcc: NP_W0_ELECT was undefined on the host parse.
# Does not overwrite ab_hard1/elect_vs_hard1.json (that pair was hard1 vs hard1).
cd "$(dirname "$0")/../../../.."
date -u
echo "H1_ELECT_RERUN_START $(date -u +%FT%TZ)"
expect=6b35cb9b782eaa47ebb95681ee1d6aa9
got=$(md5sum dev/tools/vj_ab.py | awk '{print $1}')
echo "VJ_AB_MD5 $got"
if [ "$got" != "$expect" ]; then
  echo "VJ_AB_MD5_MISMATCH"
  exit 2
fi
python3 - << 'PY'
import hashlib
from pathlib import Path
p = Path("problems/prefill_layer/rebase/lab/h1elect/elect.py")
t = p.read_text()
h1 = hashlib.md5(Path("problems/prefill_layer/rebase/cand_vj_hard1.py").read_bytes()).hexdigest()
lab = hashlib.md5(p.read_bytes()).hexdigest()
if h1 != "56236d80a81850936abf15f13f369334":
    raise SystemExit(f"hard1 md5 {h1}")
if lab != "faa642e0d24818498ba3f20ca567a837":
    raise SystemExit(f"elect md5 {lab}")
define_at = t.find("#define NP_W0_ELECT()")
guard_at = t.find("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\nDEVI void mbar_expect_tx")
if define_at < 0 or guard_at < 0 or define_at > guard_at:
    raise SystemExit("define is not before the sm_90 block")
print("ELECT_MD5_OK", lab)
PY
ok=$?
if [ "$ok" != 0 ]; then
  exit 2
fi
mkdir -p problems/prefill_layer/rebase/ab_hard1/rerun
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/prefill_layer/rebase/cand_vj_hard1.py"
export AB_B_PATH="$PWD/problems/prefill_layer/rebase/lab/h1elect/elect.py"
export AB_AA_OLD="okc_prefill_moe_"
export AB_AA_NEW="okc_prefill_moeaa_"
echo "AB_A_PATH=$AB_A_PATH"
echo "AB_B_PATH=$AB_B_PATH"
python3 -u dev/tools/vj_ab.py run prefill --blocks 5 --reps 24 \
  --out problems/prefill_layer/rebase/ab_hard1/rerun/elect_vs_hard1.json
ab=$?
echo "AB_RC:h1_elect:$ab"
if [ -f problems/prefill_layer/rebase/ab_hard1/rerun/elect_vs_hard1.json ]; then
  python3 dev/tools/abstat.py problems/prefill_layer/rebase/ab_hard1/rerun/elect_vs_hard1.json
fi
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
echo "H1_ELECT_RERUN_END $(date -u +%FT%TZ)"
date -u
exit "$ab"
