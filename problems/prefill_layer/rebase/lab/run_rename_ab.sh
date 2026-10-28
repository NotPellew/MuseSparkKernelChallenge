#!/bin/bash
# A/B via vj_ab hunks, which passes the B path into the block.
# vj_ab.py run deletes AB_B_PATH, so a run-mode job compares the default B
# (prefill hard1). Do not use run for this.
# B1: base with only the load_inline prefix changed (okc_prefill_moer_).
# B2: hard2b, which is base plus the empty read-fence macro.
cd "$(dirname "$0")/../../../.."
date -u
echo "RENAME_HUNK_START $(date -u +%FT%TZ)"
python3 - << 'PY'
from pathlib import Path
a = Path("problems/prefill_layer/rebase/cand_vj_base.py").read_text()
b = Path("problems/prefill_layer/rebase/lab/rename/base_renamed.py").read_text()
old = 'name = "okc_prefill_moe_" + hashlib.sha1'
new = 'name = "okc_prefill_moer_" + hashlib.sha1'
assert a.count(old) == 1 and b.count(new) == 1 and a.replace(old, new, 1) == b
print("RENAME_ONLY_OK")
PY
md5sum problems/prefill_layer/rebase/cand_vj_base.py \
  problems/prefill_layer/rebase/lab/rename/base_renamed.py \
  problems/prefill_layer/rebase/cand_vj_hard2b.py
mkdir -p problems/prefill_layer/rebase/ab_hard2/rename_hunk
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
python3 -u dev/tools/vj_ab.py hunks prefill --blocks 5 --reps 24 \
  --outdir problems/prefill_layer/rebase/ab_hard2/rename_hunk \
  --hunk "rename=$PWD/problems/prefill_layer/rebase/lab/rename/base_renamed.py" \
  --hunk "hard2b=$PWD/problems/prefill_layer/rebase/cand_vj_hard2b.py"
ab=$?
echo "AB_RC:$ab"
echo "RENAME_HUNK_END $(date -u +%FT%TZ)"
date -u
exit "$ab"
