#!/usr/bin/env bash
# One compute-sanitizer process per attention case (an aborted kernel cannot hide the next case).
# usage: bash problems/decode_layer/rebase/san_att_cases.sh <cand.py> <tool>
cand=$1; tool=${2:-synccheck}
while IFS= read -r c; do
  [[ -z "$c" ]] && continue
  out=$(compute-sanitizer --tool "$tool" --print-limit 5 --kernel-name regex=attn_kernel \
        python3 problems/decode_layer/rebase/san_vj.py "$cand" att "$c" 2>&1)
  summ=$(echo "$out" | grep -E "ERROR SUMMARY" | head -1)
  kinds=$(echo "$out" | grep -E "error detected" | sed 's/^=========//' | sort | uniq -c | tr '\n' ';')
  where=$(echo "$out" | grep -E "^=========     at " | sed 's/(<unnamed>::Params)//' | sort | uniq -c | head -2 | tr '\n' ';')
  echo "CASE [$c] $summ | $kinds | $where"
done <<'CASES'
batch 1, ctx 80000, layer sliding, page 1
batch 1, ctx 80000, layer full, page 1
batch 16, ctx 20000, layer sliding, page 1, spread agentic
batch 16, ctx 20000, layer full, page 1, spread agentic
batch 32, ctx 8000, layer sliding, page 1, spread agentic
batch 32, ctx 8000, layer full, page 1, spread agentic
batch 1, ctx 30000, layer sliding, q_len 8, page 1
batch 1, ctx 20000, layer full, q_len 8, page 1
batch 16, ctx 3000, layer sliding, q_len 8, page 1, spread agentic
batch 16, ctx 5000, layer full, q_len 8, page 1, spread agentic
batch 32, ctx 3000, layer sliding, q_len 8, page 1, spread agentic
batch 32, ctx 5000, layer full, q_len 8, page 1, spread agentic
batch 33, ctx 4000, layer full, page 1, spread mixed
batch 4, ctx 3000, layer sliding, page 64
batch 4, ctx 3000, layer full, q_len 8, page 64
batch 2, ctx 9000, layer full, q_len 8, page 1
CASES
echo SAN CASES DONE
