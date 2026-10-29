#!/bin/bash
# Round-2 CPU-only rewrite checks. Run from repo root.
C=".venv/bin/python dev/research/tools/rewrite_check_v2.py --sim fp32 --bf16-inputs --json --trials 3 --tol 0.015"
run(){ name=$1; shift; echo "### $name"; $C "$@" 2>&1 | tail -n 12; echo "EXIT=${PIPESTATUS[0]}"; }
Y="--var y=4x4096 --var w=4096:normal:1:0.1"
run R1_sonnet_fold_1over4096 --lhs 'rmsnorm(y*w, 1e-8)' --rhs '64*(y*w)*rsqrt(sum((y*w)**2)+4096*1e-8)' $Y
run R2_sonnet_lambda_inter --lhs 'rmsnorm(mm(i, W2)*w, 1e-8)' --rhs 'rmsnorm(mm(lam*i, W2)*w, 1e-8*lam**2)' --var i=4x1024 --var W2=1024x4096:normal:0:0.03 --var w=4096:normal:1:0.1 --var lam=scalar:0.25:4
run R3_gemini_1pw_into_U_w01 --lhs 'rmsnorm(y*w, 1e-8)' --rhs 'rmsnorm(y, 1e-8)*w*rsqrt(mean(w**2))' $Y
run R3b_gemini_1pw_into_U_w03 --lhs 'rmsnorm(y*w, 1e-8)' --rhs 'rmsnorm(y, 1e-8)*w*rsqrt(mean(w**2))' --var y=4x4096 --var w=4096:normal:1:0.3
run R4_gemini_p6_rf_fold --lhs 'mm(i, W2)*w' --rhs 'mm(i, W2*w)' --var i=4x1024 --var W2=1024x4096:normal:0:0.03 --var w=4096:normal:1:0.1
