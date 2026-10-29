#!/bin/bash
# External-pack rewrite checks, CPU only. Run from the box copy root (/workspace/ext) or repo root with dev/research/tools.
T=${TOOL:-tools/rewrite_check_v2.py}; PY=${PY:-/workspace/ext/.venv/bin/python}
C="$PY $T --sim fp32 --bf16-inputs --json --trials 3 --tol 0.015"
run(){ name=$1; shift; echo "### $name"; $C "$@" 2>&1 | tail -n 6; echo "EXIT=${PIPESTATUS[0]}"; }
Y="--var y=4x4096 --var w=4096:normal:1:0.1"
run X1_g2_form_all --lhs 'silu(g*a)*(g*v)' --rhs 'g**2*a*sigmoid(g*a)*v' --var a=4x4096 --var v=4x4096 --var g=scalar:0.25:4
run X2_push_g_through_silu_wrong --lhs 'silu(g*a)*(g*v)' --rhs 'g**2*silu(a)*v' --var a=4x4096 --var v=4x4096 --var g=scalar:0.25:4
run X3_rmsnorm_negative_scale --lhs 'rmsnorm((-alpha)*y*w, 1e-8)' --rhs '-rmsnorm(y*w, 1e-8/alpha**2)' $Y --var alpha=scalar:0.25:4
run X4_fold_64_into_p --lhs 'p*rmsnorm(y*w, 1e-8)' --rhs '(64*p*rsqrt(sum((y*w)**2)+4096*1e-8))*(y*w)' $Y --var p=scalar:0.05:1
run X5_claude_decode_mu_vanishes --lhs 'rmsnorm(mu*f*w, 1e-8)' --rhs 'rmsnorm(f*w, 1e-8/mu**2)' --var f=4x1024 --var w=1024:normal:1:0.1 --var mu=scalar:0.5:8
run X6_gemini_6b_denominator_mean --lhs 'rmsnorm(y*w, 1e-8)' --rhs 'rmsnorm(y, 1e-8)*w*rsqrt(mean(w**2))' $Y
run X7_p6a_d_after_combine_2experts --lhs 'p*rmsnorm(y*w,1e-8)+q*rmsnorm(z*w,1e-8)' --rhs 'w*(p*rsqrt(mean((y*w)**2)+1e-8)*y+q*rsqrt(mean((z*w)**2)+1e-8)*z)' --var y=4x4096 --var z=4x4096 --var w=4096:normal:1:0.1 --var p=scalar:0.05:1 --var q=scalar:0.05:1
