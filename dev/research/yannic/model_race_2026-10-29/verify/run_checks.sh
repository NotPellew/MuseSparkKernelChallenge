#!/bin/bash
# CPU-only rewrite checks for the model race (2026-10-29). Run from repo root.
C=".venv/bin/python dev/research/tools/rewrite_check_v2.py --sim fp32 --bf16-inputs --json --trials 3 --tol 0.015"
run(){ name=$1; shift; echo "### $name"; $C "$@" 2>&1 | tail -n 25; echo "EXIT=$?"; }
A="--var a=4x4096 --var v=4x4096 --var g=scalar:0.001:0.05"
run P2_sonnet_zsigz --lhs 'silu(g*a)*(g*v)' --rhs 'g**2*a*v*sigmoid(g*a)' $A
run P2_deepseek_onegout --lhs 'silu(g*a)*(g*v)' --rhs 'g*silu(g*a)*v' $A
run P2_control_g2_out_of_silu --lhs 'silu(g*a)*(g*v)' --rhs 'g**2*silu(a)*v' $A
N="--var y=4x4096 --var w=4096:normal:1:0.1 --var G=scalar:1e-7:1e-4"
run P3_norm_G_pos --lhs 'rmsnorm(G*y*w, 1e-8)' --rhs 'rmsnorm(y*w, 1e-8/G**2)' $N
run P3_norm_G_neg --lhs 'rmsnorm(-G*y*w, 1e-8)' --rhs '-rmsnorm(y*w, 1e-8/G**2)' $N
run P3_drop_g2_keep_eps_smallG --lhs 'rmsnorm(G*y*w, 1e-8)' --rhs 'rmsnorm(y*w, 1e-8)' $N
run P4_cs_merge --lhs 'p*rmsnorm(y*w, 1e-8)' --rhs '(p*rsqrt(mean((y*w)**2)+1e-8))*(y*w)' --var y=4x4096 --var w=4096:normal:1:0.1 --var p=scalar:0.01:1
run P1_hoist_g_into_x --lhs 'mm(x, g*Q)' --rhs 'mm(g*x, Q)' --var x=4x4096 --var Q=4096x1024:e2m1 --var g=scalar:1e-4:1e-2
run P1_hoist_g_out --lhs 'mm(x, g*Q)' --rhs 'g*mm(x, Q)' --var x=4x4096 --var Q=4096x1024:e2m1 --var g=scalar:1e-4:1e-2
run P6_1pw_before_norm_vs_after_sum --lhs 'p1*rmsnorm(y1*w,1e-8)+p2*rmsnorm(y2*w,1e-8)' --rhs '(p1*rmsnorm(y1,1e-8)+p2*rmsnorm(y2,1e-8))*w' --var y1=4x4096 --var y2=4x4096 --var w=4096:normal:1:0.1 --var p1=scalar:0.1:1 --var p2=scalar:0.1:1
run P6_1pw_after_sum_correct_scale --lhs 'p1*rmsnorm(y1*w,1e-8)+p2*rmsnorm(y2*w,1e-8)' --rhs '(p1*rsqrt(mean((y1*w)**2)+1e-8)*y1+p2*rsqrt(mean((y2*w)**2)+1e-8)*y2)*w' --var y1=4x4096 --var y2=4x4096 --var w=4096:normal:1:0.1 --var p1=scalar:0.1:1 --var p2=scalar:0.1:1
E9V="--var f32_y1=4x4096:normal:0:30 --var f32_y2=4x4096:normal:0:0.5 --var U=4096x8192:normal:0:0.0156 --var c1=scalar:0.0005:0.05 --var c2=scalar:0.01:1"
run P7_E9_bf16_yhat --lhs 'mm(st(c1*f32_y1+c2*f32_y2), U)' --rhs 'c1*mm(st(f32_y1), U)+c2*mm(st(f32_y2), U)' $E9V
run P7_E9_today_vs_O7 --lhs 'mm(st(c1*f32_y1+c2*f32_y2), U)' --rhs 'mm(st(c1*st(f32_y1)+c2*st(f32_y2)), U)' $E9V
