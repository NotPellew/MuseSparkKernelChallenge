#!/usr/bin/env bash
# Negative controls for v2g's stage 1 checks (port of serving/m0e_v2e_20261114/tools/negative_controls_v2e.sh). Each
# control MUST fail; exit 0 only if every one did. One line per control in <log dir>/NEGATIVE_SUMMARY.txt. Runs on the
# private copy and trees a finished tools/run_tests_v2g.sh left in its work dir; the count is derived from the controls.
#   SGL_REPO=... LINT_BIN=... taskset -c 6,7,14,15 nice -n 19 ionice -c 3 \
#     bash serving/m0e_v2g_20261116/tools/negative_controls_v2g.sh <runner work dir> <empty scratch dir> <empty log dir>
# Kept from v2e, now on the v2g tree (34): N1, N2E, N3, N4, N7, N8, N9, N10, N11, N12E, MB1-MB4, MC1, MU4, MR1, MR2,
#   MD1-MD3, NE1-NE10, N5E, N6 (N6 runs v2g's runner).
# New for v2g (DECISION_fable.md 3.4, "each needs negative controls that must fail"):
#   NG1 layernorm_sp.py: an off-by-one shard in shard_token_rows: T1 fails, and T5's helper bytes differ from main's
#   NG2 models/muse_spark.py: the unpool's reduce-scatter replaced by a local shard (no sum): T2 fails
#   NG3 the gate at T > 4096 instead of >=: T2's truth table fails
#   NG4 the gate also reads the rank: I1 (and I2) fail
#   NG5 the __init__ flag without `self.tp_size > 1`: T2's flag table fails
#   NG6 the pooler's gather without the trim to T: T2 fails at T = 4,100
#   NG7 one more change in a v2e file (a comment in runner.py): T5's 15-file identity fails
#   NG8 the reduce-scatter without the sum, under capture: T7's replays fail (release image, local GPU)
# New for v2g's T3 decision (DECISION_fable_t3.md 6):
#   NG9 _row_shard_gemm without the flag write: T3 fails (local GPU)
#   NG10 _row_shard_gemm without the restore: T3's default-flag assertion fails (local GPU)
#   NG11 the unpool branch calls bf16_gemm_dispatch directly: I9 fails
# New for v2g-r1 (REVIEW_sol.md F1):
#   NG12 the helper restores only the first policy field (047ddc3b's defect): T2's two-field check fails
#   NG13 the helper loosens the caller's split-K restriction while the GEMM runs: T2's two-field check fails
set -uo pipefail
RW="$(cd "$1" && pwd)"; W="$2"; LOG="$3"
mkdir -p "$W" "$LOG"
[[ -z "$(ls -A "$W")" && -z "$(ls -A "$LOG")" ]] || { echo "want empty scratch and log dirs" >&2; exit 2; }
SRC="$(cd "$(dirname "$0")/../../.." && pwd)"
R="$RW/repo"; V="$R/serving/m0e_v2g_20261116"; VE="$R/serving/m0e_v2e_20261114"; VD="$R/serving/m0e_v2d_20261113"
RB="$R/serving/m0e_rebase_297e54fd_20261110"
TV="$RW/tree_v2g"; TR="$RW/tree_ref"; TE="$RW/tree_v2e"; TD="$RW/tree_v2d"; PY="$R/.venv-judge/bin/python"
export CUDA_VISIBLE_DEVICES= OKC_SKIP_STALE_LOCK_CLEANUP=1
cd "$R"
OK=1
RAN=0
CAUGHT=0
expect_fail() {  # NAME "REGEX1|REGEX2..." CMD...: CMD must exit non-zero and its log must match every listed regex
  local name="$1" need="$2" rc seen=yes
  shift 2
  "$@" > "$LOG/$name.log" 2>&1
  rc=$?
  if [[ -n "$need" ]]; then
    IFS='|' read -ra pats <<< "$need"
    for p in "${pats[@]}"; do grep -qE -- "$p" "$LOG/$name.log" || { seen=no; echo "missing: $p" >> "$LOG/$name.missing"; }; done
  fi
  RAN=$((RAN + 1))
  if [[ $rc != 0 && $seen == yes ]]; then CAUGHT=$((CAUGHT + 1)); echo "$name rc=$rc required_text=$seen CAUGHT" | tee -a "$LOG/NEGATIVE_SUMMARY.txt"
  else echo "$name rc=$rc required_text=$seen NOT CAUGHT" | tee -a "$LOG/NEGATIVE_SUMMARY.txt"; OK=0; fi
}
mutate() {  # NAME FILE(relative to the tree) OLD NEW: copy the v2 tree to $W/NAME, replace OLD (must occur once) by NEW
  local name="$1" rel="$2"
  cp -a "$TV" "$W/$name" && python3 -I - "$W/$name/$rel" "$3" "$4" <<'EOF'
import sys
p, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
t = open(p).read()
assert t.count(old) == 1, f"{p}: {t.count(old)} occurrences"
open(p, "w").write(t.replace(old, new, 1))
EOF
}
more() {  # DIR FILE(relative) OLD NEW: one more replacement (must occur once) in an existing mutant tree
  python3 -I - "$1/$2" "$3" "$4" <<'EOF'
import sys
p, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
t = open(p).read()
assert t.count(old) == 1, f"{p}: {t.count(old)} occurrences"
open(p, "w").write(t.replace(old, new, 1))
EOF
}
proof() { env OKC_NOLOCK=1 OKC_MEM=6G dev/gpurun "$PY" -I -B "$V/tests/prove_device_code.py" --tree "$1" --ref-tree "$TR" --out "$LOG/$2_proof.json"; }
fixtures() { env OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun "$PY" -I -B "$V/tests/fixtures_cpu.py" --tree "$1" --patch "$2" --quick; }
ADM=python/sglang/srt/layers/moe/muse_spark_wgs/admission.py
PKG_PY=python/sglang/srt/layers/moe/muse_spark_wgs/packing.py
HOOK=python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py
# N1
cp -a "$TV" "$W/n1"
python3 -I - "$W/n1/python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_kernel.cuh" <<'EOF' > "$LOG/N1_mutation.txt"
import sys
p = sys.argv[1]; b = open(p, "rb").read()
head = b.index(b"// clang-format off\n") + len(b"// clang-format off\n")
i = b.index(b"__global__", head)
nb = b[:i + 3] + b"a" + b[i + 4:]
assert len(nb) == len(b) and sum(x != y for x, y in zip(b, nb)) == 1
open(p, "wb").write(nb)
print(f"changed byte {i + 3}: {b[i + 3:i + 4]!r} -> b'a' (compiled body, after the header line)")
EOF
expect_fail N1_one_cuda_byte '"verdict": "DIFFERENT"|"cuda_sha256_pinned": false' proof "$W/n1" N1
# N2E (V2E)
mutate n2e python/sglang/srt/layers/moe/muse_spark_wgs/runner.py "    if ids.data_ptr() & 15:  # the WGS routing loads topk_ids 16 B at a time" "    if ids.data_ptr() & 7:  # the WGS routing loads topk_ids 16 B at a time"
expect_fail N2E_one_chunk_loop_statement '"verdict": "DIFFERENT"|"runner_unchanged_but_the_regrouped_path": false|"cuda_sha256_pinned": true' proof "$W/n2e" N2E
# N3
mkdir -p "$W/n3"
git -C "$SRC/serving/sglang" archive a55ab7d5 python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py \
  python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py | tar -x -C "$W/n3"
(cd "$W/n3" && git apply --whitespace=error-all "$SRC/serving/m0e_final_20261108/patch.diff") > "$LOG/N3_apply.log" 2>&1
echo "b40bb0c6 apply rc=$? md5=$(md5sum < "$SRC/serving/m0e_final_20261108/patch.diff" | cut -c1-32)" >> "$LOG/N3_apply.log"
expect_fail N3_stale_two_build_tree '"verdict": "DIFFERENT"' proof "$W/n3" N3
# N4: the 79ee7d9d tree (a fresh copy: the fixtures edit csrc files of their tree temporarily)
cp -a "$TR" "$W/n4"
expect_fail N4_fixtures_on_79ee7d9d '^FAIL M1a \(V2D\)|^FAIL M2 \(V2D\)|^FAIL M3 \(V2D\)|^FAIL U1 \(V2B\)|^FAIL U4 \(V2B\)|^FAIL S1 \(V2B\)|^FAIL S4 \(V2B\)|^FAIL U8 \(V2B\)|^FAIL J13 \(V2C\)|^FAIL X1 \(V2C\)|^FAIL R1 \(V2C\)|^FAIL R2 \(V2\)|^FAIL K2 \(V2C\) with ROCm|^FAIL K3 \(V2\)|^FAIL J4b \(V2\)|^FAIL J4d \(V2\)' \
  fixtures "$W/n4" "$RB/patch.diff"
# N7: the v2 tree, the fail-first cases for Sol's four sites
mkdir -p "$W/n7" && SGL_REPO="$SGL_REPO" bash "$VD/tests/make_tree.sh" "$W/n7" "$R/serving/m0e_v2_20261111/patch.diff" > "$LOG/N7_make_tree.log" 2>&1
echo "v2 tree rc=$? patch md5=$(md5sum < "$R/serving/m0e_v2_20261111/patch.diff" | cut -c1-32)" >> "$LOG/N7_make_tree.log"
expect_fail N7_fixtures_on_v2 '^FAIL S1 \(V2B\)|^FAIL S2 \(V2B\)|^FAIL S3 \(V2B\)|^FAIL S4 \(V2B\)|^FAIL U4 \(V2B\)|^FAIL U4b \(V2B|^FAIL U8 \(V2B\)|^FAIL J13 \(V2C\)' \
  fixtures "$W/n7" "$R/serving/m0e_v2_20261111/patch.diff"
# N8: the v2b tree, the fail-first case for Sol's mixed-architecture reproduction
mkdir -p "$W/n8" && SGL_REPO="$SGL_REPO" bash "$VD/tests/make_tree.sh" "$W/n8" "$R/serving/m0e_v2b_20261111/patch.diff" > "$LOG/N8_make_tree.log" 2>&1
echo "v2b tree rc=$? patch md5=$(md5sum < "$R/serving/m0e_v2b_20261111/patch.diff" | cut -c1-32)" >> "$LOG/N8_make_tree.log"
expect_fail N8_fixtures_on_v2b '^FAIL X1 \(V2C\)|^FAIL K2 \(V2C\) with a non-SM90 GPU|^FAIL R1 \(V2C\)|^FAIL J13 \(V2C\)' \
  fixtures "$W/n8" "$R/serving/m0e_v2b_20261111/patch.diff"
# MB1-MB4, MU4, MR1-MR2
mutate mb1 "$ADM" '    reason = check_layer(layer, group_size=group_size)
    if reason is not None:
        raise selftest.AdmissionRejected(reason, kind="precondition")
' '    reason = check_layer(layer, group_size=group_size)
    if reason is not None:
        layer._derived_weight_cache_error = None
        raise selftest.AdmissionRejected(reason, kind="precondition")
'
expect_fail MB1_lift_on_check_layer_refusal '^FAIL S2 \(V2B\)|^FAIL S3 \(V2B\)' fixtures "$W/mb1" "$V/patch.diff"
mutate mb2 "$HOOK" '        if eligible:
            layer._derived_weight_cache_error = _FAST_MOE_UPDATE_ERROR
' ''
more "$W/mb2" "$HOOK" '                layer.fast_moe = fast_moe
' '                layer.fast_moe = fast_moe
                layer._derived_weight_cache_error = _FAST_MOE_UPDATE_ERROR
'
expect_fail MB2_outcome_marking '^FAIL U2 \(V2\)|^FAIL U4 \(V2B\)|^FAIL S2 \(V2B\)|^FAIL S3 \(V2B\)' fixtures "$W/mb2" "$V/patch.diff"
mutate mb3 "$HOOK" '        and n_global >= 2 * n_local
' ''
expect_fail MB3_policy_ignores_ep_size '^FAIL U1 \(V2B\)|^FAIL U4 \(V2B\)|^FAIL S1 \(V2B\)|^FAIL S4 \(V2B\)|^FAIL U8 \(V2B\)' fixtures "$W/mb3" "$V/patch.diff"
mutate mb4 "$HOOK" "                if not eligible:  # admission's preconditions imply eligibility; never serve it unmarked
                    raise RuntimeError(
                        \"[fast-moe] admission took a layer the update policy calls ineligible\"
                    )
" ''
expect_fail MB4_no_ineligible_guard '^FAIL U8 \(V2B\)' fixtures "$W/mb4" "$V/patch.diff"
mutate mc1 "$HOOK" '        envs.SGLANG_ENABLE_MUSE_SPARK_FAST_MOE.get()
        and group_size == _FAST_MOE_GROUP_SIZE
' '        _fast_moe_may_run()
        and group_size == _FAST_MOE_GROUP_SIZE
'
expect_fail MC1_policy_reads_the_device '^FAIL X1 \(V2C\)|^FAIL J13 \(V2C\)|^FAIL K2 \(V2C\) with a non-SM90 GPU' fixtures "$W/mc1" "$V/patch.diff"
mutate mu4 "$HOOK" '        reason = getattr(layer, "_derived_weight_cache_error", None)
        if reason is not None:
            raise RuntimeError(reason)
' '        if _fast_moe_may_run():
            raise RuntimeError(_FAST_MOE_UPDATE_ERROR)
'
expect_fail MU4_unconditional_restore_refusal '^FAIL U1 \(V2B\)|^FAIL K3 \(V2\)' fixtures "$W/mu4" "$V/patch.diff"
mutate mr1 "$HOOK" "        and torch.version.hip is None
" ""
expect_fail MR1_no_rocm_guard_hook '^FAIL R1 \(V2C\)|^FAIL K2 \(V2C\) with ROCm' fixtures "$W/mr1" "$V/patch.diff"
mutate mr2 "$ADM" '    if torch.version.hip is not None:
        return "needs CUDA: ROCm is not supported (gfx90a also reports compute capability 9.0)"
' ""
expect_fail MR2_no_rocm_guard_admission '^FAIL R2 \(V2\)' fixtures "$W/mr2" "$V/patch.diff"
# V2D: N11 one changed statement of packing.py outside the bank allocation (a string in verify_banks): the compiled input
# is unchanged, so only the proof's item 12 can see it
mutate n11 "$PKG_PY" 'bytes, want {per * _LOCAL_EXPERTS}' 'bytes; want {per * _LOCAL_EXPERTS}'
expect_fail N11_packing_outside_bank_allocation '"verdict": "DIFFERENT"|"packing_unchanged_but_the_bank_allocation": false|"cuda_sha256_pinned": true' proof "$W/n11" N11
# V2E: N12E v2d's companion port (the dispatch stand-in without the new helpers) on the v2e tree: exactly the two
# dispatch cases fail, on the missing _takes_large_call_node; the other 70 pass
mkdir -p "$W/n12e"
expect_fail N12E_v2d_companion_on_v2g '^COMPANION_CPU PASS expect=.*: 70 passed of 72' \
  bash -c "bash '$V/tools/companion_cpu.sh' '$TV' '$VD/tests/companion' '$W/n12e' '$LOG/N12E_companion' 'test_forward_takes_the_fast_path_only_for_an_admitted_layer[False],test_forward_takes_the_fast_path_only_for_an_admitted_layer[True]' \"object has no attribute '_takes_large_call_node'\" && exit 1"
# V2D: N9 the v2c tree (75f5bab8) with its own patch: the memory fix's fail-first cases M1a, M2, M3
cp -a "$RW/tree_v2c" "$W/n9"
expect_fail N9_fixtures_on_v2c '^FAIL M1a \(V2D\)|^FAIL M2 \(V2D\)|^FAIL M3 \(V2D\)' fixtures "$W/n9" "$R/serving/m0e_v2c_20261111/patch.diff"
# V2D: N10 the M4 replay's v2d criterion on the v2c tree (local GPU): v2c strands memory, so it must fail
expect_fail N10_m4_v2d_criterion_on_v2c '^REPLAY v2d prewarm_blas=True FAIL: 4/4 fast' \
  env -u CUDA_VISIBLE_DEVICES OKC_MEM=8G dev/gpurun "$PY" -I -B "$V/tests/replay_alloc_gpu.py" --tree "$RW/tree_v2c" \
  --out "$LOG/N10_replay.json" --layers 4 --expect v2d --prewarm-blas
# V2D: MD1 without the leading empty_cache in admission._prepare: M2 must fail
mutate md1 "$ADM" '    torch.cuda.empty_cache()
    runner.shared_state(layer.gate_up_proj.device)
' '    runner.shared_state(layer.gate_up_proj.device)
'
expect_fail MD1_no_leading_empty_cache '^FAIL M2 \(V2D\)' fixtures "$W/md1" "$V/patch.diff"
# V2D: MD2 without the trailing empty_cache after the checkpoint tensors are deleted: M3 must fail
mutate md2 "$HOOK" '                    del layer._parameters[native]
                # Return the freed checkpoint blocks and this layer'"'"'s temporaries to the device, so that no
                # later allocation is carved out of them (SGLang counts cached memory as weight memory).
                torch.cuda.empty_cache()
' '                    del layer._parameters[native]
'
expect_fail MD2_no_trailing_empty_cache '^FAIL M3 \(V2D\)' fixtures "$W/md2" "$V/patch.diff"
# V2D: MD3 pack-before-allocate restored (v2c's packing.py in the v2d tree): M1a must fail
cp -a "$TV" "$W/md3" && cp "$RW/tree_v2c/$PKG_PY" "$W/md3/$PKG_PY"
expect_fail MD3_pack_before_allocate '^FAIL M1a \(V2D\)' fixtures "$W/md3" "$V/patch.diff"
# V2E: NE1-NE10
RUN_PY=python/sglang/srt/layers/moe/muse_spark_wgs/runner.py
FIN_PY=python/sglang/srt/layers/moe/muse_spark_wgs/finalize.py
SEL_PY=python/sglang/srt/layers/moe/muse_spark_wgs/selftest.py
FP4_PY=python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py
SCHED_PY=python/sglang/srt/managers/scheduler.py
regroup() { env OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun "$PY" -I -B "$V/tests/regroup_cpu.py" --tree "$1" --ref-tree "$TD" --out "$LOG/$2_regroup.json"; }
node_cpu() {  # tools/node_image.sh cpu on a tree; its check lines (node_cpu.log) are echoed for the required text
  local rc
  mkdir -p "$W/$2_nodew" && bash "$V/tools/node_image.sh" "$1" "$W/$2_nodew" "$LOG/$2_node" cpu
  rc=$?
  cat "$LOG/$2_node/node_cpu.log" 2>/dev/null
  return $rc
}
mutate ne1 "$RUN_PY" '    pos[entry] = row.to(torch.int32)
' '    pos[entry] = (row + 1).to(torch.int32)
'
expect_fail NE1_shifted_pos '^FAIL T1 plan_routes invariants|^FAIL T2 run_regrouped' regroup "$W/ne1" NE1
mutate ne2 "$RUN_PY" '        copy_route_rows(y, ybuf, a, b)
' '        if a:
            copy_route_rows(y, ybuf, a, b)
'
expect_fail NE2_skipped_ybuf_copy '^FAIL T2 run_regrouped' regroup "$W/ne2" NE2
mutate ne3 "$RUN_PY" '        torch.arange(LOCAL_EXPERTS, device=dev), slot_rows, output_size=rows
' '        torch.arange(LOCAL_EXPERTS, device=dev).flip(0), slot_rows, output_size=rows
'
expect_fail NE3_slot_experts_reversed '^FAIL T1 plan_routes invariants|^FAIL T2 run_regrouped' regroup "$W/ne3" NE3
mutate ne4 "$FP4_PY" '            self._fast_moe_eligible
            and num_tokens' '            self._fast_moe_eligible
            and self.fast_moe is not None
            and num_tokens'
expect_fail NE4a_predicate_reads_fast_moe_ast '^FAIL T4a _takes_large_call_node reads only' regroup "$W/ne4" NE4a
expect_fail NE4b_predicate_reads_fast_moe_breaks '^FAIL T4b break counts equal|^NODE_IMAGE_CPU ' node_cpu "$W/ne4" NE4b
mutate ne5 "$RUN_PY" 'JOB_TOKENS = 64
' 'JOB_TOKENS = 32
'
expect_fail NE5_job_tokens_32 '^FAIL T6 couplings with csrc' regroup "$W/ne5" NE5
expect_fail NE6_finalize_slot_order_reversed '^FINALIZE_GPU [0-6]/7 OK .*\(mutant\)' \
  env -u CUDA_VISIBLE_DEVICES OKC_MEM=8G dev/gpurun "$PY" -I -B "$V/tests/finalize_gpu.py" --tree "$TV" --mutant --out "$LOG/NE6_finalize.json"
mutate ne7 python/sglang/srt/layers/moe/muse_spark_wgs/admission.py '"calls of %d tokens or more regroup routes by expert: %s"' '"calls of %d tokens or more regroup by expert: %s"'
expect_fail NE7_summary_text_changed '^FAIL T4b admission.log_summary writes exactly' node_cpu "$W/ne7" NE7
mutate ne8 "$SCHED_PY" '        log_startup_summary = getattr(model_runner.model, "log_startup_summary", None)
        if log_startup_summary is not None:  # an optional model hook
            log_startup_summary()
' ''
expect_fail NE8_no_scheduler_call '^FAIL T4b the scheduler calls' node_cpu "$W/ne8" NE8
mutate ne9 "$FP4_PY" '    _large_call_node = eager_on_graph(capture_stub=_large_call_capture_stub)(' '    _large_call_node = eager_on_graph()('
expect_fail NE9_node_without_capture_stub '^FAIL T4b breakable capture, admitted layer|^FAIL T4b breakable capture, fallen back layer' node_cpu "$W/ne9" NE9
mutate ne10 "$SEL_PY" 'REGROUP_BOUND = MIXED_BOUND
' 'REGROUP_BOUND = 0.0
'
expect_fail NE10_m4_with_failing_regroup_check '^REPLAY v2e prewarm_blas=True FAIL: 4/4 fast' \
  env -u CUDA_VISIBLE_DEVICES OKC_MEM=8G dev/gpurun "$PY" -I -B "$V/tests/replay_alloc_gpu.py" --tree "$W/ne10" \
  --out "$LOG/NE10_replay.json" --layers 4 --expect v2e --prewarm-blas
# V2G: NG1-NG8
LN_PY=python/sglang/srt/layers/layernorm_sp.py
MS_PY=python/sglang/srt/models/muse_spark.py
rows() { env OKC_NOLOCK=1 OKC_MEM=8G dev/gpurun "$PY" -I -B "$V/tests/rows_cpu.py" --tree "$1" --out "$LOG/$2_rows.json"; }
ident() { python3 -I -B "$V/tests/identity_cpu.py" --tree "$1" --v2e-tree "$TE" --base-ln "$TR/$LN_PY" \
  --main-ln "$V/evidence/main_48e35583_layernorm_sp.py" --v2e-md5 "$VE/evidence/tree_v2e.md5" --patch "$V/patch.diff" \
  --out "$LOG/$2_identity.json"; }
ftp() { mkdir -p "$W/$2_img" && bash "$V/tools/image_run.sh" "$1" "$W/$2_img" "$LOG/$2_t2" cpu forward_tp_image.py \
  && true; rc=$?; cat "$LOG/$2_t2/forward_tp_image.log"; return $rc; }
cap() { mkdir -p "$W/$2_img" && env -u CUDA_VISIBLE_DEVICES OKC_MEM=4G dev/gpurun bash "$V/tools/image_run.sh" "$1" "$W/$2_img" \
  "$LOG/$2_t7" gpu capture_image.py; rc=$?; cat "$LOG/$2_t7/capture_image.log"; return $rc; }
both() { rows "$@"; r1=$?; ident "$@"; r2=$?; return $((r1 | r2)); }
mutate ng1 "$LN_PY" '    return tensor.tensor_split(world_size, dim=0)[rank].contiguous()
' '    return tensor.tensor_split(world_size, dim=0)[(rank + 1) % world_size].contiguous()
'
expect_fail NG1_off_by_one_shard '^FAIL T1 W = 8|^FAIL T5 layers/layernorm_sp.py' both "$W/ng1" NG1
mutate ng2 "$MS_PY" '            output = layernorm_sp.reduce_scatter_token_rows(output)
' '            output = layernorm_sp.shard_token_rows(output)
'
expect_fail NG2_unpool_without_the_sum '^FAIL T2 T = 4096 EXTEND' ftp "$W/ng2" NG2
mutate ng3 "$MS_PY" '            and hidden_states.shape[0] >= _ROW_SHARD_MIN_TOKENS
' '            and hidden_states.shape[0] > _ROW_SHARD_MIN_TOKENS
'
expect_fail NG3_gate_strict '^FAIL T2 the gate.s truth table' ftp "$W/ng3" NG3
mutate ng4 "$MS_PY" '            and not torch.compiler.is_compiling()
        )
' '            and not torch.compiler.is_compiling()
            and get_parallel().tp_group.rank_in_group >= 0
        )
'
expect_fail NG4_gate_reads_the_rank '^FAIL I1 ' ident "$W/ng4" NG4
mutate ng5 "$MS_PY" '            and self.pre_expert_proj is not None
            and self.tp_size > 1
' '            and self.pre_expert_proj is not None
'
expect_fail NG5_flag_ignores_tp '^FAIL T2 the __init__ flag' ftp "$W/ng5" NG5
mutate ng6 "$MS_PY" '                total_rows=hidden_states.shape[0],
            )
' '            )
'
expect_fail NG6_pooler_gather_untrimmed '^FAIL T2 T = 4100 EXTEND' ftp "$W/ng6" NG6
mutate ng7 "$RUN_PY" 'LOCAL_EXPERTS = 32
' 'LOCAL_EXPERTS = 32  # v2g
'
expect_fail NG7_v2e_file_changed '^FAIL T5 the 15 files' ident "$W/ng7" NG7
mutate ng8 "$LN_PY" '        group.reduce_scatter_tensor(output, full_partial)
' '        output.copy_(full_partial.tensor_split(world_size, dim=0)[_group_size_rank(group)[1]])
'
expect_fail NG8_capture_reduce_scatter_without_sum '^FAIL T7 bucket 4096: 6 replays|^FAIL T7 bucket 8192: 6 replays' cap "$W/ng8" NG8
gshard() { mkdir -p "$W/$2_img" && env -u CUDA_VISIBLE_DEVICES OKC_MEM=4G dev/gpurun bash "$V/tools/image_run.sh" "$1" \
  "$W/$2_img" "$LOG/$2_t3" gpu gemm_shard_image.py; rc=$?; cat "$LOG/$2_t3/gemm_shard_image.log"; return $rc; }
mutate ng9 "$MS_PY" '    matmul.allow_bf16_reduced_precision_reduction = (False, allowed[1])
' '    pass
'
expect_fail NG9_helper_without_flag_write '^FAIL T3 pooler: _row_shard_gemm|^FAIL T3 unpooler: _row_shard_gemm' gshard "$W/ng9" NG9
mutate ng10 "$MS_PY" '        matmul.allow_bf16_reduced_precision_reduction = allowed
' '        pass
'
expect_fail NG10_helper_without_restore '^FAIL T3 pooler: _row_shard_gemm' gshard "$W/ng10" NG10
mutate ng11 "$MS_PY" '            output = _row_shard_gemm(output, self.post_expert_proj.weight)
' '            output = bf16_gemm_dispatch(output, self.post_expert_proj.weight, None)
'
expect_fail NG11_unpool_branch_plain_dispatch '^FAIL I9 ' ident "$W/ng11" NG11
mutate ng12 "$MS_PY" '        matmul.allow_bf16_reduced_precision_reduction = allowed
' '        matmul.allow_bf16_reduced_precision_reduction = allowed[0]
'
expect_fail NG12_restore_first_field_only '^FAIL T2 _row_shard_gemm keeps both policy fields' ftp "$W/ng12" NG12
mutate ng13 "$MS_PY" '    matmul.allow_bf16_reduced_precision_reduction = (False, allowed[1])
' '    matmul.allow_bf16_reduced_precision_reduction = (False, True)
'
expect_fail NG13_split_k_loosened '^FAIL T2 _row_shard_gemm keeps both policy fields' ftp "$W/ng13" NG13
# N5E, N6
mutate n5e "$RUN_PY" 'REGROUP_JOBS_PER_EXPERT = 4
' 'REGROUP_JOBS_PER_EXPERT  =  4
'
expect_fail N5E_lint_misformatted_line '^ruff_format rc=1$|^LINT FAIL$' bash "$V/tools/lint_v2.sh" "$W/n5e" "$LOG/N5E_lint"
mkdir -p "$W/n6_work" "$LOG/N6_runner_logs"
expect_fail N6_runner_without_python 'STAGE1_SUITES FAIL' env PY=/nonexistent/python SGL_REPO="${SGL_REPO:-}" LINT_BIN="${LINT_BIN:-}" \
  bash "$SRC/serving/m0e_v2g_20261116/tools/run_tests_v2g.sh" "$W/n6_work" "$LOG/N6_runner_logs"
n_calls=$(grep -c '^expect_fail ' "$0")
if ((OK)) && [[ $CAUGHT == "$RAN" && $RAN == "$n_calls" ]]; then
  echo "NEGATIVE_CONTROLS ALL CAUGHT ($CAUGHT of $RAN run; $n_calls in this script)" | tee -a "$LOG/NEGATIVE_SUMMARY.txt"; exit 0
fi
echo "NEGATIVE_CONTROLS FAILED ($CAUGHT caught of $RAN run; $n_calls in this script)" | tee -a "$LOG/NEGATIVE_SUMMARY.txt"; exit 1
