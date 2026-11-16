#!/usr/bin/env bash
# Negative controls for v2f's stage 1 checks (port of serving/m0e_v2e_20261114/tools/negative_controls_v2e.sh). Each control
# MUST fail; exit 0 only if every one did. One line per control in <log dir>/NEGATIVE_SUMMARY.txt. Runs on the private
# copy and trees a finished tools/run_tests_v2f.sh left in its work dir; the count is derived from the controls that ran.
#   SGL_REPO=... LINT_BIN=... taskset -c 6,7,14,15 nice -n 19 ionice -c 3 \
#     bash serving/m0e_v2f_20261115/tools/negative_controls_v2f.sh <runner work dir> <empty scratch dir> <empty log dir>
# Kept from v2e, now on the v2f tree (34): N1, N2E, N3, N4, N7, N8, N9, N10, N11, N12E, MB1-MB4, MC1, MU4, MR1, MR2,
# MD1-MD3, NE1-NE10, N5E, N6 (NE7 now changes v2f's summary text, NE10 runs the M4 replay's v2f criterion, N6 v2f's runner).
# New for v2f (DECISION_fable.md of v2f, 3.8 T8 and the review focus; NF11 the S-set check on the v28 counts):
#   NF1 the decoder's K shuffle broken (two column fields swapped): T1 fails (local GPU)
#   NF2 the down global scale used for gate/up in _hot_group: T7 fails (local GPU)
#   NF3 the 2^-14 grid branch removed from the GEMM epilogue: T3 fails (local GPU)
#   NF4 pos_hot shifted by one row: T5 and T6 fail
#   NF5 the tiles' expert slot taken from the reversed hot index: T5 fails
#   NF6 the first group of hot experts skipped: T6 fails
#   NF7 decode once also on a layer without prmt scales: T6's v2e call log fails
#   NF8 the load-time decode-once check failing (DECODE_ONCE_BOUND = 0): the M4 replay's v2f criterion fails (local GPU)
#   NF9 the summary line's decode-once clause changed: T4b fails (release image)
#   NF10 four more pipeline stages in the gate/up GEMM (shared memory over an H200's 227 KB): T10 fails
#   NF11 the decode-once threshold doubled (64 x JOB_TOKENS): the S-set T6 at 12,288 and 16,384 tokens fails
set -uo pipefail
RW="$(cd "$1" && pwd)"; W="$2"; LOG="$3"
mkdir -p "$W" "$LOG"
[[ -z "$(ls -A "$W")" && -z "$(ls -A "$LOG")" ]] || { echo "want empty scratch and log dirs" >&2; exit 2; }
SRC="$(cd "$(dirname "$0")/../../.." && pwd)"
R="$RW/repo"; V="$R/serving/m0e_v2f_20261115"; VE="$R/serving/m0e_v2e_20261114"; VD="$R/serving/m0e_v2d_20261113"
RB="$R/serving/m0e_rebase_297e54fd_20261110"
TV="$RW/tree_v2f"; TR="$RW/tree_ref"; TE="$RW/tree_v2e"; TD="$RW/tree_v2d"; PY="$R/.venv-judge/bin/python"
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
# V2E: N12E v2d's companion port (the dispatch stand-in without the new helpers), V2F: on the v2f tree: exactly the two
# dispatch cases fail, on the missing _takes_large_call_node; the other 70 pass
mkdir -p "$W/n12e"
expect_fail N12E_v2d_companion_on_v2f '^COMPANION_CPU PASS expect=.*: 70 passed of 72' \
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
mutate ne7 python/sglang/srt/layers/moe/muse_spark_wgs/admission.py '"calls of %d tokens or more regroup routes by expert: %s; "' '"calls of %d tokens or more regroup by expert: %s; "'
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
expect_fail NE10_m4_with_failing_regroup_check '^REPLAY v2f prewarm_blas=True FAIL: 4/4 fast' \
  env -u CUDA_VISIBLE_DEVICES OKC_MEM=8G dev/gpurun "$PY" -I -B "$V/tests/replay_alloc_gpu.py" --tree "$W/ne10" \
  --out "$LOG/NE10_replay.json" --layers 4 --expect v2f --prewarm-blas
# V2F: NF1-NF10
DEC_PY=python/sglang/srt/layers/moe/muse_spark_wgs/decode.py
GEMM_PY=python/sglang/srt/layers/moe/muse_spark_wgs/gemm.py
hot() { env OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun "$PY" -I -B "$V/tests/hot_cpu.py" --tree "$1" --ref-tree "$TE" --out "$LOG/$2_hot.json"; }
dgg() { env -u CUDA_VISIBLE_DEVICES OKC_MEM=8G dev/gpurun "$PY" -I -B "$V/tests/decode_gemm_gpu.py" --tree "$1" --out "$LOG/$2_dg.json" --only "$3"; }
xc() { env OKC_NOLOCK=1 OKC_MEM=6G dev/gpurun "$PY" -I -B "$V/tests/xcompile_v2f.py" --tree "$1" --helper "$R/problems/prefill_layer/tests" --out "$LOG/$2_xc.json"; }
mutate nf1 "$DEC_PY" '    t, j, grp = c >> 6, (c >> 4) & 3, (c >> 2) & 3
' '    t, grp, j = c >> 6, (c >> 4) & 3, (c >> 2) & 3
'
expect_fail NF1_decoder_k_shuffle_broken '^FAIL T1 decode_experts' dgg "$W/nf1" NF1 T1
mutate nf2 "$RUN_PY" '        fast.w13_global_scale,
' '        fast.w2_global_scale,
'
expect_fail NF2_down_scale_for_gate_up '^FAIL T7 run_regrouped' dgg "$W/nf2" NF2 T7
mutate nf3 "$GEMM_PY" '        tl.abs(v) < 0.0078125, n * 0.00006103515625, v.to(tl.bfloat16).to(tl.float32)
' '        tl.abs(v) < 0.0, n * 0.00006103515625, v.to(tl.bfloat16).to(tl.float32)
'
expect_fail NF3_grid_branch_removed '^FAIL T3 down_gain' dgg "$W/nf3" NF3 T3
mutate nf4 "$RUN_PY" '    pos[entry] = (row + base).to(torch.int32)
' '    pos[entry] = (row + base + 1).to(torch.int32)
'
expect_fail NF4_shifted_pos_hot '^FAIL T5 plan_hot_rows|^FAIL T6 run_regrouped with hot experts' hot "$W/nf4" NF4
mutate nf5 "$RUN_PY" '    tile_slot = hot_index[tile_expert]
' '    tile_slot = hot_index.flip(0)[tile_expert]
'
expect_fail NF5_tile_slot_reversed '^FAIL T5 plan_hot_rows' hot "$W/nf5" NF5
mutate nf6 "$RUN_PY" '    for g0 in range(0, len(hp.experts), DECODE_GROUP):
' '    for g0 in range(DECODE_GROUP, len(hp.experts), DECODE_GROUP):
'
expect_fail NF6_first_group_skipped '^FAIL T6 run_regrouped with hot experts' hot "$W/nf6" NF6
mutate nf7 "$RUN_PY" '    if min_routes is None or DECODE_ONCE_FAILED or not fast.prmt:
' '    if min_routes is None or DECODE_ONCE_FAILED:
'
expect_fail NF7_decode_once_without_prmt '^FAIL T6 with no hot expert' hot "$W/nf7" NF7
mutate nf8 "$SEL_PY" 'DECODE_ONCE_BOUND = MIXED_BOUND
' 'DECODE_ONCE_BOUND = 0.0
'
expect_fail NF8_m4_with_failing_decode_once_check '^REPLAY v2f prewarm_blas=True FAIL: 4/4 fast' \
  env -u CUDA_VISIBLE_DEVICES OKC_MEM=8G dev/gpurun "$PY" -I -B "$V/tests/replay_alloc_gpu.py" --tree "$W/nf8" \
  --out "$LOG/NF8_replay.json" --layers 4 --expect v2f --prewarm-blas
mutate nf9 python/sglang/srt/layers/moe/muse_spark_wgs/admission.py '"experts with %d routes or more in such a call decode once to bf16: %s"' '"experts with %d routes or more decode once to bf16: %s"'
expect_fail NF9_summary_decode_clause_changed '^FAIL T4b admission.log_summary writes exactly' node_cpu "$W/nf9" NF9
mutate nf10 "$GEMM_PY" '    "num_stages": 4,
' '    "num_stages": 8,
'
expect_fail NF10_gate_up_smem_over_h200 '^FAIL T10 gemm gate/up' xc "$W/nf10" NF10
mutate nf11 "$RUN_PY" 'DECODE_ONCE_MIN_ROUTES = 32 * JOB_TOKENS
' 'DECODE_ONCE_MIN_ROUTES = 64 * JOB_TOKENS
'
expect_fail NF11_threshold_doubled '^FAIL T6 S-set S T = 12288|^FAIL T6 S-set S T = 16384' hot "$W/nf11" NF11
# N5E, N6
mutate n5e "$RUN_PY" 'REGROUP_JOBS_PER_EXPERT = 4
' 'REGROUP_JOBS_PER_EXPERT  =  4
'
expect_fail N5E_lint_misformatted_line '^ruff_format rc=1$|^LINT FAIL$' bash "$V/tools/lint_v2.sh" "$W/n5e" "$LOG/N5E_lint"
mkdir -p "$W/n6_work" "$LOG/N6_runner_logs"
expect_fail N6_runner_without_python 'STAGE1_SUITES FAIL' env PY=/nonexistent/python SGL_REPO="${SGL_REPO:-}" LINT_BIN="${LINT_BIN:-}" \
  bash "$SRC/serving/m0e_v2f_20261115/tools/run_tests_v2f.sh" "$W/n6_work" "$LOG/N6_runner_logs"
n_calls=$(grep -c '^expect_fail ' "$0")
if ((OK)) && [[ $CAUGHT == "$RAN" && $RAN == "$n_calls" ]]; then
  echo "NEGATIVE_CONTROLS ALL CAUGHT ($CAUGHT of $RAN run; $n_calls in this script)" | tee -a "$LOG/NEGATIVE_SUMMARY.txt"; exit 0
fi
echo "NEGATIVE_CONTROLS FAILED ($CAUGHT caught of $RAN run; $n_calls in this script)" | tee -a "$LOG/NEGATIVE_SUMMARY.txt"; exit 1
