#!/usr/bin/env bash
# Every offline proof of the v30 box job (v29 plus the fix of Sol's v29 B1, Q-S1 on the rule shapes only, on the v2f patch 8c6df265) in one command, in order (CPU only; no VM, no GPU, no network:
# SGL_REPO must already hold commit 297e54fd; the judge image f832b5c3 must already be pulled locally for image_dryrun).
#   SGL_REPO=<git repo with commit 297e54fd> bash serving/m0e_20261116_v30/tools/run_tests_v30.sh <empty work dir> <empty log dir>
# A suite passes only if its command exits 0 AND its log has its pass line. A fail-first control (ff_*) passes only if its
# command exits NONZERO AND its log has the refusal it must show. A suite that did not run, or stopped early, fails. Exit 0
# only if every suite and control passed; SUMMARY.txt in <log dir> has one line per suite, and the count must be complete.
# Python: .venv-judge (torch 2.14.1+cu130 git 5c488690, triton 3.8.0, the judge image's versions) for the torch suites,
# the system python3 for the stdlib ones (as v16). dev/gpurun memory caps without the GPU lock; CUDA hidden.
set -uo pipefail
WORK="$1"; LOG="$2"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"; P="serving/m0e_20261116_v30"; V16="serving/m0e_20261109_v16"; V17="serving/m0e_20261110_v17"; V18="serving/m0e_20261110_v18"; V19="serving/m0e_20261110_v19"; V20="serving/m0e_20261110_v20"; V21="serving/m0e_20261110_v21"; V22="serving/m0e_20261110_v22"; V23="serving/m0e_20261111_v23"; V24="serving/m0e_20261113_v24"; V25="serving/m0e_20261113_v25"; V26="serving/m0e_20261114_v26"; V27="serving/m0e_20261114_v27"; V28="serving/m0e_20261116_v28"; V29="serving/m0e_20261116_v29"; RB="serving/m0e_rebase_297e54fd_20261110"; HC="H1,H2,H3,H4,H5,H6,H7,H8,H9"
PY="${PY:-$REPO/.venv-judge/bin/python}"
RUFF="${RUFF:-/home/yannic/Documents/Repos/EmailMan/.venv/bin/ruff}"
PATCH_MD5=8c6df265b37694a37d33a1cb352248d0
BASE=297e54fd105e974cdf401e5b4d20253a22c16f90
cd "$REPO"
export CUDA_VISIBLE_DEVICES= OKC_SKIP_STALE_LOCK_CLEANUP=1
mkdir -p "$WORK" "$LOG"
[[ -z "$(ls -A "$WORK")" && -z "$(ls -A "$LOG")" ]] || { echo "want an empty work dir and an empty log dir" >&2; exit 2; }
: "${SGL_REPO:?set SGL_REPO to a git repo that has commit $BASE}"
: "${LINT_BIN:?set LINT_BIN to the bin dir of ruff 0.15.1, isort 7.0.0, codespell 2.4.1, clang-format 20.1.7 (the v2 packet runner)}"
date -u > "$LOG/started_utc.txt"
{ "$PY" -c 'import sys, torch, triton; print("venv-judge", sys.version.split()[0], torch.__version__, torch.version.git_version, triton.__version__)'
  python3 -c 'import sys; print("python3", sys.version.split()[0])'; "$RUFF" --version; docker --version; } > "$LOG/env.txt" 2>&1
md5sum "$P/patch.diff" > "$LOG/patch_md5_before.txt"
FAILED=0
N=0
memok() { local m; m=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "MemAvailable ${m} GiB before $1" >> "$LOG/memory.txt"
          (( m >= 10 )) || { echo "STOPPED: MemAvailable ${m} GiB < 10 before $1" | tee -a "$LOG/SUMMARY.txt"; exit 9; }; }
record() { N=$((N + 1)); echo "$1" | tee -a "$LOG/SUMMARY.txt"; }
marker() { python3 -I -c 'import re, sys; sys.exit(0 if re.search(sys.argv[1], open(sys.argv[2], errors="replace").read(), re.M) else 1)' "$1" "$2"; }
suite() {  # NAME PASS_REGEX CMD...: rc 0 and a line matching PASS_REGEX
  local name="$1" pass="$2" rc m
  shift 2
  "$@" > "$LOG/$name.log" 2>&1
  rc=$?
  if marker "$pass" "$LOG/$name.log"; then m=yes; else m=no; fi
  if [[ $rc == 0 && $m == yes ]]; then record "$name rc=$rc pass_line=$m PASS"; else record "$name rc=$rc pass_line=$m FAIL"; FAILED=1; fi
}
control() {  # NAME REFUSAL_REGEX CMD...: a fail-first control: rc nonzero and a line matching REFUSAL_REGEX
  local name="$1" pass="$2" rc m
  shift 2
  "$@" > "$LOG/$name.log" 2>&1
  rc=$?
  if marker "$pass" "$LOG/$name.log"; then m=yes; else m=no; fi
  if [[ $rc != 0 && $m == yes ]]; then record "$name rc=$rc refusal_line=$m PASS (refused, as required)"
  else record "$name rc=$rc refusal_line=$m FAIL (not refused as required)"; FAILED=1; fi
}
TREE="$WORK/tree"; mkdir "$TREE"; TREF="$WORK/tree_79ee7d9d"; mkdir "$TREF"   # v23: the reference tree
BASEPKG="$WORK/base297"; mkdir "$BASEPKG"
git -C "$SGL_REPO" archive "$BASE" python/sglang | tar -x -C "$BASEPKG" || { echo "cannot archive $BASE from $SGL_REPO" >&2; exit 2; }

# ---- stage 1 of the patch, as the rebase packet ran it (its pins), plus the tree md5s
suite patch_md5 "^$PATCH_MD5\$" bash -c "md5sum < '$P/patch.diff' | cut -c1-32"
suite check_patch_selftest '^selftest: PASS$' python3 -I serving/tools/check_patch.py --selftest
suite check_patch '^result +CLEAN$' python3 -I serving/tools/check_patch.py "$P/patch.diff"
suite make_tree '^TREE_MD5_OK 19$' bash -c "bash '$P/tests/make_tree.sh' '$TREE' '$P/patch.diff' && cd '$TREE' && md5sum -c --quiet '$REPO/$P/manifest/tree_m0e.md5' && echo TREE_MD5_OK \$(wc -l < '$REPO/$P/manifest/tree_m0e.md5')"
# v24: the v2c tree (the memory part's positive-control arm), from manifest/v2c_patch.diff, against manifest/tree_v2c.md5
TREE_V2C="$WORK/tree_v2c"; mkdir "$TREE_V2C"
suite make_tree_v2c '^TREE_MD5_OK 14$' bash -c "bash '$P/tests/make_tree.sh' '$TREE_V2C' '$P/manifest/v2c_patch.diff' '$REPO/$P/manifest/tree_v2c.md5' && cd '$TREE_V2C' && md5sum -c --quiet '$REPO/$P/manifest/tree_v2c.md5' && echo TREE_MD5_OK \$(wc -l < '$REPO/$P/manifest/tree_v2c.md5')"
# v23: the 79ee7d9d tree (the rebase packet's patch, the same 14 files), checked against that packet's tree md5s;
# prove_device_code.py --ref-tree compares the build and launch inputs of both trees
suite make_tree_ref '^TREE_MD5_OK 14$' bash -c "bash '$P/tests/make_tree.sh' '$TREF' '$REPO/$RB/patch.diff' '$REPO/$RB/evidence/tree_m0e.md5' && cd '$TREF' && md5sum -c --quiet '$REPO/$RB/evidence/tree_m0e.md5' && echo TREE_MD5_OK \$(wc -l < '$REPO/$RB/evidence/tree_m0e.md5')"
# v23 (Sol's v2 stage-1 review, N1): every file outside this packet that the proofs read, as manifest/proof_dependencies.md5 pins
suite proof_dependencies '^PROOF_DEPENDENCIES_OK [0-9]+$' bash -c "md5sum -c --quiet '$P/manifest/proof_dependencies.md5' && echo PROOF_DEPENDENCIES_OK \$(wc -l < '$P/manifest/proof_dependencies.md5')"
suite base_manifests '^BASE_MANIFESTS_OK 6062 6 6056$' bash -c "cd '$BASEPKG' && find python/sglang \\( -type f -o -type l \\) -print | LC_ALL=C sort | cmp - '$REPO/$P/manifest/297e54fd_files.txt' && find python/sglang -type l -printf '%p\t%l\n' | LC_ALL=C sort | cmp - '$REPO/$P/manifest/297e54fd_symlinks.tsv' && md5sum -c --quiet '$REPO/$P/manifest/base_297e54fd.md5' && echo BASE_MANIFESTS_OK \$(wc -l < '$REPO/$P/manifest/297e54fd_files.txt') \$(wc -l < '$REPO/$P/manifest/297e54fd_symlinks.tsv') \$(wc -l < '$REPO/$P/manifest/base_297e54fd.md5')"
memok fixtures_cpu
suite fixtures_cpu '^M0E_FIXTURES 117/117 OK' env OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun "$PY" -I -B "$P/tests/fixtures_cpu.py" --tree "$TREE"
memok dryrun_probe_cpu
suite dryrun_probe_cpu '^DRYRUN OK: path problems \[\], defects 10/10 caught, mixed True, selftest True$' env OKC_NOLOCK=1 OKC_MEM=12G dev/gpurun "$PY" -I -B "$P/tests/dryrun_probe_cpu.py" --tree "$TREE"
suite schema_vs_dryrun '^M0E_SCHEMA_VS_DRYRUN 8/8 OK$' python3 -I -B "$P/tests/schema_vs_dryrun.py"
suite prove_device_code '^ "verdict": "IDENTICAL",$' env OKC_NOLOCK=1 OKC_MEM=6G dev/gpurun "$PY" -I -B "$P/tests/prove_device_code.py" --tree "$TREE" --ref-tree "$TREF" --out "$LOG/device_code_proof.json"
# ---- v16's scorer, flow, operator and guard suites on v17's bytes
suite fixtures_scorer '^M0E_SCORER_FIXTURES 130/130 OK$' python3 -I -B "$P/tests/fixtures_scorer.py"
suite fixtures_stage2b '^M0E_STAGE2B_FIXTURES 119/119 OK$' python3 -I -B "$P/tests/fixtures_stage2b.py"
memok mutation_scorers
suite mutation_scorers '^MUTATION_TEST OK: s3: [0-9]+ mutations, [0-9]+ not PASS, [0-9]+ PASS whitelisted, 0 PASS not whitelisted, 0 crashes; s2: [0-9]+ mutations, [0-9]+ not PASS, [0-9]+ PASS whitelisted, 0 PASS not whitelisted, 0 crashes$' python3 -I -B "$P/tests/mutation_scorers.py" --jobs 6 --out "$LOG/mutation_scorers.json"
suite test_stage2b_arm '^M0E_STAGE2B_ARM_TESTS 14/14 OK$' python3 -I -B "$P/tests/test_stage2b_arm.py"
suite dryrun_flow '^M0E_FLOW_DRYRUN 38/38 OK$' python3 -I -B "$P/tests/dryrun_flow.py"
suite test_stop_plan '^M0E_STOP_PLAN_TESTS 29/29 OK$' python3 -I -B "$P/tests/test_stop_plan.py"
memok test_idle_guard
suite test_idle_guard '^M0E_IDLE_GUARD_TESTS 105/105 OK' python3 -I -B "$P/tests/test_idle_guard.py"
suite test_operator_paths '^M0E_OPERATOR_PATHS_TESTS 35/35 OK$' python3 -I -B "$P/tests/test_operator_paths.py"
# ---- v17's new section 2a and the real image
suite test_image_section '^M0E_IMAGE_SECTION_TESTS 17/17 OK$' python3 -I -B "$P/tests/test_image_section.py" --base-pkg "$BASEPKG/python/sglang"
suite test_helper_cleanup '^M0E_HELPER_CLEANUP_TESTS 26/26 OK; H8 launcher_verified=False launcher_marker=False late_listed=True watchdog_skipped=False; S1 launcher_verified=False launcher_marker=False late_listed=True watchdog_skipped=False; S3 launcher_verified=False launcher_marker=False late_listed=True watchdog_skipped=False; R5 launcher_verified=False launcher_marker=False late_listed=True watchdog_skipped=False; R6 watchdog_verified=False watchdog_marker=False late_listed_after_watchdog=True$' python3 -I -B "$P/tests/test_helper_cleanup.py"
memok image_dryrun
mkdir "$WORK/imgdry"
suite image_dryrun '^M0E_IMAGE_DRYRUN 6/6 OK$' python3 -I -B "$P/tests/image_dryrun.py" --out "$WORK/imgdry"
# v23: the v2 packet's own stage 1, from its own private copy (serving/m0e_v2f_20261115/tools/run_tests_v2f.sh: its suites,
# this PC's GPU through dev/gpurun: M4 on v2d and on v2c; its fixtures, compiled-input record, device proof) must pass 27 of 27
mkdir "$WORK/v2_stage1"
suite v2_stage1 '^STAGE1_SUITES PASS \(27 of 27\)$' env SGL_REPO="$SGL_REPO" LINT_BIN="$LINT_BIN" PY="$PY" bash "serving/m0e_v2f_20261115/tools/run_tests_v2f.sh" "$WORK/v2_stage1" "$LOG/v2_stage1"
suite qualify_offline_cli '^usage: qualify_offline.py ' python3 -I -B "$P/offline/qualify_offline.py" --help
# v24: the memory part (report only): its fetch plan, its report's fixtures and mutation test, the launcher's memory
# section under stubs, and the probe's three arms on this PC's GPU (sm_120: plumbing, not the fast path)
suite mem_plan_regenerates '^fetch_plan_mem.json matches the generator$' python3 -I -B "$P/tools/make_plan_mem.py" --check
suite fixtures_mem_report '^M0E_MEM_REPORT_FIXTURES [0-9]+/[0-9]+ OK$' python3 -I -B "$P/tests/fixtures_mem_report.py"
suite mutation_mem_report '^M0E_MEM_REPORT_MUTATION OK: [0-9]+ mutants, 0 false PASS, 0 crashes$' python3 -I -B "$P/tests/mutation_mem_report.py"
suite test_mem_section '^M0E_MEM_SECTION_TESTS [0-9]+/[0-9]+ OK$' python3 -I -B "$P/tests/test_mem_section.py"
memok mem_dryrun_local
suite mem_dryrun_local '^MEM_DRYRUN_LOCAL OK' env -u CUDA_VISIBLE_DEVICES OKC_MEM=6G dev/gpurun "$PY" -I -B "$P/tests/mem_dryrun_local.py" --base "$BASEPKG" --v2c-tree "$TREE_V2C" --v2d-tree "$TREE" --out "$WORK/memdry"
# ---- fail-first: the v16 pins are refused against the new patch, base and tools
control ff_stage2b_fixtures_on_v16_scorer '^FAIL P0 a complete clean run' env M0E_SCORER_PACKET="$V16" python3 -I -B "$P/tests/fixtures_stage2b.py"
control ff_scorer_fixtures_on_v16_scorer '^FAIL X17a v29: the v2f patch 8c6df265' env M0E_SCORER_PACKET="$V16" python3 -I -B "$P/tests/fixtures_scorer.py"
mkdir "$WORK/ff_tree16"
control ff_v16_patch_on_297e54fd '^patch touches other files than expected:$' bash "$P/tests/make_tree.sh" "$WORK/ff_tree16" "$REPO/$V16/patch.diff"
control ff_v16_tree_md5_on_v17_tree 'FAILED' bash -c "cd '$TREE' && md5sum -c --quiet '$REPO/$V16/manifest/tree_m0e.md5'"
control ff_v16_base_list_on_297e54fd '^BASE_LIST_DIFFERS$' bash -c "cd '$BASEPKG' && { find python/sglang \\( -type f -o -type l \\) -print | LC_ALL=C sort | cmp -s - '$REPO/$V16/manifest/a55ab7d5_files.txt' && echo BASE_LIST_SAME && exit 0; echo BASE_LIST_DIFFERS; exit 1; }"
# v18: Sol's v17 B1 / B2 cases reproduced; each must fail on v17 (and pass on v19, the suites above). v18's session control
# (its B5g) is gone with v18's separate helper names (v19's session.py is v17's again).
control ff_b1_helpers_on_v17 '^M0E_HELPER_CLEANUP_TESTS 1/9 OK failed=H1,H2,H3,H5,H6,H7,H8,H9; ' python3 -I -B "$P/tests/test_helper_cleanup.py" --packet "$REPO/$V17" --only "$HC"
control ff_b2_disk_on_v17 "^FAIL P1b disk floors: Sol's v17 B2 case" env M0E_PREFLIGHT_PACKET="$V17" python3 -I -B "$P/tests/test_operator_paths.py"
# v19: Sol's v18 B1 cases (H3 receipt with an unremovable helper, H5 TERM-ignoring helper + failing rm + the watchdog,
# H6 / H7 the gone launcher) and his B2 case (P1c, a real symlinked Docker root across devices); each must fail on v18
control ff_b1_on_v18 '^M0E_HELPER_CLEANUP_TESTS 2/9 OK failed=H1,H2,H3,H5,H6,H7,H8; ' python3 -I -B "$P/tests/test_helper_cleanup.py" --packet "$REPO/$V18" --only "$HC"
# v20: Sol's v19 B1 case (H8: create completion delayed 14 s past the 8-s client timeout, through a private RPC proxy)
# must give a verified receipt, the marker, a late container and a skipping watchdog on v19; H9 (no delay) passes there;
# H1 / H2 / H6 fail on v19 by v20's rule (a killed client's create is unresolved: no verified receipt)
control ff_b1_late_create_on_v19 '^M0E_HELPER_CLEANUP_TESTS 5/9 OK failed=H1,H2,H6,H8; H8 launcher_verified=True launcher_marker=True late_listed=True watchdog_skipped=True$' python3 -I -B "$P/tests/test_helper_cleanup.py" --packet "$REPO/$V19" --only "$HC"
# v21: the stage 2b (S1) and stage 3 (S3) container starts with create completion delayed past their clients' caps must
# give a verified receipt, the marker, a late container and a skipping watchdog on v20; their zero-delay controls pass
# v22: Sol's v21 record-loss and read-error cases (G1-G7 on the exact gate; R5 the launcher path, R6 the watchdog-only
# path with real Docker) must fail on v21; its controls G0, G8, N1, N2 pass there
control ff_b1_records_on_v21 '^M0E_HELPER_CLEANUP_TESTS 4/13 OK failed=G1,G2,G3,G4,G5,G6,G7,R5,R6; R5 launcher_verified=True launcher_marker=True late_listed=True watchdog_skipped=True; R6 watchdog_verified=True watchdog_marker=True late_listed_after_watchdog=True$' python3 -I -B "$P/tests/test_helper_cleanup.py" --packet "$REPO/$V21" --only G0,G1,G2,G3,G4,G5,G6,G7,G8,R5,R6,N1,N2
control ff_b1_stage_starts_on_v20 '^M0E_HELPER_CLEANUP_TESTS 2/4 OK failed=S1,S3; S1 launcher_verified=True launcher_marker=True late_listed=True watchdog_skipped=True; S3 launcher_verified=True launcher_marker=True late_listed=True watchdog_skipped=True$' python3 -I -B "$P/tests/test_helper_cleanup.py" --packet "$REPO/$V20" --only S1,S2,S3,S4
control ff_b2_symlink_on_v18 "^FAIL P1c disk floors, real devices: Sol's v18 B2 case" env M0E_PREFLIGHT_PACKET="$V18" python3 -I -B "$P/tests/test_operator_paths.py"
# v23: v22's pins refuse the v2 patch and v23's refuse 79ee7d9d: the scorers (their run-identity literals, X17a and P0;
# the same runs show X17c / L4b, 79ee7d9d refused by v23, accepted by v22) and the launcher's tree md5s
control ff_v22_scorer_refuses_v2 '^FAIL X17a v29: the v2f patch 8c6df265' env M0E_SCORER_PACKET="$V22" python3 -I -B "$P/tests/fixtures_scorer.py"
control ff_v22_stage2b_scorer_refuses_v2 '^FAIL P0 a complete clean run' env M0E_SCORER_PACKET="$V22" python3 -I -B "$P/tests/fixtures_stage2b.py"
control ff_v22_tree_md5_refuses_v2_tree 'FAILED' bash -c "cd '$TREE' && md5sum -c --quiet '$REPO/$V22/manifest/tree_m0e.md5'"
control ff_v23_tree_md5_refuses_79ee7d9d_tree 'FAILED' bash -c "cd '$TREF' && md5sum -c --quiet '$REPO/$P/manifest/tree_m0e.md5'"
# v24: v23's pins refuse the v2d patch and v24's refuse v2c: the scorers (X17a and P0; the same runs show X17d / L4c,
# v2c refused by v24, accepted by v23) and the launcher's tree md5s both ways
control ff_v23_scorer_refuses_v2d '^FAIL X17a v29: the v2f patch 8c6df265' env M0E_SCORER_PACKET="$V23" python3 -I -B "$P/tests/fixtures_scorer.py"
control ff_v23_stage2b_scorer_refuses_v2d '^FAIL P0 a complete clean run' env M0E_SCORER_PACKET="$V23" python3 -I -B "$P/tests/fixtures_stage2b.py"
control ff_v23_tree_md5_refuses_v2d_tree 'FAILED' bash -c "cd '$TREE' && md5sum -c --quiet '$REPO/$V23/manifest/tree_m0e.md5'"
control ff_v24_tree_md5_refuses_v2c_tree 'FAILED' bash -c "cd '$TREE_V2C' && md5sum -c --quiet '$REPO/$P/manifest/tree_m0e.md5'"
# v25 (Sol's v24 QA, B1): v24's memory report accepts inconsistent raw counters. On v24's report, Sol's three cases
# (M23 zeroed P2e reserved on a line-2b FAIL record, M24 free above the total on a line-2a FAIL record, M25 P1 zeroed
# in every arm) read PASS (each fixture fails), and the counter mutants find false PASSes; on v25's, neither (suites above)
control ff_v24_mem_report_sol_b1 '^SOL_B1_ON_V24 3/3 PASS, not INCOMPLETE$' bash -c "env M0E_MEM_REPORT_PATH='$REPO/$V24/box/mem_report.py' python3 -I -B '$P/tests/fixtures_mem_report.py' > '$WORK/ff_sol_b1.log' 2>&1; cat '$WORK/ff_sol_b1.log'; n=\$(grep -cE \"^FAIL M2[345] Sol's B1.*'status': 'PASS'\" '$WORK/ff_sol_b1.log'); [ \"\$n\" = 3 ] && { echo 'SOL_B1_ON_V24 3/3 PASS, not INCOMPLETE'; exit 1; }; echo \"SOL_B1_ON_V24 \$n/3\"; exit 0"
control ff_v24_mem_report_counter_mutants '^counter mutants [0-9]+ on 4 non-PASS baselines and the PASS records: false PASS [1-9][0-9]*, ' env M0E_MEM_REPORT_PATH="$REPO/$V24/box/mem_report.py" python3 -I -B "$P/tests/mutation_mem_report.py"
# v26: v25's pins refuse the v2e patch and v26's refuse v2d: the scorers (X17a and P0; the same runs show X17e / L4d,
# v2d refused by v26, accepted by v25) and the launcher's tree md5s both ways
control ff_v25_scorer_refuses_v2e '^FAIL X17a v29: the v2f patch 8c6df265' env M0E_SCORER_PACKET="$V25" python3 -I -B "$P/tests/fixtures_scorer.py"
control ff_v25_stage2b_scorer_refuses_v2e '^FAIL P0 a complete clean run' env M0E_SCORER_PACKET="$V25" python3 -I -B "$P/tests/fixtures_stage2b.py"
control ff_v25_tree_md5_refuses_v2e_tree 'FAILED' bash -c "cd '$TREE' && md5sum -c --quiet '$REPO/$V25/manifest/tree_m0e.md5'"
control ff_v26_tree_md5_refuses_v2d_tree 'FAILED' bash -c "mkdir '$WORK/tree_v2d' && bash '$P/tests/make_tree.sh' '$WORK/tree_v2d' '$REPO/serving/m0e_v2d_20261113/patch.diff' '$REPO/serving/m0e_v2d_20261113/evidence/tree_v2d.md5' && cd '$WORK/tree_v2d' && md5sum -c --quiet '$REPO/$P/manifest/tree_m0e.md5'"
# v27 (Sol's v26 QA, B4): on v26's sealed report Sol's four memory controls (SOLM1-SOLM4) read PASS (each fixture fails);
# on v27's, INCOMPLETE or INVALID (the suite fixtures_mem_report). v29: v27's control of v26's extension scorer
# (SOL1-SOL7) and v28's of v27's (SOLD4 / SOLD5) are dropped: those fixtures belong to the v28 record layout; their
# cases are V1-V12 of v29's fixtures, and their fail-first evidence is v27's and v28's sealed runs
control ff_v26_mem_report_sol_controls '^SOLM_ON_V26 4/4 PASS$' bash -c "env M0E_MEM_REPORT_PATH='$REPO/$V26/box/mem_report.py' python3 -I -B '$P/tests/fixtures_mem_report.py' > '$WORK/ff_solm_v26.log' 2>&1; cat '$WORK/ff_solm_v26.log'; n=\$(grep -cE '^FAIL SOLM[1-4] ' '$WORK/ff_solm_v26.log'); [ \"\$n\" = 4 ] && { echo 'SOLM_ON_V26 4/4 PASS'; exit 1; }; echo \"SOLM_ON_V26 \$n/4\"; exit 0"
# v29: v28's pins refuse the v2f patch and v29's refuse v2e: the scorers (X17a and P0; the same runs show X17f / L4e,
# v2e refused by v29, accepted by v28) and the launcher's tree md5s both ways
control ff_v28_scorer_refuses_v2f '^FAIL X17a v29: the v2f patch 8c6df265' env M0E_SCORER_PACKET="$V28" python3 -I -B "$P/tests/fixtures_scorer.py"
control ff_v28_stage2b_scorer_refuses_v2f '^FAIL P0 a complete clean run' env M0E_SCORER_PACKET="$V28" python3 -I -B "$P/tests/fixtures_stage2b.py"
control ff_v28_tree_md5_refuses_v2f_tree 'FAILED' bash -c "cd '$TREE' && md5sum -c --quiet '$REPO/$V28/manifest/tree_m0e.md5'"
control ff_v29_tree_md5_refuses_v2e_tree 'FAILED' bash -c "mkdir '$WORK/tree_v2e' && bash '$P/tests/make_tree.sh' '$WORK/tree_v2e' '$REPO/serving/m0e_v2e_20261114/patch.diff' '$REPO/serving/m0e_v2e_20261114/evidence/tree_v2e.md5' && cd '$WORK/tree_v2e' && md5sum -c --quiet '$REPO/$P/manifest/tree_m0e.md5'"
# v29 (Fable's stop-rule call, DECISION_fable_stoprule.md section 6, H4): on v28's sealed scorer v28's own H200 records read
# EXTENSION FAIL with exactly the 16 N3 ybuf_skip findings at 16,384 (the plant that changed nothing, judged NOT CAUGHT);
# v29's scorer reads those 16 cases NO EFFECT, INVALID (the suite fixtures_v2e_score, H5a)
control ff_v28_noop_plant '^V28_NOOP_PLANT 16/16 NOT CAUGHT$' bash -c "mkdir '$WORK/v28_run' && cp -a '$REPO/h200/results/m0e_20261116T090449Z/raw_results/50_v2e' '$WORK/v28_run/' && rm -f '$WORK/v28_run/50_v2e/v2e_report.json' '$WORK/v28_run/50_v2e/V2E.md' && python3 -I -B '$REPO/$V28/box/v2e_score.py' --results '$WORK/v28_run' > '$WORK/ff_noop.log' 2>&1; cat '$WORK/ff_noop.log'; python3 -I -c 'import json, sys; e = json.load(open(sys.argv[1]))[\"extension\"]; f = e[\"findings\"]; n = sum(\"16384\" in x and \"N3 ybuf_skip\" in x for x in f[\"FAIL\"]); ok = e[\"status\"] == \"FAIL\" and n == 16 == len(f[\"FAIL\"]) and not f[\"INVALID\"] and not f[\"INCOMPLETE\"]; print(\"V28_NOOP_PLANT %d/16 NOT CAUGHT\" % n if ok else \"V28_NOOP_PLANT not reproduced: %s %d\" % (e[\"status\"], n)); sys.exit(1 if ok else 0)' '$WORK/v28_run/50_v2e/v2e_report.json'"
# v30 (Sol's v29 light QA, B1): on v29's sealed scorer one U cell's H decoding at a report-only shape (RS1 at 4,096, RS2 at
# 12,288) reads SPEED STOP through Q-S1 (each fixture fails); on v30's, INVALID, and the rule-shape STOP stays (RS3, QS1c;
# the suite fixtures_v2e_score)
control ff_v29_report_shape_stop '^RS_ON_V29 2/2 SPEED STOP$' bash -c "env M0E_V2E_SCORE_PATH='$REPO/$V29/box/v2e_score.py' python3 -I -B '$P/tests/fixtures_v2e_score.py' > '$WORK/ff_rs_v29.log' 2>&1; cat '$WORK/ff_rs_v29.log'; n=\$(grep -cE \"^FAIL RS[12] .*'speed': 'STOP'\" '$WORK/ff_rs_v29.log'); m=\$(grep -c '^FAIL ' '$WORK/ff_rs_v29.log'); [ \"\$n\" = 2 ] && [ \"\$m\" = 2 ] && { echo 'RS_ON_V29 2/2 SPEED STOP'; exit 1; }; echo \"RS_ON_V29 \$n/2 (\$m failures)\"; exit 0"
# v26: the stage 3 extension (section 0.X): its plan, its scorer's fixtures and mutation test, the launcher's extension
# section under stubs, and the probe's stages in the judge image on this PC's GPU with the stand-in kernel (plumbing only)
suite ext_plan_regenerates '^fetch_plan_ext.json and items_ext.json match the generator$' python3 -I -B "$P/tools/make_plan_ext.py" --check
suite fixtures_v2e_score '^M0E_V2E_SCORE_FIXTURES [0-9]+/[0-9]+ OK$' python3 -I -B "$P/tests/fixtures_v2e_score.py"
suite mutation_v2e_score '^M0E_V2E_SCORE_MUTATION OK: [0-9]+ mutants, 0 false PASS, 0 false GO, 0 crashes$' python3 -I -B "$P/tests/mutation_v2e_score.py"
suite test_ext_section '^M0E_EXT_SECTION_TESTS [0-9]+/[0-9]+ OK$' python3 -I -B "$P/tests/test_ext_section.py"
memok v2e_dryrun_local
suite v2e_dryrun_local '^V2E_DRYRUN_LOCAL OK' env -u CUDA_VISIBLE_DEVICES OKC_MEM=8G dev/gpurun python3 -I -B "$P/tests/v2e_dryrun_local.py" --base "$BASEPKG" --tree "$TREE" --out "$WORK/v2edry"
control ff_proof_one_cuda_byte '^ "verdict": "DIFFERENT",$' bash -c "cp -a '$TREE' '$WORK/tree_cuda1' && printf ' ' >> '$WORK/tree_cuda1/python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_kernel.cuh' && env OKC_NOLOCK=1 OKC_MEM=6G dev/gpurun '$PY' -I -B '$P/tests/prove_device_code.py' --tree '$WORK/tree_cuda1' --ref-tree '$TREF' --out '$WORK/ff_proof.json'"
# ---- syntax and lint (as v16)
suite syntax '^SYNTAX_OK [0-9]+ sh [0-9]+ py$' bash -c "n=0; for f in \$(find '$P' -name '*.sh' ! -path '*/tests/out/*' | sort); do bash -n \"\$f\" || exit 1; n=\$((n+1)); done; m=\$(python3 -I -B -c 'import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]; print(len(sys.argv) - 1)' \$(find '$P' -name '*.py' ! -path '*/tests/out/*' | sort)) || exit 1; echo SYNTAX_OK \$n sh \$m py"
suite ruff '^All checks passed!$' bash -c "cd '$P' && '$RUFF' check --isolated --no-cache --select=F401,F821,F823,UP037 --exclude tests/out ."
md5sum "$P/patch.diff" > "$LOG/patch_md5_after.txt"
cmp -s "$LOG/patch_md5_before.txt" "$LOG/patch_md5_after.txt" || { record "patch_unchanged FAIL"; FAILED=1; }
want=71
(( N == want )) || { echo "only $N of $want suites recorded" | tee -a "$LOG/SUMMARY.txt"; FAILED=1; }
echo "pycache in the packet after the run: $(find "$P" -name __pycache__ -o -name '*.pyc' | wc -l)" >> "$LOG/SUMMARY.txt"
date -u > "$LOG/finished_utc.txt"
if ((FAILED)); then echo "V30_SUITES FAIL" | tee -a "$LOG/SUMMARY.txt"; exit 1; fi
echo "V30_SUITES PASS ($N of $want)" | tee -a "$LOG/SUMMARY.txt"
exit 0
