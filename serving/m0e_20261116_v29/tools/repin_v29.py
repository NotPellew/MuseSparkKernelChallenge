#!/usr/bin/env python3
"""The mechanical re-pin of the v28 box job (v2e eaeb7407) to the v2f patch (stdlib only), from the repo root:

  python3 -I -B serving/m0e_20261116_v29/tools/repin_v29.py [--write]

v29 = v28 (serving/m0e_20261116_v28, sealed f15b42ac / b81c8bd6 / f2d98b1b; its H200 run on 2026-11-16: Part B PASS, the
extension FAIL only on N3 ybuf_skip at 16,384, a harness plant with no effect, ANALYSIS_n3_ybuf_skip.md) with its patch
replaced by the v2f packet's (serving/m0e_v2f_20261115: v2e + decode once for hot experts, DECISION_fable.md of that
packet), plus the harness repairs of serving/m0e_v2e_20261114/DECISION_fable_stoprule.md section 6 (H1-H8) and v2f's
H200 rules (written by hand: the files tools/v28_to_v29.diff records). Every file this script writes is computed from
read-only inputs: v28's sealed files (its MD5SUMS_m0e must verify), the v2f packet's md5-listed files (its MD5SUMS) and
tools/prereg_v29_section0.md, so a later v2f byte change is re-pinned by running this again (--write), then the runner,
then tools/seal_v29.py, which checks every file below against expected() byte for byte.
Values read, never typed: the patch md5 (NEW), the tree md5s and their file set, the modified base files' 297e54fd md5s
(manifest/base_297e54fd.md5), the v2f stage-1 runner's suite count, the fixtures count of its stage-1 log, and the files
of v28's H200 run that the fail-first control ff_v28_noop_plant reads.
Without --write it prints what would change and exits 1 if anything differs from the files on disk.
"""
import hashlib
import re
import sys
from pathlib import Path

V29 = Path(__file__).resolve().parents[1]
REPO = V29.parents[1]
V28 = REPO / "serving/m0e_20261116_v28"
V2 = REPO / "serving/m0e_v2f_20261115"
V2E = "serving/m0e_v2e_20261114"
V2_TREE = "evidence/tree_v2f.md5"
V2_RUNNER = "tools/run_tests_v2f.sh"
V2_CI = "evidence/compiled_input_rebase_vs_v2f.json"
V28_RUN = "h200/results/m0e_20261116T090449Z/raw_results"   # v28's H200 run (the no-op plant's 16 cases)
OLD = "eaeb74070b41fcbaa84061d684799290"
P28, P29 = "m0e_20261116_v28", "m0e_20261116_v29"
RAW = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md", "box/realprobe_297e54fd.py", "PR_DESCRIPTION.md", "DESIGN_m0e_selftest.md"}


def md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def sums_of(pkt: Path, name: str) -> dict:
    return {f.removeprefix("./"): h for h, f in (ln.split("  ", 1) for ln in (pkt / name).read_text().splitlines() if "  " in ln)}


def pkt_file(rel: str) -> bytes:
    """A file of the v2f packet, matched against its MD5SUMS (its builder's seal)."""
    b = (V2 / rel).read_bytes()
    if sums_of(V2, "MD5SUMS").get(rel) != md5(b):
        raise SystemExit(f"REPIN REFUSED: {V2.name}/{rel} is not the md5 its MD5SUMS lists")
    return b


def v28_text(rel: str) -> str:
    b = (V28 / rel).read_bytes()
    if sums_of(V28, "MD5SUMS_m0e").get(rel) != md5(b):
        raise SystemExit(f"REPIN REFUSED: v28's {rel} is not its sealed bytes")
    t = b.decode()
    return t if rel in RAW else t.replace(P28, P29)


def sub1(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"REPIN REFUSED: {what}: the anchor occurs {text.count(old)} times, not once: {old[:80]!r}")
    return text.replace(old, new)


def v2_counts() -> tuple:
    """(fixtures count from the v2f packet's stage-1 log, its runner's suite count, that log's path)"""
    runner = pkt_file(V2_RUNNER).decode()
    m = re.findall(r'^echo "STAGE1_SUITES PASS \((\d+) of (\d+)\)"', runner, re.M)
    if len(m) != 1 or m[0][0] != m[0][1]:
        raise SystemExit("REPIN REFUSED: the v2f stage-1 runner has no single 'STAGE1_SUITES PASS (n of n)' line")
    rel = "evidence/stage1/suites/fixtures_cpu.log"
    if rel not in sums_of(V2, "MD5SUMS"):
        raise SystemExit(f"REPIN REFUSED: the v2f packet does not list {rel}")
    mm = re.search(r"^M0E_FIXTURES (\d+)/\1 OK", pkt_file(rel).decode(), re.M)
    if not mm:
        raise SystemExit("REPIN REFUSED: the v2f stage-1 fixtures_cpu.log has no complete M0E_FIXTURES n/n OK line")
    summary = pkt_file("evidence/stage1/suites/SUMMARY.txt").decode()
    if f"STAGE1_SUITES PASS ({m[0][0]} of {m[0][0]})" not in summary:
        raise SystemExit("REPIN REFUSED: the v2f stage-1 SUMMARY.txt does not record its runner's PASS line")
    return int(mm.group(1)), int(m[0][0]), rel


def tree_lists() -> tuple:
    tree = pkt_file(V2_TREE).decode()
    paths = [ln.split("  ", 1)[1] for ln in tree.splitlines()]
    old = [ln.split("  ", 1)[1] for ln in v28_text("manifest/tree_m0e.md5").splitlines()]
    base = {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in v28_text("manifest/base_297e54fd.md5").splitlines()}
    if not set(old) <= set(paths):
        raise SystemExit("REPIN REFUSED: the v2f tree md5s drop a file v28's list has")
    modified = [p for p in paths if p in base]
    added = [p for p in paths if p not in base]
    return tree, paths, modified, added, base


def v28_run_files() -> list:
    """Every file of v28's run that ff_v28_noop_plant hands to v28's sealed scorer (50_v2e/ minus the scorer's own outputs)."""
    d = REPO / V28_RUN / "50_v2e"
    out = sorted(str(p.relative_to(REPO)) for p in d.rglob("*") if p.is_file() and p.name not in ("v2e_report.json", "V2E.md"))
    if not out:
        raise SystemExit(f"REPIN REFUSED: no records under {V28_RUN}/50_v2e")
    return out


def expected() -> dict:
    patch = pkt_file("patch.diff")
    new = md5(patch)
    n_fix, n_v2, fix_log = v2_counts()
    tree, paths, modified, added, base = tree_lists()
    out = {"patch.diff": patch, "manifest/tree_m0e.md5": tree.encode()}

    t = v28_text("box/m0e_score.py")
    t = sub1(t, f'EXPECTED_PATCH_MD5 = "{OLD}"  # v26: the v2e patch (v2d + the large-call path; host-side only, CUDA text unchanged)',
             f'EXPECTED_PATCH_MD5 = "{new}"  # v29: the v2f patch (v2e + decode once for hot experts; host-side and Triton, CUDA text '
             'unchanged)', "m0e_score.py")
    out["box/m0e_score.py"] = t.encode()
    t = v28_text("box/stage2b_score.py")
    t = sub1(t, f'PATCH_MD5 = "{OLD}"   # v26: the v2e patch (v2d + the large-call path; host-side only)',
             f'PATCH_MD5 = "{new}"   # v29: the v2f patch (v2e + decode once for hot experts)', "stage2b_score.py")
    old_bm = t[t.index("BASE_MODIFIED = {"):t.index("\n", t.index('"srt/models/muse_spark.py": ', t.index("BASE_MODIFIED = {"))) + 1]
    entries = [f'"{p.removeprefix("python/sglang/")}": "{base[p]}"' for p in modified]
    new_bm = ("BASE_MODIFIED = {  # v29: 297e54fd's md5s of the base files the patch modifies (manifest/tree_m0e.md5's paths present in\n"
              f"                 # manifest/base_297e54fd.md5; tools/repin_v29.py), v2f's {len(modified)}\n"
              + "".join(f"                 {e},\n" for e in entries[:-1]) + f"                 {entries[-1]}}}\n")
    t = t.replace(old_bm, new_bm)
    t = sub1(t, "          overlay for the patched arm, never the other; the 17 patched files have tree_m0e.md5's bytes in the overlay; in\n"
                "          the image the 5 modified ones have 297e54fd's bytes (v26; v16: a55ab7d5's) and the 12 new ones are absent;",
             f"          overlay for the patched arm, never the other; the {len(paths)} patched files have tree_m0e.md5's bytes in the overlay; in\n"
             f"          the image the {len(modified)} modified ones have 297e54fd's bytes (v29; v16: a55ab7d5's) and the {len(added)} new ones are absent;",
             "stage2b_score.py docstring")
    out["box/stage2b_score.py"] = t.encode()

    t = v28_text("tests/fixtures_scorer.py")
    t = sub1(t, f'    case("X17a v26: the v2e patch eaeb7407 as the run identity (literal)", "PASS", patch_md5="{OLD}")\n',
             f'    case("X17a v29: the v2f patch {new[:8]} as the run identity (literal)", "PASS", patch_md5="{new}")\n'
             f'    case("X17f v29: the v28 job\'s patch eaeb7407 (v2e; its scored run passed, not this job\'s) as the run identity", '
             f'"INVALID", patch_md5="{OLD}")\n',
             "fixtures_scorer.py X17a / X17f")
    out["tests/fixtures_scorer.py"] = t.encode()
    t = v28_text("tests/fixtures_stage2b.py")
    t = sub1(t, f'"patch_md5": "{OLD}", "compare_errors"', f'"patch_md5": "{new}", "compare_errors"', "fixtures_stage2b.py P0")
    old_b3 = t[t.index("BASE3 = {"):t.index("\n", t.index('         "srt/models/muse_spark.py": ', t.index("BASE3 = {"))) + 1]
    t = t.replace(old_b3, "BASE3 = {  # v29: 297e54fd's md5s of every base file the patch modifies (manifest/base_297e54fd.md5; tools/repin_v29.py)\n"
                  + "".join(f"         {e},\n" for e in entries[:-1]) + f"         {entries[-1]}}}\n")
    anchor = '    run_case("L4d v26: the overlay built from the v25 job\'s patch 11cb23e8 (v2d)", "STAGE 2 FAIL",\n'
    t = sub1(t, anchor, f'''    run_case("L4e v29: the overlay built from the v28 job's patch eaeb7407 (v2e)", "STAGE 2 FAIL",
             lambda w, d: w["overlay"].update(patch_md5="{OLD}"), need="overlay built from patch")
''' + anchor, "fixtures_stage2b.py L4e")
    out["tests/fixtures_stage2b.py"] = t.encode()
    t = v28_text("tests/image_dryrun.py")
    t = sub1(t, f'rec.get("patch_md5") == "{OLD}"', f'rec.get("patch_md5") == "{new}"', "image_dryrun.py")
    out["tests/image_dryrun.py"] = t.encode()

    note = (f"# v29: the v2f packet's file (serving/{V2.name}/{{rel}}, md5 {{m}}); v29 changes {{what}}; its ../tests/README.md\n"
            "# is that packet's.\n")
    for rel, what in (("tests/fixtures_cpu.py", "only its usage path"),
                      ("tests/prove_device_code.py", "its usage path and reads item 10's record from that packet (V2PKT), not from this one")):
        src = pkt_file(rel)
        t = src.decode()
        t = sub1(t, "#!/usr/bin/env python3\n", "#!/usr/bin/env python3\n" + note.format(rel=rel, m=md5(src), what=what), f"{rel} note")
        t = re.sub(r"serving/m0e_v2[a-z]_\d{8}/" + re.escape(rel) + " --tree", f"serving/{P29}/{rel} --tree", t, count=1)
        if f"serving/{P29}/{rel} --tree" not in t:
            raise SystemExit(f"REPIN REFUSED: {rel}: no usage line to re-path")
        if rel.endswith("prove_device_code.py"):
            ci = re.search(r"^V2_CI = .*\n", t, re.M)
            if not ci:
                raise SystemExit("REPIN REFUSED: prove_device_code.py has no V2_CI line")
            t = sub1(t, ci.group(0), ci.group(0) + f'V2PKT = REPO / "serving/{V2.name}"  # v29: the packet that holds item 10\'s record and its MD5SUMS\n',
                     "prove_device_code.py V2PKT")
            t = sub1(t, '    sums_v2 = md5sums(M0E / "MD5SUMS")\n    cv_b = (M0E / V2_CI).read_bytes()\n',
                     '    sums_v2 = md5sums(V2PKT / "MD5SUMS")\n    cv_b = (V2PKT / V2_CI).read_bytes()\n', "prove_device_code.py item 10")
        out[rel] = t.encode()

    out["tools/run_tests_v29.sh"] = runner(new, n_fix, n_v2, len(paths)).encode()
    deps = proof_deps(fix_log)
    out["manifest/proof_dependencies.md5"] = "".join(f"{md5((REPO / f).read_bytes())}  {f}\n" for f in deps).encode()
    sec0 = (V29 / "tools/prereg_v29_section0.md").read_text()
    for k, v in (("{{NEW}}", new), ("{{NEW8}}", new[:8]), ("{{SIZE}}", f"{len(patch):,}"), ("{{NFIX}}", str(n_fix)), ("{{V2N}}", str(n_v2)),
                 ("{{NFILES}}", str(len(paths))), ("{{NMOD}}", str(len(modified))), ("{{NADD}}", str(len(added))),
                 ("{{V2SUMS}}", md5((V2 / "MD5SUMS").read_bytes()))):
        sec0 = sec0.replace(k, v)
    if "{{" in sec0:
        raise SystemExit("REPIN REFUSED: an unknown placeholder is left in tools/prereg_v29_section0.md")
    out["PREREG_m0e.md"] = (sec0 + "\n---\n\n## v28's pre-registration (kept as written; section 0 above supersedes it where they differ)\n\n"
                            + v28_text("PREREG_m0e.md")).encode()
    return out


def proof_deps(fix_log) -> list:
    """v28's list with the v2e packet's own records replaced by the v2f packet's (its MD5SUMS, patch, tree md5s,
    compiled-input record, stage-1 runner and tools, the fixtures' inputs); v2e's patch, tree md5s and MD5SUMS stay (v2f's
    stage 1 builds a v2e tree); plus the cross-compile helper v2f's stage 1 reads, and v28's run records that
    ff_v28_noop_plant reads."""
    old = [ln.split("  ", 1)[1] for ln in v28_text("manifest/proof_dependencies.md5").splitlines()]
    keep = [f for f in old if not f.startswith(f"{V2E}/") or f in (f"{V2E}/patch.diff", f"{V2E}/evidence/tree_v2e.md5", f"{V2E}/MD5SUMS")]
    v2 = ["MD5SUMS", "patch.diff", V2_TREE, V2_CI, "tests/fixtures_cpu.py", "tests/prove_device_code.py", V2_RUNNER,
          "tools/negative_controls_v2f.sh", "tools/prove_compiled_input.py", "tools/companion_cpu.sh", "tests/replay_alloc_gpu.py",
          "tests/regroup_cpu.py", "tests/finalize_gpu.py", "tests/standin_wgs.py", "tests/node_image.py", "tests/decode_gemm_gpu.py",
          "tests/hot_cpu.py", "tests/sset.py", "tests/sset_counts_v28.json", "tests/xcompile_v2f.py", "evidence/stage1/suites/SUMMARY.txt"]
    listed = sums_of(V2, "MD5SUMS")
    missing = [f for f in v2 if f != "MD5SUMS" and f not in listed]
    if missing:
        raise SystemExit(f"REPIN REFUSED: the v2f packet's MD5SUMS does not list {missing}")
    helper = ["problems/prefill_layer/tests/xcompile.py"]   # v2f's stage 1 copies it (tests/xcompile_v2f.py T10 checks its md5)
    return keep + [f"serving/{V2.name}/{f}" for f in v2 + [fix_log]] + helper + v28_run_files()


V28_CONTROLS = r'''# v29: v28's pins refuse the v2f patch and v29's refuse v2e: the scorers (X17a and P0; the same runs show X17f / L4e,
# v2e refused by v29, accepted by v28) and the launcher's tree md5s both ways
control ff_v28_scorer_refuses_v2f '^FAIL X17a v29: the v2f patch __NEW8__' env M0E_SCORER_PACKET="$V28" python3 -I -B "$P/tests/fixtures_scorer.py"
control ff_v28_stage2b_scorer_refuses_v2f '^FAIL P0 a complete clean run' env M0E_SCORER_PACKET="$V28" python3 -I -B "$P/tests/fixtures_stage2b.py"
control ff_v28_tree_md5_refuses_v2f_tree 'FAILED' bash -c "cd '$TREE' && md5sum -c --quiet '$REPO/$V28/manifest/tree_m0e.md5'"
control ff_v29_tree_md5_refuses_v2e_tree 'FAILED' bash -c "mkdir '$WORK/tree_v2e' && bash '$P/tests/make_tree.sh' '$WORK/tree_v2e' '$REPO/serving/m0e_v2e_20261114/patch.diff' '$REPO/serving/m0e_v2e_20261114/evidence/tree_v2e.md5' && cd '$WORK/tree_v2e' && md5sum -c --quiet '$REPO/$P/manifest/tree_m0e.md5'"
# v29 (Fable's stop-rule call, DECISION_fable_stoprule.md section 6, H4): on v28's sealed scorer v28's own H200 records read
# EXTENSION FAIL with exactly the 16 N3 ybuf_skip findings at 16,384 (the plant that changed nothing, judged NOT CAUGHT);
# v29's scorer reads those 16 cases NO EFFECT, INVALID (the suite fixtures_v2e_score, H5a)
control ff_v28_noop_plant '^V28_NOOP_PLANT 16/16 NOT CAUGHT$' bash -c "mkdir '$WORK/v28_run' && cp -a '$REPO/__V28RUN__/50_v2e' '$WORK/v28_run/' && rm -f '$WORK/v28_run/50_v2e/v2e_report.json' '$WORK/v28_run/50_v2e/V2E.md' && python3 -I -B '$REPO/$V28/box/v2e_score.py' --results '$WORK/v28_run' > '$WORK/ff_noop.log' 2>&1; cat '$WORK/ff_noop.log'; python3 -I -c 'import json, sys; e = json.load(open(sys.argv[1]))[\"extension\"]; f = e[\"findings\"]; n = sum(\"16384\" in x and \"N3 ybuf_skip\" in x for x in f[\"FAIL\"]); ok = e[\"status\"] == \"FAIL\" and n == 16 == len(f[\"FAIL\"]) and not f[\"INVALID\"] and not f[\"INCOMPLETE\"]; print(\"V28_NOOP_PLANT %d/16 NOT CAUGHT\" % n if ok else \"V28_NOOP_PLANT not reproduced: %s %d\" % (e[\"status\"], n)); sys.exit(1 if ok else 0)' '$WORK/v28_run/50_v2e/v2e_report.json'"
'''


def runner(new: str, n_fix: int, n_v2: int, n_files: int) -> str:
    """v28's runner, re-pinned: the patch md5, v2f's fixtures and suite counts, the tree size, the scorer fixtures' new
    literals (one case more each), v2f's own stage 1, fail-first controls that v28's pins refuse v2f and v29's refuse v2e,
    the no-op plant control; v27 / v28's controls on v26 / v27's extension scorers are dropped (their fixtures, SOL1-SOL7
    and SOLD1-SOLD7, belong to the v28 record layout; their cases are V1-V12 of v29's fixtures, and their fail-first
    evidence is v27's and v28's sealed runs)."""
    t = v28_text("tools/run_tests_v28.sh")
    reps = [
        ("# Every offline proof of the v28 box job (v27 plus the stock-path JIT warm-up and the E-D fix, on the v2e patch eaeb7407) in one command",
         f"# Every offline proof of the v29 box job (v28 re-pinned to the v2f patch {new[:8]}, plus the stop-rule repairs H1-H8 and v2f's rules) in one command"),
        (f"serving/{P29}/tools/run_tests_v28.sh", f"serving/{P29}/tools/run_tests_v29.sh"),
        ('V27="serving/m0e_20261114_v27"; ', 'V27="serving/m0e_20261114_v27"; V28="serving/m0e_20261116_v28"; '),
        (f"PATCH_MD5={OLD}", f"PATCH_MD5={new}"),
        ("suite fixtures_cpu '^M0E_FIXTURES 117/117 OK'", f"suite fixtures_cpu '^M0E_FIXTURES {n_fix}/{n_fix} OK'"),
        ("suite fixtures_scorer '^M0E_SCORER_FIXTURES 129/129 OK$'", "suite fixtures_scorer '^M0E_SCORER_FIXTURES 130/130 OK$'"),
        ("suite fixtures_stage2b '^M0E_STAGE2B_FIXTURES 118/118 OK$'", "suite fixtures_stage2b '^M0E_STAGE2B_FIXTURES 119/119 OK$'"),
        ("suite v2_stage1 '^STAGE1_SUITES PASS \\(23 of 23\\)$'", f"suite v2_stage1 '^STAGE1_SUITES PASS \\({n_v2} of {n_v2}\\)$'"),
        ("serving/m0e_v2e_20261114/tools/run_tests_v2e.sh\" \"$WORK/v2_stage1\"", f"serving/{V2.name}/{V2_RUNNER}\" \"$WORK/v2_stage1\""),
        ("# v23: the v2 packet's own stage 1, from its own private copy (serving/m0e_v2e_20261114/tools/run_tests_v2e.sh: its 13 suites,",
         f"# v23: the v2 packet's own stage 1, from its own private copy (serving/{V2.name}/{V2_RUNNER}: its suites,"),
        ("must pass 23 of 23", f"must pass {n_v2} of {n_v2}"),
        ("suite make_tree '^TREE_MD5_OK 17$'", f"suite make_tree '^TREE_MD5_OK {n_files}$'"),
        ('echo "V28_SUITES FAIL"', 'echo "V29_SUITES FAIL"'),
        ('echo "V28_SUITES PASS ($N of $want)"', 'echo "V29_SUITES PASS ($N of $want)"'),
    ]
    for a, b in reps:
        t = sub1(t, a, b, "runner")
    n_old = t.count("^FAIL X17a v26: the v2e patch eaeb7407")
    if n_old != 4:
        raise SystemExit(f"REPIN REFUSED: runner: {n_old} X17a refusal lines, not v28's 4")
    t = t.replace("^FAIL X17a v26: the v2e patch eaeb7407", f"^FAIL X17a v29: the v2f patch {new[:8]}")
    # v27 / v28's controls on v26 / v27's extension scorers: dropped (see the docstring); the memory control stays
    sol = next(ln for ln in t.splitlines() if ln.startswith("control ff_v26_v2e_score_sol_controls "))
    sold = next(ln for ln in t.splitlines() if ln.startswith("control ff_v27_v2e_score_sold_controls "))
    t = sub1(t, "# v27 (Sol's v26 QA, B1-B4): on v26's sealed scorer Sol's seven extension controls (SOL1-SOL7) read PASS or GO, and on\n"
                "# v26's sealed report Sol's four memory controls (SOLM1-SOLM4) read PASS (each fixture fails); on v27's, INCOMPLETE or\n"
                "# INVALID (the suites fixtures_v2e_score and fixtures_mem_report)\n" + sol + "\n",
             "# v27 (Sol's v26 QA, B4): on v26's sealed report Sol's four memory controls (SOLM1-SOLM4) read PASS (each fixture fails);\n"
             "# on v27's, INCOMPLETE or INVALID (the suite fixtures_mem_report). v29: v27's control of v26's extension scorer\n"
             "# (SOL1-SOL7) and v28's of v27's (SOLD4 / SOLD5) are dropped: those fixtures belong to the v28 record layout; their\n"
             "# cases are V1-V12 of v29's fixtures, and their fail-first evidence is v27's and v28's sealed runs\n",
             "runner: v27's extension-scorer control")
    t = sub1(t, "# v28 (Fable's v27 design call, section 8; erratum E-D): on v27's sealed scorer Sol's v27 rows 4 and 5 (SOLD4, SOLD5: an\n"
                "# item's num layer flag false or its layer record absent, together with its digests) read SPEED GO (each fixture fails); on\n"
                "# v28's, INCOMPLETE (the suite fixtures_v2e_score)\n" + sold + "\n", "", "runner: v28's extension-scorer control")
    anchor = next(ln for ln in t.splitlines() if ln.startswith("control ff_v26_mem_report_sol_controls "))
    t = sub1(t, anchor + "\n", anchor + "\n" + V28_CONTROLS.replace("__NEW8__", new[:8]).replace("__V28RUN__", V28_RUN), "runner v29 controls")
    t = re.sub(r"^want=67$", "want=__WANT__", t, count=1, flags=re.M)
    if "want=__WANT__" not in t:
        raise SystemExit("REPIN REFUSED: runner: no want=67 line")
    n = sum(1 for ln in t.splitlines() if ln.startswith(("suite ", "control ")))
    return t.replace("want=__WANT__", f"want={n}")


def main() -> int:
    write = "--write" in sys.argv[1:]
    exp = expected()
    diffs = []
    for rel, b in exp.items():
        p = V29 / rel
        if not p.exists() or p.read_bytes() != b:
            diffs.append(rel)
            if write:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b)
                if rel.endswith(".sh"):
                    p.chmod(0o755)
    print(("wrote " if write else "differ: ") + (", ".join(diffs) if diffs else "nothing"))
    return 0 if write or not diffs else 1


if __name__ == "__main__":
    sys.exit(main())
