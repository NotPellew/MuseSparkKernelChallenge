#!/usr/bin/env python3
"""The mechanical re-pin of the v25 box job (v2d 11cb23e8) to the v2e patch (stdlib only), from the repo root:

  python3 -I -B serving/m0e_20261114_v26/tools/repin_v26.py [--write]

v26 = v25 (serving/m0e_20261113_v25, sealed 251a51ec / b7c3c603 / 4fddb513; CLEAN on the H200 on 2026-11-13: STAGE 2
PASS, STAGE 3 PASS, memory PASS for v2d) with its patch replaced by the v2e packet's (serving/m0e_v2e_20261114: v2d +
the large-call path of DECISION_fable.md; the same compiled CUDA), plus the stage 3 extension of DECISION section 4
(written by hand: box/v2e_probe.py, box/v2e_score.py and the files tools/v25_to_v26.diff records). Every file this
script writes is computed from read-only inputs: v25's sealed files (its MD5SUMS_m0e must verify), the v2e packet's
md5-listed files (its MD5SUMS) and tools/prereg_v26_section0.md, so a later v2e byte change is re-pinned by running this
again (--write), then the runner, then tools/seal_v26.py, which checks every file below against expected() byte for byte.
Values read, never typed: the patch md5 (NEW), the tree md5s and their file set, the five modified base files' 297e54fd
md5s (from manifest/base_297e54fd.md5), the v2e stage-1 runner's suite count and the fixtures count of its stage-1 log.
Without --write it prints what would change and exits 1 if anything differs from the files on disk.
REPIN_NFIX=<n> (provisional runs before the v2e packet records its stage 1) stands in for the fixtures count; the seal
refuses a re-pin made with it.
"""
import hashlib
import os
import re
import sys
from pathlib import Path

V26 = Path(__file__).resolve().parents[1]
REPO = V26.parents[1]
V25 = REPO / "serving/m0e_20261113_v25"
V2 = REPO / "serving/m0e_v2e_20261114"
V2_TREE = "evidence/tree_v2e.md5"
V2_RUNNER = "tools/run_tests_v2e.sh"
V2_CI = "evidence/compiled_input_rebase_vs_v2e.json"
OLD = "11cb23e8d49abd6c166fbf2f553a08b0"
P25, P26 = "m0e_20261113_v25", "m0e_20261114_v26"
RAW = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md", "box/realprobe_297e54fd.py", "PR_DESCRIPTION.md", "DESIGN_m0e_selftest.md"}


def md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def sums_of(pkt: Path, name: str) -> dict:
    return {f.removeprefix("./"): h for h, f in (ln.split("  ", 1) for ln in (pkt / name).read_text().splitlines() if "  " in ln)}


def pkt_file(rel: str) -> bytes:
    """A file of the v2e packet, matched against its MD5SUMS (its builder's seal)."""
    b = (V2 / rel).read_bytes()
    if sums_of(V2, "MD5SUMS").get(rel) != md5(b):
        raise SystemExit(f"REPIN REFUSED: {V2.name}/{rel} is not the md5 its MD5SUMS lists")
    return b


def v25_text(rel: str) -> str:
    b = (V25 / rel).read_bytes()
    if sums_of(V25, "MD5SUMS_m0e").get(rel) != md5(b):
        raise SystemExit(f"REPIN REFUSED: v25's {rel} is not its sealed bytes")
    t = b.decode()
    return t if rel in RAW else t.replace(P25, P26)


def sub1(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"REPIN REFUSED: {what}: the anchor occurs {text.count(old)} times, not once: {old[:80]!r}")
    return text.replace(old, new)


def v2_counts() -> tuple:
    """(fixtures count from the v2e packet's stage-1 log, its runner's suite count, provisional?)"""
    runner = pkt_file(V2_RUNNER).decode()
    m = re.findall(r'^echo "STAGE1_SUITES PASS \((\d+) of (\d+)\)"', runner, re.M)
    if len(m) != 1 or m[0][0] != m[0][1]:
        raise SystemExit("REPIN REFUSED: the v2e stage-1 runner has no single 'STAGE1_SUITES PASS (n of n)' line")
    sums = sums_of(V2, "MD5SUMS")
    logs = sorted(f for f in sums if re.fullmatch(r"evidence/stage1[^/]*/suites/fixtures_cpu\.log", f))
    for rel in reversed(logs):
        mm = re.search(r"^M0E_FIXTURES (\d+)/\1 OK", pkt_file(rel).decode(), re.M)
        if mm:
            return int(mm.group(1)), int(m[0][0]), False, rel
    if os.environ.get("REPIN_NFIX"):
        return int(os.environ["REPIN_NFIX"]), int(m[0][0]), True, None
    raise SystemExit("REPIN REFUSED: the v2e packet lists no stage-1 fixtures_cpu.log with a complete M0E_FIXTURES n/n OK line")


def tree_lists() -> tuple:
    tree = pkt_file(V2_TREE).decode()
    paths = [ln.split("  ", 1)[1] for ln in tree.splitlines()]
    old = [ln.split("  ", 1)[1] for ln in v25_text("manifest/tree_m0e.md5").splitlines()]
    base = {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in v25_text("manifest/base_297e54fd.md5").splitlines()}
    if not set(old) <= set(paths):
        raise SystemExit("REPIN REFUSED: the v2e tree md5s drop a file v25's list has")
    modified = [p for p in paths if p in base]
    added = [p for p in paths if p not in base]
    return tree, paths, modified, added, base


def expected() -> dict:
    patch = pkt_file("patch.diff")
    new = md5(patch)
    n_fix, n_v2, provisional, fix_log = v2_counts()
    tree, paths, modified, added, base = tree_lists()
    out = {"patch.diff": patch, "manifest/tree_m0e.md5": tree.encode()}

    t = v25_text("box/m0e_score.py")
    t = sub1(t, f'EXPECTED_PATCH_MD5 = "{OLD}"  # v24: the v2d patch (v2c + the allocator fix; host-side only, CUDA text unchanged)',
             f'EXPECTED_PATCH_MD5 = "{new}"  # v26: the v2e patch (v2d + the large-call path; host-side only, CUDA text unchanged)', "m0e_score.py")
    out["box/m0e_score.py"] = t.encode()
    t = v25_text("box/stage2b_score.py")
    t = sub1(t, f'PATCH_MD5 = "{OLD}"   # v24: the v2d patch (v2c + the allocator fix; host-side only)',
             f'PATCH_MD5 = "{new}"   # v26: the v2e patch (v2d + the large-call path; host-side only)', "stage2b_score.py")
    old_bm = t[t.index("BASE_MODIFIED = {"):t.index("\n", t.index('"srt/layers/muse_spark/muse_spark_nvfp4_moe.py": ')) + 1]
    entries = [f'"{p.removeprefix("python/sglang/")}": "{base[p]}"' for p in modified]
    new_bm = ("BASE_MODIFIED = {  # v26: 297e54fd's md5s of the base files the patch modifies (manifest/tree_m0e.md5's paths present in\n"
              "                 # manifest/base_297e54fd.md5; tools/repin_v26.py), v2e's five\n"
              + "".join(f"                 {e},\n" for e in entries[:-1]) + f"                 {entries[-1]}}}\n")
    t = t.replace(old_bm, new_bm)
    t = sub1(t, "          overlay for the patched arm, never the other; the 14 patched files have tree_m0e.md5's bytes in the overlay; in\n"
                "          the image the 3 modified ones have 297e54fd's bytes (v17; v16: a55ab7d5's) and the 11 new ones are absent;",
             f"          overlay for the patched arm, never the other; the {len(paths)} patched files have tree_m0e.md5's bytes in the overlay; in\n"
             f"          the image the {len(modified)} modified ones have 297e54fd's bytes (v26; v16: a55ab7d5's) and the {len(added)} new ones are absent;",
             "stage2b_score.py docstring")
    out["box/stage2b_score.py"] = t.encode()

    t = v25_text("tests/fixtures_scorer.py")
    t = sub1(t, f'    case("X17a v24: the v2d patch 11cb23e8 as the run identity (literal)", "PASS", patch_md5="{OLD}")\n',
             f'    case("X17a v26: the v2e patch {new[:8]} as the run identity (literal)", "PASS", patch_md5="{new}")\n'
             f'    case("X17e v26: the v25 job\'s patch 11cb23e8 (v2d; stages 2-3 PASS, not this job\'s) as the run identity", "INVALID", patch_md5="{OLD}")\n',
             "fixtures_scorer.py X17a / X17e")
    out["tests/fixtures_scorer.py"] = t.encode()
    t = v25_text("tests/fixtures_stage2b.py")
    t = sub1(t, f'"patch_md5": "{OLD}", "compare_errors"', f'"patch_md5": "{new}", "compare_errors"', "fixtures_stage2b.py P0")
    old_b3 = t[t.index("BASE3 = {"):t.index("\n", t.index('         "srt/layers/muse_spark/muse_spark_nvfp4_moe.py": ')) + 1]
    t = t.replace(old_b3, "BASE3 = {  # v26: 297e54fd's md5s of every base file the patch modifies (manifest/base_297e54fd.md5; tools/repin_v26.py)\n"
                  + "".join(f"         {e},\n" for e in entries[:-1]) + f"         {entries[-1]}}}\n")
    anchor = '    run_case("L4c v24: the overlay built from the v23 job\'s patch 75f5bab8 (v2c)", "STAGE 2 FAIL",\n'
    t = sub1(t, anchor, f'''    run_case("L4d v26: the overlay built from the v25 job's patch 11cb23e8 (v2d)", "STAGE 2 FAIL",
             lambda w, d: w["overlay"].update(patch_md5="{OLD}"), need="overlay built from patch")
''' + anchor, "fixtures_stage2b.py L4d")
    out["tests/fixtures_stage2b.py"] = t.encode()
    t = v25_text("tests/image_dryrun.py")
    t = sub1(t, f'rec.get("patch_md5") == "{OLD}"', f'rec.get("patch_md5") == "{new}"', "image_dryrun.py")
    out["tests/image_dryrun.py"] = t.encode()

    note = (f"# v26: the v2e packet's file (serving/{V2.name}/{{rel}}, md5 {{m}}); v26 changes {{what}}; its ../tests/README.md\n"
            "# is that packet's.\n")
    for rel, what in (("tests/fixtures_cpu.py", "only its usage path"),
                      ("tests/prove_device_code.py", "its usage path and reads item 10's record from that packet (V2PKT), not from this one")):
        src = pkt_file(rel)
        t = src.decode()
        t = sub1(t, "#!/usr/bin/env python3\n", "#!/usr/bin/env python3\n" + note.format(rel=rel, m=md5(src), what=what), f"{rel} note")
        t = re.sub(r"serving/m0e_v2[a-z]_\d{8}/" + re.escape(rel) + " --tree", f"serving/{P26}/{rel} --tree", t, count=1)
        if f"serving/{P26}/{rel} --tree" not in t:
            raise SystemExit(f"REPIN REFUSED: {rel}: no usage line to re-path")
        if rel.endswith("prove_device_code.py"):
            ci = re.search(r"^V2_CI = .*\n", t, re.M)
            if not ci:
                raise SystemExit("REPIN REFUSED: prove_device_code.py has no V2_CI line")
            t = sub1(t, ci.group(0), ci.group(0) + f'V2PKT = REPO / "serving/{V2.name}"  # v26: the packet that holds item 10\'s record and its MD5SUMS\n',
                     "prove_device_code.py V2PKT")
            t = sub1(t, '    sums_v2 = md5sums(M0E / "MD5SUMS")\n    cv_b = (M0E / V2_CI).read_bytes()\n',
                     '    sums_v2 = md5sums(V2PKT / "MD5SUMS")\n    cv_b = (V2PKT / V2_CI).read_bytes()\n', "prove_device_code.py item 10")
        out[rel] = t.encode()

    out["tools/run_tests_v26.sh"] = runner(new, n_fix, n_v2, len(paths)).encode()
    deps = proof_deps(fix_log)
    out["manifest/proof_dependencies.md5"] = "".join(f"{md5((REPO / f).read_bytes())}  {f}\n" for f in deps).encode()
    m1 = m1_values()
    sec0 = (V26 / "tools/prereg_v26_section0.md").read_text()
    for k, v in (("{{NEW}}", new), ("{{NEW8}}", new[:8]), ("{{SIZE}}", f"{len(patch):,}"), ("{{NFIX}}", str(n_fix)), ("{{V2N}}", str(n_v2)),
                 ("{{NFILES}}", str(len(paths))), ("{{NMOD}}", str(len(modified))), ("{{NADD}}", str(len(added))),
                 ("{{V2SUMS}}", md5((V2 / "MD5SUMS").read_bytes())[:8]),
                 ("{{M1_U}}", f"{m1['U'][0]:,}" if m1['U'][0] != "UNSET" else "UNSET"), ("{{M1_A}}", f"{m1['A'][0]:,}" if m1['A'][0] != "UNSET" else "UNSET"),
                 ("{{M1_BU}}", f"{m1['U'][1]:,}" if m1['U'][1] != "UNSET" else "UNSET"), ("{{M1_BA}}", f"{m1['A'][1]:,}" if m1['A'][1] != "UNSET" else "UNSET")):
        sec0 = sec0.replace(k, v)
    if "{{" in sec0:
        raise SystemExit("REPIN REFUSED: an unknown placeholder is left in tools/prereg_v26_section0.md")
    out["PREREG_m0e.md"] = (sec0 + "\n---\n\n## v25's pre-registration (kept as written; section 0 above supersedes it where they differ)\n\n"
                            + v25_text("PREREG_m0e.md")).encode()
    out["_provisional"] = b"1" if provisional else b""
    return out


def m1_values() -> dict:
    """M1's analytic peaks and bounds, read from box/v2e_score.py (the scorer that judges them), so the PREREG cannot
    state other numbers. Unset (None) refuses, unless provisional (REPIN_NFIX)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("v2e_score_for_repin", V26 / "box/v2e_score.py")
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)
    out = {}
    for rs in ("U", "A"):
        a = sc.M1_ANALYTIC.get(rs)
        if a is None:
            if not os.environ.get("REPIN_NFIX"):
                raise SystemExit("REPIN REFUSED: box/v2e_score.py M1_ANALYTIC is not set (the v2e builder's analytic peak)")
            out[rs] = ("UNSET", "UNSET")
            continue
        if not isinstance(a, int) or a <= 0:
            raise SystemExit("REPIN REFUSED: M1_ANALYTIC must be positive integer bytes")
        if a > 550_000_000:
            raise SystemExit(f"REPIN REFUSED: the analytic peak for {rs} ({a} B) exceeds 550 MB: a design question (T3, 2026-11-14)")
        out[rs] = (a, sc.m1_bound(rs))
    return out


def proof_deps(fix_log) -> list:
    """v25's list with the v2d packet's own records replaced by the v2e packet's (its MD5SUMS, patch, tree md5s,
    compiled-input record, stage-1 runner and tools, the fixtures' inputs); v2d's patch and tree md5s stay (v2e's
    stage 1 builds a v2d tree)."""
    old = [ln.split("  ", 1)[1] for ln in v25_text("manifest/proof_dependencies.md5").splitlines()]
    keep = [f for f in old if not f.startswith("serving/m0e_v2d_20261113/") or f in (
        "serving/m0e_v2d_20261113/patch.diff", "serving/m0e_v2d_20261113/evidence/tree_v2d.md5", "serving/m0e_v2d_20261113/MD5SUMS")]
    v2 = ["MD5SUMS", "patch.diff", V2_TREE, V2_CI, "tests/fixtures_cpu.py", "tests/prove_device_code.py", V2_RUNNER,
          "tools/negative_controls_v2e.sh", "tools/prove_compiled_input.py", "tools/companion_cpu.sh", "tests/replay_alloc_gpu.py",
          "tests/regroup_cpu.py", "tests/finalize_gpu.py", "tests/standin_wgs.py", "tests/node_image.py"]
    v2 = [f for f in v2 if f == "MD5SUMS" or f in sums_of(V2, "MD5SUMS")] + ([fix_log] if fix_log else [])   # MD5SUMS does not list itself
    return keep + [f"serving/{V2.name}/{f}" for f in v2]


def runner(new: str, n_fix: int, n_v2: int, n_files: int) -> str:
    """v25's runner, re-pinned: the patch md5, v2e's fixtures and suite counts, the tree size, the scorer fixtures' new
    literals (one case more each), v2e's own stage 1, fail-first controls that v25's pins refuse v2e, the extension's
    suites, and v24 / v25's memory-report controls."""
    t = v25_text("tools/run_tests_v25.sh")
    reps = [
        ("# Every offline proof of the v25 box job (v24 plus raw-snapshot consistency in the memory report, Sol's v24 QA B1) in one command",
         f"# Every offline proof of the v26 box job (v25 re-pinned to the v2e patch {new[:8]}, plus the stage 3 extension) in one command"),
        (f"serving/{P26}/tools/run_tests_v25.sh", f"serving/{P26}/tools/run_tests_v26.sh"),
        ('V24="serving/m0e_20261113_v24"; ', 'V24="serving/m0e_20261113_v24"; V25="serving/m0e_20261113_v25"; '),
        (f"PATCH_MD5={OLD}", f"PATCH_MD5={new}"),
        ("suite fixtures_cpu '^M0E_FIXTURES 117/117 OK'", f"suite fixtures_cpu '^M0E_FIXTURES {n_fix}/{n_fix} OK'"),
        ("suite fixtures_scorer '^M0E_SCORER_FIXTURES 128/128 OK$'", "suite fixtures_scorer '^M0E_SCORER_FIXTURES 129/129 OK$'"),
        ("suite fixtures_stage2b '^M0E_STAGE2B_FIXTURES 117/117 OK$'", "suite fixtures_stage2b '^M0E_STAGE2B_FIXTURES 118/118 OK$'"),
        ("suite dryrun_flow '^M0E_FLOW_DRYRUN 30/30 OK$'", "suite dryrun_flow '^M0E_FLOW_DRYRUN 38/38 OK$'"),
        ("suite v2_stage1 '^STAGE1_SUITES PASS \\(18 of 18\\)$'", f"suite v2_stage1 '^STAGE1_SUITES PASS \\({n_v2} of {n_v2}\\)$'"),
        ('echo "V25_SUITES FAIL"', 'echo "V26_SUITES FAIL"'),
        ('echo "V25_SUITES PASS ($N of $want)"', 'echo "V26_SUITES PASS ($N of $want)"'),
    ]
    for a, b in reps:
        t = sub1(t, a, b, "runner")
    t = t.replace("^FAIL X17a v24: the v2d patch 11cb23e8", f"^FAIL X17a v26: the v2e patch {new[:8]}")
    t = t.replace("serving/m0e_v2d_20261113/tools/run_tests_v2d.sh", f"serving/{V2.name}/{V2_RUNNER}")
    t = t.replace("(serving/m0e_v2d_20261113/tools/run_tests_v2d.sh: its 18 suites,", f"(serving/{V2.name}/{V2_RUNNER}: its {n_v2} suites,")
    t = t.replace("must pass 18 of 18", f"must pass {n_v2} of {n_v2}")
    mk = next(ln for ln in t.splitlines() if ln.startswith("suite make_tree "))
    t = sub1(t, mk, mk.replace("'^TREE_MD5_OK 14$'", f"'^TREE_MD5_OK {n_files}$'"), "runner make_tree count")
    for name, md in (("make_tree_v2c ", "manifest/tree_v2c.md5"), ("make_tree_ref ", "evidence/tree_m0e.md5")):
        ln = next(x for x in t.splitlines() if x.startswith("suite " + name))
        if md == "manifest/tree_v2c.md5":
            fixed = ln.replace("bash '$P/tests/make_tree.sh' '$TREE_V2C' '$P/manifest/v2c_patch.diff'",
                               "bash '$P/tests/make_tree.sh' '$TREE_V2C' '$P/manifest/v2c_patch.diff' '$REPO/$P/manifest/tree_v2c.md5'")
        else:
            fixed = ln.replace("bash '$P/tests/make_tree.sh' '$TREF' '$REPO/$RB/patch.diff'",
                               "bash '$P/tests/make_tree.sh' '$TREF' '$REPO/$RB/patch.diff' '$REPO/$RB/evidence/tree_m0e.md5'")
        if fixed == ln:
            raise SystemExit(f"REPIN REFUSED: runner {name}: no make_tree call to give its tree list")
        t = sub1(t, ln, fixed, f"runner {name}")
    anchor = next(ln for ln in t.splitlines() if ln.startswith("control ff_v24_mem_report_counter_mutants "))
    t = sub1(t, anchor + "\n", anchor + "\n" + (
        f"# v26: v25's pins refuse the v2e patch and v26's refuse v2d: the scorers (X17a and P0; the same runs show X17e / L4d,\n"
        f"# v2d refused by v26, accepted by v25) and the launcher's tree md5s both ways\n"
        f"control ff_v25_scorer_refuses_v2e '^FAIL X17a v26: the v2e patch {new[:8]}' env M0E_SCORER_PACKET=\"$V25\" python3 -I -B \"$P/tests/fixtures_scorer.py\"\n"
        "control ff_v25_stage2b_scorer_refuses_v2e '^FAIL P0 a complete clean run' env M0E_SCORER_PACKET=\"$V25\" python3 -I -B \"$P/tests/fixtures_stage2b.py\"\n"
        "control ff_v25_tree_md5_refuses_v2e_tree 'FAILED' bash -c \"cd '$TREE' && md5sum -c --quiet '$REPO/$V25/manifest/tree_m0e.md5'\"\n"
        "control ff_v26_tree_md5_refuses_v2d_tree 'FAILED' bash -c \"mkdir '$WORK/tree_v2d' && bash '$P/tests/make_tree.sh' '$WORK/tree_v2d' "
        "'$REPO/serving/m0e_v2d_20261113/patch.diff' '$REPO/serving/m0e_v2d_20261113/evidence/tree_v2d.md5' && cd '$WORK/tree_v2d' && "
        "md5sum -c --quiet '$REPO/$P/manifest/tree_m0e.md5'\"\n"
        "# v26: the stage 3 extension (section 0.X): its plan, its scorer's fixtures and mutation test, the launcher's extension\n"
        "# section under stubs, and the probe's stages in the judge image on this PC's GPU with the stand-in kernel (plumbing only)\n"
        "suite ext_plan_regenerates '^fetch_plan_ext.json and items_ext.json match the generator$' python3 -I -B \"$P/tools/make_plan_ext.py\" --check\n"
        "suite fixtures_v2e_score '^M0E_V2E_SCORE_FIXTURES [0-9]+/[0-9]+ OK$' python3 -I -B \"$P/tests/fixtures_v2e_score.py\"\n"
        "suite mutation_v2e_score '^M0E_V2E_SCORE_MUTATION OK: [0-9]+ mutants, 0 false PASS, 0 false GO, 0 crashes$' python3 -I -B \"$P/tests/mutation_v2e_score.py\"\n"
        "suite test_ext_section '^M0E_EXT_SECTION_TESTS [0-9]+/[0-9]+ OK$' python3 -I -B \"$P/tests/test_ext_section.py\"\n"
        "memok v2e_dryrun_local\n"
        "suite v2e_dryrun_local '^V2E_DRYRUN_LOCAL OK' env -u CUDA_VISIBLE_DEVICES OKC_MEM=8G dev/gpurun python3 -I -B \"$P/tests/v2e_dryrun_local.py\" "
        "--base \"$BASEPKG\" --tree \"$TREE\" --out \"$WORK/v2edry\"\n"), "runner v26 suites")
    t = re.sub(r"^want=55$", "want=__WANT__", t, count=1, flags=re.M)
    if "want=__WANT__" not in t:
        raise SystemExit("REPIN REFUSED: runner: no want=55 line")
    n = sum(1 for ln in t.splitlines() if ln.startswith(("suite ", "control ")))
    return t.replace("want=__WANT__", f"want={n}")


def main() -> int:
    write = "--write" in sys.argv[1:]
    exp = expected()
    prov = exp.pop("_provisional")
    diffs = []
    for rel, b in exp.items():
        p = V26 / rel
        if not p.exists() or p.read_bytes() != b:
            diffs.append(rel)
            if write:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b)
                if rel.endswith(".sh"):
                    p.chmod(0o755)
    print(("wrote " if write else "differ: ") + (", ".join(diffs) if diffs else "nothing") + (" (PROVISIONAL: REPIN_NFIX)" if prov else ""))
    return 0 if write or not diffs else 1


if __name__ == "__main__":
    sys.exit(main())
