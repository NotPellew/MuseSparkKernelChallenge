#!/usr/bin/env python3
"""The mechanical re-pin of the v22 box job (79ee7d9d) to the v2 patch (stdlib only), from the repo root:

  python3 -I -B serving/m0e_20261111_v23/tools/repin_v23.py [--write]

v23 = v22 (serving/m0e_20261110_v22, ran CLEAN on the H200 on 2026-11-11: STAGE 2 PASS and STAGE 3 PASS for 79ee7d9d)
with its patch replaced by the v2 patch packet's (V2 below: now serving/m0e_v2b_20261111, the v2b fix of v2; 79ee7d9d with host-side changes only, the same
compiled CUDA). Every file this re-pin touches is computed here from three read-only inputs, so a later v2 byte change
is re-pinned by running this again (--write), then the runner, then tools/seal_v23.py, which checks every file below
against expected() byte for byte:
- v22's file, its packet path read as v23's (the base of every re-pinned file);
- the v2 packet: patch.diff and its md5 (NEW, read here, never typed), evidence/tree_v2.md5, tests/fixtures_cpu.py,
  tests/prove_device_code.py and its stage-1 fixture count (evidence/stage1/suites/fixtures_cpu.log), each first matched
  against the v2 packet's MD5SUMS;
- OLD, 79ee7d9d, the patch v22 pins.
It also writes the md5-bearing docs (PREREG_m0e.md: tools/prereg_v23_section0.md with the md5 filled in, ahead of v22's
text; SESSION_DIFF.md's title) and manifest/proof_dependencies.md5, the md5s of every file outside this packet that the
offline proofs read (Sol's v2 stage-1 review, N1: the evidence records and the reference tree's inputs are pinned here).
Without --write it prints what would change and exits 1 if anything differs from the files on disk.
"""
import hashlib
import re
import sys
from pathlib import Path

V23 = Path(__file__).resolve().parents[1]
REPO = V23.parents[1]
V22 = REPO / "serving/m0e_20261110_v22"
V2_TAG = "v2c"   # THE re-pin knob: the v2 patch packet serving/m0e_<tag>_20261111 (v2 b581a51e and v2b 5714677b superseded)
V2 = REPO / f"serving/m0e_{V2_TAG}_20261111"
V2_TREE = f"evidence/tree_{V2_TAG}.md5"
V2_RUNNER = f"tools/run_tests_{V2_TAG}.sh"
V2_CI = f"evidence/compiled_input_rebase_vs_{V2_TAG}.json"
# Sol N1: every file outside this packet that tests/prove_device_code.py, tests/fixtures_cpu.py and the runner's reference
# tree read (each of these is also checked by its reader against its own packet's MD5SUMS, which is listed here too)
PROOF_DEPS = [
    *(f"serving/{V2.name}/{f}" for f in ("MD5SUMS", "patch.diff", V2_TREE, V2_CI, "evidence/stage1/suites/fixtures_cpu.log",
                                         "tests/fixtures_cpu.py", "tests/prove_device_code.py", V2_RUNNER)),
    "serving/m0e_v2_20261111/patch.diff", "serving/m0e_v2b_20261111/patch.diff",   # copied by the v2 packet's runner (its negative controls)
    "serving/release_m0d_20261104/patch.diff",   # read by tests/fixtures_cpu.py "serving/release_m0d_20261104/patch.diff",
    "problems/moe_w4a16/pubbase_20261102/keell/LICENSE", "problems/moe_w4a16/pubbase_20261102/keell/MD5SUMS",
    "serving/m0e_rebase_297e54fd_20261110/MD5SUMS", "serving/m0e_rebase_297e54fd_20261110/patch.diff",
    "serving/m0e_rebase_297e54fd_20261110/evidence/tree_m0e.md5", "serving/m0e_rebase_297e54fd_20261110/evidence/compiled_input_v4_vs_rebase.json",
    "serving/m0e_reshape_20261109_v4/MD5SUMS", "serving/m0e_reshape_20261109_v4/evidence/compiled_input_v3_vs_v4.json",
    "serving/m0e_reshape_20261109_v3/MD5SUMS", "serving/m0e_reshape_20261109_v3/evidence/sass/cmp_v3_vs_v2.json",
    "serving/m0e_reshape_20261109_v2/MD5SUMS", "serving/m0e_reshape_20261109_v2/evidence/sass/cmp_v2_vs_original.json",
    "problems/moe_w4a16/pubbase_20261102/keell/NOTICE", "problems/moe_w4a16/pubbase_20261102/keell/cand_keell_orig.py",
]
OLD = "79ee7d9d931d8658f699fa49fed5a5e9"
P22, P23 = "m0e_20261110_v22", "m0e_20261111_v23"


def md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def v2_file(rel: str) -> bytes:
    """A file of the v2 packet, matched against the v2 packet's MD5SUMS (its builder's seal)."""
    sums = {f.removeprefix("./"): h for h, f in (ln.split("  ", 1) for ln in (V2 / "MD5SUMS").read_text().splitlines() if "  " in ln)}
    b = (V2 / rel).read_bytes()
    if sums.get(rel) != md5(b):
        raise SystemExit(f"REPIN REFUSED: {V2.name}/{rel} is not the md5 its MD5SUMS lists")
    return b


def v22_text(rel: str) -> str:
    return (V22 / rel).read_text().replace(P22, P23)


def sub1(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"REPIN REFUSED: {what}: the anchor occurs {text.count(old)} times, not once: {old[:80]!r}")
    return text.replace(old, new)


def expected() -> dict:
    """{packet-relative path: bytes} of every file the re-pin writes."""
    patch = v2_file("patch.diff")
    new = md5(patch)
    m = re.search(r"^M0E_FIXTURES (\d+)/\1 OK", v2_file("evidence/stage1/suites/fixtures_cpu.log").decode(), re.M)
    if not m:
        raise SystemExit("REPIN REFUSED: the v2 stage-1 fixtures_cpu.log has no complete M0E_FIXTURES n/n OK line")
    n_fix = int(m.group(1))
    out = {"patch.diff": patch, "manifest/tree_m0e.md5": v2_file(V2_TREE)}
    v2_file(V2_RUNNER)   # the v2 packet's own stage-1 runner, which run_tests_v23.sh calls (13 of 13): md5-listed there
    tree_lines = [ln.split("  ", 1)[1] for ln in out["manifest/tree_m0e.md5"].decode().splitlines()]
    if tree_lines != [ln.split("  ", 1)[1] for ln in v22_text("manifest/tree_m0e.md5").splitlines()]:
        raise SystemExit("REPIN REFUSED: the v2 tree md5s do not list v22's 14 files in v22's order")

    t = v22_text("box/m0e_score.py")
    t = sub1(t, f'EXPECTED_PATCH_MD5 = "{OLD}"  # v17: the one-build patch rebased onto 297e54fd (CUDA text unchanged)',
             f'EXPECTED_PATCH_MD5 = "{new}"  # v23: the v2 patch (79ee7d9d with host-side changes only; CUDA text unchanged)',
             "m0e_score.py")
    out["box/m0e_score.py"] = t.encode()
    t = v22_text("box/stage2b_score.py")
    t = sub1(t, f'PATCH_MD5 = "{OLD}"   # v17: the one-build patch rebased onto 297e54fd',
             f'PATCH_MD5 = "{new}"   # v23: the v2 patch (79ee7d9d with host-side changes only)', "stage2b_score.py")
    out["box/stage2b_score.py"] = t.encode()
    t = v22_text("box/run_m0e.sh")
    t = sub1(t, "# v17 (base SGLang 297e54fd, judge image f832b5c3, patch 79ee7d9d; PREREG_m0e.md section 0)",
             f"# v17 (base SGLang 297e54fd, judge image f832b5c3, patch {new[:8]} since v23 (79ee7d9d's v2); PREREG_m0e.md section 0)",
             "run_m0e.sh")
    out["box/run_m0e.sh"] = t.encode()

    t = v22_text("tests/fixtures_scorer.py")
    t = sub1(t, f'    case("X17a v17: the rebased patch 79ee7d9d as the run identity (literal)", "PASS", patch_md5="{OLD}")\n',
             f'    case("X17a v23: the v2 patch {new[:8]} as the run identity (literal)", "PASS", patch_md5="{new}")\n',
             "fixtures_scorer.py X17a")
    t = sub1(t, '    case("X17b v17: v16\'s patch 8c74d628 (base a55ab7d5) as the run identity", "INVALID", patch_md5="8c74d628c594bf6cc44854312005b360")\n',
             '    case("X17b v17: v16\'s patch 8c74d628 (base a55ab7d5) as the run identity", "INVALID", patch_md5="8c74d628c594bf6cc44854312005b360")\n'
             f'    case("X17c v23: the v22 job\'s patch 79ee7d9d (stages 2-3 PASS, not this job\'s) as the run identity", "INVALID", patch_md5="{OLD}")\n',
             "fixtures_scorer.py X17c")
    out["tests/fixtures_scorer.py"] = t.encode()
    t = v22_text("tests/fixtures_stage2b.py")
    t = sub1(t, f'"patch_md5": "{OLD}", "compare_errors"', f'"patch_md5": "{new}", "compare_errors"', "fixtures_stage2b.py P0")
    t = sub1(t, '''    run_case("L4 the overlay built from another patch md5 (the sealed PATCH_MD5)", "STAGE 2 FAIL",
             lambda w, d: w["overlay"].update(patch_md5="0" * 32), need="overlay built from patch")
''', f'''    run_case("L4 the overlay built from another patch md5 (the sealed PATCH_MD5)", "STAGE 2 FAIL",
             lambda w, d: w["overlay"].update(patch_md5="0" * 32), need="overlay built from patch")
    run_case("L4b v23: the overlay built from the v22 job's patch 79ee7d9d", "STAGE 2 FAIL",
             lambda w, d: w["overlay"].update(patch_md5="{OLD}"), need="overlay built from patch")
''', "fixtures_stage2b.py L4b")
    out["tests/fixtures_stage2b.py"] = t.encode()
    t = v22_text("tests/image_dryrun.py")
    t = sub1(t, f'rec.get("patch_md5") == "{OLD}"', f'rec.get("patch_md5") == "{new}"', "image_dryrun.py")
    out["tests/image_dryrun.py"] = t.encode()

    note = (f"# v23: the v2 packet's file (serving/{V2.name}/{{rel}}, md5 {{m}}); v23 changes {{what}}; its ../tests/README.md\n"
            "# is that packet's (superseded expectations).\n")
    rel = "tests/fixtures_cpu.py"
    src = v2_file(rel)
    t = src.decode()
    t = sub1(t, "#!/usr/bin/env python3\n", "#!/usr/bin/env python3\n" + note.format(rel=rel, m=md5(src), what="only its usage path"),
             "fixtures_cpu.py note")
    t = sub1(t, f"serving/{V2.name}/tests/fixtures_cpu.py --tree", f"serving/{P23}/tests/fixtures_cpu.py --tree", "fixtures_cpu.py usage")
    out[rel] = t.encode()
    rel = "tests/prove_device_code.py"
    src = v2_file(rel)
    t = src.decode()
    t = sub1(t, "#!/usr/bin/env python3\n", "#!/usr/bin/env python3\n" + note.format(
        rel=rel, m=md5(src), what="its usage path and reads item 10's record from that packet (V2PKT), not from this one"),
        "prove_device_code.py note")
    t = sub1(t, f"serving/{V2.name}/tests/prove_device_code.py --tree", f"serving/{P23}/tests/prove_device_code.py --tree",
             "prove_device_code.py usage")
    ci = re.search(r"^V2_CI = .*\n", t, re.M)
    if not ci:
        raise SystemExit("REPIN REFUSED: prove_device_code.py has no V2_CI line")
    t = sub1(t, ci.group(0), ci.group(0) + f'V2PKT = REPO / "serving/{V2.name}"  # v23: the packet that holds item 10\'s record and its MD5SUMS\n',
             "prove_device_code.py V2PKT")
    t = sub1(t, '    sums_v2 = md5sums(M0E / "MD5SUMS")\n    cv_b = (M0E / V2_CI).read_bytes()\n',
             '    sums_v2 = md5sums(V2PKT / "MD5SUMS")\n    cv_b = (V2PKT / V2_CI).read_bytes()\n', "prove_device_code.py item 10")
    out[rel] = t.encode()

    out["tools/run_tests_v23.sh"] = runner(new, n_fix).encode()
    out["manifest/proof_dependencies.md5"] = "".join(f"{md5((REPO / f).read_bytes())}  {f}\n" for f in PROOF_DEPS).encode()
    sec0 = (V23 / "tools/prereg_v23_section0.md").read_text()
    for k, v in (("{{NEW}}", new), ("{{NEW8}}", new[:8]), ("{{SIZE}}", f"{len(patch):,}"), ("{{NFIX}}", str(n_fix))):
        sec0 = sec0.replace(k, v)
    if "{{" in sec0:
        raise SystemExit("REPIN REFUSED: an unknown placeholder is left in tools/prereg_v23_section0.md")
    first, rest = (V22 / "PREREG_m0e.md").read_text().split("\n", 1)
    out["PREREG_m0e.md"] = (sec0 + first.replace("# PRE-REGISTRATION: ", "**v22 title:** ") + "\n" + rest).encode()
    first, rest = v22_text("box/operator/SESSION_DIFF.md").split("\n", 1)
    first = sub1(first.replace("M0e v22 job", "M0e v23 job"), ", 79ee7d9d;", f", v2 patch {new[:8]} (79ee7d9d's v2);", "SESSION_DIFF title")
    sec = ("## 23. v23 (v22's CLEAN job re-pinned to the v2 patch, 2026-11-11; NOT RUN)\n\n"
           "- **No session change.** Only the patch and its pins change (PREREG section 0); `session.py`, `remote_preflight.sh`,\n"
           "  `stop_plan.py`, `SYNC_FILES.txt` and every other operator file are v22's bytes (packet path aside). The operator's\n"
           "  `check_pins.sh` takes v23's three seal md5s from REPORT.md as before.\n\n")
    rest = sub1(rest, "## Unchanged (inherited behaviour, the reason it is reused)\n",
                sec + "## Unchanged (inherited behaviour, the reason it is reused)\n", "SESSION_DIFF section")
    rest = sub1(rest, "kept in v14 and v16 to v22 (the two operator-prep lessons", "kept in v14 and v16 to v23 (the two operator-prep lessons",
                "SESSION_DIFF kept-in")
    out["box/operator/SESSION_DIFF.md"] = (first + "\n" + rest).encode()
    return out


def runner(new: str, n_fix: int) -> str:
    """v22's runner, re-pinned: the patch md5, a 79ee7d9d reference tree for the device proof, v2's fixtures count, the
    scorer fixtures' new literals, and the fail-first controls that v22's pins refuse v2 and v23's refuse 79ee7d9d."""
    t = v22_text("tools/run_tests_v22.sh")
    reps = [
        ("# Every offline proof of the v22 box job (v21 + default-deny creation records and the sync list) in one command",
         f"# Every offline proof of the v23 box job (v22 re-pinned to the v2 patch {new[:8]}) in one command"),
        (f"serving/{P23}/tools/run_tests_v22.sh", f"serving/{P23}/tools/run_tests_v23.sh"),
        ('V21="serving/m0e_20261110_v21"', 'V21="serving/m0e_20261110_v21"; V22="serving/m0e_20261110_v22"; RB="serving/m0e_rebase_297e54fd_20261110"'),
        (f"PATCH_MD5={OLD}", f"PATCH_MD5={new}"),
        ('TREE="$WORK/tree"; mkdir "$TREE"', 'TREE="$WORK/tree"; mkdir "$TREE"; TREF="$WORK/tree_79ee7d9d"; mkdir "$TREF"   # v23: the reference tree'),
        ("suite fixtures_cpu '^M0E_FIXTURES 93/93 OK' env OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun \"$PY\" -I -B \"$P/tests/fixtures_cpu.py\" --tree \"$TREE\"",
         f"suite fixtures_cpu '^M0E_FIXTURES {n_fix}/{n_fix} OK' env OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun \"$PY\" -I -B \"$P/tests/fixtures_cpu.py\" --tree \"$TREE\""),
        ('dev/gpurun "$PY" -I -B "$P/tests/prove_device_code.py" --tree "$TREE" --out "$LOG/device_code_proof.json"',
         'dev/gpurun "$PY" -I -B "$P/tests/prove_device_code.py" --tree "$TREE" --ref-tree "$TREF" --out "$LOG/device_code_proof.json"'),
        ("dev/gpurun '$PY' -I -B '$P/tests/prove_device_code.py' --tree '$WORK/tree_cuda1' --out '$WORK/ff_proof.json'",
         "dev/gpurun '$PY' -I -B '$P/tests/prove_device_code.py' --tree '$WORK/tree_cuda1' --ref-tree '$TREF' --out '$WORK/ff_proof.json'"),
        ("suite fixtures_scorer '^M0E_SCORER_FIXTURES 126/126 OK$'", "suite fixtures_scorer '^M0E_SCORER_FIXTURES 127/127 OK$'"),
        ("suite fixtures_stage2b '^M0E_STAGE2B_FIXTURES 115/115 OK$'", "suite fixtures_stage2b '^M0E_STAGE2B_FIXTURES 116/116 OK$'"),
        ("control ff_scorer_fixtures_on_v16_scorer '^FAIL X17a v17: the rebased patch 79ee7d9d'",
         f"control ff_scorer_fixtures_on_v16_scorer '^FAIL X17a v23: the v2 patch {new[:8]}'"),
        ("want=36", "want=43"),
        ('echo "V22_SUITES FAIL"', 'echo "V23_SUITES FAIL"'),
        ('echo "V22_SUITES PASS ($N of $want)"', 'echo "V23_SUITES PASS ($N of $want)"'),
    ]
    for a, b in reps:
        t = sub1(t, a, b, "runner")
    sg = next(ln for ln in t.splitlines() if ln.startswith(': "${SGL_REPO:?'))
    t = sub1(t, sg + "\n", sg + "\n" + ': "${LINT_BIN:?set LINT_BIN to the bin dir of ruff 0.15.1, isort 7.0.0, codespell 2.4.1, clang-format 20.1.7 (the v2 packet runner)}"\n',
             "runner LINT_BIN")
    mk = next(ln for ln in t.splitlines() if ln.startswith("suite make_tree "))
    t = sub1(t, mk + "\n", mk + "\n" + (
        "# v23: the 79ee7d9d tree (the rebase packet's patch, the same 14 files), checked against that packet's tree md5s;\n"
        "# prove_device_code.py --ref-tree compares the build and launch inputs of both trees\n"
        "suite make_tree_ref '^TREE_MD5_OK 14$' bash -c \"bash '$P/tests/make_tree.sh' '$TREF' '$REPO/$RB/patch.diff' && cd '$TREF' "
        "&& md5sum -c --quiet '$REPO/$RB/evidence/tree_m0e.md5' && echo TREE_MD5_OK \\$(wc -l < '$REPO/$RB/evidence/tree_m0e.md5')\"\n"), "runner make_tree_ref")
    t = sub1(t, "suite base_manifests ", (
        "# v23 (Sol's v2 stage-1 review, N1): every file outside this packet that the proofs read, as manifest/proof_dependencies.md5 pins\n"
        "suite proof_dependencies '^PROOF_DEPENDENCIES_OK [0-9]+$' bash -c \"md5sum -c --quiet '$P/manifest/proof_dependencies.md5' "
        "&& echo PROOF_DEPENDENCIES_OK \\$(wc -l < '$P/manifest/proof_dependencies.md5')\"\n"
        "suite base_manifests "), "runner proof_dependencies")
    t = sub1(t, "suite qualify_offline_cli ", (
        f"# v23: the v2 packet's own stage 1, from its own private copy (serving/{V2.name}/{V2_RUNNER}: its 13 suites,\n"
        "# its fixtures, compiled-input record, device proof against a verified 79ee7d9d tree, lint) must pass 13 of 13\n"
        f"mkdir \"$WORK/v2_stage1\"\n"
        f"suite v2_stage1 '^STAGE1_SUITES PASS \\(13 of 13\\)$' env SGL_REPO=\"$SGL_REPO\" LINT_BIN=\"$LINT_BIN\" PY=\"$PY\" bash \"serving/{V2.name}/{V2_RUNNER}\" \"$WORK/v2_stage1\" \"$LOG/v2_stage1\"\n"
        "suite qualify_offline_cli "), "runner v2_stage1")
    anchor = "control ff_proof_one_cuda_byte "
    t = sub1(t, anchor, (
        f"# v23: v22's pins refuse the v2 patch and v23's refuse 79ee7d9d: the scorers (their run-identity literals, X17a and P0;\n"
        f"# the same runs show X17c / L4b, 79ee7d9d refused by v23, accepted by v22) and the launcher's tree md5s\n"
        f"control ff_v22_scorer_refuses_v2 '^FAIL X17a v23: the v2 patch {new[:8]}' env M0E_SCORER_PACKET=\"$V22\" python3 -I -B \"$P/tests/fixtures_scorer.py\"\n"
        "control ff_v22_stage2b_scorer_refuses_v2 '^FAIL P0 a complete clean run' env M0E_SCORER_PACKET=\"$V22\" python3 -I -B \"$P/tests/fixtures_stage2b.py\"\n"
        "control ff_v22_tree_md5_refuses_v2_tree 'FAILED' bash -c \"cd '$TREE' && md5sum -c --quiet '$REPO/$V22/manifest/tree_m0e.md5'\"\n"
        "control ff_v23_tree_md5_refuses_79ee7d9d_tree 'FAILED' bash -c \"cd '$TREF' && md5sum -c --quiet '$REPO/$P/manifest/tree_m0e.md5'\"\n"
        + anchor), "runner controls")
    return t


def main() -> int:
    write = "--write" in sys.argv[1:]
    diffs = []
    for rel, b in expected().items():
        p = V23 / rel
        if not p.exists() or p.read_bytes() != b:
            diffs.append(rel)
            if write:
                p.write_bytes(b)
                if rel.endswith(".sh"):
                    p.chmod(0o755)
    print(("wrote " if write else "differ: ") + (", ".join(diffs) if diffs else "nothing"))
    return 0 if write or not diffs else 1


if __name__ == "__main__":
    sys.exit(main())
