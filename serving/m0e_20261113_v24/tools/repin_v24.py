#!/usr/bin/env python3
"""The mechanical re-pin of the v23 box job (v2c 75f5bab8) to the v2d patch (stdlib only), from the repo root:

  python3 -I -B serving/m0e_20261113_v24/tools/repin_v24.py [--write]

v24 = v23 (serving/m0e_20261111_v23, sealed a78453c2 / 83b14be3 / c0b63083; CLEAN on the H200 on 2026-11-11 23:54-00:07 UTC:
STAGE 2 PASS and STAGE 3 PASS for v2c 75f5bab8) with its patch replaced by the v2d packet's (serving/m0e_v2d_20261113: v2c
plus the host-only allocator-fragmentation fix of dev/research/memory_gap_v2c_20261113/DECISION_fable.md; the same
compiled CUDA). Every file this re-pin writes is computed here from read-only inputs, so a later v2d byte change is
re-pinned by running this again (--write), then the runner, then tools/seal_v24.py, which checks every file below against
expected() byte for byte:
- v23's sealed file, its packet path read as v24's (the base of every re-pinned file; v23's MD5SUMS_m0e must verify);
- the v2d packet: patch.diff and its md5 (NEW, read here, never typed), evidence/tree_v2d.md5, tests/fixtures_cpu.py,
  tests/prove_device_code.py, tools/run_tests_v2d.sh and its stage-1 fixture count (evidence/stage1/suites/
  fixtures_cpu.log), each first matched against the v2d packet's MD5SUMS;
- v2c's patch.diff and evidence/tree_v2c.md5 (the memory part's positive-control arm), matched against v2c's MD5SUMS;
- OLD, 75f5bab8, the patch v23 pins.
It also writes manifest/proof_dependencies.md5 (v23's list extended with what v2d's proof, fixtures and stage-1 runner
read), manifest/v2c_patch.diff and manifest/tree_v2c.md5 (the v2c arm's tree on the box), and PREREG_m0e.md's section 0
(tools/prereg_v24_section0.md with the md5s filled in) ahead of v23's text. The memory part (box/mem_probe.py,
box/mem_report.py, its fetch plan, the launcher's memory section) and the budget change (stop_plan.py LAUNCH_WINDOW,
IMG_PULL) are written by hand and recorded in tools/v23_to_v24.diff, which tools/seal_v24.py checks.
Without --write it prints what would change and exits 1 if anything differs from the files on disk.
"""
import hashlib
import re
import sys
from pathlib import Path

V24 = Path(__file__).resolve().parents[1]
REPO = V24.parents[1]
V23 = REPO / "serving/m0e_20261111_v23"
V2 = REPO / "serving/m0e_v2d_20261113"
V2C = REPO / "serving/m0e_v2c_20261111"
V2_TREE = "evidence/tree_v2d.md5"
V2_RUNNER = "tools/run_tests_v2d.sh"
V2_CI = "evidence/compiled_input_rebase_vs_v2d.json"
OLD = "75f5bab8c5508f7b3e2645d2ce5fa42a"
P23, P24 = "m0e_20261111_v23", "m0e_20261113_v24"
# every file outside this packet that the offline proofs read (v23's list, plus what v2d's proof, fixtures and stage-1
# runner read: its packet's records and inputs, v2c's patch and tree md5s, the gate library and the L59 record)
PROOF_DEPS = [
    *(f"serving/{V2.name}/{f}" for f in ("MD5SUMS", "patch.diff", V2_TREE, V2_CI, "evidence/stage1/suites/fixtures_cpu.log",
                                         "tests/fixtures_cpu.py", "tests/prove_device_code.py", "tests/replay_alloc_gpu.py",
                                         V2_RUNNER, "tools/negative_controls_v2d.sh", "tools/prove_compiled_input.py")),
    "serving/m0e_v2c_20261111/MD5SUMS", "serving/m0e_v2c_20261111/patch.diff", "serving/m0e_v2c_20261111/evidence/tree_v2c.md5",
    "serving/m0e_v2_20261111/patch.diff", "serving/m0e_v2b_20261111/patch.diff",
    "serving/release_m0d_20261104/patch.diff",
    "serving/m0_20261104_gate/box/gate_lib.py",
    "h200/results/gate_20261104T190317Z/raw_results/03_measure/run/items/L59.r2.json",
    "problems/moe_w4a16/pubbase_20261102/keell/LICENSE", "problems/moe_w4a16/pubbase_20261102/keell/MD5SUMS",
    "serving/m0e_rebase_297e54fd_20261110/MD5SUMS", "serving/m0e_rebase_297e54fd_20261110/patch.diff",
    "serving/m0e_rebase_297e54fd_20261110/evidence/tree_m0e.md5", "serving/m0e_rebase_297e54fd_20261110/evidence/compiled_input_v4_vs_rebase.json",
    "serving/m0e_reshape_20261109_v4/MD5SUMS", "serving/m0e_reshape_20261109_v4/evidence/compiled_input_v3_vs_v4.json",
    "serving/m0e_reshape_20261109_v3/MD5SUMS", "serving/m0e_reshape_20261109_v3/evidence/sass/cmp_v3_vs_v2.json",
    "serving/m0e_reshape_20261109_v2/MD5SUMS", "serving/m0e_reshape_20261109_v2/evidence/sass/cmp_v2_vs_original.json",
    "problems/moe_w4a16/pubbase_20261102/keell/NOTICE", "problems/moe_w4a16/pubbase_20261102/keell/cand_keell_orig.py",
]


# inputs of the v2d stage 1 that exist only in some versions of that packet: pinned when its runner names them or its
# MD5SUMS lists them (its MD5SUMS, pinned above, covers every file of the packet itself)
EXTRA_DEPS = [f"serving/{V2.name}/tools/companion_cpu.sh", "serving/m0e_20261112_ev4/MD5SUMS_ev1"]


def pkt_sums(pkt: Path) -> dict:
    return {f.removeprefix("./"): h for h, f in (ln.split("  ", 1) for ln in (pkt / "MD5SUMS").read_text().splitlines() if "  " in ln)}


def md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def pkt_file(pkt: Path, rel: str) -> bytes:
    """A file of a source packet, matched against that packet's MD5SUMS (its builder's seal)."""
    sums = {f.removeprefix("./"): h for h, f in (ln.split("  ", 1) for ln in (pkt / "MD5SUMS").read_text().splitlines() if "  " in ln)}
    b = (pkt / rel).read_bytes()
    if sums.get(rel) != md5(b):
        raise SystemExit(f"REPIN REFUSED: {pkt.name}/{rel} is not the md5 its MD5SUMS lists")
    return b


def v23_text(rel: str) -> str:
    sums = {f.removeprefix("./"): h for h, f in (ln.split("  ", 1) for ln in (V23 / "MD5SUMS_m0e").read_text().splitlines())}
    b = (V23 / rel).read_bytes()
    if sums.get(rel) != md5(b):
        raise SystemExit(f"REPIN REFUSED: v23's {rel} is not its sealed bytes")
    return b.decode().replace(P23, P24)


def sub1(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"REPIN REFUSED: {what}: the anchor occurs {text.count(old)} times, not once: {old[:80]!r}")
    return text.replace(old, new)


def expected() -> dict:
    """{packet-relative path: bytes} of every file the re-pin writes."""
    patch = pkt_file(V2, "patch.diff")
    new = md5(patch)
    m = re.search(r"^M0E_FIXTURES (\d+)/\1 OK", pkt_file(V2, "evidence/stage1/suites/fixtures_cpu.log").decode(), re.M)
    if not m:
        raise SystemExit("REPIN REFUSED: the v2d stage-1 fixtures_cpu.log has no complete M0E_FIXTURES n/n OK line")
    n_fix = int(m.group(1))
    out = {"patch.diff": patch, "manifest/tree_m0e.md5": pkt_file(V2, V2_TREE)}
    v2_runner = pkt_file(V2, V2_RUNNER).decode()   # the v2d packet's own stage-1 runner, which run_tests_v24.sh calls
    m = re.findall(r'^echo "STAGE1_SUITES PASS \((\d+) of (\d+)\)"', v2_runner, re.M)
    if len(m) != 1 or m[0][0] != m[0][1]:
        raise SystemExit("REPIN REFUSED: the v2d stage-1 runner has no single 'STAGE1_SUITES PASS (n of n)' line")
    n_v2 = int(m[0][0])
    tree_lines = [ln.split("  ", 1)[1] for ln in out["manifest/tree_m0e.md5"].decode().splitlines()]
    if tree_lines != [ln.split("  ", 1)[1] for ln in v23_text("manifest/tree_m0e.md5").splitlines()]:
        raise SystemExit("REPIN REFUSED: the v2d tree md5s do not list v23's 14 files in v23's order")
    v2c_patch = pkt_file(V2C, "patch.diff")
    if md5(v2c_patch) != OLD:
        raise SystemExit("REPIN REFUSED: v2c's patch is not 75f5bab8")
    out["manifest/v2c_patch.diff"] = v2c_patch
    out["manifest/tree_v2c.md5"] = pkt_file(V2C, "evidence/tree_v2c.md5")

    t = v23_text("box/m0e_score.py")
    t = sub1(t, f'EXPECTED_PATCH_MD5 = "{OLD}"  # v23: the v2 patch (79ee7d9d with host-side changes only; CUDA text unchanged)',
             f'EXPECTED_PATCH_MD5 = "{new}"  # v24: the v2d patch (v2c + the allocator fix; host-side only, CUDA text unchanged)',
             "m0e_score.py")
    out["box/m0e_score.py"] = t.encode()
    t = v23_text("box/stage2b_score.py")
    t = sub1(t, f'PATCH_MD5 = "{OLD}"   # v23: the v2 patch (79ee7d9d with host-side changes only)',
             f'PATCH_MD5 = "{new}"   # v24: the v2d patch (v2c + the allocator fix; host-side only)', "stage2b_score.py")
    out["box/stage2b_score.py"] = t.encode()

    t = v23_text("tests/fixtures_scorer.py")
    t = sub1(t, f'    case("X17a v23: the v2 patch 75f5bab8 as the run identity (literal)", "PASS", patch_md5="{OLD}")\n',
             f'    case("X17a v24: the v2d patch {new[:8]} as the run identity (literal)", "PASS", patch_md5="{new}")\n',
             "fixtures_scorer.py X17a")
    t = sub1(t, '    case("X17c v23: the v22 job\'s patch 79ee7d9d (stages 2-3 PASS, not this job\'s) as the run identity", "INVALID", patch_md5="79ee7d9d931d8658f699fa49fed5a5e9")\n',
             '    case("X17c v23: the v22 job\'s patch 79ee7d9d (stages 2-3 PASS, not this job\'s) as the run identity", "INVALID", patch_md5="79ee7d9d931d8658f699fa49fed5a5e9")\n'
             f'    case("X17d v24: the v23 job\'s patch 75f5bab8 (v2c; stages 2-3 PASS, not this job\'s) as the run identity", "INVALID", patch_md5="{OLD}")\n',
             "fixtures_scorer.py X17d")
    out["tests/fixtures_scorer.py"] = t.encode()
    t = v23_text("tests/fixtures_stage2b.py")
    t = sub1(t, f'"patch_md5": "{OLD}", "compare_errors"', f'"patch_md5": "{new}", "compare_errors"', "fixtures_stage2b.py P0")
    t = sub1(t, '''    run_case("L4b v23: the overlay built from the v22 job's patch 79ee7d9d", "STAGE 2 FAIL",
             lambda w, d: w["overlay"].update(patch_md5="79ee7d9d931d8658f699fa49fed5a5e9"), need="overlay built from patch")
''', f'''    run_case("L4b v23: the overlay built from the v22 job's patch 79ee7d9d", "STAGE 2 FAIL",
             lambda w, d: w["overlay"].update(patch_md5="79ee7d9d931d8658f699fa49fed5a5e9"), need="overlay built from patch")
    run_case("L4c v24: the overlay built from the v23 job's patch 75f5bab8 (v2c)", "STAGE 2 FAIL",
             lambda w, d: w["overlay"].update(patch_md5="{OLD}"), need="overlay built from patch")
''', "fixtures_stage2b.py L4c")
    out["tests/fixtures_stage2b.py"] = t.encode()
    t = v23_text("tests/image_dryrun.py")
    t = sub1(t, f'rec.get("patch_md5") == "{OLD}"', f'rec.get("patch_md5") == "{new}"', "image_dryrun.py")
    out["tests/image_dryrun.py"] = t.encode()

    note = (f"# v24: the v2d packet's file (serving/{V2.name}/{{rel}}, md5 {{m}}); v24 changes {{what}}; its ../tests/README.md\n"
            "# is that packet's.\n")
    rel = "tests/fixtures_cpu.py"
    src = pkt_file(V2, rel)
    t = src.decode()
    t = sub1(t, "#!/usr/bin/env python3\n", "#!/usr/bin/env python3\n" + note.format(rel=rel, m=md5(src), what="only its usage path"),
             "fixtures_cpu.py note")
    t = sub1(t, f"serving/{V2.name}/tests/fixtures_cpu.py --tree", f"serving/{P24}/tests/fixtures_cpu.py --tree", "fixtures_cpu.py usage")
    out[rel] = t.encode()
    rel = "tests/prove_device_code.py"
    src = pkt_file(V2, rel)
    t = src.decode()
    t = sub1(t, "#!/usr/bin/env python3\n", "#!/usr/bin/env python3\n" + note.format(
        rel=rel, m=md5(src), what="its usage path and reads item 10's record from that packet (V2PKT), not from this one"),
        "prove_device_code.py note")
    t = sub1(t, f"serving/{V2.name}/tests/prove_device_code.py --tree", f"serving/{P24}/tests/prove_device_code.py --tree",
             "prove_device_code.py usage")
    ci = re.search(r"^V2_CI = .*\n", t, re.M)
    if not ci:
        raise SystemExit("REPIN REFUSED: prove_device_code.py has no V2_CI line")
    t = sub1(t, ci.group(0), ci.group(0) + f'V2PKT = REPO / "serving/{V2.name}"  # v24: the packet that holds item 10\'s record and its MD5SUMS\n',
             "prove_device_code.py V2PKT")
    t = sub1(t, '    sums_v2 = md5sums(M0E / "MD5SUMS")\n    cv_b = (M0E / V2_CI).read_bytes()\n',
             '    sums_v2 = md5sums(V2PKT / "MD5SUMS")\n    cv_b = (V2PKT / V2_CI).read_bytes()\n', "prove_device_code.py item 10")
    out[rel] = t.encode()

    out["tools/run_tests_v24.sh"] = runner(new, n_fix, n_v2).encode()
    deps = PROOF_DEPS + [f for f in EXTRA_DEPS if f in v2_runner or f.removeprefix(f"serving/{V2.name}/") in pkt_sums(V2)]
    out["manifest/proof_dependencies.md5"] = "".join(f"{md5((REPO / f).read_bytes())}  {f}\n" for f in deps).encode()
    sec0 = (V24 / "tools/prereg_v24_section0.md").read_text()
    for k, v in (("{{NEW}}", new), ("{{NEW8}}", new[:8]), ("{{SIZE}}", f"{len(patch):,}"), ("{{NFIX}}", str(n_fix)),
                 ("{{V2N}}", str(n_v2))):
        sec0 = sec0.replace(k, v)
    if "{{" in sec0:
        raise SystemExit("REPIN REFUSED: an unknown placeholder is left in tools/prereg_v24_section0.md")
    out["PREREG_m0e.md"] = (sec0 + "\n---\n\n## v23's pre-registration (kept as written; section 0 above supersedes it where they differ)\n\n"
                            + v23_text("PREREG_m0e.md")).encode()
    return out


def runner(new: str, n_fix: int, n_v2: int) -> str:
    """v23's runner, re-pinned: the patch md5, v2d's fixtures count, the scorer fixtures' new literals (one case more each),
    v2d's own stage 1 (n_v2 of n_v2, its runner's own count), the fail-first controls that v23's pins refuse v2d and v24's refuse v2c, the budget's new
    numbers, and the memory part's suites."""
    t = v23_text("tools/run_tests_v23.sh")
    reps = [
        ("# Every offline proof of the v23 box job (v22 re-pinned to the v2 patch 75f5bab8) in one command",
         f"# Every offline proof of the v24 box job (v23 re-pinned to the v2d patch {new[:8]}, plus the memory part) in one command"),
        (f"serving/{P24}/tools/run_tests_v23.sh", f"serving/{P24}/tools/run_tests_v24.sh"),
        ('V22="serving/m0e_20261110_v22"; RB="serving/m0e_rebase_297e54fd_20261110"',
         'V22="serving/m0e_20261110_v22"; V23="serving/m0e_20261111_v23"; RB="serving/m0e_rebase_297e54fd_20261110"'),
        (f"PATCH_MD5={OLD}", f"PATCH_MD5={new}"),
        ("suite fixtures_cpu '^M0E_FIXTURES 112/112 OK'", f"suite fixtures_cpu '^M0E_FIXTURES {n_fix}/{n_fix} OK'"),
        ("suite fixtures_scorer '^M0E_SCORER_FIXTURES 127/127 OK$'", "suite fixtures_scorer '^M0E_SCORER_FIXTURES 128/128 OK$'"),
        ("suite fixtures_stage2b '^M0E_STAGE2B_FIXTURES 116/116 OK$'", "suite fixtures_stage2b '^M0E_STAGE2B_FIXTURES 117/117 OK$'"),
        ("control ff_scorer_fixtures_on_v16_scorer '^FAIL X17a v23: the v2 patch 75f5bab8'",
         f"control ff_scorer_fixtures_on_v16_scorer '^FAIL X17a v24: the v2d patch {new[:8]}'"),
        ("control ff_v22_scorer_refuses_v2 '^FAIL X17a v23: the v2 patch 75f5bab8'",
         f"control ff_v22_scorer_refuses_v2 '^FAIL X17a v24: the v2d patch {new[:8]}'"),
        ("suite v2_stage1 '^STAGE1_SUITES PASS \\(13 of 13\\)$'", f"suite v2_stage1 '^STAGE1_SUITES PASS \\({n_v2} of {n_v2}\\)$'"),
        ("suite dryrun_flow '^M0E_FLOW_DRYRUN 29/29 OK$'", "suite dryrun_flow '^M0E_FLOW_DRYRUN 30/30 OK$'"),
        ('echo "V23_SUITES FAIL"', 'echo "V24_SUITES FAIL"'),
        ('echo "V23_SUITES PASS ($N of $want)"', 'echo "V24_SUITES PASS ($N of $want)"'),
    ]
    for a, b in reps:
        t = sub1(t, a, b, "runner")
    t = t.replace("serving/m0e_v2c_20261111/tools/run_tests_v2c.sh", f"serving/{V2.name}/{V2_RUNNER}")
    if f"serving/{V2.name}/{V2_RUNNER}" not in t:
        raise SystemExit("REPIN REFUSED: runner: the v2 stage-1 runner path was not replaced")
    t = t.replace("# v23: the v2 packet's own stage 1, from its own private copy (serving/m0e_v2c_20261111/tools/run_tests_v2c.sh: its 13 suites,",
                  f"# v24: the v2d packet's own stage 1, from its own private copy (serving/{V2.name}/{V2_RUNNER}: its {n_v2} suites, two of them on")
    t = t.replace("# its fixtures, compiled-input record, device proof against a verified 79ee7d9d tree, lint) must pass 13 of 13",
                  f"# this PC's GPU through dev/gpurun: M4 on v2d and on v2c; its fixtures, compiled-input record, device proof) must pass {n_v2} of {n_v2}")
    anchor = "control ff_proof_one_cuda_byte "
    t = sub1(t, anchor, (
        f"# v24: v23's pins refuse the v2d patch and v24's refuse v2c: the scorers (X17a and P0; the same runs show X17d / L4c,\n"
        f"# v2c refused by v24, accepted by v23) and the launcher's tree md5s both ways\n"
        f"control ff_v23_scorer_refuses_v2d '^FAIL X17a v24: the v2d patch {new[:8]}' env M0E_SCORER_PACKET=\"$V23\" python3 -I -B \"$P/tests/fixtures_scorer.py\"\n"
        "control ff_v23_stage2b_scorer_refuses_v2d '^FAIL P0 a complete clean run' env M0E_SCORER_PACKET=\"$V23\" python3 -I -B \"$P/tests/fixtures_stage2b.py\"\n"
        "control ff_v23_tree_md5_refuses_v2d_tree 'FAILED' bash -c \"cd '$TREE' && md5sum -c --quiet '$REPO/$V23/manifest/tree_m0e.md5'\"\n"
        "control ff_v24_tree_md5_refuses_v2c_tree 'FAILED' bash -c \"cd '$TREE_V2C' && md5sum -c --quiet '$REPO/$P/manifest/tree_m0e.md5'\"\n"
        + anchor), "runner controls")
    mk = next(ln for ln in t.splitlines() if ln.startswith("suite make_tree "))
    t = sub1(t, mk + "\n", mk + "\n" + (
        "# v24: the v2c tree (the memory part's positive-control arm), from manifest/v2c_patch.diff, against manifest/tree_v2c.md5\n"
        "TREE_V2C=\"$WORK/tree_v2c\"; mkdir \"$TREE_V2C\"\n"
        "suite make_tree_v2c '^TREE_MD5_OK 14$' bash -c \"bash '$P/tests/make_tree.sh' '$TREE_V2C' '$P/manifest/v2c_patch.diff' && cd '$TREE_V2C' "
        "&& md5sum -c --quiet '$REPO/$P/manifest/tree_v2c.md5' && echo TREE_MD5_OK \\$(wc -l < '$REPO/$P/manifest/tree_v2c.md5')\"\n"), "runner make_tree_v2c")
    q = next(ln for ln in t.splitlines() if ln.startswith("suite qualify_offline_cli "))
    t = sub1(t, q + "\n", q + "\n" + (
        "# v24: the memory part (report only): its fetch plan, its report's fixtures and mutation test, the launcher's memory\n"
        "# section under stubs, and the probe's three arms on this PC's GPU (sm_120: plumbing, not the fast path)\n"
        "suite mem_plan_regenerates '^fetch_plan_mem.json matches the generator$' python3 -I -B \"$P/tools/make_plan_mem.py\" --check\n"
        "suite fixtures_mem_report '^M0E_MEM_REPORT_FIXTURES [0-9]+/[0-9]+ OK$' python3 -I -B \"$P/tests/fixtures_mem_report.py\"\n"
        "suite mutation_mem_report '^M0E_MEM_REPORT_MUTATION OK: [0-9]+ mutants, 0 false PASS, 0 crashes$' python3 -I -B \"$P/tests/mutation_mem_report.py\"\n"
        "suite test_mem_section '^M0E_MEM_SECTION_TESTS [0-9]+/[0-9]+ OK$' python3 -I -B \"$P/tests/test_mem_section.py\"\n"
        "memok mem_dryrun_local\n"
        "suite mem_dryrun_local '^MEM_DRYRUN_LOCAL OK' env -u CUDA_VISIBLE_DEVICES OKC_MEM=6G dev/gpurun \"$PY\" -I -B \"$P/tests/mem_dryrun_local.py\" --base \"$BASEPKG\" "
        "--v2c-tree \"$TREE_V2C\" --v2d-tree \"$TREE\" --out \"$WORK/memdry\"\n"), "runner memory suites")
    t = re.sub(r"^want=43$", "want=__WANT__", t, count=1, flags=re.M)
    n = sum(1 for ln in t.splitlines() if ln.startswith(("suite ", "control ")))
    return t.replace("want=__WANT__", f"want={n}")


def main() -> int:
    write = "--write" in sys.argv[1:]
    diffs = []
    for rel, b in expected().items():
        p = V24 / rel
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
