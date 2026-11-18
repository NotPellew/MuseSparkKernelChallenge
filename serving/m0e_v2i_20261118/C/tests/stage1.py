"""Run the private v2g suite on B. Two old CUDA identity tests also run on A."""
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pins import A, B, PKG, REPO, TESTS, added_source, digest, load, patch_parts

S = Path(os.environ["DEV_JOB_SCRATCH"])
PARENT = REPO / "serving/m0e_v2g_20261116"
PINS = load()
assert digest((S / "base.tgz").read_bytes(), "sha256") == "585180253713ecc350880d30b8335bbfd8e203256121bfe571c9270f5a501591"


def replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"expected one instance of {before!r}, found {text.count(before)}")
    return text.replace(before, after)


def edit(path, before, after):
    path.write_text(replace(path.read_text(), before, after))


def pin_dryrun(v):
    # Only this copy of the CPU dry-run scores the new code. Leave the old
    # scorer pins used in the independent ancestor proof unchanged.
    p = v / "tests/dryrun_probe_cpu.py"
    anchor = "    import m0e_score as SC  # noqa: E402"
    fix = anchor + f"\n    SC.CUDA_SHA256 = {PINS['cuda_sha256']!r}\n    SC.CUDA_SHA1_TAG = {PINS['cuda_tag']!r}"
    if fix not in p.read_text():
        edit(p, anchor, fix)


def adapt(private):
    v = private / "serving" / PARENT.name
    for name in [PARENT.name, "m0e_v2e_20261114", "m0e_v2d_20261113", "m0e_rebase_297e54fd_20261110"]:
        path = private / "serving" / name / "tests/make_tree.sh"
        lines = path.read_text().splitlines(True)
        idx, = [i for i, t in enumerate(lines) if 'git -C "$SGL_REPO" rev-parse' in t]
        lines[idx] = ""
        idx, = [i for i, t in enumerate(lines) if 'git -C "$SGL_REPO" archive' in t]
        lines[idx] = 'tar xzf "$SGL_ARCHIVE" --strip-components=1 -C "$OUT"\n'
        path.write_text("".join(lines))
    pin_dryrun(v)
    p = v / "tests/make_tree.sh"
    edit(p, "$P/runner.py\n", "$P/route_plan.py\n$P/runner.py\n$P/csrc/wgs_grouped.cu\n")
    (v / "patch.diff").write_bytes((B / "patch.diff").read_bytes())
    hashes = PINS["tree"]
    (v / "evidence/tree_v2g.md5").write_text("".join(f"{h}  {f}\n" for f, h in sorted(hashes.items())))
    # T5 pins two bytestrings for each intentionally changed v2e file. A
    # further comment, including NG7, still fails. Everything else is equal.
    ref_hashes = {p: h for h, p in (t.split("  ", 1) for t in (
        private / "serving/m0e_v2e_20261114/evidence/tree_v2e.md5").read_text().splitlines())}
    pairs = {p: (h, ref_hashes[p]) for p, h in hashes.items()
             if p.startswith(PKG + "/") and p in ref_hashes and h != ref_hashes[p]}
    p = v / "tests/identity_cpu.py"
    edit(p, "if md5(tree / f) != md5(ref / f)",
         f"if not ((md5(tree / f), md5(ref / f)) == {pairs!r}[f] if f in {pairs!r} else md5(tree / f) == md5(ref / f))")
    p = v / "tests/regroup_cpu.py"
    edit(p, "== sums[f] for f in csrc", f"== {hashes!r}[f] for f in csrc")
    edit(p, "the five csrc files are byte-identical to v2d's (evidence/tree_v2d.md5 of the v2d packet)",
         "all five inherited csrc files match B's exact source pins")
    p = v / "tools/lint_v2.sh"
    edit(p, "$PKG/finalize.py $PKG/packing.py", "$PKG/route_plan.py $PKG/finalize.py $PKG/packing.py")
    edit(p, '$PKG/csrc/wgs_pipeline.cuh"', '$PKG/csrc/wgs_pipeline.cuh $PKG/csrc/wgs_grouped.cu"')
    # C adds one declaration before the inherited ue variable. Keep all three
    # exact codespell diagnostics and verify the two original lines verbatim.
    pathname = PKG + "/csrc/wgs_pipeline.cuh"
    before = added_source(patch_parts(A / "B/patch.diff")[pathname]).splitlines()
    after = added_source(patch_parts(B / "patch.diff")[pathname]).splitlines()
    assert before[204:206] == after[205:207] and all(b"ue" in row for row in before[204:206])
    text = p.read_text()
    assert text.count("wgs_pipeline.cuh:205: ue ==>") == 1 and text.count("wgs_pipeline.cuh:206: ue ==>") == 2
    p.write_text(text.replace("wgs_pipeline.cuh:206: ue ==>", "wgs_pipeline.cuh:207: ue ==>")
                 .replace("wgs_pipeline.cuh:205: ue ==>", "wgs_pipeline.cuh:206: ue ==>"))
    # Add the grouped ABI to the existing arithmetic stand-in, and check the
    # grouped ABI actually ran during each capture replay. Original checks of
    # segment count, eager equality and alternating inputs are unchanged.
    standin = v / "tests/standin_wgs.py"
    standin.write_text(standin.read_text() + "\n" + (TESTS / "standin.py").read_text()
                       + "\nStandInExt.wgs_grouped_forward = wgs_grouped_forward\n")
    p = v / "tests/node_image.py"
    edit(p, 'all(set(L["jobs"]) == {64} and L["local_slot0"] for L in ext.launches)',
         'len(ext.launches) == 36 and all(L["grouped"] and all(job == 64 for job in L["jobs"]) for L in ext.launches) and sum(L["tiles"] > 0 for L in ext.launches) == 9')
    p = v / "tests/replay_alloc_gpu.py"
    edit(p, '__name__ = "replay_stand_in"', '__name__ = "replay_stand_in"\n        wgs_grouped_forward = staticmethod(standin.wgs_grouped_forward)')
    # Retain the original full identity proof on A's actual compiled files.
    # The new proof binds B's compiler arguments, source md5s and ABI.
    tree_a = private / "ancestor_A"
    a_hashes = {p: h for h, p in (t.split("  ", 1) for t in (A / "evidence/tree.md5").read_text().splitlines())}
    for rel, part in patch_parts(A / "patch.diff").items():
        if rel.startswith(PKG + "/"):
            dest = tree_a / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = added_source(part)
            assert digest(data) == a_hashes[rel]
            dest.write_bytes(data)
    print("B_ADAPTER_OK", flush=True)


def run():
    name = os.environ.get("V2I_STAGE_DIR", "stage1")
    work = S / name
    log = B / "evidence" / name
    work.mkdir()
    log.mkdir()
    runner = (PARENT / "tools/run_tests_v2g.sh").read_text()
    runner = replace(runner, 'SRC="$(cd "$(dirname "$0")/../../.." && pwd)"', 'SRC="$V2I_REPO"')
    runner = replace(runner, "PATCH_MD5=b74ab50871dffaa5ac1d7f9aef3d05f4", "PATCH_MD5=" + PINS["md5"])
    runner = replace(runner, "PATCH_SIZE=191520", f"PATCH_SIZE={(B / 'patch.diff').stat().st_size}")
    runner = replace(runner, "suite copy '^COPY_OK$' copy", """suite copy '^COPY_OK$' copy
((FAILED == 0)) || exit 1
python3 -I -B "$V2I_ADAPTER" "$R" || exit 1""")
    runner = replace(runner, "^TREE_MD5_OK 18$", f"^TREE_MD5_OK {len(PINS['tree'])}$")
    runner = replace(runner, "suite compiled_input ", "suite ancestor_compiled_input ")
    runner = replace(runner, """'$TR' '$TV' '$LOG/compiled_input_rebase_vs_v2g.json'""",
                     """'$TR' '$R/ancestor_A' '$LOG/compiled_input_rebase_vs_v2g.json'""")
    runner = replace(runner, "suite prove_device_code ", "suite ancestor_device_identity ")
    runner = replace(runner, '--tree "$TV" --ref-tree "$TR" --out "$LOG/device_code_proof.json"',
                     '--tree "$R/ancestor_A" --ref-tree "$TR" --out "$LOG/ancestor_device_code.json"\n'
                     'suite b_compiler_inputs \'^ "verdict": "PINNED",\' env OKC_NOLOCK=1 OKC_MEM=6G dev/gpurun "$PY" -I -B "$V2I_PROOF" --tree "$TV" --ref-tree "$TR" --out "$LOG/b_compiler_inputs.json"')
    runner = replace(runner, '[[ $n == 31 ]]', '[[ $n == 32 ]]').replace("of 31", "of 32").replace("PASS (31 of 32)", "PASS (32 of 32)")
    script = S / (name + "_suites.sh")
    script.write_text(runner)
    os.environ.update(V2I_REPO=str(REPO), V2I_ADAPTER=str(TESTS / "stage1.py"), V2I_PROOF=str(TESTS / "source_proof.py"),
                      SGL_REPO=str(S / "base"), SGL_ARCHIVE=str(S / "base.tgz"), LINT_BIN=str(S / "lint/bin"))
    subprocess.run(["bash", str(script), str(work), str(log)], check=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    elif sys.argv[1] == "--pin-dryrun" and len(sys.argv) == 3:
        pin_dryrun(Path(sys.argv[2]))
    else:
        adapt(Path(sys.argv[1]))
