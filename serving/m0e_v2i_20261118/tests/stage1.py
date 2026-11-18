"""Run the v2g-r1 stage 1 harness on v2i, materializing all inputs privately."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys

packet = Path(__file__).resolve().parents[1]
repo = packet.parents[1]
parent = repo / "serving/m0e_v2g_20261116"
s = Path(os.environ["DEV_JOB_SCRATCH"])
digest = "fcaab758fcb8a0f8a6a2bd56aabc2bee"
assert hashlib.md5((packet / "patch.diff").read_bytes()).hexdigest() == digest
assert hashlib.sha256((s / "base.tgz").read_bytes()).hexdigest() == "585180253713ecc350880d30b8335bbfd8e203256121bfe571c9270f5a501591"

def replace(text, before, after):
    assert text.count(before) == 1, before
    return text.replace(before, after)

if len(sys.argv) == 2:
    private = Path(sys.argv[1])
    v = private / "serving" / parent.name
    for name in [parent.name, "m0e_v2e_20261114", "m0e_v2d_20261113", "m0e_rebase_297e54fd_20261110"]:
        path = private / "serving" / name / "tests/make_tree.sh"
        lines = path.read_text().splitlines(True)
        idx, = [i for i, t in enumerate(lines) if 'git -C "$SGL_REPO" rev-parse' in t]
        lines[idx] = ''
        idx, = [i for i, t in enumerate(lines) if 'git -C "$SGL_REPO" archive' in t]
        lines[idx] = 'tar xzf "$SGL_ARCHIVE" --strip-components=1 -C "$OUT"\n'
        text = ''.join(lines)
        if name == parent.name:
            text = replace(text, '$P/runner.py\n', '$P/route_plan.py\n$P/runner.py\n')
        path.write_text(text)
    (v / 'patch.diff').write_bytes((packet / 'patch.diff').read_bytes())
    (v / 'evidence/tree_v2g.md5').write_bytes((packet / 'evidence/tree.md5').read_bytes())
    # Historical identity assertion covers 15 files including the intentionally
    # changed runner. Pin both runner revisions and retain byte equality for
    # all 14 others. NG7 still catches a one-comment change to the runner.
    p = v / 'tests/identity_cpu.py'
    p.write_text(replace(p.read_text(), 'if md5(tree / f) != md5(ref / f)', '''if not (
        (md5(tree / f), md5(ref / f)) == ("a82ac7587999b40b7978570333666383", "dd8937c2bb16545290bf92c070ee13cf")
        if f.endswith("/muse_spark_wgs/runner.py") else md5(tree / f) == md5(ref / f))''').replace("to the v2e tree's", "to the v2e tree's except for the pinned v2i planner integration"))
    p = v / 'tools/lint_v2.sh'
    p.write_text(replace(p.read_text(), '$PKG/finalize.py $PKG/packing.py', '$PKG/route_plan.py $PKG/finalize.py $PKG/packing.py'))
    print('V2I_ADAPTER_OK', flush=True)
    sys.exit(0)

# The immutable parent manifest is checked by copy() before the adapter runs.
name = os.environ.get("V2I_STAGE_DIR", "stage1")
work = s / name
log = packet / "evidence" / name
work.mkdir()
log.mkdir()
runner = (parent / "tools/run_tests_v2g.sh").read_text()
runner = replace(runner, 'SRC="$(cd "$(dirname "$0")/../../.." && pwd)"', 'SRC="$V2I_REPO"')
runner = replace(runner, 'PATCH_MD5=b74ab50871dffaa5ac1d7f9aef3d05f4', 'PATCH_MD5=' + digest)
runner = replace(runner, 'PATCH_SIZE=191520', 'PATCH_SIZE=196533')
runner = replace(runner, "suite copy '^COPY_OK$' copy", """suite copy '^COPY_OK$' copy
((FAILED == 0)) || exit 1
python3 -I -B "$V2I_ADAPTER" "$R" || exit 1""")
runner = replace(runner, '^TREE_MD5_OK 18$', '^TREE_MD5_OK 19$')
runner_path = s / 'suites.sh'
runner_path.write_text(runner)
os.environ.update(V2I_REPO=str(repo), V2I_ADAPTER=str(Path(__file__).resolve()), SGL_REPO=str(s/'base'),
                  SGL_ARCHIVE=str(s/'base.tgz'), LINT_BIN=str(s/'lint/bin'))
subprocess.run(["bash", str(runner_path), str(work), str(log)], check=True)
