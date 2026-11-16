#!/usr/bin/env python3
"""v17: box/run_m0e.sh section 2a (the judge image by digest, then the base tree from the image's own package), executed
for real under bash with a stub `docker` and `df`, the pinned rp_lib.sh (clip / bounded) and a 297e54fd package (git
archive of python/sglang, passed as --base-pkg) standing in for the image's /sgl-workspace/sglang/python/sglang, with the
image's six extras added (_version.py and five bundled .so files, as MEASURED in f832b5c3). No VM, no GPU, no network.
Every refusal must exit 2 before the block ends; every pass must leave the exact patched 297e54fd tree (tree_m0e.md5).
v18 (Sol's v17 B1): the helpers are named and run by run_helper (a KILL timeout inside the container too), then removed by
name and verified gone; the stub daemon takes --name, the inner `timeout`, `rm` and `ps` (I14: a helper still listed).
v19 (Sol's v18 B1): both helpers run under the stage 2b container's name C2B (the launcher's own C2B line is used).
v20 (Sol's v19 B1): run_helper records each create in the create gate (the launcher's own block, with a state file).
v21: the gate covers every container start (its block's markers changed).

  python3 -I -B serving/m0e_20261116_v30/tests/test_image_section.py --base-pkg <dir>/python/sglang
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
M0E = HERE.parent
REPO = M0E.parents[1]
REL = str(M0E.relative_to(REPO))
RESULTS = []
INDEX = "sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f"
CONFIG = "sha256:f3a303d4028dc4597e312c96ada28fa19509f46559601a94e89dc630ac1ef152"
OLD_CONFIG = "sha256:11244d805109814bad974f763a0b5255ce41a42c89da36acf2bb2a9f3ec5db61"   # v16's image (dev-muse-spark-open)
EXTRAS = ["_version.py", "srt/mem_cache/rust_tree_core/mem_cache.cpython-312-x86_64-linux-gnu.so",
          "srt/rust_extensions/_bench.cpython-312-x86_64-linux-gnu.so", "srt/rust_extensions/_grpc.cpython-312-x86_64-linux-gnu.so",
          "srt/rust_extensions/_multimodal.cpython-312-x86_64-linux-gnu.so",
          "srt/rust_extensions/_server.cpython-312-x86_64-linux-gnu.so"]
DOCKER = r'''#!/bin/bash
echo "$*" >> "$STATE/calls.txt"
case "$1" in
  image)
    [[ -e "$STATE/present" ]] || { echo "Error response from daemon: No such image" >&2; exit 1; }
    fmt="$4"
    if [[ "$fmt" == '{{.Id}} {{json .RepoDigests}}' ]]; then echo "$(cat "$STATE/id") $(cat "$STATE/digests")"; exit 0; fi
    if [[ "$fmt" == '{{json .Config.Env}}' ]]; then cat "$STATE/env.json"; exit 0; fi
    exit 3 ;;
  pull)
    rc="$(cat "$STATE/pull_rc")"
    [[ "$rc" == 0 ]] && { touch "$STATE/present"; cp "$STATE/id_after" "$STATE/id"; }
    exit "$rc" ;;
  run)
    shift
    while [[ $# -gt 0 ]]; do
      case "$1" in --rm|--pull=never) shift ;; --network|--user|-v|--name) shift 2 ;; *) break ;; esac
    done
    shift   # the image
    [[ "$1" == timeout ]] && shift 3   # v18: the helper's KILL timeout inside the container
    if [[ "$1" == bash ]]; then [[ -e "$STATE/write_fail" ]] && exit 1; exec "$@"; fi
    if [[ "$1" == cp ]]; then exec cp -r "$FAKE_ROOT$3" "$4"; fi
    exit 4 ;;
  rm) exit 0 ;;
  ps) [[ -e "$STATE/helper_stays" ]] && echo 7c1d2e; exit 0 ;;
esac
exit 5
'''
DF = r'''#!/bin/bash
if [[ -e "$STATE/present" ]]; then g="$(cat "$STATE/free_after")"; else g="$(cat "$STATE/free_before")"; fi
printf ' Avail\n %sG\n' "$g"
'''


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def section_script() -> str:
    sh = (M0E / "box/run_m0e.sh").read_text()
    start = sh.index("# ------------------------------------------------------------------------------------------ 2a. v17")
    end = sh.index('echo "[m0e] image and base tree ready')
    head = [ln for ln in sh.splitlines() if ln.startswith(("IMAGE=", "IMAGE_INDEX=", "IMAGE_CONFIG=", "IMAGE_SRC=", "IMG_PULL=",
                                                           "IMG_FREE_GB="))]
    assert len(head) == 6, head
    # v19: the helpers run under the stage 2b name C2B (its own line) through run_helper / helper_gone
    # v20: the create gate run_helper records into (the launcher defines it before the watchdog), and its state file
    gate = sh[sh.index("# >>> create gate"):sh.index("# <<< create gate")] + "\n"   # v21: its markers
    helpers = next(ln for ln in sh.splitlines() if ln.startswith('C2B="m0e2b_')) + "\n" \
        + sh[sh.index("helper_gone() {"):sh.index("stop_fetcher() {")]
    return ("set -euo pipefail\n" f'cd "{REPO}"\nM0E="{REL}"\nREPO="{REPO}"\n'
            'source serving/m0_20261104_realprobe/box/rp_lib.sh\n' + gate + 'HARD_END=$(( $(date +%s) + 3600 ))\n'
            + "\n".join(head) + '\nDOCKER=(docker)\nmkdir -p "$TREE/python" "$RESULTS/00_image"\n'
            + 'WD_STATE="$RESULTS.wd_state"; : > "$WD_STATE"\n' + helpers + sh[start:end] + "echo BLOCK_PASSED\n")


def run_case(base_pkg: Path, name: str, want_pass: bool, *, present=True, id_=CONFIG, digests=None, id_after=CONFIG,
             pull_rc="0", env=None, write_fail=False, free_before="285", free_after="250", pkg_edit=None, need="",
             extra_removed=(), helper_stays=False):
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        td = Path(td)
        st, bin_, fake = td / "state", td / "bin", td / "fake"
        st.mkdir(); bin_.mkdir()
        for n, body in (("docker", DOCKER), ("df", DF)):
            (bin_ / n).write_text(body); (bin_ / n).chmod(0o755)
        pkg = fake / "sgl-workspace/sglang/python/sglang"
        shutil.copytree(base_pkg, pkg, symlinks=True)
        for e in EXTRAS:
            (pkg / e).parent.mkdir(parents=True, exist_ok=True)
            (pkg / e).write_bytes(b"image-only " + e.encode())
        if pkg_edit:
            pkg_edit(pkg)
        if present:
            (st / "present").touch()
        (st / "id").write_text(id_)
        (st / "id_after").write_text(id_after)
        (st / "digests").write_text(digests if digests is not None else json.dumps([f"lmsysorg/sglang@{INDEX}"]))
        (st / "env.json").write_text(json.dumps(env if env is not None else ["PATH=/usr/bin", "CUDA_HOME=/usr/local/cuda"]))
        (st / "pull_rc").write_text(pull_rc)
        (st / "free_before").write_text(free_before)
        (st / "free_after").write_text(free_after)
        if write_fail:
            (st / "write_fail").touch()
        if helper_stays:
            (st / "helper_stays").touch()
        res, tree = td / "res", td / "tree"
        envv = {"PATH": f"{bin_}:/usr/bin:/bin", "STATE": str(st), "FAKE_ROOT": str(fake), "RESULTS": str(res), "TREE": str(tree),
                "HOME": str(td), "LC_ALL": "C"}
        r = subprocess.run(["bash", "-c", section_script()], env=envv, capture_output=True, text=True, timeout=600)
        calls = (st / "calls.txt").read_text().splitlines() if (st / "calls.txt").exists() else []
        passed = r.returncode == 0 and "BLOCK_PASSED" in r.stdout
        tree_ok = passed and subprocess.run(["md5sum", "-c", "--quiet", str(M0E / "manifest/tree_m0e.md5")], cwd=tree,
                                            capture_output=True).returncode == 0
        pulls = [c for c in calls if c.startswith("pull ")]
        removed = (res / "tree_files_removed.txt").read_text().splitlines() if (res / "tree_files_removed.txt").exists() else []
        info = {"rc": r.returncode, "pulls": len(pulls), "err": r.stderr.strip().splitlines()[-1:] if r.stderr.strip() else [],
                "removed": len(removed)}
        if want_pass:
            ok = passed and tree_ok and sorted(removed) == sorted(f"python/sglang/{e}" for e in (*EXTRAS, *extra_removed)) \
                and not any((tree / "python/sglang" / e).exists() for e in (*EXTRAS, *extra_removed))
        else:
            ok = r.returncode == 2 and "BLOCK_PASSED" not in r.stdout and need in r.stderr
        extra = run_case.post(st, res, calls) if getattr(run_case, "post", None) else True
        run_case.post = None
        check(name, ok and extra, info)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-pkg", required=True, help="python/sglang of a git archive of 297e54fd")
    a = ap.parse_args()
    base = Path(a.base_pkg).resolve()
    if not (base / "srt/layers/muse_spark/muse_spark_nvfp4_moe.py").is_file():
        print(f"not a 297e54fd package: {base}")
        return 2
    run_case.post = lambda st, res, calls: not [c for c in calls if c.startswith("pull ")] and (res / "00_image/pull.txt").read_text() == "present\n"
    run_case(base, "I1 image present (config Id, pinned repo digest): no pull; exact patched 297e54fd tree; the 6 extras removed", True)
    run_case(base, "I1b containerd store (Id = the index digest): accepted", True, id_=INDEX)
    run_case.post = lambda st, res, calls: len([c for c in calls if c.startswith("pull ")]) == 1 and \
        (res / "00_image/pull.txt").read_text().startswith("pulled rc=0")
    run_case(base, "I2 image absent: one pull by digest, read back, then the tree", True, present=False)
    run_case(base, "I3 the pull fails (rc 1): refused", False, present=False, pull_rc="1", need="the image pull failed")
    run_case(base, "I3b the pull runs past its cap (rc 137, KILL): refused", False, present=False, pull_rc="137", need="the image pull failed")
    run_case.post = lambda st, res, calls: not [c for c in calls if c.startswith("pull ")]
    run_case(base, "I4 absent and 99 GB free on /var/tmp (< 100): refused before any pull", False, present=False, free_before="99",
             need="the pull needs 100 GB")
    run_case(base, "I5 the pulled image's Id is v16's old image config: refused", False, present=False, id_after=OLD_CONFIG,
             need="not the pinned digest")
    run_case(base, "I6 present but its repo digests lack the pinned one, and the pull gives the same: refused", False,
             digests=json.dumps(["lmsysorg/sglang@sha256:8cfc5a72" + "0" * 56]), id_after=CONFIG, need="not the pinned digest")
    run_case(base, "I7 the image sets HF_TOKEN: refused (TOKEN_PRESENCE_REFUSED)", False, env=["PATH=/usr/bin", "HF_TOKEN=x"],
             need="TOKEN_PRESENCE_REFUSED")
    run_case(base, "I7b the image sets HUGGING_FACE_HUB_TOKEN: refused", False, env=["HUGGING_FACE_HUB_TOKEN=x"],
             need="TOKEN_PRESENCE_REFUSED")
    run_case(base, "I8 a container cannot write the results dir: refused", False, write_fail=True, need="cannot write the results dir")
    run_case(base, "I9 under 30 GB free after the image: refused", False, free_after="29", need="after the image")

    def modify(pkg):
        p = pkg / "srt/layers/muse_spark/muse_spark_fp4_moe.py"
        p.write_bytes(p.read_bytes() + b"# x\n")
    run_case(base, "I10 the image package has one changed file: refused by base_297e54fd.md5", False, pkg_edit=modify,
             need="differs from 297e54fd")

    def missing(pkg):
        (pkg / "srt/environ.py").unlink()
    run_case(base, "I11 the image package lacks a file: refused by the exact file list", False, pkg_edit=missing,
             need="not 297e54fd's")

    def extra_py(pkg):
        (pkg / "srt/layers/stray_module.py").write_text("x = 1\n")
    run_case(base, "I12 an extra file in the image package is removed and listed (as v16 removed stale synced files); the tree "
             "is exact", True, pkg_edit=extra_py, extra_removed=("srt/layers/stray_module.py",))

    def wrong_link(pkg):
        q = pkg / "multimodal_gen/.claude/skills"
        if q.is_symlink() or q.exists():
            q.unlink()
        q.symlink_to("../wrong")
    run_case(base, "I13 a wrong symlink in the image package is recreated; the tree is exact", True, pkg_edit=wrong_link)
    run_case(base, "I14 v18: the daemon still lists the write-test helper after its removal: refused", False, helper_stays=True,
             need="cannot write the results dir")
    n = sum(RESULTS)
    print(f"M0E_IMAGE_SECTION_TESTS {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
