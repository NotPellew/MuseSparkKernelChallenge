#!/usr/bin/env python3
"""Seal the M0e v19 packet (stdlib only), from the repo root, ONLY after every test has run on the final bytes:

  SGL_REPO=<git repo with 297e54fd> python3 -I -B serving/m0e_20261110_v19/tools/seal_v19.py [--write-diff]

v19 = v18 (serving/m0e_20261110_v18, sealed c39d2b4a / 90f7158a / 022a6325; Sol's re-check FIX FIRST, REVIEW_v18_sol.md)
plus Sol's two fixes only: B1 (section 2a's helpers run under the stage 2b container's tracked name C2B, so the receipt,
the marker, the watchdog and the session cover them; v18's separate names removed) and B2 (the preflight's disk block
canonicalizes every path once, for stat and df alike). This tool proves v19 against v18 (and v17) and refuses unless:
- patch.diff is v18's / v17's bytes (79ee7d9d, the rebase packet's, STAGE 1 PASS recorded there);
- the file set is v18's minus REMOVED (v18's seal tool and runner) plus ADDED (v19's runner and this tool);
- every other file is v18's bytes (the packet path read as v18's; RAW files compared as written) or a declared CHANGED file
  whose unified diff against v18 equals tools/v18_to_v19.diff (--write-diff writes it; reviewers read that one file);
- box/run_m0e.sh: from its stage 3 section to the end v18's (= v17's) bytes; its cleanup() and its batch_env.txt block
  v17's bytes; helper_gone / run_helper v18's bytes; against v17 it drops only v17's two unnamed helper calls and adds only
  the helper functions, the two `run_helper "$C2B"` calls and comment lines; section 2a has exactly those two calls and no
  other `--rm`; no box .sh / .py file names v18's separate helpers (C2AW, C2AT, container_2a_*, helpers_final);
- box/operator/session.py: v17's bytes (the packet path read as v19's);
- box/operator/remote_preflight.sh: v18's text outside the disk block; inside it, v18's block but the one `p=` line, which
  becomes the readlink -e canonicalization (with its sudo fallback) and the absolute-path check, plus comment lines;
- box/operator/stop_plan.py and every other box file: v18's bytes (no deadline moves); the shared rp_lib.sh pinned as before;
- the 297e54fd manifests re-derived from SGL_REPO's git archive; PREREG_m0e.md names the patch md5, the carried-over GO and
  its conditions, and keeps v18's text after its first line; SESSION_DIFF.md is v18's plus its title and section 19;
- the v1 to v18 packets still match their seals; the tiny-model tools, their ref/ files, client.py and the reused pins
  have their bytes; no __pycache__ or .pyc; every file o+r and every directory o+rx.
Then writes PINS_m0e.md5 (v18's list) and MD5SUMS_m0e (every file except REPORT.md, STAGES.log, DECISIONS.log.t3,
MD5SUMS_m0e and tests/out/), verifies both and prints the three seal md5s.
"""
import difflib
import hashlib
import io
import os
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

V19 = Path(__file__).resolve().parents[1]
REPO = V19.parents[1]
V18 = REPO / "serving/m0e_20261110_v18"
V17 = REPO / "serving/m0e_20261110_v17"
REBASE = REPO / "serving/m0e_rebase_297e54fd_20261110"
REL = V19.relative_to(REPO)
NEW_PATH, OLD_PATH, V17_PATH = "m0e_20261110_v19", "m0e_20261110_v18", "m0e_20261110_v17"
PATCH_MD5 = "79ee7d9d931d8658f699fa49fed5a5e9"
BASE = "297e54fd105e974cdf401e5b4d20253a22c16f90"
V18_SEAL = ("c39d2b4aafd41ba6ea0c4d52ddf9e0d4", "90f7158a0613e8b6c1e2c94405135187", "022a6325e558fa7593bd78b1da1813d1")
SEALS = {REPO / k: v for k, v in {
    "serving/m0e_20261105": ("58936cc66a758e6f051b2ee80c6f1ba8", "cdc3159e00e2ab93dca8d39631b91776", "2cbaffd84b4c8784012c7602b84cf660"),
    "serving/m0e_20261105_v2": ("18c20788499d38620b383c73be8a4644", "596fb3efb60efb00c2abf73d7f95b5e4", "a9cf4c0fdc7e7835b068e760c5a572e3"),
    "serving/m0e_20261105_v3": ("454716ed90c0d987a4d4e290f39772ef", "dc2c27b23cb0edc8ee637e4efe488022", "7ea24060c49890ebd3e0c15c9e39ec5b"),
    "serving/m0e_20261105_v4": ("6206b30d615ffbf7b6cd5c9b2c746e7d", "8635dda45e3a21becd39d77377eec186", "40bde761b2e191f634032ac118cf868b"),
    "serving/m0e_20261105_v5": ("2523f47fb038840b88afc6ec0b94910c", "f40488886bd4234300964d12718b6739", "3ed19b0c6a14586763b1bae647e0851c"),
    "serving/m0e_20261105_v6": ("612a2c2b5203ea2e42c9440878888f27", "d3514ac5234be0bcef6298d8368d71be", "cce5b6cf79188588539cf79154e3db87"),
    "serving/m0e_20261105_v7": ("14fd830fe3c7c2a78455960c7bb505bb", "a5b455c91d38d9a9ba2bd4f9444bd992", "30b66fd799d959e7f94615cb2253396d"),
    "serving/m0e_20261105_v8": ("44ce641d60bc5fb0f7c146cbf857604b", "29c050f7a194291ebcb4452d2246e194", "2981b75914682c11c2eed5acad067de3"),
    "serving/m0e_20261105_v9": ("3917f61994166e8e04de39a28fab56ef", "7519e98ddf3cfcb37adc1bd135d6a972", "e2fe7610f8ed2bab05e365220b2ff2f8"),
    "serving/m0e_20261105_v10": ("69f8c6a5dfcee78b3e8de5cfa826dcc9", "95e3ee48852675bcab4e3a3dbe5f4018", "901e59b266ed50fd04c97144c6a09b8a"),
    "serving/m0e_20261105_v11": ("1d85552177c7a79211ac85bd63c52689", "f9c11c5eb90a850e20bcd5c768f09c4f", "3cc914742e1a3ccb1c53719468cf976c"),
    "serving/m0e_20261105_v12": ("6593a4c930902270be498d62f5db587e", "8d9fafc0fcd9dc6523965f0c2f2b548e", "b16fcc981e4df958404c17f068a15ab8"),
    "serving/m0e_20261109_v13": ("ef046c0f1ec092b4fcccfca59a023aad", "932457104830db294e51777fe61e0c96", "f277c24f55339c9fb6c8725a11097bd9"),
    "serving/m0e_20261109_v14": ("befd4a0154824e6d01fdab46c1e175cb", "60d27c13be4ea05393512f9d4071dd3a", "139068f79847c060e51bfdc23955c3eb"),
    "serving/m0e_20261109_v15": ("153e54c5291ca121375911e2e5062fa4", "b674e9aeae4ef7fd4177099a84853696", "841c3bbf4771634cdd4493210522fce7"),
    "serving/m0e_20261109_v16": ("d7eb8e2320302a198e324ac53503b805", "21a7e352b67796e80e12f47b5fbc2aad", "d5d155e1bfc41c862d1add51d4cc367e"),
    "serving/m0e_20261110_v17": ("b1ee1dcd760e45ac35d26587d65693fd", "11df2856b5a568d7b296f11d6771fd92", "e40a8eb310468552b6e22655d7fc05b2"),
    "serving/m0e_20261110_v18": V18_SEAL}.items()}
NOT_COMPARED = {"REPORT.md", "STAGES.log", "MD5SUMS_m0e", "PINS_m0e.md5", "DECISIONS.log.t3", "tools/v17_to_v18.diff",
                "tools/v18_to_v19.diff"}
REMOVED = {"tools/seal_v18.py", "tools/run_tests_v18.sh"}
ADDED = {"tools/run_tests_v19.sh", "tools/seal_v19.py"}
RAW = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md", "box/realprobe_297e54fd.py", "PR_DESCRIPTION.md", "DESIGN_m0e_selftest.md"}
CHANGED = {
    "PREREG_m0e.md": "doc: section 0 (v19) ahead of v18's text kept as written",
    "box/operator/SESSION_DIFF.md": "doc: title and section 19",
    "box/run_m0e.sh": "B1: both helpers under C2B; v18's helper names, helpers_final and cleanup checks removed (cleanup, batch_env = v17's)",
    "box/operator/session.py": "B1: v17's inspection again (the helpers carry container_2b's name)",
    "box/operator/remote_preflight.sh": "B2: every path canonicalized once (readlink -e) for stat and df",
    "tests/test_helper_cleanup.py": "H3 asserts receipt false + no marker; H5 TERM-ignoring helper + failing rm + watchdog; H6 / H7 gone launcher",
    "tests/test_operator_paths.py": "B5g-B5j (separate names) -> B5g (no container_2b record); P1b real Docker-root dir; P1c real devices + symlink",
    "tests/test_stop_plan.py": 'C3b counts run_helper "$C2B"; cleanup() has no helper_gone',
    "tests/test_image_section.py": "the helpers extract: the C2B line + helper_gone / run_helper",
    "tests/image_dryrun.py": "the helpers extract: the C2B line + helper_gone / run_helper",
}
V17_DROPPED = {  # the only v17 lines v19's box/run_m0e.sh may drop: v17's two unnamed helper calls
    'bounded "$IMG_WRITE" "${DOCKER[@]}" run --rm --pull=never --network none --user "$(id -u):$(id -g)" -v "$D0:$D0" "$IMAGE" \\',
    '  bash -c \'set -eu; touch "$1/write_test"; rm "$1/write_test"; echo CONTAINER_RESULTS_WRITABLE\' bash "$D0" > "$D0/write_test.log" 2>&1 \\',
    'bounded "$IMG_TREE" "${DOCKER[@]}" run --rm --pull=never --network none --user "$(id -u):$(id -g)" -v "$TREE:$TREE" "$IMAGE" \\',
    '  cp -r "$IMAGE_SRC" "$TREE/python/" > "$D0/tree_copy.log" 2>&1 || { echo "[m0e] cannot copy the image\'s package" >&2; exit 2; }',
}
V19_CALLS = {  # the only non-comment lines outside the helper functions that v19's box/run_m0e.sh adds to v17's
    'run_helper "$C2B" "$IMG_WRITE" "$D0/write_test.log" -v "$D0:$D0" -- \\',
    '  bash -c \'set -eu; touch "$1/write_test"; rm "$1/write_test"; echo CONTAINER_RESULTS_WRITABLE\' bash "$D0" \\',
    'run_helper "$C2B" "$IMG_TREE" "$D0/tree_copy.log" -v "$TREE:$TREE" -- \\',
    '  cp -r "$IMAGE_SRC" "$TREE/python/" || { echo "[m0e] cannot copy the image\'s package" >&2; exit 2; }',
}
GONE = ("C2AW", "C2AT", "m0e2aw", "m0e2at", "container_2a", "helpers_final", "helper_containers")
PF_OLD = ' p="${fpath[$i]}"'
PF_NEW = [' p=$(readlink -e "${fpath[$i]}" 2>/dev/null) || p=$(sudo -n readlink -e "${fpath[$i]}")', ' [[ "$p" == /* ]]']
OWN = ["PREREG_m0e.md", "patch.diff", "box/run_m0e.sh", "box/flow.sh", "box/detached.sh", "box/m0e_probe.py", "box/m0e_score.py",
       "box/realprobe_297e54fd.py", "box/stage2b_arm.py", "box/make_overlay_m0e.py", "box/stage2b_score.py", "box/stage2b_handoff.py",
       "box/verdicts.py", "box/idle_guard.py", "box/strict_schema.py", "box/operator/session.py", "box/operator/stop_plan.py",
       "manifest/items.json", "manifest/fetch_plan.json", "manifest/tree_m0e.md5", "manifest/297e54fd_files.txt",
       "manifest/297e54fd_symlinks.tsv", "manifest/base_297e54fd.md5", "manifest/image/index_f832b5c3.json",
       "manifest/image/amd64_manifest_f7876bef.json", "manifest/image/config_f3a303d4.json"]
TINY = {"serving/tools/tiny_muse_297e54fd/make_tiny.py": "f1b882799ca7582aae2b4dcfefddbe0d",
        "serving/tools/tiny_muse_297e54fd/st_io.py": "539a6f4bce55e4dce42498f91f6804c2",
        "serving/tools/tiny_muse_297e54fd/verify_tiny.py": "b9ff570a87cc619f7eff5ee577c6f5b6",
        "serving/tools/tiny_muse_297e54fd/launch_tiny.sh": "8992c58901069dd24332dd80dc7eca00",
        "serving/tools/tiny_muse_297e54fd/ref/meta-models_Muse-Spark-Open-816B-A42B-NVFP4_config.json": "961e27a14f54d7b350f56d8f9fec5512",
        "serving/tools/tiny_muse_297e54fd/ref/meta-models_Muse-Spark-Open-816B-A42B-NVFP4_hf_quant_config.json": "dd082323bf378986a402243f3e3e96a0",
        "serving/tools/tiny_muse_297e54fd/ref/meta-models_Muse-Spark-Open-816B-A42B-NVFP4_processor_config.json": "7581ea136d7a796155b265d02bd5dbca",
        "serving/tools/tiny_muse_297e54fd/ref/RadixArk_Muse-Spark-Open-DFlash2_config.json": "8928591e9a61a246333cbff3f7b606ac",
        "serving/tools/tiny_muse_297e54fd/ref/RadixArk_Muse-Spark-Open-DFlash2_safetensors_header.json": "029ae9499ca7dff173a7873aefe56a97",
        "serving/tools/tiny_muse/client.py": "9d00f2b16c7a908e235ef6e8e4b593c2"}
REUSED = {"serving/m0_20261104_realprobe/box/rp_lib.sh": "229f9acb3c148d20e43a1de9ca89ea99",
          "serving/m0_20261104_realprobe/box/hfrange.py": "d6706adb16f4887b787fdba8154285ee",
          "serving/m0_20261104_realprobe/manifest/PINNED_MANIFEST.json": "657f5e2600cbbe3b0e8a7415843cbb17",
          "serving/m0_20261104_realprobe/manifest/tensor_map.json": "b1cd25ebb82868d3bd67919d941a0e88",
          "serving/m0_20261104_realprobe/manifest/official/config.json": "961e27a14f54d7b350f56d8f9fec5512",
          "serving/m0_20261104_realprobe/manifest/official/hf_quant_config.json": "dd082323bf378986a402243f3e3e96a0",
          "serving/m0_20261104_gate/box/gate_lib.py": "610a74c0301c2bfc4a8379bdb484892e"}


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def refuse(msg: str):
    raise SystemExit(f"REFUSED: {msg}")


def files_of(pkt: Path) -> set:
    return {str(p.relative_to(pkt)) for p in pkt.rglob("*") if p.is_file() and not str(p.relative_to(pkt)).startswith("tests/out/")
            and str(p.relative_to(pkt)) not in NOT_COMPARED and not p.name.startswith("REVIEW_")}


def v18_text(f: str) -> str:
    t = (V18 / f).read_text()
    return t if f in RAW else t.replace(OLD_PATH, NEW_PATH)


def v17_text(f: str) -> str:
    return (V17 / f).read_text().replace(V17_PATH, NEW_PATH)


def recorded_diff() -> str:
    out = io.StringIO()
    out.write(f"# v18 ({OLD_PATH}) -> v19 ({NEW_PATH}): every CHANGED file's unified diff, v18's packet path read as v19's.\n")
    for f in sorted(REMOVED):
        out.write(f"# REMOVED {f}\n")
    for f in sorted(ADDED):
        out.write(f"# ADDED {f}" + (f" md5 {md5(V19 / f)}" if f != "tools/seal_v19.py" else "") + "\n")
    for f in sorted(CHANGED):
        out.write(f"# CHANGED {f}: {CHANGED[f]}\n")
    for f in sorted(CHANGED):
        out.writelines(difflib.unified_diff(v18_text(f).splitlines(keepends=True), (V19 / f).read_text().splitlines(keepends=True),
                                            f"v18/{f}", f"v19/{f}", n=2))
    return out.getvalue()


def line_ops(old: str, new: str):
    a, b = old.splitlines(), new.splitlines()
    return a, b, [o for o in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes() if o[0] != "equal"]


def cut(t: str, a: str, b: str) -> str:
    return t[t.index(a):t.index(b)]


def git_archive_listing():
    repo = os.environ.get("SGL_REPO")
    if not repo:
        refuse("set SGL_REPO to a git repo that has 297e54fd (the base manifests are re-derived from it)")
    raw = subprocess.run(["git", "-C", repo, "archive", BASE, "python/sglang"], capture_output=True, check=True).stdout
    files, links, sums = [], [], []
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        for m in t.getmembers():
            if m.issym():
                files.append(m.name)
                links.append(f"{m.name}\t{m.linkname}")
            elif m.isfile():
                files.append(m.name)
                sums.append((m.name, hashlib.md5(t.extractfile(m).read()).hexdigest()))
    return (sorted(files, key=lambda s: s.encode()), sorted(links, key=lambda s: s.encode()),
            [f"{h}  {n}" for n, h in sorted(sums, key=lambda x: x[0].encode())])


def check_launcher():
    sh, sh18, sh17 = (V19 / "box/run_m0e.sh").read_text(), v18_text("box/run_m0e.sh"), v17_text("box/run_m0e.sh")
    mark = "# ------------------------------------------------------------------------------------------ 4. stage 3"
    if sh[sh.index(mark):] != sh18[sh18.index(mark):]:
        refuse("box/run_m0e.sh: the stage 3, cleanup and verdict sections differ from v18's")
    for a, b, what in (("CLEANUP_VERIFIED=0\ncleanup() {", "on_signal()", "cleanup()"),
                       ('{\n  echo "utc=$STAMP"', 'cp "$M0E/PINS_m0e.md5"', "the batch_env.txt block")):
        if cut(sh, a, b) != cut(sh17, a, b):
            refuse(f"box/run_m0e.sh: {what} is not v17's")
    funcs = cut(sh, "helper_gone() {", "stop_fetcher() {")
    if funcs != cut(sh18, "helper_gone() {", "stop_fetcher() {"):
        refuse("box/run_m0e.sh: helper_gone / run_helper are not v18's")
    a, b, ops = line_ops(sh17, sh)
    dropped = {ln for o in ops if o[0] in ("replace", "delete") for ln in a[o[1]:o[2]]}
    added = {ln for o in ops if o[0] in ("replace", "insert") for ln in b[o[3]:o[4]] if not ln.lstrip().startswith("#")}
    allowed = V19_CALLS | {ln for ln in funcs.splitlines() if not ln.lstrip().startswith("#")}
    if dropped != V17_DROPPED or not V19_CALLS <= added or not added <= allowed:
        refuse(f"box/run_m0e.sh vs v17: dropped {sorted(dropped - V17_DROPPED)[:3]}, added beyond the declared lines "
               f"{sorted(added - V19_CALLS - set(funcs.splitlines()))[:3]}, or a declared line missing")
    sec = cut(sh, "2a. v17: the image and the base tree", 'echo "[m0e] image and base tree ready')
    if sec.count('run_helper "$C2B" ') != 2 or sec.count("run_helper ") != 2 or "--rm" in sec or "docker run" in sec:
        refuse("box/run_m0e.sh: section 2a does not run exactly its two helpers through run_helper under C2B")
    for p in sorted((V19 / "box").rglob("*")):
        if p.is_file() and p.suffix in (".sh", ".py") and any(g in p.read_text(errors="replace") for g in GONE):
            refuse(f"{p.relative_to(V19)} still names v18's separate helpers")


def check_preflight():
    pf, pf18 = (V19 / "box/operator/remote_preflight.sh").read_text(), v18_text("box/operator/remote_preflight.sh")
    a, b = "# >>> disk floors", "# <<< disk floors\n"
    s19, e19 = pf.index(a), pf.index(b) + len(b)
    s18, e18 = pf18.index(a), pf18.index(b) + len(b)
    if pf[:s19] != pf18[:s18] or pf[e19:] != pf18[e18:]:
        refuse("box/operator/remote_preflight.sh differs from v18's outside its disk block")
    x, y, ops = line_ops(pf18[s18:e18], pf[s19:e19])
    dropped = [ln for o in ops if o[0] in ("replace", "delete") for ln in x[o[1]:o[2]]]
    added = [ln for o in ops if o[0] in ("replace", "insert") for ln in y[o[3]:o[4]] if not ln.lstrip().startswith("#")]
    if dropped != [PF_OLD] or added != PF_NEW:
        refuse(f"box/operator/remote_preflight.sh: the disk block's change is not the one canonicalization ({dropped}, {added})")


def main() -> int:
    write = "--write-diff" in sys.argv[1:]
    if md5(V19 / "patch.diff") != PATCH_MD5 or (V19 / "patch.diff").read_bytes() != (V18 / "patch.diff").read_bytes() \
            or (V19 / "patch.diff").read_bytes() != (REBASE / "patch.diff").read_bytes():
        refuse("patch.diff is not v18's / the rebase packet's 79ee7d9d")
    if not any(ln.startswith(f"STAGE 1 PASS md5={PATCH_MD5} ") for ln in (REBASE / "STAGES.log").read_text().splitlines()):
        refuse("the rebase packet's STAGES.log has no STAGE 1 PASS for 79ee7d9d")
    for name, w in zip(("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"), V18_SEAL):
        if md5(V18 / name) != w:
            refuse(f"v18's {name} changed")
    have, v18 = files_of(V19), files_of(V18)
    want = (v18 - REMOVED) | ADDED
    if have != want:
        refuse(f"the file set is not v18's - REMOVED + ADDED: extra {sorted(have - want)}, missing {sorted(want - have)}")
    for f in sorted(have - ADDED - set(CHANGED)):
        if (V19 / f).read_bytes() != v18_text(f).encode():
            refuse(f"{f} is not declared CHANGED but differs from v18's (packet path read as v18's)")
    for f in sorted(CHANGED):
        if (V19 / f).read_text() == v18_text(f):
            refuse(f"{f} is declared CHANGED but equals v18's")
    rd = recorded_diff()
    if write:
        (V19 / "tools/v18_to_v19.diff").write_text(rd)
        print(f"wrote tools/v18_to_v19.diff ({len(rd.splitlines())} lines); rerun without --write-diff to seal")
        return 0
    if not (V19 / "tools/v18_to_v19.diff").is_file() or (V19 / "tools/v18_to_v19.diff").read_text() != rd:
        refuse("tools/v18_to_v19.diff is not the diff of the CHANGED files (run --write-diff, review it, then seal)")
    check_launcher()                                                                     # B1: the launcher
    if (V19 / "box/operator/session.py").read_text() != v17_text("box/operator/session.py"):   # B1: the session
        refuse("box/operator/session.py is not v17's (packet path read as v19's)")
    check_preflight()                                                                    # B2: the preflight
    files, links, sums = git_archive_listing()
    if ((V19 / "manifest/297e54fd_files.txt").read_text().splitlines() != files
            or (V19 / "manifest/297e54fd_symlinks.tsv").read_text().splitlines() != links
            or (V19 / "manifest/base_297e54fd.md5").read_text().splitlines() != sums):
        refuse("the 297e54fd manifests are not the git archive's file list, symlinks and md5s")
    pre = (V19 / "PREREG_m0e.md").read_text()
    v18_pre = (V18 / "PREREG_m0e.md").read_text().split("\n", 1)[1]
    if v18_pre not in pre or not all(t in pre for t in (PATCH_MD5, "The GO carries over", "2026-11-10T20:22:59Z", "cap 90 GPU-min",
                                                         "numerics-only exemption", "v16's 20 stage 3 items", "900 s",
                                                         "Carried over to v19, decided")):
        refuse("PREREG_m0e.md lacks v18's text, the patch md5 or the carried-over GO and its conditions")
    sd, sd18 = (V19 / "box/operator/SESSION_DIFF.md").read_text(), v18_text("box/operator/SESSION_DIFF.md")
    i, j = sd.index("## 19. v19"), sd.index("## Unchanged (inherited behaviour")
    back = (sd[:i] + sd[j:]).replace("kept in v14, v16, v17, v18 and v19 (the two", "kept in v14, v16, v17 and v18 (the two")
    if back.split("\n", 1)[1] != sd18.split("\n", 1)[1]:
        refuse("box/operator/SESSION_DIFF.md is not v18's plus its title and section 19")
    for pkt, (pre_m, pins_m, sums_m) in SEALS.items():
        for name, w in (("PREREG_m0e.md", pre_m), ("PINS_m0e.md5", pins_m), ("MD5SUMS_m0e", sums_m)):
            if md5(pkt / name) != w:
                refuse(f"{pkt.name}/{name} changed")
        for line in (pkt / "MD5SUMS_m0e").read_text().splitlines():
            h, f = line.split("  ", 1)
            if md5(pkt / f) != h:
                refuse(f"{pkt.name}/{f} changed")
        if any(pkt.rglob("__pycache__")):
            refuse(f"{pkt.name} has a __pycache__")
    for f, w in {**TINY, **REUSED}.items():
        if md5(REPO / f) != w:
            refuse(f"pinned {f} changed")
    if any(V19.rglob("__pycache__")) or any(V19.rglob("*.pyc")):
        refuse("a __pycache__ or .pyc is in the packet")
    modes = [str(p.relative_to(V19)) for p in [V19, *V19.rglob("*")]
             if not (p.stat().st_mode & (stat.S_IROTH | (stat.S_IXOTH if p.is_dir() else 0))) == (stat.S_IROTH | (stat.S_IXOTH if p.is_dir() else 0))]
    if modes:
        refuse(f"files without o+r or directories without o+rx: {modes[:5]}")
    pins = ("".join(f"{md5(V19 / f)}  {REL / f}\n" for f in OWN) + "".join(f"{h}  {f}\n" for f, h in TINY.items())
            + "".join(f"{h}  {f}\n" for f, h in REUSED.items()))
    (V19 / "PINS_m0e.md5").write_text(pins)
    skip = {"REPORT.md", "MD5SUMS_m0e", "STAGES.log", "DECISIONS.log.t3"}
    rows = sorted(str(p.relative_to(V19)) for p in V19.rglob("*") if p.is_file() and str(p.relative_to(V19)) not in skip
                  and not str(p.relative_to(V19)).startswith("tests/out/"))
    (V19 / "MD5SUMS_m0e").write_text("".join(f"{md5(V19 / r)}  ./{r}\n" for r in rows))
    for p in (V19 / "PINS_m0e.md5", V19 / "MD5SUMS_m0e"):
        p.chmod(p.stat().st_mode | stat.S_IROTH)
    for line in (V19 / "PINS_m0e.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(REPO / f) == h, f
    for line in (V19 / "MD5SUMS_m0e").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(V19 / f) == h, f
    n_same = len(have - ADDED - set(CHANGED))
    print(f"patch {PATCH_MD5} (= v18's); {n_same} files = v18's apart from the packet path, {len(CHANGED)} CHANGED "
          f"(tools/v18_to_v19.diff, {len(rd.splitlines())} lines), {len(ADDED)} added, {len(REMOVED)} removed; B1 launcher "
          f"(cleanup / batch_env = v17's, helpers under C2B) / session (= v17's) and B2 preflight relations, stage 3 = v18's, "
          f"manifests re-derived, docs: all checked; v1-v18 seals intact; PINS {len(OWN) + len(TINY) + len(REUSED)} lines; "
          f"MD5SUMS {len(rows)} files")
    for n in ("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"):
        print(f"{md5(V19 / n)}  {REL / n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
