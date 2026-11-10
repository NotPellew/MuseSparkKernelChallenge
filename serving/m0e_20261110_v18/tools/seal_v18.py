#!/usr/bin/env python3
"""Seal the M0e v18 packet (stdlib only), from the repo root, ONLY after every test has run on the final bytes:

  SGL_REPO=<git repo with 297e54fd> python3 -I -B serving/m0e_20261110_v18/tools/seal_v18.py [--write-diff]

v18 = v17 (serving/m0e_20261110_v17, sealed b1ee1dcd / 11df2856 / e40a8eb3; Sol's QA FIX FIRST, REVIEW_v17_sol.md) plus
Sol's two fixes only: B1 (section 2a's helper containers named, bounded inside the container too, removed and verified
gone, also in cleanup() and in the session's inspection) and B2 (the preflight's disk floors summed per filesystem).
v17's seal tool proved v17 against v16; this tool proves v18 against v17 and refuses unless:
- patch.diff is v17's bytes (79ee7d9d, the rebase packet's, STAGE 1 PASS recorded there);
- the file set is v17's minus REMOVED (v17's seal tool, runner and recorded diff) plus ADDED (the helper-cleanup test,
  v18's runner and this tool);
- every other file is v17's bytes (the packet path read as v17's; RAW files compared as written) or a declared CHANGED file
  whose unified diff against v17 equals tools/v17_to_v18.diff (--write-diff writes it; reviewers read that one file);
- box/run_m0e.sh: from its stage 3 section to the end v17's bytes; every v17 line it drops is one of the six declared B1
  lines (the two helper calls, the CLEANUP_VERIFIED test, the batch_env line); it defines helper_gone / run_helper and the
  two names, calls run_helper for both helpers and runs no other `docker run --rm` in section 2a;
- box/operator/session.py: v17's lines but the one `inspect=` line (it must name both helper keys) plus comment lines;
- box/operator/remote_preflight.sh: v17's text outside the disk block; the new block holds the four floors;
- box/operator/stop_plan.py and every other box file: v17's bytes (no deadline moves);
- the 297e54fd manifests re-derived from SGL_REPO's git archive; PREREG_m0e.md names the patch md5, the carried-over GO and
  its conditions, and keeps v17's text after its first line; SESSION_DIFF.md is v17's plus its section 18;
- the v1 to v17 packets still match their seals; the tiny-model tools, their ref/ files, client.py and the reused pins
  have their bytes; no __pycache__ or .pyc; every file o+r and every directory o+rx.
Then writes PINS_m0e.md5 (v17's list) and MD5SUMS_m0e (every file except REPORT.md, STAGES.log, DECISIONS.log.t3,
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

V18 = Path(__file__).resolve().parents[1]
REPO = V18.parents[1]
V17 = REPO / "serving/m0e_20261110_v17"
REBASE = REPO / "serving/m0e_rebase_297e54fd_20261110"
REL = V18.relative_to(REPO)
NEW_PATH, OLD_PATH = "m0e_20261110_v18", "m0e_20261110_v17"
PATCH_MD5 = "79ee7d9d931d8658f699fa49fed5a5e9"
BASE = "297e54fd105e974cdf401e5b4d20253a22c16f90"
V17_SEAL = ("b1ee1dcd760e45ac35d26587d65693fd", "11df2856b5a568d7b296f11d6771fd92", "e40a8eb310468552b6e22655d7fc05b2")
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
    "serving/m0e_20261110_v17": V17_SEAL}.items()}
NOT_COMPARED = {"REPORT.md", "STAGES.log", "MD5SUMS_m0e", "PINS_m0e.md5", "DECISIONS.log.t3", "tools/v16_to_v17.diff",
                "tools/v17_to_v18.diff"}
REMOVED = {"tools/seal_v17.py", "tools/run_tests_v17.sh"}
ADDED = {"tests/test_helper_cleanup.py", "tools/run_tests_v18.sh", "tools/seal_v18.py"}
RAW = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md", "box/realprobe_297e54fd.py", "PR_DESCRIPTION.md", "DESIGN_m0e_selftest.md"}
CHANGED = {
    "PREREG_m0e.md": "doc: section 0 (v18) ahead of v17's text kept as written",
    "box/operator/SESSION_DIFF.md": "doc: title and section 18",
    "box/run_m0e.sh": "B1: named helpers (C2AW, C2AT), run_helper / helper_gone, cleanup and batch_env cover them",
    "box/operator/session.py": "B1: the post-run inspection also requires both helper names absent",
    "box/operator/remote_preflight.sh": "B2: the disk floors summed per filesystem",
    "tests/test_operator_paths.py": "B5g-B5j (helpers in the inspection); P1 per-filesystem sums incl. Sol's case; packet overrides",
    "tests/test_stop_plan.py": "C3b counts the helper checks",
    "tests/test_image_section.py": "the stub daemon takes --name / the inner timeout / rm / ps; I14",
    "tests/image_dryrun.py": "the helper definitions; df stubbed (this PC's disk)",
}
B1_DROPPED = {  # the only v17 lines box/run_m0e.sh may drop
    '  if rp_verify_cleanup launcher && [[ "$(cat "$RESULTS/02b_tiny/container_final.txt")" == absent ]]; then CLEANUP_VERIFIED=1; else CLEANUP_VERIFIED=0; fi',
    'bounded "$IMG_WRITE" "${DOCKER[@]}" run --rm --pull=never --network none --user "$(id -u):$(id -g)" -v "$D0:$D0" "$IMAGE" \\',
    '  bash -c \'set -eu; touch "$1/write_test"; rm "$1/write_test"; echo CONTAINER_RESULTS_WRITABLE\' bash "$D0" > "$D0/write_test.log" 2>&1 \\',
    'bounded "$IMG_TREE" "${DOCKER[@]}" run --rm --pull=never --network none --user "$(id -u):$(id -g)" -v "$TREE:$TREE" "$IMAGE" \\',
    '  cp -r "$IMAGE_SRC" "$TREE/python/" > "$D0/tree_copy.log" 2>&1 || { echo "[m0e] cannot copy the image\'s package" >&2; exit 2; }',
    '  echo "stage2b_cap_s=$STAGE2B_CAP"; echo "launch_window_s=$LAUNCH_WINDOW"; echo "container_2b=$C2B"; echo "watchdog_pid=$WD_PID"; echo "watchdog_start=$WD_START"',
}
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


def v17_text(f: str) -> str:
    t = (V17 / f).read_text()
    return t if f in RAW else t.replace(OLD_PATH, NEW_PATH)


def recorded_diff() -> str:
    out = io.StringIO()
    out.write(f"# v17 ({OLD_PATH}) -> v18 ({NEW_PATH}): every CHANGED file's unified diff, v17's packet path read as v18's.\n")
    for f in sorted(REMOVED):
        out.write(f"# REMOVED {f}\n")
    for f in sorted(ADDED):
        out.write(f"# ADDED {f}" + (f" md5 {md5(V18 / f)}" if f != "tools/seal_v18.py" else "") + "\n")
    for f in sorted(CHANGED):
        out.write(f"# CHANGED {f}: {CHANGED[f]}\n")
    for f in sorted(CHANGED):
        out.writelines(difflib.unified_diff(v17_text(f).splitlines(keepends=True), (V18 / f).read_text().splitlines(keepends=True),
                                            f"v17/{f}", f"v18/{f}", n=2))
    return out.getvalue()


def line_ops(old: str, new: str):
    a, b = old.splitlines(), new.splitlines()
    return a, b, [o for o in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes() if o[0] != "equal"]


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


def main() -> int:
    write = "--write-diff" in sys.argv[1:]
    if md5(V18 / "patch.diff") != PATCH_MD5 or (V18 / "patch.diff").read_bytes() != (V17 / "patch.diff").read_bytes() \
            or (V18 / "patch.diff").read_bytes() != (REBASE / "patch.diff").read_bytes():
        refuse("patch.diff is not v17's / the rebase packet's 79ee7d9d")
    if not any(ln.startswith(f"STAGE 1 PASS md5={PATCH_MD5} ") for ln in (REBASE / "STAGES.log").read_text().splitlines()):
        refuse("the rebase packet's STAGES.log has no STAGE 1 PASS for 79ee7d9d")
    for name, w in zip(("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"), V17_SEAL):
        if md5(V17 / name) != w:
            refuse(f"v17's {name} changed")
    have, v17 = files_of(V18), files_of(V17)
    want = (v17 - REMOVED) | ADDED
    if have != want:
        refuse(f"the file set is not v17's - REMOVED + ADDED: extra {sorted(have - want)}, missing {sorted(want - have)}")
    for f in sorted(have - ADDED - set(CHANGED)):
        if (V18 / f).read_bytes() != v17_text(f).encode():
            refuse(f"{f} is not declared CHANGED but differs from v17's (packet path read as v17's)")
    for f in sorted(CHANGED):
        if (V18 / f).read_text() == v17_text(f):
            refuse(f"{f} is declared CHANGED but equals v17's")
    rd = recorded_diff()
    if write:
        (V18 / "tools/v17_to_v18.diff").write_text(rd)
        print(f"wrote tools/v17_to_v18.diff ({len(rd.splitlines())} lines); rerun without --write-diff to seal")
        return 0
    if not (V18 / "tools/v17_to_v18.diff").is_file() or (V18 / "tools/v17_to_v18.diff").read_text() != rd:
        refuse("tools/v17_to_v18.diff is not the diff of the CHANGED files (run --write-diff, review it, then seal)")
    # B1: the launcher
    sh, sh17 = (V18 / "box/run_m0e.sh").read_text(), v17_text("box/run_m0e.sh")
    mark = "# ------------------------------------------------------------------------------------------ 4. stage 3"
    if sh[sh.index(mark):] != sh17[sh17.index(mark):]:
        refuse("box/run_m0e.sh: the stage 3, cleanup and verdict sections differ from v17's")
    a, b, ops = line_ops(sh17, sh)
    dropped = {ln for o in ops if o[0] in ("replace", "delete") for ln in a[o[1]:o[2]]}
    if not dropped <= B1_DROPPED:
        refuse(f"box/run_m0e.sh drops v17 lines beyond the six declared B1 lines: {sorted(dropped - B1_DROPPED)[:3]}")
    sec = sh[sh.index("2a. v17: the image and the base tree"):sh.index('echo "[m0e] image and base tree ready')]
    need = ['C2AW="m0e2aw_$$_$(date +%s)"', 'C2AT="m0e2at_$$_$(date +%s)"', "helper_gone() {", "run_helper() {",
            'timeout --signal=KILL "$s" "${DOCKER[@]}" run --rm --pull=never --network none --name "$name"',
            'timeout --signal=KILL $(( s - 5 )) "$@"', 'for n in "$C2AW" "$C2AT"; do', ' absent$\' "$RESULTS/00_image/helpers_final.txt")" == 2',
            'echo "container_2a_write=$C2AW"; echo "container_2a_tree=$C2AT"']
    if [t for t in need if t not in sh] or sec.count("run_helper ") != 2 or "--rm" in sec:
        refuse(f"box/run_m0e.sh: B1 machinery missing {[t for t in need if t not in sh]} or another --rm in section 2a")
    # B1: the session's inspection
    a, b, ops = line_ops(v17_text("box/operator/session.py"), (V18 / "box/operator/session.py").read_text())
    rep = [o for o in ops if o[0] == "replace"]
    ins = [ln for o in ops if o[0] in ("insert", "replace") for ln in b[o[3]:o[4]] if not ln.lstrip().startswith("#")]
    if len(rep) != 1 or [o for o in ops if o[0] == "delete"] or len(ins) != 1 or not ins[0].lstrip().startswith("inspect=") \
            or not all(k in ins[0] for k in ("container_2a_write", "container_2a_tree", "m0e2aw_", "m0e2at_", "*h")):
        refuse("box/operator/session.py differs from v17's beyond the one inspect= line (and comments)")
    # B2: the preflight
    pf, pf17 = (V18 / "box/operator/remote_preflight.sh").read_text(), v17_text("box/operator/remote_preflight.sh")
    s18, e18 = pf.index("# >>> disk floors"), pf.index("# <<< disk floors\n") + len("# <<< disk floors\n")
    s17, e17 = pf17.index("# v17: 100 GiB on /var/tmp"), pf17.index("# <<< docker data root\n") + len("# <<< docker data root\n")
    blk = pf[s18:e18]
    if pf[:s18] != pf17[:s17] or pf[e18:] != pf17[e17:] or \
            "ffloor=(107374182400 5368709120 5368709120 48318382080)" not in blk or 'fpath=(/var/tmp "$PWD" /tmp "$droot")' not in blk \
            or "[[ ${ffree[$d]} -ge ${fneed[$d]} ]]" not in blk:
        refuse("box/operator/remote_preflight.sh differs from v17's beyond its disk block, or the block lacks its four floors")
    # manifests (v17's bytes; re-derived again), docs
    files, links, sums = git_archive_listing()
    if ((V18 / "manifest/297e54fd_files.txt").read_text().splitlines() != files
            or (V18 / "manifest/297e54fd_symlinks.tsv").read_text().splitlines() != links
            or (V18 / "manifest/base_297e54fd.md5").read_text().splitlines() != sums):
        refuse("the 297e54fd manifests are not the git archive's file list, symlinks and md5s")
    pre = (V18 / "PREREG_m0e.md").read_text()
    v17_pre = (V17 / "PREREG_m0e.md").read_text().split("\n", 1)[1]
    if v17_pre not in pre or not all(t in pre for t in (PATCH_MD5, "The GO carries over", "2026-11-10T20:22:59Z", "cap 90 GPU-min",
                                                         "numerics-only exemption", "v16's 20 stage 3 items", "900 s")):
        refuse("PREREG_m0e.md lacks v17's text, the patch md5 or the carried-over GO and its conditions")
    sd, sd17 = (V18 / "box/operator/SESSION_DIFF.md").read_text(), v17_text("box/operator/SESSION_DIFF.md")
    i, j = sd.index("## 18. v18"), sd.index("## Unchanged (inherited behaviour")
    back = (sd[:i] + sd[j:]).replace("kept in v14, v16, v17 and v18 (the two", "kept in v14, v16 and v17 (the two")
    if back.split("\n", 1)[1] != sd17.split("\n", 1)[1]:
        refuse("box/operator/SESSION_DIFF.md is not v17's plus its title and section 18")
    # older seals, pins, hygiene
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
    if any(V18.rglob("__pycache__")) or any(V18.rglob("*.pyc")):
        refuse("a __pycache__ or .pyc is in the packet")
    modes = [str(p.relative_to(V18)) for p in [V18, *V18.rglob("*")]
             if not (p.stat().st_mode & (stat.S_IROTH | (stat.S_IXOTH if p.is_dir() else 0))) == (stat.S_IROTH | (stat.S_IXOTH if p.is_dir() else 0))]
    if modes:
        refuse(f"files without o+r or directories without o+rx: {modes[:5]}")
    pins = ("".join(f"{md5(V18 / f)}  {REL / f}\n" for f in OWN) + "".join(f"{h}  {f}\n" for f, h in TINY.items())
            + "".join(f"{h}  {f}\n" for f, h in REUSED.items()))
    (V18 / "PINS_m0e.md5").write_text(pins)
    skip = {"REPORT.md", "MD5SUMS_m0e", "STAGES.log", "DECISIONS.log.t3"}
    rows = sorted(str(p.relative_to(V18)) for p in V18.rglob("*") if p.is_file() and str(p.relative_to(V18)) not in skip
                  and not str(p.relative_to(V18)).startswith("tests/out/"))
    (V18 / "MD5SUMS_m0e").write_text("".join(f"{md5(V18 / r)}  ./{r}\n" for r in rows))
    for p in (V18 / "PINS_m0e.md5", V18 / "MD5SUMS_m0e"):
        p.chmod(p.stat().st_mode | stat.S_IROTH)
    for line in (V18 / "PINS_m0e.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(REPO / f) == h, f
    for line in (V18 / "MD5SUMS_m0e").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(V18 / f) == h, f
    n_same = len(have - ADDED - set(CHANGED))
    print(f"patch {PATCH_MD5} (= v17's); {n_same} files = v17's apart from the packet path, {len(CHANGED)} CHANGED "
          f"(tools/v17_to_v18.diff, {len(rd.splitlines())} lines), {len(ADDED)} added, {len(REMOVED)} removed; B1 launcher / "
          f"session and B2 preflight relations, stage 3 = v17's, manifests re-derived, docs: all checked; v1-v17 seals intact; "
          f"PINS {len(OWN) + len(TINY) + len(REUSED)} lines; MD5SUMS {len(rows)} files")
    for n in ("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"):
        print(f"{md5(V18 / n)}  {REL / n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
