#!/usr/bin/env python3
"""Seal the M0e v23 packet (stdlib only), from the repo root, ONLY after every test has run on the final bytes:

  SGL_REPO=<git repo with 297e54fd> python3 -I -B serving/m0e_20261111_v23/tools/seal_v23.py [--write-diff]

v23 = v22 (serving/m0e_20261110_v22, sealed 966f8b8c / dd4cdd9a / 1d77fc90; CLEAN on the H200 on 2026-11-11, STAGE 2 PASS and
STAGE 3 PASS for 79ee7d9d) re-pinned to the v2 packet's patch (repin_v23.V2_TAG, now v2c: 79ee7d9d with host-side changes
only). This tool refuses unless:
- patch.diff is the v2 packet's patch (md5-listed in its MD5SUMS) and its md5 is the one tools/repin_v23.py reads there;
  the v2 packet's STAGES.log, if any, records no stage-1 result for that md5 other than PASS (the state is printed: a STAGE 1
  PASS line is a start condition, not a seal condition, because Sol's stage-1 review of v2 is still running at sealing);
- the file set is v22's minus REMOVED (v22's seal tool and runner) plus ADDED (v23's runner, re-pin script and this tool);
- every re-pinned file (REPINNED) is byte for byte what tools/repin_v23.py computes from v22's files and the v2 packet's
  md5-listed files, and the re-pin computes exactly that set; PREREG_m0e.md and SESSION_DIFF.md are v22's plus their new
  section; every other file is v22's bytes (the packet path read as v23's), so the create gate, process control, the sync
  list, the stop plan and every deadline are v22's;
- tools/v22_to_v23.diff is the recorded diff (each re-pinned file against its source: v22's file, or the v2 packet's for
  the four taken from there);
- the sync list still expands to exactly the sealed files plus MD5SUMS_m0e and REPORT.md (no tests/out);
- the 297e54fd manifests re-derived from SGL_REPO's git archive; PREREG names the patch md5, the new GO and its conditions;
- the v1 to v22 packets still match their seals; the tiny-model tools, their ref/ files, client.py and the reused pins have
  their bytes; no __pycache__ or .pyc; every file o+r and every directory o+rx.
Then writes PINS_m0e.md5 (v22's list) and MD5SUMS_m0e (every file except REPORT.md, STAGES.log, DECISIONS.log.t3,
MD5SUMS_m0e and tests/out/), verifies both and prints the three seal md5s.
"""
import difflib
import hashlib
import importlib.util
import io
import os
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

V23 = Path(__file__).resolve().parents[1]
REPO = V23.parents[1]
V22 = REPO / "serving/m0e_20261110_v22"
V17 = REPO / "serving/m0e_20261110_v17"
REL = V23.relative_to(REPO)
NEW_PATH, OLD_PATH, V17_PATH = "m0e_20261111_v23", "m0e_20261110_v22", "m0e_20261110_v17"
OLD_PATCH = "79ee7d9d931d8658f699fa49fed5a5e9"
BASE = "297e54fd105e974cdf401e5b4d20253a22c16f90"
V22_SEAL = ("966f8b8c41846e80d40972e4b07ff3e8", "dd4cdd9a0083aa9e2f9bdeffff50e467", "1d77fc909cbde220bca1ded2531dafc1")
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
    "serving/m0e_20261110_v18": ("c39d2b4aafd41ba6ea0c4d52ddf9e0d4", "90f7158a0613e8b6c1e2c94405135187", "022a6325e558fa7593bd78b1da1813d1"),
    "serving/m0e_20261110_v19": ("bf7825e092a61285c51225b23a310f9d", "718ca1bc4e1efceadc158ff78e98ebe2", "c541a41016516c1f0769ea9a7725b735"),
    "serving/m0e_20261110_v20": ("ff84c3889536694387229e7d847acf47", "b76631ee7b1508db6905c3ef2b8dd35d", "bcbfef658507a0690e2e29df538369bd"),
    "serving/m0e_20261110_v21": ("63852c88947aa26d57c530c51aeec9cb", "a2e8d96adcdb0aba235b59536987ab96", "a2a4593781172094dcfa22cf7a580214"),
    "serving/m0e_20261110_v22": V22_SEAL}.items()}
NOT_COMPARED = {"REPORT.md", "STAGES.log", "MD5SUMS_m0e", "PINS_m0e.md5", "DECISIONS.log.t3", "tools/v21_to_v22.diff",
                "tools/v22_to_v23.diff"}
REMOVED = {"tools/seal_v22.py", "tools/run_tests_v22.sh"}
ADDED = {"tools/run_tests_v23.sh", "tools/repin_v23.py", "tools/seal_v23.py", "tools/prereg_v23_section0.md",
         "manifest/proof_dependencies.md5"}
RAW = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md", "box/realprobe_297e54fd.py", "PR_DESCRIPTION.md", "DESIGN_m0e_selftest.md"}
REPINNED = {  # every file tools/repin_v23.py writes -> its source (v22's file, or the v2 packet's) and the reason
    "patch.diff": ("v2:patch.diff", "the v2 patch"),
    "manifest/tree_m0e.md5": ("v2:TREE", "the v2 packet's tree md5s (5 change against v22's)"),
    "box/m0e_score.py": ("v22", "EXPECTED_PATCH_MD5"),
    "box/stage2b_score.py": ("v22", "PATCH_MD5"),
    "box/run_m0e.sh": ("v22", "the patch named in the line-5 comment"),
    "tests/fixtures_scorer.py": ("v22", "X17a the v2 patch literal; X17c 79ee7d9d refused"),
    "tests/fixtures_stage2b.py": ("v22", "P0's literal; L4b an overlay of 79ee7d9d refused"),
    "tests/image_dryrun.py": ("v22", "the overlay's patch literal"),
    "tests/fixtures_cpu.py": ("v2:tests/fixtures_cpu.py", "the v2 packet's fixtures; its usage path"),
    "tests/prove_device_code.py": ("v2:tests/prove_device_code.py", "the v2 packet's proof (--ref-tree); item 10's record read from that packet"),
    "tools/run_tests_v23.sh": ("v22:tools/run_tests_v22.sh", "v22's runner re-pinned: md5, the 79ee7d9d reference tree, counts, controls, the v2 packet's stage-1 runner"),
    "manifest/proof_dependencies.md5": ("new", "Sol's v2 stage-1 N1: the md5s of the files outside this packet the proofs read"),
    "PREREG_m0e.md": ("v22", "section 0 (tools/prereg_v23_section0.md, md5 filled in) ahead of v22's text kept as written"),
    "box/operator/SESSION_DIFF.md": ("v22", "title and section 23 (no session change)"),
}
CHANGED = {f: r for f, (_, r) in REPINNED.items() if f not in ADDED}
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


def v22_text(f: str) -> str:
    t = (V22 / f).read_text()
    return t if f in RAW else t.replace(OLD_PATH, NEW_PATH)


def v17_text(f: str) -> str:
    return (V17 / f).read_text().replace(V17_PATH, NEW_PATH)


def repin():
    spec = importlib.util.spec_from_file_location("repin_v23", V23 / "tools/repin_v23.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RP = repin()
V2, V2_TREE = RP.V2, RP.V2_TREE   # the v2 patch packet comes from the re-pin's one knob (V2_TAG)


def source_text(f: str) -> tuple:
    src = REPINNED[f][0]
    if src == "new":
        return "/dev/null", ""
    if src.startswith("v2:"):
        rel = V2_TREE if src == "v2:TREE" else src[3:]
        return f"{V2.name}/{rel}", (V2 / rel).read_text()
    rel = src.split(":", 1)[1] if ":" in src else f
    return f"v22/{rel}", v22_text(rel)


def recorded_diff(new: str) -> str:
    out = io.StringIO()
    out.write(f"# v22 ({OLD_PATH}) -> v23 ({NEW_PATH}): the v22 job re-pinned to the v2 patch {new} by tools/repin_v23.py; each\n"
              "# re-pinned file against its source (v22's, its packet path read as v23's, or the v2 packet's), then the docs.\n")
    for f in sorted(REMOVED):
        out.write(f"# REMOVED {f}\n")
    for f in sorted(ADDED):
        out.write(f"# ADDED {f}" + (f" md5 {md5(V23 / f)}" if f != "tools/seal_v23.py" else "") + "\n")
    for f in sorted(CHANGED):
        out.write(f"# CHANGED {f}: {CHANGED[f]}\n")
    out.write(f"# patch.diff = serving/{V2.name}/patch.diff (md5 {new}); manifest/tree_m0e.md5 = its {V2_TREE}\n")
    for f in sorted(REPINNED):
        if f == "patch.diff":
            continue
        label, src = source_text(f)
        out.writelines(difflib.unified_diff(src.splitlines(keepends=True), (V23 / f).read_text().splitlines(keepends=True),
                                            label, f"v23/{f}", n=2))
    out.writelines(difflib.unified_diff(v22_text("manifest/tree_m0e.md5").splitlines(keepends=True),
                                        (V23 / "manifest/tree_m0e.md5").read_text().splitlines(keepends=True),
                                        "v22/manifest/tree_m0e.md5", "v23/manifest/tree_m0e.md5", n=0))
    out.writelines(difflib.unified_diff([], (V23 / "tools/prereg_v23_section0.md").read_text().splitlines(keepends=True),
                                        "/dev/null", "v23/tools/prereg_v23_section0.md", n=0))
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


def check_sync(rows: list):
    """SYNC_FILES.txt (v22's bytes): its packet lines expand, as the operator expands them (directories = every file under
    them minus __pycache__), to exactly the sealed files plus MD5SUMS_m0e and REPORT.md."""
    t = [ln for ln in (V23 / "box/operator/SYNC_FILES.txt").read_text().splitlines() if ln and not ln.startswith("#")]
    pkt = f"{REL}/"
    got = set()
    for x in (y for y in t if y.startswith(pkt)):
        q = REPO / x
        if x.endswith("/"):
            got |= {str(f.relative_to(V23)) for f in q.rglob("*") if f.is_file() and "__pycache__" not in f.parts}
        else:
            got.add(x[len(pkt):])
    want = set(rows) | {"MD5SUMS_m0e", "REPORT.md"}
    if got != want or any(g.startswith("tests/out/") for g in got):
        refuse(f"box/operator/SYNC_FILES.txt: the packet lines expand to {sorted(got - want)[:3]} extra, {sorted(want - got)[:3]} missing")


def stage1_state(new: str) -> str:
    p = V2 / "STAGES.log"
    if not p.exists():
        return "not recorded yet (no STAGES.log in the v2 packet)"
    lines = [ln for ln in p.read_text().splitlines() if ln.startswith("STAGE 1 ") and f"md5={new}" in ln]
    if any(not ln.startswith(f"STAGE 1 PASS md5={new} ") for ln in lines):
        refuse(f"the v2 packet's STAGES.log records a stage-1 result for {new} other than PASS")
    return "PASS recorded" if lines else "not recorded yet"


def main() -> int:
    write = "--write-diff" in sys.argv[1:]
    rp = RP
    exp = rp.expected()   # reads the v2 packet's files, each matched against its MD5SUMS
    new = rp.md5(exp["patch.diff"])
    if set(exp) != set(REPINNED):
        refuse(f"tools/repin_v23.py computes {sorted(set(exp) ^ set(REPINNED))} beyond / short of the declared re-pin")
    if (V23 / "patch.diff").read_bytes() != (V2 / "patch.diff").read_bytes() or md5(V23 / "patch.diff") != new or new == OLD_PATCH:
        refuse("patch.diff is not the v2 packet's patch")
    s1 = stage1_state(new)
    for name, w in zip(("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"), V22_SEAL):
        if md5(V22 / name) != w:
            refuse(f"v22's {name} changed")
    have, v22 = files_of(V23), files_of(V22)
    want = (v22 - REMOVED) | ADDED
    if have != want:
        refuse(f"the file set is not v22's - REMOVED + ADDED: extra {sorted(have - want)}, missing {sorted(want - have)}")
    for f in sorted(have - ADDED - set(CHANGED)):
        if (V23 / f).read_bytes() != v22_text(f).encode():
            refuse(f"{f} is not declared CHANGED but differs from v22's (packet path read as v22's)")
    for f, b in exp.items():
        if (V23 / f).read_bytes() != b:
            refuse(f"{f} is not what tools/repin_v23.py computes (run it with --write, rerun the tests, then seal)")
    for f in sorted(CHANGED):
        if (V23 / f).read_text() == v22_text(f):
            refuse(f"{f} is declared CHANGED but equals v22's")
    rd = recorded_diff(new)
    if write:
        (V23 / "tools/v22_to_v23.diff").write_text(rd)
        print(f"wrote tools/v22_to_v23.diff ({len(rd.splitlines())} lines); rerun without --write-diff to seal")
        return 0
    if not (V23 / "tools/v22_to_v23.diff").is_file() or (V23 / "tools/v22_to_v23.diff").read_text() != rd:
        refuse("tools/v22_to_v23.diff is not the recorded diff (run --write-diff, review it, then seal)")
    files, links, sums = git_archive_listing()
    if ((V23 / "manifest/297e54fd_files.txt").read_text().splitlines() != files
            or (V23 / "manifest/297e54fd_symlinks.tsv").read_text().splitlines() != links
            or (V23 / "manifest/base_297e54fd.md5").read_text().splitlines() != sums):
        refuse("the 297e54fd manifests are not the git archive's file list, symlinks and md5s")
    pre = (V23 / "PREREG_m0e.md").read_text()
    v22_pre = (V22 / "PREREG_m0e.md").read_text().split("\n", 1)[1]
    if v22_pre not in pre or not all(t in pre for t in (new, "**The GO (Yannic, 2026-11-11 ~22:42 UTC, AskUserQuestion", "replaces the\nb581a51e and 5714677b GOs", "Sol's stage 1 re-check of v2c",
                                                         "Sol's review of the sealed v23 packet", "Cap 90 GPU-min",
                                                         "numerics-only exemption", "v16's 20 stage 3 items", "900 s", "86.17 GPU-min")):
        refuse("PREREG_m0e.md lacks v22's text, the patch md5 or the new GO and its conditions")
    sd, sd22 = (V23 / "box/operator/SESSION_DIFF.md").read_text(), v22_text("box/operator/SESSION_DIFF.md")
    i, j = sd.index("## 23. v23"), sd.index("## Unchanged (inherited behaviour")
    back = (sd[:i] + sd[j:]).replace("kept in v14 and v16 to v23 (the two", "kept in v14 and v16 to v22 (the two")
    if back.split("\n", 1)[1] != sd22.split("\n", 1)[1]:
        refuse("box/operator/SESSION_DIFF.md is not v22's plus its title and section 23")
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
    if any(V23.rglob("__pycache__")) or any(V23.rglob("*.pyc")):
        refuse("a __pycache__ or .pyc is in the packet")
    modes = [str(p.relative_to(V23)) for p in [V23, *V23.rglob("*")]
             if not (p.stat().st_mode & (stat.S_IROTH | (stat.S_IXOTH if p.is_dir() else 0))) == (stat.S_IROTH | (stat.S_IXOTH if p.is_dir() else 0))]
    if modes:
        refuse(f"files without o+r or directories without o+rx: {modes[:5]}")
    pins = ("".join(f"{md5(V23 / f)}  {REL / f}\n" for f in OWN) + "".join(f"{h}  {f}\n" for f, h in TINY.items())
            + "".join(f"{h}  {f}\n" for f, h in REUSED.items()))
    (V23 / "PINS_m0e.md5").write_text(pins)
    skip = {"REPORT.md", "MD5SUMS_m0e", "STAGES.log", "DECISIONS.log.t3"}
    rows = sorted(str(p.relative_to(V23)) for p in V23.rglob("*") if p.is_file() and str(p.relative_to(V23)) not in skip
                  and not str(p.relative_to(V23)).startswith("tests/out/"))
    check_sync(rows)
    (V23 / "MD5SUMS_m0e").write_text("".join(f"{md5(V23 / r)}  ./{r}\n" for r in rows))
    for p in (V23 / "PINS_m0e.md5", V23 / "MD5SUMS_m0e"):
        p.chmod(p.stat().st_mode | stat.S_IROTH)
    for line in (V23 / "PINS_m0e.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(REPO / f) == h, f
    for line in (V23 / "MD5SUMS_m0e").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(V23 / f) == h, f
    n_same = len(have - ADDED - set(CHANGED))
    print(f"patch {new} (the v2 packet's; v22's was {OLD_PATCH[:8]}); {n_same} files = v22's apart from the packet path, "
          f"{len(REPINNED)} re-pinned by tools/repin_v23.py (byte-equal, docs included), {len(ADDED)} added, {len(REMOVED)} removed "
          f"(tools/v22_to_v23.diff, {len(rd.splitlines())} lines); the sync list = the sealed files + MD5SUMS + REPORT; manifests "
          f"re-derived; docs checked; v1-v22 seals intact; STAGE 1 PASS for {new[:8]}: {s1}; PINS {len(OWN) + len(TINY) + len(REUSED)} "
          f"lines; MD5SUMS {len(rows)} files")
    for n in ("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"):
        print(f"{md5(V23 / n)}  {REL / n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
