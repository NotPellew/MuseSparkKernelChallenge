#!/usr/bin/env python3
"""Seal the M0e v28 packet (stdlib only), from the repo root, ONLY after every test has run on the final bytes:

  SGL_REPO=<git repo with 297e54fd> python3 -I -B serving/m0e_20261116_v28/tools/seal_v28.py [--write-diff]

v28 = v27 (serving/m0e_20261114_v27, sealed e0b2cd08 / 7647a186 / 65db7d58; its H200 run ended INCOMPLETE: the extension's
stock stage spent its 240-s cap in the stock path's one-time JIT build) plus the minimal repair (the jit warm-up stages, one
JIT cache for the extension) and Fable's v27 E-D fix, on the same patch (v2e, eaeb7407). This tool refuses unless:
- the re-pin is not provisional; patch.diff is v27's and the v2e packet's (eaeb7407), and the v2e packet's STAGES.log
  records no stage-1 result for it other than PASS; M1's bounds are v27's;
- the file set is v27's minus REMOVED plus ADDED; the re-pinned files (PREREG_m0e.md, tools/run_tests_v28.sh) are byte for
  byte what tools/repin_v28.py computes;
- every hand-changed file (HAND) differs from v27's, and tools/v27_to_v28.diff is the recorded diff; SESSION_DIFF.md is
  v27's plus its title and section 28; the launcher's jit caps are the ones PREREG section 0 names;
- every other file is v27's bytes (the packet path read as v28's): the scorers of stages 2b and 3, the stop plan, the
  deadlines, the operator files, the extension's plan and items, the memory part;
- 11cb23e8 and 75f5bab8 appear only where v27 allowed them; in PINS_m0e.md5 patch.diff is pinned at eaeb7407 and
  75f5bab8 only as the memory part's v2c arm;
- the sync list expands to exactly the sealed files plus MD5SUMS_m0e and REPORT.md; the 297e54fd manifests re-derived
  from SGL_REPO; PREREG names the patch md5, the GO state, the cap and budget, the repair, and holds v27's text as written;
- the v1 to v27 packets still match their seals; the reused pins have their bytes; no __pycache__ or .pyc.
Then sets every file a+r and every directory a+rx, writes PINS_m0e.md5 (v27's list) and MD5SUMS_m0e, verifies both and
prints the three seal md5s.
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

V28 = Path(__file__).resolve().parents[1]
REPO = V28.parents[1]
V27 = REPO / "serving/m0e_20261114_v27"
V2 = REPO / "serving/m0e_v2e_20261114"
REL = V28.relative_to(REPO)
NEW_PATH, OLD_PATH = "m0e_20261116_v28", "m0e_20261114_v27"
PATCH = "eaeb74070b41fcbaa84061d684799290"
OLD_PATCH = "11cb23e8d49abd6c166fbf2f553a08b0"
V2C_PATCH = "75f5bab8c5508f7b3e2645d2ce5fa42a"
BASE = "297e54fd105e974cdf401e5b4d20253a22c16f90"
V27_SEAL = ("e0b2cd080915d6551fb9541c4483b7d2", "7647a186d4522da2fecd2a12b1e89678", "65db7d58619cb93a1adfb1b88b5b69f1")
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
    "serving/m0e_20261110_v22": ("966f8b8c41846e80d40972e4b07ff3e8", "dd4cdd9a0083aa9e2f9bdeffff50e467", "1d77fc909cbde220bca1ded2531dafc1"),
    "serving/m0e_20261111_v23": ("a78453c2029a22dac8e66cf5ca4fd47e", "83b14be3f92d681f420ec32bc596680d", "c0b63083371c6d8e776e398088729117"),
    "serving/m0e_20261113_v24": ("e51fe9626050898eef50b441461e70f6", "8f56bd5beaca22f2bb4091f6343dbcc9", "9220fa05a484344dc94b7908946aea13"),
    "serving/m0e_20261113_v25": ("251a51ecec3f658e5622027c8213c7e3", "b7c3c603b5d18257373962a6b1207fd1", "4fddb5130481be1856bdc2005f105180"),
    "serving/m0e_20261114_v26": ("fa6d7eb6475701c9878786ac734dce20", "917dba174bbb625e041f0e62c869800d", "e4dbc3c351c3ebcad58464408ce3bc3d"),
    "serving/m0e_20261114_v27": V27_SEAL}.items()}
NOT_COMPARED = {"REPORT.md", "STAGES.log", "MD5SUMS_m0e", "PINS_m0e.md5", "DECISIONS.log.t3", "tools/v26_to_v27.diff",
                "tools/v27_to_v28.diff", "BRIEF_fable_v27.md", "DECISION_fable_v27.md"}   # v27's design-call files are its history
REMOVED = {"tools/seal_v27.py", "tools/run_tests_v27.sh", "tools/repin_v27.py", "tools/prereg_v27_section0.md"}
ADDED = {"tools/run_tests_v28.sh", "tools/repin_v28.py", "tools/seal_v28.py", "tools/prereg_v28_section0.md"}
RAW = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md", "box/realprobe_297e54fd.py", "PR_DESCRIPTION.md", "DESIGN_m0e_selftest.md"}
REPINNED = {"PREREG_m0e.md": "section 0 (tools/prereg_v28_section0.md, md5 filled in) ahead of v27's text kept as written",
            "tools/run_tests_v28.sh": "v27's runner: its name, V27, one fail-first control on v27's scorer (SOLD4 / SOLD5), the count"}
HAND = {  # v27's files changed by hand (recorded in tools/v27_to_v28.diff)
    "box/run_m0e.sh": "the jit and jit_forced stages before stock, their caps, SGLANG_JIT_CACHE_DIR=/tmp/v2e_jit for every extension stage",
    "box/v2e_probe.py": "the jit stage (report only: the stock path's JIT builds, timed); load_jit calls recorded with their arguments",
    "box/v2e_score.py": "E-D: S3 accepts an item's dispatch records only if num's layer record for it says fast (Fable's v27 call, section 8)",
    "tests/fixtures_v2e_score.py": "SOLD1-SOLD7 (Sol's v27 rows and the K / B item)",
    "tests/mutation_v2e_score.py": "pair mutants: each item's layer flag / layer record / num record together with its digests",
    "tests/test_ext_section.py": "the jit stages in T1 / T5 / T6, T7 (a hanging jit stage), the caps line read from the launcher",
    "tests/dryrun_flow.py": "S1x: the jit stages before stock",
    "tests/v2e_dryrun_local.py": "the jit stages, one shared JIT cache, pinned containers (Yannic's CPU rule)",
    "box/operator/SESSION_DIFF.md": "title and section 28 (no session code change)",
}
ALLOW_OLD_V2D = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md", "tests/fixtures_scorer.py", "tests/fixtures_stage2b.py",
                 "tools/repin_v28.py", "tools/seal_v28.py", "tools/prereg_v28_section0.md", "tools/run_tests_v28.sh",
                 "manifest/proof_dependencies.md5", "PR_DESCRIPTION.md", "DESIGN_m0e_selftest.md", "tests/fixtures_cpu.py",
                 "tests/prove_device_code.py", "box/run_m0e.sh"}
ALLOW_OLD = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md", "box/run_m0e.sh", "box/mem_probe.py", "tests/fixtures_scorer.py",
             "tests/fixtures_stage2b.py", "tools/seal_v28.py",
             "PR_DESCRIPTION.md", "DESIGN_m0e_selftest.md",
             "manifest/proof_dependencies.md5",   # v2c's patch.diff is a proof dependency, listed by its md5
             "tests/fixtures_cpu.py"}             # v2d's fixtures compare against v2c's patch (V2C_PATCH_MD5)
OWN = ["PREREG_m0e.md", "patch.diff", "box/run_m0e.sh", "box/flow.sh", "box/detached.sh", "box/m0e_probe.py", "box/m0e_score.py",
       "box/realprobe_297e54fd.py", "box/stage2b_arm.py", "box/make_overlay_m0e.py", "box/stage2b_score.py", "box/stage2b_handoff.py",
       "box/verdicts.py", "box/idle_guard.py", "box/strict_schema.py", "box/operator/session.py", "box/operator/stop_plan.py",
       "manifest/items.json", "manifest/fetch_plan.json", "manifest/tree_m0e.md5", "manifest/297e54fd_files.txt",
       "manifest/297e54fd_symlinks.tsv", "manifest/base_297e54fd.md5", "manifest/image/index_f832b5c3.json",
       "manifest/image/amd64_manifest_f7876bef.json", "manifest/image/config_f3a303d4.json",
       # v24: the memory part's box inputs
       "box/mem_probe.py", "box/mem_report.py", "manifest/fetch_plan_mem.json", "manifest/v2c_patch.diff", "manifest/tree_v2c.md5",
       # v26: the extension's box inputs
       "box/v2e_probe.py", "box/v2e_score.py", "manifest/fetch_plan_ext.json", "manifest/items_ext.json"]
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
          "serving/m0_20261104_gate/box/gate_lib.py": "610a74c0301c2bfc4a8379bdb484892e",
          "dev/research/timing_table/tools/p4_validity.py": "d6ec8217f18e1d4a36edb2b3df0031a1"}   # v26: box/v2e_score.py imports it
GO_TERMS = ("**The GO: none in this packet.**", "**Cap: 60 GPU-min**", "**59.0 GPU-min**", "446,595,635 and 335,880,934 B",
            "### 0.R The repair", "SGLANG_JIT_CACHE_DIR=/tmp/v2e_jit", "### 0.E The E-D fix", "a further\nBLOCKING finding")


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def refuse(msg: str):
    raise SystemExit(f"REFUSED: {msg}")


def files_of(pkt: Path) -> set:
    return {str(p.relative_to(pkt)) for p in pkt.rglob("*") if p.is_file() and not str(p.relative_to(pkt)).startswith("tests/out/")
            and str(p.relative_to(pkt)) not in NOT_COMPARED and not p.name.startswith("REVIEW_")}


def v27_text(f: str) -> str:
    t = (V27 / f).read_text()
    return t if f in RAW else t.replace(OLD_PATH, NEW_PATH)


def repin():
    spec = importlib.util.spec_from_file_location("repin_v28", V28 / "tools/repin_v28.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def recorded_diff(new: str) -> str:
    out = io.StringIO()
    out.write(f"# v27 ({OLD_PATH}) -> v28 ({NEW_PATH}): v27 plus the stock-path JIT warm-up and the E-D fix, on the same patch {new}.\n"
              "# Each re-pinned and hand-changed file against v27's (its packet path read as v28's); every added file by md5.\n")
    for f in sorted(REMOVED):
        out.write(f"# REMOVED {f}\n")
    for f in sorted(ADDED):
        out.write(f"# ADDED {f}" + (f" md5 {md5(V28 / f)}" if f != "tools/seal_v28.py" else "") + "\n")
    for f, why in sorted({**{k: v for k, v in REPINNED.items() if k not in ADDED}, **HAND}.items()):
        out.write(f"# CHANGED {f}: {why}\n")
    for f in sorted((set(REPINNED) | set(HAND)) - ADDED):
        out.writelines(difflib.unified_diff(v27_text(f).splitlines(keepends=True), (V28 / f).read_text().splitlines(keepends=True),
                                            f"v27/{f}", f"v28/{f}", n=2))
    out.writelines(difflib.unified_diff(v27_text("tools/run_tests_v27.sh").splitlines(keepends=True),
                                        (V28 / "tools/run_tests_v28.sh").read_text().splitlines(keepends=True), "v27/tools/run_tests_v27.sh",
                                        "v28/tools/run_tests_v28.sh", n=1))
    return out.getvalue()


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
    """SYNC_FILES.txt: its packet lines expand, as the operator expands them (directories = every file under them minus
    __pycache__), to exactly the sealed files plus MD5SUMS_m0e and REPORT.md."""
    t = [ln for ln in (V28 / "box/operator/SYNC_FILES.txt").read_text().splitlines() if ln and not ln.startswith("#")]
    pkt = f"{REL}/"
    got = set()
    for x in (y for y in t if y.startswith(pkt)):
        q = REPO / x
        if x.endswith("/"):
            got |= {str(f.relative_to(V28)) for f in q.rglob("*") if f.is_file() and "__pycache__" not in f.parts}
        else:
            got.add(x[len(pkt):])
    want = set(rows) | {"MD5SUMS_m0e", "REPORT.md"}
    if got != want or any(g.startswith("tests/out/") for g in got):
        refuse(f"box/operator/SYNC_FILES.txt: the packet lines expand to {sorted(got - want)[:3]} extra, {sorted(want - got)[:3]} missing")


def stage1_state(new: str) -> str:
    p = V2 / "STAGES.log"
    if not p.exists():
        return "not recorded yet (no STAGES.log in the v2e packet)"
    lines = [ln for ln in p.read_text().splitlines() if ln.startswith("STAGE 1 ") and f"md5={new}" in ln]
    if any(not ln.startswith(f"STAGE 1 PASS md5={new} ") for ln in lines):
        refuse(f"the v2e packet's STAGES.log records a stage-1 result for {new} other than PASS")
    return "PASS recorded" if lines else "not recorded yet"


def set_modes():
    """a+r on every file, a+rx on every directory (and on files already executable by their owner)."""
    for p in [V28, *V28.rglob("*")]:
        m = p.stat().st_mode
        want = m | stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
        if p.is_dir() or m & stat.S_IXUSR:
            want |= stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        if want != m:
            p.chmod(want)


def main() -> int:
    write = "--write-diff" in sys.argv[1:]
    if os.environ.get("REPIN_NFIX"):
        refuse("REPIN_NFIX is set: a provisional re-pin is never sealed")
    for name, w in zip(("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"), V27_SEAL):   # first: the re-pin reads v27's sums
        if md5(V27 / name) != w:
            refuse(f"v27's {name} changed")
    rp = repin()
    try:
        exp = rp.expected()
    except SystemExit as exc:   # the re-pin's own refusals are the seal's
        refuse(f"tools/repin_v28.py refuses: {exc}")
    except Exception as exc:  # noqa: BLE001 - any other failure of the re-pin is a refusal too, never a crash
        refuse(f"tools/repin_v28.py failed: {type(exc).__name__}: {exc}")
    sc_spec = importlib.util.spec_from_file_location("v2e_score_for_seal", V28 / "box/v2e_score.py")
    sc = importlib.util.module_from_spec(sc_spec)
    sc_spec.loader.exec_module(sc)
    if any(not isinstance(sc.M1_ANALYTIC.get(rs), int) for rs in ("U", "A")) or (sc.m1_bound("U"), sc.m1_bound("A")) != (446_595_635, 335_880_934):
        refuse("M1's bounds in box/v2e_score.py are not v27's (446,595,635 and 335,880,934 B)")
    new = rp.md5(exp["patch.diff"]) if "patch.diff" in exp else md5(V28 / "patch.diff")
    if set(exp) != set(REPINNED):
        refuse(f"tools/repin_v28.py computes {sorted(set(exp) ^ set(REPINNED))} beyond / short of the declared re-pin")
    if not ((V28 / "patch.diff").read_bytes() == (V27 / "patch.diff").read_bytes() == (V2 / "patch.diff").read_bytes()) or new != PATCH:
        refuse("patch.diff is not v27's and the v2e packet's patch (eaeb7407)")
    s1 = stage1_state(new)
    have, v26 = files_of(V28), files_of(V27)
    want = (v26 - REMOVED) | ADDED
    if have != want:
        refuse(f"the file set is not v27's - REMOVED + ADDED: extra {sorted(have - want)}, missing {sorted(want - have)}")
    changed = (set(REPINNED) - ADDED) | set(HAND)
    for f in sorted(have - ADDED - changed):
        if (V28 / f).read_bytes() != v27_text(f).encode():
            refuse(f"{f} is not declared CHANGED but differs from v27's (packet path read as v27's)")
    for f, b in exp.items():
        if (V28 / f).read_bytes() != b:
            refuse(f"{f} is not what tools/repin_v28.py computes (run it with --write, rerun the tests, then seal)")
    for f in sorted(changed):
        if (V28 / f).read_text() == v27_text(f):
            refuse(f"{f} is declared CHANGED but equals v27's")
    hits = sorted(f for f in have if OLD_PATCH[:8] in (V28 / f).read_text(errors="replace") and f not in ALLOW_OLD_V2D)
    if hits:
        refuse(f"11cb23e8 (v25's patch) appears outside the history / refusal / dependency files: {hits}")
    hits = sorted(f for f in have if V2C_PATCH[:8] in (V28 / f).read_text(errors="replace") and f not in ALLOW_OLD and f not in ALLOW_OLD_V2D)
    if hits:
        refuse(f"75f5bab8 appears outside v24's allowed files: {hits}")
    for f, lit in (("box/m0e_score.py", f'EXPECTED_PATCH_MD5 = "{new}"'), ("box/stage2b_score.py", f'PATCH_MD5 = "{new}"')):
        if lit not in (V28 / f).read_text():
            refuse(f"{f} does not name the v2e patch as the run identity")
    rd = recorded_diff(new)
    if write:
        (V28 / "tools/v27_to_v28.diff").write_text(rd)
        print(f"wrote tools/v27_to_v28.diff ({len(rd.splitlines())} lines); rerun without --write-diff to seal")
        return 0
    if not (V28 / "tools/v27_to_v28.diff").is_file() or (V28 / "tools/v27_to_v28.diff").read_text() != rd:
        refuse("tools/v27_to_v28.diff is not the recorded diff (run --write-diff, review it, then seal)")
    files, links, sums = git_archive_listing()
    if ((V28 / "manifest/297e54fd_files.txt").read_text().splitlines() != files
            or (V28 / "manifest/297e54fd_symlinks.tsv").read_text().splitlines() != links
            or (V28 / "manifest/base_297e54fd.md5").read_text().splitlines() != sums):
        refuse("the 297e54fd manifests are not the git archive's file list, symlinks and md5s")
    pre = (V28 / "PREREG_m0e.md").read_text()
    missing = [t for t in (new,) + GO_TERMS if t not in pre.split("\n---\n", 1)[0]]
    if (V27 / "PREREG_m0e.md").read_text() not in pre or missing:
        refuse(f"PREREG_m0e.md lacks v27's text, or section 0 lacks: {missing[:3]}")
    caps = next((ln for ln in (V28 / "box/run_m0e.sh").read_text().splitlines() if ln.startswith("EXT_FETCH=")), "")
    for k in ("EXT_JIT", "EXT_JIT_FORCED"):
        v = next((x.split("=", 1)[1] for x in caps.split() if x.startswith(f"{k}=")), None)
        if v is None or not v.isdigit() or f"`{k}={v}`" not in pre.split("\n---\n", 1)[0]:
            refuse(f"the launcher's {k} ({v}) is not the cap PREREG section 0 names")
    sd, sd26 = (V28 / "box/operator/SESSION_DIFF.md").read_text(), v27_text("box/operator/SESSION_DIFF.md")
    i, j = sd.index("## 28. v28"), sd.index("## Unchanged (inherited behaviour")
    back = (sd[:i] + sd[j:]).replace("kept in v14 and v16 to v28 (the two", "kept in v14 and v16 to v27 (the two")
    if back.split("\n", 1)[1] != sd26.split("\n", 1)[1]:
        refuse("box/operator/SESSION_DIFF.md is not v27's plus its title and section 28")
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
    if any(V28.rglob("__pycache__")) or any(V28.rglob("*.pyc")):
        refuse("a __pycache__ or .pyc is in the packet")
    set_modes()
    modes = [str(p.relative_to(V28)) for p in [V28, *V28.rglob("*")]
             if not (p.stat().st_mode & (stat.S_IROTH | (stat.S_IXOTH if p.is_dir() else 0))) == (stat.S_IROTH | (stat.S_IXOTH if p.is_dir() else 0))]
    if modes:
        refuse(f"files without o+r or directories without o+rx: {modes[:5]}")
    pins = ("".join(f"{md5(V28 / f)}  {REL / f}\n" for f in OWN) + "".join(f"{h}  {f}\n" for f, h in TINY.items())
            + "".join(f"{h}  {f}\n" for f, h in REUSED.items()))
    (V28 / "PINS_m0e.md5").write_text(pins)
    v2c_pins = [ln for ln in pins.splitlines() if V2C_PATCH[:8] in ln]
    if v2c_pins != [f"{V2C_PATCH}  {REL / 'manifest/v2c_patch.diff'}"] or f"{new}  {REL / 'patch.diff'}" not in pins.splitlines() \
            or any(OLD_PATCH[:8] in ln for ln in pins.splitlines()):
        refuse(f"PINS_m0e.md5: patch.diff must be pinned at {new[:8]}, 75f5bab8 only as the v2c arm, 11cb23e8 nowhere: {v2c_pins}")
    skip = {"REPORT.md", "MD5SUMS_m0e", "STAGES.log", "DECISIONS.log.t3"}
    rows = sorted(str(p.relative_to(V28)) for p in V28.rglob("*") if p.is_file() and str(p.relative_to(V28)) not in skip
                  and not str(p.relative_to(V28)).startswith("tests/out/") and not p.name.startswith("REVIEW_"))
    check_sync(rows)
    (V28 / "MD5SUMS_m0e").write_text("".join(f"{md5(V28 / r)}  ./{r}\n" for r in rows))
    set_modes()
    for line in (V28 / "PINS_m0e.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(REPO / f) == h, f
    for line in (V28 / "MD5SUMS_m0e").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(V28 / f) == h, f
    n_same = len(have - ADDED - changed)
    print(f"patch {new} (v27's, the v2e packet's); {n_same} files = v27's apart from the packet path, {len(REPINNED)} re-pinned by "
          f"tools/repin_v28.py, {len(HAND)} changed by hand, {len(ADDED)} added, {len(REMOVED)} removed (tools/v27_to_v28.diff, "
          f"{len(rd.splitlines())} lines); old patch md5s only where allowed; the sync list = the sealed files + MD5SUMS + REPORT; "
          f"manifests re-derived; PREREG checked; v1-v27 seals intact; modes a+r / a+rx; STAGE 1 PASS for {new[:8]}: {s1}; "
          f"PINS {len(OWN) + len(TINY) + len(REUSED)} lines; MD5SUMS {len(rows)} files")
    for n in ("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"):
        print(f"{md5(V28 / n)}  {REL / n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
