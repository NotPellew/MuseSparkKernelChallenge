#!/usr/bin/env python3
"""Seal the M0e v27 packet (stdlib only), from the repo root, ONLY after every test has run on the final bytes:

  SGL_REPO=<git repo with 297e54fd> python3 -I -B serving/m0e_20261114_v27/tools/seal_v27.py [--write-diff]

v27 = v26 (serving/m0e_20261114_v26, sealed fa6d7eb6 / 917dba17 / e4dbc3c3; Sol's QA FIX FIRST, B1-B4:
serving/m0e_20261114_v26/REVIEW_v26_sol.md) plus those fixes only, on the same patch (v2e, eaeb7407). This tool refuses
unless:
- the re-pin is not provisional (REPIN_NFIX unset); patch.diff is v26's and the v2e packet's (eaeb7407), and the v2e
  packet's STAGES.log records no stage-1 result for it other than PASS (the state is printed); M1's bounds are set;
- the file set is v26's minus REMOVED (v26's seal, re-pin, runner and PREREG template) plus ADDED (v27's);
- the re-pinned files (PREREG_m0e.md, tools/run_tests_v27.sh) are byte for byte what tools/repin_v27.py computes;
- every hand-changed file (HAND) differs from v26's, and tools/v26_to_v27.diff is the recorded diff (each changed file
  against v26's, every added file by md5); SESSION_DIFF.md is v26's plus its title and section 27;
- every other file is v26's bytes (the packet path read as v27's): the launcher, the scorers of stages 2b and 3, the
  operator files, the stop plan, the deadlines, the extension's plan and items, M1's numbers, B2's bound;
- 11cb23e8 and 75f5bab8 appear only where v26 allowed them; in PINS_m0e.md5 patch.diff is pinned at eaeb7407 and
  75f5bab8 only as the memory part's v2c arm;
- the sync list expands to exactly the sealed files plus MD5SUMS_m0e and REPORT.md; the 297e54fd manifests re-derived
  from SGL_REPO; PREREG names the patch md5, the GO state, the cap and budget, the fixes' rules and the memory scope and
  holds v26's text as written;
- the v1 to v26 packets still match their seals; the tiny-model tools, client.py and the reused pins (p4_validity.py
  among them) have their bytes; no __pycache__ or .pyc.
Then sets every file a+r and every directory a+rx, checks that, writes PINS_m0e.md5 (v26's list) and MD5SUMS_m0e (every
file except REPORT.md, STAGES.log, DECISIONS.log.t3, MD5SUMS_m0e and tests/out/), verifies both and prints the three seal
md5s.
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

V27 = Path(__file__).resolve().parents[1]
REPO = V27.parents[1]
V26 = REPO / "serving/m0e_20261114_v26"
V2 = REPO / "serving/m0e_v2e_20261114"
REL = V27.relative_to(REPO)
NEW_PATH, OLD_PATH = "m0e_20261114_v27", "m0e_20261114_v26"
PATCH = "eaeb74070b41fcbaa84061d684799290"
OLD_PATCH = "11cb23e8d49abd6c166fbf2f553a08b0"
V2C_PATCH = "75f5bab8c5508f7b3e2645d2ce5fa42a"
BASE = "297e54fd105e974cdf401e5b4d20253a22c16f90"
V26_SEAL = ("fa6d7eb6475701c9878786ac734dce20", "917dba174bbb625e041f0e62c869800d", "e4dbc3c351c3ebcad58464408ce3bc3d")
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
    "serving/m0e_20261114_v26": V26_SEAL}.items()}
NOT_COMPARED = {"REPORT.md", "STAGES.log", "MD5SUMS_m0e", "PINS_m0e.md5", "DECISIONS.log.t3", "tools/v25_to_v26.diff",
                "tools/v26_to_v27.diff"}
REMOVED = {"tools/seal_v26.py", "tools/run_tests_v26.sh", "tools/repin_v26.py", "tools/prereg_v26_section0.md"}
ADDED = {"tools/run_tests_v27.sh", "tools/repin_v27.py", "tools/seal_v27.py", "tools/prereg_v27_section0.md"}
RAW = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md", "box/realprobe_297e54fd.py", "PR_DESCRIPTION.md", "DESIGN_m0e_selftest.md"}
REPINNED = {"PREREG_m0e.md": "section 0 (tools/prereg_v27_section0.md, md5 filled in) ahead of v26's text kept as written",
            "tools/run_tests_v27.sh": "v26's runner: its name, V26, two fail-first controls on v26's scorer and report, the count"}
HAND = {  # v26's files changed by hand (recorded in tools/v26_to_v27.diff)
    "box/v2e_score.py": "Sol's v26 B1 (shared references exact), B2 (per-stage read sets required), B3 (stock / num checked for speed / S3)",
    "box/v2e_probe.py": "B1: the LL pair (L's second reading) and ref_den summed as pair_stats sums",
    "box/mem_report.py": "Sol's v26 B4 / Fable's v25 call section 7: E1, E2, the scope, the diagnostics table",
    "box/mem_probe.py": "Fable's v25 call section 7: NVML's own total recorded",
    "tests/fixtures_v2e_score.py": "the world reads the probe's read sets; SOL1-SOL7, R1-R15, P1-P9, Q1-Q10",
    "tests/mutation_v2e_score.py": "roots: loaded maps, stock inputs, identity fields; positive inconsistent denominators; other md5s",
    "tests/fixtures_mem_report.py": "SOLM1-SOLM4, E2a, K0d, D1, D2, C3",
    "tests/mutation_mem_report.py": "PASS-record counter mutants judged for the three lines' inputs (noise-equivalent ones listed)",
    "box/operator/SESSION_DIFF.md": "title and section 27 (no session code change)",
}
ALLOW_OLD_V2D = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md", "tests/fixtures_scorer.py", "tests/fixtures_stage2b.py",
                 "tools/repin_v27.py", "tools/seal_v27.py", "tools/prereg_v27_section0.md", "tools/run_tests_v27.sh",
                 "manifest/proof_dependencies.md5", "PR_DESCRIPTION.md", "DESIGN_m0e_selftest.md", "tests/fixtures_cpu.py",
                 "tests/prove_device_code.py", "box/run_m0e.sh"}
ALLOW_OLD = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md", "box/run_m0e.sh", "box/mem_probe.py", "tests/fixtures_scorer.py",
             "tests/fixtures_stage2b.py", "tools/seal_v27.py",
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
GO_TERMS = ("**The GO: none yet.**", "Yannic's separate GO", "**Cap: 60 GPU-min**", "**59.0 GPU-min**", "**120 s**",
            "**only if that pull fails or times out**", "**a lost start, not a verdict**", "446,595,635 and 335,880,934 B",
            "### 0.B1 Shared references", "statistics of one reference tensor must agree **exactly**", "the new `LL`",
            "### 0.B2 Provenance coverage", "**INCOMPLETE, never PASS or GO**", "### 0.B3 Speed provenance",
            "**A wrong tree or configuration is INVALID; a missing or\nincomplete record is INCOMPLETE.**",
            "### 0.B4 The memory report: E1 and E2", "**E1:**", "**E2:**",
            "**Scope:** the consistency rules protect the inputs of the three lines (allocated, reserved, free, total, the hook\nseconds)",
            "No further\ninvariant on a diagnostic is added.", "**N1's isolation assumption**", "`50_v2e/nsys/run/v2e.nsys-rep`",
            "a further\nBLOCKING finding after Sol's re-check goes to Fable 5.2")


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def refuse(msg: str):
    raise SystemExit(f"REFUSED: {msg}")


def files_of(pkt: Path) -> set:
    return {str(p.relative_to(pkt)) for p in pkt.rglob("*") if p.is_file() and not str(p.relative_to(pkt)).startswith("tests/out/")
            and str(p.relative_to(pkt)) not in NOT_COMPARED and not p.name.startswith("REVIEW_")}


def v26_text(f: str) -> str:
    t = (V26 / f).read_text()
    return t if f in RAW else t.replace(OLD_PATH, NEW_PATH)


def repin():
    spec = importlib.util.spec_from_file_location("repin_v27", V27 / "tools/repin_v27.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def recorded_diff(new: str) -> str:
    out = io.StringIO()
    out.write(f"# v26 ({OLD_PATH}) -> v27 ({NEW_PATH}): v26 plus the fixes of Sol's v26 QA (B1-B4) on the same patch {new}.\n"
              "# Each re-pinned and hand-changed file against v26's (its packet path read as v27's); every added file by md5.\n")
    for f in sorted(REMOVED):
        out.write(f"# REMOVED {f}\n")
    for f in sorted(ADDED):
        out.write(f"# ADDED {f}" + (f" md5 {md5(V27 / f)}" if f != "tools/seal_v27.py" else "") + "\n")
    for f, why in sorted({**{k: v for k, v in REPINNED.items() if k not in ADDED}, **HAND}.items()):
        out.write(f"# CHANGED {f}: {why}\n")
    for f in sorted((set(REPINNED) | set(HAND)) - ADDED):
        out.writelines(difflib.unified_diff(v26_text(f).splitlines(keepends=True), (V27 / f).read_text().splitlines(keepends=True),
                                            f"v26/{f}", f"v27/{f}", n=2))
    out.writelines(difflib.unified_diff(v26_text("tools/run_tests_v26.sh").splitlines(keepends=True),
                                        (V27 / "tools/run_tests_v27.sh").read_text().splitlines(keepends=True), "v26/tools/run_tests_v26.sh",
                                        "v27/tools/run_tests_v27.sh", n=1))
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
    t = [ln for ln in (V27 / "box/operator/SYNC_FILES.txt").read_text().splitlines() if ln and not ln.startswith("#")]
    pkt = f"{REL}/"
    got = set()
    for x in (y for y in t if y.startswith(pkt)):
        q = REPO / x
        if x.endswith("/"):
            got |= {str(f.relative_to(V27)) for f in q.rglob("*") if f.is_file() and "__pycache__" not in f.parts}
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
    for p in [V27, *V27.rglob("*")]:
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
    for name, w in zip(("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"), V26_SEAL):   # first: the re-pin reads v26's sums
        if md5(V26 / name) != w:
            refuse(f"v26's {name} changed")
    rp = repin()
    try:
        exp = rp.expected()
    except SystemExit as exc:   # the re-pin's own refusals are the seal's
        refuse(f"tools/repin_v27.py refuses: {exc}")
    except Exception as exc:  # noqa: BLE001 - any other failure of the re-pin is a refusal too, never a crash
        refuse(f"tools/repin_v27.py failed: {type(exc).__name__}: {exc}")
    sc_spec = importlib.util.spec_from_file_location("v2e_score_for_seal", V27 / "box/v2e_score.py")
    sc = importlib.util.module_from_spec(sc_spec)
    sc_spec.loader.exec_module(sc)
    if any(not isinstance(sc.M1_ANALYTIC.get(rs), int) for rs in ("U", "A")) or (sc.m1_bound("U"), sc.m1_bound("A")) != (446_595_635, 335_880_934):
        refuse("M1's bounds in box/v2e_score.py are not v26's (446,595,635 and 335,880,934 B)")
    new = rp.md5(exp["patch.diff"]) if "patch.diff" in exp else md5(V27 / "patch.diff")
    if set(exp) != set(REPINNED):
        refuse(f"tools/repin_v27.py computes {sorted(set(exp) ^ set(REPINNED))} beyond / short of the declared re-pin")
    if not ((V27 / "patch.diff").read_bytes() == (V26 / "patch.diff").read_bytes() == (V2 / "patch.diff").read_bytes()) or new != PATCH:
        refuse("patch.diff is not v26's and the v2e packet's patch (eaeb7407)")
    s1 = stage1_state(new)
    have, v26 = files_of(V27), files_of(V26)
    want = (v26 - REMOVED) | ADDED
    if have != want:
        refuse(f"the file set is not v26's - REMOVED + ADDED: extra {sorted(have - want)}, missing {sorted(want - have)}")
    changed = (set(REPINNED) - ADDED) | set(HAND)
    for f in sorted(have - ADDED - changed):
        if (V27 / f).read_bytes() != v26_text(f).encode():
            refuse(f"{f} is not declared CHANGED but differs from v26's (packet path read as v26's)")
    for f, b in exp.items():
        if (V27 / f).read_bytes() != b:
            refuse(f"{f} is not what tools/repin_v27.py computes (run it with --write, rerun the tests, then seal)")
    for f in sorted(changed):
        if (V27 / f).read_text() == v26_text(f):
            refuse(f"{f} is declared CHANGED but equals v26's")
    hits = sorted(f for f in have if OLD_PATCH[:8] in (V27 / f).read_text(errors="replace") and f not in ALLOW_OLD_V2D)
    if hits:
        refuse(f"11cb23e8 (v25's patch) appears outside the history / refusal / dependency files: {hits}")
    hits = sorted(f for f in have if V2C_PATCH[:8] in (V27 / f).read_text(errors="replace") and f not in ALLOW_OLD and f not in ALLOW_OLD_V2D)
    if hits:
        refuse(f"75f5bab8 appears outside v24's allowed files: {hits}")
    for f, lit in (("box/m0e_score.py", f'EXPECTED_PATCH_MD5 = "{new}"'), ("box/stage2b_score.py", f'PATCH_MD5 = "{new}"')):
        if lit not in (V27 / f).read_text():
            refuse(f"{f} does not name the v2e patch as the run identity")
    rd = recorded_diff(new)
    if write:
        (V27 / "tools/v26_to_v27.diff").write_text(rd)
        print(f"wrote tools/v26_to_v27.diff ({len(rd.splitlines())} lines); rerun without --write-diff to seal")
        return 0
    if not (V27 / "tools/v26_to_v27.diff").is_file() or (V27 / "tools/v26_to_v27.diff").read_text() != rd:
        refuse("tools/v26_to_v27.diff is not the recorded diff (run --write-diff, review it, then seal)")
    files, links, sums = git_archive_listing()
    if ((V27 / "manifest/297e54fd_files.txt").read_text().splitlines() != files
            or (V27 / "manifest/297e54fd_symlinks.tsv").read_text().splitlines() != links
            or (V27 / "manifest/base_297e54fd.md5").read_text().splitlines() != sums):
        refuse("the 297e54fd manifests are not the git archive's file list, symlinks and md5s")
    pre = (V27 / "PREREG_m0e.md").read_text()
    missing = [t for t in (new,) + GO_TERMS if t not in pre.split("\n---\n", 1)[0]]
    if (V26 / "PREREG_m0e.md").read_text() not in pre or missing:
        refuse(f"PREREG_m0e.md lacks v26's text, or section 0 lacks: {missing[:3]}")
    sd, sd26 = (V27 / "box/operator/SESSION_DIFF.md").read_text(), v26_text("box/operator/SESSION_DIFF.md")
    i, j = sd.index("## 27. v27"), sd.index("## Unchanged (inherited behaviour")
    back = (sd[:i] + sd[j:]).replace("kept in v14 and v16 to v27 (the two", "kept in v14 and v16 to v26 (the two")
    if back.split("\n", 1)[1] != sd26.split("\n", 1)[1]:
        refuse("box/operator/SESSION_DIFF.md is not v26's plus its title and section 27")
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
    if any(V27.rglob("__pycache__")) or any(V27.rglob("*.pyc")):
        refuse("a __pycache__ or .pyc is in the packet")
    set_modes()
    modes = [str(p.relative_to(V27)) for p in [V27, *V27.rglob("*")]
             if not (p.stat().st_mode & (stat.S_IROTH | (stat.S_IXOTH if p.is_dir() else 0))) == (stat.S_IROTH | (stat.S_IXOTH if p.is_dir() else 0))]
    if modes:
        refuse(f"files without o+r or directories without o+rx: {modes[:5]}")
    pins = ("".join(f"{md5(V27 / f)}  {REL / f}\n" for f in OWN) + "".join(f"{h}  {f}\n" for f, h in TINY.items())
            + "".join(f"{h}  {f}\n" for f, h in REUSED.items()))
    (V27 / "PINS_m0e.md5").write_text(pins)
    v2c_pins = [ln for ln in pins.splitlines() if V2C_PATCH[:8] in ln]
    if v2c_pins != [f"{V2C_PATCH}  {REL / 'manifest/v2c_patch.diff'}"] or f"{new}  {REL / 'patch.diff'}" not in pins.splitlines() \
            or any(OLD_PATCH[:8] in ln for ln in pins.splitlines()):
        refuse(f"PINS_m0e.md5: patch.diff must be pinned at {new[:8]}, 75f5bab8 only as the v2c arm, 11cb23e8 nowhere: {v2c_pins}")
    skip = {"REPORT.md", "MD5SUMS_m0e", "STAGES.log", "DECISIONS.log.t3"}
    rows = sorted(str(p.relative_to(V27)) for p in V27.rglob("*") if p.is_file() and str(p.relative_to(V27)) not in skip
                  and not str(p.relative_to(V27)).startswith("tests/out/") and not p.name.startswith("REVIEW_"))
    check_sync(rows)
    (V27 / "MD5SUMS_m0e").write_text("".join(f"{md5(V27 / r)}  ./{r}\n" for r in rows))
    set_modes()
    for line in (V27 / "PINS_m0e.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(REPO / f) == h, f
    for line in (V27 / "MD5SUMS_m0e").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(V27 / f) == h, f
    n_same = len(have - ADDED - changed)
    print(f"patch {new} (v26's, the v2e packet's); {n_same} files = v26's apart from the packet path, {len(REPINNED)} re-pinned by "
          f"tools/repin_v27.py, {len(HAND)} changed by hand, {len(ADDED)} added, {len(REMOVED)} removed (tools/v26_to_v27.diff, "
          f"{len(rd.splitlines())} lines); old patch md5s only where allowed; the sync list = the sealed files + MD5SUMS + REPORT; "
          f"manifests re-derived; PREREG checked; v1-v26 seals intact; modes a+r / a+rx; STAGE 1 PASS for {new[:8]}: {s1}; "
          f"PINS {len(OWN) + len(TINY) + len(REUSED)} lines; MD5SUMS {len(rows)} files")
    for n in ("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"):
        print(f"{md5(V27 / n)}  {REL / n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
