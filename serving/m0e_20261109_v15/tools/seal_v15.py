#!/usr/bin/env python3
"""Seal the M0e v15 packet (stdlib only), from the repo root, ONLY after every test has run on the final bytes:

  python3 -I -B serving/m0e_20261109_v15/tools/seal_v15.py

v15 is the FIX round for Sol's re-check of v14 (serving/m0e_20261109_v14/REVIEW_v14_sol.md, FIX FIRST): the patch stays
8c74d628; only the box job changes. (1) The decode-width rows leave Part B: their own process after Part B is saved, under
a deadline that keeps the mandatory cleanup and scoring reserve (box/report_only.sh decode_report_only, m0e_probe.py
stage_decode); Part B's item schema is strict again. (2) No report-only work before the cleanup but that step: the
companion's pre-cleanup snapshot is gone; the companion builds its own tree copy after the verdicts, under its one deadline
(box/companion_tree.sh). Refuses unless:
- patch.diff has md5 8c74d628... and is byte-identical to serving/m0e_reshape_20261109_v4/patch.diff, which that
  packet's own MD5SUMS lists with the same md5;
- the file set is v14's with this tool in place of tools/seal_v14.py, box/report_only.sh in place of box/companion.sh,
  plus NEW (box/companion_tree.sh, tests/test_report_only_isolation.py);
- every file outside V15_CHANGED, MARKED and NEW equals v14's byte for byte once the packet path m0e_20261109_v15 is read
  as m0e_20261109_v14, and none names v14's packet (the patch, the manifests, both docs for the patch, the idle guard and
  its test, the operator session, stop plan, preflight, detached.sh, the schema module, the stage 2b scorer and producers,
  verdicts.py, prove_device_code, the CPU fixtures and dry runs: unchanged);
- MARKED: box/flow.sh and box/run_m0e.sh, with their `# >>> v14 report-only addition` ... `# <<< v14 report-only addition`
  blocks removed (and run_m0e.sh's CUDA pin and its message read as v13's), have v13's line count, and every line that
  differs is a full-line comment on both sides or has v13's code before a trailing comment outside quotes; the code lines
  inside the blocks are exactly MARKED's (flow.sh: none; run_m0e.sh: the source line, decode_report_only, the companion);
- tests/test_idle_guard.py has v13's AST (docstrings included);
- box/operator/SYNC_FILES.txt is v13's plus exactly the companion's three lines; box/companion.py's PINNED md5s equal the
  companion's MD5SUMS (itself md5 COMPANION_MD5SUMS) and the manifest's pytest.ini, and every file has them;
- box/stage2b_score.py differs from v13's only in its PATCH_MD5 assignment (AST), and PATCH_MD5 is 8c74d628...;
- box/m0e_score.py keeps the main-build rules (AST-identical to v13's, v12's and v2's), has no R and no report-only item
  key (REPORT_ONLY_ITEM_KEYS gone), its `load` and `load_items` are v13's code (strict item records again), and it pins
  exactly the handoff's identities and the verdict codes;
- box/m0e_probe.py: part_b_item calls no decode_rows (AST), stage_decode exists and STAGES maps "decode" to it;
- manifest/tree_m0e.md5 is the handoff's 14-file list, the same (md5, path) set as the builder's evidence/tree_m0e.md5;
- PREREG_m0e.md names the patch md5 and the CUDA pin;
- the stage 2b producers, remote_preflight.sh and host_memory.sh are v6's bytes, stop_plan.py is v6's code (AST apart
  from docstrings), and the offline qualifier is v2's bytes;
- the v1 to v14 packets still match their own seals; the tiny_muse tools and the reused pins have their bytes;
- no __pycache__, no .pyc and no box/idle_guard.sh exists here.
Then writes PINS_m0e.md5 (every input the launcher reads, repo-relative) and MD5SUMS_m0e (every file here except
REPORT.md, STAGES.log, MD5SUMS_m0e and tests/out/), verifies both, and prints the three seal md5s.
"""
import ast
import hashlib
import re
import sys
from pathlib import Path

V15 = Path(__file__).resolve().parents[1]
REPO = V15.parents[1]
V14 = REPO / "serving/m0e_20261109_v14"
V13 = REPO / "serving/m0e_20261109_v13"
V12 = REPO / "serving/m0e_20261105_v12"
V6 = REPO / "serving/m0e_20261105_v6"
V2 = REPO / "serving/m0e_20261105_v2"
RESHAPE = REPO / "serving/m0e_reshape_20261109_v4"
REL = V15.relative_to(REPO)
PATCH_MD5 = "8c74d628c594bf6cc44854312005b360"
CUDA_SHA256 = "b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9"
V13_CUDA_SHA256 = "2a541f3405c19f8a09da6bca6407dd7f4b99b2bd67ec5c11d5c0c62350d344d7"
NEW_PATH, V14_PATH, V13_PATH = "m0e_20261109_v15", "m0e_20261109_v14", "m0e_20261109_v13"
SEALS = {REPO / "serving/m0e_20261105": ("58936cc66a758e6f051b2ee80c6f1ba8", "cdc3159e00e2ab93dca8d39631b91776", "2cbaffd84b4c8784012c7602b84cf660"),
         V2: ("18c20788499d38620b383c73be8a4644", "596fb3efb60efb00c2abf73d7f95b5e4", "a9cf4c0fdc7e7835b068e760c5a572e3"),
         REPO / "serving/m0e_20261105_v3": ("454716ed90c0d987a4d4e290f39772ef", "dc2c27b23cb0edc8ee637e4efe488022", "7ea24060c49890ebd3e0c15c9e39ec5b"),
         REPO / "serving/m0e_20261105_v4": ("6206b30d615ffbf7b6cd5c9b2c746e7d", "8635dda45e3a21becd39d77377eec186", "40bde761b2e191f634032ac118cf868b"),
         REPO / "serving/m0e_20261105_v5": ("2523f47fb038840b88afc6ec0b94910c", "f40488886bd4234300964d12718b6739", "3ed19b0c6a14586763b1bae647e0851c"),
         V6: ("612a2c2b5203ea2e42c9440878888f27", "d3514ac5234be0bcef6298d8368d71be", "cce5b6cf79188588539cf79154e3db87"),
         REPO / "serving/m0e_20261105_v7": ("14fd830fe3c7c2a78455960c7bb505bb", "a5b455c91d38d9a9ba2bd4f9444bd992", "30b66fd799d959e7f94615cb2253396d"),
         REPO / "serving/m0e_20261105_v8": ("44ce641d60bc5fb0f7c146cbf857604b", "29c050f7a194291ebcb4452d2246e194", "2981b75914682c11c2eed5acad067de3"),
         REPO / "serving/m0e_20261105_v9": ("3917f61994166e8e04de39a28fab56ef", "7519e98ddf3cfcb37adc1bd135d6a972", "e2fe7610f8ed2bab05e365220b2ff2f8"),
         REPO / "serving/m0e_20261105_v10": ("69f8c6a5dfcee78b3e8de5cfa826dcc9", "95e3ee48852675bcab4e3a3dbe5f4018", "901e59b266ed50fd04c97144c6a09b8a"),
         REPO / "serving/m0e_20261105_v11": ("1d85552177c7a79211ac85bd63c52689", "f9c11c5eb90a850e20bcd5c768f09c4f", "3cc914742e1a3ccb1c53719468cf976c"),
         V12: ("6593a4c930902270be498d62f5db587e", "8d9fafc0fcd9dc6523965f0c2f2b548e", "b16fcc981e4df958404c17f068a15ab8"),
         V13: ("ef046c0f1ec092b4fcccfca59a023aad", "932457104830db294e51777fe61e0c96", "f277c24f55339c9fb6c8725a11097bd9"),
         V14: ("befd4a0154824e6d01fdab46c1e175cb", "60d27c13be4ea05393512f9d4071dd3a", "139068f79847c060e51bfdc23955c3eb")}
# the only files that may differ from v14's beyond the packet path (Sol's two findings; the docs and tests that follow)
V15_CHANGED = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md", "box/operator/SYNC_FILES.txt", "box/m0e_probe.py",
               "box/m0e_score.py", "box/companion.py", "tests/fixtures_scorer.py", "tests/mutation_scorers.py",
               "tests/dryrun_flow.py", "tests/test_companion.py"}
RENAMED = {"box/companion.sh": "box/report_only.sh"}   # v14 -> v15
NEW = {"box/companion_tree.sh", "tests/test_report_only_isolation.py"}
# files that may differ from v13's only in comments and in marked report-only blocks, whose code lines are exactly these
MARKED = {"box/flow.sh": [],
          "box/run_m0e.sh": ['source "$M0E/box/report_only.sh"', "  decode_report_only", '  companion_report_only "$vrc"']}
BEGIN, END = "# >>> v14 report-only addition", "# <<< v14 report-only addition"
COMP = "serving/m0e_reshape_20261109_v4_companion"
COMPANION_MD5SUMS = "f5d92aed0aa59457b19b3e8ceda722c3"
PYTEST_INI_MD5 = "1bbb1cdb2872e5c27083f565e2a8743e"   # git show a55ab7d5:test/pytest.ini (tests/out/stage1 receipt)
SYNC_ADDED = ["# v14 REPORT ONLY (Yannic, 2026-11-09): the companion GPU test's 8 files (pinned in PINS_m0e.md5; box/report_only.sh copies",
              "# them into the companion's own tree copy, built after both verdicts; never into the tree stages 2b and 3 use)",
              "serving/m0e_reshape_20261109_v4_companion/test/"]
# run_m0e.sh's CUDA pin and its message, read as v13's for the comment-only check
PIN_MAP = [(CUDA_SHA256, V13_CUDA_SHA256), ("(b3a158ce)", "(2a541f34)")]
NOT_COMPARED = {"REPORT.md", "STAGES.log", "MD5SUMS_m0e", "PINS_m0e.md5"}
TREE_M0E = """7c0748ba1670eb1bac49d96e9e6021fc  python/sglang/srt/environ.py
79eaaff6ef8228a44409a633b6a272d1  python/sglang/srt/layers/moe/muse_spark_wgs/__init__.py
7b0757bd8bc8ec1df30eec140fcf188a  python/sglang/srt/layers/moe/muse_spark_wgs/admission.py
e72270485d871cae4fd9553b52a39668  python/sglang/srt/layers/moe/muse_spark_wgs/build.py
691f40c170eaedd7cc0b4ad221c18e0a  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_api.h
dfd08945b30a2a9941ad990104e472a9  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_common.cuh
c8ac755385d5bf3dadb8431a18459796  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_kernel.cuh
8bba14c507e281301b7789f1449ced36  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_launch.cu
93fb58ddaebc216ed98c0371bfafe4ec  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_pipeline.cuh
7a965d934124fb9677dd26879f203efa  python/sglang/srt/layers/moe/muse_spark_wgs/packing.py
a3afe1fd627a7f91c81ba2ac79f03378  python/sglang/srt/layers/moe/muse_spark_wgs/runner.py
0fc70ac40c2775c4d763999bb9be5600  python/sglang/srt/layers/moe/muse_spark_wgs/selftest.py
fa7307bc8b1736f8d85c0fa2f2f862b6  python/sglang/srt/layers/muse_spark_fp4_moe.py
77916a47ff9c756764c498934d3eb1c8  python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py
"""
SCORER_KEPT = ["MAIN_BOUNDS", "MIXED_BOUND", "REQUIRED", "MUTANTS", "NATIVES", "BUFFERS", "HOOK_WIDTHS"]
SCORER_PINNED = {"EXPECTED_PATCH_MD5": PATCH_MD5, "CUDA_SHA256": CUDA_SHA256, "CUDA_SHA1_TAG": "738f2613",
                 "SEQUENCE": [["main", 32]] * 32 + [["main", 384], ["main", 384], ["main", 256]], "MAIN_DEFINES": [],
                 "FAMILIES": {"LUT": [], "PRMT": ["-DWGS_PRMT_SCALES=1"], "SC6": ["-DWGS_PRMT_SCALES=1", "-DWGS_SC6_SCALES=1"]},
                 "CODES": {"PASS": 0, "FAIL": 1, "INCOMPLETE": 3, "FETCH FAILED CLOSED": 4, "INVALID": 7},
                 "ORDER": ("FETCH FAILED CLOSED", "INCOMPLETE", "INVALID", "FAIL", "PASS")}
SAME_AS_V2 = ["offline/qualify_offline.py"]
SAME_AS_V6 = ["box/stage2b_arm.py", "box/make_overlay_m0e.py", "box/stage2b_handoff.py", "box/operator/remote_preflight.sh",
              "box/operator/host_memory.sh"]
TINY = {"serving/tools/tiny_muse/make_tiny.py": "a7bb80bd4f40d614bdb6f389384008be",
        "serving/tools/tiny_muse/st_io.py": "539a6f4bce55e4dce42498f91f6804c2",
        "serving/tools/tiny_muse/verify_tiny.py": "e816f34500faa1a023224ac586c635cd",
        "serving/tools/tiny_muse/launch_tiny.sh": "44852ff750c95e98c2c07e9dc50a9d77",
        "serving/tools/tiny_muse/client.py": "9d00f2b16c7a908e235ef6e8e4b593c2"}
REUSED = {"serving/m0_20261104_realprobe/box/realprobe.py": "29f0846e1981e24db25d4bfebb650044",
          "serving/m0_20261104_realprobe/box/rp_lib.sh": "229f9acb3c148d20e43a1de9ca89ea99",
          "serving/m0_20261104_realprobe/box/hfrange.py": "d6706adb16f4887b787fdba8154285ee",
          "serving/m0_20261104_realprobe/manifest/PINNED_MANIFEST.json": "657f5e2600cbbe3b0e8a7415843cbb17",
          "serving/m0_20261104_realprobe/manifest/tensor_map.json": "b1cd25ebb82868d3bd67919d941a0e88",
          "serving/m0_20261104_realprobe/manifest/sglang_base_tree.md5": "bfbed17ce1f660494cc807be8ff92017",
          "serving/m0_20261104_realprobe/manifest/official/config.json": "961e27a14f54d7b350f56d8f9fec5512",
          "serving/m0_20261104_realprobe/manifest/official/hf_quant_config.json": "dd082323bf378986a402243f3e3e96a0",
          "serving/m0_20261104_gate/box/gate_lib.py": "610a74c0301c2bfc4a8379bdb484892e"}
OWN = ["PREREG_m0e.md", "patch.diff", "box/run_m0e.sh", "box/flow.sh", "box/detached.sh", "box/m0e_probe.py", "box/m0e_score.py",
       "box/stage2b_arm.py", "box/make_overlay_m0e.py", "box/stage2b_score.py", "box/stage2b_handoff.py", "box/verdicts.py",
       "box/idle_guard.py", "box/strict_schema.py",
       "box/operator/session.py", "box/operator/stop_plan.py", "manifest/items.json",
       "manifest/fetch_plan.json", "manifest/tree_m0e.md5", "manifest/a55ab7d5_files.txt", "manifest/a55ab7d5_symlinks.tsv",
       "manifest/base_a55ab7d5.md5", "manifest/base_a55ab7d5/python/sglang/srt/environ.py",
       "manifest/base_a55ab7d5/python/sglang/srt/layers/muse_spark_fp4_moe.py",
       "manifest/base_a55ab7d5/python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py",   # v13's list
       "box/report_only.sh", "box/companion_tree.sh", "box/companion.py", "manifest/a55ab7d5_test_pytest.ini"]   # v14/v15 report only


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def refuse(msg: str):
    raise SystemExit(f"REFUSED: {msg}")


def assigns(path: Path) -> dict:
    """{name: ast.dump(value)} of every module-level single-name assignment."""
    out = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = node.value
    return out


def module_nodes(path: Path) -> dict:
    out = {}
    for node in ast.parse(path.read_text()).body:
        key = ""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            key = node.name
        elif isinstance(node, ast.Assign):
            key = ",".join(e.id for t in node.targets for e in (t.elts if isinstance(t, ast.Tuple) else [t])
                           if isinstance(e, ast.Name))
        key = key or f"<{type(node).__name__} {hashlib.md5(ast.dump(node).encode()).hexdigest()[:12]}>"
        n = 1
        while key + (f"#{n}" if n > 1 else "") in out:
            n += 1
        out[key + (f"#{n}" if n > 1 else "")] = ast.dump(node)
    return out


def without_docstrings(path: Path) -> str:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body and \
                isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and \
                isinstance(node.body[0].value.value, str):
            node.body = node.body[1:]
    return ast.dump(tree)


def packet_files(pkt: Path) -> set:
    return {str(p.relative_to(pkt)) for p in pkt.rglob("*") if p.is_file() and not str(p.relative_to(pkt)).startswith("tests/out/")
            and str(p.relative_to(pkt)) not in NOT_COMPARED and not p.name.startswith("REVIEW_") and p.name != "DECISIONS.log"}


def strip_marked(text: str) -> tuple:
    """(text without the marked report-only blocks, the code lines inside them); None if the markers do not pair up."""
    keep, inside, code = [], False, []
    for line in text.splitlines(keepends=True):
        t = line.strip()
        if t.startswith(BEGIN):
            if inside:
                return None
            inside = True
        elif t.startswith(END):
            if not inside:
                return None
            inside = False
        elif inside:
            if t and not t.startswith("#"):
                code.append(line.rstrip("\n"))
        else:
            keep.append(line)
    return None if inside else ("".join(keep), code)


def shell_comment_only(new: str, old: str) -> list:
    """Lines where new differs from old in more than comments (same line count required)."""
    a, b = new.splitlines(), old.splitlines()
    if len(a) != len(b):
        return [f"line count {len(a)} != v13's {len(b)}"]

    def code(line: str):
        if line.lstrip().startswith("#"):
            return None                                   # a full-line comment
        m = re.search(r"\s+#\s", line)
        if m and line[:m.start()].count('"') % 2 == 0 and line[:m.start()].count("'") % 2 == 0:
            return line[:m.start()]                       # code before a trailing comment outside quotes
        return line
    bad = []
    for i, (x, y) in enumerate(zip(a, b), 1):
        if x != y and not ((code(x) is None and code(y) is None) or (code(x) is not None and code(x) == code(y))):
            bad.append(f"line {i}")
    return bad


def fn_dump(path: Path, name: str):
    return next((ast.dump(n) for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == name), None)


def main() -> int:
    # the scored bytes: the reshape builder's one-build patch, unchanged, as that packet's MD5SUMS lists it
    if md5(V15 / "patch.diff") != PATCH_MD5 or (V15 / "patch.diff").read_bytes() != (RESHAPE / "patch.diff").read_bytes():
        refuse("patch.diff is not the one-build patch 8c74d628 (serving/m0e_reshape_20261109_v4/patch.diff)")
    if f"{PATCH_MD5}  patch.diff" not in (RESHAPE / "MD5SUMS").read_text().splitlines():
        refuse("serving/m0e_reshape_20261109_v4/MD5SUMS does not list patch.diff as 8c74d628")
    # the file set: v14's with this tool, report_only.sh for companion.sh, and NEW
    have = packet_files(V15)
    want = ((packet_files(V14) - {"tools/seal_v14.py"} - set(RENAMED)) | {"tools/seal_v15.py"} | set(RENAMED.values()) | NEW)
    if have != want:
        refuse(f"the file set differs from v14's: extra {sorted(have - want)}, missing {sorted(want - have)}")
    for f in sorted(have - V15_CHANGED - set(MARKED) - NEW - set(RENAMED.values()) - {"tools/seal_v15.py"}):
        new = (V15 / f).read_bytes()
        if V14_PATH.encode() in new:
            refuse(f"{f} still names v14's packet")
        if new.replace(NEW_PATH.encode(), V14_PATH.encode()) != (V14 / f).read_bytes():
            refuse(f"{f} differs from v14's apart from the packet path (v15 may change only {sorted(V15_CHANGED)}, and "
                   f"{sorted(MARKED)} in comments and marked blocks)")
    for f in sorted((V15_CHANGED | set(MARKED) | NEW | set(RENAMED.values())) - {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md"}):
        if V14_PATH.encode() in (V15 / f).read_bytes() or V13_PATH.encode() in (V15 / f).read_bytes():
            refuse(f"{f} still names an older packet")
    # comments only against v13's code, apart from the marked report-only blocks
    for f in ("box/flow.sh", "box/run_m0e.sh"):
        sm = strip_marked((V15 / f).read_text().replace(NEW_PATH, V13_PATH))
        if sm is None:
            refuse(f"{f}: the report-only markers do not pair up")
        new, code = sm
        if code != MARKED[f]:
            refuse(f"{f}: the marked report-only blocks hold {code}, not exactly {MARKED[f]}")
        if f == "box/run_m0e.sh":
            for a, b in PIN_MAP:
                if new.count(a) != 1:
                    refuse(f"{f}: {a} is not named exactly once")
                new = new.replace(a, b)
        bad = shell_comment_only(new, (V13 / f).read_text())
        if bad:
            refuse(f"{f} differs from v13's in more than comments: {bad[:5]}")
    t15 = ast.dump(ast.parse((V15 / "tests/test_idle_guard.py").read_text().replace(NEW_PATH, V13_PATH)))
    if t15 != ast.dump(ast.parse((V13 / "tests/test_idle_guard.py").read_text())):
        refuse("tests/test_idle_guard.py differs from v13's in more than comments (AST, docstrings included)")
    # the sync list: v13's plus the companion's three lines
    if (V15 / "box/operator/SYNC_FILES.txt").read_text().replace(NEW_PATH, V13_PATH).splitlines() != \
            (V13 / "box/operator/SYNC_FILES.txt").read_text().splitlines() + SYNC_ADDED:
        refuse("box/operator/SYNC_FILES.txt is not v13's plus exactly the companion's three lines")
    # the companion's bytes: companion.py's PINNED = the companion's MD5SUMS (and its md5) = the files = the manifest ini
    if md5(REPO / COMP / "MD5SUMS") != COMPANION_MD5SUMS:
        refuse(f"{COMP}/MD5SUMS is not md5 {COMPANION_MD5SUMS}")
    sums = dict(reversed(line.split("  ", 1)) for line in (REPO / COMP / "MD5SUMS").read_text().splitlines())
    pinned = ast.literal_eval(assigns(V15 / "box/companion.py")["PINNED"])
    for f, h in pinned.items():
        src = V15 / "manifest/a55ab7d5_test_pytest.ini" if f == "test/pytest.ini" else REPO / COMP / f
        want_h = PYTEST_INI_MD5 if f == "test/pytest.ini" else sums.get(f)
        if h != want_h or md5(src) != h:
            refuse(f"box/companion.py PINNED {f} = {h}: not the companion's MD5SUMS / manifest value {want_h} or not the file's md5")
    if len(pinned) != 9 or sorted(k for k in pinned if k != "test/pytest.ini") != sorted(k for k in sums if k.startswith("test/")):
        refuse("box/companion.py PINNED is not the companion's 8 test files plus test/pytest.ini")
    # stage 2b scorer: only the patch pin against v13 (and v14's bytes by the rule above)
    n15, n13 = module_nodes(V15 / "box/stage2b_score.py"), module_nodes(V13 / "box/stage2b_score.py")
    changed = {k for k in set(n15) | set(n13) if n15.get(k) != n13.get(k)}
    if changed != {"PATCH_MD5"} or ast.literal_eval(assigns(V15 / "box/stage2b_score.py")["PATCH_MD5"]) != PATCH_MD5:
        refuse(f"box/stage2b_score.py: {sorted(changed)} differ from v13's (only PATCH_MD5 may, and it must be {PATCH_MD5})")
    # stage 3 scorer: the main-build rules kept; the handoff's identities pinned; strict item records again (Sol 1)
    a15, a13 = assigns(V15 / "box/m0e_score.py"), assigns(V13 / "box/m0e_score.py")
    a12, a2 = assigns(V12 / "box/m0e_score.py"), assigns(V2 / "box/m0e_score.py")
    for k in SCORER_KEPT:
        if not (k in a15 and ast.dump(a15[k]) == ast.dump(a13[k]) == ast.dump(a12[k]) == ast.dump(a2[k])):
            refuse(f"box/m0e_score.py: {k} is not v13's, v12's and v2's (v15 keeps the main-build rules)")
    for k, v in SCORER_PINNED.items():
        if k not in a15:
            refuse(f"box/m0e_score.py: {k} is missing")
        got = eval(compile(ast.Expression(a15[k]), "m0e_score.py", "eval"), {"__builtins__": {}})   # literals, * and + only
        if got != v:
            refuse(f"box/m0e_score.py: {k} is not the handoff's value {v!r}")
    if "R" in a15 or "REPORT_ONLY_ITEM_KEYS" in a15:
        refuse("box/m0e_score.py: R and REPORT_ONLY_ITEM_KEYS (v14's strip) must be gone")
    for name in ("load", "load_items"):
        if fn_dump(V15 / "box/m0e_score.py", name) != fn_dump(V13 / "box/m0e_score.py", name):
            refuse(f"box/m0e_score.py: {name} is not v13's code (Part B's item records must be strict again)")
    # the probe: no decode observation inside Part B; the decode stage exists (Sol 1)
    probe = ast.parse((V15 / "box/m0e_probe.py").read_text())
    pbi = next((n for n in probe.body if isinstance(n, ast.FunctionDef) and n.name == "part_b_item"), None)
    if pbi is None or any(isinstance(c, ast.Call) and getattr(c.func, "id", getattr(c.func, "attr", None)) == "decode_rows"
                          for c in ast.walk(pbi)):
        refuse("box/m0e_probe.py: part_b_item must not call decode_rows")
    stages = assigns(V15 / "box/m0e_probe.py").get("STAGES")
    if not (any(isinstance(n, ast.FunctionDef) and n.name == "stage_decode" for n in probe.body) and isinstance(stages, ast.Dict)
            and any(isinstance(k, ast.Constant) and k.value == "decode" and getattr(v, "id", None) == "stage_decode"
                    for k, v in zip(stages.keys, stages.values))):
        refuse("box/m0e_probe.py: no stage_decode mapped as STAGES['decode']")
    # manifests
    if (V15 / "manifest/tree_m0e.md5").read_text() != TREE_M0E:
        refuse("manifest/tree_m0e.md5 is not the handoff's 14-file list")
    if sorted(TREE_M0E.splitlines()) != sorted((RESHAPE / "evidence/tree_m0e.md5").read_text().splitlines()):
        refuse("manifest/tree_m0e.md5 is not the builder's evidence/tree_m0e.md5 (as a set of lines)")
    prereg = (V15 / "PREREG_m0e.md").read_text()
    if PATCH_MD5 not in prereg or CUDA_SHA256 not in prereg:
        refuse("PREREG_m0e.md does not name the patch md5 and the CUDA pin")
    # older pins kept
    for f in SAME_AS_V2:
        if (V15 / f).read_bytes() != (V2 / f).read_bytes():
            refuse(f"{f} differs from v2's")
    for f in SAME_AS_V6:
        if (V15 / f).read_bytes() != (V6 / f).read_bytes():
            refuse(f"{f} differs from v6's")
    if without_docstrings(V15 / "box/operator/stop_plan.py") != without_docstrings(V6 / "box/operator/stop_plan.py"):
        refuse("box/operator/stop_plan.py differs from v6's in code")
    for pkt, (pre, pins, sums) in SEALS.items():
        for name, want_md5 in (("PREREG_m0e.md", pre), ("PINS_m0e.md5", pins), ("MD5SUMS_m0e", sums)):
            if md5(pkt / name) != want_md5:
                refuse(f"{pkt.name}/{name} changed")
        for line in (pkt / "MD5SUMS_m0e").read_text().splitlines():
            h, f = line.split("  ", 1)
            if md5(pkt / f) != h:
                refuse(f"{pkt.name}/{f} changed")
    for f, want_md5 in {**TINY, **REUSED}.items():
        if md5(REPO / f) != want_md5:
            refuse(f"pinned {f} changed")
    for line in (V15 / "manifest/base_a55ab7d5.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        if md5(V15 / "manifest/base_a55ab7d5" / f) != h:
            refuse(f"base original {f} differs from base_a55ab7d5.md5")
    if any(V15.rglob("__pycache__")) or any(V15.rglob("*.pyc")) or (V15 / "box/idle_guard.sh").exists():
        refuse("a __pycache__, a .pyc or box/idle_guard.sh is in the packet")
    comp_pins = {f"{COMP}/{f}": h for f, h in pinned.items() if f != "test/pytest.ini"}
    pins = ("".join(f"{md5(V15 / f)}  {REL / f}\n" for f in OWN) + "".join(f"{h}  {f}\n" for f, h in TINY.items())
            + "".join(f"{h}  {f}\n" for f, h in REUSED.items()) + "".join(f"{h}  {f}\n" for f, h in comp_pins.items()))
    (V15 / "PINS_m0e.md5").write_text(pins)
    skip = {"REPORT.md", "MD5SUMS_m0e", "STAGES.log"}
    rows = sorted(str(p.relative_to(V15)) for p in V15.rglob("*") if p.is_file() and str(p.relative_to(V15)) not in skip
                  and not str(p.relative_to(V15)).startswith("tests/out/"))
    (V15 / "MD5SUMS_m0e").write_text("".join(f"{md5(V15 / r)}  ./{r}\n" for r in rows))
    for line in (V15 / "PINS_m0e.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(REPO / f) == h, f
    for line in (V15 / "MD5SUMS_m0e").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(V15 / f) == h, f
    print(f"patch {PATCH_MD5} (= the reshape builder's v4 bytes); every file but {len(V15_CHANGED)} changed, "
          f"{len(MARKED)} marked, 1 renamed and {len(NEW)} new = v14's apart from the packet path; flow.sh / run_m0e.sh = v13's "
          f"code but the marked report-only lines; stage 2b scorer = v13's but PATCH_MD5; stage 3 scorer: the main-build "
          f"rules, the handoff's pins, v13's strict item loading; the probe: no decode in Part B, stage_decode; v1-v14 seals "
          f"intact; PINS {len(OWN) + len(TINY) + len(REUSED) + len(comp_pins)} lines (incl. the companion's 8 files); "
          f"MD5SUMS {len(rows)} files")
    for n in ("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"):
        print(f"{md5(V15 / n)}  {REL / n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
