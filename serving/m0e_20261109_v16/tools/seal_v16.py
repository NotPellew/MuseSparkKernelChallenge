#!/usr/bin/env python3
"""Seal the M0e v16 packet (stdlib only), from the repo root, ONLY after every test has run on the final bytes:

  python3 -I -B serving/m0e_20261109_v16/tools/seal_v16.py

v16 is Yannic's decision (F) of 2026-11-09 (about 12:35 UTC): the main box job runs ONLY stages 2b + 3 on the final patch
8c74d628; the decode rows and the companion GPU test move to a separate, later, report-only job on its own H200 start.
So v16 is v14's mandatory path with ALL report-only machinery removed. This tool proves that, file by file. Refuses unless:
- patch.diff has md5 8c74d628... and is byte-identical to serving/m0e_reshape_20261109_v4/patch.diff, which that
  packet's own MD5SUMS lists with the same md5;
- the file set is v14's without REPORT_ONLY_FILES (box/companion.sh, box/companion.py, manifest/a55ab7d5_test_pytest.ini,
  tests/test_companion.py) and with this tool in place of tools/seal_v14.py;
- every file is one of (the packet path m0e_20261109_v16 read as v14's / v13's / the builder's):
  - v14's bytes;
  - DELETED_ONLY: v14's text with characters deleted only (v16's text is a character subsequence of v14's) and exactly
    the pinned number of characters removed. tests/out/report_only_removed.txt lists every removed line;
  - EQUAL_V13: v13's bytes, where v14's change was report only (tests/mutation_scorers.py, box/operator/SYNC_FILES.txt);
  - EQUAL_BUILDER: the reshape builder's v4 copy (tests/dryrun_probe_cpu.py, tests/schema_vs_dryrun.py), also
    DELETED_ONLY from v14;
  - DOCS: PREREG_m0e.md and box/operator/SESSION_DIFF.md (rewritten; PREREG must name the patch md5, the CUDA pin and
    decision F verbatim);
- no code file names a report-only token (decode_rows, 25_decode, 40_companion, the companion functions and files, ...);
- box/flow.sh and box/run_m0e.sh carry no report-only marker and differ from v13's only in comments (run_m0e.sh's CUDA
  pin and its message read as v13's), as v14's mandatory path did;
- tests/test_idle_guard.py has v13's AST; box/stage2b_score.py differs from v13's only in PATCH_MD5 (8c74d628...);
- box/m0e_score.py keeps the main-build rules (AST-identical to v13's, v12's and v2's), pins the handoff's identities, has
  no R and no REPORT_ONLY_ITEM_KEYS, and its load / load_items / final are v13's code (strict Part B loading, no
  report-only section);
- box/m0e_probe.py has no decode stage or decode_rows, and STAGES is v13's {"warm", "part_b"};
- manifest/tree_m0e.md5 is the handoff's 14-file list (= the builder's evidence/tree_m0e.md5);
- the stage 2b producers, remote_preflight.sh and host_memory.sh are v6's bytes, stop_plan.py is v6's code, the offline
  qualifier is v2's bytes;
- the v1 to v15 packets still match their own seals; the tiny_muse tools and the reused pins have their bytes;
- no __pycache__, no .pyc and no box/idle_guard.sh exists here.
Then writes PINS_m0e.md5 (every input the launcher reads, repo-relative: v13's list) and MD5SUMS_m0e (every file here
except REPORT.md, REPORT_ONLY_JOB_PLAN.md, STAGES.log, MD5SUMS_m0e and tests/out/), verifies both, and prints the three
seal md5s.
"""
import ast
import hashlib
import re
import sys
from pathlib import Path

V16 = Path(__file__).resolve().parents[1]
REPO = V16.parents[1]
V14 = REPO / "serving/m0e_20261109_v14"
V13 = REPO / "serving/m0e_20261109_v13"
V12 = REPO / "serving/m0e_20261105_v12"
V6 = REPO / "serving/m0e_20261105_v6"
V2 = REPO / "serving/m0e_20261105_v2"
RESHAPE = REPO / "serving/m0e_reshape_20261109_v4"
REL = V16.relative_to(REPO)
PATCH_MD5 = "8c74d628c594bf6cc44854312005b360"
CUDA_SHA256 = "b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9"
V13_CUDA_SHA256 = "2a541f3405c19f8a09da6bca6407dd7f4b99b2bd67ec5c11d5c0c62350d344d7"
NEW_PATH, V14_PATH, V13_PATH, BUILDER_PATH = "m0e_20261109_v16", "m0e_20261109_v14", "m0e_20261109_v13", "m0e_reshape_20261109_v4"
DECISION_F = ('"Decision (F): the main box job runs ONLY stages 2b + 3 on the final patch 8c74d628. The decode\n  rows and the '
              'companion GPU test move to a separate, later, report-only job on its own H200 start."')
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
         V14: ("befd4a0154824e6d01fdab46c1e175cb", "60d27c13be4ea05393512f9d4071dd3a", "139068f79847c060e51bfdc23955c3eb"),
         REPO / "serving/m0e_20261109_v15": ("153e54c5291ca121375911e2e5062fa4", "b674e9aeae4ef7fd4177099a84853696", "841c3bbf4771634cdd4493210522fce7")}
REPORT_ONLY_FILES = {"box/companion.sh", "box/companion.py", "manifest/a55ab7d5_test_pytest.ini", "tests/test_companion.py"}
# v14's text with characters deleted only; the number of characters removed (tests/out/report_only_removed.txt lists them)
DELETED_ONLY = {"box/m0e_probe.py": 3152, "box/m0e_score.py": 13682, "box/run_m0e.sh": 633, "box/flow.sh": 283,
                "tests/fixtures_scorer.py": 11418, "tests/dryrun_flow.py": 3576, "tests/dryrun_probe_cpu.py": 1760,
                "tests/schema_vs_dryrun.py": 592}
EQUAL_V13 = {"tests/mutation_scorers.py", "box/operator/SYNC_FILES.txt"}
EQUAL_BUILDER = {"tests/dryrun_probe_cpu.py": "tests/dryrun_probe_cpu.py", "tests/schema_vs_dryrun.py": "tests/schema_vs_dryrun.py"}
DOCS = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md"}
REPORT_ONLY_TOKENS = ("decode_rows", "25_decode/", "40_companion/", "companion_report_only", "companion_snapshot", "companion_tree",
                      "REPORT_ONLY_ITEM_KEYS", "report_only.json", "write_report_only", "box/companion", "decode_report_only",
                      "report_only.sh", "a55ab7d5_test_pytest", "m0e_reshape_20261109_v4_companion", "stage_decode")
BEGIN, END = "# >>> v14 report-only addition", "# <<< v14 report-only addition"
PIN_MAP = [(CUDA_SHA256, V13_CUDA_SHA256), ("(b3a158ce)", "(2a541f34)")]
NOT_COMPARED = {"REPORT.md", "REPORT_ONLY_JOB_PLAN.md", "STAGES.log", "MD5SUMS_m0e", "PINS_m0e.md5"}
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
       "manifest/base_a55ab7d5/python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py"]   # v13's list (no report-only file)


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


def is_subsequence(small: str, big: str) -> bool:
    """small is big with characters deleted only (linear scan)."""
    it = iter(big)
    return all(c in it for c in small)


def mapped(pkt: Path, f: str, old: str) -> str:
    return (pkt / f).read_text().replace(old, NEW_PATH)


def main() -> int:
    # the scored bytes: the reshape builder's one-build patch, unchanged, as that packet's MD5SUMS lists it
    if md5(V16 / "patch.diff") != PATCH_MD5 or (V16 / "patch.diff").read_bytes() != (RESHAPE / "patch.diff").read_bytes():
        refuse("patch.diff is not the one-build patch 8c74d628 (serving/m0e_reshape_20261109_v4/patch.diff)")
    if f"{PATCH_MD5}  patch.diff" not in (RESHAPE / "MD5SUMS").read_text().splitlines():
        refuse("serving/m0e_reshape_20261109_v4/MD5SUMS does not list patch.diff as 8c74d628")
    # the file set: v14's without the report-only files, with this tool
    have = packet_files(V16)
    want = (packet_files(V14) - {"tools/seal_v14.py"} - REPORT_ONLY_FILES) | {"tools/seal_v16.py"}
    if have != want:
        refuse(f"the file set is not v14's minus the report-only files: extra {sorted(have - want)}, missing {sorted(want - have)}")
    # every file: v14's bytes, v14 with deletions only, v13's bytes, or the builder's copy
    for f in sorted(have - DOCS - {"tools/seal_v16.py"}):
        new = (V16 / f).read_text()
        if f in EQUAL_V13:
            if new != mapped(V13, f, V13_PATH):
                refuse(f"{f} is not v13's bytes apart from the packet path")
            continue
        old = mapped(V14, f, V14_PATH)
        if f in DELETED_ONLY:
            if not is_subsequence(new, old):
                refuse(f"{f} is not v14's text with characters deleted only")
            if len(old) - len(new) != DELETED_ONLY[f]:
                refuse(f"{f}: {len(old) - len(new)} characters removed from v14's, not the pinned {DELETED_ONLY[f]}")
            if f in EQUAL_BUILDER and new != mapped(RESHAPE, EQUAL_BUILDER[f], BUILDER_PATH):
                refuse(f"{f} is not the reshape builder's v4 copy apart from the packet path")
        elif new != old:
            refuse(f"{f} differs from v14's apart from the packet path")
    for f in sorted(have - DOCS - {"tools/seal_v16.py"}):
        if f.endswith((".py", ".sh", ".txt", ".json", ".tsv", ".md5")):
            t = (V16 / f).read_text()
            hit = [k for k in REPORT_ONLY_TOKENS if k in t]
            if hit or V14_PATH in t or V13_PATH in t:
                refuse(f"{f} names a report-only token or an older packet: {hit}")
    # the shell files: no marker, comments-only against v13's code (as v14's mandatory path)
    for f in ("box/flow.sh", "box/run_m0e.sh"):
        text = (V16 / f).read_text()
        if BEGIN in text or END in text:
            refuse(f"{f} still carries a report-only marker")
        new = text.replace(NEW_PATH, V13_PATH)
        if f == "box/run_m0e.sh":
            for a, b in PIN_MAP:
                if new.count(a) != 1:
                    refuse(f"{f}: {a} is not named exactly once")
                new = new.replace(a, b)
        bad = shell_comment_only(new, (V13 / f).read_text())
        if bad:
            refuse(f"{f} differs from v13's in more than comments: {bad[:5]}")
    t16 = ast.dump(ast.parse((V16 / "tests/test_idle_guard.py").read_text().replace(NEW_PATH, V13_PATH)))
    if t16 != ast.dump(ast.parse((V13 / "tests/test_idle_guard.py").read_text())):
        refuse("tests/test_idle_guard.py differs from v13's in more than comments (AST, docstrings included)")
    # stage 2b scorer: only the patch pin against v13
    n16, n13 = module_nodes(V16 / "box/stage2b_score.py"), module_nodes(V13 / "box/stage2b_score.py")
    changed = {k for k in set(n16) | set(n13) if n16.get(k) != n13.get(k)}
    if changed != {"PATCH_MD5"} or ast.literal_eval(assigns(V16 / "box/stage2b_score.py")["PATCH_MD5"]) != PATCH_MD5:
        refuse(f"box/stage2b_score.py: {sorted(changed)} differ from v13's (only PATCH_MD5 may, and it must be {PATCH_MD5})")
    # stage 3 scorer: the main-build rules, the handoff's identities, v13's strict loading and final, nothing report-only
    a16, a13 = assigns(V16 / "box/m0e_score.py"), assigns(V13 / "box/m0e_score.py")
    a12, a2 = assigns(V12 / "box/m0e_score.py"), assigns(V2 / "box/m0e_score.py")
    for k in SCORER_KEPT:
        if not (k in a16 and ast.dump(a16[k]) == ast.dump(a13[k]) == ast.dump(a12[k]) == ast.dump(a2[k])):
            refuse(f"box/m0e_score.py: {k} is not v13's, v12's and v2's (v16 keeps the main-build rules)")
    for k, v in SCORER_PINNED.items():
        if k not in a16:
            refuse(f"box/m0e_score.py: {k} is missing")
        got = eval(compile(ast.Expression(a16[k]), "m0e_score.py", "eval"), {"__builtins__": {}})   # literals, * and + only
        if got != v:
            refuse(f"box/m0e_score.py: {k} is not the handoff's value {v!r}")
    if "R" in a16 or "REPORT_ONLY_ITEM_KEYS" in a16:
        refuse("box/m0e_score.py: R and REPORT_ONLY_ITEM_KEYS must be gone")
    for name in ("load", "load_items", "final"):
        if fn_dump(V16 / "box/m0e_score.py", name) != fn_dump(V13 / "box/m0e_score.py", name):
            refuse(f"box/m0e_score.py: {name} is not v13's code")
    # the probe: Part B only; no decode stage
    probe = ast.parse((V16 / "box/m0e_probe.py").read_text())
    names = {n.name for n in probe.body if isinstance(n, ast.FunctionDef)}
    if names & {"decode_rows", "stage_decode"} or ast.dump(assigns(V16 / "box/m0e_probe.py")["STAGES"]) != \
            ast.dump(assigns(V13 / "box/m0e_probe.py")["STAGES"]):
        refuse("box/m0e_probe.py: a decode stage remains, or STAGES is not v13's")
    # manifests and the prereg
    if (V16 / "manifest/tree_m0e.md5").read_text() != TREE_M0E:
        refuse("manifest/tree_m0e.md5 is not the handoff's 14-file list")
    if sorted(TREE_M0E.splitlines()) != sorted((RESHAPE / "evidence/tree_m0e.md5").read_text().splitlines()):
        refuse("manifest/tree_m0e.md5 is not the builder's evidence/tree_m0e.md5 (as a set of lines)")
    prereg = (V16 / "PREREG_m0e.md").read_text()
    if PATCH_MD5 not in prereg or CUDA_SHA256 not in prereg or DECISION_F not in prereg:
        refuse("PREREG_m0e.md does not name the patch md5, the CUDA pin and decision F verbatim")
    # older pins kept
    for f in SAME_AS_V2:
        if (V16 / f).read_bytes() != (V2 / f).read_bytes():
            refuse(f"{f} differs from v2's")
    for f in SAME_AS_V6:
        if (V16 / f).read_bytes() != (V6 / f).read_bytes():
            refuse(f"{f} differs from v6's")
    if without_docstrings(V16 / "box/operator/stop_plan.py") != without_docstrings(V6 / "box/operator/stop_plan.py"):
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
    for line in (V16 / "manifest/base_a55ab7d5.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        if md5(V16 / "manifest/base_a55ab7d5" / f) != h:
            refuse(f"base original {f} differs from base_a55ab7d5.md5")
    if any(V16.rglob("__pycache__")) or any(V16.rglob("*.pyc")) or (V16 / "box/idle_guard.sh").exists():
        refuse("a __pycache__, a .pyc or box/idle_guard.sh is in the packet")
    pins = ("".join(f"{md5(V16 / f)}  {REL / f}\n" for f in OWN) + "".join(f"{h}  {f}\n" for f, h in TINY.items())
            + "".join(f"{h}  {f}\n" for f, h in REUSED.items()))
    (V16 / "PINS_m0e.md5").write_text(pins)
    skip = {"REPORT.md", "REPORT_ONLY_JOB_PLAN.md", "MD5SUMS_m0e", "STAGES.log"}
    rows = sorted(str(p.relative_to(V16)) for p in V16.rglob("*") if p.is_file() and str(p.relative_to(V16)) not in skip
                  and not str(p.relative_to(V16)).startswith("tests/out/"))
    (V16 / "MD5SUMS_m0e").write_text("".join(f"{md5(V16 / r)}  ./{r}\n" for r in rows))
    for line in (V16 / "PINS_m0e.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(REPO / f) == h, f
    for line in (V16 / "MD5SUMS_m0e").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(V16 / f) == h, f
    n_same = len(have - DOCS - set(DELETED_ONLY) - EQUAL_V13 - {"tools/seal_v16.py"})
    print(f"patch {PATCH_MD5} (= the reshape builder's v4 bytes); {n_same} files = v14's apart from the packet path, "
          f"{len(DELETED_ONLY)} = v14's with report-only characters deleted only ({sum(DELETED_ONLY.values())} in all; 2 of them "
          f"= the builder's copies), {len(EQUAL_V13)} = v13's, {len(DOCS)} docs, {len(REPORT_ONLY_FILES)} report-only files "
          f"removed; flow.sh / run_m0e.sh = v13's code; m0e_score load / load_items / final = v13's; v1-v15 seals intact; "
          f"PINS {len(OWN) + len(TINY) + len(REUSED)} lines; MD5SUMS {len(rows)} files")
    for n in ("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"):
        print(f"{md5(V16 / n)}  {REL / n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
