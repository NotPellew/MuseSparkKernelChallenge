#!/usr/bin/env python3
"""Seal the M0e v13 packet (stdlib only), from the repo root, ONLY after every test has run on the final bytes:

  python3 -I -B serving/m0e_20261109_v13/tools/seal_v13.py

v13 re-pins the v12 box job to the one-build patch 1f448599 (serving/m0e_reshape_20261109_v2/BOXJOB_HANDOFF.md). Refuses
unless:
- patch.diff has md5 1f448599... and is byte-identical to serving/m0e_reshape_20261109_v2/patch.diff;
- the file set is v12's without tools/finalize_bounds.py, tests/test_finalizer.py and tools/seal_v12.py, with this tool;
- every file outside V13_CHANGED equals v12's byte for byte once the packet path m0e_20261109_v13 is read as
  m0e_20261105_v12, and none names v12's packet (the idle guard and its tests, the operator session, stop plan,
  preflight, deadlines, fuse and price gate, flow.sh, detached.sh, the schema module, the stage 2b producers and their
  tests: unchanged);
- box/stage2b_score.py differs from v12's only in its PATCH_MD5 assignment (AST), and PATCH_MD5 is 1f448599...;
- box/m0e_score.py keeps v2's main-build rules (MAIN_BOUNDS, MIXED_BOUND, REQUIRED, MUTANTS, NATIVES, BUFFERS, HOOK_WIDTHS
  AST-identical to v2's and v12's), has no R any more, and pins exactly the handoff's identities (EXPECTED_PATCH_MD5,
  CUDA_SHA256, CUDA_SHA1_TAG, SEQUENCE, MAIN_DEFINES, FAMILIES) and the verdict codes without NOT SEPARABLE;
- manifest/tree_m0e.md5 is the handoff's 14-file list; manifest/items.json and fetch_plan.json are v12's without the four
  Part A items and their 31 fetch entries (every other entry and key equal);
- the stage 2b producers, remote_preflight.sh and host_memory.sh are v6's bytes, stop_plan.py is v6's code (AST apart from
  docstrings), and the offline qualifier, DESIGN_m0e_selftest.md and PR_DESCRIPTION.md are v2's bytes;
- the v1 to v12 packets still match their own seals; the tiny_muse tools and the reused pins have their bytes;
- no __pycache__, no .pyc and no box/idle_guard.sh exists here.
Then writes PINS_m0e.md5 (every input the launcher reads, repo-relative) and MD5SUMS_m0e (every file here except
REPORT.md, STAGES.log, MD5SUMS_m0e and tests/out/), verifies both, and prints the three seal md5s.
"""
import ast
import hashlib
import json
import sys
from pathlib import Path

V13 = Path(__file__).resolve().parents[1]
REPO = V13.parents[1]
V12 = REPO / "serving/m0e_20261105_v12"
V6 = REPO / "serving/m0e_20261105_v6"
V2 = REPO / "serving/m0e_20261105_v2"
RESHAPE = REPO / "serving/m0e_reshape_20261109_v2"
REL = V13.relative_to(REPO)
PATCH_MD5 = "1f44859940ceed1bb555e70858339aac"
CUDA_SHA256 = "2a541f3405c19f8a09da6bca6407dd7f4b99b2bd67ec5c11d5c0c62350d344d7"
OLD, NEW = "m0e_20261105_v12", "m0e_20261109_v13"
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
         V12: ("6593a4c930902270be498d62f5db587e", "8d9fafc0fcd9dc6523965f0c2f2b548e", "b16fcc981e4df958404c17f068a15ab8")}
# the only files that may differ from v12's beyond the packet path (BOXJOB_HANDOFF.md sections 1-6; the docs)
V13_CHANGED = {"patch.diff", "PREREG_m0e.md", "box/operator/SESSION_DIFF.md",
               "box/run_m0e.sh", "box/m0e_probe.py", "box/m0e_score.py", "box/verdicts.py", "box/stage2b_score.py",
               "manifest/tree_m0e.md5", "manifest/items.json", "manifest/fetch_plan.json", "tools/make_plan.py",
               "tests/fixtures_cpu.py", "tests/dryrun_probe_cpu.py", "tests/schema_vs_dryrun.py", "tests/prove_device_code.py",
               "tests/fixtures_scorer.py", "tests/mutation_scorers.py", "tests/dryrun_flow.py"}
REMOVED = {"tools/finalize_bounds.py", "tests/test_finalizer.py", "tools/seal_v12.py"}
NOT_COMPARED = {"REPORT.md", "STAGES.log", "MD5SUMS_m0e", "PINS_m0e.md5"}
TREE_M0E = """7c0748ba1670eb1bac49d96e9e6021fc  python/sglang/srt/environ.py
8634c7342b8b3d27cf7d8a6c78e7b0b0  python/sglang/srt/layers/moe/muse_spark_wgs/__init__.py
7b0757bd8bc8ec1df30eec140fcf188a  python/sglang/srt/layers/moe/muse_spark_wgs/admission.py
e72270485d871cae4fd9553b52a39668  python/sglang/srt/layers/moe/muse_spark_wgs/build.py
e7dc0dd4f5b06e42c90759f255aab8eb  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_api.h
dfd08945b30a2a9941ad990104e472a9  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_common.cuh
c8ac755385d5bf3dadb8431a18459796  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_kernel.cuh
8bba14c507e281301b7789f1449ced36  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_launch.cu
988ba613632eb0e2c7734a65391ba8cd  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_pipeline.cuh
7a965d934124fb9677dd26879f203efa  python/sglang/srt/layers/moe/muse_spark_wgs/packing.py
2118a816e1c272477e9a3ee8ed98bc4b  python/sglang/srt/layers/moe/muse_spark_wgs/runner.py
d031b0c311d91e30e8e5d70b779aaf01  python/sglang/srt/layers/moe/muse_spark_wgs/selftest.py
fa7307bc8b1736f8d85c0fa2f2f862b6  python/sglang/srt/layers/muse_spark_fp4_moe.py
77916a47ff9c756764c498934d3eb1c8  python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py
"""
SCORER_KEPT = ["MAIN_BOUNDS", "MIXED_BOUND", "REQUIRED", "MUTANTS", "NATIVES", "BUFFERS", "HOOK_WIDTHS"]
SCORER_PINNED = {"EXPECTED_PATCH_MD5": PATCH_MD5, "CUDA_SHA256": CUDA_SHA256, "CUDA_SHA1_TAG": "2f21aa7a",
                 "SEQUENCE": [["main", 384], ["main", 384], ["main", 256]], "MAIN_DEFINES": [],
                 "FAMILIES": {"LUT": [], "PRMT": ["-DWGS_PRMT_SCALES=1"], "SC6": ["-DWGS_PRMT_SCALES=1", "-DWGS_SC6_SCALES=1"]},
                 "CODES": {"PASS": 0, "FAIL": 1, "INCOMPLETE": 3, "FETCH FAILED CLOSED": 4, "INVALID": 7},
                 "ORDER": ("FETCH FAILED CLOSED", "INCOMPLETE", "INVALID", "FAIL", "PASS")}
SAME_AS_V2 = ["offline/qualify_offline.py", "DESIGN_m0e_selftest.md", "PR_DESCRIPTION.md"]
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
       "manifest/base_a55ab7d5/python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py"]   # v13: no finalizer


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


def main() -> int:
    # the scored bytes: the reshape builder's one-build patch, unchanged
    if md5(V13 / "patch.diff") != PATCH_MD5 or (V13 / "patch.diff").read_bytes() != (RESHAPE / "patch.diff").read_bytes():
        refuse("patch.diff is not the one-build patch 1f448599 (serving/m0e_reshape_20261109_v2/patch.diff)")
    # every file but V13_CHANGED is v12's apart from the packet path
    have, want = packet_files(V13), (packet_files(V12) - REMOVED) | {"tools/seal_v13.py"}
    if have != want:
        refuse(f"the file set differs from v12's: extra {sorted(have - want)}, missing {sorted(want - have)}")
    for f in sorted(have - V13_CHANGED - {"tools/seal_v13.py"}):
        new = (V13 / f).read_bytes()
        if OLD.encode() in new:
            refuse(f"{f} still names v12's packet")
        if new.replace(NEW.encode(), OLD.encode()) != (V12 / f).read_bytes():
            refuse(f"{f} differs from v12's apart from the packet path (v13 may change only {sorted(V13_CHANGED)})")
    for f in sorted(V13_CHANGED - {"patch.diff", "PREREG_m0e.md", "box/operator/SESSION_DIFF.md"}):
        if OLD.encode() in (V13 / f).read_bytes():
            refuse(f"{f} still names v12's packet")
    # stage 2b scorer: only the patch pin
    n13, n12 = module_nodes(V13 / "box/stage2b_score.py"), module_nodes(V12 / "box/stage2b_score.py")
    changed = {k for k in set(n13) | set(n12) if n13.get(k) != n12.get(k)}
    if changed != {"PATCH_MD5"} or ast.literal_eval(assigns(V13 / "box/stage2b_score.py")["PATCH_MD5"]) != PATCH_MD5:
        refuse(f"box/stage2b_score.py: {sorted(changed)} differ from v12's (only PATCH_MD5 may, and it must be {PATCH_MD5})")
    # stage 3 scorer: v2's main-build rules kept; the handoff's identities pinned
    a13, a12, a2 = assigns(V13 / "box/m0e_score.py"), assigns(V12 / "box/m0e_score.py"), assigns(V2 / "box/m0e_score.py")
    for k in SCORER_KEPT:
        if not (k in a13 and ast.dump(a13[k]) == ast.dump(a12[k]) == ast.dump(a2[k])):
            refuse(f"box/m0e_score.py: {k} is not v2's and v12's (v13 keeps the main-build rules)")
    for k, v in SCORER_PINNED.items():
        if k not in a13 or ast.literal_eval(a13[k]) != v:
            refuse(f"box/m0e_score.py: {k} is not the handoff's value {v!r}")
    if "R" in a13:
        refuse("box/m0e_score.py: R (Part A's separation ratio) must be gone")
    # manifests
    if (V13 / "manifest/tree_m0e.md5").read_text() != TREE_M0E:
        refuse("manifest/tree_m0e.md5 is not the handoff's 14-file list")
    i13, i12 = json.loads((V13 / "manifest/items.json").read_text()), json.loads((V12 / "manifest/items.json").read_text())
    p13, p12 = json.loads((V13 / "manifest/fetch_plan.json").read_text()), json.loads((V12 / "manifest/fetch_plan.json").read_text())
    a_layers = {it["layer"] for it in i12["items"] if it["part"] == "A"} - {it["layer"] for it in i12["items"] if it["part"] == "B"}
    keep = [e for e in p12["items"] if e["group"] != "partA" and not (e["group"] == "small" and e["layer"] in a_layers)]
    if i13 != {**i12, "items": [it for it in i12["items"] if it["part"] != "A"]} or len(i13["items"]) != 20:
        refuse("manifest/items.json is not v12's 20 Part B items")
    if p13 != {**p12, "items": keep, "total_bytes": sum(e["end"] - e["start"] for e in keep)} or len(p12["items"]) - len(keep) != 31:
        refuse("manifest/fetch_plan.json is not v12's without the 31 Part A entries")
    # older pins kept
    for f in SAME_AS_V2:
        if (V13 / f).read_bytes() != (V2 / f).read_bytes():
            refuse(f"{f} differs from v2's")
    for f in SAME_AS_V6:
        if (V13 / f).read_bytes() != (V6 / f).read_bytes():
            refuse(f"{f} differs from v6's")
    if without_docstrings(V13 / "box/operator/stop_plan.py") != without_docstrings(V6 / "box/operator/stop_plan.py"):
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
    for line in (V13 / "manifest/base_a55ab7d5.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        if md5(V13 / "manifest/base_a55ab7d5" / f) != h:
            refuse(f"base original {f} differs from base_a55ab7d5.md5")
    if any(V13.rglob("__pycache__")) or any(V13.rglob("*.pyc")) or (V13 / "box/idle_guard.sh").exists():
        refuse("a __pycache__, a .pyc or box/idle_guard.sh is in the packet")
    pins = ("".join(f"{md5(V13 / f)}  {REL / f}\n" for f in OWN) + "".join(f"{h}  {f}\n" for f, h in TINY.items())
            + "".join(f"{h}  {f}\n" for f, h in REUSED.items()))
    (V13 / "PINS_m0e.md5").write_text(pins)
    skip = {"REPORT.md", "MD5SUMS_m0e", "STAGES.log"}
    rows = sorted(str(p.relative_to(V13)) for p in V13.rglob("*") if p.is_file() and str(p.relative_to(V13)) not in skip
                  and not str(p.relative_to(V13)).startswith("tests/out/"))
    (V13 / "MD5SUMS_m0e").write_text("".join(f"{md5(V13 / r)}  ./{r}\n" for r in rows))
    for line in (V13 / "PINS_m0e.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(REPO / f) == h, f
    for line in (V13 / "MD5SUMS_m0e").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(V13 / f) == h, f
    print(f"patch {PATCH_MD5} (= the reshape builder's bytes); every file but {len(V13_CHANGED)} = v12's apart from the packet "
          f"path; stage 2b scorer = v12's but PATCH_MD5; stage 3 scorer: v2's main-build rules, the handoff's pins; manifests = "
          f"v12's without Part A; stage 2b producers and preflight = v6's bytes; stop_plan.py = v6's code; v1-v12 seals intact; "
          f"PINS {len(OWN) + len(TINY) + len(REUSED)} lines; MD5SUMS {len(rows)} files")
    for n in ("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"):
        print(f"{md5(V13 / n)}  {REL / n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
