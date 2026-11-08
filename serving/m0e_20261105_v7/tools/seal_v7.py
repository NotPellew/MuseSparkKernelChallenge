#!/usr/bin/env python3
"""Seal the M0e v7 packet (stdlib only), from the repo root, ONLY after every test has run on the final bytes:

  python3 -I serving/m0e_20261105_v7/tools/seal_v7.py

Refuses unless:
- patch.diff is byte-identical to v2's and has md5 6afbe2f6...;
- the stage 3 probe, manifests, offline qualifier and docs are byte-identical to v2's;
- the two files v4 changes on purpose keep v2's rules: in box/m0e_score.py every production constant (bounds, R, gate
  definitions, families, sequence, verdict codes, patch and CUDA identities) is AST-identical to v2's, and in
  tools/finalize_bounds.py the core functions (finalize, new_file_text, blob_id) are AST-identical to v2's;
- the v1, v2, v3, v4, v5 and v6 packets still match their own seals;
- v7 (Yannic 2026-11-08, decisions A and B) changes no producer and no deadline: the stage 2b producers
  (stage2b_arm.py, make_overlay_m0e.py, stage2b_handoff.py), remote_preflight.sh and host_memory.sh are v6's bytes, and
  box/operator/stop_plan.py is AST-identical to v6's apart from its docstrings (two comment and docstring lines name the
  v7 guard);
- the five tiny_muse tools and the reused pins still have their bytes;
- no __pycache__ exists here.
Then writes PINS_m0e.md5 (every input the launcher reads, repo-relative) and MD5SUMS_m0e (every file here except
REPORT.md, STAGES.log, MD5SUMS_m0e and tests/out/), verifies both, and prints the three seal md5s.
"""
import ast
import hashlib
import sys
from pathlib import Path

V7 = Path(__file__).resolve().parents[1]
REPO = V7.parents[1]
V6 = REPO / "serving/m0e_20261105_v6"
V5 = REPO / "serving/m0e_20261105_v5"
V4 = REPO / "serving/m0e_20261105_v4"
V3 = REPO / "serving/m0e_20261105_v3"
V2 = REPO / "serving/m0e_20261105_v2"
V1 = REPO / "serving/m0e_20261105"
REL = V7.relative_to(REPO)
PATCH_MD5 = "6afbe2f6bdd6579f4c71f4873abf3877"
SAME_AS_V2 = ["patch.diff", "box/m0e_probe.py", "manifest/items.json", "manifest/fetch_plan.json", "manifest/tree_m0e.md5",
              "offline/qualify_offline.py", "DESIGN_m0e_selftest.md", "PR_DESCRIPTION.md"]
# v4 to v7 change these two files (Sol's B1, the finalizer suggestion, Kimi's findings, v7's strict schemas); what must stay
# v2's is checked by AST
SCORER_CONSTANTS = ["EXPECTED_PATCH_MD5", "CUDA_SHA256", "CUDA_SHA1_TAG", "R", "MAIN_BOUNDS", "MIXED_BOUND", "REQUIRED",
                    "MUTANTS", "NATIVES", "BUFFERS", "HOOK_WIDTHS", "SEQUENCE", "MAIN_DEFINES", "FAMILIES", "CODES", "ORDER"]
FINALIZER_CORE = ["finalize", "new_file_text", "blob_id"]
SEALS = {V1: {"PREREG_m0e.md": "58936cc66a758e6f051b2ee80c6f1ba8", "PINS_m0e.md5": "cdc3159e00e2ab93dca8d39631b91776",
              "MD5SUMS_m0e": "2cbaffd84b4c8784012c7602b84cf660"},
         V2: {"PREREG_m0e.md": "18c20788499d38620b383c73be8a4644", "PINS_m0e.md5": "596fb3efb60efb00c2abf73d7f95b5e4",
              "MD5SUMS_m0e": "a9cf4c0fdc7e7835b068e760c5a572e3"},
         V3: {"PREREG_m0e.md": "454716ed90c0d987a4d4e290f39772ef", "PINS_m0e.md5": "dc2c27b23cb0edc8ee637e4efe488022",
              "MD5SUMS_m0e": "7ea24060c49890ebd3e0c15c9e39ec5b"},
         V4: {"PREREG_m0e.md": "6206b30d615ffbf7b6cd5c9b2c746e7d", "PINS_m0e.md5": "8635dda45e3a21becd39d77377eec186",
              "MD5SUMS_m0e": "40bde761b2e191f634032ac118cf868b"},
         V5: {"PREREG_m0e.md": "2523f47fb038840b88afc6ec0b94910c", "PINS_m0e.md5": "f40488886bd4234300964d12718b6739",
              "MD5SUMS_m0e": "3ed19b0c6a14586763b1bae647e0851c"},
         V6: {"PREREG_m0e.md": "612a2c2b5203ea2e42c9440878888f27", "PINS_m0e.md5": "d3514ac5234be0bcef6298d8368d71be",
              "MD5SUMS_m0e": "cce5b6cf79188588539cf79154e3db87"}}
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
       "box/operator/session.py", "box/operator/stop_plan.py", "tools/finalize_bounds.py", "manifest/items.json",
       "manifest/fetch_plan.json", "manifest/tree_m0e.md5", "manifest/a55ab7d5_files.txt", "manifest/a55ab7d5_symlinks.tsv",
       "manifest/base_a55ab7d5.md5", "manifest/base_a55ab7d5/python/sglang/srt/environ.py",
       "manifest/base_a55ab7d5/python/sglang/srt/layers/muse_spark_fp4_moe.py",
       "manifest/base_a55ab7d5/python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py"]


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def refuse(msg: str):
    raise SystemExit(f"REFUSED: {msg}")


def top_level(path: Path, names: list, kind) -> dict:
    """ast.dump of the named module-level assignments (kind=ast.Assign) or functions (kind=ast.FunctionDef)."""
    out = {}
    for node in ast.parse(path.read_text()).body:
        if kind is ast.Assign and isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in names:
                    out[t.id] = ast.dump(node.value)
        elif kind is ast.FunctionDef and isinstance(node, ast.FunctionDef) and node.name in names:
            out[node.name] = ast.dump(node)
    return out


def without_docstrings(path: Path) -> str:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body and \
                isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and \
                isinstance(node.body[0].value.value, str):
            node.body = node.body[1:]
    return ast.dump(tree)


def main() -> int:
    if md5(V7 / "patch.diff") != PATCH_MD5:
        refuse("patch.diff md5 is not 6afbe2f6...: a byte change restarts stage 1")
    for f in SAME_AS_V2:
        if (V7 / f).read_bytes() != (V2 / f).read_bytes():
            refuse(f"{f} differs from v2's (it must stay byte-identical)")
    for f in SAME_AS_V6:
        if (V7 / f).read_bytes() != (V6 / f).read_bytes():
            refuse(f"{f} differs from v6's (v7 changes no producer and no operator preflight)")
    if without_docstrings(V7 / "box/operator/stop_plan.py") != without_docstrings(V6 / "box/operator/stop_plan.py"):
        refuse("box/operator/stop_plan.py differs from v6's in code (v7 may change only its comments and docstrings)")
    for f, names, kind in (("box/m0e_score.py", SCORER_CONSTANTS, ast.Assign), ("tools/finalize_bounds.py", FINALIZER_CORE, ast.FunctionDef)):
        new, old = top_level(V7 / f, names, kind), top_level(V2 / f, names, kind)
        if set(old) != set(names) or new != old:
            refuse(f"{f}: {sorted(k for k in names if new.get(k) != old.get(k))} differ from v2's (v7 may not change them)")
    for pkt, seals in SEALS.items():
        for name, want in seals.items():
            if md5(pkt / name) != want:
                refuse(f"{pkt.name}/{name} changed")
        for line in (pkt / "MD5SUMS_m0e").read_text().splitlines():
            h, f = line.split("  ", 1)
            if md5(pkt / f) != h:
                refuse(f"{pkt.name}/{f} changed")
    for f, want in TINY.items():
        if md5(REPO / f) != want:
            refuse(f"{f} is not the bytes stage 2b was tested against ({want})")
    for f, want in REUSED.items():
        if md5(REPO / f) != want:
            refuse(f"reused pin {f} changed")
    for line in (V7 / "manifest/base_a55ab7d5.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        if md5(V7 / "manifest/base_a55ab7d5" / f) != h:
            refuse(f"base original {f} differs from base_a55ab7d5.md5")
    if any(V7.rglob("__pycache__")):
        refuse("a __pycache__ directory exists in the packet")
    if (V7 / "box/idle_guard.sh").exists():
        refuse("box/idle_guard.sh (v6's guard) must not be in the v7 packet")
    pins = ("".join(f"{md5(V7 / f)}  {REL / f}\n" for f in OWN) + "".join(f"{h}  {f}\n" for f, h in TINY.items())
            + "".join(f"{h}  {f}\n" for f, h in REUSED.items()))
    (V7 / "PINS_m0e.md5").write_text(pins)
    skip = {"REPORT.md", "MD5SUMS_m0e", "STAGES.log"}
    rows = sorted(str(p.relative_to(V7)) for p in V7.rglob("*") if p.is_file() and str(p.relative_to(V7)) not in skip
                  and not str(p.relative_to(V7)).startswith("tests/out/"))
    (V7 / "MD5SUMS_m0e").write_text("".join(f"{md5(V7 / r)}  ./{r}\n" for r in rows))
    for line in (V7 / "PINS_m0e.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(REPO / f) == h, f
    for line in (V7 / "MD5SUMS_m0e").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(V7 / f) == h, f
    print(f"patch {PATCH_MD5} (= v2's bytes); scorer constants and finalizer core = v2's (AST); stage 2b producers and the "
          f"operator preflight = v6's bytes; stop_plan.py = v6's code (AST); v1-v6 seals intact; "
          f"PINS {len(OWN) + len(TINY) + len(REUSED)} lines; MD5SUMS {len(rows)} files")
    for n in ("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"):
        print(f"{md5(V7 / n)}  {REL / n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
