#!/usr/bin/env python3
"""Seal the M0e v12 packet (stdlib only), from the repo root, ONLY after every test has run on the final bytes:

  python3 -I -B serving/m0e_20261105_v12/tools/seal_v12.py

Refuses unless:
- patch.diff is byte-identical to v2's and has md5 6afbe2f6...;
- the stage 3 probe, manifests, offline qualifier and docs are byte-identical to v2's;
- the two files v4 changes on purpose keep v2's rules: in box/m0e_score.py every production constant (bounds, R, gate
  definitions, families, sequence, verdict codes, patch and CUDA identities) is AST-identical to v2's, and in
  tools/finalize_bounds.py the core functions (finalize, new_file_text, blob_id) are AST-identical to v2's;
- the v1 to v11 packets still match their own seals;
- v12 (Sol's re-check of v11: an exact btime byte grammar) changes only box/idle_guard.py, tests/test_idle_guard.py and
  the docs: every other file here equals v11's byte for byte once the packet path m0e_20261105_v12 is read as
  m0e_20261105_v11 (box/run_m0e.sh included, comments too), and none still names v11's packet; the file set is v11's with
  seal_v12.py for seal_v11.py;
- v11 (Sol's re-check of v10: one fix within decision E, a strict btime parser) changes only box/idle_guard.py,
  tests/test_idle_guard.py and the docs: every other file here equals v10's byte for byte once the packet path
  m0e_20261105_v11 is read as m0e_20261105_v10 (box/run_m0e.sh included, comments too), and none still names v10's
  packet; the file set is v10's with seal_v11.py for seal_v10.py;
- v10 (Yannic's decision E, 2026-11-08: a plain stale-flag unlink) changes only the idle guard, its tests and the docs:
  every other file here equals v9's byte for byte once the packet path m0e_20261105_v10 is read as m0e_20261105_v9, and
  none still names v9's packet; box/run_m0e.sh may differ from v9's in its comment lines only; the file set is v9's
  without tests/test_d_interleave.py (out of scope under decision E) and with seal_v10.py for seal_v9.py;
- v9 (Sol's v8 re-check, FIX FIRST) changes only the idle guard's decision D and the stage 2b scorer's limits: the stage 3
  scorer, the schema module, verdicts.py, the stage 2b producers, the probe, flow.sh, the finalizer, the manifests,
  stop_plan.py and the operator preflight are v8's bytes; session.py is v8's apart from the packet path; in
  box/stage2b_score.py every module-level node other than the new sealed limits, arm_schema and arm_problems is
  AST-identical to v8's;
- v8 (decision D) and v7 (decisions A and B) keep their checks: the files above are also v7's bytes (the stage 2b scorer
  excepted), the stage 2b producers, remote_preflight.sh and host_memory.sh are v6's bytes, and box/operator/stop_plan.py
  is AST-identical to v6's apart from its docstrings;
- the five tiny_muse tools and the reused pins still have their bytes;
- no __pycache__, no .pyc and no box/idle_guard.sh exists here.
Then writes PINS_m0e.md5 (every input the launcher reads, repo-relative) and MD5SUMS_m0e (every file here except
REPORT.md, STAGES.log, MD5SUMS_m0e and tests/out/), verifies both, and prints the three seal md5s.
"""
import ast
import hashlib
import sys
from pathlib import Path

V12 = Path(__file__).resolve().parents[1]
REPO = V12.parents[1]
V11 = REPO / "serving/m0e_20261105_v11"
V10 = REPO / "serving/m0e_20261105_v10"
V9 = REPO / "serving/m0e_20261105_v9"
V8 = REPO / "serving/m0e_20261105_v8"
V7 = REPO / "serving/m0e_20261105_v7"
V6 = REPO / "serving/m0e_20261105_v6"
V5 = REPO / "serving/m0e_20261105_v5"
V4 = REPO / "serving/m0e_20261105_v4"
V3 = REPO / "serving/m0e_20261105_v3"
V2 = REPO / "serving/m0e_20261105_v2"
V1 = REPO / "serving/m0e_20261105"
REL = V12.relative_to(REPO)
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
              "MD5SUMS_m0e": "cce5b6cf79188588539cf79154e3db87"},
         V7: {"PREREG_m0e.md": "14fd830fe3c7c2a78455960c7bb505bb", "PINS_m0e.md5": "a5b455c91d38d9a9ba2bd4f9444bd992",
              "MD5SUMS_m0e": "30b66fd799d959e7f94615cb2253396d"},
         V8: {"PREREG_m0e.md": "44ce641d60bc5fb0f7c146cbf857604b", "PINS_m0e.md5": "29c050f7a194291ebcb4452d2246e194",
              "MD5SUMS_m0e": "2981b75914682c11c2eed5acad067de3"},
         V9: {"PREREG_m0e.md": "3917f61994166e8e04de39a28fab56ef", "PINS_m0e.md5": "7519e98ddf3cfcb37adc1bd135d6a972",
              "MD5SUMS_m0e": "e2fe7610f8ed2bab05e365220b2ff2f8"},
         V10: {"PREREG_m0e.md": "69f8c6a5dfcee78b3e8de5cfa826dcc9", "PINS_m0e.md5": "95e3ee48852675bcab4e3a3dbe5f4018",
               "MD5SUMS_m0e": "901e59b266ed50fd04c97144c6a09b8a"},
         V11: {"PREREG_m0e.md": "1d85552177c7a79211ac85bd63c52689", "PINS_m0e.md5": "f9c11c5eb90a850e20bcd5c768f09c4f",
               "MD5SUMS_m0e": "3cc914742e1a3ccb1c53719468cf976c"}}
# v12: the only files that may differ from v11's beyond the packet path (the btime byte grammar: guard, its test, docs)
V12_CHANGED = {"box/idle_guard.py", "tests/test_idle_guard.py", "PREREG_m0e.md", "box/operator/SESSION_DIFF.md"}
# v11: the only files that may differ from v10's beyond the packet path (the btime fix: the guard, its test, the docs)
V11_CHANGED = {"box/idle_guard.py", "tests/test_idle_guard.py", "PREREG_m0e.md", "box/operator/SESSION_DIFF.md"}
# v10: the only files that may differ from v9's beyond the packet path (decision E: the guard, its tests, the docs)
V10_CHANGED = {"box/idle_guard.py", "tests/test_idle_guard.py", "PREREG_m0e.md", "box/operator/SESSION_DIFF.md"}
V10_COMMENTS_ONLY = {"box/run_m0e.sh"}   # its comment lines describe the guard; its code lines must be v9's
NOT_COMPARED = {"REPORT.md", "STAGES.log", "MD5SUMS_m0e", "PINS_m0e.md5"}
SAME_AS_V8 = ["box/m0e_score.py", "box/strict_schema.py", "box/verdicts.py", "box/stage2b_arm.py", "box/make_overlay_m0e.py",
              "box/stage2b_handoff.py", "box/m0e_probe.py", "box/flow.sh", "box/operator/stop_plan.py",
              "box/operator/remote_preflight.sh", "box/operator/host_memory.sh", "box/operator/paths.template.json",
              "tools/finalize_bounds.py", "manifest/items.json", "manifest/fetch_plan.json", "manifest/tree_m0e.md5",
              "manifest/a55ab7d5_files.txt", "manifest/a55ab7d5_symlinks.tsv", "manifest/base_a55ab7d5.md5",
              "manifest/base_a55ab7d5/python/sglang/srt/environ.py",
              "manifest/base_a55ab7d5/python/sglang/srt/layers/muse_spark_fp4_moe.py",
              "manifest/base_a55ab7d5/python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py",
              "offline/qualify_offline.py", "DESIGN_m0e_selftest.md", "PR_DESCRIPTION.md"]
# v9 changes box/stage2b_score.py on purpose (finding 3): only these module-level nodes may differ from v8's
S2B_CHANGED = {"HEALTH_MAX_S,HEALTH_MIN_S,CLIENT_S,STOP_S", "arm_schema", "arm_problems"}
SAME_AS_V7 = ["box/m0e_score.py", "box/strict_schema.py", "box/verdicts.py", "box/stage2b_arm.py",
              "box/make_overlay_m0e.py", "box/stage2b_handoff.py", "box/m0e_probe.py", "box/operator/stop_plan.py",
              "box/operator/remote_preflight.sh", "box/operator/host_memory.sh", "box/operator/paths.template.json",
              "tools/finalize_bounds.py", "manifest/items.json", "manifest/fetch_plan.json", "manifest/tree_m0e.md5",
              "manifest/a55ab7d5_files.txt", "manifest/a55ab7d5_symlinks.tsv", "manifest/base_a55ab7d5.md5",
              "offline/qualify_offline.py", "DESIGN_m0e_selftest.md", "PR_DESCRIPTION.md"]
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


def module_nodes(path: Path) -> dict:
    """ast.dump of every module-level node, keyed by its name (assignments by their target names)."""
    out = {}
    for node in ast.parse(path.read_text()).body:
        key = ""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            key = node.name
        elif isinstance(node, ast.Assign):
            key = ",".join(e.id for t in node.targets for e in (t.elts if isinstance(t, ast.Tuple) else [t])
                           if isinstance(e, ast.Name))
        key = key or f"<{type(node).__name__} {hashlib.md5(ast.dump(node).encode()).hexdigest()[:12]}>"   # unnamed: by content
        n = 1
        while f"{key}" + (f"#{n}" if n > 1 else "") in out:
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


def code_lines(text: str) -> list:
    return [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]


def main() -> int:
    # v12: every file except the guard, its test and the docs is v11's, apart from the packet path (no comment exception)
    have12 = packet_files(V12)
    want12 = (packet_files(V11) - {"tools/seal_v11.py"}) | {"tools/seal_v12.py"}
    if have12 != want12:
        refuse(f"the file set differs from v11's: extra {sorted(have12 - want12)}, missing {sorted(want12 - have12)}")
    for f in sorted(have12 - V12_CHANGED - {"tools/seal_v12.py"}):
        new = (V12 / f).read_bytes()
        if b"m0e_20261105_v11" in new:
            refuse(f"{f} still names v11's packet")
        if new.replace(b"m0e_20261105_v12", b"m0e_20261105_v11") != (V11 / f).read_bytes():
            refuse(f"{f} differs from v11's apart from the packet path (v12 changes only the guard, its test and the docs)")
    # v11's check against v10, applied to this packet
    have11 = packet_files(V12)
    want11 = (packet_files(V10) - {"tools/seal_v10.py"}) | {"tools/seal_v12.py"}
    if have11 != want11:
        refuse(f"the file set differs from v10's: extra {sorted(have11 - want11)}, missing {sorted(want11 - have11)}")
    for f in sorted(have11 - V11_CHANGED - V12_CHANGED - {"tools/seal_v12.py"}):
        new = (V12 / f).read_bytes()
        if b"m0e_20261105_v10" in new:
            refuse(f"{f} still names v10's packet")
        if new.replace(b"m0e_20261105_v12", b"m0e_20261105_v10") != (V10 / f).read_bytes():
            refuse(f"{f} differs from v10's apart from the packet path (v11 changes only the guard, its test and the docs)")
    # v10 (decision E): every file except the guard, its tests and the docs is v9's, apart from the packet path
    want = (packet_files(V9) - {"tests/test_d_interleave.py", "tools/seal_v9.py"}) | {"tools/seal_v12.py"}
    have = packet_files(V12)
    if have != want:
        refuse(f"the file set differs from v9's: extra {sorted(have - want)}, missing {sorted(want - have)}")
    for f in sorted(have - V10_CHANGED - V11_CHANGED - V12_CHANGED - {"tools/seal_v12.py"}):
        new = (V12 / f).read_bytes()
        if b"m0e_20261105_v9" in new:
            refuse(f"{f} still names v9's packet")
        norm, old = new.replace(b"m0e_20261105_v12", b"m0e_20261105_v9"), (V9 / f).read_bytes()
        if f in V10_COMMENTS_ONLY:
            if code_lines(norm.decode()) != code_lines(old.decode()):
                refuse(f"{f}: a code line differs from v9's (v10 may change its comments only)")
        elif norm != old:
            refuse(f"{f} differs from v9's apart from the packet path (v10 changes only the guard, its tests and docs)")
    for f in SAME_AS_V8:      # v9: the fix round changes only decision D and the stage 2b scorer's limits
        if (V12 / f).read_bytes() != (V8 / f).read_bytes():
            refuse(f"{f} differs from v8's (v9 changes only decision D and the stage 2b limits)")
    if (V12 / "box/operator/session.py").read_text().replace("m0e_20261105_v12", "m0e_20261105_v8") != \
            (V8 / "box/operator/session.py").read_text():
        refuse("box/operator/session.py differs from v8's apart from the packet path")
    new, old = module_nodes(V12 / "box/stage2b_score.py"), module_nodes(V8 / "box/stage2b_score.py")
    changed = {k for k in set(new) | set(old) if new.get(k) != old.get(k)}
    if not changed <= S2B_CHANGED or "arm_schema" not in changed or "arm_problems" not in changed:
        refuse(f"box/stage2b_score.py: {sorted(changed)} differ from v8's (v9 may change only {sorted(S2B_CHANGED)})")
    # from here on: seal_v8.py's own checks (against v7, v6 and v2), applied to this packet
    for f in SAME_AS_V7:      # v8: decision D changed only the idle guard
        if (V12 / f).read_bytes() != (V7 / f).read_bytes():
            refuse(f"{f} differs from v7's")
    if (V12 / "box/operator/session.py").read_text().replace("m0e_20261105_v12", "m0e_20261105_v7") != \
            (V7 / "box/operator/session.py").read_text():
        refuse("box/operator/session.py differs from v7's apart from the packet path")
    if md5(V12 / "patch.diff") != PATCH_MD5:
        refuse("patch.diff md5 is not 6afbe2f6...: a byte change restarts stage 1")
    for f in SAME_AS_V2:
        if (V12 / f).read_bytes() != (V2 / f).read_bytes():
            refuse(f"{f} differs from v2's (it must stay byte-identical)")
    for f in SAME_AS_V6:
        if (V12 / f).read_bytes() != (V6 / f).read_bytes():
            refuse(f"{f} differs from v6's (v7 changes no producer and no operator preflight)")
    if without_docstrings(V12 / "box/operator/stop_plan.py") != without_docstrings(V6 / "box/operator/stop_plan.py"):
        refuse("box/operator/stop_plan.py differs from v6's in code (v7 may change only its comments and docstrings)")
    for f, names, kind in (("box/m0e_score.py", SCORER_CONSTANTS, ast.Assign), ("tools/finalize_bounds.py", FINALIZER_CORE, ast.FunctionDef)):
        new, old = top_level(V12 / f, names, kind), top_level(V2 / f, names, kind)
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
    for line in (V12 / "manifest/base_a55ab7d5.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        if md5(V12 / "manifest/base_a55ab7d5" / f) != h:
            refuse(f"base original {f} differs from base_a55ab7d5.md5")
    if any(V12.rglob("__pycache__")):
        refuse("a __pycache__ directory exists in the packet")
    if (V12 / "box/idle_guard.sh").exists() or any(V12.rglob("*.pyc")):
        refuse("box/idle_guard.sh (v6's guard) or a .pyc must not be in the packet")
    pins = ("".join(f"{md5(V12 / f)}  {REL / f}\n" for f in OWN) + "".join(f"{h}  {f}\n" for f, h in TINY.items())
            + "".join(f"{h}  {f}\n" for f, h in REUSED.items()))
    (V12 / "PINS_m0e.md5").write_text(pins)
    skip = {"REPORT.md", "MD5SUMS_m0e", "STAGES.log"}
    rows = sorted(str(p.relative_to(V12)) for p in V12.rglob("*") if p.is_file() and str(p.relative_to(V12)) not in skip
                  and not str(p.relative_to(V12)).startswith("tests/out/"))
    (V12 / "MD5SUMS_m0e").write_text("".join(f"{md5(V12 / r)}  ./{r}\n" for r in rows))
    for line in (V12 / "PINS_m0e.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(REPO / f) == h, f
    for line in (V12 / "MD5SUMS_m0e").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(V12 / f) == h, f
    print(f"v12: every file but the guard, its test and docs = v11's apart from the packet path; v11's and v10's checks kept; "
          f"patch {PATCH_MD5} (= v2's bytes); stage 3 scorer, schemas, producers, probe, flow.sh, finalizer, manifests, "
          f"stop_plan.py and the operator preflight = v8's and v7's bytes; stage 2b scorer = v8's (AST) apart from "
          f"{sorted(S2B_CHANGED)}; session.py = v8's apart from its path; scorer constants and finalizer core = v2's (AST); "
          f"stage 2b producers and the operator preflight = v6's bytes; stop_plan.py = v6's code (AST); v1-v11 seals intact; "
          f"PINS {len(OWN) + len(TINY) + len(REUSED)} lines; MD5SUMS {len(rows)} files")
    for n in ("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"):
        print(f"{md5(V12 / n)}  {REL / n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
