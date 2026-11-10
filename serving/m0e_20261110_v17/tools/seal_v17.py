#!/usr/bin/env python3
"""Seal the M0e v17 packet (stdlib only), from the repo root, ONLY after every test has run on the final bytes:

  SGL_REPO=<git repo with 297e54fd> python3 -I -B serving/m0e_20261110_v17/tools/seal_v17.py [--write-diff]

v17 = v16's job (serving/m0e_20261109_v16, sealed d7eb8e23 / 21a7e352 / d5d155e1) with only what the new base SGLang
297e54fd, the judge image f832b5c3 and the rebased patch 79ee7d9d force, plus Yannic's 900-s stage 2b health cap
(2026-11-10 19:14 UTC). This tool proves that relation file by file and refuses unless:
- patch.diff is md5 79ee7d9d..., byte-identical to serving/m0e_rebase_297e54fd_20261110/patch.diff, which that packet's
  MD5SUMS lists, and whose STAGES.log records STAGE 1 PASS for that md5;
- the file set is v16's minus REMOVED (the a55ab7d5 manifests, v16's seal tool) plus ADDED (listed below);
- every other file is v16's bytes with the packet path read as v16's (SAME), or a declared CHANGED file whose unified diff
  against v16 equals the one recorded in tools/v16_to_v17.diff (--write-diff writes it; reviewers read that one file);
- the Python box files differ from v16's only in the named module-level nodes, with the pinned values (AST, strings and
  the two changed numbers normalized where stated): m0e_score (EXPECTED_PATCH_MD5), stage2b_score (PATCH_MD5, TOOLS,
  LAUNCHER, TINY_FILES, the health limits, BASE_MODIFIED, one message string), m0e_probe (PINS, one string in modules),
  make_overlay_m0e (one import string), stage2b_arm (TINY, CLIENT_DIR, main's default 900 and client path), stop_plan
  (functions identical, every constant v16's, STAGE2B_CAP renamed LAUNCH_WINDOW with the same 3520); session.py SAME;
- box/realprobe_297e54fd.py is realprobe.py 29f0846e with exactly three lines changed (each marked V17-297) and one
  docstring paragraph inserted;
- box/run_m0e.sh from its stage 3 section to the end is v16's bytes; it pins the image digest, the tool dirs, S2B_HEALTH=900
  and LAUNCH_WINDOW=3520 and names no old base, tag or serving/sglang outside comments;
- the manifests: tree_m0e.md5 = the rebase's evidence/tree_m0e.md5; 297e54fd_files.txt, 297e54fd_symlinks.tsv and
  base_297e54fd.md5 re-derived from `git archive 297e54fd python/sglang` of SGL_REPO; the image files' sha256 = their
  digests, and the config's environment names no token variable;
- PREREG_m0e.md names the patch md5, the CUDA pin, the image digest, the base commit and the 19:14 decision verbatim, and
  keeps v16's text after its first line; SESSION_DIFF.md is v16's plus its section 17;
- the v1 to v16 packets still match their seals; the tiny-model tools, their ref/ files, client.py and the reused pins
  have their bytes; no __pycache__ or .pyc; every file o+r and every directory o+rx.
Then writes PINS_m0e.md5 (every input the launcher and the preflight read, repo-relative) and MD5SUMS_m0e (every file
here except REPORT.md, STAGES.log, DECISIONS.log.t3, MD5SUMS_m0e and tests/out/), verifies both and prints the seal md5s.
"""
import ast
import difflib
import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

V17 = Path(__file__).resolve().parents[1]
REPO = V17.parents[1]
V16 = REPO / "serving/m0e_20261109_v16"
REBASE = REPO / "serving/m0e_rebase_297e54fd_20261110"
REL = V17.relative_to(REPO)
NEW_PATH, V16_PATH = "m0e_20261110_v17", "m0e_20261109_v16"
PATCH_MD5 = "79ee7d9d931d8658f699fa49fed5a5e9"
CUDA_SHA256 = "b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9"
BASE = "297e54fd105e974cdf401e5b4d20253a22c16f90"
INDEX = "f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f"
CONFIG = "f3a303d4028dc4597e312c96ada28fa19509f46559601a94e89dc630ac1ef152"
AMD64 = "f7876bef696ccf9cf75a2bf7ccb82970f5fac577f082fb8ca95c9a59d2160eb5"
DECISION = ('"the stage 2b server health cap becomes 900 s (was\n  600 s) per tiny-model server, because the new image adds a '
            "FlashInfer autotune before graph capture (116 s cold\n  locally; v16's cold first arm took 397 s). Fold it into the "
            'stop plan and keep the job cap <= 90 GPU-min including the\n  image pull."')
SEALS = {**{REPO / k: v for k, v in {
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
    "serving/m0e_20261109_v16": ("d7eb8e2320302a198e324ac53503b805", "21a7e352b67796e80e12f47b5fbc2aad", "d5d155e1bfc41c862d1add51d4cc367e")}.items()}}
NOT_COMPARED = {"REPORT.md", "STAGES.log", "MD5SUMS_m0e", "PINS_m0e.md5", "DECISIONS.log.t3", "REPORT_ONLY_JOB_PLAN.md",
                "DECISIONS.log", "tools/v16_to_v17.diff"}
REMOVED = {"manifest/a55ab7d5_files.txt", "manifest/a55ab7d5_symlinks.tsv", "manifest/base_a55ab7d5.md5",
           "manifest/base_a55ab7d5/python/sglang/srt/environ.py", "manifest/base_a55ab7d5/python/sglang/srt/layers/muse_spark_fp4_moe.py",
           "manifest/base_a55ab7d5/python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py", "tools/seal_v16.py"}
ADDED = {"box/realprobe_297e54fd.py", "manifest/297e54fd_files.txt", "manifest/297e54fd_symlinks.tsv", "manifest/base_297e54fd.md5",
         "manifest/image/index_f832b5c3.json", "manifest/image/amd64_manifest_f7876bef.json", "manifest/image/config_f3a303d4.json",
         "tests/test_image_section.py", "tests/image_dryrun.py", "tools/run_tests_v17.sh", "tools/seal_v17.py"}
CHANGED = {  # the reason, for the recorded diff's header
    "PREREG_m0e.md": "doc: section 0 (v17) ahead of v16's text kept as history",
    "box/operator/SESSION_DIFF.md": "doc: title and section 17",
    "box/run_m0e.sh": "image by digest + pull and base tree from the image (section 2a); tool dirs; S2B_HEALTH 900; LAUNCH_WINDOW",
    "box/m0e_score.py": "EXPECTED_PATCH_MD5 79ee7d9d",
    "box/stage2b_score.py": "PATCH_MD5, the 297e54fd tiny tools, TINY_FILES, HEALTH_MAX_S 900, BASE_MODIFIED (297e54fd)",
    "box/m0e_probe.py": "the realprobe copy for 297e54fd",
    "box/make_overlay_m0e.py": "the import check names the moved muse_spark_nvfp4_moe",
    "box/stage2b_arm.py": "the 297e54fd launcher dir; client.py stays; default health 900",
    "box/operator/stop_plan.py": "STAGE2B_CAP renamed LAUNCH_WINDOW (same 3520; every deadline v16's)",
    "box/operator/remote_preflight.sh": "pinned image config for the token audit; no image required; disk floors for the pull",
    "box/operator/check_pins.template.sh": "the serving/sglang check removed (no longer an input)",
    "box/operator/SYNC_FILES.txt": "no serving/sglang, no realprobe.py; the 297e54fd tiny tools and ref/",
    "manifest/tree_m0e.md5": "the rebase's 14-file list",
    "offline/qualify_offline.py": "the moved norm import (never-run scaffolding)",
    "patch.diff": "the rebased patch (identity-checked, not diffed)",
    "tests/fixtures_cpu.py": "the rebase's adapted copy (REBASE-297 edits)",
    "tests/dryrun_probe_cpu.py": "the rebase's adapted copy (docstring)",
    "tests/make_tree.sh": "the rebase's full-archive make_tree (297e54fd, SGL_REPO)",
    "tests/prove_device_code.py": "item 7: the rebase's compiled-input record",
    "tests/fixtures_scorer.py": "X17a / X17b literal identities",
    "tests/fixtures_stage2b.py": "the new literals; the health sweep at 900; V17a-c",
    "tests/dryrun_flow.py": "never-healthy window 900",
    "tests/test_stop_plan.py": "C2 / C3 / W3 for LAUNCH_WINDOW; C2b, C3b",
    "tests/test_operator_paths.py": "P1 floor 45 GiB; L2 for six symlinks",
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
REALPROBE = (REPO / "serving/m0_20261104_realprobe/box/realprobe.py", "29f0846e1981e24db25d4bfebb650044")


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def refuse(msg: str):
    raise SystemExit(f"REFUSED: {msg}")


def files_of(pkt: Path) -> set:
    return {str(p.relative_to(pkt)) for p in pkt.rglob("*") if p.is_file() and not str(p.relative_to(pkt)).startswith("tests/out/")
            and str(p.relative_to(pkt)) not in NOT_COMPARED and not p.name.startswith("REVIEW_")}


RAW_DOCS = {"PREREG_m0e.md", "box/operator/SESSION_DIFF.md"}   # rewritten docs: compared with v16's text as written


def v16_text(f: str) -> str:
    t = (V16 / f).read_text()
    return t if f in RAW_DOCS else t.replace(V16_PATH, NEW_PATH)


def nodes(text: str) -> dict:
    """{name: node} of the module body (functions, classes, single assignments, the docstring as <doc>)."""
    out = {}
    for i, n in enumerate(ast.parse(text).body):
        if i == 0 and isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            out["<doc>"] = n
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out[n.name] = n
        elif isinstance(n, ast.Assign):
            out[",".join(e.id for t in n.targets for e in (t.elts if isinstance(t, ast.Tuple) else [t]) if isinstance(e, ast.Name))] = n
        else:
            out[f"<{type(n).__name__} {hashlib.md5(ast.dump(n).encode()).hexdigest()[:10]}>"] = n
    return out


class _Norm(ast.NodeTransformer):
    def __init__(self, names=None, nums=None):
        self.names, self.nums = names or {}, nums or {}

    def visit_Constant(self, n):
        if isinstance(n.value, str):
            return ast.copy_location(ast.Constant(""), n)
        if n.value in self.nums:
            return ast.copy_location(ast.Constant(self.nums[n.value]), n)
        return n

    def visit_Name(self, n):
        return ast.copy_location(ast.Name(self.names.get(n.id, n.id), n.ctx), n)


def norm(node, **kw) -> str:
    return ast.dump(_Norm(**kw).visit(ast.parse(ast.unparse(node))))


def lit(text: str, name: str):
    return ast.literal_eval(nodes(text)[name].value)


def ast_relation(f: str, allowed: set, checks):
    new, old = (V17 / f).read_text(), v16_text(f)
    a, b = nodes(new), nodes(old)
    diff = {k for k in set(a) | set(b) if (ast.dump(a[k]) if k in a else None) != (ast.dump(b[k]) if k in b else None)}
    if not diff <= allowed:
        refuse(f"{f}: nodes {sorted(diff - allowed)} differ from v16's (only {sorted(allowed)} may)")
    checks(new, old, a, b)


def recorded_diff() -> str:
    out = io.StringIO()
    out.write(f"# v16 ({V16_PATH}) -> v17 ({NEW_PATH}): every CHANGED file's unified diff, v16's packet path read as v17's.\n")
    out.write("# patch.diff is checked by identity (serving/m0e_rebase_297e54fd_20261110/patch.diff), not diffed here.\n")
    for f in sorted(REMOVED):
        out.write(f"# REMOVED {f}\n")
    for f in sorted(ADDED):
        out.write(f"# ADDED {f}" + (f" md5 {md5(V17 / f)}" if f != "tools/seal_v17.py" else "") + "\n")
    for f in sorted(CHANGED):
        out.write(f"# CHANGED {f}: {CHANGED[f]}\n")
    for f in sorted(CHANGED):
        if f == "patch.diff":
            continue
        out.writelines(difflib.unified_diff(v16_text(f).splitlines(keepends=True), (V17 / f).read_text().splitlines(keepends=True),
                                            f"v16/{f}", f"v17/{f}", n=2))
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


def main() -> int:
    write = "--write-diff" in sys.argv[1:]
    # the scored bytes: the rebased patch, as the rebase packet lists and recorded stage 1 for it
    if md5(V17 / "patch.diff") != PATCH_MD5 or (V17 / "patch.diff").read_bytes() != (REBASE / "patch.diff").read_bytes():
        refuse("patch.diff is not the rebased patch 79ee7d9d (serving/m0e_rebase_297e54fd_20261110/patch.diff)")
    if f"{PATCH_MD5}  patch.diff" not in (REBASE / "MD5SUMS").read_text().splitlines():
        refuse("the rebase packet's MD5SUMS does not list patch.diff as 79ee7d9d")
    if not any(ln.startswith(f"STAGE 1 PASS md5={PATCH_MD5} ") for ln in (REBASE / "STAGES.log").read_text().splitlines()):
        refuse("the rebase packet's STAGES.log has no STAGE 1 PASS for 79ee7d9d")
    # the file set
    have, v16 = files_of(V17), files_of(V16)
    want = (v16 - REMOVED) | ADDED
    if have != want:
        refuse(f"the file set is not v16's - REMOVED + ADDED: extra {sorted(have - want)}, missing {sorted(want - have)}")
    if not set(CHANGED) <= have - ADDED:
        refuse(f"declared CHANGED files missing: {sorted(set(CHANGED) - have)}")
    for f in sorted(have - ADDED - set(CHANGED)):
        if (V17 / f).read_bytes() != v16_text(f).encode() if f.endswith((".py", ".sh", ".md", ".txt", ".json", ".tsv", ".md5", ".t3")) \
                else (V17 / f).read_bytes() != (V16 / f).read_bytes():
            refuse(f"{f} is not declared CHANGED but differs from v16's (packet path read as v16's)")
    for f in sorted(CHANGED):
        if f != "patch.diff" and (V17 / f).read_text() == v16_text(f):
            refuse(f"{f} is declared CHANGED but equals v16's")
    # the recorded diff
    rd = recorded_diff()
    if write:
        (V17 / "tools/v16_to_v17.diff").write_text(rd)
        print(f"wrote tools/v16_to_v17.diff ({len(rd.splitlines())} lines); rerun without --write-diff to seal")
        return 0
    if not (V17 / "tools/v16_to_v17.diff").is_file() or (V17 / "tools/v16_to_v17.diff").read_text() != rd:
        refuse("tools/v16_to_v17.diff is not the diff of the CHANGED files (run --write-diff, review it, then seal)")
    # Python box files: only the named nodes differ, with the pinned values
    ast_relation("box/m0e_score.py", {"EXPECTED_PATCH_MD5"},
                 lambda new, old, a, b: lit(new, "EXPECTED_PATCH_MD5") == PATCH_MD5 or refuse("m0e_score: EXPECTED_PATCH_MD5"))

    def s2b(new, old, a, b):
        want_tools = {k: v for k, v in TINY.items() if k.endswith((".py", ".sh")) and "/ref/" not in k}
        ok = (lit(new, "PATCH_MD5") == PATCH_MD5 and lit(new, "TOOLS") == want_tools
              and lit(new, "LAUNCHER") == "serving/tools/tiny_muse_297e54fd/launch_tiny.sh"
              and lit(new, "TINY_FILES") == {"config.json", "generation_config.json", "hf_quant_config.json", "processor_config.json",
                                             "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"}
              and lit(new, "HEALTH_MAX_S,HEALTH_MIN_S,CLIENT_S,STOP_S") == (900.0, 60.0, 60.0, 90.0)
              and lit(old, "HEALTH_MAX_S,HEALTH_MIN_S,CLIENT_S,STOP_S") == (600.0, 60.0, 60.0, 90.0)
              and lit(new, "BASE_MODIFIED") == {"srt/environ.py": "6a95b0468100af02be6bdc4f011c0509",
                                                "srt/layers/muse_spark/muse_spark_fp4_moe.py": "3800ab7c0086a0d76f2e24748b2cd983",
                                                "srt/layers/muse_spark/muse_spark_nvfp4_moe.py": "6d1485fb472a4ebdc251bd040b5ab474"}
              and norm(a["proof_problems"]) == norm(b["proof_problems"]))
        ok or refuse("stage2b_score: a pinned value or proof_problems beyond its message")
    ast_relation("box/stage2b_score.py", {"<doc>", "PATCH_MD5", "TOOLS", "LAUNCHER", "TINY_FILES", "HEALTH_MAX_S,HEALTH_MIN_S,CLIENT_S,STOP_S",
                                          "BASE_MODIFIED", "proof_problems"}, s2b)

    def probe(new, old, a, b):
        pins = {ast.unparse(k): ast.literal_eval(v) for k, v in zip(a["PINS"].value.keys, a["PINS"].value.values)}
        ok = (pins == {"HERE / 'realprobe_297e54fd.py'": md5(V17 / "box/realprobe_297e54fd.py"),
                       "REPO / 'serving/m0_20261104_gate/box/gate_lib.py'": REUSED["serving/m0_20261104_gate/box/gate_lib.py"]}
              and norm(a["modules"]) == norm(b["modules"]) and "realprobe_297e54fd.py" in ast.unparse(a["modules"]))
        ok or refuse("m0e_probe: PINS or modules beyond the realprobe copy")
    ast_relation("box/m0e_probe.py", {"<doc>", "PINS", "modules"}, probe)
    ast_relation("box/make_overlay_m0e.py", {"<doc>", "import_check"},
                 lambda new, old, a, b: (norm(a["import_check"]) == norm(b["import_check"])
                                         and "import sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe as q" in ast.unparse(a["import_check"]))
                 or refuse("make_overlay: import_check beyond the moved module"))

    def arm(new, old, a, b):
        ok = (lit(new, "TINY") == "serving/tools/tiny_muse_297e54fd" and lit(new, "CLIENT_DIR") == "serving/tools/tiny_muse"
              and lit(old, "TINY") == "serving/tools/tiny_muse"
              and norm(a["main"], names={"CLIENT_DIR": "TINY"}, nums={900: 600}) == norm(b["main"]))
        ok or refuse("stage2b_arm: beyond TINY / CLIENT_DIR / the default 900")
    ast_relation("box/stage2b_arm.py", {"<doc>", "TINY", "CLIENT_DIR", "main"}, arm)

    def sp(new, old, a, b):
        g_new, g_old = {}, {}
        exec(compile(new, "stop_plan_v17", "exec"), g_new)
        exec(compile(old, "stop_plan_v16", "exec"), g_old)
        c_new = {k: v for k, v in g_new.items() if k.isupper()}
        c_old = {k: v for k, v in g_old.items() if k.isupper()}
        c_old["LAUNCH_WINDOW"] = c_old.pop("STAGE2B_CAP")
        ok = c_new == c_old and c_new["LAUNCH_WINDOW"] == 3520 and all(ast.dump(a[k]) == ast.dump(b[k]) for k in a if isinstance(a[k], ast.FunctionDef))
        ok or refuse("stop_plan: a constant or a function differs beyond the rename")
    ast_relation("box/operator/stop_plan.py", {"<doc>", "STAGE2B_CAP", "LAUNCH_WINDOW", "BOX_HARD_END"}, sp)
    # the realprobe copy: three lines and one docstring paragraph
    if md5(REALPROBE[0]) != REALPROBE[1]:
        refuse("serving/m0_20261104_realprobe/box/realprobe.py is not 29f0846e")
    old_l, new_l = REALPROBE[0].read_text().splitlines(), (V17 / "box/realprobe_297e54fd.py").read_text().splitlines()
    ops = [o for o in difflib.SequenceMatcher(a=old_l, b=new_l, autojunk=False).get_opcodes() if o[0] != "equal"]
    ins = [o for o in ops if o[0] == "insert"]
    rep = [o for o in ops if o[0] == "replace"]
    if len(ops) != 4 or len(ins) != 1 or ins[0][1] not in (2, 3) or len(rep) != 3 or any(o[2] - o[1] != 1 or o[4] - o[3] != 1 for o in rep) \
            or not all("V17-297" in new_l[o[3]] for o in rep):
        refuse("box/realprobe_297e54fd.py is not realprobe.py with three marked lines and one docstring paragraph")
    # the launcher: stage 3 to the end is v16's; its pins; no old base outside comments
    sh, sh16 = (V17 / "box/run_m0e.sh").read_text(), v16_text("box/run_m0e.sh")
    mark = "# ------------------------------------------------------------------------------------------ 4. stage 3"
    if sh[sh.index(mark):] != sh16[sh16.index(mark):]:
        refuse("box/run_m0e.sh: the stage 3, cleanup and verdict sections differ from v16's")
    need = [f"IMAGE=lmsysorg/sglang@sha256:{INDEX}", f"IMAGE_INDEX=sha256:{INDEX}", f"IMAGE_CONFIG=sha256:{CONFIG}",
            'TINYT="serving/tools/tiny_muse_297e54fd"', 'CLIENTT="serving/tools/tiny_muse"', "S2B_HEALTH=900 ", "LAUNCH_WINDOW=3520",
            "HARD_END=$(( START + LAUNCH_WINDOW + 960 ))", "2a. v17: the image and the base tree"]
    code = "\n".join(ln for ln in sh.splitlines() if not ln.lstrip().startswith("#"))
    bad = [t for t in ("serving/sglang", "a55ab7d5", "dev-muse-spark-open", "sglang_base_tree") if t in code]
    if [t for t in need if t not in sh] or bad:
        refuse(f"box/run_m0e.sh: missing {[t for t in need if t not in sh]}, old names in code {bad}")
    for f in ("box/operator/remote_preflight.sh", "box/operator/check_pins.template.sh", "box/operator/SYNC_FILES.txt"):
        code = "\n".join(ln for ln in (V17 / f).read_text().splitlines() if not ln.lstrip().startswith("#"))
        if [t for t in ("serving/sglang", "a55ab7d5", "dev-muse-spark-open", "sglang_base_tree", "tiny_muse/make_tiny") if t in code]:
            refuse(f"{f} still names the old base, tag or tools")
    # manifests
    if (V17 / "manifest/tree_m0e.md5").read_bytes() != (REBASE / "evidence/tree_m0e.md5").read_bytes():
        refuse("manifest/tree_m0e.md5 is not the rebase's evidence/tree_m0e.md5")
    files, links, sums = git_archive_listing()
    if ((V17 / "manifest/297e54fd_files.txt").read_text().splitlines() != files
            or (V17 / "manifest/297e54fd_symlinks.tsv").read_text().splitlines() != links
            or (V17 / "manifest/base_297e54fd.md5").read_text().splitlines() != sums):
        refuse("the 297e54fd manifests are not the git archive's file list, symlinks and md5s")
    for f, h in (("manifest/image/index_f832b5c3.json", INDEX), ("manifest/image/amd64_manifest_f7876bef.json", AMD64),
                 ("manifest/image/config_f3a303d4.json", CONFIG)):
        if hashlib.sha256((V17 / f).read_bytes()).hexdigest() != h:
            refuse(f"{f}: sha256 is not its digest")
    idx = json.loads((V17 / "manifest/image/index_f832b5c3.json").read_text())
    man = json.loads((V17 / "manifest/image/amd64_manifest_f7876bef.json").read_text())
    if not any(m["digest"] == f"sha256:{AMD64}" and m.get("platform", {}).get("architecture") == "amd64" for m in idx["manifests"]) \
            or man["config"]["digest"] != f"sha256:{CONFIG}":
        refuse("the image index / amd64 manifest / config chain is broken")
    env = json.loads((V17 / "manifest/image/config_f3a303d4.json").read_text())["config"]["Env"]
    if [x for x in env if ("TOKEN" in x.split("=")[0].upper() or "API_KEY" in x.split("=")[0].upper())
            and x.upper().startswith(("HF_", "HUGGINGFACE", "HUGGING_FACE"))]:
        refuse("the image config sets a token variable")
    # the docs
    pre = (V17 / "PREREG_m0e.md").read_text()
    v16_pre = (V16 / "PREREG_m0e.md").read_text().split("\n", 1)[1]
    if not all(t in pre for t in (PATCH_MD5, CUDA_SHA256, INDEX, BASE, DECISION)) or v16_pre not in pre:
        refuse("PREREG_m0e.md lacks the patch md5, the CUDA pin, the image digest, the base, the 19:14 decision or v16's text")
    sd, sd16 = (V17 / "box/operator/SESSION_DIFF.md").read_text(), v16_text("box/operator/SESSION_DIFF.md")
    i, j = sd.index("## 17. v17"), sd.index("## Unchanged (inherited behaviour")
    back = (sd[:i] + sd[j:]).replace("kept in v14, v16 and v17 (the two", "kept in v14 and v16 (the two")
    if back.split("\n", 1)[1] != sd16.split("\n", 1)[1]:
        refuse("box/operator/SESSION_DIFF.md is not v16's plus its title and section 17")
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
    if any(V17.rglob("__pycache__")) or any(V17.rglob("*.pyc")):
        refuse("a __pycache__ or .pyc is in the packet")
    modes = [str(p.relative_to(V17)) for p in [V17, *V17.rglob("*")]
             if not (p.stat().st_mode & (stat.S_IROTH | (stat.S_IXOTH if p.is_dir() else 0))) == (stat.S_IROTH | (stat.S_IXOTH if p.is_dir() else 0))]
    if modes:
        refuse(f"files without o+r or directories without o+rx: {modes[:5]}")
    pins = ("".join(f"{md5(V17 / f)}  {REL / f}\n" for f in OWN) + "".join(f"{h}  {f}\n" for f, h in TINY.items())
            + "".join(f"{h}  {f}\n" for f, h in REUSED.items()))
    (V17 / "PINS_m0e.md5").write_text(pins)
    skip = {"REPORT.md", "MD5SUMS_m0e", "STAGES.log", "DECISIONS.log.t3"}
    rows = sorted(str(p.relative_to(V17)) for p in V17.rglob("*") if p.is_file() and str(p.relative_to(V17)) not in skip
                  and not str(p.relative_to(V17)).startswith("tests/out/"))
    (V17 / "MD5SUMS_m0e").write_text("".join(f"{md5(V17 / r)}  ./{r}\n" for r in rows))
    for p in (V17 / "PINS_m0e.md5", V17 / "MD5SUMS_m0e"):
        p.chmod(p.stat().st_mode | stat.S_IROTH)
    for line in (V17 / "PINS_m0e.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(REPO / f) == h, f
    for line in (V17 / "MD5SUMS_m0e").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(V17 / f) == h, f
    n_same = len(have - ADDED - set(CHANGED))
    print(f"patch {PATCH_MD5} (= the rebase packet's bytes, STAGE 1 PASS); {n_same} files = v16's apart from the packet path, "
          f"{len(CHANGED)} CHANGED (tools/v16_to_v17.diff, {len(rd.splitlines())} lines), {len(ADDED)} added, {len(REMOVED)} removed; "
          f"box AST relations, realprobe copy, launcher stage 3 = v16's, manifests re-derived from 297e54fd, image chain, docs: "
          f"all checked; v1-v16 seals intact; PINS {len(OWN) + len(TINY) + len(REUSED)} lines; MD5SUMS {len(rows)} files")
    for n in ("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"):
        print(f"{md5(V17 / n)}  {REL / n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
