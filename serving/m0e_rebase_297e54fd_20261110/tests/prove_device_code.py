#!/usr/bin/env python3
"""v13/v14: prove that the tree compiles exactly the pinned one-build identities (CPU only; no compiler or GPU is run).
REBASE-297: v16's proof (serving/m0e_20261109_v16/tests/prove_device_code.py, md5 801956ab...), ported to the patch rebased
onto SGLang 297e54fd. Every v16 check and expected value is kept; the additions are marked REBASE-297 below.

  .venv-judge/bin/python -I -B serving/m0e_rebase_297e54fd_20261110/tests/prove_device_code.py --tree <tree from make_tree.sh> [--out FILE]

v2-v12 compared the tree's sources with frozen M0d's. The one-build patch changes the CUDA text on purpose: the
deferred-release switch is gone and two csrc files are renamed (serving/m0e_reshape_20261109_v2/REPORT.md); v3 adds two
comment lines; v4 adds a notice above the line the build strips in csrc/wgs_api.h, so its compiled input is v3's. So its
device code cannot equal M0d's as text. What this test checks, against the pins of
serving/m0e_reshape_20261109_v4/BOXJOB_HANDOFF.md section 1:
  1. the assembled CUDA (build.cuda_source()) has sha256 b3a158ce...; its sha1 tag is 738f2613;
  2. every scale family (LUT, PRMT, SC6) has exactly the pinned define tuple (one build);
  3. every keyword torch's load_inline receives, with the device capability faked as (9, 0): the pinned extension name,
     the one entry point wgs_moe_forward, the CUDA flags -O3 / sm_90a / -lineinfo plus the defines, the pinned CUDA text,
     verbose False. A second build per family does not exist;
  4. the build child's source names wgs_build_child and prints WGS_BUILT;
  5. the scorer's expectations (box/m0e_score.py expected_builds / expected_name / CUDA_SHA256 / CUDA_SHA1_TAG) and the
     probe's family label (box/m0e_probe.py build_of) equal what the tree computes;
  6. the builders' records, read only, each with the md5 its packet's MD5SUMS lists: v4's compiled input equals v3's
     (serving/m0e_reshape_20261109_v4/evidence/compiled_input_v3_vs_v4.json: "equal" true), v3's SASS equals v2's
     (serving/m0e_reshape_20261109_v3/evidence/sass/cmp_v3_vs_v2.json) and v2's equals the tested kernels of b40bb0c6
     (serving/m0e_reshape_20261109_v2/evidence/sass/cmp_v2_vs_original.json), IDENTICAL for every kernel of every build.
     The SASS identity was MEASURED by the builders with nvcc 13.0.88; it is not recomputed here. This test computes
     the v4 tree's own CUDA, C++ and load_inline inputs itself (items 1-5).
REBASE-297 additions:
  7. item 5 runs against BOTH box copies that can carry these expectations: this packet's CPU-test copies (box/m0e_score.py,
     box/m0e_probe.py, whose family mapping is named _build_of) and v16's reviewed harness (serving/m0e_20261109_v16/box/,
     each file first matched against v16's MD5SUMS_m0e), from which the next box job's packet derives;
  8. the rebase builder's record evidence/compiled_input_v4_vs_rebase.json, with the md5 this packet's MD5SUMS lists: the
     rebased tree's compiled input equals v4's ("equal" true; CUDA and C++ sha256 equal to the pins and to this tree's).
Writes --out (default tests/out/device_code_proof.json) and exits 1 on any difference.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.utils.cpp_extension  # noqa: F401  (patched below: no compiler runs)

HERE = Path(__file__).resolve().parent
M0E = HERE.parent
REPO = HERE.parents[2]
CUDA_SHA256 = "b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9"
SHA1_TAG = "738f2613"
FAMILIES = {  # BOXJOB_HANDOFF.md section 1: (prmt, sc6) -> (define tuple, extension name)
    "LUT": ((False, False), (), "sgl_muse_wgs_moe_738f2613_main_sm90a"),
    "PRMT": ((True, False), ("-DWGS_PRMT_SCALES=1",), "sgl_muse_wgs_moe_738f2613_wgs_prmt_scales1_sm90a"),
    "SC6": ((True, True), ("-DWGS_PRMT_SCALES=1", "-DWGS_SC6_SCALES=1"),
            "sgl_muse_wgs_moe_738f2613_wgs_prmt_scales1_wgs_sc6_scales1_sm90a"),
}
RESHAPE = REPO / "serving/m0e_reshape_20261109_v4"
HARNESS = REPO / "serving/m0e_20261109_v16"  # REBASE-297: the reviewed one-build box harness (item 7)
REBASE_CI = "evidence/compiled_input_v4_vs_rebase.json"  # REBASE-297: this packet's v4 -> rebase record (item 8)
# Kept for tests/fixtures_cpu.py, which loads frozen M0d as a reference (its license and notice lines, its helpers)
M0D_PATCH = REPO / "serving/release_m0d_20261104/patch.diff"
M0D_PATCH_MD5 = "d3dc7926f67935872d8a0234ffd25c6b"
NEW_FILE = "python/sglang/srt/layers/moe/muse_spark_fast_moe.py"


def m0d_module_text(patch: str) -> str:
    """The new file of the frozen M0d patch, from its unified diff (as v2-v12's prove_device_code.py)."""
    start = patch.index(f"+++ b/{NEW_FILE}\n")
    body = patch[start:].split("\n")[2:]
    out = []
    for line in body:
        if line.startswith("diff --git"):
            break
        if line.startswith("+"):
            out.append(line[1:])
    return "\n".join(out) + "\n"
SASS = ((REPO / "serving/m0e_reshape_20261109_v3", "evidence/sass/cmp_v3_vs_v2.json"),
        (REPO / "serving/m0e_reshape_20261109_v2", "evidence/sass/cmp_v2_vs_original.json"))


def load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def md5sums(path: Path) -> dict:
    """REBASE-297: an MD5SUMS file as {relative path: md5} (leading ./ dropped)."""
    return {f.removeprefix("./"): h for h, f in (ln.split("  ", 1) for ln in path.read_text().splitlines() if "  " in ln)}


def probe_function(path: Path, names: tuple):
    """REBASE-297: the probe's family mapping, executed from its own source (as v16: without importing the probe's pins)."""
    text = path.read_text()
    for name in names:
        key = f"def {name}("
        if key in text:
            i = text.index(key)
            ns = {}
            exec(compile(text[i:text.index("# ----", i)], f"{path.name}.{name}", "exec"), ns)
            return ns[name]
    raise KeyError(f"{path}: none of {names}")


class _FakeExt:
    def __init__(self, name):
        self.__name__ = name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--out", default=str(HERE / "out/device_code_proof.json"))
    a = ap.parse_args()
    pkg = Path(a.tree) / "python/sglang/srt/layers/moe/muse_spark_wgs"
    torch.cuda.get_device_capability = lambda *args: (9, 0)
    build = load_by_path("v13_tree_build", pkg / "build.py")
    cuda, cpp = build.cuda_source(), build.cpp_source()
    rec = {"cuda_sha256": hashlib.sha256(cuda.encode()).hexdigest(), "cpp_sha256": hashlib.sha256(cpp.encode()).hexdigest(),
           "cuda_sha1_tag": hashlib.sha1(cuda.encode()).hexdigest()[:8], "cuda_bytes": len(cuda.encode()),
           "cuda_lines": len(cuda.splitlines()), "checks": {}, "builds": {}}
    c = rec["checks"]
    c["cuda_sha256_pinned"] = rec["cuda_sha256"] == CUDA_SHA256
    c["sha1_tag_pinned"] = rec["cuda_sha1_tag"] == SHA1_TAG
    c["functions_one_entry_point"] = list(build._FUNCTIONS) == ["wgs_moe_forward"]
    sys.path.insert(0, str(M0E / "box"))
    score = load_by_path("v13_m0e_score", M0E / "box/m0e_score.py")
    c["scorer_cuda_pins"] = score.CUDA_SHA256 == CUDA_SHA256 and score.CUDA_SHA1_TAG == SHA1_TAG
    # REBASE-297: this packet's probe copy names the mapping _build_of; v16's harness names it build_of
    ns = {"build_of": probe_function(M0E / "box/m0e_probe.py", ("build_of", "_build_of"))}
    sums16 = md5sums(HARNESS / "MD5SUMS_m0e")
    rec["harness_files"] = {rel: {"md5": hashlib.md5((HARNESS / rel).read_bytes()).hexdigest(), "listed": sums16.get(rel)}
                            for rel in ("box/m0e_score.py", "box/m0e_probe.py", "box/strict_schema.py")}
    c["harness_files_listed"] = all(v["md5"] == v["listed"] for v in rec["harness_files"].values())
    score16 = load_by_path("v16_harness_m0e_score", HARNESS / "box/m0e_score.py")
    c["harness_scorer_cuda_pins"] = score16.CUDA_SHA256 == CUDA_SHA256 and score16.CUDA_SHA1_TAG == SHA1_TAG
    build_of16 = probe_function(HARNESS / "box/m0e_probe.py", ("build_of",))
    for fam, ((prmt, sc6), want_defines, want_name) in FAMILIES.items():
        defines = build.kernel_defines(prmt=prmt, sc6=sc6)
        seen = {}

        def fake_load_inline(**kw):
            seen.update(kw)
            return _FakeExt(kw["name"])

        torch.utils.cpp_extension.load_inline = fake_load_inline
        build._EXTS.clear()
        try:
            ext = build._ext(defines)
        except Exception as exc:  # noqa: BLE001  (another tree's build API: recorded, never IDENTICAL)
            rec["builds"][fam] = {"defines": repr(defines)[:200], "error": f"{type(exc).__name__}: {exc}"[:300], "build_ok": False}
            continue
        entry = {
            "defines": list(defines),
            "defines_pinned": tuple(defines) == want_defines,
            "one_build": isinstance(defines, tuple) and all(isinstance(d, str) for d in defines),
            "name": seen.get("name"),
            "name_pinned": seen.get("name") == want_name and ext.__name__ == want_name,
            "functions": seen.get("functions"),
            "functions_pinned": seen.get("functions") == ["wgs_moe_forward"],
            "cflags": seen.get("extra_cuda_cflags"),
            "cflags_pinned": seen.get("extra_cuda_cflags") == ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", *want_defines],
            "cuda_text_pinned": hashlib.sha256(str(seen.get("cuda_sources")).encode()).hexdigest() == CUDA_SHA256,
            "cpp_text_is_tree_cpp": seen.get("cpp_sources") == cpp,
            "verbose_false": seen.get("verbose") is False,
            "scorer_expected_builds": [list(x) for x in score.expected_builds(fam)] == [list(want_defines)],
            "scorer_expected_name": score.expected_name(list(want_defines)) == want_name,
            "probe_build_of": ns["build_of"](defines) == fam,
            "harness_scorer_expected_builds": [list(x) for x in score16.expected_builds(fam)] == [list(want_defines)],  # REBASE-297
            "harness_scorer_expected_name": score16.expected_name(list(want_defines)) == want_name,  # REBASE-297
            "harness_probe_build_of": build_of16(defines) == fam,  # REBASE-297
        }
        rec["builds"][fam] = entry
    c["every_family_pinned"] = len(rec["builds"]) == 3 and all(v for e in rec["builds"].values() for k, v in e.items()
                                                                if k not in ("defines", "name", "functions", "cflags", "error"))
    c["child_source_names"] = "wgs_build_child" in build._CHILD_SRC and "WGS_BUILT " in build._CHILD_SRC \
        and "msfm" not in build._CHILD_SRC.lower()
    rec["sass_evidence"] = {}
    for pkt, rel in SASS:
        sums = {f.removeprefix("./"): h for h, f in (ln.split("  ", 1) for ln in (pkt / "MD5SUMS").read_text().splitlines() if "  " in ln)}
        b = (pkt / rel).read_bytes()
        d = json.loads(b)
        results = [k["result"] for bld in d["builds"] for k in bld["kernels"]]
        rec["sass_evidence"][f"{pkt.name}/{rel}"] = {"md5": hashlib.md5(b).hexdigest(), "md5_listed": sums.get(rel) == hashlib.md5(b).hexdigest(),
                                     "builds": [bld["label"] for bld in d["builds"]], "kernels": len(results),
                                     "all_identical": bool(results) and all(r == "IDENTICAL" for r in results)}
    c["sass_evidence_identical"] = all(v["md5_listed"] and v["all_identical"] and sorted(v["builds"]) == ["lut_main", "prmt_main", "sc6_main"]
                                       for v in rec["sass_evidence"].values())
    ci_rel = "evidence/compiled_input_v3_vs_v4.json"   # v4: the compiled input of v4 equals v3's (the builder's record)
    sums4 = {f.removeprefix("./"): h for h, f in (ln.split("  ", 1) for ln in (RESHAPE / "MD5SUMS").read_text().splitlines() if "  " in ln)}
    ci_b = (RESHAPE / ci_rel).read_bytes()
    ci = json.loads(ci_b)
    rec["compiled_input_v3_vs_v4"] = {"md5": hashlib.md5(ci_b).hexdigest(), "md5_listed": sums4.get(ci_rel) == hashlib.md5(ci_b).hexdigest(),
                                      "equal": ci.get("equal"), "cuda_sha256_a": ci["a"]["cuda_sha256"], "cuda_sha256_b": ci["b"]["cuda_sha256"]}
    c["compiled_input_v4_equals_v3"] = (rec["compiled_input_v3_vs_v4"]["md5_listed"] and ci.get("equal") is True
                                        and ci["a"]["cuda_sha256"] == ci["b"]["cuda_sha256"] == CUDA_SHA256 == rec["cuda_sha256"]
                                        and ci["b"]["cpp_sha256"] == rec["cpp_sha256"])
    # REBASE-297 (item 8): the rebased tree's compiled input equals v4's (the rebase builder's record, md5-listed here)
    sums_r = md5sums(M0E / "MD5SUMS")
    cr_b = (M0E / REBASE_CI).read_bytes()
    cr = json.loads(cr_b)
    rec["compiled_input_v4_vs_rebase"] = {"md5": hashlib.md5(cr_b).hexdigest(), "md5_listed": sums_r.get(REBASE_CI) == hashlib.md5(cr_b).hexdigest(),
                                          "equal": cr.get("equal"), "cuda_sha256_a": cr["a"]["cuda_sha256"], "cuda_sha256_b": cr["b"]["cuda_sha256"]}
    c["compiled_input_rebase_equals_v4"] = (rec["compiled_input_v4_vs_rebase"]["md5_listed"] and cr.get("equal") is True
                                            and cr["a"]["cuda_sha256"] == cr["b"]["cuda_sha256"] == CUDA_SHA256 == rec["cuda_sha256"]
                                            and cr["a"]["cpp_sha256"] == cr["b"]["cpp_sha256"] == rec["cpp_sha256"])
    ok = all(c.values())
    rec["verdict"] = "IDENTICAL" if ok else "DIFFERENT"
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"verdict": rec["verdict"], "checks": c, "cuda_sha256": rec["cuda_sha256"],
                      "builds": {f: e.get("name", e.get("error")) for f, e in rec["builds"].items()}}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
