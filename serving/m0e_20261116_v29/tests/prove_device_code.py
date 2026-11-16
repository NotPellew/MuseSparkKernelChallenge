#!/usr/bin/env python3
# v29: the v2f packet's file (serving/m0e_v2f_20261115/tests/prove_device_code.py, md5 b236c4c0b2e74653b36468b5c2b0c042); v29 changes its usage path and reads item 10's record from that packet (V2PKT), not from this one; its ../tests/README.md
# is that packet's.
"""v13/v14: prove that the tree compiles exactly the pinned one-build identities (CPU only; no compiler or GPU is run).
REBASE-297: v16's proof (serving/m0e_20261109_v16/tests/prove_device_code.py, md5 801956ab...), ported to the patch rebased
onto SGLang 297e54fd. Every v16 check and expected value is kept; the additions are marked REBASE-297 below.

  .venv-judge/bin/python -I -B serving/m0e_20261116_v29/tests/prove_device_code.py --tree <v2f tree> --ref-tree <79ee7d9d tree> [--out FILE]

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
V2 additions (serving/m0e_v2_20261111, host-side changes only; marked V2 below):
  9. --ref-tree, a tree of 79ee7d9d (the rebase packet's tests/make_tree.sh; its 14 patched files are checked against that
     packet's md5-listed evidence/tree_m0e.md5): every file the build reads or the launch runs (build.py, packing.py,
     runner.py, the five csrc files) is byte-identical between the two trees, and for every scale family the exact
     load_inline keyword dict of both trees is equal (so the compiled CUDA/C++ input and the extension names are too);
 10. this packet's record evidence/compiled_input_rebase_vs_v2d.json (V2D; tools/prove_compiled_input.py, which adds g++ -E
     token streams), md5-listed in this packet's MD5SUMS: "equal" true, CUDA and C++ sha256 equal to the pins and to
     this tree's;
 11. item 5 also runs against v22's harness (serving/m0e_20261110_v22/box/, each file matched against its MD5SUMS_m0e),
     the packet the next box job derives from. Item 8 now reads the rebase packet's record from the rebase packet.
 12. (V2D) packing.py: every top-level statement except _expert_bytes, _fill_bank and build_banks (the bank allocation,
     DECISION_fable.md 5.1) is AST-identical to the reference tree's, verify_banks included; packing.py is not compiled,
     and the bank bytes are compared with v2c's packer in tests/fixtures_cpu.py (M1b).
 13. (V2E) runner.py, which v2e changes on purpose (DECISION_fable.md 3.1: the regrouped path) and is not compiled: item 9
     no longer requires its bytes. Instead every top-level statement of the reference tree's runner.py except the module
     docstring, shared_state and FastMoe is AST-identical, in order, in this tree (run, the chunk loop, included); the
     statements this tree adds are only the listed v2e names; shared_state differs only by the two launch-buffer keys
     of its dict; FastMoe keeps every reference method but forward unchanged, its new _check_call body is the reference
     forward's body without its final return, and its forward is that call plus the reference forward's return.
     Item 10 reads this packet's evidence/compiled_input_rebase_vs_v2e.json (79ee7d9d -> v2e).
 V2F: item 13 also admits v2f's runner names (decode once: DECISION_fable.md of v2f, 3.1) and FastMoe.__init__'s two
     new keyword arguments prmt / sc6 (default False) with their one assignment; every other reference statement of
     __init__ stays AST-identical. Item 10 reads evidence/compiled_input_rebase_vs_v2f.json. tests/hot_cpu.py's T9
     compares the tree with v2e's.
Writes --out (default tests/out/device_code_proof.json) and exits 1 on any difference.
"""
import argparse
import ast  # V2D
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
REBASE_CI = "evidence/compiled_input_v4_vs_rebase.json"  # REBASE-297: the rebase packet's v4 -> rebase record (item 8)
REBASE = REPO / "serving/m0e_rebase_297e54fd_20261110"  # V2: the 79ee7d9d packet (items 8, 9)
HARNESS22 = REPO / "serving/m0e_20261110_v22"  # V2: the box harness of the last stage 2-3 job (item 11)
V2_CI = "evidence/compiled_input_rebase_vs_v2f.json"  # V2-V2F: this packet's 79ee7d9d -> v2f record (item 10)
V2PKT = REPO / "serving/m0e_v2f_20261115"  # v29: the packet that holds item 10's record and its MD5SUMS
SAME_BYTES = ("build.py", "csrc/wgs_api.h", "csrc/wgs_common.cuh", "csrc/wgs_kernel.cuh",
              "csrc/wgs_launch.cu", "csrc/wgs_pipeline.cuh")  # V2 (item 9); V2D: packing.py is item 12; V2E: runner.py is item 13
# V2E (item 13): runner.py's changed and added top-level names (DECISION_fable.md 3.1)
RUNNER_CHANGED = {"__doc__", "shared_state", "FastMoe"}
RUNNER_ADDED = {"NamedTuple", "finalize", "JOB_TOKENS", "REGROUP_JOBS_PER_EXPERT", "REGROUP_MAX_ROWS", "POST_NORM_EPS",
                "REGROUP_FAILED", "RoutePlan", "regroup_min_tokens", "regroup_rows_cap", "count_routes", "plan_routes",
                "copy_route_rows", "run_regrouped", "_regroup_pass",
                # V2F: decode once
                "Optional", "decode", "gemm", "packing", "DECODE_ONCE_MIN_ROUTES", "DECODE_GROUP", "GEMM_ROWS",
                "DECODE_ONCE_FAILED", "decode_once_experts", "_hot_mask", "mask_experts", "HotPlan", "plan_hot_rows",
                "_decode_once", "_hot_group"}
# V2D (item 12): the bank allocation is v2d's only packing.py change (dev/research/memory_gap_v2c_20261113/DECISION_fable.md
# 5.1): every other top-level statement of packing.py, verify_banks and the packers included, is AST-identical to the
# reference tree's; the bank bytes themselves are compared with v2c's packer in tests/fixtures_cpu.py M1b
PACKING_CHANGED = {"_expert_bytes", "_fill_bank", "build_banks"}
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


def _names(node) -> list:  # V2E: the top-level names a statement binds (the module docstring is "__doc__")
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return [a.asname or a.name for a in node.names]
    if isinstance(node, ast.Assign):
        return [t.id for t in node.targets if isinstance(t, ast.Name)]
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return [node.target.id]
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
        return ["__doc__"]
    return []


def runner_item(new_path: Path, ref_path: Path) -> dict:
    """V2E (item 13): runner.py differs from the reference only by the regrouped path."""
    if not (new_path.is_file() and ref_path.is_file()):
        return {"ok": False, "error": "missing runner.py"}
    new, ref = ast.parse(new_path.read_text()).body, ast.parse(ref_path.read_text()).body
    tag = lambda n: (tuple(_names(n)), ast.dump(n))  # noqa: E731
    kept_ref = [tag(n) for n in ref if not set(_names(n)) & RUNNER_CHANGED]
    kept_new = [tag(n) for n in new if not set(_names(n)) & (RUNNER_CHANGED | RUNNER_ADDED)]
    added = sorted({x for n in new for x in _names(n)} - {x for n in ref for x in _names(n)})
    unnamed_new = [ast.dump(n)[:80] for n in new if not _names(n)]
    ss_new = next((n for n in new if isinstance(n, ast.FunctionDef) and n.name == "shared_state"), None)
    ss_ref = next((n for n in ref if isinstance(n, ast.FunctionDef) and n.name == "shared_state"), None)
    if ss_new is not None:
        for d in ast.walk(ss_new):
            if isinstance(d, ast.Dict):
                keep = [(k, v) for k, v in zip(d.keys, d.values) if not (isinstance(k, ast.Constant) and k.value in ("xbuf", "obuf"))]
                d.keys, d.values = [k for k, _ in keep], [v for _, v in keep]
    fm_new = next((n for n in new if isinstance(n, ast.ClassDef) and n.name == "FastMoe"), None)
    fm_ref = next((n for n in ref if isinstance(n, ast.ClassDef) and n.name == "FastMoe"), None)
    meth = lambda c: {m.name: m for m in c.body if isinstance(m, ast.FunctionDef)} if c else {}  # noqa: E731
    mn, mr = meth(fm_new), meth(fm_ref)
    other_new = [ast.dump(m) for m in fm_new.body if not (isinstance(m, ast.FunctionDef) and m.name in ("forward", "forward_regrouped", "_check_call", "__init__"))] if fm_new else []
    other_ref = [ast.dump(m) for m in fm_ref.body if not (isinstance(m, ast.FunctionDef) and m.name in ("forward", "__init__"))] if fm_ref else []
    # V2F: __init__ = the reference's plus the keyword arguments prmt / sc6 (default False) and their one assignment
    init_new, init_ref = mn.get("__init__"), mr.get("__init__")
    init_ok = False
    if init_new is not None and init_ref is not None:
        new_args = init_new.args
        extra = [a.arg for a in new_args.kwonlyargs if a.arg not in {b.arg for b in init_ref.args.kwonlyargs}]
        kept_args = [ast.dump(a) for a in new_args.kwonlyargs if a.arg in {b.arg for b in init_ref.args.kwonlyargs}]
        added_stmts = [s for s in init_new.body if ast.unparse(s) == "self.prmt, self.sc6 = (prmt, sc6)"]
        rest = [ast.dump(s) for s in init_new.body if s not in added_stmts]
        init_ok = (extra == ["prmt", "sc6"] and kept_args == [ast.dump(a) for a in init_ref.args.kwonlyargs]
                   and [ast.unparse(d) for d in new_args.kw_defaults[-2:]] == ["False", "False"]
                   and len(added_stmts) == 1 and rest == [ast.dump(s) for s in init_ref.body])
    fwd_ref = mr.get("forward")
    checks = {
        "kept_statements_identical_in_order": bool(kept_ref) and kept_new == kept_ref and any(t[0] == ("run",) for t in kept_new),
        "added_names_listed": set(added) <= RUNNER_ADDED and not unnamed_new,
        "shared_state_only_two_keys": ss_new is not None and ss_ref is not None and ast.dump(ss_new) == ast.dump(ss_ref),
        "fastmoe_other_members_identical": bool(other_ref) and other_new == other_ref,
        "check_call_is_forward_body_without_return": "_check_call" in mn and fwd_ref is not None
            and [ast.dump(s) for s in mn["_check_call"].body] == [ast.dump(s) for s in fwd_ref.body[:-1]],
        "forward_is_check_call_plus_return": "forward" in mn and fwd_ref is not None
            and len(mn["forward"].body) == 2 and ast.dump(mn["forward"].body[1]) == ast.dump(fwd_ref.body[-1])
            and ast.unparse(mn["forward"].body[0]).startswith("self._check_call(")
            and ast.dump(mn["forward"].args) == ast.dump(fwd_ref.args),
        "forward_regrouped_present": "forward_regrouped" in mn,
        "init_adds_only_prmt_sc6": init_ok,  # V2F
    }
    return {"ok": all(checks.values()), "checks": checks, "added": added, "kept": len(kept_new)}


class _FakeExt:
    def __init__(self, name):
        self.__name__ = name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--out", default=str(HERE / "out/device_code_proof.json"))
    ap.add_argument("--ref-tree", required=True)  # V2: a tree of 79ee7d9d (item 9)
    a = ap.parse_args()
    pkg = Path(a.tree) / "python/sglang/srt/layers/moe/muse_spark_wgs"
    ref_pkg = Path(a.ref_tree) / "python/sglang/srt/layers/moe/muse_spark_wgs"  # V2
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
    # V2 (item 11): v22's harness, each file matched against v22's MD5SUMS_m0e
    sums22 = md5sums(HARNESS22 / "MD5SUMS_m0e")
    rec["harness22_files"] = {rel: {"md5": hashlib.md5((HARNESS22 / rel).read_bytes()).hexdigest(), "listed": sums22.get(rel)}
                              for rel in ("box/m0e_score.py", "box/m0e_probe.py", "box/strict_schema.py")}
    c["harness22_files_listed"] = all(v["md5"] == v["listed"] for v in rec["harness22_files"].values())
    score22 = load_by_path("v22_harness_m0e_score", HARNESS22 / "box/m0e_score.py")
    c["harness22_scorer_cuda_pins"] = score22.CUDA_SHA256 == CUDA_SHA256 and score22.CUDA_SHA1_TAG == SHA1_TAG
    build_of22 = probe_function(HARNESS22 / "box/m0e_probe.py", ("build_of",))
    # V2 (item 9): the 79ee7d9d tree is what the rebase packet's tree md5s say, and the build/launch files are the same bytes
    sums_rt = {f: h for h, f in (ln.split("  ", 1) for ln in (REBASE / "evidence/tree_m0e.md5").read_text().splitlines() if "  " in ln)}
    rec["ref_tree_md5"] = {"listed_in_rebase_MD5SUMS": md5sums(REBASE / "MD5SUMS").get("evidence/tree_m0e.md5")
                           == hashlib.md5((REBASE / "evidence/tree_m0e.md5").read_bytes()).hexdigest(),
                           "files": len(sums_rt),
                           "all_match": all(hashlib.md5((Path(a.ref_tree) / f).read_bytes()).hexdigest() == h for f, h in sums_rt.items())}
    c["ref_tree_is_79ee7d9d"] = rec["ref_tree_md5"]["listed_in_rebase_MD5SUMS"] and rec["ref_tree_md5"]["files"] == 14 \
        and rec["ref_tree_md5"]["all_match"]
    def md5_or_none(path: Path):  # a missing file (another tree's layout) is a difference, never an exception
        return hashlib.md5(path.read_bytes()).hexdigest() if path.is_file() else None

    rec["same_bytes"] = {f: md5_or_none(pkg / f) is not None and md5_or_none(pkg / f) == md5_or_none(ref_pkg / f)
                         for f in SAME_BYTES}
    c["build_and_launch_files_byte_identical_to_79ee7d9d"] = all(rec["same_bytes"].values()) and len(rec["same_bytes"]) == 6  # V2E: 6
    rec["runner"] = runner_item(pkg / "runner.py", ref_pkg / "runner.py")  # V2E (item 13)
    c["runner_unchanged_but_the_regrouped_path"] = rec["runner"]["ok"]
    # V2D (item 12): packing.py differs only in the bank allocation
    def statements(path: Path) -> list:  # (name or None, ast dump) of every top-level statement, in order
        body = ast.parse(path.read_text()).body if path.is_file() else []
        return [(getattr(n, "name", None), ast.dump(n)) for n in body]

    pk_new, pk_ref = statements(pkg / "packing.py"), statements(ref_pkg / "packing.py")
    kept_new = [s for s in pk_new if s[0] not in PACKING_CHANGED]
    kept_ref = [s for s in pk_ref if s[0] not in PACKING_CHANGED]
    changed_new = {n: d for n, d in pk_new if n in PACKING_CHANGED}
    changed_ref = {n: d for n, d in pk_ref if n in PACKING_CHANGED}
    rec["packing_changed"] = sorted(n for n in set(changed_new) | set(changed_ref) if changed_new.get(n) != changed_ref.get(n))
    rec["packing_kept_statements"] = len(kept_new)
    c["packing_unchanged_but_the_bank_allocation"] = (bool(kept_ref) and kept_new == kept_ref
                                                      and any(n == "verify_banks" for n, _ in kept_new))
    ref_build = load_by_path("v2_ref_tree_build", ref_pkg / "build.py")
    ref_kw = {}
    for fam, ((prmt, sc6), _, _) in FAMILIES.items():
        seen_ref = {}

        def ref_load_inline(**kw):
            seen_ref.update(kw)
            return _FakeExt(kw["name"])

        torch.utils.cpp_extension.load_inline = ref_load_inline
        ref_build._EXTS.clear()
        ref_build._ext(ref_build.kernel_defines(prmt=prmt, sc6=sc6))
        ref_kw[fam] = dict(seen_ref)
    rec["ref_cuda_sha256"] = hashlib.sha256(ref_build.cuda_source().encode()).hexdigest()
    rec["ref_cpp_sha256"] = hashlib.sha256(ref_build.cpp_source().encode()).hexdigest()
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
            "harness22_scorer_expected_builds": [list(x) for x in score22.expected_builds(fam)] == [list(want_defines)],  # V2
            "harness22_scorer_expected_name": score22.expected_name(list(want_defines)) == want_name,  # V2
            "harness22_probe_build_of": build_of22(defines) == fam,  # V2
            "load_inline_kwargs_equal_79ee7d9d": seen == ref_kw[fam] and bool(seen),  # V2 (item 9)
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
    sums_r = md5sums(REBASE / "MD5SUMS")  # V2: the record lives in the rebase packet
    cr_b = (REBASE / REBASE_CI).read_bytes()
    cr = json.loads(cr_b)
    rec["compiled_input_v4_vs_rebase"] = {"md5": hashlib.md5(cr_b).hexdigest(), "md5_listed": sums_r.get(REBASE_CI) == hashlib.md5(cr_b).hexdigest(),
                                          "equal": cr.get("equal"), "cuda_sha256_a": cr["a"]["cuda_sha256"], "cuda_sha256_b": cr["b"]["cuda_sha256"]}
    c["compiled_input_rebase_equals_v4"] = (rec["compiled_input_v4_vs_rebase"]["md5_listed"] and cr.get("equal") is True
                                            and cr["a"]["cuda_sha256"] == cr["b"]["cuda_sha256"] == CUDA_SHA256 == rec["cuda_sha256"]
                                            and cr["a"]["cpp_sha256"] == cr["b"]["cpp_sha256"] == rec["cpp_sha256"])
    # V2 (item 9): the reference tree's own compiled input equals the pins and this tree's
    c["ref_tree_compiled_input_equal"] = rec["ref_cuda_sha256"] == rec["cuda_sha256"] == CUDA_SHA256 \
        and rec["ref_cpp_sha256"] == rec["cpp_sha256"]
    # V2 (item 10): this packet's 79ee7d9d -> v2 record (g++ -E token streams included), md5-listed here
    sums_v2 = md5sums(V2PKT / "MD5SUMS")
    cv_b = (V2PKT / V2_CI).read_bytes()
    cv = json.loads(cv_b)
    rec["compiled_input_rebase_vs_v2"] = {"md5": hashlib.md5(cv_b).hexdigest(), "md5_listed": sums_v2.get(V2_CI) == hashlib.md5(cv_b).hexdigest(),
                                          "equal": cv.get("equal"), "cuda_sha256_a": cv["a"]["cuda_sha256"], "cuda_sha256_b": cv["b"]["cuda_sha256"]}
    c["compiled_input_v2_equals_rebase"] = (rec["compiled_input_rebase_vs_v2"]["md5_listed"] and cv.get("equal") is True
                                            and cv["a"]["cuda_sha256"] == cv["b"]["cuda_sha256"] == CUDA_SHA256 == rec["cuda_sha256"]
                                            and cv["a"]["cpp_sha256"] == cv["b"]["cpp_sha256"] == rec["cpp_sha256"])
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
