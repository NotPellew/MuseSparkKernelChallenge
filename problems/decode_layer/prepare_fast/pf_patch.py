#!/usr/bin/env python3
"""prepare_fast delta generator (items 1 and 3), deterministic, text-anchored, no GPU imports.

  python3 pf_patch.py --base <candidate.py> --items 1|3|13 --mode diag-delta [--workers N]
  python3 pf_patch.py --base <candidate.py> --items 13 --mode emit-candidate --out <new name>   (gated)

Items (see dev/kb/prepare_fast_2026-10-31.md):
  1  one scheduling batch for every independent load_inline build (scheduler block + consumer joins)
  3  no SGLang crash-flag / env-override probe and no eager Marlin bank on the healthy one-layout path

Modes:
  diag-delta       writes ONLY out/<stem>.pf<items>.delta.diff and out/<stem>.pf<items>.manifest.json. No candidate file.
  emit-candidate   refuses unless the base md5 is listed in APPROVED_BASES.json with its approval record; refuses the
                   known NEEDS_FIX snapshots; never overwrites; the output name must be new.
Every edit is an exact-text anchor inside one named top-level definition. A base whose text differs at an anchor is
reported as an AnchorMismatch (a blocker), never patched approximately.
"""
import argparse
import difflib
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pf_extract import Src, md5  # noqa: E402

PF_WORKERS_DEFAULT = 5
NEEDS_FIX_SNAPSHOTS = {   # reviewed NEEDS_FIX (dev/research/stack10rnx2_review_kimi_2026-10-31.md): never emitted as a candidate
    "6e47bc19e6871d9d35e0a66f95344e15": "cand_stack10rnx2.py",
    "ae0e81fbe59dafdd818c769df12174a2": "cand_stack10rnx2w.py",
}


class AnchorMismatch(Exception):
    pass


# ------------------------------------------------------------------------------------------------ edit primitives
class Edit:
    """All edits work on the current text and re-parse it, so spans are always fresh."""

    def __init__(self, text):
        self.text = text
        self.log = []

    def _src(self):
        return Src(self.text)

    def replace(self, scope, old, new, label, count=1):
        s = self._src()
        a, b = s.span(s.top(scope))
        body = "".join(s.lines[a - 1:b])
        n = body.count(old)
        if n != count:
            raise AnchorMismatch(f"[{label}] anchor occurs {n}x (expected {count}) in {scope}: {old[:100]!r}")
        body2 = body.replace(old, new)
        self.text = "".join(s.lines[:a - 1]) + body2 + "".join(s.lines[b:])
        self.log.append({"op": "replace", "label": label, "scope": scope, "old_md5": md5(old), "new_md5": md5(new)})

    def replace_line_prefix(self, scope, prefix, new_lines, label, where):
        """Insert new_lines before/after the single line in `scope` that starts with prefix."""
        s = self._src()
        a, b = s.span(s.top(scope))
        hits = [i for i in range(a - 1, b) if s.lines[i].startswith(prefix)]
        if len(hits) != 1:
            raise AnchorMismatch(f"[{label}] line prefix {prefix!r} occurs {len(hits)}x in {scope}")
        i = hits[0] + (0 if where == "before" else 1)
        lines = s.lines[:i] + [new_lines] + s.lines[i:]
        self.text = "".join(lines)
        self.log.append({"op": f"insert_{where}_line", "label": label, "scope": scope, "new_md5": md5(new_lines)})

    def insert_before(self, name, text, label):
        s = self._src()
        a, _ = s.span(s.top(name))
        self.text = "".join(s.lines[:a - 1]) + text + "".join(s.lines[a - 1:])
        self.log.append({"op": "insert_before", "label": label, "anchor": name, "new_md5": md5(text)})

    def insert_after(self, name, text, label):
        s = self._src()
        _, b = s.span(s.top(name))
        self.text = "".join(s.lines[:b]) + text + "".join(s.lines[b:])
        self.log.append({"op": "insert_after", "label": label, "anchor": name, "new_md5": md5(text)})

    def delete(self, name, label):
        s = self._src()
        a, b = s.span(s.top(name))
        j = b
        while j < len(s.lines) and s.lines[j].strip() == "":
            j += 1
        self.text = "".join(s.lines[:a - 1]) + "".join(s.lines[j:])
        self.log.append({"op": "delete", "label": label, "name": name})


# ------------------------------------------------------------------------------------------------ block rendering
def rl_literal(src):
    """The config list prepare_v10_tune passes to tt_v10_tune_build_rl, copied from the base's own call."""
    import ast
    node = src.top("prepare_v10_tune")
    calls = [c for c in ast.walk(node) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
             and c.func.id == "tt_v10_tune_build_rl"]
    if len(calls) != 1 or len(calls[0].args) != 1:
        raise AnchorMismatch("prepare_v10_tune: expected exactly one tt_v10_tune_build_rl(<configs>) call")
    return ast.get_source_segment(src.text, calls[0].args[0])


def render_block(src, workers=PF_WORKERS_DEFAULT, items=(1,)):
    with open(os.path.join(HERE, "pf_sched_block.py"), encoding="utf-8") as f:
        t = f.read()
    t = t.replace("@@PF_WORKERS@@", str(int(workers))).replace("@@RL_CONFIGS@@", rl_literal(src))
    t = t.replace("@@PF_ITEMS@@", repr(list(items)))
    if "@@" in t:
        raise AssertionError("unrendered placeholder in the scheduler block")
    return t.rstrip("\n") + "\n\n\n"


# ------------------------------------------------------------------------------------------------ item 1
GLD_BUILD_HEAD = '''@_pf_once
def _gld_lt_build():
    """prepare_fast item 1: the gld cuBLASLt extension's build, statement for statement what _gld_lt_prepare ran
    inline (name, source transform, flags unchanged), so the scheduler can start it with the other builds."""
'''


def gld_split(src):
    """(inline_text, dedented_text): the statements of _gld_lt_prepare's try-body from `src = tt_lt__LT_CPP` through the
    load_inline call, taken from the base's own AST."""
    import ast
    fn = src.top("_gld_lt_prepare")
    tries = [n for n in fn.body if isinstance(n, ast.Try)]
    if len(tries) != 1:
        raise AnchorMismatch("_gld_lt_prepare: expected one try block")
    body = tries[0].body
    first = body[0]
    if not (isinstance(first, ast.Assign) and src.seg(first).strip() == "src = tt_lt__LT_CPP"):
        raise AnchorMismatch("_gld_lt_prepare: first try statement is not `src = tt_lt__LT_CPP`")
    last = None
    for n in body:
        if (isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
                and n.value.func.id == "load_inline" and [t.id for t in n.targets] == ["ext"]):
            last = n
            break
    if last is None:
        raise AnchorMismatch("_gld_lt_prepare: no `ext = load_inline(...)` statement")
    idx = body.index(last)
    for n in body[1:idx]:
        if not (isinstance(n, ast.Assign) and [t.id for t in n.targets] == ["src"]):
            raise AnchorMismatch("_gld_lt_prepare: unexpected statement between src and load_inline")
    a = first.lineno
    b = last.end_lineno
    inline = "".join(src.lines[a - 1:b])
    ded = "".join((ln[4:] if ln.startswith("    ") else ln) for ln in src.lines[a - 1:b])
    ded = ded.replace("    ext = load_inline(", "    return load_inline(", 1)
    return inline, ded


def apply_item1(ed, src0, workers, items):
    block = render_block(src0, workers, items)
    inline, ded = gld_split(src0)
    ed.insert_before("prepare", block, "item1: scheduler block")
    ed.replace("_att7", '        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}" + ("a" if major == 9 else "")\n',
               '        _pf_set_arch_env(major, minor)   # prepare_fast item 1: the scheduler sets the arch list once, before any worker\n',
               "item1: _att7 arch env hoist")
    ed.replace("prepare", "def prepare(weights):\n", "def _prepare_body(weights):\n", "item1: rename body")
    # (the renamed function is now the top-level `_prepare_body`)
    ed.replace("_prepare_body",
               "    def _build(fn):\n        try:\n            fn()\n        except Exception as ex:  # noqa: BLE001\n"
               "            errs.append(ex)\n            np_failed.add(fn.__name__)\n\n",
               "", "item1: drop thread-per-build helper")
    ed.replace("_prepare_body",
               "    ths = [threading.Thread(target=_build, args=(f,)) for f in _np_bfns]  # ~85 s of nvcc, in parallel\n"
               "    for th in ths:\n        th.start()\n"
               "    for th in ths:   # NotPellew h1b B3: a late or failed build disables its component instead of failing prepare\n"
               "        th.join(timeout=max(0.0, _np_left(NP_BUILD_S)))\n"
               "    late = {f.__name__ for th, f in zip(ths, _np_bfns) if th.is_alive()}\n"
               "    np_off = late | np_failed\n",
               "    # prepare_fast item 1: ONE batch for every load_inline build (the old batch was joined first and bfp / Lt /\n"
               "    # gld / qbig / olayer / rl then compiled one after another). A late or failed first-batch build still\n"
               "    # disables its component (NotPellew h1b B3); close() below joins every worker before prepare returns.\n"
               "    _pf_sched = _pf_make_sched(weights, dev, _np_bfns)\n"
               "    _pf_sched.start()\n"
               "    _pf_late, _pf_failed = _pf_sched.join_group([f.__name__ for f in _np_bfns], deadline=_np_t0 + NP_BUILD_S)\n"
               "    for _pf_n, _pf_ex in _pf_failed.items():\n"
               "        errs.append(_pf_ex)\n"
               "        np_failed.add(_pf_n)\n"
               "    late = set(_pf_late)\n"
               "    np_off = late | np_failed\n", "item1: one batch")
    ed.replace("_prepare_body",
               "    if pb.admit(\"bfp\", legacy_left=_np_left(NP_BFP_S)):   # stack10r2 P2\n        _bfp_prepare(weights, st)\n",
               "    if pb.admit(\"bfp\", legacy_left=_np_left(NP_BFP_S)):   # stack10r2 P2\n        _pf_bfp_gate(_pf_sched, weights, st)   # prepare_fast item 1: behind the scheduled build\n"
               "    else:\n        _pf_sched.cancel([\"bfp\"])\n", "item1: bfp consumer")
    ed.replace("_prepare_body",
               "        st[\"v18\"], st[\"v18_ok\"] = None, set()\n",
               "        st[\"v18\"], st[\"v18_ok\"] = None, set()\n        _pf_sched.cancel([\"lt\", \"qbig\", \"olayer\", \"rl\"])\n",
               "item1: v18 not admitted")
    ed.replace("_prepare_body",
               "    else:\n        st[\"gld_lt\"] = {}\n",
               "    else:\n        st[\"gld_lt\"] = {}\n        _pf_sched.cancel([\"gld\"])\n", "item1: gld not admitted")
    ed.replace_line_prefix("_prepare_body", "    _prep_receipt(st, pb, ",
                           "    _pf_sched.close()   # prepare_fast item 1: every build worker is joined here; the arch env is restored\n",
                           "item1: close before receipt", "before")
    ed.replace_line_prefix("_prepare_body", "    _prep_receipt(st, pb, ",
                           "    _pf_emit_receipt(st, _pf_sched)\n", "item1: pf receipt", "after")
    ed.insert_after("_prepare_body",
                    "\n\ndef prepare(weights):\n    try:\n        return _prepare_body(weights)\n"
                    "    finally:\n        _pf_abort_active()   # prepare_fast item 1: no compiler thread outlives prepare, error paths included\n",
                    "item1: prepare wrapper")
    ed.replace("_np2_v18_prepare",
               "        ns = _np2_v18_load()\n",
               "        ns = _np2_v18_load()\n        _pf_wait(\"lt\")   # prepare_fast item 1: the scheduled muse_cublaslt build (a failure = v18 failed, as before)\n",
               "item1: v18 waits lt")
    ed.replace("_gld_lt_prepare", inline.replace("        src = tt_lt__LT_CPP", "        src = tt_lt__LT_CPP", 1),
               "        ext = _gld_lt_build()   # prepare_fast item 1: the same build, scheduled with the others\n",
               "item1: gld consumer")
    ed.insert_before("_gld_lt_prepare", GLD_BUILD_HEAD + ded + "\n\n", "item1: _gld_lt_build")
    for fn_name in ("build_olayer", "tt_v14_qkv_build_qkv", "tt_v10_tune_build_rl"):
        ed.insert_before(fn_name, "@_pf_once\n", f"item1: once-wrap {fn_name}")


# ------------------------------------------------------------------------------------------------ item 3
ITEM3_PROBE_OLD = (
    "    st[\"sgl_jit\"] = _sgl_jit_probe()   # stack10r2 P1: before anything could load SGLang's JIT\n"
    "    print(f\"[prep2] t={pb.elapsed():.1f}s SGLang JIT cache probe: {st['sgl_jit']['state']} \"\n"
    "          f\"{st['sgl_jit']['detail']} ({st['sgl_jit']['s']}s)\", flush=True)\n")
ITEM3_PROBE_NEW = (
    "    st[\"sgl_jit\"] = {\"state\": \"not_probed\", \"s\": 0.0, \"detail\": {\"policy\": \"prepare_fast item 3: the healthy path \"\n"
    "                      \"loads no SGLang JIT (no crash-flag probe, no eager Marlin bank)\"}}\n"
    "    print(\"[prep2] SGLang JIT probe removed (prepare_fast item 3): no SGLang JIT unless a genuine fallback needs the bank\", flush=True)\n")
ITEM3_BANK_OLD = (
    "    elif st[\"sgl_jit\"][\"state\"] == \"warm\" and pb.admit(\"bank\", legacy_left=_np_left(NP_BANK_S)):\n"
    "        _np_bank()\n"
    "    elif st[\"sgl_jit\"][\"state\"] != \"warm\":\n"
    "        print(f\"[prep2] Marlin bank not built eagerly: SGLang JIT cache {st['sgl_jit']['state']} (no optional \"\n"
    "              f\"SGLang JIT; the moe check uses the torch reference)\", flush=True)\n")


def apply_item3(ed, src0):
    scope = "_prepare_body" if ed._src().tops("_prepare_body") else "prepare"
    ed.replace(scope, ITEM3_PROBE_OLD, ITEM3_PROBE_NEW, "item3: probe call")
    ed.replace(scope, ITEM3_BANK_OLD, "", "item3: eager warm bank")
    for name in ("_sgl_jit_probe", "SGL_JIT_PROBES", "SGL_CRASH_FLAG"):
        ed.delete(name, f"item3: delete {name}")


# ------------------------------------------------------------------------------------------------ verification
def index_by_name(src):
    """{key: digest} with key = first name (or <Kind>#n) and repeats numbered."""
    return {k: (names, kind, dg) for k, names, kind, dg in src.top_index()}


def expected_sets(src0, items, block_text):
    """changed / added / removed top-level keys that the requested items may produce."""
    changed, added, removed = set(), set(), set()
    if 1 in items:
        changed |= {"prepare#1", "_att7#1", "_np2_v18_prepare#1", "_gld_lt_prepare#1", "build_olayer#1",
                    "tt_v14_qkv_build_qkv#1", "tt_v10_tune_build_rl#1"}
        added |= {"_prepare_body#1", "_gld_lt_build#1"}
        bsrc = Src(block_text)
        for k, names, kind, dg in bsrc.top_index():
            added.add(k)
    if 3 in items:
        if 1 not in items:
            changed |= {"prepare#1"}
        else:
            changed |= {"_prepare_body#1"}
        removed |= {"_sgl_jit_probe#1", "SGL_JIT_PROBES#1", "SGL_CRASH_FLAG#1"}
    return changed, added, removed


def verify(src0, text1, items, block_text):
    s1 = Src(text1)
    i0, i1 = index_by_name(src0), index_by_name(s1)
    changed = {k for k in i0 if k in i1 and i0[k][2] != i1[k][2]}
    added = {k for k in i1 if k not in i0}
    removed = {k for k in i0 if k not in i1}
    exp_changed, exp_added, exp_removed = expected_sets(src0, items, block_text)
    problems = []
    if not changed <= exp_changed:
        problems.append(f"unexpected changed nodes: {sorted(changed - exp_changed)}")
    if not removed <= exp_removed:
        problems.append(f"unexpected removed nodes: {sorted(removed - exp_removed)}")
    # block rows are matched by name (their numbering follows the file): compare on names only
    exp_added_names = {k.split("#")[0] for k in exp_added}
    bad_added = {k for k in added if k.split("#")[0] not in exp_added_names}
    if bad_added:
        problems.append(f"unexpected added nodes: {sorted(bad_added)}")
    untouched = [k for k in i0 if k in i1 and i0[k][2] == i1[k][2]]
    keep = ["kernel_fn", "tt_lt__lt_build", "tt_lt__LT_CPP", "tt_lt__LT_H200_FIXED", "tt_lt__LT_H200_VERSION", "_moe_get",
            "_ma_ext", "bfp__get_ext", "_np_moe_check", "_np_moe_ref", "_np_deq_bf16", "_np_moe_sweep", "NP_MOE_TOL",
            "_PrepBudget", "_prep_receipt", "_marlin_bank", "_marlin_experts", "_np_rr_check", "_np_o1_check"]
    must_equal = {}
    for k in keep:
        key = f"{k}#1"
        if key in i0:
            must_equal[k] = bool(key in i1 and i0[key][2] == i1[key][2])
            if not must_equal[k]:
                problems.append(f"{k} changed but must be identical")
    return {"changed": sorted(changed), "added": sorted(added), "removed": sorted(removed),
            "untouched_count": len(untouched), "total_before": len(i0), "total_after": len(i1),
            "must_equal": must_equal, "problems": problems}


# ------------------------------------------------------------------------------------------------ driver
def build(base_path, items, workers=PF_WORKERS_DEFAULT):
    src0 = Src.from_path(base_path)
    ed = Edit(src0.text)
    items = sorted(set(items))
    block = render_block(src0, workers, items) if 1 in items else ""
    if 1 in items:
        apply_item1(ed, src0, workers, items)
    if 3 in items:
        apply_item3(ed, src0)
    rep = verify(src0, ed.text, items, block)
    if rep["problems"]:
        raise AssertionError("post-conditions failed: " + "; ".join(rep["problems"]))
    return src0, ed, rep


def tool_closure():
    names = ["pf_extract.py", "pf_sched_block.py", "pf_patch.py"]
    return {n: md5(open(os.path.join(HERE, n), encoding="utf-8").read()) for n in names}


def manifest(base_path, src0, ed, rep, items, workers, mode):
    text1 = ed.text
    return {
        "tool": "prepare_fast/pf_patch.py", "mode": mode, "items": sorted(items), "workers": workers,
        "base_path": os.path.relpath(base_path, HERE), "base_md5": md5(src0.text), "base_lines": len(src0.lines),
        "base_status": ("NEEDS_FIX snapshot (diagnostic only): " + NEEDS_FIX_SNAPSHOTS[md5(src0.text)]
                        if md5(src0.text) in NEEDS_FIX_SNAPSHOTS else "unlisted"),
        "result_md5_in_memory": md5(text1), "result_lines": len(text1.splitlines()),
        "tool_closure_md5": tool_closure(), "edits": ed.log, "ast_report": rep,
        "kernel_fn_ast_identical": rep["must_equal"].get("kernel_fn"),
        "all_other_top_level_nodes_ast_identical": not rep["problems"],
    }


def unified(src0, text1, base_path):
    name = os.path.basename(base_path)
    return "".join(difflib.unified_diff(src0.text.splitlines(keepends=True), text1.splitlines(keepends=True),
                                        fromfile=f"a/{name}", tofile=f"b/{name}.pf", n=3))


def approved(base_md5):
    p = os.path.join(HERE, "APPROVED_BASES.json")
    try:
        return {r["md5"]: r for r in json.load(open(p))["approved"]}.get(base_md5)
    except (OSError, ValueError, KeyError):
        return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--items", required=True, choices=["1", "3", "13"])
    ap.add_argument("--mode", required=True, choices=["diag-delta", "emit-candidate"])
    ap.add_argument("--workers", type=int, default=PF_WORKERS_DEFAULT)
    ap.add_argument("--out", help="emit-candidate: the NEW file name (never overwritten)")
    ap.add_argument("--outdir", default=os.path.join(HERE, "out"))
    a = ap.parse_args(argv)
    items = [int(c) for c in a.items]
    base_md5 = md5(open(a.base, encoding="utf-8").read())
    if a.mode == "emit-candidate":
        rec = approved(base_md5)
        if base_md5 in NEEDS_FIX_SNAPSHOTS:
            sys.exit(f"REFUSED: {base_md5} is the reviewed NEEDS_FIX snapshot {NEEDS_FIX_SNAPSHOTS[base_md5]}; "
                     "no production emission on it")
        if rec is None:
            sys.exit(f"REFUSED: base md5 {base_md5} is not in APPROVED_BASES.json (needs KernelLab's corrected, "
                     "reviewed and sealed successor and Yannic/T3 approval of this hash)")
        if not a.out or os.path.exists(a.out):
            sys.exit("REFUSED: --out must name a new file that does not exist")
    src0, ed, rep = build(a.base, items, a.workers)
    stem = os.path.splitext(os.path.basename(a.base))[0]
    tag = f"pf{a.items}"
    os.makedirs(a.outdir, exist_ok=True)
    man = manifest(a.base, src0, ed, rep, items, a.workers, a.mode)
    dpath = os.path.join(a.outdir, f"{stem}.{tag}.delta.diff")
    mpath = os.path.join(a.outdir, f"{stem}.{tag}.manifest.json")
    with open(dpath, "w", encoding="utf-8") as f:
        f.write(unified(src0, ed.text, a.base))
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"{stem} {tag}: result md5 (in memory) {man['result_md5_in_memory']} diff {dpath}")
    if a.mode == "emit-candidate":
        with open(a.out, "x", encoding="utf-8") as f:
            f.write(ed.text)
        print("emitted", a.out, md5(ed.text))


if __name__ == "__main__":
    main()
