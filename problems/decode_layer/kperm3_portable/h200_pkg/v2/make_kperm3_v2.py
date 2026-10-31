#!/usr/bin/env python3
"""KPERM3 generator v2 = the pinned v1 edit set (make_kperm3.py: same anchors, same replacement text, byte-identical output on
every delivered base) with the STRICTER guards of review finding F8 and the candidate policy of F1:

  * a base FAMILY is declared (--family decode|standalone) and checked against the AST: decode = `_ma_prepare` present;
    standalone = `prepare` present and `_ma_prepare` absent (c1b).  Optional edits are family-bound: the state marker is
    REQUIRED exactly once in the decode family and REQUIRED absent (zero) in the standalone family; a duplicate anchor is an error
    everywhere; there is no silent "skipped".
  * every Python edit is bound to its expected AST node: helpers at the exact start of `def _wgs_copy`; code/scale edits inside
    `_wgs_copy`; w13 call sites are genuine `ast.Call` nodes of `_wgs_copy(weights["w13"]..., rowsA)` inside the family's
    prepare function (1 or 2 of them); the extension-name edit is a real f-string (`ast.JoinedStr`) inside `_ma_ext` / `_ext`;
    the marker is a real statement of `_ma_prepare`.
  * every CUDA edit is bound to its expected C++ function by brace matching: gather edits inside `wgs_gather`, scale edits inside
    the `wgs_seg` stage code, all inside the unique CUDA string constant.
  * `--role candidate` requires the root-approved policy (ALLOWED_BASES.json-format file whose md5 equals --contract-policy-md5)
    to list the base md5 with a valid qualification receipt (k3lib.validate_qualification); `--role fixture` outputs must be named
    FIXTURE_* and their manifest says NOT_A_CANDIDATE_NEVER_TIME.  The manifest records role, family and this tool's md5.
Output bytes of an accepted run are identical to make_kperm3.py's (checked by selftest on all five delivered bases).
"""
import argparse
import ast
import difflib
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, "../.."))
sys.path.insert(0, PKG)
sys.path.insert(0, HERE)
import make_kperm3 as V1  # noqa: E402  (pinned v1 edit text; importing runs no generation)
from kperm3_ast import Source, md5_bytes, sha256_bytes  # noqa: E402
import k3lib  # noqa: E402

FAMILY = {
    "decode": {"prepare": "_ma_prepare", "ext_fn": "_ma_ext", "marker": True},
    "standalone": {"prepare": "prepare", "ext_fn": "_ext", "marker": False},
}


def find_all(hay, needle):
    out, i = [], hay.find(needle)
    while i >= 0:
        out.append(i)
        i = hay.find(needle, i + 1)
    return out


def cu_func_span(raw, cu_s, cu_e, sig):
    """Byte span [start, end) of the C++ function whose definition starts with `sig` inside the CUDA string (brace matched)."""
    hits = [h for h in find_all(raw, sig) if cu_s <= h < cu_e]
    if len(hits) != 1:
        raise ValueError(f"C++ function {sig!r}: {len(hits)} definitions in the CUDA source (want exactly 1)")
    i = raw.index(b"{", hits[0])
    d = 0
    for k in range(i, cu_e):
        c = raw[k:k + 1]
        d += c == b"{"
        d -= c == b"}"
        if d == 0:
            return hits[0], k + 1
    raise ValueError(f"unbalanced braces after {sig!r}")


def detect_family(src, declared):
    has_ma = len(src.func_defs("_ma_prepare")) == 1
    has_p = len(src.func_defs("prepare")) >= 1
    actual = "decode" if has_ma else ("standalone" if has_p else None)
    if actual is None or actual != declared:
        raise ValueError(f"declared family {declared!r} but the AST says {actual!r}")
    return actual


def span_of_nodes(src, pred):
    return [src.span(n) for n in ast.walk(src.tree) if pred(n)]


def apply(src, family):
    fam = FAMILY[family]
    raw = src.raw
    cu_name = src.cuda_const_name()
    cu_s, cu_e = src.const_string_span(cu_name)
    g_s, g_e = cu_func_span(raw, cu_s, cu_e, b"__device__ void wgs_gather(")
    seg_s, seg_e = cu_func_span(raw, cu_s, cu_e, b"__device__ __forceinline__ void wgs_seg(")
    cu_bounds = {"cu_helper+guard": None, "cu_gather_gathb": (g_s, g_e), "cu_gather_else": (g_s, g_e),
                 "cu_scale_load_once": (seg_s, seg_e), "cu_scale_use": (seg_s, seg_e), "cu_scale_next_removed": (seg_s, seg_e)}
    spans, report = [], [{"edit": "_cuda_const", "name": cu_name, "span": [cu_s, cu_e], "wgs_gather": [g_s, g_e], "wgs_seg": [seg_s, seg_e]}]

    def one(old, region):
        o = old.encode()
        hits = find_all(raw, o)
        hits = [h for h in hits if (cu_s <= h and h + len(o) <= cu_e) == (region == "MOE_CUDA_SRC")]
        return o, hits

    def plan(name, region, old, new, enc, where=None):
        o, hits = one(old, region)
        if len(hits) != 1:
            raise ValueError(f"edit {name}: anchor matched {len(hits)} times in {region} (want exactly 1): {old[:70]!r}")
        h = hits[0]
        fn = src.enclosing_function(h)
        if enc is not None and fn != enc:
            raise ValueError(f"edit {name}: anchor is inside function {fn!r}, want {enc!r}")
        if name in cu_bounds and cu_bounds[name] is not None:
            b0, b1 = cu_bounds[name]
            if not (b0 <= h and h + len(o) <= b1):
                raise ValueError(f"edit {name}: anchor is outside its C++ function")
        if name == "cu_helper+guard" and h != g_s:
            raise ValueError("edit cu_helper+guard: anchor is not the start of wgs_gather")
        if where is not None:
            where(h, len(o))
        spans.append((h, h + len(o), new.encode()))
        report.append({"edit": name, "region": region, "line": src.lineno_of(h), "function": fn, "old_len": len(o), "new_len": len(new.encode())})

    wgs_def = src.span(src.func_def("_wgs_copy"))

    def at_def_start(h, n):
        if h != wgs_def[0]:
            raise ValueError("helpers anchor is not the start of the module-level `def _wgs_copy` node")

    for e in V1.EDITS:
        name, region, old, new, enc = e
        plan(name, region, old, new, enc, at_def_start if name == "py_helpers" else None)

    # ---- extension name: a genuine f-string inside the family's extension builder
    cands = [(o, n) for (o, n) in V1.EXT_NAME_VARIANTS if len(find_all(raw, o.encode())) == 1]
    if len(cands) != 1:
        raise ValueError(f"extension-name anchor: {len(cands)} variants match exactly once (want 1)")
    jo = span_of_nodes(src, lambda n: isinstance(n, ast.JoinedStr))

    def ext_where(h, n):
        if not any(h <= s and e <= h + n for s, e in jo):
            raise ValueError("extension-name anchor does not contain exactly an f-string node")
    plan("py_ext_name", "py", cands[0][0], cands[0][1], fam["ext_fn"], ext_where)

    # ---- w13 call sites: genuine ast.Call nodes of _wgs_copy(weights["w13"]..., weights["w13_sf"]..., rowsA)
    def is_w13_call(n):
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_wgs_copy" and len(n.args) == 3):
            return False
        a0 = ast.get_source_segment(raw.decode(), n.args[0]) or ""
        return a0.startswith('weights["w13"]') and isinstance(n.args[2], ast.Name) and n.args[2].id == "rowsA"
    calls = sorted(span_of_nodes(src, is_w13_call))
    if not 1 <= len(calls) <= 2:
        raise ValueError(f"w13 _wgs_copy Call nodes: {len(calls)} (want 1 or 2)")
    variants = [(o, n) for (o, n) in V1.PY_CALL_VARIANTS if find_all(raw, o.encode())]
    if len(variants) != 1:
        raise ValueError(f"w13 call spelling: {len(variants)} variants match (want 1)")
    o, n = variants[0]
    for s, e in calls:
        if raw[s:e] != o.encode():
            raise ValueError("a w13 Call node's text differs from the pinned spelling")
        fn = src.enclosing_function(s)
        if fn != fam["prepare"]:
            raise ValueError(f"w13 call site is inside {fn!r}, want {fam['prepare']!r}")
        spans.append((s, e, n.encode()))
        report.append({"edit": "py_w13_rows_perm", "region": "py", "line": src.lineno_of(s), "function": fn, "old_len": len(o), "new_len": len(n)})
    if len(find_all(raw, o.encode())) != len(calls):
        raise ValueError("pinned w13 spelling occurs outside the Call nodes")

    # ---- state marker: family-bound, never silently skipped
    mk = find_all(raw, V1.PY_MARK_OLD.encode())
    if fam["marker"]:
        if len(mk) != 1:
            raise ValueError(f"decode family: state-marker anchor matched {len(mk)} times (want exactly 1)")
        stmts = [src.span(x) for x in ast.walk(src.tree) if isinstance(x, ast.Assign) and src.span(x)[0] == mk[0] + 4]
        if len(stmts) != 1:
            raise ValueError("state-marker anchor is not a whole Assign statement")
        plan("py_state_marker", "py", V1.PY_MARK_OLD, V1.PY_MARK_NEW, fam["prepare"])
    else:
        if mk:
            raise ValueError(f"standalone family: state-marker anchor present {len(mk)}x (must be absent)")
        report.append({"edit": "py_state_marker", "not_applicable": "standalone family (designated, anchor absent)"})

    spans.sort()
    for a, b in zip(spans, spans[1:]):
        if a[1] > b[0]:
            raise ValueError("overlapping edits")
    out, pos = [], 0
    for s, e, new in spans:
        out.append(raw[pos:s]); out.append(new); pos = e
    out.append(raw[pos:])
    new_raw = b"".join(out)
    ast.parse(new_raw.decode("utf-8"))
    n_calls = len(calls)
    for sub, nn in V1.POSTCONDITIONS:
        nn = n_calls if nn is None else nn
        c = new_raw.count(sub.encode())
        if c != nn:
            raise ValueError(f"post-condition {sub!r}: {c} occurrences, want {nn}")
    if new_raw.count(b'st["kperm3"] = int(') != (1 if fam["marker"] else 0):
        raise ValueError("state marker count mismatch")
    for sub in V1.MUST_BE_GONE:
        if new_raw.count(sub.encode()):
            raise ValueError(f"old text still present: {sub[:60]!r}")
    return new_raw, report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--base-md5", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--family", choices=sorted(FAMILY), default=None)
    ap.add_argument("--role", choices=("candidate", "fixture"), default="fixture")
    ap.add_argument("--allowed-bases", default=os.path.join(PKG, "ALLOWED_BASES.json"))
    ap.add_argument("--contract-policy-md5", default=None, help="required for --role candidate: externally anchored md5 of the policy file")
    a = ap.parse_args()
    base_md5 = hashlib.md5(open(a.base, "rb").read()).hexdigest()
    if base_md5 != a.base_md5:
        sys.exit(f"REFUSED: base md5 {base_md5} != --base-md5 {a.base_md5}")
    if a.role == "candidate":
        if not a.contract_policy_md5 or k3lib.md5_file(a.allowed_bases) != a.contract_policy_md5:
            sys.exit("REFUSED: --role candidate needs --contract-policy-md5 equal to the policy file's md5")
        try:
            pol = json.load(open(a.allowed_bases))
            ent = k3lib.policy_entry(pol, base_md5)
            k3lib.validate_qualification(ent["qualification"]["path"], ent["qualification"]["md5"], base_md5)
        except k3lib.Invalid as e:
            sys.exit(f"REFUSED: candidate policy: {e}")
        if os.path.basename(a.out).startswith("FIXTURE_"):
            sys.exit("REFUSED: candidate outputs must not be named FIXTURE_*")
    elif not os.path.basename(a.out).startswith("FIXTURE_"):
        sys.exit("REFUSED: fixture outputs must be named FIXTURE_*.py")
    if os.path.exists(a.out):
        sys.exit(f"REFUSED: {a.out} exists (never overwrite)")
    src = Source(a.base)
    fam = a.family or ("decode" if len(src.func_defs("_ma_prepare")) == 1 else "standalone")
    try:
        detect_family(src, fam)
        new_raw, report = apply(src, fam)
    except ValueError as e:
        sys.exit(f"REFUSED (guard): {e}")
    with open(a.out, "xb") as f:
        f.write(new_raw)
    diff = "".join(difflib.unified_diff(src.raw.decode().splitlines(True), new_raw.decode().splitlines(True), "base", "kperm3", n=2))
    man = {"tool": "make_kperm3_v2.py", "tool_md5": md5_bytes(open(__file__, "rb").read()), "v1_tool_md5": md5_bytes(open(V1.__file__, "rb").read()),
           "ast_helper_md5": md5_bytes(open(os.path.join(PKG, "kperm3_ast.py"), "rb").read()), "role": a.role, "family": fam,
           "NOT_A_CANDIDATE_NEVER_TIME": a.role == "fixture",
           "base": {"path": os.path.relpath(a.base), "md5": base_md5, "sha256": sha256_bytes(src.raw)},
           "out": {"path": os.path.relpath(a.out), "md5": md5_bytes(new_raw), "sha256": sha256_bytes(new_raw)},
           "edits": report, "diff_md5": md5_bytes(diff.encode()), "diff_lines": diff.count("\n"), "attribution": V1.ATTRIB}
    with open(a.out + ".manifest.json", "x") as f:
        json.dump(man, f, indent=1)
    with open(a.out + ".diff", "x") as f:
        f.write(diff)
    print(f"OK {a.role}/{fam}: base {base_md5} -> out {man['out']['md5']} ({len(report)} report rows)")


if __name__ == "__main__":
    main()
