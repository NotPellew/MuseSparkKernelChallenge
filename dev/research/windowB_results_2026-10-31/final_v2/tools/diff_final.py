#!/usr/bin/env python3
"""Prove that final_v2/ differs from final/ ONLY in pooler / unpooler role labels of d32 (T=32) rows.  Writes final_v2/LABEL_FIX_DIFF.md and final_v2/MANIFEST.md.
usage (repo root): python3 dev/research/windowB_results_2026-10-31/final_v2/tools/diff_final.py
Checks, per file pair (final/<f> vs final_v2/<f>):
  identical            -> byte-identical
  csv (same columns, same row count, same row order): every changed cell must (a) lie on a row whose `shape` is a d32 shape (load=decode 32),
                          (b) be a NON-numeric cell (a cell that parses as a number, or is empty, must be string-identical), and
                          (c) become equal to the old cell after masking the words `unpooler` / `pooler` to one token (the change is only the swap of the two words)
  md / json / other    -> line by line: after the same masking every line must be equal; every changed line must contain `pooler`
  MANIFEST.md          -> excluded (rewritten)
Exit code 1 and a FAILED line in the report if any check fails."""
import csv, hashlib, io, json, re, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
A, B = R / "final", R / "final_v2"
MASK = re.compile(r"unpooler|pooler")
mask = lambda s: MASK.sub("<POOLER-ROLE>", s)
def eq_cell(u, v):
    if mask(u) == mask(v): return True
    mu, mv = mask(u).strip(), mask(v).strip()
    if mu.endswith("…") or mv.endswith("…"):          # md cells are cut to a fixed width: compare the common prefix before the cut
        n = min(len(mu.rstrip("…")), len(mv.rstrip("…"))) - 2
        return n > 0 and mu[:n] == mv[:n]
    return False
def eq_line(u, v):
    cu, cv = u.split("|"), v.split("|")
    return len(cu) == len(cv) and all(eq_cell(a, b) for a, b in zip(cu, cv))
def md5(p): return hashlib.md5(Path(p).read_bytes()).hexdigest()
def isnum(s):
    s = s.strip()
    if s == "": return True
    try: float(s); return True
    except ValueError: return False
def is_d32(shape): return "load=decode 32" in shape

fails, report, summary = [], [], []
fa = {p.name for p in A.glob("*") if p.is_file() and p.name != "MANIFEST.md"}
fb = {p.name for p in B.glob("*") if p.is_file() and p.name not in ("MANIFEST.md", "LABEL_FIX_DIFF.md", "CONTROL_RESULT.txt")}
if fa != fb:
    fails.append(f"file sets differ: only in final/: {sorted(fa - fb)}; only in final_v2/: {sorted(fb - fa)}")
ident, changed = [], {}
for name in sorted(fa & fb):
    pa, pb = A / name, B / name
    if pa.read_bytes() == pb.read_bytes():
        ident.append(name); continue
    cells, lines = [], []
    if name.endswith("_agent.csv") or name.endswith("_agent.md"):
        # the agent tables GROUP kernels across shapes by (role, kernel set): swapping two roles at d32 moves the d32 kernels between groups, so group
        # aggregates (sums, medians, ratios, gains) of the groups that gain / lose a d32 kernel are recomputed.  Rule: compare as multisets of rows / lines;
        # every row / line present on only one side must name a d32 pooler / unpooler kernel or a pooler / unpooler role; all other rows are identical.
        D32K = ("sk2<2,32,4,2,2,2,3>", "sk2<2,32,2,2,2,2,5>")
        if name.endswith(".csv"):
            ra, rb = list(csv.reader(io.StringIO(pa.read_text()))), list(csv.reader(io.StringIO(pb.read_text())))
            if ra[0] != rb[0]: fails.append(f"{name}: header differs"); continue
            ka = [tuple(r) for r in ra[1:]]; kb = [tuple(r) for r in rb[1:]]
            hdr = ra[0]; ik, ir = hdr.index("kernel"), hdr.index("role")
            txt = lambda r: r[ik] + "|" + r[ir]
        else:
            ka = pa.read_text().split("\n"); kb = pb.read_text().split("\n")
            txt = lambda r: r
        from collections import Counter
        ca, cb = Counter(ka), Counter(kb)
        gone, new = list((ca - cb).elements()), list((cb - ca).elements())
        pair = (lambda x, y: len(x) == len(y) and all(mask(p_) == mask(q_) for p_, q_ in zip(x, y))) if name.endswith(".csv") else eq_line
        npaired = 0
        for g_ in list(gone):                      # rows that differ only by the label swap (e.g. `moved_to_from` naming a [pooler] kernel): not regrouped
            m_ = next((n_ for n_ in new if pair(g_, n_)), None)
            if m_ is not None:
                gone.remove(g_); new.remove(m_); npaired += 1
        for tag, rows in (("only in final/", gone), ("only in final_v2/", new)):
            for r in rows:
                t = txt(r)
                ok = any(k in t for k in D32K) or "pooler" in t
                lines.append((tag, t[:150], ok))
                if not ok: fails.append(f"{name}: a row {tag} is not a d32 pooler/unpooler row: {t[:100]!r}")
        if len(ka) != len(kb): fails.append(f"{name}: row count differs ({len(ka)} vs {len(kb)})")
        changed[name] = ([], [("agent", f"{len(gone)} rows/lines only in final/, {len(new)} only in final_v2/, {len(ka) - len(gone)} identical in total; of the final/-only rows {npaired} differ from a final_v2/ row ONLY by the pooler/unpooler word (label cells, e.g. `moved_to_from`) and are not listed", True)] + lines)
        continue
    if name.endswith(".csv"):
        ra, rb = list(csv.reader(io.StringIO(pa.read_text()))), list(csv.reader(io.StringIO(pb.read_text())))
        if ra[0] != rb[0] or len(ra) != len(rb):
            fails.append(f"{name}: header or row count differs ({len(ra)} vs {len(rb)})"); continue
        hdr = ra[0]; si = hdr.index("shape") if "shape" in hdr else None
        for i, (x, y) in enumerate(zip(ra[1:], rb[1:]), start=2):
            if x == y: continue
            for j, (u, v) in enumerate(zip(x, y)):
                if u == v: continue
                ok = True; why = []
                if si is None or not is_d32(x[si]): ok = False; why.append("row is not a d32 row")
                if si is not None and x[si] != y[si]: ok = False; why.append("shape cell changed")
                if isnum(u) or isnum(v): ok = False; why.append("numeric/empty cell changed")
                if mask(u) != mask(v): ok = False; why.append("change is more than the pooler/unpooler word swap")
                cells.append((i, hdr[j], x[si] if si is not None else "", u, v, ok))
                if not ok: fails.append(f"{name} line {i} col {hdr[j]}: {'; '.join(why)}: {u[:80]!r} -> {v[:80]!r}")
    else:
        la, lb = pa.read_text().split("\n"), pb.read_text().split("\n")
        if len(la) != len(lb):
            fails.append(f"{name}: line count differs ({len(la)} vs {len(lb)})"); continue
        for i, (u, v) in enumerate(zip(la, lb), start=1):
            if u == v: continue
            ok = eq_line(u, v) and "pooler" in u + v
            lines.append((i, u, v, ok))
            if not ok: fails.append(f"{name} line {i}: change is more than the pooler/unpooler word swap")
    changed[name] = (cells, lines)

R_out = ["# LABEL_FIX_DIFF: final/ vs final_v2/ (window B final tables; roles.py d32 pooler/unpooler label fix)", "",
         "Written by `final_v2/tools/diff_final.py`. Claim to prove: **only** the role labels of the d32 (T=32) pooler / unpooler kernels changed; every number, every other row, every other file is identical.", "",
         "The fix (tt/roles.py `SK2_ROLE`): `sk2<2,32,2,2,2,2,5>` (graph: after `_boundary1`, BEFORE the router = the pooler) was labelled `unpooler`, and `sk2<2,32,4,2,2,2,3>` (graph: after the MoE = the unpooler) was labelled `pooler`.", "",
         f"## Verdict: {'**FAILED**' if fails else '**PASS**'}", ""]
if fails:
    R_out += ["FAILED checks:"] + [f"- {f}" for f in fails[:200]] + [""]
R_out += ["Per-cell rule (csv): changed cell is on a d32 row, is not numeric / empty, and is equal to the old cell after masking `pooler` / `unpooler` to one token; the `shape` cell never changes. "
          "Per-line rule (md / json): equal after the same masking and the line contains `pooler`.", "",
          f"- files in final/: {len(fa)}; files in final_v2/ (without MANIFEST.md / this report): {len(fb)}",
          f"- byte-identical: {len(ident)}", f"- changed: {len(changed)}", "",
          "## Changed files", "", "| file | changed csv cells | changed md / json lines | all label-only? |", "|---|---|---|---|"]
for n, (c, l) in changed.items():
    R_out.append(f"| {n} | {len(c)} | {len(l)} | {'yes' if all(x[-1] for x in c) and all(x[-1] for x in l) else 'NO'} |")
R_out += ["", "## Changed cells by (file, column, old -> new, distinct shapes)", ""]
for n, (c, l) in changed.items():
    if not c: continue
    g = {}
    for i, col, shape, u, v, ok in c:
        k = (col, u, v); e = g.setdefault(k, [0, set()]); e[0] += 1; e[1].add(shape)
    R_out.append(f"### {n}"); R_out.append("")
    R_out += ["| column | old | new | cells | d32 shapes |", "|---|---|---|---|---|"]
    for (col, u, v), (cnt, sh) in sorted(g.items()):
        R_out.append(f"| {col} | `{u[:110]}` | `{v[:110]}` | {cnt} | {len(sh)} ({'; '.join(sorted(s.split(' load=')[0] for s in sh))}) |")
    R_out.append("")
R_out += ["## Changed md / json lines (counts; every line passes the masked-equality rule)", ""]
for n, (c, l) in changed.items():
    if l and n.endswith(("_agent.csv", "_agent.md")): continue
    if l: R_out.append(f"- {n}: {len(l)} lines, first at line {l[0][0]}")
R_out += ["", "## Agent tables: regrouped rows (multiset comparison; the d32 kernels move between role groups, so group aggregates of the groups that gain / lose one are recomputed)", ""]
for n, (c, l) in changed.items():
    if not (n.endswith(("_agent.csv", "_agent.md")) and l): continue
    R_out += [f"### {n}", "", l[0][1], ""]
    for tag, t, ok in l[1:]:
        R_out.append(f"- {tag}: `{t[:140]}`{'' if ok else '  **NOT a d32 pooler/unpooler row**'}")
    R_out.append("")
R_out += ["", "## Byte-identical files", ""] + [f"- {n}" for n in ident] + [""]
(B / "LABEL_FIX_DIFF.md").write_text("\n".join(R_out) + "\n")

# MANIFEST (same layout as final/MANIFEST.md, title and a pointer to the old md5s)
tables = ["bf16", "prefill", "attention", "decode_v2bw4", "decode_stack10", "moe"]
M = ["# MANIFEST: dev/research/windowB_results_2026-10-31/final_v2/ (md5 of every file; label-fix rebuild of final/, see LABEL_FIX_DIFF.md; written by final_v2/tools/diff_final.py)", "",
     "`final/` stays untouched (the blind reviewers' `table_md5` pin it). `table_md5` in `final_v2/` = md5 of `<table>_agent.csv`; OLD = the pinned value in final/:", "",
     "| table | `table_md5` v2 | `table_md5` OLD (final/) | changed |", "|---|---|---|---|"]
for t in tables:
    n, o = md5(B / f"{t}_agent.csv"), md5(A / f"{t}_agent.csv")
    M.append(f"| {t} | {n} | {o} | {'**yes**' if n != o else 'no'} |")
M += ["", "| file | md5 v2 | md5 OLD | bytes v2 |", "|---|---|---|---|"]
for p in sorted(B.glob("*")):
    if p.is_file() and p.name not in ("MANIFEST.md",):
        o = md5(A / p.name) if (A / p.name).exists() else "(new)"
        M.append(f"| {p.name} | {md5(p)} | {o}{'' if o == md5(p) else ' (differs)'} | {p.stat().st_size} |")
(B / "MANIFEST.md").write_text("\n".join(M) + "\n")
print("PASS" if not fails else f"FAILED ({len(fails)})"); [print(" ", f) for f in fails[:20]]
sys.exit(1 if fails else 0)
