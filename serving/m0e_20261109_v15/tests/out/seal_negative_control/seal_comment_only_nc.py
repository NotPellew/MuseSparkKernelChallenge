"""Fail-first for seal_v15.py's comments-only and marked-block checks (flow.sh, run_m0e.sh against v13's code;
test_idle_guard.py against v13's AST): the real v15 files must pass, and every mutant must be caught. Outside the marked
report-only blocks: a changed code token, ' # ' inserted inside a quoted string, an added line, a full-line comment turned
into code. Blocks: an extra code line inside one (or, in flow.sh, which has none in v15, a new marked block with code), a
changed code line inside one, a marker without its pair. test_idle_guard: its label value changed. Imports the seal tool;
seals nothing."""
import ast, importlib.util, sys
from pathlib import Path
SEAL = Path("/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261109_v15/tools/seal_v15.py")
spec = importlib.util.spec_from_file_location("seal15", SEAL); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
V15, V13 = m.V15, m.V13


def verdict(f, text):
    """[] if the seal would accept this text for f, else the reasons (the seal's own functions)."""
    sm = m.strip_marked(text.replace(m.NEW_PATH, m.V13_PATH))
    if sm is None:
        return ["markers do not pair up"]
    new, code = sm
    if code != m.MARKED[f]:
        return [f"marked code {code}"]
    if f == "box/run_m0e.sh":
        for a, b in m.PIN_MAP:
            if new.count(a) != 1:
                return [f"pin {a} not once"]
            new = new.replace(a, b)
    return m.shell_comment_only(new, (V13 / f).read_text())


ok = []
for f in ("box/flow.sh", "box/run_m0e.sh"):
    t = (V15 / f).read_text()
    L = t.splitlines(keepends=True)
    real = verdict(f, t)
    ok.append(real == []); print(f"{'OK  ' if real == [] else 'FAIL'} {f} real file passes {real}")
    outside = [i for i, l in enumerate(L) if l.strip() and not l.lstrip().startswith("#") and len(l.strip()) > 8
               and not any(c.strip() == l.strip() for c in m.MARKED[f])]
    i = outside[0]
    m1 = L.copy(); m1[i] = m1[i].replace(m1[i].strip()[:4], m1[i].strip()[:4] + "X", 1)
    q = next(i for i, l in enumerate(L) if not l.lstrip().startswith("#") and l.count('"') >= 2 and i in outside)
    m2 = L.copy(); k = m2[q].index('"') + 1; m2[q] = m2[q][:k] + " # x " + m2[q][k:]
    m3 = L.copy(); m3.insert(5, "true\n")
    c = next(i for i, l in enumerate(L) if l.lstrip().startswith("#") and i > 2 and not l.strip().startswith(("# >>>", "# <<<")))
    m4 = L.copy(); m4[c] = "true\n"
    muts = [("code token outside the blocks", m1), ("' # ' inside quotes", m2), ("added line outside the blocks", m3),
            ("comment -> code", m4)]
    begins = [i for i, l in enumerate(L) if l.strip().startswith(m.BEGIN)]
    if begins:
        b = begins[0]
        e = next(i for i in range(b, len(L)) if L[i].strip().startswith(m.END))
        m5 = L.copy(); m5.insert(b + 1, 'rm -rf "$RESULTS"\n')
        code_in = next(j for j in range(b + 1, e) if L[j].strip() and not L[j].lstrip().startswith("#"))
        m6 = L.copy(); m6[code_in] = m6[code_in].rstrip("\n") + "X\n"
        m7 = L.copy(); del m7[e]
        muts += [("an extra code line inside a block", m5), ("a changed code line inside a block", m6), ("an end marker removed", m7)]
    else:
        m5 = L.copy(); m5[i:i] = [m.BEGIN + "\n", "    companion_snapshot\n", m.END + "\n"]
        m7 = L.copy(); m7.insert(i, m.BEGIN + "\n")
        muts += [("a new marked block with code (v14's snapshot back)", m5), ("an unpaired begin marker", m7)]
    for name, mut in muts:
        bad = verdict(f, "".join(mut))
        ok.append(bad != []); print(f"{'OK  ' if bad else 'FAIL'} {f} mutant '{name}' caught {bad[:2]}")
t = (V15 / "tests/test_idle_guard.py").read_text().replace(m.NEW_PATH, m.V13_PATH)
ref = ast.dump(ast.parse((V13 / "tests/test_idle_guard.py").read_text()))
r = ast.dump(ast.parse(t)) == ref
ok.append(r); print(f"{'OK  ' if r else 'FAIL'} tests/test_idle_guard.py real file: v13's AST")
mut = t.replace('"M0E_GUARD_IMPL", "v12")', '"M0E_GUARD_IMPL", "packet")', 1)
c = ast.dump(ast.parse(mut)) != ref
ok.append(c); print(f"{'OK  ' if c else 'FAIL'} tests/test_idle_guard.py mutant 'label value' caught")
print(f"SEAL_COMMENT_ONLY_NC {sum(ok)}/{len(ok)} OK")
sys.exit(0 if all(ok) else 1)
