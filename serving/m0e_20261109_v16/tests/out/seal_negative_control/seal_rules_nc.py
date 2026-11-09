"""Fail-first for seal_v16.py's rules (decision F): the real v16 files pass, and every mutant is caught.
DELETED_ONLY: one character inserted anywhere (not a subsequence any more), one more character deleted (the pinned count),
a report-only token put back. Equal-to-v14 files: one changed byte. EQUAL_V13: one changed byte. The shell files: a
report-only marker put back, a changed code token (comments-only against v13). test_idle_guard: its label value. Imports the
seal tool; seals nothing."""
import ast, importlib.util, sys
from pathlib import Path
P = Path("/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261109_v16")
spec = importlib.util.spec_from_file_location("seal16", P / "tools/seal_v16.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ok = []


def rule_ok(f, new):
    """True if the seal's per-file rule accepts `new` as v16's text of f."""
    if any(k in new for k in m.REPORT_ONLY_TOKENS):
        return False
    if f in m.EQUAL_V13:
        return new == m.mapped(m.V13, f, m.V13_PATH)
    old = m.mapped(m.V14, f, m.V14_PATH)
    if f in m.DELETED_ONLY:
        good = m.is_subsequence(new, old) and len(old) - len(new) == m.DELETED_ONLY[f]
        if f in m.EQUAL_BUILDER:
            good = good and new == m.mapped(m.RESHAPE, m.EQUAL_BUILDER[f], m.BUILDER_PATH)
        return good
    return new == old


def check(name, cond):
    ok.append(bool(cond)); print(f"{'OK  ' if cond else 'FAIL'} {name}")


for f in sorted(m.DELETED_ONLY):
    t = (P / f).read_text()
    check(f"{f}: the real file passes", rule_ok(f, t))
    i = len(t) // 2
    check(f"{f}: one inserted character caught", not rule_ok(f, t[:i] + "X" + t[i:]))
    j = t.index("\n", i) if "\n" in t[i:] else i
    check(f"{f}: one more deleted character caught", not rule_ok(f, t[:j] + t[j + 1:]))
    check(f"{f}: a report-only token put back caught", not rule_ok(f, t + "# decode_rows\n"))
for f in ("box/verdicts.py", "box/idle_guard.py", "box/operator/session.py", "tests/prove_device_code.py"):
    t = (P / f).read_text()
    check(f"{f} (= v14's): the real file passes", rule_ok(f, t))
    check(f"{f}: one changed byte caught", not rule_ok(f, t.replace("=", "==", 1)))
for f in sorted(m.EQUAL_V13):
    t = (P / f).read_text()
    check(f"{f} (= v13's): the real file passes", rule_ok(f, t))
    check(f"{f}: one changed byte caught", not rule_ok(f, t + "\n"))
for f in ("box/flow.sh", "box/run_m0e.sh"):
    t = (P / f).read_text()
    def shell_ok(text, f=f):
        if m.BEGIN in text or m.END in text:
            return False
        new = text.replace(m.NEW_PATH, m.V13_PATH)
        if f == "box/run_m0e.sh":
            for a, b in m.PIN_MAP:
                if new.count(a) != 1:
                    return False
                new = new.replace(a, b)
        return not m.shell_comment_only(new, (m.V13 / f).read_text())
    check(f"{f}: the real file passes the comments-only check against v13", shell_ok(t))
    L = t.splitlines(keepends=True)
    k = next(i for i, l in enumerate(L) if l.strip() and not l.lstrip().startswith("#") and len(l.strip()) > 8)
    mut = L.copy(); mut[k] = mut[k].replace(mut[k].strip()[:4], mut[k].strip()[:4] + "X", 1)
    check(f"{f}: a changed code token caught", not shell_ok("".join(mut)))
    mut = L.copy(); mut.insert(k, m.BEGIN + "\n"); mut.insert(k + 1, m.END + "\n")
    check(f"{f}: a report-only marker block put back caught", not shell_ok("".join(mut)))
t = (P / "tests/test_idle_guard.py").read_text().replace(m.NEW_PATH, m.V13_PATH)
ref = ast.dump(ast.parse((m.V13 / "tests/test_idle_guard.py").read_text()))
check("tests/test_idle_guard.py: v13's AST", ast.dump(ast.parse(t)) == ref)
check("tests/test_idle_guard.py: a changed label value caught",
      ast.dump(ast.parse(t.replace('"M0E_GUARD_IMPL", "v12")', '"M0E_GUARD_IMPL", "packet")', 1))) != ref)
print(f"SEAL_RULES_NC {sum(ok)}/{len(ok)} OK")
sys.exit(0 if all(ok) else 1)
