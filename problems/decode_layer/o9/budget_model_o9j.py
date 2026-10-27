"""o9j prepare-budget MODEL (CPU only): the admission rules of cand_o9j_frozen.py re-stated in plain arithmetic, with
the constants read from the file by AST, to sweep node speeds x failure combinations far beyond what the real-code
harness (budget_sim_o9j.py, GPU) can run. The harness runs validate this model on 20+ points.
Durations = the slow-node judge logs (O9-10 / O9-11 / O9-4) x scale; judge-only setup 3.4 s, a9 check 0.6 s,
warm bucket 1.05 s (x scale), as in the harness.
usage: python budget_model_o9j.py <cand_o9j_frozen.py> [--cz] [--scales 1.0,1.12,1.15,1.3] [--sweep]"""
import ast
import itertools
import sys

path = sys.argv[1]
CZ = "--cz" in sys.argv
tree = ast.parse(open(path).read())
K = {}
for n in tree.body:
    if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in (
            "PREP_DEADLINE_S", "PREP_FAILSAFE_S", "PREP_SAFETY", "PREP_EST_S"):
        K[n.targets[0].id] = ast.literal_eval(n.value)
D, FS, SAF, E = K["PREP_DEADLINE_S"], K["PREP_FAILSAFE_S"], K["PREP_SAFETY"], K["PREP_EST_S"]
SLOW = {"csl2": 45.2, "swv": 39.5, "c1": 41.9, "sl": 37.9, "sl2": 39.1, "wv8": 37.5, "wv9": 37.2, "ms": 49.3,
        "lsk": 22.2, "lt": 14.1, "cz": 21.7}
MISC, A9, WARM = 3.4, 0.6, 1.05
A9_ROUTES = {"sl2": 4, "wv8": 1, "wv9": 3}  # T1f T32s T128s T256s | T8s | T8f (fb wv8) T128f T256f


def run(scale, fail=(), cz=False):
    t = MISC * scale
    need, done = {"ms", "lsk", "c1", "sl"}, set()
    st = {"act": 0.0, "est": 0.0, "lean": False, "a9": 8, "warm": 7}
    built = set()
    log = []

    def f():
        r = st["act"] / st["est"] if st["est"] >= 30 else 0.0
        return max(SAF, 1.1 * r)

    def reserve(skip=None, a9=True):
        s = sum(E[m] for m in need - done - {skip}) + st["warm"] * E["warm"] + (st["a9"] * E["a9"] if a9 else 0)
        return f() * s

    def build(name, parts=()):
        nonlocal t
        t += SLOW[name] * scale
        if name in fail:
            log.append(f"{name}:FAIL@{t:.0f}")
            return False
        st["act"] += SLOW[name] * scale
        st["est"] += E[name]
        done.update(parts)
        built.add(name)
        log.append(f"{name}@{t:.0f}")
        return True

    def admit(name, part=None, extra=0.0):
        ok = not st["lean"] and t + f() * (E[name] + extra) + reserve(part) <= D
        if ok and part:
            ok = t + f() * (E[name] + E[part]) + reserve(part, a9=False) <= FS
        if not ok:
            log.append(f"{name}:skip@{t:.0f}")
        return ok

    def mandatory(name):
        if t + f() * E[name] + reserve(name, a9=False) > D:
            st["lean"] = True
            log.append(f"LEAN@{t:.0f}")
        done.add(name)
        build(name)

    mandatory("ms")
    mandatory("lsk")
    have = set()
    if admit("csl2", "c1") and build("csl2", ("c1",)):
        have |= {"c1", "sl2"}
    if admit("swv", "sl") and build("swv", ("sl",)):
        have |= {"sl", "wv8", "wv9"}
    for m in ("c1", "sl"):
        if m not in have:
            mandatory(m)
            if m in built:
                have.add(m)
    for m in ("sl2", "wv8", "wv9"):
        if m not in have and admit(m) and build(m):
            have.add(m)
    # a9 prune: wv9 routes fall back to wv8 at T8f only
    n = sum(A9_ROUTES[k] for k in ("sl2", "wv8", "wv9") if k in have)
    if "wv9" not in have and "wv8" in have:
        n += 1
    st["a9"] = n
    lt = admit("lt") and build("lt")
    na9 = 0
    for _ in range(n):
        if not st["lean"] and t + f() * E["a9"] + f() * st["warm"] * E["warm"] <= D:
            t += A9 * scale
            na9 += 1
        st["a9"] -= 1
    nw = 0
    for _ in range(7):
        if t + f() * E["warm"] <= FS:
            t += WARM * scale
            nw += 1
        st["warm"] -= 1
    czok = False
    if cz and admit("cz", extra=7 * E["warm"]):
        czok = build("cz")
        t += 7 * WARM * 0.5 * scale
    return t, dict(mods=sorted(have), lt=lt, a9=f"{na9}/{n}", warm=f"{nw}/7", lean=st["lean"], cz=czok, log=log)


fails = [(), ("csl2",), ("swv",), ("csl2", "swv"), ("swv", "wv8"), ("csl2", "sl2"), ("swv", "wv9"), ("lt",),
         ("csl2", "swv", "sl2", "wv8", "wv9", "lt")] + ([("cz",), ("csl2", "swv", "cz")] if CZ else [])
scales = [float(x) for x in next((a.split("=")[1] for a in sys.argv if a.startswith("--scales=")),
                                 "0.82,1.0,1.12,1.15,1.3").split(",")]
print(f"constants: deadline {D} failsafe {FS} safety {SAF}; cz={CZ}")
for fl in fails:
    for s in scales:
        t, info = run(s, fl, CZ)
        print(f"x{s:.2f} fail={'+'.join(fl) or '-':28s} prepare {t:6.1f}s mods={','.join(info['mods'])} lt={int(info['lt'])} "
              f"a9 {info['a9']} warm {info['warm']} lean={int(info['lean'])}{' cz=' + str(int(info['cz'])) if CZ else ''}")
if "--sweep" in sys.argv:
    worst = {}
    combos = [c for r in range(0, 4) for c in itertools.combinations(
        ("csl2", "swv", "sl2", "wv8", "wv9", "lt") + (("cz",) if CZ else ()), r)]
    for s100 in range(70, 151):
        s = s100 / 100
        for fl in combos:
            t, _ = run(s, fl, CZ)
            k = "<=1.15" if s <= 1.15 else "<=1.30" if s <= 1.30 else "<=1.50"
            if t > worst.get(k, (0,))[0]:
                worst[k] = (t, s, fl)
    for k, (t, s, fl) in sorted(worst.items()):
        print(f"SWEEP worst for scale {k}: {t:.1f}s at x{s:.2f} fail={'+'.join(fl) or '-'}")
