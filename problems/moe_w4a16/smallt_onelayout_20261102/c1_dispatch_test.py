#!/usr/bin/env python3
"""C1 dispatch test (CPU logic; the module import needs torch / triton): the decode file's own _moe chain with the
build function stubbed. Checks which MoE build each T gets in p3_sow4 vs p3_sow3, with and without SOW installed,
and that every T keeps the WGS kernel family (MOE_DEFINES with -DOKC_WGS=1) on the single bank."""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEC = os.path.join(HERE, "..", "..", "decode_layer", "pubbase_20261102", "keell")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(DEC, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def table(m):
    m._ma_ext = lambda defs: ("EXT", tuple(defs))   # stub: no compile
    out = {}
    for sow in (False, True):
        st = {"ma_ok": True, "ma_ext": {}, "ma_sfx": ("-DOKC_PRMTSC=1", "-DOKC_SC6W=1"), "sow": "SOW" if sow else None}
        row = {}
        for T in list(range(1, 41)) + [64, 128, 256]:
            e = m._moe(T, st)
            if e == "SOW":
                row[T] = "sow"
            else:
                defs = e._module[1]
                assert "-DOKC_WGS=1" in defs, defs
                row[T] = "b4" if "-DOKC_B4FIN=1" in defs else "main"
        out["sow" if sow else "nosow"] = row
    return out


base, new = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("cand_keell_p3_sow3", "cand_keell_p3_sow4")
print("base", base, "new", new)
a, b = table(load(base)), table(load(new))
diff = {k: {T: (a[k][T], b[k][T]) for T in a[k] if a[k][T] != b[k][T]} for k in a}
print("base:", json.dumps({k: {t: v for t, v in r.items() if t in (1, 3, 4, 8, 16, 17, 32, 33, 64, 128, 256)} for k, r in a.items()}))
print("new:", json.dumps({k: {t: v for t, v in r.items() if t in (1, 3, 4, 8, 16, 17, 32, 33, 64, 128, 256)} for k, r in b.items()}))
print("changed T:", {k: sorted(v) for k, v in diff.items()})
ok = (all(b["sow"][T] == "sow" for T in range(1, 4)) and all(b["nosow"][T] == "main" for T in range(1, 4))
      and all(b[k][T] == "b4" for k in b for T in range(4, 33)) and all(b[k][T] == "main" for k in b for T in (33, 34, 40, 64, 128, 256))
      and all(set(v) == {("main", "b4")} for v in [set(d.values()) for d in diff.values()])
      and sorted(diff["sow"]) == list(range(4, 17)) and sorted(diff["nosow"]) == list(range(4, 17)))
print("C1 DISPATCH OK" if ok else "C1 DISPATCH FAIL")
sys.exit(0 if ok else 1)
