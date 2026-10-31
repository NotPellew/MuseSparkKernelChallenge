"""XP3 v2 static gate on the BUILT pinned reader library: the two arms this experiment launches (U4 / U8, N=0, MIX=0, TAG=0) exist exactly once
in the SASS and contain exactly U 128-bit constant loads (no extra load class). Uses the pinned common/sass_hist.py parser by path.
CPU only: input = `cuobjdump -sass` text."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME_RE = re.compile(r"alu_streamILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E")


def _hist():
    spec = importlib.util.spec_from_file_location("xp3v2_sass_hist", HERE.parent / "common" / "sass_hist.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def gate(sass_text: str, readers=(4, 8)) -> dict:
    hist = _hist().parse(sass_text)
    by: dict = {}
    for fn, h in hist.items():
        m = NAME_RE.search(fn)
        if m:
            by.setdefault(tuple(int(x) for x in m.groups()), []).append(h)
    rows, errs = [], []
    for u in readers:
        hs = by.get((u, 0, 0, 0), [])
        if len(hs) != 1:
            errs.append(f"U{u} N0 MIX0 TAG0: {len(hs)} SASS functions (expected exactly 1)")
            continue
        h = hs[0]
        ldg = h.get("LDG.E.128.CONSTANT", 0)
        other = {k: v for k, v in h.items() if k.startswith("LDG") and k != "LDG.E.128.CONSTANT"}
        rows.append({"U": u, "ldg128_constant": ldg, "other_ldg": other, "total": h.get("_total", 0)})
        if ldg != u:
            errs.append(f"U{u}: LDG.E.128.CONSTANT count {ldg} != {u}")
        if other:
            errs.append(f"U{u}: unexpected load classes {other}")
    return {"rows": rows, "errors": errs, "pass": not errs, "n_functions_total": len(hist)}
