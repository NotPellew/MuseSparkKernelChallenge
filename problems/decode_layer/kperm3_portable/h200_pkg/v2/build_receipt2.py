"""Build receipt v2 (review F6): inspect ONLY the extension objects the A and B check processes actually loaded (module file paths from
their sealed runner results), require every tool call to succeed, require the expected function coverage, and gate actual spill
evidence: STACK == 0, LOCAL == 0 and no LDL/STL in any moe_fused function's SASS.  Registers are reported separately.  Stale, missing,
ambiguous or failed evidence is INVALID.  Torch-free.

  analyze(ext, P, cuobjdump=None) -> dict(ok, why, sides)     ext = {"A": [{name,file}], "B": [{name,file}]}
  P = {"name_substr": "moe_w4a16", "b_marker": "_kp3_", "func_substr": "moe_fused", "min_functions": 2}"""
import hashlib
import os
import re
import shutil
import subprocess


def _run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    return r.returncode, r.stdout, r.stderr


def parse_resources(txt):
    fn, rows = None, {}
    for ln in txt.splitlines():
        m = re.match(r"\s*Function (\S+):", ln)
        if m:
            fn = m.group(1)
            continue
        m = re.search(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", ln)
        if m and fn:
            rows[fn] = {"reg": int(m.group(1)), "stack": int(m.group(2)), "shared": int(m.group(3)), "local": int(m.group(4))}
            fn = None
    return rows


def parse_spills(txt):
    out, fn = {}, None
    for ln in txt.splitlines():
        m = re.match(r"\s*Function : (\S+)", ln)
        if m:
            fn = m.group(1)
            out[fn] = 0
            continue
        if fn and re.search(r"/\*[0-9a-f]+\*/\s+(@!?U?P\w+\s+)?(STL|LDL)\b", ln):
            out[fn] += 1
    return out


def analyze(ext, P, cuobjdump=None):
    tool = cuobjdump or shutil.which("cuobjdump")
    why, sides = [], {}
    if not tool:
        return {"ok": False, "why": ["cuobjdump not found"], "sides": {}}
    for side in ("A", "B"):
        mods = [m for m in (ext.get(side) or []) if P["name_substr"] in (m.get("name") or "") and m.get("file")]
        rows = []
        if not mods:
            why.append(f"{side}: no loaded {P['name_substr']} extension in the process receipt (nothing to inspect)")
        names = [m["name"] for m in mods]
        if side == "B" and not all(P["b_marker"] in n for n in names):
            why.append(f"B: loaded MoE modules without the {P['b_marker']} marker: {names}")
        if side == "A" and any(P["b_marker"] in n for n in names):
            why.append(f"A: loaded a KPERM3-marked module: {names}")
        for m in mods:
            f = m["file"]
            if not os.path.isfile(f):
                why.append(f"{side}: module file missing {f}")
                continue
            sha = hashlib.sha256(open(f, "rb").read()).hexdigest()
            rc1, o1, e1 = _run([tool, "--dump-resource-usage", f])
            rc2, o2, e2 = _run([tool, "-sass", f])
            if rc1 != 0 or rc2 != 0:
                why.append(f"{side}: cuobjdump failed rc={rc1}/{rc2} on {os.path.basename(f)}")
                continue
            res, sp = parse_resources(o1), parse_spills(o2)
            fns = {k: v for k, v in res.items() if P["func_substr"] in k}
            if len(fns) < P["min_functions"]:
                why.append(f"{side}: {len(fns)} {P['func_substr']} functions in {os.path.basename(f)} (want >= {P['min_functions']})")
            for k, v in fns.items():
                nsp = sp.get(k)
                if nsp is None:
                    why.append(f"{side}: no SASS block for {k[:60]}")
                    continue
                if v["stack"] != 0 or v["local"] != 0 or nsp != 0:
                    why.append(f"{side}: spill evidence in {k[:60]}: STACK {v['stack']} LOCAL {v['local']} LDL/STL {nsp}")
                rows.append({"fn": k[:100], "sha256": sha[:16], **v, "ldl_stl": nsp})
        sides[side] = rows
    ra = max([r["reg"] for r in sides.get("A", [])] or [0])
    rb = max([r["reg"] for r in sides.get("B", [])] or [0])
    return {"ok": not why, "why": why, "sides": sides, "regs_max": {"A": ra, "B": rb}, "note": "registers reported, not gated"}
