#!/usr/bin/env python3
"""Round 13: the atomic / reduction inventory of the M0c and M0d device code (MEASURED on the judge nvcc 13.0 sm_90a SASS
that tests/m0d_preflight_r13.sh compiled and dumped; CPU only, nothing is compiled or launched here).

    .venv/bin/python -I serving/m0_20261103/tests/m0d_sass_inventory.py [SASS_DIR]   # default /tmp/m0d_sass_r13

Each preflight adapter's builds are re-extracted with dev/tools/preflight.py's own collect_builds (same source text and
flags, hence the same sha256 key the dump files are named by). Per kernel it counts every atomic / reduction opcode
(ATOM*, RED*), the float ones separately, plus the M0d merge's markers (FADD.FTZ: det_add; STG.E.128.STRONG.GPU: a
middle share's st.global.cg.v4). Checks:
  - M0c and M0d at OKC_DET=0 / absent: the only floating-point atomic is REDG.E.ADD.F32x4.FTZ.RN (the stream-K fixup,
    phases A and B); every other atomic is integer (counters, flags, the launch-parity counter);
  - M0d at OKC_DET=1: the same REDG.E.ADD.F32x4 count (the first / last shares keep M0c's red.add), no other float
    atomic, and the merge markers present; no FADD.FTZ / STRONG.GPU 128-bit store in M0c.
"""
from __future__ import annotations

import collections
import importlib.util
import json
import re
import sys
import tempfile
from pathlib import Path

M0 = Path(__file__).resolve().parent.parent
REPO = M0.parents[1]
PF = M0 / "preflight"
SASS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/m0d_sass_r13")
STATES = ("sc6", "plain", "lut", "dai0_sc6", "dai0_plain", "dai0_lut")
OPC = re.compile(r"/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*[a-z0-9]*[A-Z0-9_.]*)")


def load_preflight():
    spec = importlib.util.spec_from_file_location("preflight_tool", REPO / "dev/tools/preflight.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def kernel_counts(text: str) -> dict:
    out = {}
    for chunk in re.split(r"^\s*Function :\s+", text, flags=re.M)[1:]:
        name, _, body = chunk.partition("\n")
        c = collections.Counter(m.group(1) for m in OPC.finditer(body))
        atom = {k: v for k, v in c.items() if k.startswith(("ATOM", "RED"))}
        fl = {k: v for k, v in atom.items() if re.search(r"\.(F16|BF16|F32|F64|F16x2|BF16x2)|F32x|F16x", k)}
        out[name.strip()] = {"atomics": dict(sorted(atom.items())), "float_atomics": dict(sorted(fl.items())),
                             "fadd_ftz": sum(v for k, v in c.items() if k.startswith("FADD.FTZ")),
                             "stg128_strong_gpu": c.get("STG.E.128.STRONG.GPU", 0)}
    return out


def main() -> int:
    pf = load_preflight()
    rows, bad = [], []
    for variant, prefix in (("m0c", "compile_m0c_"), ("m0d DET=0", "compile_m0d_det0_"), ("m0d DET absent", "compile_m0d_detabsent_"),
                            ("m0d DET=1", "compile_m0d_")):
        for st in STATES:
            if variant == "m0d DET absent" and st != "sc6":
                continue
            adapter = PF / f"{prefix}{st}.py"
            with tempfile.TemporaryDirectory(prefix="m0d_inv_") as tmp:
                builds, errors = pf.collect_builds(adapter, Path(tmp))
            if errors:
                bad.append(f"{adapter.name}: extract errors {errors}")
            for b in builds:
                if not b.get("has_cuda") or b["tag"] != "moe_main_wgs":   # the serving build (the LUT adapter's fallback is not one)
                    continue
                f = SASS / (re.sub(r"[^A-Za-z0-9_.-]", "_", b["key"]) + ".sass")
                if not f.exists():
                    bad.append(f"{adapter.name} {b['tag']}: no dumped SASS {f.name} (run tests/m0d_preflight_r13.sh first)")
                    continue
                for kern, c in kernel_counts(f.read_text()).items():
                    rows.append({"variant": variant, "state": st, "build": b["tag"], "kernel": kern, **c})
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["variant"], r["state"])].append(r)
    for (variant, st), rs in sorted(by.items()):
        for r in rs:
            fl = r["float_atomics"]
            if set(fl) - {"REDG.E.ADD.F32x4.FTZ.RN.STRONG.GPU"}:
                bad.append(f"{variant} {st} {r['kernel']}: float atomics other than the stream-K fixup: {fl}")
            if variant != "m0d DET=1" and (r["fadd_ftz"] or r["stg128_strong_gpu"]):
                bad.append(f"{variant} {st} {r['kernel']}: M0d merge markers outside the DET=1 build")
            if variant == "m0d DET=1":
                base = [x for x in by.get(("m0c", st), []) if x["kernel"] == r["kernel"]]
                if not base or base[0]["float_atomics"] != fl or not (r["fadd_ftz"] and r["stg128_strong_gpu"]):
                    bad.append(f"{variant} {st} {r['kernel']}: float atomics {fl} vs M0c {base[0]['float_atomics'] if base else None}, "
                               f"FADD.FTZ {r['fadd_ftz']}, STG.128.STRONG.GPU {r['stg128_strong_gpu']}")
            print(f"{variant:15} {st:11} {r['kernel'][:40]:40} float atomics {fl} | integer atomics "
                  f"{ {k: v for k, v in r['atomics'].items() if k not in fl} } | FADD.FTZ {r['fadd_ftz']} STG.E.128.STRONG.GPU "
                  f"{r['stg128_strong_gpu']}", flush=True)
    n = len({(r['variant'], r['state']) for r in rows})
    if n != 19:
        bad.append(f"{n} of 19 (variant, state) builds inventoried")
    (M0 / "tests/out/r13_sass_inventory.json").write_text(json.dumps({"rows": rows, "problems": bad}, indent=1))
    for b in bad:
        print("PROBLEM", b)
    print(f"SASS_INVENTORY {'OK' if not bad else 'BAD'}: {n} builds x 2 kernels")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
