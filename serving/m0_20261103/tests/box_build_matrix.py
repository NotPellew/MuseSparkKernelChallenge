#!/usr/bin/env python3
"""Compile the box's exact build matrix locally (judge image, CPU only): the module's own _ext (load_inline: host + device
pass, the same ninja / nvcc command the box's build child runs) with the device capability forced to (9, 0), so the
extension names, -gencode=arch=compute_90a,code=sm_90a and the OKC_NS / OKC_NSF defines are the box's. The define tuples
come from box/m0_box.py's expected_defines(), the function the box's path gate uses.

  run by tests/box_build_matrix.sh (docker, no GPU); writes tests/out/build_matrix/<variant>_<layout>_<armA>.log
  (the FULL compiler output of every build, failed or not) and build_matrix.json.

Matrix (round 7): {M0, M0b, M0c} x {SC6, plain PRMT, LUT} x {Arm A on, off} = 18 builds. Round 13: + the M0d candidate in
every define state: its serving builds (-DOKC_DET=1, as expected_defines gives them) and the same tuples with
-DOKC_DET=0 (the state whose device code equals M0c's) = 30 builds, a superset of the 12 the box compiles (the M0d
candidate's three layouts x 2, the M0 / M0b / M0c controls' SC6 pairs).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
M0 = HERE.parent
OUT = Path(os.environ.get("BUILD_MATRIX_OUT", HERE / "out" / "build_matrix"))
ONLY = os.environ.get("BUILD_MATRIX_ONLY", "")  # e.g. "m0b:lut" to reproduce one cell


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    torch.cuda.get_device_capability = lambda *a, **k: (9, 0)  # the box's device: arch 90a, OKC_NS=3 / OKC_NSF=3
    box = load(M0 / "box/m0_box.py", "m0_box_matrix")
    arts = {v: load(box.ART[v], f"msfm_matrix_{v}") for v in ("m0", "m0b", "m0c", "m0d")}
    arts["m0d_det0"] = arts["m0d"]   # round 13: the M0d module with OKC_DET=0
    layouts = {"sc6": (True, True), "plain": (True, False), "lut": (False, False)}
    configs = {"on": "on", "off": "off"}  # expected_defines(config=on|off) gives the same tuple for both ranges
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant, mod in arts.items():
        for layout, (prmt, sc6) in layouts.items():
            for arm, config in configs.items():
                if ONLY and ONLY != f"{variant}:{layout}" and ONLY != f"{variant}:{layout}:{arm}":
                    continue
                defines = box.expected_defines(mod, variant.split("_")[0], config=config, prmt=prmt, sc6=sc6)[0]
                if variant == "m0d_det0":
                    assert defines.count("-DOKC_DET=1") == 1, defines
                    defines = tuple(d if d != "-DOKC_DET=1" else "-DOKC_DET=0" for d in defines)
                tag = f"{variant}_{layout}_{arm}"
                t0 = time.time()
                rec = {"build": tag, "defines": list(defines)}
                try:
                    ext = mod._ext(tuple(defines))
                    rec.update(ok=True, name=ext.__name__, seconds=round(time.time() - t0, 1))
                    (OUT / f"{tag}.log").write_text(f"OK {ext.__name__}\n")
                except Exception as exc:  # noqa: BLE001 - the full compiler output is the evidence
                    text = f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}"
                    (OUT / f"{tag}.log").write_text(text)
                    rec.update(ok=False, seconds=round(time.time() - t0, 1), error_head=str(exc)[:300])
                rows.append(rec)
                print(f"BUILD {tag}: {'OK ' if rec['ok'] else 'FAIL'} {rec['seconds']}s {rec.get('name', rec.get('error_head', ''))[:160]}",
                      flush=True)
    (OUT / "build_matrix.json").write_text(json.dumps(rows, indent=1))
    bad = [r["build"] for r in rows if not r["ok"]]
    print(f"BUILD_MATRIX {'OK' if not bad else 'BAD'}: {len(rows) - len(bad)}/{len(rows)} built" + (f"; failed {bad}" if bad else ""),
          flush=True)
    return 1 if bad or not rows else 0


if __name__ == "__main__":
    sys.exit(main())
