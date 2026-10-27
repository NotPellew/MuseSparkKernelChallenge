"""Shared helpers for the compress track's H200 tools (MEASUREMENT ONLY, nothing here goes into a submission).

Loads the PINNED snapshots in ../pinned (never the live dev/ files), verifies them against pins.json, and offers the
judge-profile arithmetic (per-shape judge times, load-weighted problem speedup) used by the projections.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PINNED = os.path.normpath(os.path.join(HERE, "..", "pinned"))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
# judge profiles used as references (read-only)
SUB_PROFILE = "profiles/submission.4b1fbcd40e464cb7.json"  # board file (Triton TUNED = the lab's "inc"), 1.192x
BEST_PROFILE = "dev/r2/profiles/cand_r2c.b157635cb08b4108.json"  # best returned bf16 check (lsk), 1.279x
CZ2_JUDGE_LOG = "dev/compress/profiles/cz_check2.18233e6caa944fd3.log"  # czk modes 0-4 on the judge H200


def sha256(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def check_pins(names) -> bool:
    """Print one PIN line per pinned file; False if any hash differs from pins.json."""
    pins = json.load(open(os.path.join(PINNED, "pins.json")))
    ok = True
    for n in names:
        p = os.path.join(PINNED, n)
        h = sha256(p)
        if n not in pins:
            print(f"PIN {n} sha256={h[:16]} UNPINNED (not in pins.json: add it before the rental)", flush=True)
            ok = False
            continue
        exp = pins.get(n, {}).get("sha256")
        good = h == exp
        ok &= good
        print(f"PIN {n} sha256={h[:16]} {'ok' if good else 'MISMATCH vs pins.json ' + str(exp)[:16]} "
              f"(source {pins.get(n, {}).get('source', '?')})", flush=True)
    return ok


def load_pinned(fname: str, modname: str):
    """Import a pinned file as a module; ../pinned goes first on sys.path so `import labutil` / `import lab`
    inside it resolve to the pinned copies."""
    if PINNED not in sys.path:
        sys.path.insert(0, PINNED)
    spec = importlib.util.spec_from_file_location(modname, os.path.join(PINNED, fname))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


def have_cuda_bindings() -> bool:
    try:
        from cuda.bindings import driver, nvrtc  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------------------------- judge-profile arithmetic
def judge_shapes(rel_path: str) -> dict:
    """{(load, layer, m): dict(sglang_us, ours_us, weight)} from an okc profile JSON (times after okc's overhead
    subtraction: sglang = baseline_ns, ours = baseline_ns / paired_ratio, as okc computes the load times)."""
    p = rel_path if os.path.isabs(rel_path) else os.path.join(REPO, rel_path)
    d = json.load(open(p))
    out = {}
    for b in d["benchmarks"]:
        c = b["case"]
        sg = b["baseline_ns"] / 1e3
        out[(c["load"], c["layer"], int(c["m"]))] = dict(sglang_us=sg, ours_us=sg / b["paired_ratio"],
                                                         weight=float(c.get("weight", 1)))
    return out


def problem_speedup(shapes: dict, ours_override: dict | None = None) -> float:
    """okc: geo-mean over loads of (weighted sum of SGLang shape times) / (weighted sum of ours)."""
    ours_override = ours_override or {}
    loads = {}
    for key, v in shapes.items():
        a = loads.setdefault(key[0], [0.0, 0.0])
        a[0] += v["weight"] * v["sglang_us"]
        a[1] += v["weight"] * ours_override.get(key, v["ours_us"])
    return math.exp(sum(math.log(s / o) for s, o in loads.values()) / len(loads))


def per_layer_m(shapes: dict) -> dict:
    """{(layer, m): ours_us} (each (layer, m) occurs in exactly one load for bf16_proj)."""
    return {(k[1], k[2]): v["ours_us"] for k, v in shapes.items()}
