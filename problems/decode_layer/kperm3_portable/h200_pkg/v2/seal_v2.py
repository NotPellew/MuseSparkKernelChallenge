#!/usr/bin/env python3
"""Build the v2 release contract (closure + sealed parameters).  Run by ROOT after it has approved a corrected, reviewed, qualified base
(policy entry + qualification receipt + owner expect).  The contract md5 printed here is the EXTERNAL anchor passed to every launcher.

  .venv/bin/python seal_v2.py --out CONTRACT.json --policy ALLOWED_BASES.json --prereg ADDENDUM_V2.md [--extra-file PATH ...]

The closure contains every file the gates open/execute: the v2 scripts, generator v1+v2, AST helper, check_cpu, the decode checker chain,
the five delivered FIXTURES (renamed-fixture rejection), the policy, each approved base's qualification receipt and expect files, and the
B expect derived by k3lib.derive_expect_b.  Parameters are sealed here and may not be changed after outcomes (new contract = new run).
Refuses an existing output.  The B candidate itself and the base are added dynamically to each launch manifest (md5 re-checked per stage).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import k3lib as K  # noqa: E402

PKGF = [f"{K.PKG}/{f}" for f in ("make_kperm3.py", "kperm3_ast.py", "check_cpu.py", "ALLOWED_BASES.json")]
V2F = [f"{K.PKG}/h200_pkg/v2/{f}" for f in ("k3lib.py", "launchlib.py", "runner.py", "soak2.py", "gate1.py", "gate2.py", "ab_adapter.py", "build_receipt2.py",
                                          "make_kperm3_v2.py", "bandwidth_report2.py", "experts_per_shape2.py", "seal_v2.py")]
DECODE = [f"problems/decode_layer/{f}" for f in ("local_check.py", "reference.py", "checks.py", "nvfp4.py")]

SAN_CASES = ["batch 1, ctx 8000, layer sliding, page 1, dist soft", "batch 2, ctx 8000, layer full, page 1, spread agentic",
             "batch 3, ctx 8000, layer sliding, page 1, spread agentic", "batch 5, ctx 8000, layer full, page 1, spread agentic, dist soft",
             "batch 1, ctx 8000, layer full, page 1, q_len 8, dist soft", "batch 12, ctx 8000, layer sliding, page 1, spread agentic",
             "batch 16, ctx 8000, layer full, page 1, spread agentic, dist soft",
             "batch 16, ctx 8000, layer sliding, page 1, q_len 8, spread agentic, dist soft",
             "batch 32, ctx 8000, layer full, page 1, q_len 8, spread agentic, dist soft"]
CHANGE_SHAPES = [f"batch {b}, ctx {c}, layer {l}, page 1{', q_len 8' if q else ''}{', spread agentic' if b > 1 else ''}, dist soft"
                 for q in (0, 1) for b, c in ((1, 9000), (16, 6000), (32, 4000)) for l in ("sliding", "full")]
CHANGE_SHAPES += ["batch 49, ctx 3000, layer full, page 1, q_len 8, spread agentic, dist soft",
                  "batch 64, ctx 2500, layer sliding, page 1, q_len 8, spread agentic, dist soft"]
BADSCALE = ["batch 1, ctx 80000, layer sliding, page 1, dist soft", "batch 32, ctx 80000, layer full, page 1, spread agentic, dist soft",
            "batch 32, ctx 80000, layer sliding, page 1, q_len 8, spread agentic, dist soft", "batch 3, ctx 6000, layer full, q_len 8, dist outliers"]


def params(tests, scored, nearby):
    return {
        "tests": tests, "scored": scored, "nearby": nearby, "check_cases": tests + scored + nearby, "badscale_cases": BADSCALE,
        "cpu_checks": 28,
        "soak": {"reps": 2000, "sync": 25, "pool": 3, "tol": 1e-3, "max_refcheck": 300, "mix_indices": [0, 6, 3, 4, 9, 11]},
        "change": {"reps": 300, "sync": 25, "k": 4, "tol": 1e-3, "max_refcheck": 150}, "change_shapes": CHANGE_SHAPES,
        "change_keys": ["attn_input", "stream"],
        "sanitizer": {"cases": SAN_CASES, "expected_T": [1, 2, 3, 5, 8, 12, 16, 128, 256], "error_exitcode": 99,
                      "trim": ["_np_warm", "_np_attn_selftest", "_np2_v18_prepare", "_gld_lt_prepare"]},
        "build": {"name_substr": "moe_w4a16", "b_marker": "_kp3_", "func_substr": "moe_fused", "min_functions": 2},
        "lt_nodes": ["tt_lt__LT_CPP", "tt_lt__lt_build", "_gld_lt_prepare"],
        "timeouts": {"warm": 1500, "check": 3000, "badscale": 1800, "cpu": 900, "build": 300, "gate1_total": 14400,
                     "soak": 5400, "change": 2400, "san": 3000, "san_control": 900, "gate2_total": 17400},
        "ab_blocks": 8, "ab_reps": 30, "ab_out_dir": "h200/results/kperm3_ab",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--prereg", required=True)
    ap.add_argument("--extra-file", action="append", default=[])
    ap.add_argument("--param-override", default=None, help="TEST ONLY (K3_TEST=1): JSON deep-merged into the sealed params")
    ap.add_argument("--test-lists", default=None, help="JSON {tests,scored,nearby} instead of importing local_check (test use)")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit("refusing to overwrite")
    if a.test_lists:
        lists = json.load(open(a.test_lists))
    else:
        sys.path.insert(0, K.rp("problems/decode_layer"))
        import local_check as lc
        lists = {"tests": list(lc.TESTS), "scored": list(lc.SCORED), "nearby": list(lc.NEARBY)}
    pol = json.load(open(K.rp(a.policy)))
    if not pol.get("bases"):
        sys.exit("REFUSED: the policy has no approved base (root must approve a reviewed, qualified successor first)")
    files = {}
    for f in PKGF + V2F + DECODE + a.extra_file:
        files[f] = K.md5_file(K.rp(f))
    fxdir = os.path.join(K.rp(K.PKG), "fixtures")
    for f in sorted(os.listdir(fxdir)):
        if f.endswith(".py"):
            files[f"{K.PKG}/fixtures/{f}"] = K.md5_file(os.path.join(fxdir, f))
    exp_b = None
    for bm, ent in pol["bases"].items():
        K.validate_qualification(ent["qualification"]["path"], ent["qualification"]["md5"], bm)
        files[ent["path"]] = bm
        files[ent["qualification"]["path"]] = ent["qualification"]["md5"]
        files[ent["expect"]["path"]] = ent["expect"]["md5"]
        exp_b = ent["expect"]
    # B expect derived from the (single) approved base's expect; written next to the contract and pinned
    ea = json.load(open(K.rp(exp_b["path"])))
    eb_path = a.out + ".expect_B.json"
    with open(eb_path, "x") as f:
        json.dump(K.derive_expect_b(ea), f, indent=1, sort_keys=True)
    eb_rel = os.path.relpath(eb_path, K.ROOT) if not os.path.isabs(a.out) else eb_path
    files[eb_rel] = K.md5_file(eb_path)
    prm = params(lists["tests"], lists["scored"], lists["nearby"])
    if a.param_override:
        if os.environ.get("K3_TEST") != "1":
            sys.exit("REFUSED: --param-override exists only in K3_TEST=1 mode")
        def merge(d, o):
            for k, v in o.items():
                if isinstance(v, dict) and isinstance(d.get(k), dict):
                    merge(d[k], v)
                else:
                    d[k] = v
        merge(prm, json.loads(a.param_override))
    c = {"schema": "k3-contract-v2", "prereg": {"path": a.prereg, "md5": K.md5_file(K.rp(a.prereg))},
         "policy": {"path": a.policy, "md5": K.md5_file(K.rp(a.policy))}, "files": files,
         "params": prm,
         "expect": {"kperm3": {"path": eb_rel, "md5": K.md5_file(eb_path)}}}
    with open(a.out, "x") as f:
        json.dump(c, f, indent=1, sort_keys=True)
    print(f"contract {a.out}\ncontract md5 (EXTERNAL ANCHOR): {K.md5_file(a.out)}\nclosure files: {len(files)}")


if __name__ == "__main__":
    main()
