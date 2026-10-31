#!/usr/bin/env python3
"""KPERM3 GATE 2 v2 = pre-judge-check gate (root-run on the H200; correctness under stress; NOT timing, never calls okc).

  python3 gate2.py --contract K.json --contract-md5 M --cand B.py --base A.py --gate1-receipt R.json --gate1-digest D --out FRESH_DIR

Prerequisite (F3): a sealed gate1_receipt.json whose digest is given on the command line and whose identities (contract, A, B, policy,
prereg, tool) and every stage file verify.  Then, each in its own bounded process that prepares, policy-gates the FINAL state, runs,
re-gates after every capture/execution and re-checks the closure:
  * soak (strict queued replays, scored shapes x sealed REPS, queue depth SYNC, pool POOL, interleaved-T phase)       [scoped soak2.py]
  * change (genuinely queued changing-input replays, one graph)                                                       [scoped soak2.py]
  * compute-sanitizer memcheck and synccheck, `--error-exitcode 99 --kernel-name kns=moe_fused`, rc must be 0, runner result ok,
    every sealed T covered, >= 1 observed MoE launch per case; plus a positive control per tool (a canary kernel named moe_fused_*
    with a real memory / barrier error MUST yield rc 99 in this environment) and a clean canary (rc 0).
  The sanitizer shapes use the trimmed-prepare diagnostic hooks (production prepare under the sanitizer did not finish in 900 s before):
  that result is labelled diagnostic (production_valid=false) and cannot stand in for the production-path stages above.
Racecheck is not run (it does not model TMA/mbarrier ordering).
"""
import argparse
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import k3lib as K  # noqa: E402
import launchlib as L  # noqa: E402

TAG = "KPERM3_GATE2" + (" TEST-ONLY" if L.TEST else "")


def main():
    ap = argparse.ArgumentParser()
    for k in ("contract", "contract-md5", "cand", "base", "gate1-receipt", "gate1-digest", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--env", default="production")
    a = ap.parse_args()
    try:
        return run(a)
    except (K.Invalid, OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
        print(f"{TAG} VERDICT INVALID reason={type(e).__name__}: {e}", flush=True)
        return 3


def run(a):
    t_start = time.time()
    C = K.load_contract(a.contract, a.contract_md5)
    n = K.require_closure(C, None, "gate2 start")
    own = os.path.relpath(os.path.abspath(__file__), K.ROOT).replace(os.sep, "/")
    K.must_have(C, [own, f"{K.PKG}/h200_pkg/v2/k3lib.py", f"{K.PKG}/h200_pkg/v2/runner.py", f"{K.PKG}/h200_pkg/v2/launchlib.py", f"{K.PKG}/h200_pkg/v2/soak2.py",
                    "problems/decode_layer/local_check.py", "problems/decode_layer/reference.py", "problems/decode_layer/checks.py",
                    "problems/decode_layer/nvfp4.py"])
    if os.path.exists(a.out):
        raise K.Invalid(f"out dir exists: {a.out}")
    os.makedirs(a.out)
    ident = K.check_candidate(a.cand, a.base, C, os.path.join(a.out, "regen"))
    g1 = K.verify_gate1(a.gate1_receipt, a.gate1_digest, a.contract_md5, C, ident["A_md5"], ident["B_md5"], L.TEST)
    expect = K.check_expects(C, ident["expect_A"])
    lp, Ld = L.make_launch(a.out, a.contract_md5, a.base, a.cand, expect, {"gate1_digest": a.gate1_digest})
    T, P = C["params"]["timeouts"], C["params"]
    dl = L.Deadline(T["gate2_total"])
    dyn = {Ld["A"]: Ld["A_md5"], Ld["B"]: Ld["B_md5"]}
    py = sys.executable
    runner = os.path.join(HERE, "runner.py")
    stages = {}
    san_bin = (os.environ.get("K3_SANITIZER") if L.TEST else None) or shutil.which("compute-sanitizer")
    base_args = lambda mode, name: ["--mode", mode, "--role", "kperm3", "--cand", Ld["B"], "--cand-md5", Ld["B_md5"], "--contract", a.contract,
                                    "--contract-md5", a.contract_md5, "--launch", lp, "--launch-digest", Ld["digest"], "--env", a.env,
                                    "--variant", "normal"]

    def closure(tag):
        K.require_closure(C, dyn, tag)

    def stage(name, mode, cap, sanitizer=None, want_rc=0, need_result=True):
        closure(f"before {name}")
        out = os.path.join(a.out, f"{name}.json")
        t = dl.cap(cap)
        cmd = [py, runner] + base_args(mode, name) + ["--out", out, "--timeout", str(t)]
        if sanitizer:
            if not san_bin:
                raise K.Invalid("compute-sanitizer not found")
            cmd = [san_bin, "--tool", sanitizer, "--error-exitcode", "99", "--print-limit", "20", "--kernel-name", "kns=moe_fused"] + cmd
        t0 = time.time()
        rc, to = L.run_cmd(cmd, os.path.join(a.out, f"{name}.log"), t + 60)
        if to:
            raise K.Invalid(f"stage {name} timed out (killed)")
        if rc != want_rc:
            raise K.Invalid(f"stage {name}: rc {rc}, want {want_rc}")
        entry = {"seconds": round(time.time() - t0, 1), "rc": rc}
        if need_result:
            r = L.load_result(out, {"mode": mode, "role": "kperm3", "cand_md5": Ld["B_md5"]}, a.contract_md5, Ld["digest"])
            if not r.get("ok"):
                raise K.Invalid(f"stage {name}: result not ok: {r.get('why')}")
            entry.update({"file": f"{name}.json", "digest": r["receipt_digest"]})
            stages[name] = entry
            print(f"stage {name} ok ({entry['seconds']} s)", flush=True)
            return r
        stages[name] = entry
        print(f"stage {name} rc={rc} as expected ({entry['seconds']} s)", flush=True)

    stage("soak", "soak", T["soak"])
    stage("change", "change", T["change"])
    sp = C["params"]["sanitizer"]
    for tool, badmode in (("memcheck", "san_control_bad"), ("synccheck", "san_control_syncbad")):
        stage(f"{tool}_control_clean", "san_control_clean", T["san_control"], tool, 0, need_result=False)
        stage(f"{tool}_control_bad", badmode, T["san_control"], tool, 99, need_result=False)     # the error path of THIS tool must trip rc 99
        r = stage(f"{tool}_cases", "san", T["san"], tool, 0)
        if r.get("production_valid") is not False or "diagnostic_trimmed_prepare" not in r:
            raise K.Invalid("sanitizer stage must be labelled diagnostic (production_valid=false)")
        if not set(sp["expected_T"]) <= set(r["T_covered"]):
            raise K.Invalid(f"{tool}: T coverage {r['T_covered']}")
        if len(r["cases"]) != len(sp["cases"]) or r["moe_launches_total"] < len(sp["cases"]):
            raise K.Invalid(f"{tool}: case / launch coverage {len(r['cases'])} cases, {r['moe_launches_total']} MoE launches")
    closure("final")
    rec = K.seal_receipt({"schema": "k3-gate2-receipt-v2", "status": "PASS_PREJUDGE", "test_only": L.TEST, "contract_md5": a.contract_md5,
                          "launch_digest": Ld["digest"], "gate1_digest": a.gate1_digest, "A_md5": Ld["A_md5"], "B_md5": Ld["B_md5"],
                          "tool_md5": ident["tool_md5"], "policy_md5": ident["policy_md5"], "prereg_md5": C["prereg"]["md5"],
                          "closure_files": n, "stages": stages, "seconds": round(time.time() - t_start, 1), "out": a.out})
    p = os.path.join(a.out, "gate2_receipt.json")
    K.write_json(p, rec)
    print(f"{TAG} VERDICT PASS_PREJUDGE B={Ld['B_md5']} A={Ld['A_md5']} contract={a.contract_md5} receipt={p} digest={rec['receipt_digest']} "
          f"(queued soak + changing-input + sanitizers on the gated production path; NOT timing, NOT okc)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
