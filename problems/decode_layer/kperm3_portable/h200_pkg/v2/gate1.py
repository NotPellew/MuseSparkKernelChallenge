#!/usr/bin/env python3
"""KPERM3 GATE 1 v2 (root-run on the H200; correctness / pack / decode / build; NOT timing, NOT a speed verdict).

  python3 gate1.py --contract RELEASE_CONTRACT.json --contract-md5 <externally anchored> --cand B.py --base A.py --out FRESH_DIR

Order (a failure anywhere = INVALID, exit 3, one terminal line):
  0 contract md5 + full closure; candidate admissibility (role manifest, approved base + qualification, candidate-policy regeneration);
    expect files bound to the policy / derived B expect; fresh out dir; one launch manifest (digest)
  1 warm-up A then B (mandatory fail-stop, untimed, same stage runner)
  2 CPU layout checks (check_cpu.py, 28 rows, 0 failures)
  3 normal-state full check A and B: prepare -> final-state policy gate -> 32 cases eager+graph, state re-gated after EVERY case
  4 badscale (exact-fallback) state A and B: same, 4 shapes, fallback policy from the expect variants
  5 build receipt from the modules each process actually loaded (spill == 0 by SASS)
  6 sealed gate1_receipt.json; closure re-checked before every stage and at the end
Total and per-stage timeouts from the contract; timeout kills the process group.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import k3lib as K  # noqa: E402
import launchlib as L  # noqa: E402
import build_receipt2 as BR  # noqa: E402

TAG = "KPERM3_GATE1" + (" TEST-ONLY" if L.TEST else "")


def main():
    ap = argparse.ArgumentParser()
    for k in ("contract", "contract-md5", "cand", "base", "out"):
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
    n = K.require_closure(C, None, "gate1 start")
    own = os.path.relpath(os.path.abspath(__file__), K.ROOT)
    K.must_have(C, [own.replace(os.sep, "/"), f"{K.PKG}/h200_pkg/v2/k3lib.py", f"{K.PKG}/h200_pkg/v2/runner.py", f"{K.PKG}/h200_pkg/v2/launchlib.py",
                    f"{K.PKG}/h200_pkg/v2/soak2.py", f"{K.PKG}/h200_pkg/v2/build_receipt2.py", f"{K.PKG}/check_cpu.py",
                    "problems/decode_layer/local_check.py", "problems/decode_layer/reference.py", "problems/decode_layer/checks.py",
                    "problems/decode_layer/nvfp4.py"])
    if os.path.exists(a.out):
        raise K.Invalid(f"out dir exists: {a.out} (never reused)")
    os.makedirs(a.out)
    ident = K.check_candidate(a.cand, a.base, C, os.path.join(a.out, "regen"))
    expect = K.check_expects(C, ident["expect_A"])
    lp, Ld = L.make_launch(a.out, a.contract_md5, a.base, a.cand, expect)
    T, P = C["params"]["timeouts"], C["params"]
    dl = L.Deadline(T["gate1_total"])
    dyn = {Ld["A"]: Ld["A_md5"], Ld["B"]: Ld["B_md5"]}
    py = sys.executable
    runner = os.path.join(HERE, "runner.py")
    stages = {}

    def closure(tag):
        K.require_closure(C, dyn, tag)

    def stage(name, mode, role, variant, cap):
        closure(f"before {name}")
        cand, md5 = (Ld["A"], Ld["A_md5"]) if role == "base" else (Ld["B"], Ld["B_md5"])
        out = os.path.join(a.out, f"{name}.json")
        args = ["--mode", mode, "--role", role, "--cand", cand, "--cand-md5", md5, "--contract", a.contract, "--contract-md5", a.contract_md5,
                "--launch", lp, "--launch-digest", Ld["digest"], "--env", a.env, "--variant", variant]
        t0 = time.time()
        rc, to = L.run_runner(py, runner, args, out, os.path.join(a.out, f"{name}.log"), None, dl, cap)
        if to:
            raise K.Invalid(f"stage {name} timed out (killed)")
        r = L.load_result(out, {"mode": mode, "role": role, "cand_md5": md5, "variant": variant}, a.contract_md5, Ld["digest"])
        if rc != 0 or not r.get("ok"):
            raise K.Invalid(f"stage {name} rc={rc} ok={r.get('ok')}: {r.get('why')}")
        stages[name] = {"file": f"{name}.json", "digest": r["receipt_digest"], "seconds": round(time.time() - t0, 1)}
        print(f"stage {name} ok ({stages[name]['seconds']} s)", flush=True)
        return r

    # 1 warm-up, fail-stop
    stage("warm_A", "warm", "base", "normal", T["warm"])
    stage("warm_B", "warm", "kperm3", "normal", T["warm"])
    # 2 cpu
    closure("before cpu")
    cj = os.path.join(a.out, "cpu.json")
    rc, to = L.run_cmd([py, K.rp(f"{K.PKG}/check_cpu.py"), "--base", K.rp(a.base), "--base-md5", Ld["A_md5"], "--patched", K.rp(a.cand),
                        "--patched-md5", Ld["B_md5"], "--json", cj], os.path.join(a.out, "cpu.log"), dl.cap(T["cpu"]))
    if to or rc != 0 or not os.path.exists(cj):
        raise K.Invalid(f"cpu layout checks rc={rc} timeout={to}")
    cpu = json.load(open(cj))
    if cpu["failures"] != 0 or len(cpu["rows"]) != P["cpu_checks"]:
        raise K.Invalid(f"cpu layout checks: {cpu['failures']} failures, {len(cpu['rows'])} rows (want {P['cpu_checks']})")
    stages["cpu"] = {"file": "cpu.json", "digest": K.md5_file(cj)}
    # 3 normal, 4 badscale
    rA = stage("check_A", "check", "base", "normal", T["check"])
    rB = stage("check_B", "check", "kperm3", "normal", T["check"])
    stage("badscale_A", "badscale", "base", "badscale", T["badscale"])
    stage("badscale_B", "badscale", "kperm3", "badscale", T["badscale"])
    # 5 build receipt from the modules the check processes actually loaded
    closure("before build receipt")
    br = BR.analyze({"A": rA["ext_modules"], "B": rB["ext_modules"]}, P["build"], os.environ.get("K3_CUOBJDUMP") if L.TEST else None)
    brp = os.path.join(a.out, "build_receipt.json")
    K.write_json(brp, br)
    if not br["ok"]:
        raise K.Invalid(f"build receipt: {br['why']}")
    stages["build"] = {"file": "build_receipt.json", "digest": K.md5_file(brp)}
    closure("final")
    rec = K.seal_receipt({
        "schema": "k3-gate1-receipt-v2", "status": "PASS_CORRECTNESS", "test_only": L.TEST, "contract_md5": a.contract_md5,
        "launch_digest": Ld["digest"], "A_md5": Ld["A_md5"], "B_md5": Ld["B_md5"], "tool_md5": ident["tool_md5"], "diff_md5": ident["diff_md5"],
        "policy_md5": ident["policy_md5"], "qualification_md5": ident["qualification_md5"], "prereg_md5": C["prereg"]["md5"],
        "closure_files": n, "stages": stages, "seconds": round(time.time() - t_start, 1), "out": a.out})
    rp_ = os.path.join(a.out, "gate1_receipt.json")
    K.write_json(rp_, rec)
    print(f"{TAG} VERDICT PASS_CORRECTNESS B={Ld['B_md5']} A={Ld['A_md5']} contract={a.contract_md5} receipt={rp_} digest={rec['receipt_digest']} "
          f"(correctness / pack / decode / build only; no timing, no speed claim)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
