#!/usr/bin/env python3
"""KPERM3 gate runner v2: ONE process = prepare + final-state policy gate + all checks of one stage + re-gate + closure re-check.
This is the same-process boundary of review finding F4: every case / soak / sanitizer shape runs in the process whose FINAL prepared
state was just gated, and the state is re-taken (and must be identical, with no late extension builds or threads) after every
capture/execution point and at the end.

  python3 runner.py --mode warm|check|badscale|soak|change|san|san_control --role base|kperm3 --cand C.py --cand-md5 M
        --contract K.json --contract-md5 M --launch L.json --launch-digest D --out RESULT.json [--timeout S] [--env production]

Exit 0 only if the result file says ok; 3 otherwise (INVALID or FAIL).  A result written by a TEST environment carries test_only=true
and is rejected by the launchers unless they run in K3_TEST mode.
"""
import argparse
import contextlib
import importlib.util
import io
import json
import math
import os
import signal
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import k3lib as K  # noqa: E402

TS = (1, 2, 3, 5, 8, 12, 16, 32, 64, 128, 256)


class Tee(io.TextIOBase):
    def __init__(self, real):
        self.real, self.buf = real, []

    def write(self, s):
        self.buf.append(s)
        return self.real.write(s)

    def flush(self):
        self.real.flush()


class ProdEnv:
    test_only = False

    def __init__(self, contract):
        sys.path.insert(0, K.rp("problems/decode_layer"))
        import local_check as lc
        import reference
        import torch
        self.torch, self.lc, self.ref = torch, lc, reference
        P = contract["params"]
        self.scored = list(lc.SCORED)
        self.scored_expected = list(P["scored"])
        self.tests, self.nearby = list(lc.TESTS), list(lc.NEARBY)
        if self.tests != P["tests"] or self.nearby != P["nearby"]:
            raise K.Invalid("local_check TESTS/NEARBY differ from the sealed lists")
        self.change_shapes = list(P["change_shapes"])
        self.change_keys = tuple(P["change_keys"])

    def load_module(self, path):
        return self.lc.load_module(path)

    def weights(self):
        return self.ref.generate_weights(self.ref.WEIGHTS_SEED)

    def parse_case(self, text, seed):
        return self.lc.parse_case(text, seed)

    def make_data(self, case, weights):
        return self.lc.make_data(case, weights)

    def check(self, mod, st, case, weights):
        return self.lc.check(mod, st, case, weights)

    def graph_check(self, mod, st, case, weights):
        ok, msg, _ = self.lc.graph_check(mod, st, case, weights, False)
        return ok, msg

    def ref_check(self, data, out, weights):
        return self.ref.check_implementation(data, self.ref.collect(data, out), weights)

    def kv_of(self, data):
        r, t = self.ref, self.torch
        slots = r.new_slots(data)
        hkv = r.HKV, r.HEAD_DIM
        return data["k_cache"].view(-1, *hkv)[slots].clone(), data["v_cache"].view(-1, *hkv)[slots].clone()

    def set_bad_scales(self, weights):
        t = self.torch
        b = weights["w13_sf"].view(t.uint8)
        n = b.shape[0]
        for e in range(n):                       # EVERY expert: its row-0 / block-0 scale outside the PRMT-exact range [0x08, 0x7E]
            b[e].view(-1)[0] = 0x07 if e % 2 == 0 else 0x80   # lower edge - 1 (even experts), first value above the upper edge (odd)
        return {"experts": n, "values": ["0x07", "0x80"]}


def load_env(spec, contract):
    if spec == "production":
        return ProdEnv(contract)
    if spec.startswith("fake:"):
        if os.environ.get("K3_TEST") != "1":
            raise K.Invalid("fake environments exist only in K3_TEST=1 mode")
        s = importlib.util.spec_from_file_location("k3_fake_env", spec[5:])
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
        e = m.FakeEnv(contract)
        e.test_only = True
        return e
    raise K.Invalid(f"unknown env {spec}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("mode", "role", "cand", "cand-md5", "contract", "contract-md5", "launch", "launch-digest", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--timeout", type=int, default=3000)
    ap.add_argument("--env", default="production")
    ap.add_argument("--variant", default="normal")
    a = ap.parse_args(argv)
    res = {"mode": a.mode, "role": a.role, "ok": False, "why": [], "cand": a.cand, "cand_md5": getattr(a, "cand_md5"),
           "variant": a.variant, "t_start": time.time(), "test_only": False}
    written = [False]

    def finish(ok, why=None, code=None):
        if why:
            res["why"] = (res["why"] + why) if isinstance(why, list) else res["why"] + [why]
        res["ok"] = bool(ok) and not res["why"]
        res["t_end"] = time.time()
        if not written[0]:
            written[0] = True
            K.write_json(a.out, K.seal_receipt(res))
        print(f"RUNNER {a.mode} {a.role} {a.variant} {'OK' if res['ok'] else 'INVALID/FAIL: ' + '; '.join(res['why'])[:300]}", flush=True)
        os._exit(0 if res["ok"] else 3)

    def on_alarm(sig, frm):
        finish(False, f"stage timeout {a.timeout}s (killed by the child's own alarm)")

    signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(a.timeout)
    try:
        contract = K.load_contract(a.contract, getattr(a, "contract_md5"))
        launch = json.load(open(a.launch))
        if K.digest({k: v for k, v in launch.items() if k != "digest"}) != getattr(a, "launch_digest") or launch.get("digest") != getattr(a, "launch_digest"):
            raise K.Invalid("launch manifest digest mismatch")
        if launch["contract_md5"] != getattr(a, "contract_md5") or a.cand not in (launch["A"], launch["B"]):
            raise K.Invalid("launch manifest identities")
        if K.md5_file(K.rp(a.cand)) != getattr(a, "cand_md5") or {launch["A"]: launch["A_md5"], launch["B"]: launch["B_md5"]}[a.cand] != a.cand_md5:
            raise K.Invalid("stage candidate md5 != launch manifest")
        if (a.role == "base") != (a.cand == launch["A"]):
            raise K.Invalid("role / candidate mismatch")
        dyn = {launch["A"]: launch["A_md5"], launch["B"]: launch["B_md5"]}
        res["closure_files_before"] = K.require_closure(contract, dyn, "pre-load closure")   # BEFORE any import of the candidate
        res.update({"contract_md5": a.contract_md5, "launch_digest": a.launch_digest})
        env = load_env(a.env, contract)
        res["test_only"] = bool(getattr(env, "test_only", False))
        P = contract["params"]
        if a.mode in ("san_control_clean", "san_control_bad", "san_control_syncbad"):
            import ctypes
            import shutil
            import subprocess
            import tempfile
            src = ('#include <cuda_runtime.h>\n__global__ void moe_fused_canary(int* p, long long off, int mode) {\n'
                   '  if (mode == 2) { if (threadIdx.x < 16) __syncthreads(); }\n  if (threadIdx.x == 0) p[off] = 1;\n}\n'
                   'extern "C" int run(long long off, int mode) { int* p; cudaMalloc(&p, 256); cudaMemset(p, 0, 256);\n'
                   '  moe_fused_canary<<<1, 32>>>(p, off, mode); cudaError_t e = cudaDeviceSynchronize(); cudaFree(p); return (int)e; }\n')
            d = tempfile.mkdtemp(prefix="k3_canary_")
            nvcc = os.environ.get("K3_NVCC") or shutil.which("nvcc")
            if not nvcc:
                raise K.Invalid("nvcc not found for the sanitizer canary")
            open(d + "/c.cu", "w").write(src)
            arch = os.environ.get("K3_CANARY_ARCH", "-arch=native")
            rr = subprocess.run([nvcc, "-O1", "-shared", "-Xcompiler", "-fPIC", arch, "-o", d + "/c.so", d + "/c.cu"], capture_output=True, text=True)
            if rr.returncode:
                raise K.Invalid(f"canary compile failed: {rr.stderr[-200:]}")
            lib = ctypes.CDLL(d + "/c.so")
            mode = {"san_control_clean": 0, "san_control_bad": 1, "san_control_syncbad": 2}[a.mode]
            rcode = lib.run(ctypes.c_longlong(4_000_000 if mode == 1 else 0), ctypes.c_int(mode))   # mode 1: 16 MB past a 256 B allocation; 2: divergent barrier
            res["control"] = a.mode
            res["cuda_status"] = int(rcode)
            res["closure_files_after"] = K.require_closure(contract, dyn, "post-run closure")
            finish(True)
        guard = K.LoadGuard()
        guard.install()
        expect = json.load(open(K.rp(launch["expect"][a.role]["path"])))
        if K.md5_file(K.rp(launch["expect"][a.role]["path"])) != launch["expect"][a.role]["md5"]:
            raise K.Invalid("expect file md5")
        K.validate_expect(expect, f"expect[{a.role}]")
        exp = K.expect_for_variant(expect, "badscale" if a.mode == "badscale" else "normal")
        torch = env.torch if hasattr(env, "torch") else __import__("torch")
        try:
            res["runtime"] = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
                              "gpu": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0))}
        except Exception as e:  # noqa: BLE001
            res["runtime"] = {"error": str(e)[:100]}
        mod = env.load_module(a.cand)
        weights = env.weights()
        if a.mode == "badscale":
            res["bad_scale_injection"] = env.set_bad_scales(weights)
        trimmed = []
        if a.mode in ("san",):
            for nm in P["sanitizer"]["trim"]:
                if hasattr(mod, nm):
                    setattr(mod, nm, lambda *x, **y: None)
                    trimmed.append(nm)
            res["diagnostic_trimmed_prepare"] = trimmed
            res["production_valid"] = False
        to, te = Tee(sys.stdout), Tee(sys.stderr)
        guard.begin_prepare()
        t0 = time.time()
        with contextlib.redirect_stdout(to), contextlib.redirect_stderr(te):
            st = mod.prepare({k: v.clone() for k, v in weights.items()})
            torch.cuda.synchronize()
        dt = time.time() - t0
        guard.arm()
        plog = "".join(to.buf + te.buf)
        res["prepare_s"] = dt
        rec0 = K.receipt_of(st, mod, TS)
        why = K.gate_state(rec0, exp, plog, dt) if not trimmed else K.gate_state(rec0, {**exp, "phase_max_s": {}, "prepare_max_s": 1e9}, plog, dt)
        late = guard.late()
        if late["late_loads"] or late["late_threads"]:
            why.append(f"late compiler activity after prepare: {late}")
        res["receipt_first"] = {k: rec0[k] for k in list(exp["state"]) + ["moe_build_of"] if k in rec0}
        if why:
            finish(False, [f"final-state policy (after prepare): {w}" for w in why])
        gated_keys = list(exp["state"]) + ["moe_build_of"]

        def gate_point(tag):
            r2 = K.receipt_of(st, mod, TS)
            bad = [k for k in gated_keys if r2.get(k) != rec0.get(k)]
            lt = guard.late()
            w = []
            if bad:
                w.append(f"final state changed at '{tag}': {bad}")
            if lt["late_loads"] or lt["late_threads"]:
                w.append(f"late compiler activity at '{tag}': {lt}")
            if w:
                raise K.Invalid("; ".join(w))
            res["gate_points"] = res.get("gate_points", 0) + 1

        if getattr(mod, "_check_guards", None) is None:
            res["check_guards_present"] = False
        # host-launch counters on the MoE extension objects (instrumentation-coverage evidence for the sanitizer stage)
        launches = {"n": 0}
        if a.mode in ("san", "san_cases"):
            for nm_, m in list(sys.modules.items()):
                if P["build"]["name_substr"] not in nm_:
                    continue
                f = getattr(m, "okc_run", None)
                if f is not None and not getattr(f, "_k3w", False):
                    def mk(f=f):
                        def w(*x, **y):
                            launches["n"] += 1
                            return f(*x, **y)
                        w._k3w = True
                        return w
                    try:
                        setattr(m, "okc_run", mk())
                    except Exception as e:  # noqa: BLE001
                        res["why"].append(f"cannot wrap okc_run for launch counting: {e}")
        cases = []
        if a.mode == "warm":
            cases = [P["tests"][0]]
        elif a.mode == "check":
            cases = list(P["check_cases"])
        elif a.mode == "badscale":
            cases = list(P["badscale_cases"])
        elif a.mode == "san":
            cases = list(P["sanitizer"]["cases"])
        if a.mode in ("warm", "check", "badscale", "san"):
            per = []
            for i, text in enumerate(cases):
                case = env.parse_case(text, 900 + i)
                n0 = launches["n"]
                ok, msg = env.check(mod, st, case, weights)
                gok, gmsg = (True, "") if a.mode == "san" else env.graph_check(mod, st, case, weights)
                gate_point(f"case {i}")
                if not (isinstance(ok, bool) or isinstance(ok, int)) or not (isinstance(gok, bool) or isinstance(gok, int)):
                    raise K.Invalid(f"case {i}: non-boolean check result")
                row = {"i": i, "case": text, "eager_ok": bool(ok), "graph_ok": bool(gok), "msg": str(msg)[:160], "gmsg": str(gmsg)[:160]}
                if a.mode == "san":
                    row["moe_launches"] = launches["n"] - n0
                    if row["moe_launches"] < 1:
                        res["why"].append(f"san case {i}: no MoE launch observed (sanitizer coverage)")
                    row["T"] = K_T(text)
                per.append(row)
                print(f"  {'OK ' if ok and gok else 'BAD'} {text}: {msg} | graph {gmsg}", flush=True)
                if not (ok and gok):
                    res["why"].append(f"case {i} '{text}' eager={ok} graph={gok}")
                torch.cuda.empty_cache()
            res["cases"] = per
            if a.mode in ("check", "badscale", "san") and len(per) != len(cases):
                res["why"].append("incomplete case coverage")
            if a.mode == "san":
                tcov = sorted({r["T"] for r in per})
                res["T_covered"] = tcov
                miss = [t for t in P["sanitizer"]["expected_T"] if t not in tcov]
                if miss:
                    res["why"].append(f"sanitizer cases do not cover T {miss}")
                res["moe_launches_total"] = launches["n"]
        elif a.mode == "soak":
            from soak2 import run_q_arm, Invalid as SI
            try:
                res["soak"] = run_q_arm(env, mod, st, weights, dict(P["soak"]), gate_point)
            except SI as e:
                raise K.Invalid(str(e))
            bad = sum(s["bad"] for s in res["soak"]["shapes"]) + res["soak"]["interleaved"]["bad"]
            if bad:
                res["why"].append(f"{bad} queued replays failed the comparison")
        elif a.mode == "change":
            from soak2 import run_c_arm, Invalid as SI
            try:
                res["change"] = run_c_arm(env, mod, st, weights, dict(P["change"]), gate_point)
            except SI as e:
                raise K.Invalid(str(e))
            bad = sum(s["bad"] for s in res["change"]["shapes"])
            if bad:
                res["why"].append(f"{bad} changing-input queued replays failed the comparison")
        elif a.mode == "san_control":
            pass
        else:
            raise K.Invalid(f"unknown mode {a.mode}")
        cg = getattr(mod, "_check_guards", None)
        if cg is not None:
            try:
                cg()
                res["check_guards"] = "ok"
            except Exception as e:  # noqa: BLE001
                res["why"].append(f"_check_guards: {e}")
        gate_point("end")
        fin = K.gate_state(K.receipt_of(st, mod, TS), exp, plog, dt) if not trimmed else []
        if fin:
            res["why"] += [f"final-state policy (end): {w}" for w in fin]
        res["ext_modules"] = [{"name": n, "file": getattr(m, "__file__", None)} for n, m in sorted(sys.modules.items())
                              if getattr(m, "__file__", None) and str(m.__file__).endswith(".so") and "moe_w4a16" in n]
        res["closure_files_after"] = K.require_closure(contract, dyn, "post-run closure")
        finish(True)
    except K.Invalid as e:
        finish(False, f"INVALID: {e}")
    except Exception as e:  # noqa: BLE001
        res["traceback"] = traceback.format_exc()[-1500:]
        finish(False, f"INVALID: unexpected {type(e).__name__}: {str(e)[:200]}")


def K_T(text):
    import re
    b = int(re.search(r"batch (\d+)", text).group(1))
    q = re.search(r"q_len (\d+)", text)
    return b * (int(q.group(1)) if q else 1)


if __name__ == "__main__":
    main()
