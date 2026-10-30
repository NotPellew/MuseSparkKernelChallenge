#!/usr/bin/env python3
"""Negative and end-to-end tests of rehearse.py against a FAKE sglang.launch_server (no GPU, no SGLang).

  python3 serving/rehearsal_2026-10-30/test_rehearse.py      # prints TEST_REHEARSE OK (n cases)
The fake server (written to a temp package) speaks the endpoints rehearse.py uses (/health_generate, streaming
/generate, /flush_cache, /start_profile writing a synthetic torch trace) and prints [fast-moe] lines; FAKE_MODE picks
a failure. Every failure must give a non-zero exit AND a result.json with ok=false, written once, with the reason.
"""
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rehearse  # noqa: E402
from test_offline import fake_trace  # noqa: E402

FAKE = r'''
import argparse, json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.environ["RH_TEST_HERE"])
from test_offline import fake_trace
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int); ap.add_argument("--model-path")
a, _ = ap.parse_known_args()
mode = os.environ.get("FAKE_MODE", "ok")
layers = json.load(open(os.path.join(a.model_path, "config.json")))["num_hidden_layers"]
layout = "split" if mode == "wronglayout" else os.environ.get("SGLANG_MUSE_SPARK_FAST_MOE_LAYOUT", "wgs")
fast = os.environ.get("SGLANG_ENABLE_MUSE_SPARK_FAST_MOE", "1") != "0" and os.environ.get("FAKE_ARM_STOCK") != "1"
if mode == "die":
    print("Traceback: fake crash", flush=True); sys.exit(1)
if mode == "hang":
    child = os.fork()
    while True:
        time.sleep(1)
for i in range(layers):
    if fast and not (mode == "fallback" and i == 3):
        print(f"[fast-moe] experts@0: fast path, layout={layout}, build {5.0 if i == 0 else 0.0:.1f}s, total {6.0 if i == 0 else 1.0:.1f}s, copies 0.8438 GiB, self-test T8:1e-3", flush=True)
    elif fast:
        print("[fast-moe] experts@0: stock Marlin (RuntimeError: injected)", flush=True)
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def _ok(self, body=b"", ctype="text/plain"):
        self.send_response(200); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self): self._ok()
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); req = json.loads(self.rfile.read(n) or b"{}")
        if self.path.startswith("/flush_cache"):  # the real server refuses without ?timeout= right after a turn (0673)
            if "timeout=" not in self.path or mode == "flushfail":
                body = b"Cache not flushed because there are pending requests. #queue-req: 0, #running-req: 16"
                self.send_response(400); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
            return self._ok(b"Cache flushed.\nPlease check backend logs for more details.\n")
        if self.path.startswith("/generate"):
            if mode == "gen400":
                body = json.dumps({"error": "invalid type: string, expected BoolOrList"}).encode()
                self.send_response(400); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
            ids = [(sum(req["input_ids"]) + k) % 1000 for k in range(220)]
            if mode == "short":
                ids = ids[:219]
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for j in range(0, len(ids), 20):
                time.sleep(0.002)
                meta = {"completion_tokens": min(j + 20, len(ids)), "spec_verify_ct": 110, "spec_accept_length": 2.0}
                if req.get("return_logprob"):  # like tokenizer_manager: (logprob, token id, None), a delta per chunk
                    lo = 0 if mode == "lpcum" else j
                    lp = [[-1.0 - k / 1000, ids[k], None] for k in range(lo, min(j + 20, len(ids)))]
                    if mode == "lpbad" and j == 40:
                        lp = lp[:-1]
                    meta["output_token_logprobs"] = lp
                self.wfile.write(b"data: " + json.dumps({"output_ids": ids[j:j + 20], "meta_info": meta}).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n"); return
        if self.path.startswith("/start_profile"):
            if mode != "notrace":
                pid = req["profile_id"]
                out_dir = "/tmp/elsewhere_rh" if mode == "wrongdir" else req["output_dir"]
                def write():  # like SGLang: relative paths resolve against the server's cwd (rehearse starts it in /tmp)
                    time.sleep(0.5)
                    os.makedirs(out_dir, exist_ok=True)
                    fake_trace(os.path.join(out_dir, f"{req['profile_prefix']}-{pid}-TP-0.trace.json.gz"))
                    print(f"[fake] Profiling done. Traces are saved to: {out_dir}", flush=True)
                threading.Thread(target=write).start()
            if mode == "profile_error":
                self.send_response(500); self.end_headers(); return
        self._ok()
ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
'''


def setup(tmp):
    pkg = os.path.join(tmp, "fakepkg", "sglang")
    os.makedirs(pkg)
    open(os.path.join(pkg, "__init__.py"), "w").close()
    open(os.path.join(pkg, "launch_server.py"), "w").write(FAKE)
    for name, layers in (("m62", 62), ("m2", 2)):
        os.makedirs(os.path.join(tmp, name))
        json.dump({"num_hidden_layers": layers}, open(os.path.join(tmp, name, "config.json"), "w"))
    return os.path.join(tmp, "fakepkg")


PORTS = iter(range(31900, 31999))


def run_arm(tmp, pp, arm, mode, model="m62", extra=(), port=None, timeout=180, env_extra=None, rungs=("--rungs", "1,2", "--turns", "3", "--profile-rungs", "2", "--repeat-rung", "2"), rel_out=False):
    port = port or next(PORTS)
    env = dict(os.environ, RH_TEST_PYTHONPATH=pp, RH_TEST_HERE=HERE, FAKE_MODE=mode)
    env.update(env_extra or {})
    env = {k: v for k, v in env.items() if v is not None}
    if arm in ("stock", "image"):
        env["FAKE_ARM_STOCK"] = "1"
    out = os.path.join(tmp, f"out_{arm}_{mode}{'_rel' if rel_out else ''}")
    out_arg = os.path.relpath(out, tmp) if rel_out else out  # rel_out: like jobs.sh, a repo-relative --out
    cmd = [sys.executable, os.path.join(HERE, "rehearse.py"), "--model", os.path.join(tmp, model), "--arm", arm,
           *rungs, "--prompt", "64", "--out", out_arg, "--port", str(port), "--startup-timeout", "20", "--trace-wait", "15", *extra]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, cwd=tmp if rel_out else None)
    found = glob.glob(os.path.join(out, "*", "result.json"))  # <arm> or <arm>.<tag>
    assert len(found) == 1, found
    res = json.load(open(found[0]))
    return p.returncode, res, p.stdout + p.stderr


def no_listener(port):
    import socket
    s = socket.socket()
    try:
        return s.connect_ex(("127.0.0.1", port)) != 0
    finally:
        s.close()


def main():
    n = 0
    tmp = tempfile.mkdtemp(prefix="rh_reh_")
    pp = setup(tmp)

    def expect(label, cond, info=""):
        nonlocal n
        n += 1
        assert cond, f"{label}: {info}"
        print(f"  ok  {label}")

    try:
        # pure validate()
        base = {"n_fast": 62, "n_fallback": 0, "fast_layouts": ["wgs"], "repeat": [], "rungs": []}
        expect("validate: complete ourswgs arm -> no errors",
               rehearse.validate(base, arm="ourswgs", expected_layers=62, rungs=[], turns=3, repeat=[], passes=1) == [])
        e = rehearse.validate(dict(base, n_fast=61, n_fallback=1), arm="ourswgs", expected_layers=62, rungs=[], turns=3,
                              repeat=[], passes=1)
        expect("validate: 61 fast + 1 fallback -> 2 errors", len(e) == 2, e)
        e = rehearse.validate(dict(base, fast_layouts=["split"]), arm="ourswgs", expected_layers=62, rungs=[], turns=3,
                              repeat=[], passes=1)
        expect("validate: ourswgs in layout split -> error", len(e) == 1, e)
        e = rehearse.validate(dict(base, n_fast=0, fast_layouts=[]), arm="stock", expected_layers=62, rungs=[1], turns=3,
                              repeat=[16], passes=1)
        expect("validate: stock arm missing rung + repeat -> errors", len(e) == 2, e)
        e = rehearse.validate(base, arm="stock", expected_layers=62, rungs=[], turns=3, repeat=[], passes=1)
        expect("validate: stock arm with fast layers -> error", len(e) == 1, e)
        # parse_log
        log = ("x [fast-moe] experts@0: fast path, layout=wgs, build 9.5s, total 11.0s, copies 0.8438 GiB, self-test T8:1e-3\n"
               "y [fast-moe] experts@0: stock Marlin (group_size 32 != 16)\n")
        pl = rehearse.parse_log(log)
        expect("parse_log: counts / layout / times / copies",
               (pl["n_fast"], pl["n_fallback"], pl["fast_layouts"], pl["fast_build_s"], pl["fast_copies_gib"])
               == (1, 1, ["wgs"], [9.5], [0.8438]), pl)
        # check_traces
        expect("check_traces: zero files -> error", rehearse.check_traces({"a_p0_c16": []}) != [])
        good = os.path.join(tmp, "good.trace.json.gz")
        fake_trace(good)
        expect("check_traces: one good file -> ok", rehearse.check_traces({"a_p0_c16": [good]}) == [])
        few = os.path.join(tmp, "few.trace.json.gz")
        fake_trace(few, steps=3)
        expect("check_traces: 2 steps -> error", rehearse.check_traces({"a_p0_c16": [few]}) != [])
        expect("check_traces: two files -> error", rehearse.check_traces({"a_p0_c16": [good, few]}) != [])
        # start_server: a server that never gets healthy is killed with its whole group
        holder = {}
        hang = [sys.executable, "-c", "import os, time\nos.fork()\nwhile True: time.sleep(1)"]
        t0 = time.time()
        try:
            rehearse.start_server(hang, dict(os.environ), os.path.join(tmp, "hang.log"), "http://127.0.0.1:31879", 3, holder)
            raised = False
        except RuntimeError:
            raised = True
        pg = holder["p"].pid
        time.sleep(0.5)
        try:
            os.killpg(pg, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        expect("start_server: timeout raises and kills the process group (incl. forked child)",
               raised and not alive and time.time() - t0 < 120, f"raised={raised} alive={alive}")
        # end to end with the fake server
        rc, res, out = run_arm(tmp, pp, "ourswgs", "ok")
        expect("e2e ourswgs ok -> rc 0, ok true, 62/62, traces 1",
               rc == 0 and res["ok"] and res["n_fast"] == 62 and len(res["traces"]["ourswgs_p0_c2"]) == 1, out[-800:])
        rc, res, out = run_arm(tmp, pp, "ourswgs", "fallback")
        expect("e2e ourswgs one fallback layer -> rc 3, ok false, error stored",
               rc == 3 and res["ok"] is False and res["rc"] == 3 and "fell back" in (res["error"] or ""), out[-800:])
        rc, res, out = run_arm(tmp, pp, "ourswgs", "wronglayout")
        expect("e2e ourswgs arm sees layout split -> rc 3", rc == 3 and not res["ok"], out[-600:])
        rc, res, out = run_arm(tmp, pp, "ours", "ok")
        expect("e2e ours arm runs layout split (env) -> rc 0", rc == 0 and res["fast_layouts"] == ["split"], out[-600:])
        rc, res, out = run_arm(tmp, pp, "stock", "ok")
        expect("e2e stock ok -> rc 0", rc == 0 and res["ok"] and res["n_fast"] == 0, out[-600:])
        rc, res, out = run_arm(tmp, pp, "ourswgs", "notrace")
        expect("e2e no trace written -> rc 1, ok false", rc == 1 and not res["ok"] and "trace" in res["error"], out[-600:])
        rc, res, out = run_arm(tmp, pp, "ourswgs", "profile_error")
        expect("e2e /start_profile HTTP 500 -> rc 1", rc == 1 and not res["ok"] and "start_profile" in res["error"], out[-600:])
        rc, res, out = run_arm(tmp, pp, "ourswgs", "short")
        expect("e2e 219-token turn -> rc 1", rc == 1 and not res["ok"] and "not 220" in res["error"], out[-600:])
        rc, res, out = run_arm(tmp, pp, "ourswgs", "die")
        expect("e2e server dies at start -> rc 1", rc == 1 and not res["ok"] and "exited" in res["error"], out[-600:])
        rc, res, out = run_arm(tmp, pp, "ourswgs", "hang", extra=("--startup-timeout", "4"), port=31878)
        expect("e2e server never healthy -> rc 1, killed, port free",
               rc == 1 and not res["ok"] and "not healthy" in res["error"] and no_listener(31878), out[-600:])
        rc, res, out = run_arm(tmp, pp, "ourswgs", "hang", extra=("--startup-timeout", "60", "--deadline", "4"), port=31876)
        expect("e2e whole-arm deadline -> rc 5, ok false", rc == 5 and not res["ok"] and "deadline" in res["error"], out[-600:])
        det_rungs = ("--rungs", "4,16", "--turns", "2", "--passes", "2", "--logprob")
        rc, res, out = run_arm(tmp, pp, "image", "ok", model="m2", rungs=det_rungs, extra=("--tag", "s0"))
        lps = [len(o["logprobs"]) for r in res["rungs"] for t in r["turns"] for o in t["outs"]] if rc == 0 else []
        expect("e2e det-style image arm: 2 passes with /flush_cache?timeout= between, logprobs 220 each -> rc 0",
               rc == 0 and len(res["rungs"]) == 4 and set(lps) == {220}, out[-800:])
        rc, res, out = run_arm(tmp, pp, "image", "lpcum", model="m2", rungs=det_rungs, extra=("--tag", "s0"))
        expect("e2e cumulative logprob lists also give 220 each -> rc 0",
               rc == 0 and {len(o["logprobs"]) for r in res["rungs"] for t in r["turns"] for o in t["outs"]} == {220}, out[-600:])
        rc, res, out = run_arm(tmp, pp, "image", "lpbad", model="m2", rungs=det_rungs, extra=("--tag", "s0"))
        expect("e2e a dropped logprob entry -> rc 1, named", rc == 1 and not res["ok"] and "logprobs" in res["error"], out[-600:])
        rc, res, out = run_arm(tmp, pp, "image", "flushfail", model="m2", rungs=det_rungs, extra=("--tag", "s0"))
        expect("e2e /flush_cache refused -> rc 1 with the server's message",
               rc == 1 and "Cache not flushed because there are pending requests" in res["error"], out[-600:])
        rc, res, out = run_arm(tmp, pp, "ourswgs", "gen400")
        expect("e2e /generate HTTP 400 -> rc 1 with the response body",
               rc == 1 and "HTTP 400" in res["error"] and "BoolOrList" in res["error"], out[-600:])
        notree = os.path.join(tmp, "notree")
        os.makedirs(notree)
        t0 = time.time()
        rc, res, out = run_arm(tmp, pp, "ourswgs", "ok", env_extra={"RH_TEST_PYTHONPATH": None, "RH_TREE": notree})
        expect("e2e RH_TREE without the bundled Rust TreeCore -> rc 1 before any launch",
               rc == 1 and "no bundled Rust TreeCore" in res["error"] and "startup_s" not in res and time.time() - t0 < 60, out[-600:])
        rc, res, out = run_arm(tmp, pp, "ourswgs", "ok", rel_out=True, extra=("--prewarm",))
        expect("e2e relative --out (window 3: 0 traces): traces found, prewarm recorded -> rc 0",
               rc == 0 and len(res["traces"]["ourswgs_p0_c2"]) == 1 and os.path.isabs(res["traces"]["ourswgs_p0_c2"][0])
               and res.get("prewarm_gb", 0) > 0 and res["startup_phases"].get("fast_moe_prepare_s") is not None, out[-800:])
        rc, res, out = run_arm(tmp, pp, "ourswgs", "wrongdir")
        expect("e2e server saves traces elsewhere -> rc 1 naming the directory",
               rc == 1 and "/tmp/elsewhere_rh" in (res["error"] or ""), out[-600:])
        rc, res, out = run_arm(tmp, pp, "ourswgs", "ok", model="m2")
        expect("e2e 2-layer model: expected_layers from config (2/2) -> rc 0", rc == 0 and res["n_fast"] == 2, out[-600:])
    finally:
        subprocess.run(["pkill", "-f", f"sglang.launch_server --model-path {tmp}"], check=False)
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree("/tmp/elsewhere_rh", ignore_errors=True)
    print(f"TEST_REHEARSE OK ({n} cases)")


if __name__ == "__main__":
    main()
