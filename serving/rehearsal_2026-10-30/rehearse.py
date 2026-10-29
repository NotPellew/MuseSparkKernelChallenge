#!/usr/bin/env python3
"""One arm of the single-H200 serving rehearsal: start SGLang (judge flags at TP1/EP1, DFlash drafter ON), drive
multi-turn 220-token conversations at each concurrency, profile, repeat, stop. Box only (needs the judge image).

  python3 serving/rehearsal_2026-10-30/rehearse.py --model /okc_cache/rh/shard62 --arm ourswgs \
      --rungs 1,4,16,32 --profile-rungs 1,16,32 --repeat-rung 16 --out h200/results/serving_rehearsal/shard62

Arms (the only difference between them is the environment):
  image    the image's own SGLang (/sgl-workspace, no PYTHONPATH): the stock reference
  stock    our patched tree (PYTHONPATH) with SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=0: the fallback, must equal image
  ourswgs  our patched tree, layout wgs (the port's default since 2026-10-30; one weight copy): THE candidate
  ours     our patched tree, layout split (opt-in, two weight copies; not released: does not fit the budget)
Writes <out>/<arm>[.<tag>]/: server.log, smi.csv (SM clock every 500 ms), result.json (written ONCE, after every
check: ok is true only if the exit code is 0; every turn's output ids, TTFT, decode time, verify steps, optional
logprobs), prof/ (torch profiler traces). Exit codes: 0 ok; 1 run failure (server died / unhealthy / timeout /
request error / not 220 tokens / missing or unusable profile); 3 fast-path validation (an ours arm without every
layer on the fast path in the expected layout, any fallback, or a stock arm with a fast layer); 5 deadline / signal.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TREE = os.path.join(ROOT, "serving/sglang/python")
VOCAB = 202048
SPECIAL = range(200000, 200100)  # bos/eos/pad/mask live here; keep random prompts out of them
LAYOUT_OF = {"ours": "split", "ourswgs": "wgs"}
MIN_TRACE_STEPS = 5


class Deadline(Exception):
    pass


def judge_flags(model: str, port: int) -> list:
    """serving/RULES.md's flags with --tp-size/--ep-size 1 and our paths; plus --skip-tokenizer-init (no tokenizer
    in a random checkpoint: the client sends input_ids)."""
    return ["--model-path", model, "--speculative-draft-model-path", os.path.join(model, "draft"),
            "--tp-size", "1", "--ep-size", "1", "--quantization", "modelopt_fp4", "--moe-runner-backend", "marlin",
            "--mem-fraction-static", "0.85", "--speculative-algorithm", "DFLASH", "--speculative-num-draft-tokens", "8",
            "--enable-hierarchical-cache", "--chunked-prefill-size", "16384", "--context-length", "131072",
            "--enable-cache-report", "--incremental-streaming-output", "--random-seed", "1234",
            "--max-running-requests", "32", "--cuda-graph-max-bs-decode", "32",
            "--skip-tokenizer-init", "--host", "127.0.0.1", "--port", str(port)]


def arm_env(arm: str, prof_dir: str) -> dict:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update(SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="1", SGLANG_TIMEOUT_KEEP_ALIVE="1800",
               TORCH_CUDA_ARCH_LIST="9.0a", SGLANG_TORCH_PROFILER_DIR=prof_dir)
    for k in ("SGLANG_ENABLE_MUSE_SPARK_FAST_MOE", "SGLANG_MUSE_SPARK_FAST_MOE_LAYOUT"):
        env.pop(k, None)
    if arm != "image":
        env["PYTHONPATH"] = TREE
    if os.environ.get("RH_TEST_PYTHONPATH"):  # test_rehearse.py only: a fake sglang.launch_server for every arm
        env["PYTHONPATH"] = os.environ["RH_TEST_PYTHONPATH"]
    if arm == "stock":
        env["SGLANG_ENABLE_MUSE_SPARK_FAST_MOE"] = "0"
    if arm in LAYOUT_OF:
        env["SGLANG_MUSE_SPARK_FAST_MOE_LAYOUT"] = LAYOUT_OF[arm]
    return env


def http(url: str, payload=None, timeout: float = 30.0) -> bytes:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def stream_generate(base: str, prompt: list, max_new: int, logprob: bool, timeout: float) -> dict:
    """POST /generate with stream=True; TTFT = first chunk carrying an output id (client side, like a judge)."""
    payload = {"input_ids": prompt, "stream": True, "return_logprob": logprob,
               "sampling_params": {"max_new_tokens": max_new, "ignore_eos": True, "temperature": 0.0}}
    req = urllib.request.Request(f"{base}/generate", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft, ids, lps, meta = None, [], [], {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            meta = chunk.get("meta_info", meta)
            new = chunk.get("output_ids") or []
            n_done = int(meta.get("completion_tokens", len(ids) + len(new)))
            if len(new) == n_done and len(ids) and new[:len(ids)] == ids:  # cumulative chunks
                new = new[len(ids):]
            if new and ttft is None:
                ttft = time.perf_counter() - t0
            ids.extend(new)
            if logprob:
                lp = meta.get("output_token_logprobs") or []
                if len(lp) > len(lps):  # meta lists may be cumulative or delta; keep the longest consistent view
                    lps = lp if len(lp) == len(ids) else lps + lp
    wall = time.perf_counter() - t0
    return {"ids": ids, "ttft": ttft, "wall": wall, "n": len(ids), "verify_ct": meta.get("spec_verify_ct"),
            "accept_len": meta.get("spec_accept_length"), "cached": meta.get("cached_tokens"),
            "prompt_tokens": meta.get("prompt_tokens"), "logprobs": [x[0] for x in lps] if logprob else None}


class Smi:
    def __init__(self, path: str):
        self.fh = open(path, "w")
        try:
            self.p = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used,clocks_throttle_reasons.active",
                 "--format=csv,noheader,nounits", "-lms", "500"], stdout=self.fh, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            self.p = None

    def stop(self):
        if self.p is not None:
            self.p.terminate()
            self.p.wait(10)
        self.fh.close()


def stop_server(p) -> None:
    """SIGINT the server's whole process group (scheduler / detokenizer children included), then SIGKILL."""
    if p is None or p.poll() is not None:
        return
    for sig, wait in ((signal.SIGINT, 60), (signal.SIGKILL, 30)):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        try:
            p.wait(wait)
            return
        except subprocess.TimeoutExpired:
            continue


def start_server(cmd, env, log_path, base, startup_timeout, holder: dict):
    """Launch `cmd` in its own session and wait for /health_generate. The Popen goes into holder["p"] at once, so
    the caller's cleanup always sees it; on any unsuccessful exit from here the group is killed before raising."""
    log = open(log_path, "a")
    log.write(f"# cmd={' '.join(cmd)}\n# PYTHONPATH={env.get('PYTHONPATH', '')}\n")
    log.flush()
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd="/tmp", start_new_session=True)
    holder["p"] = p
    try:
        while True:
            if p.poll() is not None:
                raise RuntimeError(f"server exited rc={p.returncode} after {time.time() - t0:.0f}s (see server.log)")
            if time.time() - t0 > startup_timeout:
                raise RuntimeError(f"server not healthy after {startup_timeout:.0f}s (killed)")
            try:
                http(f"{base}/health_generate", timeout=10)
                return time.time() - t0
            except Exception:  # noqa: BLE001
                time.sleep(3)
    except BaseException:
        stop_server(p)
        raise


def conversations(c: int, turns: int, prompt_len: int, seed: int):
    """Deterministic per (rung, conversation): every arm sends the same first prompts and the same user blocks."""
    out = []
    for i in range(c):
        rng = random.Random(seed * 1000 + c * 100 + i)
        pick = lambda n: [x if x not in SPECIAL else x - 1000 for x in (rng.randrange(VOCAB) for _ in range(n))]  # noqa: E731
        out.append({"first": pick(prompt_len), "users": [pick(48) for _ in range(turns)]})
    return out


def run_rung(base, c, turns, prompt_len, seed, profile, prof_dir, tag, logprob, timeout, results_out):
    convs = conversations(c, turns, prompt_len, seed)
    prompts = [cv["first"] for cv in convs]
    per_turn = []
    for t in range(turns):
        outs = [None] * c
        errs = []

        def one(i):
            try:
                outs[i] = stream_generate(base, prompts[i], 220, logprob, timeout)
            except Exception as exc:  # noqa: BLE001
                errs.append(f"conv {i}: {type(exc).__name__}: {exc}")
        threads = [threading.Thread(target=one, args=(i,)) for i in range(c)]
        prof_thread = None
        t0 = time.time()
        if profile and t == 1:  # profile the middle of turn 1's decode (turn 0 sets the delay)
            dec0 = sorted((o["wall"] - (o["ttft"] or 0)) for o in per_turn[0]["outs"])[c // 2]
            delay = 1.0 + 0.25 * dec0
            pid = f"{tag}_c{c}"

            def prof():
                time.sleep(delay)
                try:
                    http(f"{base}/start_profile", {"output_dir": prof_dir, "num_steps": 24, "activities": ["CPU", "GPU"],
                                                   "with_stack": True, "record_shapes": False, "profile_id": pid,
                                                   "profile_prefix": pid}, timeout=120)
                except Exception as exc:  # noqa: BLE001
                    errs.append(f"start_profile: {type(exc).__name__}: {exc}")
            prof_thread = threading.Thread(target=prof)
            prof_thread.start()
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        if prof_thread is not None:
            prof_thread.join(timeout=180)
            if prof_thread.is_alive():
                errs.append("start_profile did not return within 180 s")
        wall = time.time() - t0
        if errs:
            raise RuntimeError(f"c={c} turn {t}: " + "; ".join(errs[:4]))
        bad = [i for i, o in enumerate(outs) if o["n"] != 220]
        if bad:
            raise RuntimeError(f"c={c} turn {t}: conversations {bad} returned {[outs[i]['n'] for i in bad]} tokens, not 220")
        per_turn.append({"turn": t, "wall": wall, "t_start": t0, "profiled": bool(profile and t == 1), "outs": outs})
        prompts = [prompts[i] + outs[i]["ids"] + convs[i]["users"][t] for i in range(c)]
        print(f"  c={c:2d} turn {t}: wall {wall:6.1f}s ttft med {sorted(o['ttft'] for o in outs)[c // 2] * 1e3:7.1f} ms "
              f"step med {sorted((o['wall'] - o['ttft']) / max(1, o['verify_ct'] or 1) for o in outs)[c // 2] * 1e3:6.2f} ms "
              f"accept {sorted((o['accept_len'] or 0) for o in outs)[c // 2]:.2f}", flush=True)
    results_out.append({"c": c, "tag": tag, "turns": per_turn})


def trace_for(prof_dir: str, pid: str) -> list:
    return sorted(glob.glob(os.path.join(prof_dir, f"{pid}-*trace*")))


def wait_traces(prof_dir: str, pids: list, timeout: float = 240) -> dict:
    """Profiler export is asynchronous: wait until each expected file exists and its size is stable."""
    t0, sizes, out = time.time(), {}, {}
    while time.time() - t0 < timeout:
        out = {pid: trace_for(prof_dir, pid) for pid in pids}
        cur = {f: os.path.getsize(f) for fs in out.values() for f in fs}
        if all(len(fs) == 1 for fs in out.values()) and cur == sizes:
            return out
        sizes = cur
        time.sleep(5)
    return out


def check_traces(found: dict) -> list:
    """Exactly one analyzable trace with >= MIN_TRACE_STEPS target steps per profiled rung."""
    sys.path.insert(0, HERE)
    import analyze_trace
    errs = []
    for pid, files in found.items():
        if len(files) != 1:
            errs.append(f"profile {pid}: {len(files)} trace files (want 1)")
            continue
        try:
            s = analyze_trace.analyze(files[0])
        except BaseException as exc:  # noqa: BLE001  (analyze raises SystemExit on an unusable trace)
            errs.append(f"profile {pid}: analysis failed: {exc}")
            continue
        if s["steps"] < MIN_TRACE_STEPS:
            errs.append(f"profile {pid}: {s['steps']} steps < {MIN_TRACE_STEPS}")
    return errs


FAST_RE = re.compile(r"fast path, layout=(\w+), build ([\d.]+)s, total ([\d.]+)s(?:, copies ([\d.]+) GiB)?")


def parse_log(log: str) -> dict:
    lines = [ln for ln in log.splitlines() if "[fast-moe]" in ln]
    fast = [m.groups() for m in (FAST_RE.search(ln) for ln in lines) if m]
    kv = [ln for ln in log.splitlines() if "#tokens" in ln or "max_total_num_tokens" in ln]
    return {"fast_moe_lines": lines, "n_fast": len(fast), "n_fallback": sum("stock Marlin" in ln for ln in lines),
            "fast_layouts": sorted({f[0] for f in fast}),
            "fast_build_s": [float(f[1]) for f in fast], "fast_total_s": [float(f[2]) for f in fast],
            "fast_copies_gib": [float(f[3]) for f in fast if f[3] is not None], "kv_lines": kv[:6]}


def validate(res: dict, *, arm: str, expected_layers: int, rungs: list, turns: int, repeat: list, passes: int) -> list:
    """Every reason this arm must not count. Pure function of the stored result (tests: test_rehearse.py)."""
    errs = []
    if arm in LAYOUT_OF:
        if res["n_fast"] != expected_layers:
            errs.append(f"fast path on {res['n_fast']} of {expected_layers} layers")
        if res["n_fallback"]:
            errs.append(f"{res['n_fallback']} layer(s) fell back to stock Marlin")
        if res["fast_layouts"] != [LAYOUT_OF[arm]]:
            errs.append(f"fast layouts {res['fast_layouts']} != ['{LAYOUT_OF[arm]}']")
    elif res["n_fast"] or res["n_fallback"]:
        errs.append(f"stock-type arm has [fast-moe] activity: fast {res['n_fast']}, fallback {res['n_fallback']}")
    have = sorted(r["c"] for r in res["rungs"])
    want = sorted(rungs * passes)
    if have != want:
        errs.append(f"rungs {have} != {want}")
    if sorted(r["c"] for r in res["repeat"]) != sorted(repeat):
        errs.append(f"repeat rungs {[r['c'] for r in res['repeat']]} != {repeat}")
    for r in res["rungs"] + res["repeat"]:
        if len(r["turns"]) != turns:
            errs.append(f"c={r['c']}: {len(r['turns'])} turns != {turns}")
        for t in r["turns"]:
            if len(t["outs"]) != r["c"] or any(o is None or o["n"] != 220 for o in t["outs"]):
                errs.append(f"c={r['c']} turn {t['turn']}: incomplete outputs")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True, choices=("image", "stock", "ours", "ourswgs"))
    ap.add_argument("--rungs", default="1,4,16,32")
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--prompt", type=int, default=4096)
    ap.add_argument("--profile-rungs", default="")
    ap.add_argument("--repeat-rung", default="", help="rung(s) re-run after /flush_cache, same prompts (determinism)")
    ap.add_argument("--passes", type=int, default=1, help="whole rung list N times (flush_cache in between)")
    ap.add_argument("--logprob", action="store_true")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--startup-timeout", type=float, default=2400)
    ap.add_argument("--deadline", type=float, default=2520, help="whole-arm wall limit (s); keep below the job timeout")
    ap.add_argument("--trace-wait", type=float, default=240, help="s to wait for the asynchronous profiler export")
    args = ap.parse_args()
    name = args.arm + (f".{args.tag}" if args.tag else "")
    outdir = os.path.join(args.out, name)
    prof_dir = os.path.join(outdir, "prof")
    os.makedirs(prof_dir, exist_ok=True)
    for f in glob.glob(os.path.join(prof_dir, "*")) + [os.path.join(outdir, "result.json")]:
        if os.path.exists(f):
            os.remove(f)  # never let an old trace or result count for this run
    rungs = [int(x) for x in args.rungs.split(",") if x]
    prof_rungs = [int(x) for x in args.profile_rungs.split(",") if x]
    rep = [int(x) for x in args.repeat_rung.split(",") if x]
    expected_layers = json.load(open(os.path.join(args.model, "config.json")))["num_hidden_layers"]
    res = {"arm": args.arm, "tag": args.tag, "model": args.model, "args": vars(args), "t0": time.time(),
           "expected_layers": expected_layers, "layout": LAYOUT_OF.get(args.arm),
           "no_hicache": os.environ.get("RH_NO_HICACHE") == "1", "rungs": [], "repeat": [], "traces": {},
           "ok": False, "rc": None, "errors": []}

    def on_signal(signum, _frame):
        raise Deadline(f"signal {signal.Signals(signum).name}")
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, on_signal)
    signal.alarm(int(args.deadline))
    smi = Smi(os.path.join(outdir, "smi.csv"))
    holder: dict = {}
    rc = 0
    port = args.port
    base = f"http://127.0.0.1:{port}"
    try:
        cmd = [sys.executable, "-m", "sglang.launch_server"] + judge_flags(args.model, port)
        if res["no_hicache"]:  # deviation from the judge flags, only if the box lacks host RAM
            cmd.remove("--enable-hierarchical-cache")
        open(os.path.join(outdir, "server.log"), "w").close()
        res["startup_s"] = start_server(cmd, arm_env(args.arm, prof_dir), os.path.join(outdir, "server.log"), base,
                                        args.startup_timeout, holder)
        print(f"[{name}] healthy after {res['startup_s']:.0f}s", flush=True)
        for k in range(args.passes):
            if k:
                http(f"{base}/flush_cache", {}, timeout=120)
            for c in rungs:
                run_rung(base, c, args.turns, args.prompt, args.seed, c in prof_rungs and k == 0, prof_dir,
                         f"{name}_p{k}", args.logprob, 1800, res["rungs"])
        for c in rep:
            http(f"{base}/flush_cache", {}, timeout=120)
            run_rung(base, c, args.turns, args.prompt, args.seed, False, prof_dir, f"{name}_rep", args.logprob, 1800,
                     res["repeat"])
        pids = [f"{name}_p0_c{c}" for c in prof_rungs]
        found = wait_traces(prof_dir, pids, args.trace_wait) if pids else {}
        res["traces"] = {pid: fs for pid, fs in found.items()}
        res["errors"] += check_traces(found)
        if res["errors"]:
            rc = 1
    except Deadline as exc:
        res["errors"].append(f"deadline/signal: {exc}")
        rc = 5
    except Exception as exc:  # noqa: BLE001
        res["errors"].append(f"{type(exc).__name__}: {exc}")
        rc = 1
    finally:
        signal.alarm(0)
        stop_server(holder.get("p"))
        smi.stop()
    log = open(os.path.join(outdir, "server.log"), errors="replace").read()
    res.update(parse_log(log))
    res["log_markers"] = [ln for ln in log.splitlines() if any(k in ln for k in (
        "Load weight", "Capture", "captured", "KV Cache", "max_total_num_tokens", "Traceback", "Error", "fired up"))][:80]
    verr = validate(res, arm=args.arm, expected_layers=expected_layers, rungs=rungs, turns=args.turns, repeat=rep,
                    passes=args.passes)
    if verr:
        res["errors"] += verr
        if rc == 0:
            rc = 3 if any("fast" in e or "fell back" in e for e in verr) else 1
    res["rc"], res["ok"] = rc, rc == 0
    res["error"] = "; ".join(res["errors"]) if res["errors"] else None
    with open(os.path.join(outdir, "result.json"), "w") as fh:  # the single write, after every check
        json.dump(res, fh)
    print(f"[{name}] rc={rc} ok={res['ok']} fast={res['n_fast']}/{expected_layers} fallback={res['n_fallback']} "
          f"layouts={res['fast_layouts']} traces={sum(len(v) for v in res['traces'].values())}/{len(prof_rungs)}", flush=True)
    for e in res["errors"]:
        print(f"[{name}] ERROR {e}", flush=True)
    if rc:
        print("---- server.log tail ----\n" + "\n".join(log.splitlines()[-40:]), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
