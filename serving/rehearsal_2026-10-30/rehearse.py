#!/usr/bin/env python3
"""One arm of the single-H200 serving rehearsal: start SGLang (judge flags at TP1/EP1, DFlash drafter ON), drive
multi-turn 220-token conversations at each concurrency, profile, repeat, stop. Box only (needs the judge image).

  python3 serving/rehearsal_2026-10-30/rehearse.py --model /okc_cache/rh/shard62 --arm ours \
      --rungs 1,4,16,32 --profile-rungs 16,32 --repeat-rung 16 --out h200/results/serving_rehearsal/shard62

Arms (the only difference between them is the environment):
  image    the image's own SGLang (/sgl-workspace, no PYTHONPATH): the stock reference
  stock    our patched tree (PYTHONPATH) with SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=0: the fallback, must equal image
  ours     our patched tree, default (fast MoE, layout split)
  ourswgs  our patched tree, SGLANG_MUSE_SPARK_FAST_MOE_LAYOUT=wgs (one weight copy)
Writes <out>/<arm>[.<tag>]/: server.log, smi.csv (SM clock every 500 ms), result.json (every turn's output ids, TTFT,
decode time, verify steps, optional logprobs), prof/ (torch profiler traces). Exit code != 0 on any failure
(server died, unhealthy, a turn without exactly 220 tokens, missing [fast-moe] lines on an ours arm).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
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
    if arm != "image":
        env["PYTHONPATH"] = TREE
    if arm == "stock":
        env["SGLANG_ENABLE_MUSE_SPARK_FAST_MOE"] = "0"
    if arm == "ourswgs":
        env["SGLANG_MUSE_SPARK_FAST_MOE_LAYOUT"] = "wgs"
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
        self.p = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used,clocks_throttle_reasons.active",
             "--format=csv,noheader,nounits", "-lms", "500"], stdout=self.fh, stderr=subprocess.DEVNULL)

    def stop(self):
        self.p.terminate()
        self.p.wait(10)
        self.fh.close()


def start_server(arm, model, port, outdir, prof_dir, startup_timeout):
    log = open(os.path.join(outdir, "server.log"), "w")
    cmd = [sys.executable, "-m", "sglang.launch_server"] + judge_flags(model, port)
    if os.environ.get("RH_NO_HICACHE") == "1":  # deviation from the judge flags, only if the box lacks host RAM
        cmd.remove("--enable-hierarchical-cache")
    log.write(f"# arm={arm} cmd={' '.join(cmd)}\n# PYTHONPATH={arm_env(arm, prof_dir).get('PYTHONPATH', '')}\n")
    log.flush()
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=arm_env(arm, prof_dir), cwd="/tmp",
                         start_new_session=True)
    base = f"http://127.0.0.1:{port}"
    while time.time() - t0 < startup_timeout:
        if p.poll() is not None:
            raise RuntimeError(f"server exited rc={p.returncode} after {time.time() - t0:.0f}s (see server.log)")
        try:
            http(f"{base}/health_generate", timeout=10)
            return p, base, time.time() - t0
        except Exception:  # noqa: BLE001
            time.sleep(3)
    raise RuntimeError(f"server not healthy after {startup_timeout:.0f}s")


def stop_server(p):
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGINT)
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait(30)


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
        t0 = time.time()
        if profile and t == 1 and per_turn:  # profile the middle of turn 1's decode (turn 0 sets the delay)
            dec0 = sorted((o["wall"] - (o["ttft"] or 0)) for o in per_turn[0]["outs"])[c // 2]
            delay = 1.0 + 0.25 * dec0
            pid = f"{tag}_c{c}"

            def prof():
                time.sleep(delay)
                try:
                    http(f"{base}/start_profile", {"output_dir": prof_dir, "num_steps": 24, "activities": ["CPU", "GPU"],
                                                   "with_stack": True, "record_shapes": False, "profile_id": pid,
                                                   "profile_prefix": pid}, timeout=60)
                except Exception as exc:  # noqa: BLE001
                    errs.append(f"start_profile: {exc}")
            threading.Thread(target=prof, daemon=True).start()
        for th in threads:
            th.start()
        for th in threads:
            th.join()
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
    args = ap.parse_args()
    name = args.arm + (f".{args.tag}" if args.tag else "")
    outdir = os.path.join(args.out, name)
    prof_dir = os.path.join(outdir, "prof")
    os.makedirs(prof_dir, exist_ok=True)
    rungs = [int(x) for x in args.rungs.split(",") if x]
    prof_rungs = {int(x) for x in args.profile_rungs.split(",") if x}
    rep = [int(x) for x in args.repeat_rung.split(",") if x]
    res = {"no_hicache": os.environ.get("RH_NO_HICACHE") == "1", "arm": args.arm, "tag": args.tag, "model": args.model, "args": vars(args), "t0": time.time(), "rungs": [],
           "repeat": [], "ok": False}
    smi = Smi(os.path.join(outdir, "smi.csv"))
    p = None
    rc = 1
    try:
        p, base, t_up = start_server(args.arm, args.model, args.port, outdir, prof_dir, args.startup_timeout)
        res["startup_s"] = t_up
        print(f"[{name}] healthy after {t_up:.0f}s", flush=True)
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
        t_wait = time.time()
        while prof_rungs and time.time() - t_wait < 180 and len(glob.glob(os.path.join(prof_dir, "*trace*"))) < len(prof_rungs):
            time.sleep(3)
        res["traces"] = sorted(glob.glob(os.path.join(prof_dir, "*trace*")))
        res["ok"] = True
        rc = 0
    except Exception as exc:  # noqa: BLE001
        res["error"] = f"{type(exc).__name__}: {exc}"
        print(f"[{name}] FAILED: {res['error']}", flush=True)
    finally:
        if p is not None:
            stop_server(p)
        smi.stop()
        log = open(os.path.join(outdir, "server.log"), errors="replace").read()
        res["fast_moe_lines"] = [ln for ln in log.splitlines() if "[fast-moe]" in ln]
        res["n_fast"] = sum("fast path" in ln for ln in res["fast_moe_lines"])
        res["n_fallback"] = sum("stock Marlin" in ln for ln in res["fast_moe_lines"])
        res["log_markers"] = [ln for ln in log.splitlines() if any(k in ln for k in (
            "Load weight", "Capture", "captured", "KV Cache", "max_total_num_tokens", "Traceback", "Error", "fired up"))][:80]
        with open(os.path.join(outdir, "result.json"), "w") as fh:
            json.dump(res, fh)
    if rc == 0 and args.arm.startswith("ours") and (res["n_fast"] == 0 or res["n_fallback"]):
        print(f"[{name}] FAILED: fast path on {res['n_fast']} layers, fallback on {res['n_fallback']}", flush=True)
        rc = 3
    if rc == 0 and args.arm in ("image", "stock") and res["n_fast"]:
        print(f"[{name}] FAILED: a stock arm ran the fast path", flush=True)
        rc = 3
    if not log.count("\n"):
        rc = rc or 4
    print(f"[{name}] rc={rc} fast={res['n_fast']} fallback={res['n_fallback']} traces={len(res.get('traces', []))}", flush=True)
    if rc:
        print("---- server.log tail ----\n" + "\n".join(log.splitlines()[-40:]), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
