#!/usr/bin/env python3
"""Full-depth stock vs candidate agreement client (R-K item 5; 8xH200 only, NOT part of the single-GPU batch; NOT RUN).

Started by full_depth_8gpu.sh against a running server with the judge's flags. Every subcommand exits nonzero on any
problem, so nothing here can pass by omission:
  run      deterministic agentic-coding conversations at one concurrency, in three classes: short; long2k (the first turn
           carries a module past the 2,048-token sliding window); long16k (past one 16,384-token prefill chunk). Exactly
           220 tokens per request (temperature 0, ignore_eos); streams to time TTFT and reads usage.prompt_tokens to verify
           each long class's length. One JSONL row per (concurrency, class, conversation, turn). --history-from
           teacher-forces earlier turns with the reference run's replies, so every arm sees the same prompts. Exit 1 on any
           worker error, missing row, reply without 220 tokens (usage and logprobs), or long prompt shorter than its class.
  compare  the reference's full key inventory must match each run's; exit 1 on any missing / extra request, any reply
           without 220 tokens, any text mismatch, or a median TTFT above 2x the reference at any concurrency (the judge's
           TTFT rule). Prints exact-match share, first divergence, TTFT (first / later turns, p50 / p90) and throughput.
  layers   reads a server log: exit 1 unless every EP rank (expert offsets 0, 32, ..., 224) logged exactly --layers
           fast-path layers and no stock fallback, and the log has no Traceback; --expect none (stock arms): no fast-MoE
           line at all.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import statistics
import sys
import threading
import time
import urllib.request

TASKS = ["parse an ISO-8601 duration string", "merge overlapping intervals", "an LRU cache with a TTL",
         "a token-bucket rate limiter", "topological sort with cycle detection", "a trie with prefix counts",
         "Dijkstra on a sparse graph", "a streaming median", "run-length encode bytes", "a CSV reader with quoting",
         "diff two lists of lines (LCS)", "a thread-safe bounded queue", "matrix multiplication in blocks",
         "a JSON pointer resolver", "base64 without the standard library", "a ring buffer for floats"]
FOLLOWUPS = ["Now add type hints and three unit tests.", "Refactor it for speed and explain the complexity.",
             "Handle malformed input with clear errors, then show the final version."]
# class -> (chars of synthetic module in the first turn, minimum verified prompt tokens of the first turn, turns)
CLASSES = {"short": (0, 0, 3), "long2k": (12_000, 2_100, 3), "long16k": (72_000, 16_500, 2)}
OFFSETS = tuple(range(0, 256, 32))


def synthetic_module(n_chars: int, seed: int) -> str:
    """Deterministic Python-looking text (not tuned to any judge data)."""
    rnd, parts, total, i = random.Random(seed), [], 0, 0
    while total < n_chars:
        a, b = rnd.randint(2, 999), rnd.randint(2, 999)
        block = (f"def handler_{seed}_{i}(items, limit={a}):\n"
                 f"    \"\"\"Keep the items above {b}, sorted, at most limit of them.\"\"\"\n"
                 f"    kept = [x for x in items if x > {b}]\n"
                 f"    return sorted(kept)[:limit]\n\n")
        parts.append(block)
        total += len(block)
        i += 1
    return "".join(parts)


def conversation(cls: str, i: int) -> list:
    chars, _, turns = CLASSES[cls]
    task = TASKS[i % len(TASKS)]
    if cls == "short":
        first = f"Conversation {i}. Write a Python function for {task}. Keep it short."
    else:
        first = (f"Conversation {i} ({cls}). Here is a module from our repository:\n```python\n"
                 f"{synthetic_module(chars, 1000 * i + len(cls))}```\n"
                 f"Find the handler with the largest threshold, explain it in two sentences, then write {task}.")
    return ([first] + FOLLOWUPS)[:turns]


def plan(concurrency: int) -> list:
    """(class, conversation index) pairs for one concurrency."""
    n = {"short": max(8, 2 * concurrency), "long2k": max(4, concurrency), "long16k": max(2, concurrency // 4)}
    return [(cls, i) for cls in CLASSES for i in range(n[cls])]


def request(base: str, messages: list, timeout: float) -> dict:
    body = json.dumps({"model": "default", "messages": messages, "max_tokens": 220, "temperature": 0, "ignore_eos": True,
                       "stream": True, "stream_options": {"include_usage": True}, "logprobs": True,
                       "top_logprobs": 1}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft, text, tokens, usage = None, [], [], {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {}).get("content") or ""
                if delta and ttft is None:
                    ttft = time.perf_counter() - t0
                text.append(delta)
                for lp in (choice.get("logprobs") or {}).get("content") or []:
                    tokens.append({"t": lp.get("token"), "lp": lp.get("logprob")})
    return {"text": "".join(text), "tokens": tokens, "ttft_s": ttft, "latency_s": time.perf_counter() - t0,
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")}


def run(args) -> int:
    history = {}
    if args.history_from:
        for line in open(args.history_from):
            r = json.loads(line)
            if r["concurrency"] == args.concurrency:
                history[(r["cls"], r["conv"], r["turn"])] = r["text"]
    items = plan(args.concurrency)
    rows, errors, lock = [], [], threading.Lock()
    t_start = time.perf_counter()

    def worker(mine):
        try:
            for cls, i in mine:
                msgs = []
                for turn, user in enumerate(conversation(cls, i)):
                    msgs.append({"role": "user", "content": user})
                    r = request(args.base, msgs, args.timeout)
                    r.update(cls=cls, conv=i, turn=turn, concurrency=args.concurrency)
                    with lock:
                        rows.append(r)
                    reply = history[(cls, i, turn)] if args.history_from else r["text"]  # KeyError: missing reference
                    msgs.append({"role": "assistant", "content": reply})
        except Exception as exc:  # noqa: BLE001 - every worker error fails the run below
            with lock:
                errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=worker, args=(items[k::args.concurrency],)) for k in range(args.concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t_start
    with open(args.out, "a") as fh:
        for r in sorted(rows, key=lambda r: (r["cls"], r["conv"], r["turn"])):
            fh.write(json.dumps({**r, "wall_s": wall}) + "\n")
    expected = sum(CLASSES[cls][2] for cls, _ in items)
    problems = [f"worker error: {e}" for e in errors]
    if len(rows) != expected:
        problems.append(f"{len(rows)} rows, expected {expected}")
    for r in rows:
        tag = f"{r['cls']}/{r['conv']}/{r['turn']}"
        if r["completion_tokens"] != 220 or len(r["tokens"]) != 220:
            problems.append(f"{tag}: {r['completion_tokens']} completion tokens, {len(r['tokens'])} logprob tokens (want 220)")
        need = CLASSES[r["cls"]][1]
        if r["turn"] == 0 and need and not (r["prompt_tokens"] or 0) >= need:
            problems.append(f"{tag}: first-turn prompt {r['prompt_tokens']} tokens < {need}")
        if r["ttft_s"] is None:
            problems.append(f"{tag}: no streamed content (no TTFT)")
    ok_rows = [r for r in rows if r["ttft_s"] is not None]
    print(f"c={args.concurrency}: {len(rows)}/{expected} requests in {wall:.1f}s, "
          f"{sum(r['completion_tokens'] or 0 for r in rows) / wall:.1f} tok/s, TTFT median "
          f"{statistics.median(r['ttft_s'] for r in ok_rows) if ok_rows else float('nan'):.3f}s, {len(problems)} problems", flush=True)
    for p in problems[:20]:
        print(f"  RUN PROBLEM {p}", flush=True)
    return 1 if problems else 0


def load(path) -> dict:
    out = {}
    for line in open(path):
        r = json.loads(line)
        key = (r["concurrency"], r["cls"], r["conv"], r["turn"])
        if key in out:
            raise SystemExit(f"{path}: duplicate request {key}")
        out[key] = r
    return out


def first_divergence(a, b) -> int:
    ta, tb = [t["t"] for t in a["tokens"]], [t["t"] for t in b["tokens"]]
    return next((k for k, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))


def ttft_q(rows) -> str:
    v = sorted(r["ttft_s"] for r in rows if r.get("ttft_s") is not None)
    if not v:
        return "-"
    return f"{v[len(v) // 2]:.3f}/{v[min(len(v) - 1, int(0.9 * (len(v) - 1) + 0.5))]:.3f}"


def compare(args) -> int:
    ref = load(args.reference)
    rc = 0
    print("| run | c | requests | exact match | first divergence (median token) | TTFT p50/p90 first turn (ref / run) | "
          "TTFT p50/p90 later turns (ref / run) | TTFT median ratio | tok/s ratio |")
    print("|---|---|---|---|---|---|---|---|---|")
    for path in args.runs:
        other = load(path)
        missing, extra = sorted(set(ref) - set(other)), sorted(set(other) - set(ref))
        if missing or extra:
            rc = 1
            print(f"COMPARE PROBLEM {path}: {len(missing)} missing, {len(extra)} extra requests (e.g. {(missing or extra)[:3]})")
        for c in sorted({k[0] for k in ref}):
            keys = [k for k in ref if k[0] == c]
            both = [k for k in keys if k in other]
            bad220 = [k for k in keys if ref[k].get("completion_tokens") != 220 or other.get(k, {}).get("completion_tokens") != 220]
            diff = [k for k in both if ref[k]["text"] != other[k]["text"]]
            div = [first_divergence(ref[k], other[k]) for k in diff]
            rv = [ref[k]["ttft_s"] for k in both if ref[k].get("ttft_s") is not None]
            ov = [other[k]["ttft_s"] for k in both if other[k].get("ttft_s") is not None]
            ttft = statistics.median(ov) / statistics.median(rv) if rv and ov else float("nan")
            thr_ref = sum(ref[k]["completion_tokens"] or 0 for k in keys) / ref[keys[0]]["wall_s"]
            thr = sum(other[k]["completion_tokens"] or 0 for k in both) / other[both[0]]["wall_s"] if both else 0.0
            first = lambda d, ks: [d[k] for k in ks if k[3] == 0]  # noqa: E731
            later = lambda d, ks: [d[k] for k in ks if k[3] > 0]  # noqa: E731
            print(f"| {path} | {c} | {len(both)}/{len(keys)} | {1 - len(diff) / max(1, len(both)):.3f} | "
                  f"{statistics.median(div) if div else '-'} | {ttft_q(first(ref, both))} / {ttft_q(first(other, both))} | "
                  f"{ttft_q(later(ref, both))} / {ttft_q(later(other, both))} | {ttft:.3f} | {thr / thr_ref:.3f} |")
            if bad220 or diff or len(both) != len(keys) or not (ttft <= 2.0):
                rc = 1
                print(f"COMPARE PROBLEM {path} c={c}: {len(bad220)} not 220 tokens, {len(diff)} text mismatches, "
                      f"{len(keys) - len(both)} missing, TTFT median ratio {ttft:.3f} (limit 2.0)")
    print(f"COMPARE {'PASS' if rc == 0 else 'FAIL'}")
    return rc


def layers(args) -> int:
    text = open(args.log, errors="replace").read()
    fast = re.findall(r"\[fast-moe m0b\] experts@(\d+): fast path", text)
    stock = re.findall(r"\[fast-moe m0b\] experts@([^:]+): stock Marlin", text)
    problems = []
    if "Traceback" in text:
        problems.append("server log has a Traceback")
    if args.expect == "none":
        if "[fast-moe" in text:
            problems.append("a stock arm logged fast-MoE lines")
    else:
        counts = collections.Counter(int(o) for o in fast)
        if stock:
            problems.append(f"{len(stock)} stock fallbacks (offsets {sorted(set(stock))[:8]})")
        for o in OFFSETS:
            if counts[o] != args.layers:
                problems.append(f"expert offset {o}: {counts[o]} fast-path layers, want {args.layers}")
        if set(counts) - set(OFFSETS):
            problems.append(f"unexpected offsets {sorted(set(counts) - set(OFFSETS))}")
    print(f"LAYERS expect={args.expect}: {len(fast)} fast-path lines, {len(stock)} stock fallbacks -> "
          f"{'PASS' if not problems else 'FAIL'}")
    for p in problems:
        print(f"  LAYERS PROBLEM {p}")
    return 1 if problems else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--base", default="http://127.0.0.1:30000")
    r.add_argument("--concurrency", type=int, required=True)
    r.add_argument("--timeout", type=float, default=1800)
    r.add_argument("--history-from")
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--reference", required=True)
    c.add_argument("runs", nargs="+")
    lg = sub.add_parser("layers")
    lg.add_argument("--log", required=True)
    lg.add_argument("--expect", choices=("fast", "none"), required=True)
    lg.add_argument("--layers", type=int, default=60)
    args = ap.parse_args()
    return {"run": run, "compare": compare, "layers": layers}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
