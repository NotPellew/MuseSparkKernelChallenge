#!/usr/bin/env python3
"""Send multi-turn 220-token requests to a running tiny-Muse server.

    python serving/tools/tiny_muse/client.py                      # 1 request, 3 turns
    python serving/tools/tiny_muse/client.py --concurrency 4
    python serving/tools/tiny_muse/client.py --turns 4 --max-new-tokens 220

The judge fixes the output length at 220 tokens and serves multi-turn agentic
conversations at concurrency 1 / 4 / 16 / 32. This client imitates that shape
against a checkpoint that has no tokenizer, so every turn sends `input_ids`
and `ignore_eos`: the conversation grows by the previous turn's completion plus
a fresh block of "user" tokens, exactly as a replayed conversation does, and no
turn can end early.

It is a load generator, not a benchmark of the judge's metric: it reports per-turn
TTFT, inter-token latency and completion tokens so that a broken server or a wrong
acceptance rate is visible immediately.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
import urllib.error
import urllib.request


def post(url: str, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def conversation(
    base: str,
    args: argparse.Namespace,
    rng: random.Random,
    results: list,
    idx: int,
    ids: dict,
) -> None:
    # a long prompt, as replayed conversations are (the judge's cache hit is 0.92)
    prompt = [rng.randrange(args.vocab) for _ in range(args.prompt_tokens)]
    for turn in range(args.turns):
        t0 = time.perf_counter()
        try:
            out = post(
                f"{base}/generate",
                {
                    "input_ids": prompt,
                    "sampling_params": {
                        "max_new_tokens": args.max_new_tokens,
                        "ignore_eos": True,
                        "temperature": args.temperature,
                        "top_p": 1.0,
                    },
                    "return_logprob": False,
                },
                args.timeout,
            )
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")[:400]
            results.append((idx, turn, "HTTP %s: %s" % (exc.code, body)))
            return
        except Exception as exc:  # noqa: BLE001
            results.append((idx, turn, f"{type(exc).__name__}: {exc}"))
            return
        wall = time.perf_counter() - t0
        meta = out.get("meta_info", {})
        n = int(meta.get("completion_tokens", 0))
        ttft = float(meta.get("ttft", 0.0) or 0.0)
        text = out.get("text", "")
        ids[f"{idx}.{turn}"] = out.get("output_ids")
        results.append(
            (
                idx,
                turn,
                f"tokens {n:3d}  ttft {ttft * 1000:6.1f} ms  "
                f"wall {wall * 1000:7.1f} ms  "
                f"itl {(wall - ttft) / max(1, n - 1) * 1000:5.2f} ms  "
                f"{'ids-only' if text == '' else repr(text[:24])}",
            )
        )
        if n != args.max_new_tokens:
            results.append(
                (idx, turn, f"WARNING completion_tokens {n} != {args.max_new_tokens}")
            )
        # next turn: this turn's answer plus a new user block (multi-turn shape)
        prompt = prompt + [rng.randrange(args.vocab) for _ in range(max(8, n))] + [
            rng.randrange(args.vocab) for _ in range(args.user_block)
        ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=220)
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--user-block", type=int, default=48)
    ap.add_argument("--vocab", type=int, default=8192, help="the tiny config's vocab_size")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--save-ids", help="write each turn's output ids as JSON, to compare two runs")
    args = ap.parse_args(argv)

    base = args.url.rstrip("/")
    try:
        # SGLang answers /health_generate with HTTP 200 and an EMPTY body (H200 #3, 2026-10-27), so don't parse JSON
        with urllib.request.urlopen(f"{base}/health_generate", timeout=30) as r:
            body = r.read()
            print(f"server ok: HTTP {r.status}, {len(body)} B")
    except Exception as exc:  # noqa: BLE001
        print(f"server not reachable at {base}: {type(exc).__name__}: {exc}")
        return 2

    results: list = []
    ids: dict = {}
    rng = random.Random(args.seed)
    t0 = time.perf_counter()
    threads = [
        threading.Thread(
            target=conversation, args=(base, args, random.Random(args.seed + i), results, i, ids)
        )
        for i in range(args.concurrency)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    if args.save_ids:
        with open(args.save_ids, "w") as fh:
            json.dump(ids, fh, sort_keys=True)

    results.sort(key=lambda r: (r[0], r[1]))
    for idx, turn, msg in results:
        print(f"  req {idx} turn {turn}: {msg}")
    ok = sum(1 for r in results if r[2].startswith("tokens"))
    # Anything that is not a completed turn is bad, and every planned turn must complete: a dropped
    # connection (RemoteDisconnected, URLError) once slipped through here and exited 0.
    bad = sum(1 for r in results if not r[2].startswith("tokens"))
    planned = args.concurrency * args.turns
    tokens = ok * args.max_new_tokens
    print(
        f"\n{ok} of {planned} turns ok, {bad} bad, {tokens} tokens in {wall:.1f}s "
        f"({tokens / wall:.1f} tok/s aggregate, "
        f"{tokens / wall / max(1, args.concurrency):.1f} tok/s/user)"
    )
    return 0 if bad == 0 and ok == planned else 1


if __name__ == "__main__":
    raise SystemExit(main())
