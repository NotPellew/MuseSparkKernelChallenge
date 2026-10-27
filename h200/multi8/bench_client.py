#!/usr/bin/env python3
"""Multi-turn agentic-style load against one SGLang server, for the stock-vs-patched A/B on the 8xH200 node.

The judge's conversations are hidden. This builds a deterministic synthetic set that has the properties the judge's
numbers imply (serving/RECON_2026-10-27.md §1.2/§1.5): long code-like prompts, 6-8% new tokens per turn (cache hit
~0.92), many turns, and every request asking for exactly 220 output tokens with ignore_eos.

Per request it records: TTFT (first streamed chunk), end-to-end latency, completion tokens, prompt/cached tokens,
acceptance length from meta_info, and the generated text. The text is what `compare.py` diffs between the two modes:
exact-token match rate and the position of the first divergence.

Everything is deterministic from --seed, so stock and patched answer the same prompts in the same order. Runs are
resumable: one JSONL per (concurrency, rep) plus a .done marker; --resume skips what already finished.

usage (inside the container, which has aiohttp):
  python3 h200/multi8/bench_client.py --port 30000 --mode stock --concurrency 1,4,16,32 --out DIR
  python3 h200/multi8/bench_client.py --port 30001 --mode patch --concurrency 16 --turns 8 --convos-per-slot 2
  python3 h200/multi8/bench_client.py --selftest            # offline: prompt generator + stats, no server

result lines: one JSON object per request (+ a final {"summary": ...} per rung).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time

MAX_TOKENS = 220                 # the judge's fixed output length
WORDS = ("token layer kernel block shard buffer stride attn moe expert logit batch stream graph cache device "
         "vector scale mask index offset shape dtype tensor weight bias quant fp8 bf16 fp4 row col tile warp "
         "smem l2 hbm ptx sass grid").split()
IDENTS = ("router_gemm fused_moe attn_backend kv_pool logits_processor scheduler graph_runner "
          "marlin_gemm silu_and_mul rms_norm topk_softmax accept_index draft_tokens cu_seqlens "
          "page_table cache_loc out_cache_loc seq_lens req_pool tokenizer_manager").split()


def code_block(rnd: random.Random, lines: int) -> str:
    """A code-like block: identifiers, arithmetic, calls. Roughly 12 tokens per line for the tokenizer."""
    out = ["```python"]
    for i in range(lines):
        k = rnd.random()
        if k < 0.30:
            out.append(f"{rnd.choice(IDENTS)}[{rnd.choice(IDENTS)}] = "
                       f"{rnd.choice(IDENTS)}(x, w, {rnd.randint(1, 4096)}, {rnd.choice(['True', 'False'])})")
        elif k < 0.55:
            out.append(f"    if {rnd.choice(IDENTS)}.{rnd.choice(WORDS)} > {rnd.randint(0, 99)}: "
                       f"{rnd.choice(IDENTS)}, {rnd.choice(IDENTS)} = "
                       f"{rnd.choice(IDENTS)}({rnd.choice(IDENTS)})")
        elif k < 0.75:
            out.append(f"# {rnd.choice(WORDS)} {rnd.choice(WORDS)} {rnd.choice(WORDS)}: "
                       f"{rnd.randint(1, 999)} {rnd.choice(WORDS)} {rnd.choice(WORDS)}")
        else:
            out.append(f"{rnd.choice(IDENTS)} = torch.empty({rnd.randint(1, 256)}, "
                       f"{rnd.randint(64, 8192)}, dtype=torch.{rnd.choice(['bfloat16', 'float8_e4m3fn', 'int32'])}, "
                       f"device='cuda')")
    out.append("```")
    return "\n".join(out)


def build_conversations(args) -> list[dict]:
    """Deterministic conversations: a stable prefix per conversation, then turns that append new code."""
    convs = []
    for ci in range(args.convos):
        rnd = random.Random(args.seed * 100003 + ci)
        # the conversation's own stable context (this is what makes the prefix cache hit on later turns)
        head = [f"You are an expert CUDA and SGLang engineer working on an 8xH200 node "
                f"(session {ci}, repository shard {rnd.randint(0, 999)}, build {rnd.choice(IDENTS)})."]
        for _ in range(args.base_blocks):
            head.append(code_block(rnd, args.block_lines))
        turns = []
        for t in range(args.turns):
            turns.append({"add": code_block(rnd, args.turn_lines),
                          "ask": rnd.choice([
                              "Find the bug in the block above and give the corrected version, then explain why the "
                              "kernel is slower than it should be at this shape.",
                              "Rewrite this so it fuses the two kernels, keeping bit-exact numerics. Then state the "
                              "expected speedup and how you would verify it on 8 GPUs.",
                              "Profile this path mentally: which kernel dominates at concurrency 16, and what would "
                              "you change first? Be specific about the memory traffic.",
                              "Add a CUDA-graph-safe version of this code. Do not add syncs. Explain the launch order.",
                          ])})
        convs.append({"id": ci, "head": "\n\n".join(head), "turns": turns})
    return convs


def build_prompt(conv: dict, upto: int, assistant: list[str], style: str) -> str:
    parts = [conv["head"]]
    for t in range(upto + 1):
        parts.append(f"### User\n{conv['turns'][t]['add']}\n\n{conv['turns'][t]['ask']}")
        if t < len(assistant):
            parts.append(f"### Assistant\n{assistant[t]}")
    parts.append("### Assistant\n")
    return "\n\n".join(parts)


async def one_request(session, args, prompt: str):
    """One 220-token request; returns (text, ttft, latency, meta)."""
    body = {
        "text": prompt,
        "sampling_params": {
            "max_new_tokens": args.max_tokens,
            "ignore_eos": True,                       # exactly 220 tokens, never a shorter answer
            "temperature": args.temperature,
            "top_p": args.top_p,
            "skip_special_tokens": True,
        },
        "stream": True,
        "return_logprob": False,
    }
    t0 = time.perf_counter()
    ttft = None
    chunks: list[str] = []
    meta: dict = {}
    async with session.post(f"http://127.0.0.1:{args.port}/generate", json=body) as r:
        if r.status != 200:
            txt = await r.text()
            raise RuntimeError(f"HTTP {r.status}: {txt[:300]}")
        async for raw in r.content:
            line = raw.decode("utf-8", "ignore").strip()
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if obj.get("meta_info"):
                meta = obj["meta_info"]
            piece = obj.get("text") or ""
            if piece:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks.append(piece)
    dt = time.perf_counter() - t0
    return "".join(chunks), (ttft if ttft is not None else dt), dt, meta


async def run_rung(args, convs, c: int, rep: int, out_path: str) -> dict:
    import aiohttp
    timeout = aiohttp.ClientTimeout(total=args.request_timeout, sock_read=args.request_timeout)
    conn = aiohttp.TCPConnector(limit=max(2 * c, 8), force_close=False)
    records: list[dict] = []
    t_rung = time.perf_counter()
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
        sem = asyncio.Semaphore(c)
        slot_q: asyncio.Queue = asyncio.Queue()
        for i in range(len(convs)):
            slot_q.put_nowait(i)

        async def worker():
            while True:
                try:
                    ci = slot_q.get_nowait()
                except asyncio.QueueEmpty:
                    return
                conv = convs[ci]
                assistant: list[str] = []
                for t in range(args.turns):
                    prompt = build_prompt(conv, t, assistant, args.style)
                    async with sem:
                        try:
                            text, ttft, lat, meta = await one_request(session, args, prompt)
                            err = None
                        except Exception as e:  # noqa: BLE001 - a failed request must not stop the rung
                            text, ttft, lat, meta, err = "", 0.0, 0.0, {}, str(e)[:200]
                    n_out = int(meta.get("completion_tokens") or 0)
                    rec = {
                        "mode": args.mode, "c": c, "rep": rep, "conv": ci, "turn": t,
                        "ttft": round(ttft, 4), "latency": round(lat, 4), "n_out": n_out,
                        "n_in": int(meta.get("prompt_tokens") or 0),
                        "cached": int(meta.get("cached_tokens") or 0),
                        "accept_len": meta.get("spec_accept_length"),
                        "text": text, "err": err,
                    }
                    records.append(rec)
                    assistant.append(text)
                    if err:
                        break
                slot_q.task_done()

        await asyncio.gather(*[worker() for _ in range(min(c, len(convs)))])
    wall = time.perf_counter() - t_rung
    ok = [r for r in records if not r["err"] and r["n_out"] > 0]
    bad_tokens = [r for r in ok if r["n_out"] != args.max_tokens]
    ttfts = [r["ttft"] for r in ok]
    decode_rate = [r["n_out"] / max(r["latency"] - r["ttft"], 1e-6) for r in ok]
    e2e_rate = [r["n_out"] / max(r["latency"], 1e-6) for r in ok]
    acc = [r["accept_len"] for r in ok if isinstance(r.get("accept_len"), (int, float))]
    summary = {
        "summary": True, "mode": args.mode, "c": c, "rep": rep, "requests": len(records),
        "ok": len(ok), "errors": len(records) - len(ok),
        "max_tokens": args.max_tokens, "off_target": len(bad_tokens),
        "wall_s": round(wall, 2),
        "out_tokens": sum(r["n_out"] for r in ok),
        "tok_s": round(sum(r["n_out"] for r in ok) / wall, 1),
        "tok_s_per_gpu": round(sum(r["n_out"] for r in ok) / wall / 8, 1),
        "ttft_p50": round(statistics.median(ttfts), 4) if ttfts else None,
        "ttft_p90": round(sorted(ttfts)[min(len(ttfts) - 1, int(0.9 * len(ttfts)))], 4) if ttfts else None,
        "user_rate_p50": round(statistics.median(decode_rate), 1) if decode_rate else None,
        "e2e_rate_p50": round(statistics.median(e2e_rate), 1) if e2e_rate else None,
        "accept_len_p50": round(statistics.median(acc), 2) if acc else None,
        "ctx_p50": round(statistics.median([r["n_in"] for r in ok]), 0) if ok else None,
        "cache_hit_p50": round(statistics.median([r["cached"] / max(r["n_in"], 1) for r in ok]), 3) if ok else None,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "text"}) + "\n")
            fh.write(json.dumps({"text_only": True, "conv": r["conv"], "turn": r["turn"], "text": r["text"]}) + "\n")
        fh.write(json.dumps(summary) + "\n")
    with open(out_path + ".done", "w", encoding="utf-8") as fh:
        fh.write(json.dumps(summary) + "\n")
    print(f"[bench] c={c} rep={rep} {args.mode}: {summary['tok_s']} tok/s "
          f"({summary['tok_s_per_gpu']}/GPU), ttft p50 {summary['ttft_p50']}s p90 {summary['ttft_p90']}s, "
          f"user {summary['user_rate_p50']} tok/s, accept {summary['accept_len_p50']}, "
          f"errors {summary['errors']}, off-target {summary['off_target']}/{len(ok)}, ctx {summary['ctx_p50']}, "
          f"cache {summary['cache_hit_p50']}", flush=True)
    return summary


def selftest() -> int:
    class A:
        pass
    a = A()
    a.seed, a.convos, a.turns, a.base_blocks, a.block_lines, a.turn_lines = 1234, 4, 3, 2, 40, 8
    convs = build_conversations(a)
    assert len(convs) == 4 and len(convs[0]["turns"]) == 3
    p0 = build_prompt(convs[0], 0, [], "plain")
    p1 = build_prompt(convs[0], 1, ["answer one"], "plain")
    assert p1.startswith(p0.rsplit("### Assistant", 1)[0].strip()), "turn 2 must contain turn 1 verbatim (prefix cache)"
    assert len(p1) > len(p0)
    convs2 = build_conversations(a)
    assert convs2[0]["head"] == convs[0]["head"], "deterministic"
    # ~tokens: the judge's contexts are ~80K; the default here is a few 10K of code-like text
    words = len(convs[0]["head"].split())
    print(f"selftest: OK  ({len(convs)} conversations, {a.turns} turns, head {len(convs[0]['head'])} chars "
          f"~{words * 4 // 3} tokens, prompts grow {len(p0)} -> {len(p1)} chars)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--mode", default="stock", choices=["stock", "patch"])
    ap.add_argument("--concurrency", default="1,4,16,32", help="comma list of rungs")
    ap.add_argument("--out", default=".", help="directory for c<N>.jsonl + .done markers")
    ap.add_argument("--reps", type=int, default=1, help="repetitions per rung (the judge uses 3, 1 at c=32)")
    ap.add_argument("--turns", type=int, default=4, help="turns per conversation (the judge's are long: 6-8)")
    ap.add_argument("--convos-per-slot", type=int, default=1,
                    help="conversations per concurrent slot (the judge uses 2, 1 at c=32)")
    ap.add_argument("--base-blocks", type=int, default=6, help="code blocks in the stable prefix (context size)")
    ap.add_argument("--block-lines", type=int, default=60, help="lines per prefix block")
    ap.add_argument("--turn-lines", type=int, default=14, help="lines of new code per turn (~6%% of the context)")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (deterministic A/B, exact diffs)")
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--style", default="plain", choices=["plain"], help="prompt style (plain is the safe default)")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS,
                    help="output tokens per request; the A/B must use 220 (the nsys workload uses fewer)")
    ap.add_argument("--request-timeout", type=float, default=1800.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--warmup", type=int, default=2, help="discarded requests before each rung")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    rungs = [int(x) for x in args.concurrency.split(",") if x.strip()]
    os.makedirs(args.out, exist_ok=True)
    summaries = []
    for c in rungs:
        args.convos = max(c * args.convos_per_slot, 1)
        convs = build_conversations(args)
        for rep in range(args.reps):
            out = os.path.join(args.out, f"c{c}_rep{rep}.jsonl")
            if args.resume and os.path.exists(out + ".done"):
                print(f"[bench] c={c} rep={rep}: already done ({out}.done), skipped", flush=True)
                summaries.append(json.loads(open(out + ".done").read().strip().splitlines()[-1]))
                continue
            if args.warmup > 0:
                print(f"[bench] c={c}: {args.warmup} warmup request(s), then the measured rung", flush=True)
                asyncio.run(run_rung(args, convs[:1], 1, rep=-1, out_path=os.path.join(args.out, ".warmup.jsonl")))
            summaries.append(asyncio.run(run_rung(args, convs, c, rep, out)))
    with open(os.path.join(args.out, "summaries.jsonl"), "w", encoding="utf-8") as fh:
        for s in summaries:
            fh.write(json.dumps(s) + "\n")
    return 0 if all(s.get("errors", 1) == 0 for s in summaries) else 1


if __name__ == "__main__":
    sys.exit(main())
