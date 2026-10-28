#!/usr/bin/env python3
"""Graph-replay check for the q_len 2..7 route, or a synccheck-log classifier.

Graph mode prints QLEN_GRAPH_OK or exits 1. The big cache is deleted and the
caching allocator is emptied before the smaller caches. That is the order that
recycled a Python id and wrote past the cache in job 0200.

  python3 qlen_graph.py CAND.py
  python3 qlen_graph.py --sync-log /tmp/attn_h4_sync.log
"""
from __future__ import annotations

import importlib.util
import os
import pathlib
import re
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "problems", "attention_decode"))
import harness_ad as H  # noqa: E402
import reference  # noqa: E402

# Big cache first. The crash shape from 0200 is the sliding q_len 7 after it.
SHAPES = [
    "batch 2, ctx 120000, heads tp8, layer full, page 1, q_len 4, dist soft",
    "batch 1, ctx 80000, heads tp8, layer sliding, page 1, q_len 7, dist soft",
    "batch 1, ctx 80000, heads tp8, layer full, page 1, q_len 2, dist coherent",
    "batch 1, ctx 4096, heads tp8, layer sliding, page 1, q_len 5, dist soft",
    "batch 4, ctx 1024, heads tp8, layer sliding, page 1, q_len 4, dist edges",
]
REPS = int(os.environ.get("QLEN_REPS", "100"))
def _known_pc(line):
    """Upstream flat-kernel barrier. Sanitizer prints the template args with casts."""
    return "+0x153a0" in line and "attn_kernel<" in line


def load(path):
    spec = importlib.util.spec_from_file_location("qlen_graph_cand", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def one(mod, shape, seed):
    kw = H.parse(shape)
    data = reference.generate_input(seed=seed, **kw)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        mod.kernel_fn(data)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = mod.kernel_fn(data)
    for _ in range(REPS):
        graph.replay()
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(data, reference.collect(data, out))
    print(f"QLEN_GRAPH ok={ok} reps={REPS} {shape} {msg.split(chr(10))[0][:180]}", flush=True)
    del data, out, graph
    torch.cuda.empty_cache()
    return ok


def classify_sync(path):
    text = pathlib.Path(path).read_text(errors="replace")
    tail = text[-5000:]
    print(tail, flush=True)
    bad = []
    low = text.lower()
    if "illegal memory access" in low or "misaligned address" in low:
        bad.append("illegal")
    if re.search(r"warpgroup|wgmma", text, re.I):
        bad.append("warpgroup")
    for line in text.splitlines():
        if line.startswith("SYNC_DONE") and "ok=False" in line.replace(" ", ""):
            bad.append(line.strip())
        if "ok=False" in line and "SYNC_DONE" in line:
            bad.append(line.strip())
    ats = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("=========     at ")]
    foreign = sorted({ln for ln in ats if not _known_pc(ln)})
    if foreign:
        bad.append("foreign_pc:" + foreign[0][:160])
    done = [ln for ln in text.splitlines() if ln.startswith("SYNC_DONE")]
    if not any(ln.startswith("SYNC_DONE 0") and "ok=True" in ln for ln in done):
        bad.append("missing SYNC_DONE 0")
    if not any(ln.startswith("SYNC_DONE 1") and "ok=True" in ln for ln in done):
        bad.append("missing SYNC_DONE 1")
    summaries = [ln.strip() for ln in text.splitlines() if "ERROR SUMMARY" in ln]
    print("SYNC_SUMMARIES " + " | ".join(summaries[-4:]), flush=True)
    print(f"SYNC_FOREIGN_PCS {len(foreign)} SYNC_DONE_LINES {len(done)}", flush=True)
    if bad:
        print("SYNC_NEW " + "; ".join(bad), flush=True)
        raise SystemExit(1)
    print("SYNC_KNOWN_OK", flush=True)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--sync-log":
        classify_sync(sys.argv[2])
        return
    if len(sys.argv) != 2:
        raise SystemExit("usage: qlen_graph.py CAND.py | qlen_graph.py --sync-log LOG")
    mod = load(sys.argv[1])
    ok = True
    for i, shape in enumerate(SHAPES):
        ok = one(mod, shape, 5100 + i) and ok
    print("QLEN_GRAPH_OK" if ok else "QLEN_GRAPH_FAIL", flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
