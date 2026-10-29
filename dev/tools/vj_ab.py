#!/usr/bin/env python3
"""Paired A/B for the vjeux rebase files. One process is one block.

Protocol (dev/kb/infra.md, "A/B protocol: noise vs real"), same timing as
problems/decode_layer/rebase/lab/ab_block.py: both variants prepared in this
process, CUDA-graph replay, a 256 MB read as the L2 flush before every
replay, cuda events around the replay, empty-graph cost subtracted. Which
side goes first alternates every rep, and the block's starting side
alternates. The parent runs >= 3 processes. A/A is the base against a second
build of itself (load_inline name changed).

Ratio in the JSON is B/A. A is the base file. B is the hardened file, or the
second base build in aa mode. abstat.py: REAL LOSS means B is slower.

usage (repo root):
  python3 dev/tools/vj_ab.py run moe|attn|prefill [--blocks 5] [--reps 24] [--out path]
  python3 dev/tools/vj_ab.py block moe|attn|prefill ab|aa BLOCK_INDEX

MoE input seeds (opt-in, 2026-10-29; unset = seed 4242 + bs for the 6 scored shapes, outputs unchanged):
  AB_SEED_BASE=B   seed B + bs for the 6 scored shapes (keys stay bsN)
  AB_SEEDS=list    comma list of entries, timed in scored-shape order; ONLY the listed shapes run:
                     judge     the judge's own case seeds of the 6 scored shapes (run 5c409ff9, JUDGE_SEEDS)
                     bs:seed   one routing of that shape, e.g. 256:123456
                   a shape with one seed keeps the key bsN; with several, keys are bsN.j (judge) and bsN.sSEED
  Either knob records {key: seed} in each block's _meta.seeds and prints AB_SEED lines.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FILES = {
    "moe": (
        os.path.join(ROOT, "problems/moe_w4a16/rebase/cand_vj_base.py"),
        os.path.join(ROOT, "problems/moe_w4a16/rebase/cand_vj_hard2.py"),
        "okc_moe_w4a16_v216x_",
        "okc_moe_w4a16_v216xaa_",
    ),
    "attn": (
        os.path.join(ROOT, "problems/attention_decode/rebase/cand_vj_base.py"),
        os.path.join(ROOT, "problems/attention_decode/rebase/cand_vj_hard.py"),
        "okc_attn_v298{tag}",
        "okc_attn_v298aa{tag}",
    ),
    "prefill": (
        os.path.join(ROOT, "problems/prefill_layer/rebase/cand_vj_base.py"),
        os.path.join(ROOT, "problems/prefill_layer/rebase/cand_vj_hard1.py"),
        "okc_prefill_moe_",
        "okc_prefill_moeaa_",
    ),
}


# the judge's case seeds of the 6 scored MoE shapes (problems/moe_w4a16/rebase/profiles/
# cand_vj_hard5.5c409ff9d51f4248.json, benchmarks[i].case.seed); same generator (reference.generate_input, CUDA)
JUDGE_SEEDS = {1: 8498658049937637325, 16: 8498681131784361766, 32: 8498704213631086208, 8: 8498727295477810651,
               128: 8498750377324535095, 256: 8498773459171259540}


def _moe_seed_plan(shapes):
    """[(key, bs, dist, seed)] and whether a seed knob is set. Default: bsN at 4242 + bs, every scored shape."""
    seeds_env, base_env = os.environ.get("AB_SEEDS", "").strip(), os.environ.get("AB_SEED_BASE", "").strip()
    if seeds_env and base_env:
        raise SystemExit("set AB_SEEDS or AB_SEED_BASE, not both")
    if base_env:
        b = int(base_env)
        return [(f"bs{bs}", bs, dist, b + bs) for bs, dist in shapes], True
    if not seeds_env:
        return [(f"bs{bs}", bs, dist, 4242 + bs) for bs, dist in shapes], False
    want = {}
    for tok in (x.strip() for x in seeds_env.split(",")):
        if not tok:
            continue
        if tok.lower() == "judge":
            for bs, sd in JUDGE_SEEDS.items():
                want.setdefault(bs, []).append(("j", sd))
        elif ":" in tok:
            bs, sd = tok.split(":", 1)
            want.setdefault(int(bs), []).append((f"s{int(sd)}", int(sd)))
        else:
            raise SystemExit(f"AB_SEEDS entry {tok!r}: use judge or bs:seed")
    bad = sorted(set(want) - {bs for bs, _ in shapes})
    if bad:
        raise SystemExit(f"AB_SEEDS: no scored shape bs {bad}")
    plan = []
    for bs, dist in shapes:
        lst = want.get(bs, [])
        for tag, sd in lst:
            plan.append((f"bs{bs}" if len(lst) == 1 else f"bs{bs}.{tag}", bs, dist, sd))
    return plan, True


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _aa_copy(src, old, new, tag):
    text = open(src, encoding="utf-8").read()
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"A/A rename anchor {old!r} count is {n} in {src}")
    dest = f"/tmp/vj_ab_aa_{tag}.py"
    with open(dest, "w", encoding="utf-8") as f:
        f.write(text.replace(old, new, 1))
    return dest


def _capture(fn):
    import torch

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, out


def _timer(flush, sink):
    """Event timer. The sum reads 256 MB and is the L2 flush; the events gate the replay after it."""
    import statistics

    import torch

    empty = torch.cuda.CUDAGraph()
    tmp = torch.zeros(1, device="cuda")
    with torch.cuda.graph(empty):
        tmp.add_(1)

    def timed(graph):
        torch.sum(flush, dim=0, out=sink)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        return start, end

    samples = []
    for _ in range(50):
        start, end = timed(empty)
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) * 1e3)
    overhead = statistics.median(samples)
    print(f"AB_OVERHEAD {overhead:.2f}us", flush=True)
    return timed, overhead


def _paired(timed, graph_a, graph_b, reps, b_first, overhead):
    import torch

    first = "B" if b_first else "A"
    other = "A" if first == "B" else "B"
    graphs = {"A": graph_a, "B": graph_b}
    times_a, times_b = [], []
    for rep in range(reps):
        seq = (first, other) if rep % 2 == 0 else (other, first)
        ev = {side: timed(graphs[side]) for side in seq}
        torch.cuda.synchronize()
        times_a.append(ev["A"][0].elapsed_time(ev["A"][1]) * 1e3 - overhead)
        times_b.append(ev["B"][0].elapsed_time(ev["B"][1]) * 1e3 - overhead)
    return times_a, times_b


def block(problem, mode, index):
    import statistics

    import torch

    base, hard, old, new = FILES[problem]
    # Opt-in. Default A stays the unmodified base. Set AB_A_PATH to measure a
    # one-line lab against a frozen candidate (hard3) instead of against base.
    a_path = os.environ.get("AB_A_PATH", "")
    if a_path:
        base = a_path
    if os.environ.get("AB_AA_OLD"):
        old = os.environ["AB_AA_OLD"]
    if os.environ.get("AB_AA_NEW"):
        new = os.environ["AB_AA_NEW"]
    override = os.environ.get("AB_B_PATH", "")
    if mode == "aa":
        b_path = _aa_copy(base, old, new, problem)
    elif override:
        b_path = override
    else:
        b_path = hard
    reps = int(os.environ.get("AB_REPS", "40"))
    b_first = index % 2 == 1
    # 2026-10-28 harness diag 0469 (dev/research/harness_diag/RESULT.md): the side prepared / captured SECOND runs
    # ~1 % slower at small, latency-bound shapes. Prepare and capture now follow the block order (b_first), and each
    # block records it in "_meta" for abstat v2.1's order-stratified / paired per-shape test.
    order = ("B", "A") if b_first else ("A", "B")
    mod_a = _load(base, f"abA_{problem}")
    mod_b = _load(b_path, f"abB_{problem}_{mode}")
    flush = torch.ones(64 * 1024, 1024, device="cuda")
    sink = torch.empty(1024, device="cuda")
    timed, overhead = _timer(flush, sink)
    print(f"AB_LOAD {problem} {mode} block={index} b_first={int(b_first)} reps={reps}", flush=True)

    if problem == "moe":
        sys.path.insert(0, os.path.join(ROOT, "problems/moe_w4a16"))
        import reference  # noqa: E402

        weights = reference.generate_weights(reference.WEIGHTS_SEED)
        states = {}
        for side in order:
            states[side] = (mod_a if side == "A" else mod_b).prepare({k: v.clone() for k, v in weights.items()})
        state_a, state_b = states["A"], states["B"]
        torch.cuda.synchronize()
        shapes = [(1, "normal"), (8, "normal"), (16, "normal"), (32, "normal"), (128, "normal"), (256, "normal")]
        plan, seeded = _moe_seed_plan(shapes)
        if seeded:
            for key, bs, dist, seed in plan:
                print(f"AB_SEED {key} bs{bs} {seed}", flush=True)

        def one(bs, dist, side, seed):
            data = reference.generate_input(bs, "ep8", seed=seed, dist=dist)
            mod, state = (mod_a, state_a) if side == "A" else (mod_b, state_b)
            graph, out = _capture(lambda: mod.kernel_fn(data, state))
            ok, msg = reference.check_implementation(data, out, weights)
            print(f"AB_CHECK {side} bs{bs} ok={ok} {str(msg).split(chr(10))[0][:160]}", flush=True)
            if not ok:
                raise SystemExit(1)
            return graph, data, out

        out = {}
        for key, bs, dist, seed in plan:
            cap = {side: one(bs, dist, side, seed) for side in order}
            (ga, data_a, out_a), (gb, data_b, out_b) = cap["A"], cap["B"]
            times_a, times_b = _paired(timed, ga, gb, reps, b_first, overhead)
            ratio = statistics.median(b / a for a, b in zip(times_a, times_b))
            out[key] = {"A": times_a, "B": times_b}
            print(f"AB_SHAPE {key} n={len(times_a)} B/A {ratio:.4f}", flush=True)
            del ga, gb, data_a, data_b, out_a, out_b, cap
            torch.cuda.empty_cache()
    elif problem == "attn":
        sys.path.insert(0, os.path.join(ROOT, "problems/attention_decode"))
        import harness_ad as H  # noqa: E402
        import reference  # noqa: E402

        def one(shape, side):
            kw = H.parse(shape)
            data = reference.generate_input(seed=4242, **kw)
            mod = mod_a if side == "A" else mod_b
            graph, out = _capture(lambda: mod.kernel_fn(data))
            ok, msg = reference.check_implementation(data, reference.collect(data, out))
            print(f"AB_CHECK {side} ok={ok} {msg.split(' [')[0][:160]}", flush=True)
            if not ok:
                raise SystemExit(1)
            return graph, data, out

        out = {}
        shapes = list(H.SCORED)
        extra = os.environ.get("AB_ATTN_EXTRA", "")
        if extra:
            shapes.extend(s for s in extra.split("||") if s)
        for shape in shapes:
            key = shape.replace(", ctx 80000, heads tp8", "").replace(", page 1", "").replace(", spread agentic", "")
            cap = {side: one(shape, side) for side in order}
            (ga, data_a, out_a), (gb, data_b, out_b) = cap["A"], cap["B"]
            times_a, times_b = _paired(timed, ga, gb, reps, b_first, overhead)
            ratio = statistics.median(b / a for a, b in zip(times_a, times_b))
            out[key] = {"A": times_a, "B": times_b}
            print(f"AB_SHAPE {key} n={len(times_a)} B/A {ratio:.4f}", flush=True)
            del ga, gb, data_a, data_b, out_a, out_b, cap
            torch.cuda.empty_cache()
    elif problem == "prefill":
        sys.path.insert(0, os.path.join(ROOT, "problems/prefill_layer"))
        import reference  # noqa: E402

        # Scored shapes (TASK.md). Block 0 is the only reference pass: a 64k
        # context check is a chunked FP32 SDPA, and later blocks time the same seed.
        shapes = [
            ("b1_slide_753", dict(batch=1, ctx=80000, layer="sliding", q_len=753, page=1, dist="soft")),
            ("b1_full_753", dict(batch=1, ctx=80000, layer="full", q_len=753, page=1, dist="soft")),
            ("b4_slide_753", dict(batch=4, ctx=80000, layer="sliding", q_len=753, page=1, dist="soft")),
            ("b4_full_753", dict(batch=4, ctx=80000, layer="full", q_len=753, page=1, dist="soft")),
            ("b1_full_16384_c0", dict(batch=1, ctx=0, layer="full", q_len=16384, page=1, dist="soft")),
            ("b1_slide_16384", dict(batch=1, ctx=32768, layer="sliding", q_len=16384, page=1, dist="soft")),
            ("b1_full_16384_c32", dict(batch=1, ctx=32768, layer="full", q_len=16384, page=1, dist="soft")),
            ("b1_full_16384_c64", dict(batch=1, ctx=65536, layer="full", q_len=16384, page=1, dist="soft")),
        ]
        weights = reference.generate_weights(reference.WEIGHTS_SEED)
        states = {}
        for side in order:
            states[side] = (mod_a if side == "A" else mod_b).prepare({k: v.clone() for k, v in weights.items()})
        state_a, state_b = states["A"], states["B"]
        torch.cuda.synchronize()
        # A/A is two builds of the base. The numeric gate already checks base.
        # Later blocks time the same seed, so one graph check on the A/B block is enough.
        do_check = index == 0 and mode == "ab"

        def ls_of(case):
            path = "/tmp/prefill_ls_cache.json"
            key = json.dumps(case, sort_keys=True)
            cache = {}
            if os.path.exists(path):
                try:
                    cache = json.loads(open(path, encoding="utf-8").read())
                except json.JSONDecodeError:
                    cache = {}
            if key not in cache:
                cache[key] = int(reference.case_fields(case, weights)["local_start"])
                tmp = path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(cache, f)
                os.replace(tmp, path)
                print(f"AB_LS {key} {cache[key]}", flush=True)
            return cache[key]

        def one(case, side):
            seeded = {**case, "seed": 4242, "local_start": ls_of({**case, "seed": 4242})}
            data = reference.generate_input(**seeded)
            mod, state = (mod_a, state_a) if side == "A" else (mod_b, state_b)

            def fn():
                return mod.kernel_fn(data, state)

            # Two warmups: kernel_fn allocates every call. The second settles the pool.
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                fn()
                fn()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = fn()
            graph.replay()
            torch.cuda.synchronize()
            if do_check:
                ok, msg = reference.check_implementation(data, reference.collect(data, out), weights)
                print(f"AB_CHECK {side} ok={ok} {str(msg).split(chr(10))[0][:180]}", flush=True)
                if not ok:
                    raise SystemExit(1)
            return graph, data, out

        out = {}
        for key, case in shapes:
            cap = {side: one(case, side) for side in order}
            (ga, data_a, out_a), (gb, data_b, out_b) = cap["A"], cap["B"]
            times_a, times_b = _paired(timed, ga, gb, reps, b_first, overhead)
            ratio = statistics.median(b / a for a, b in zip(times_a, times_b))
            out[key] = {"A": times_a, "B": times_b}
            print(f"AB_SHAPE {key} n={len(times_a)} B/A {ratio:.4f}", flush=True)
            del ga, gb, data_a, data_b, out_a, out_b, cap
            torch.cuda.empty_cache()
        if not do_check:
            print("AB_CHECK skipped block>0", flush=True)
    out["_meta"] = {"idx": index, "order": "".join(order)}
    if problem == "moe" and seeded:
        out["_meta"]["seeds"] = {key: seed for key, _, _, seed in plan}
    print("AB_JSON " + json.dumps(out), flush=True)


def _collect(problem, mode, blocks, reps, b_path=None):
    got = []
    env = {**os.environ, "AB_REPS": str(reps)}
    if b_path:
        env["AB_B_PATH"] = b_path
    # Do not drop a caller-supplied AB_B_PATH. `run` has no b_path argument and
    # the block reads that variable. hunks passes b_path, which overwrites it.
    for i in range(blocks):
        print(f"AB_BLOCK_START {problem} {mode} {i}", flush=True)
        proc = subprocess.Popen(
            [sys.executable, "-u", __file__, "block", problem, mode, str(i)],
            cwd=ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        lines = []
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if line.startswith("AB_JSON "):
                lines.append(line[8:])
        rc = proc.wait()
        if rc != 0:
            raise SystemExit(rc)
        if len(lines) != 1:
            raise SystemExit(f"block {problem} {mode} {i} produced {len(lines)} JSON lines")
        got.append(json.loads(lines[0]))
        print(f"AB_BLOCK_DONE {problem} {mode} {i}", flush=True)
    return got


def run(argv):
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("problem", choices=("moe", "attn", "prefill"))
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.blocks < 3:
        raise SystemExit("need >= 3 blocks")
    doc = {
        "blocks": _collect(args.problem, "ab", args.blocks, args.reps),
        "aa": {"blocks": _collect(args.problem, "aa", args.blocks, args.reps)},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f)
    print(f"AB_WROTE {args.out}", flush=True)
    tool = os.path.join(os.path.dirname(__file__), "abstat.py")
    proc = subprocess.run([sys.executable, tool, args.out], cwd=ROOT)
    raise SystemExit(proc.returncode)


def run_hunks(argv):
    """One process, several B files, one shared A/A. Writes one abstat JSON per hunk."""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("problem", choices=("moe", "attn", "prefill"))
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--reps", type=int, default=24)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--hunk", action="append", required=True, help="name=path")
    args = ap.parse_args(argv)
    if args.blocks < 3:
        raise SystemExit("need >= 3 blocks")
    hunks = []
    for item in args.hunk:
        name, path = item.split("=", 1)
        if not os.path.isfile(path):
            raise SystemExit(f"missing hunk {path}")
        hunks.append((name, os.path.abspath(path)))
    os.makedirs(args.outdir, exist_ok=True)
    print(f"AB_HUNKS {args.problem} n={len(hunks)} blocks={args.blocks} reps={args.reps}", flush=True)
    aa = _collect(args.problem, "aa", args.blocks, args.reps)
    tool = os.path.join(os.path.dirname(__file__), "abstat.py")
    for name, path in hunks:
        print(f"AB_HUNK_START {name} {path}", flush=True)
        doc = {"blocks": _collect(args.problem, "ab", args.blocks, args.reps, b_path=path), "aa": {"blocks": aa}}
        out = os.path.join(args.outdir, f"{name}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        print(f"AB_WROTE {out}", flush=True)
        subprocess.run([sys.executable, tool, out], cwd=ROOT, check=False)
        print(f"AB_HUNK_DONE {name}", flush=True)
    print("AB_HUNKS_DONE", flush=True)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: vj_ab.py run|hunks|block ...")
    cmd = sys.argv[1]
    if cmd == "run":
        run(sys.argv[2:])
    elif cmd == "hunks":
        run_hunks(sys.argv[2:])
    elif cmd == "block":
        problem, mode, index = sys.argv[2], sys.argv[3], int(sys.argv[4])
        if mode not in ("ab", "aa") or problem not in FILES:
            raise SystemExit("block expects moe|attn|prefill ab|aa INDEX")
        block(problem, mode, index)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
