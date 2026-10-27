"""Opus review (cz7 F3): judge-like replays through prepare() + kernel_fn.

prepare() on FRESH weights (seed 4242 by default); the S > 1 frozen entries this 70-SM GPU refuses only for cluster
co-residency are adopted the way the H200 judge does (common.load(force_coresident=True): lskc occupancy filter
bypassed, everything else is prepare()'s own decision incl. the on-device _lskc_check). _graph_time is counted during
prepare (frozen file: must be 0). Per shape: kernel_fn captured ONCE as a CUDA graph; every replay copies FRESH inputs
(new seed, normal / outliers) into the captured input, reads a 256 MB buffer (cold L2), replays, and runs
reference.check_implementation. lskc shapes also get 20 replays whose probe rows sit on EXCEPTION columns, compared
bit for bit with bf16(x * W[:, col]).
--adv: pooler gets a 2e-3 exception rate (must stay plain), qkv_gate gets 260 exceptions in one (bn32, S4) group
(qkv16 must stay plain; qkv1/8 keep lskc with a heavy group), unpooler gets 225 special values (+-0, subnormals,
min normal, 1e-30, exponents 2Q-1 / 2Q+16, 2^-40) in one (bn32, S1) group (must stay lskc and exact).
"""
import argparse
import sys
import time

import torch

import common as cm

reference = cm.reference
MS = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]
TESTS = [(1, "qkv_gate", "normal"), (7, "pooler", "normal"), (33, "o", "normal"), (130, "unpooler", "normal"),
         (5, "unpooler", "normal"), (8, "router", "normal"), (9, "router", "outliers"), (512, "qkv_gate", "outliers"),
         (1000, "unpooler", "outliers")]


def adversarialize(w, q_of):
    # pooler: rate guard
    p = w["pooler"]
    nz = int(2e-3 * p.numel())
    idx = torch.randperm(p.numel(), generator=torch.Generator().manual_seed(1))[:nz].to(p.device)
    p.view(-1)[idx] = 0.0
    # qkv_gate: 130 + 130 zeros in rows 0-15 / 16-31, cols < 2048
    qg = w["qkv_gate"]
    g = torch.Generator().manual_seed(2)
    for r0 in (0, 16):
        cols = torch.randperm(2048, generator=g)[:130]
        rows = r0 + torch.randint(16, (130,), generator=g)
        qg[rows.cuda(), cols.cuda()] = 0.0
    # unpooler: ~250 specials in rows 160-191 (one bn32 tile), all K
    u = w["unpooler"]
    q = q_of(u)
    pats = [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x8080, 0x0DA2, 0x8DA2, 0x2B80,
            ((2 * q - 1) << 7) | 0x55, 0x8000 | ((2 * q - 1) << 7) | 0x2A, ((2 * q + 16) << 7) | 0x11,
            0x8000 | ((2 * q + 16) << 7) | 0x7F]
    seen = set()
    while len(seen) < 225:
        r = 160 + int(torch.randint(32, (1,), generator=g))
        c = int(torch.randint(u.shape[1], (1,), generator=g))
        seen.add((r, c))
    for i, (r, c) in enumerate(sorted(seen)):
        b = pats[i % len(pats)]
        u.view(torch.int16)[r, c] = b - 65536 if b >= 32768 else b
    for r, c in ((0, 0), (8191, 4095), (1023, 0), (1024, 4095)):
        u.view(torch.int16)[r, c] = 0


def tensors(obj, path="state"):
    out = []
    if torch.is_tensor(obj):
        out.append((path, str(obj.dtype).replace("torch.", ""), tuple(obj.shape), obj.numel() * obj.element_size()))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out += tensors(v, f"{path}[{k!r}]")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out += tensors(v, f"{path}[{i}]")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--adv", action="store_true")
    args = ap.parse_args()
    mod = cm.load(force_coresident=True)
    weights = reference.generate_weights(args.seed)
    if args.adv:
        adversarialize(weights, lambda w: mod._lskc_pack(w)[0]["q"])
    ngt = {"n": 0}
    real_gt = mod._graph_time

    def gt(*a, **k):
        ngt["n"] += 1
        return real_gt(*a, **k)

    mod._graph_time = gt
    t0 = time.time()
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    print(f"[opus] prepare {time.time() - t0:.1f}s, _graph_time calls during prepare: {ngt['n']}", flush=True)
    lz = {k: c for k, c in sorted(state["table"].items()) if c[0] == "lskc"}
    print(f"[opus] lskc entries in use: {[(f'{l[:3]}{m}', mod._fmt(c)) for (l, m), c in lz.items()]}", flush=True)
    print(f"[opus] lskc layers in state: {sorted(state.get('lc', {}))}; prec_alt keys on lskc entries: "
          f"{[k for k in lz if k in state['prec_alt']]}", flush=True)
    for path, dt, shp, nb in tensors(state):
        if "lc" in path or dt not in ("bfloat16",):
            print(f"    {path:60s} {dt:9s} {shp} {nb / 2**20:.2f} MiB", flush=True)
    nbad_struct = 0
    if not args.adv:
        if set(lz) != set(mod.LSKC_TABLE):
            print(f"[opus] !! frozen table not fully adopted: missing {set(mod.LSKC_TABLE) - set(lz)}", flush=True)
            nbad_struct += 1
    else:
        want_plain = {k for k in mod.LSKC_TABLE if k[0] == "pooler"} | {("qkv_gate", 16)}
        want_lskc = set(mod.LSKC_TABLE) - want_plain
        okp = not (want_plain & set(lz))
        okl = want_lskc <= set(lz)
        print(f"[opus] ADV: pooler + qkv16 plain {okp}; qkv1/qkv8/unp16 lskc {okl}; pooler in lc "
              f"{'pooler' in state.get('lc', {})}", flush=True)
        nbad_struct += (not okp) + (not okl)

    calls = {"n": 0}
    real_run = mod._lskc_run

    def counting(*a, **k):
        calls["n"] += 1
        return real_run(*a, **k)

    mod._lskc_run = counting
    flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device="cuda")
    shapes = [(m, l, None) for l in ("pooler", "qkv_gate", "unpooler", "o", "router") for m in MS] + TESTS
    nbad, t0 = nbad_struct, time.time()
    for m, layer, dist0 in shapes:
        b = next((bb for bb in mod.M_BUCKETS if m <= bb), None)
        c = state["table"].get((layer, b)) if b else None
        is_lz = c is not None and c[0] == "lskc"
        data = reference.generate_input(m, layer, seed=7000 + m)
        static = {"x": data["x"].clone(), "config": data["config"]}
        calls["n"] = 0
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mod.kernel_fn(static, state)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        hit = calls["n"]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gout = mod.kernel_fn(static, state)
        reps = args.reps if m <= 64 else (3 if m >= 512 else 10)
        bad, worst, maxerr = 0, "", 0.0
        for r in range(reps):
            dist = dist0 or ("outliers" if r % 3 == 2 else "normal")
            fresh = reference.generate_input(m, layer, seed=100000 * m + 31 * r + 7 + 13 * len(layer), dist=dist)
            static["x"].copy_(fresh["x"])
            flush.sum()
            g.replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation({"x": static["x"], "config": data["config"]}, gout, weights)
            if not ok:
                bad += 1
                worst = msg
        exb, nz = 0, 0
        if is_lz:
            lc = state["lc"][layer]
            n = data["config"]["n"]
            ecols = lc["cols"][lc["rows"] < n].unique().tolist()
            w = weights[layer][:n].float()
            for r in range(20):
                x = reference.generate_input(m, layer, seed=555 * m + r)["x"].float()
                pr = list(range(r % 2 if m > 1 else 0, m, 2))
                cv = []
                for j, row in enumerate(pr):
                    x[row].zero_()
                    col, val = ecols[(r * 13 + j * 7) % len(ecols)], (-1) ** j * 2.0 ** (3 + (j + r) % 5)
                    x[row, col] = val
                    cv.append((col, val))
                static["x"].copy_(x.to(torch.bfloat16))
                flush.sum()
                g.replay()
                torch.cuda.synchronize()
                exp = torch.stack([w[:, col] * val for col, val in cv]).to(torch.bfloat16)
                gb, eb = gout[pr].view(torch.int16), exp.view(torch.int16)
                z = (gout[pr] == 0) & (exp == 0)
                nz += int(((gb != eb) & z).sum())
                if bool(((gb != eb) & ~z).any()):
                    exb += 1
                ok, msg = reference.check_implementation({"x": static["x"], "config": data["config"]}, gout, weights)
                if not ok:
                    exb += 1
                    worst = msg
        nbad += bad + exb
        tag = mod._fmt(c) if c else "-"
        lzmsg = f" | exc-col probes 20 replays {exb} bad ({nz} signed-zero-only)" if is_lz else ""
        print(f"[replay] {layer:9s} m={m:<4d} {tag:24s} lskc_calls={hit} {reps} replays {bad} bad{lzmsg}"
              + (f" | {worst[:140]}" if worst else ""), flush=True)
        if is_lz and hit != 1:
            print(f"[replay] !! {layer} m={m}: lskc entry but _lskc_run calls = {hit}", flush=True)
            nbad += 1
        del g
    print(f"[replay] {'ALL OK' if nbad == 0 else f'{nbad} BAD'} ({time.time() - t0:.0f}s)", flush=True)
    sys.exit(1 if nbad else 0)


if __name__ == "__main__":
    main()
