"""Opus pre-submit review (r7 lzk): judge-like replays incl. nearby m, through prepare() + kernel_fn.

prepare() on fresh weights; frozen lzk entries this 70-SM GPU refuses for co-residency are adopted the way the judge
would (encode + verify + _lzk_check), every other decision is prepare()'s own. Per shape: kernel_fn captured ONCE as a
CUDA graph, then N replays with fresh inputs copied into the captured buffer, cold L2, reference.check_implementation
on every replay. lzk shapes also get replays whose probe rows sit on EXCEPTION columns (bit-exact vs bf16(x*W)).
--adv: pooler gets 65 exceptions in one 16-row block (must fall back to plain BF16 in prepare), qkv_gate gets the
accepted adversarial matrix (CAP=64 in a block, +-0, subnormals, huge/tiny values).
"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exact_check as ec  # noqa: E402
import reference  # noqa: E402

MS = [1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 48, 64, 96, 128, 130, 192, 256, 300]
TESTS = [(1, "qkv_gate", "normal"), (7, "pooler", "normal"), (33, "o", "normal"), (130, "unpooler", "normal"),
         (5, "unpooler", "normal"), (8, "router", "normal"), (9, "router", "outliers"), (512, "qkv_gate", "outliers"),
         (1000, "unpooler", "outliers")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--adv", action="store_true")
    args = ap.parse_args()
    mod = ec.load(args.cand)
    weights = reference.generate_weights(args.seed)
    if args.adv:
        import adv_check
        q = mod._lzk_encode(weights["qkv_gate"])[0]["q"]
        weights["qkv_gate"] = adv_check.build_A(weights["qkv_gate"], q)
        w = weights["pooler"]
        b = w.view(torch.int16).to(torch.int32) & 0xFFFF
        hi7 = (b >> 8) & 0x7F
        inw = (hi7[:16] >= q) & (hi7[:16] < q + 8)
        need = 65 - int((~inw).sum())
        cols = torch.nonzero(inw[2]).flatten()[:need]
        w[2, cols] = 0.0
    t0 = time.time()
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    print(f"[opus] prepare {time.time() - t0:.1f}s", flush=True)
    lz_layers = sorted(state.get("lz", {}).keys())
    print(f"[opus] lzk layers kept after prepare: {lz_layers}", flush=True)
    # adopt frozen entries refused only for co-residency on this smaller GPU (the judge's H200 adopts them)
    forced = []
    for key, c in mod.LZK_TABLE.items():
        layer, m = key
        if state["table"][key][0] == "lzk":
            continue
        enc, why = mod._lzk_encode(weights[layer])
        if enc is not None:
            why = mod._lzk_verify(weights[layer], enc)
        if why is not None:
            print(f"[opus] {key}: not compressible here ({why}) -> stays {mod._fmt(state['table'][key])}", flush=True)
            continue
        if layer not in state.get("lz", {}):
            b = weights[layer].contiguous().view(torch.int16).to(torch.int32)
            hi7 = (b >> 8) & 0x7F
            nrows = 1024 if layer == "unpooler" else weights[layer].shape[0]
            ex = ~((hi7[:nrows] >= enc["q"]) & (hi7[:nrows] < enc["q"] + 8))
            enc["ecols"] = ex.nonzero(as_tuple=True)[1][:64].tolist()
            state.setdefault("lz", {})[layer] = {kk: enc[kk] for kk in ("wz", "rec", "q", "q4", "neg_wa", "nexc",
                                                                        "ecols")}
        n = mod._n_for(layer, m, weights[layer].shape[0])
        e = mod._lzk_check(c, layer, m, n, state, weights, torch.Generator(device="cuda").manual_seed(97531))
        if e:
            print(f"[opus] {key}: frozen entry FAILS _lzk_check here: {e}", flush=True)
            continue
        state["lz_inc"][key] = state["table"][key]
        state["table"][key] = c
        state["prec_alt"].pop(key, None)
        forced.append(f"{layer[:3]}{m}")
    print(f"[opus] adopted for co-residency only: {forced}", flush=True)
    lz = sorted(f"{l[:3]}{m}:{mod._fmt(c)}" for (l, m), c in state["table"].items() if c[0] == "lzk")
    print(f"[opus] lzk entries in use: {lz}", flush=True)
    if args.adv:
        bad_adv = [k for k, c in state["table"].items() if k[0] == "pooler" and c[0] == "lzk"]
        print(f"[opus] ADV pooler lzk entries (must be none): {bad_adv}; pooler in state['lz']: "
              f"{'pooler' in state.get('lz', {})}", flush=True)

    calls = {"n": 0}
    real_run = mod._lzk_run

    def counting(*a, **k):
        calls["n"] += 1
        return real_run(*a, **k)

    mod._lzk_run = counting
    flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device="cuda")
    shapes = [(m, l, None) for l in ("pooler", "qkv_gate", "unpooler", "o") for m in MS]
    shapes += [(m, "router", None) for m in (1, 8, 9, 16, 32)] + TESTS
    nbad, t0 = 0, time.time()
    zero_sign = [0]
    for m, layer, dist0 in shapes:
        b = next((bb for bb in mod.M_BUCKETS if m <= bb), None)
        c = state["table"].get((layer, b)) if b else None
        is_lzk = c is not None and c[0] == "lzk"
        data = reference.generate_input(m, layer, seed=7000 + m)
        static = {"x": data["x"].clone(), "config": data["config"]}
        calls["n"] = 0
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mod.kernel_fn(static, state)
        torch.cuda.current_stream().wait_stream(s)
        hit = calls["n"]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gout = mod.kernel_fn(static, state)
        reps = (args.reps if m in (1, 8, 16, 32) else 40) if is_lzk else (3 if m >= 512 else 10)
        bad, worst = 0, ""
        for r in range(reps):
            dist = dist0 or ("outliers" if r % 3 == 2 else "normal")
            fresh = reference.generate_input(m, layer, seed=100000 * m + 31 * r + 7, dist=dist)
            static["x"].copy_(fresh["x"])
            flush.fill_(float(r))
            g.replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation({"x": static["x"], "config": data["config"]}, gout, weights)
            if not ok:
                bad += 1
                worst = msg
        # probe rows on exception columns (the patch path), same captured graph
        exb = 0
        if is_lzk and layer in state.get("lz", {}):
            ecols = state["lz"][layer]["ecols"]
            n = data["config"]["n"]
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
                flush.fill_(float(r))
                g.replay()
                torch.cuda.synchronize()
                exp = torch.stack([w[:, col] * val for col, val in cv]).to(torch.bfloat16)  # exact products
                gb, eb = gout[pr].view(torch.int16), exp.view(torch.int16)
                diff = (gb != eb) & ~((gout[pr] == 0) & (exp == 0))  # +0 / -0 compare equal (as in the judge)
                nz = int(((gb != eb) & (gout[pr] == 0) & (exp == 0)).sum())
                if nz:
                    zero_sign[0] += nz
                if bool(diff.any()):
                    exb += 1
                    i, j = [int(v) for v in diff.nonzero()[0]]
                    print(f"    !! mismatch row {pr[i]} col {cv[i][0]} n {j}: got {int(gb[i, j]) & 0xFFFF:#06x} "
                          f"exp {int(eb[i, j]) & 0xFFFF:#06x} W {float(w[j, cv[i][0]]):.3e}", flush=True)
                ok, msg = reference.check_implementation({"x": static["x"], "config": data["config"]}, gout, weights)
                if not ok:
                    exb += 1
                    worst = msg
        nbad += bad + exb
        tag = mod._fmt(c) if c else "-"
        print(f"[replay] {layer:9s} m={m:<4d} {tag:26s} lzk_calls={hit} {reps} replays {bad} bad"
              + (f" | exc-col probes 20 replays {exb} bad" if is_lzk else "") + (f" | {worst[:140]}" if worst else ""),
              flush=True)
        if is_lzk and m <= 32 and hit != 1:
            print(f"[replay] !! {layer} m={m}: lzk entry but _lzk_run calls = {hit}", flush=True)
        del g
    print(f"[replay] signed-zero-only differences (x*(-0) -> +0 after the patch; numerically equal): {zero_sign[0]}",
          flush=True)
    print(f"[replay] {'ALL OK' if nbad == 0 else f'{nbad} BAD'} ({time.time() - t0:.0f}s)", flush=True)
    sys.exit(1 if nbad else 0)


if __name__ == "__main__":
    main()
