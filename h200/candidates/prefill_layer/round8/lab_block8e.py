

# ------------------------------------------------------------------ LAB 8e (round-8 lab 4): timed = F3 table
_G3 = (128, 192, 2, 1, 1, 1)
LAB8D_SETS = (
    (753, LAB8_COUNTS[753][0],
     (_PG, (128, 208, 2, 1, 1, 1), (128, 160, 2, 1, 1, 1), (128, 192, 1, 1, 1, 1), (128, 256, 1, 0, 1, 1)),
     ((128, 192, 2, 0),)),
    (753, LAB8_COUNTS[753][1],
     (_PG, (128, 208, 2, 1, 1, 1), (128, 160, 2, 1, 1, 1), (128, 192, 1, 1, 1, 1), (128, 256, 1, 0, 1, 1)),
     ((128, 192, 2, 0),)),
    (3012, LAB8_COUNTS[3012][0],
     (_G3, (128, 208, 2, 1, 1, 1), (128, 160, 2, 1, 1, 1), (128, 192, 1, 1, 1, 1), (128, 192, 2, 1, 1, 0),
      (128, 128, 2, 1, 1, 1), (64, 256, 2, 1, 1, 1), (256, 128, 2, 0, 1, 1)),
     ((128, 256, 2, 0), (128, 208, 2, 1, 0, 1), (128, 160, 2, 1, 0, 1), (256, 128, 2, 0, 0, 1))),
    (3012, LAB8_COUNTS[3012][1],
     (_G3, (128, 208, 2, 1, 1, 1), (128, 160, 2, 1, 1, 1), (128, 192, 1, 1, 1, 1), (128, 192, 2, 1, 1, 0),
      (128, 128, 2, 1, 1, 1), (64, 256, 2, 1, 1, 1), (256, 128, 2, 0, 1, 1)),
     ((128, 256, 2, 0), (128, 208, 2, 1, 0, 1), (128, 160, 2, 1, 0, 1), (256, 128, 2, 0, 0, 1))),
    (16384, LAB8_D16K,
     ((128, 256, 2, 0), (128, 192, 2, 1, 1, 1)),
     ((128, 256, 2, 0, 0, 1), (128, 256, 1, 0), (128, 208, 2, 1, 0, 1), (128, 192, 2, 1, 0, 1), (256, 128, 2, 0, 0, 1),
      (128, 256, 2, 0, 0, 1, 16))),
)


def _lab_layer4(state, flush, dev, gen, deadline, picks):
    """Paired in-layer A/B (skew 0.2): 1x753 / 4x753 / 2x1506 (3012 bucket) F3 vs picks / ov132 at 3012."""
    global BOOST_SKEW
    real = state["router_bias"].clone()
    skew0 = BOOST_SKEW
    try:
        BOOST_SKEW = 0.2
        boost, rpt, top = _router_boost(state, dev)
        state["router_bias"].copy_(real + boost)
        for B, L, tb in ((1, 753, 753), (4, 753, 3012), (2, 1506, 3012)):
            bm = state["tuned"][("moe", tb)]
            plans = [("f3", bm)]
            q1 = picks.get((tb, "G1"), bm[2])
            q2 = picks.get((tb, "G2"), bm[3])
            if (q1, q2) != tuple(bm[2:4]):
                plans.append((f"q {q1}/{q2}", bm[:2] + (q1, q2) + bm[4:]))
            if tb == 3012:
                plans.append(("ov132", tuple(bm[:5]) + (0, 132)))
                plans.append(("f2 3012", bm[:2] + ((128, 256, 2, 0), bm[3]) + bm[4:]))
            for seed_i in range(2 if B * L < 3012 or L == 753 else 1):
                if time.time() > deadline:
                    _lab_print("layer4 budget hit")
                    return
                data = _synth_case(B, 4096, "sliding", L, 1, dev, gen)
                base = _plan_for(data, state)
                ts = {p[0]: [] for p in plans}
                outs = {}
                for rnd in range(4):
                    order = plans if rnd % 2 == 0 else plans[::-1]
                    for n, mc in order:
                        if time.time() > deadline:
                            break
                        try:
                            pl = dict(base, moe=mc)
                            if rnd == 0:
                                outs[n] = [t_.clone() for t_ in _layer(data, state, pl)]
                            ts[n].append(_graph_time(lambda: _layer(data, state, pl), flush, reps=7))
                        except Exception as e:  # noqa: BLE001
                            ts[n].append(float("nan"))
                            _lab_print(f"layer4 B={B} {n} ERR {type(e).__name__}: {str(e)[:150]}")
                c = sorted(state["cnt"][:N_LOCAL].tolist(), reverse=True)
                ref = outs.get("f3")
                line = [f"layer4 B={B} T={B * L} #{seed_i} counts {c[:10]} sum {sum(c)}"]
                for n, _ in plans:
                    v = sorted(t for t in ts[n] if t == t)
                    med = v[len(v) // 2] if v else float("nan")
                    same = (n in outs and ref is not None and all(torch.equal(x_, y_) for x_, y_ in zip(outs[n], ref)))
                    line.append(f"{n} {med:.0f}us [{' '.join(f'{t:.0f}' for t in ts[n])}] {'same' if same else 'DIFF'}")
                _lab_print(" | ".join(line))
                del data, outs, ref
                state["cnt"].zero_()
                torch.cuda.empty_cache()
    finally:
        BOOST_SKEW = skew0
        state["router_bias"].copy_(real)


LAB_BUDGET_S = 180.0


def _lab(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    gen = torch.Generator(device=dev).manual_seed(4251)
    flush = torch.empty(512 << 18, dtype=torch.float32, device=dev)
    _lab_print(f"start: prepare elapsed {t0 - _PREP_T0[0]:.1f}s")
    end = min(t0 + LAB_BUDGET_S, _PREP_T0[0] + PREP_HARD_S)
    picks = {}
    for name, frac in (("q4", 0.45), ("layer4", 1.0)):
        dl = min(end, time.time() + frac * LAB_BUDGET_S)
        try:
            if name == "q4":
                rq = _lab_q3(state, flush, dev, gen, dl)
                for tb in (753, 3012, 16384):
                    for kind in ("G1", "G2"):
                        keys = [k for k in rq if k[0] == tb and k[1] == kind]
                        if not keys:
                            continue
                        base = next(s_ for s_ in LAB8D_SETS if s_[0] == tb)[2 if kind == "G1" else 3][0]
                        b, tot = _lab_best(rq, keys, (tb, kind, base))
                        picks[(tb, kind)] = b[2]
                        _lab_print(f"q4 pick T={tb} {kind} {b[2]} ({' '.join(f'{k[2]}:{v:.0f}' for k, v in sorted(tot.items(), key=lambda kv: kv[1])[:5])})")
            elif name == "layer4":
                _lab_layer4(state, flush, dev, gen, end - 8.0, picks)
        except Exception as e:  # noqa: BLE001
            _lab_print(f"{name} FAILED {type(e).__name__}: {str(e)[:300]}")
        state["cnt"].zero_()
        _lab_print(f"{name} done {time.time() - t0:.1f}s")
    del flush
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    _lab_print(f"total {time.time() - t0:.1f}s (prepare elapsed {time.time() - _PREP_T0[0]:.1f}s)")
