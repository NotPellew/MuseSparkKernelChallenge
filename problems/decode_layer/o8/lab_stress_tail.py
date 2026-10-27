

# ============================================================================ LAB o8-st (prepare only; information only)
# Judge-like replay check of the frozen plans' T256-bucket MoE kernels (the MoE track's r15_f2 a4both pair, adopted in
# check 764e75ce92af4913 and replay-checked there at T256 only) at nearby token counts of the bucket (verify shapes
# B17/B20/B25/B32 x 8 = T136/160/200/256, sliding + full): the layer with the frozen plan is captured ONCE per shape,
# then for each of LAB_ST_REPS fresh synthetic inputs (copied into the static tensors, 512 MB flush) the replay's outputs
# are compared with an eager run of the same plan with the r15 table kernels (mk1/mk2 off) on the same input. Runs
# before the cz lab; restores nothing (it changes no state). Also times both plans' graphs per shape (cold L2):
# whether a4 (tuned at bs256) is not slower than the r15 table at the bucket's smaller token counts.
LAB_ST = True
LAB_ST_REPS = 12
LAB_ST_SHAPES = ((17, 8), (20, 8), (25, 8), (32, 8))
LAB_ST_ROUNDS = 3


def _lab_st_copy(dst, src_):
    for k, v in src_.items():
        if isinstance(v, torch.Tensor):
            assert dst[k].shape == v.shape and dst[k].dtype == v.dtype, k
            dst[k].copy_(v)


def _lab_stress(state, flush):
    t0 = time.time()
    dev = state["qkv_gate"].device
    lines = []
    for batch, q_len in LAB_ST_SHAPES:
        T = batch * q_len
        plan = _plan_for(state, T)
        ref_plan = dict(plan, mk1=None, mk2=None)
        if plan.get("mk1") is None and plan.get("mk2") is None:
            lines.append(f"[st] T{T}: plan has no mk override, skipped")
            continue
        for layer in ("sliding", "full"):
            if _cz_left() < 30:
                lines.append(f"[st] budget hit before T{T}{layer[0]}")
                break
            data = _synthetic_input(batch, q_len, TUNE3_CTX, layer, dev, seed=7000 + T)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                _layer(data, state, plan)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = _layer(data, state, plan)
            bad, worst, incon = 0, 0.0, 0
            for i in range(LAB_ST_REPS):
                fresh = _synthetic_input(batch, q_len, TUNE3_CTX, layer, dev, seed=7100 + 31 * i + T)
                _lab_st_copy(data, fresh)
                del fresh
                flush.sum()
                g.replay()
                torch.cuda.synchronize()
                got = [t.clone() for t in out]
                ref = _layer(data, state, ref_plan)
                torch.cuda.synchronize()
                if not (bool(torch.isfinite(got[0]).all()) and bool(torch.isfinite(got[1]).all())):
                    bad += 1
                    continue
                same = (got[2].sort(-1).values == ref[2].sort(-1).values).all(-1)
                if float(same.float().mean()) < 0.5:
                    incon += 1
                    continue
                e = max(_rel(got[0][same], ref[0][same]), _rel(got[1][same], ref[1][same]))
                worst = max(worst, e)
                bad += int(not e < 2e-2)
            # timing: the frozen plan's graph vs the r15-table plan's graph on the last input (cold L2, interleaved)
            tm = ""
            try:
                s2 = torch.cuda.Stream()
                s2.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s2):
                    _layer(data, state, ref_plan)
                torch.cuda.current_stream().wait_stream(s2)
                torch.cuda.synchronize()
                g2 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g2):
                    _layer(data, state, ref_plan)
                ts = {"a4": [], "r15": []}
                for _ in range(LAB_ST_ROUNDS):
                    for nm, gg in (("a4", g), ("r15", g2)):
                        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                              for _ in range(TUNE_REPS)]
                        for e0, e1 in ev:
                            flush.sum()
                            e0.record()
                            gg.replay()
                            e1.record()
                        torch.cuda.synchronize()
                        v = sorted(e0.elapsed_time(e1) * 1e3 for e0, e1 in ev)
                        ts[nm].append(v[len(v) // 2])
                med = {k: statistics.median(v) for k, v in ts.items()}
                tm = f" | us a4 {med['a4']:.1f} r15 {med['r15']:.1f} d {med['a4'] - med['r15']:+.1f}"
                del g2
            except Exception as e:  # noqa: BLE001
                tm = f" | timing ERR {type(e).__name__}"
            lines.append(f"[st] T{T}{layer[0]} (B{batch} q{q_len}): {bad}/{LAB_ST_REPS} bad, {incon} inconclusive, "
                         f"worst rel {worst:.1e}" + tm)
            del g, data, out
            torch.cuda.empty_cache()
    print(f"[lab-st] {time.time() - t0:.1f}s")
    print("\n".join(lines), flush=True)


_prepare_frozen0 = _prepare_frozen


def _prepare_frozen_st(weights):
    """The frozen prepare, then the replay check (before the cz lab, which calls _prepare_frozen)."""
    st = _prepare_frozen0(weights)
    if LAB_ST and (torch.cuda.get_device_capability()[0] >= 9 or LAB_CZ_FORCE_LOCAL):
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=st["qkv_gate"].device)
        try:
            _lab_stress(st, flush)
        except Exception as e:  # noqa: BLE001
            print(f"[lab] stress FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
        torch.cuda.synchronize()
        del flush
        torch.cuda.empty_cache()
    return st


_prepare_frozen = _prepare_frozen_st
