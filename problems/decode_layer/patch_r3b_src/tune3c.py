# ============================================================================ round 3c: lsk PDL modes A/B (prepare only)
TUNE3C = True
TUNE3C_ADOPT = True


def _tune3c(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines = []
    for b in (1, 8, 16, 32):
        if time.time() - t0 > TUNE3_BUDGET_S:
            lines.append(f"[r3c] budget hit before T{b}: plan kept")
            continue
        base = dict(state["plans"][b])
        keys = [k for k, v in base.items() if isinstance(v, tuple) and len(v) == 3 and v[0] == "lsk"]
        if not keys:
            continue

        def setp(plan, ks, u):
            out = dict(plan)
            for k in ks:
                c = out[k]
                out[k] = (c[0], c[1][:4] + (u,), c[2])
            return out

        cands = [("base", base), ("all_w2", setp(base, keys, 2)), ("all_w3", setp(base, keys, 3))]
        cands += [(f"only_{k}_w2", setp(base, [k], 2)) for k in keys if k != "router"]
        state["plans"][b] = _ab_bucket(state, b, cands, flush, lines, "r3c")
    # verify buckets: cuBLAS on transposed pooler / unpooler copies (the bf16 track's m >= 128 winners)
    for b in (128, 256):
        if time.time() - t0 > TUNE3_BUDGET_S:
            break
        base = dict(state["plans"][b])
        cands = [("base", base), ("poolT", dict(base, pooler=("cublasT",))), ("unpT", dict(base, unpooler=("cublasT",))),
                 ("bothT", dict(base, pooler=("cublasT",), unpooler=("cublasT",)))]
        state["plans"][b] = _ab_bucket(state, b, cands, flush, lines, "r3c")
    del flush
    print(f"[tune3c] {time.time() - t0:.1f}s {torch.cuda.get_device_name()}")
    print("\n".join(lines), flush=True)
    print("[plans_r3c] " + repr({b: {k: v for k, v in state["plans"][b].items() if not k.startswith("_")}
                                 for b in (1, 8, 16, 32, 128, 256)}), flush=True)


