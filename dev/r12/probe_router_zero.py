"""Local probe of two ways to drop rk_zero while keeping the router split.

Not a check. Compares the frozen tmap path with:
  * tma ATOMIC=2: partials atomic-add into a workspace tile that the last CTA
    copies out and re-zeros. The zero lives in the kernel. No spin.
  * first-writer: one CTA stores the tile, the others atomic-add onto it, then
    the last CTA clears the counters. Bounded spin, skipped when the grid
    cannot be resident (a spin there would be wrong, and an unbounded one hangs).

usage: dev/gpurun bash -c 'CUDA_HOME=/usr/local/cuda-13.4 .venv-judge/bin/python dev/r12/probe_router_zero.py'
"""
import importlib.util
import os
import sys

import torch
import triton
import triton.language as tl

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
path = os.path.join(HERE, "cand_r12_a.py")
spec = importlib.util.spec_from_file_location("cand_r12_a_probe", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

import reference


@triton.jit
def _fw_kernel(x_desc, w_desc, w2_desc, out_ptr, claim_ptr, ready_ptr, done_ptr,
               M, nkb, split, stride_om,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SWAP: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    kb0 = pid_k * nkb // split
    kb1 = (pid_k + 1) * nkb // split
    m0 = pid_m * BM
    n0 = pid_n * BN
    if SWAP:
        acc = tl.zeros((BN, BM), dtype=tl.float32)
    else:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(kb0, kb1):
        k = kb * BK
        a = x_desc.load([m0, k])
        b = w_desc.load([n0, k])
        b2 = w2_desc.load([n0, k])
        if SWAP:
            acc = tl.dot(b, a.T, acc)
            acc = tl.dot(b2, a.T, acc)
        else:
            acc = tl.dot(a, b.T, acc)
            acc = tl.dot(a, b2.T, acc)
    offs_m = m0 + tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BN)
    if SWAP:
        out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
        mask = offs_m[None, :] < M
    else:
        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :]
        mask = offs_m[:, None] < M
    tile = pid_m * tl.num_programs(0) + pid_n
    claim = tl.atomic_add(claim_ptr + tile, 1, sem="acq_rel", scope="gpu")
    if claim == 0:
        tl.store(out_ptrs, acc, mask=mask)
        tl.atomic_xchg(ready_ptr + tile, 1, sem="release", scope="gpu")
    else:
        ready = tl.atomic_add(ready_ptr + tile, 0, sem="acquire", scope="gpu")
        # Fixed trip count, no break: Triton rejects break here. The K loop
        # is already done, so a resident first-writer publishes within a few loads.
        for _it in tl.static_range(16):
            if ready == 0:
                ready = tl.atomic_add(ready_ptr + tile, 0, sem="acquire", scope="gpu")
        if ready != 0:
            tl.atomic_add(out_ptrs, acc, mask=mask, sem="relaxed", scope="gpu")
    fin = tl.atomic_add(done_ptr + tile, 1, sem="acq_rel", scope="gpu")
    if fin == split - 1:
        tl.atomic_xchg(claim_ptr + tile, 0, sem="relaxed", scope="gpu")
        tl.atomic_xchg(ready_ptr + tile, 0, sem="relaxed", scope="gpu")
        tl.atomic_xchg(done_ptr + tile, 0, sem="relaxed", scope="gpu")


@triton.jit
def _pz_kernel(x_desc, w_desc, w2_desc, out_ptr, ready_ptr, done_ptr,
               M, nkb, split, stride_om,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SWAP: tl.constexpr):
    """Zero the output tile from split 0 before the K loop, then every split atomic-adds."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    m0 = pid_m * BM
    n0 = pid_n * BN
    offs_m = m0 + tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BN)
    if SWAP:
        out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
        mask = offs_m[None, :] < M
        acc = tl.zeros((BN, BM), dtype=tl.float32)
    else:
        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :]
        mask = offs_m[:, None] < M
        acc = tl.zeros((BM, BN), dtype=tl.float32)
    tile = pid_m * tl.num_programs(0) + pid_n
    if pid_k == 0:
        tl.store(out_ptrs, acc, mask=mask)
        tl.atomic_xchg(ready_ptr + tile, 1, sem="release", scope="gpu")
    kb0 = pid_k * nkb // split
    kb1 = (pid_k + 1) * nkb // split
    for kb in range(kb0, kb1):
        k = kb * BK
        a = x_desc.load([m0, k])
        b = w_desc.load([n0, k])
        b2 = w2_desc.load([n0, k])
        if SWAP:
            acc = tl.dot(b, a.T, acc)
            acc = tl.dot(b2, a.T, acc)
        else:
            acc = tl.dot(a, b.T, acc)
            acc = tl.dot(a, b2.T, acc)
    if pid_k != 0:
        ready = tl.atomic_add(ready_ptr + tile, 0, sem="acquire", scope="gpu")
        for _it in tl.static_range(32):
            if ready == 0:
                ready = tl.atomic_add(ready_ptr + tile, 0, sem="acquire", scope="gpu")
        if ready != 0:
            tl.atomic_add(out_ptrs, acc, mask=mask, sem="relaxed", scope="gpu")
    else:
        tl.atomic_add(out_ptrs, acc, mask=mask, sem="relaxed", scope="gpu")
    fin = tl.atomic_add(done_ptr + tile, 1, sem="acq_rel", scope="gpu")
    if fin == split - 1:
        tl.atomic_xchg(ready_ptr + tile, 0, sem="relaxed", scope="gpu")
        tl.atomic_xchg(done_ptr + tile, 0, sem="relaxed", scope="gpu")


def _err(out, ref):
    if not bool(torch.isfinite(out).all()):
        return False, "nonfinite"
    rel = float((out.double() - ref.double()).norm() / ref.double().norm().clamp(min=1e-30))
    return True, rel


def _capture(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def _paired(g_inc, g_cand, flush, reps=8):
    ev_i, ev_c = [], []
    for i in range(reps):
        seq = ((g_inc, ev_i), (g_cand, ev_c)) if i % 2 == 0 else ((g_cand, ev_c), (g_inc, ev_i))
        for g, bucket in seq:
            flush.sum()
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            b.record()
            bucket.append((a, b))
    torch.cuda.synchronize()
    ti = sorted(a.elapsed_time(b) * 1e3 for a, b in ev_i)[len(ev_i) // 2]
    tc = sorted(a.elapsed_time(b) * 1e3 for a, b in ev_c)[len(ev_c) // 2]
    ratios = sorted((c.elapsed_time(d) / a.elapsed_time(b)) for (a, b), (c, d) in zip(ev_i, ev_c) if a.elapsed_time(b) > 0)
    return ti, tc, ratios[len(ratios) // 2]


def main():
    weights = reference.generate_weights(1234)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    dev = weights["router"].device
    props = torch.cuda.get_device_properties(dev)
    sms = props.multi_processor_count
    print(f"PROBE sms={sms} name={props.name}", flush=True)
    n = int(weights["router"].shape[0])
    k = int(weights["router"].shape[1])
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    cfgs = {
        32: (32, 64, 128, 16, 4, 5, 1, 1),
        128: (128, 64, 64, 33, 4, 4, 0, 1),
        256: (128, 64, 64, 16, 4, 4, 0, 1),
    }
    for m, cfg in cfgs.items():
        bm, bn, bk, split, nw, ns, sw, _at = cfg
        grid = (n // bn) * split * ((m + bm - 1) // bm)
        gen = torch.Generator(device=dev).manual_seed(9000 + m)
        x = mod._synthetic_x(m, k, gen, dev)
        ref = x.double() @ weights["router"][:n].double().T
        cfg2 = (bm, bn, bk, split, nw, ns, sw, 2)
        slot = mod._tma_zslot(state, "router", m, cfg2)

        def inc(x=x, m=m, n=n, k=k):
            return mod.kernel_fn({"x": x, "config": {"m": m, "n": n, "k": k, "layer": "router"}}, state)

        def cand(x=x, n=n, cfg2=cfg2, slot=slot):
            return mod._tma(x, "router", n, cfg2, state, slot)

        # TMA2 already measured on this GPU: m=128 ratio 1.0777, m=256 ratio 1.0556,
        # both precise and poison-clean, both slower than tmap. Not re-run here.

        # Resident split: this GPU has 70 SMs, so the scored grids (132 and 128)
        # cannot all be resident. Compare first-writer against _tmap at the
        # largest split that fits, which is a protocol test, not the scored split.
        tiles = (n // bn) * ((m + bm - 1) // bm)
        sp = min(split, max(2, sms // tiles))
        if tiles * sp > sms:
            print(f"FW m={m} skip tiles={tiles} split={sp} grid={tiles * sp} sms={sms}", flush=True)
            continue
        cfg_f = (bm, bn, bk, sp, nw, ns, sw, 1)
        ntiles = tiles
        claim = torch.zeros(ntiles, dtype=torch.int32, device=dev)
        ready = torch.zeros(ntiles, dtype=torch.int32, device=dev)
        done_b = torch.zeros(ntiles, dtype=torch.int32, device=dev)
        wd = mod._tma_wdesc(state, "router_hi", n, bn, bk)
        wd2 = mod._tma_wdesc(state, "router_lo", n, bn, bk)

        def tmap_call(x=x, n=n, cfg_f=cfg_f):
            return mod._tmap(x, n, cfg_f, state)

        def fw(x=x, m=m, n=n, k=k, bm=bm, bn=bn, bk=bk, sp=sp, sw=sw, nw=nw, ns=ns,
               claim=claim, ready=ready, done_b=done_b, wd=wd, wd2=wd2):
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            xd = mod._TDesc.from_tensor(x, [bm, bk])
            _fw_kernel[(n // bn, sp, (m + bm - 1) // bm)](
                xd, wd, wd2, out, claim, ready, done_b, m, k // bk, sp, out.stride(0),
                BM=bm, BN=bn, BK=bk, SWAP=bool(sw), num_warps=nw, num_stages=ns)
            return out

        et = 1.0
        try:
            yt = tmap_call()
            torch.cuda.synchronize()
            okt, et = _err(yt, ref)
            z = fw()
            z = fw()
            torch.cuda.synchronize()
            okf, ef = _err(z, ref)
            print(f"FW m={m} split={sp} grid={tiles * sp} eager tmap={et if okt else 'bad'} "
                  f"fw={ef if okf else 'bad'} claim={int(claim.sum())}", flush=True)
            if not (okt and okf and ef <= max(5e-5, 4 * et)):
                print(f"FW m={m} PREC FAIL", flush=True)
                continue
            held = {}

            def fw_hold():
                held["y"] = fw()

            g_f = _capture(fw_hold)
            held["y"].fill_(float("nan"))
            g_f.replay()
            torch.cuda.synchronize()
            okp, ep = _err(held["y"], ref)
            g_t = _capture(tmap_call)
            ti, tc, ratio = _paired(g_t, g_f, flush)
            print(f"FW m={m} split={sp} {tc:.2f} {(1 - ratio) * 100:.2f}% {ratio:.4f} tmap={ti:.2f} "
                  f"poison={ep if okp else 'bad'}", flush=True)
            del g_f, g_t
        except Exception as ex:  # noqa: BLE001
            print(f"FW m={m} FAIL {type(ex).__name__}: {str(ex)[:800]}", flush=True)
            try:
                torch.cuda.synchronize()
            except Exception:
                torch.cuda.empty_cache()

        ready.zero_()
        done_b.zero_()

        def pz(x=x, m=m, n=n, k=k, bm=bm, bn=bn, bk=bk, sp=sp, sw=sw, nw=nw, ns=ns,
               ready=ready, done_b=done_b, wd=wd, wd2=wd2):
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            xd = mod._TDesc.from_tensor(x, [bm, bk])
            _pz_kernel[(n // bn, sp, (m + bm - 1) // bm)](
                xd, wd, wd2, out, ready, done_b, m, k // bk, sp, out.stride(0),
                BM=bm, BN=bn, BK=bk, SWAP=bool(sw), num_warps=nw, num_stages=ns)
            return out

        try:
            z = pz()
            z = pz()
            torch.cuda.synchronize()
            okz, ez = _err(z, ref)
            print(f"PZ m={m} split={sp} eager {ez if okz else 'bad'} ready={int(ready.sum())}", flush=True)
            if not (okz and ez <= max(5e-5, 4 * et)):
                print(f"PZ m={m} PREC FAIL", flush=True)
                continue
            held = {}

            def pz_hold():
                held["y"] = pz()

            g_z = _capture(pz_hold)
            held["y"].fill_(float("nan"))
            g_z.replay()
            torch.cuda.synchronize()
            okp, ep = _err(held["y"], ref)
            g_t = _capture(tmap_call)
            ti, tc, ratio = _paired(g_t, g_z, flush)
            print(f"PZ m={m} split={sp} {tc:.2f} {(1 - ratio) * 100:.2f}% {ratio:.4f} tmap={ti:.2f} "
                  f"poison={ep if okp else 'bad'}", flush=True)
            del g_z, g_t
        except Exception as ex:  # noqa: BLE001
            print(f"PZ m={m} FAIL {type(ex).__name__}: {str(ex)[:500]}", flush=True)
            try:
                torch.cuda.synchronize()
            except Exception:
                torch.cuda.empty_cache()
    print("PROBE DONE", flush=True)


if __name__ == "__main__":
    main()
