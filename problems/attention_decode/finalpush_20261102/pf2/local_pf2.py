"""Local RTX 5070 Ti (sm_120) checks for hard3_pf2 vs hard3_pf. Test copies come from local_exact/local_e2e.py's
local_copy (guard dropped, compute_89 PTX -> sm_120 SASS, OKC_SM90=0, `major >= 9` off; never candidates).

Part 1  the 14 q_len-1 judge tests + scored shapes: pf, pf again (A/A) and pf2 through reference.check_implementation;
        new-cache bytes must be equal, output bits equal wherever pf repeats itself (pf2's CUDA source is pf's).
Part 2  Kimi's witnesses with compact KV pools (only the pages the requests use), full layer, page 64:
        W1 B128/q1: 64 requests of 131072 cached tokens, then 64 of 16. pf takes the native flat kernel (local grid
           2 x 70 SMs = 140 CTAs: the partition model predicts 17 lost keys, all of request 127). pf2 takes _fallback.
        W2 B256/q8: 128 x 131072 then 128 x 16 on pf2 only (pf's flat q_len-8 kernel does not launch on sm_120:
           its dynamic shared memory exceeds the 99 KB per-block limit).
        Per run: the judge check, plus per-request lost-work evidence: new-token K/V cache rows that still hold the
        pool's old bytes (never written), and the requests whose output rows are off by more than 10 % rel L2.
Usage: python local_pf2.py <cand_hard3_pf.py> <cand_hard3_pf2.py> <workdir> [part1|part2|all]
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "local_exact"))
PROB = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, PROB)
import harness_ad as H  # noqa: E402
import reference  # noqa: E402
from local_e2e import local_copy  # noqa: E402


def compact_input(seq_lens, q_len, page=64, seed=1, device="cuda"):
    """generate_input's fields for a full layer, tp8, with the given lengths and a pool of only the used pages."""
    gen = torch.Generator(device=device).manual_seed(seed)
    hq, hkv, d = 16, 2, 64
    B = len(seq_lens)
    seq = torch.tensor(seq_lens, dtype=torch.int64, device=device)
    pages_per = (seq + q_len + page - 1) // page
    max_pages = int(pages_per.max())
    total = int(pages_per.sum())
    perm = torch.randperm(total, generator=gen, device=device).to(torch.int32)
    page_table = torch.full((B, max_pages), -1, dtype=torch.int32, device=device)
    off = 0
    for b in range(B):
        n = int(pages_per[b])
        page_table[b, :n] = perm[off:off + n]
        off += n
    k_cache = torch.empty((total, page, hkv, d), dtype=torch.float8_e4m3fn, device=device)
    v_cache = torch.empty_like(k_cache)
    step = 4096
    for p0 in range(0, total, step):   # unit-RMS keys, unit-scale values, in chunks (no full-size FP32 copy)
        p1 = min(total, p0 + step)
        k = torch.randn((p1 - p0, page, hkv, d), generator=gen, device=device)
        k_cache[p0:p1] = (k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.float8_e4m3fn)
        v_cache[p0:p1] = torch.randn((p1 - p0, page, hkv, d), generator=gen, device=device).to(torch.float8_e4m3fn)
    q = (2 * torch.randn((B, q_len, hq, d), generator=gen, device=device)).to(torch.bfloat16)
    k_new = (2 * torch.randn((B, q_len, hkv, d), generator=gen, device=device)).to(torch.bfloat16)
    v_new = torch.randn((B, q_len, hkv, d), generator=gen, device=device).to(torch.bfloat16)
    gate = torch.randn((B, q_len, hq * d), generator=gen, device=device).to(torch.bfloat16)
    qkv = torch.cat([q.flatten(2), k_new.flatten(2), v_new.flatten(2), gate], -1).reshape(B * q_len, -1)
    positions = (seq[:, None] + torch.arange(q_len, device=device)).reshape(-1)
    pos = positions.view(B, q_len)
    cache_loc = (torch.gather(page_table.long(), 1, pos // page) * page + pos % page).reshape(-1)
    return {
        "qkv": qkv, "positions": positions, "cache_loc": cache_loc,
        "cache_seqlens": (seq + q_len).to(torch.int32),
        "cu_seqlens_q": torch.arange(0, B * q_len + 1, q_len, dtype=torch.int32, device=device),
        "scheduler_metadata": None, "k_cache": k_cache, "v_cache": v_cache,
        "k_scale": torch.tensor(1.0, dtype=torch.float32, device=device),
        "v_scale": torch.tensor(1.0, dtype=torch.float32, device=device),
        "page_table": page_table, "seq_lens": seq.to(torch.int32),
        "config": {"batch": B, "q_len": q_len, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": d,
                   "page_size": page, "window": 0, "rope_theta": 0.0,
                   "qk_scale_factor": reference.QK_SCALE_FACTOR, "sm_scale": reference.SM_SCALE, "kv_scale": 1.0},
    }


def witness(name, mod, tag, seq_lens, q_len):
    data = compact_input(seq_lens, q_len)
    slots = reference.new_slots(data)   # [B, L] flat cache rows of the new tokens
    old_k = data["k_cache"].view(-1, 2, 64)[slots].view(torch.uint8).clone()   # the pool's bytes before the call
    old_v = data["v_cache"].view(-1, 2, 64)[slots].view(torch.uint8).clone()
    out = mod.kernel_fn(data)
    torch.cuda.synchronize()
    raw = reference.collect(data, out)
    ok, msg = reference.check_implementation(data, raw)
    # lost-work evidence, per request: a new-token K or V row still holding the pool's old bytes was never written
    out_, k_got, v_got = reference.unpack(raw, data["config"])
    ref_out = None
    kv_bad = ((k_got.view(torch.uint8) == old_k).flatten(2).all(2) | (v_got.view(torch.uint8) == old_v).flatten(2).all(2)).any(1)
    ref_own = reference.ref_kernel(data, new_kv=(k_got, v_got))[0].to(torch.bfloat16).float()
    o = out_.float().view(len(seq_lens), -1)
    r = ref_own.view(len(seq_lens), -1)
    rel = ((o - r).norm(dim=1) / r.norm(dim=1).clamp_min(1e-30))
    off = torch.nonzero(rel > 0.10).flatten().tolist()
    kvb = torch.nonzero(kv_bad).flatten().tolist()
    print(f"{'PASS' if ok else 'FAIL'} {name} [{tag}] judge check: {msg.split(' [')[0]}\n"
          f"    requests with an unwritten new K/V cache row: {len(kvb)} {kvb[:8]}{'...' if len(kvb) > 8 else ''}\n"
          f"    requests with output rel L2 > 10 %: {len(off)} {off[:8]}{'...' if len(off) > 8 else ''}; "
          f"max rel L2 {rel.max().item():.3e}", flush=True)
    del data, out, raw, out_, ref_out, ref_own
    torch.cuda.empty_cache()
    return ok, len(kvb), len(off)


def part1(mods):
    shapes = [s for s in H.TESTS + H.SCORED if H.parse(s).get("q_len", 1) == 1]
    bad = 0
    for i, shape in enumerate(shapes):
        kw = H.parse(shape)
        res = {}
        for t in ("pf", "pf_again", "pf2"):
            data = reference.generate_input(seed=9000 + i, **kw)
            out = mods["pf" if t == "pf_again" else t].kernel_fn(data)
            torch.cuda.synchronize()
            raw = reference.collect(data, out)
            ok, msg = reference.check_implementation(data, raw)
            n_out = out.numel() * 2
            res[t] = (ok, msg.split(" [")[0], raw[:n_out].clone(), raw[n_out:].clone())
            del data, out, raw
        cache_eq = torch.equal(res["pf"][3], res["pf2"][3]) and torch.equal(res["pf"][3], res["pf_again"][3])
        aa = torch.equal(res["pf"][2], res["pf_again"][2])
        eq = torch.equal(res["pf"][2], res["pf2"][2])
        good = all(r[0] for r in res.values()) and cache_eq and (eq or not aa)
        bad += 0 if good else 1
        print(f"{'OK ' if good else 'BAD'} {shape}: pf {res['pf'][1]} | pf2 {res['pf2'][1]} | cache bytes equal "
              f"{cache_eq} | output pf==pf (A/A) {aa}, pf==pf2 {eq}", flush=True)
        torch.cuda.empty_cache()
    print(f"PART1 {len(shapes) - bad}/{len(shapes)} q_len-1 shapes OK", flush=True)
    return bad


def main():
    pf_path, pf2_path, workdir = sys.argv[1:4]
    which = sys.argv[4] if len(sys.argv) > 4 else "all"
    os.makedirs(workdir, exist_ok=True)
    mods = {t: H.load_module(local_copy(pth, workdir, t)) for t, pth in (("pf", pf_path), ("pf2", pf2_path))}
    print("local SMs", torch.cuda.get_device_properties(0).multi_processor_count, flush=True)
    bad = 0
    if which in ("part1", "all"):
        bad += part1(mods)
    if which in ("part2", "all"):
        w1 = [131072] * 64 + [16] * 64
        ok_pf, kv_pf, off_pf = witness("W1 B128/q1 64x131072+64x16", mods["pf"], "pf native flat", w1, 1)
        ok2, kv2, off2 = witness("W1 B128/q1 64x131072+64x16", mods["pf2"], "pf2 fallback", w1, 1)
        w2 = [131072] * 128 + [16] * 128
        ok3, kv3, off3 = witness("W2 B256/q8 128x131072+128x16", mods["pf2"], "pf2 fallback", w2, 8)
        print(f"PART2 pf native lost work reproduced: {not ok_pf and (kv_pf > 0 or off_pf > 0)}; "
              f"pf2 W1 clean: {ok2 and kv2 == 0 and off2 == 0}; pf2 W2 clean: {ok3 and kv3 == 0 and off3 == 0}",
              flush=True)
        bad += 0 if (ok2 and kv2 == 0 and off2 == 0 and ok3 and kv3 == 0 and off3 == 0) else 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
