import os
import sys
from pathlib import Path

import torch

os.environ["O11_SKIP_LAB"] = "1"
ROOT = Path(__file__).resolve().parents[4]
LAYER = ROOT / "problems" / "decode_layer"
sys.path.insert(0, str(LAYER))
import local_check as lc
import reference


def rdy(st):
    torch.cuda.synchronize()
    return int(st["rdy"].abs().sum())


def inverse_repack(mod, st, weights):
    checked = 0
    for name, gated in (("w13", True), ("w2", False)):
        for e in range(mod.LOCAL_EXPERTS):
            w = weights[name][e]
            sf = weights[name + "_sf"][e].view(torch.uint8)
            R, K2 = w.shape
            K = 2 * K2
            nrb = R // 16
            order = mod._ms_row_order(R, gated, w.device)
            wo = w[order]
            so = sf[order]
            q = st["kw_" + name + "_q"][e]
            scales = st["kw_" + name + "_s"][e]
            assert q.numel() * q.element_size() == w.numel()
            assert scales.numel() == sf.numel()
            rec = torch.empty((nrb, 64, 32, 4, 8), dtype=torch.uint8, device=w.device)
            word = q.to(torch.int64)
            for mh in range(2):
                for hk in range(2):
                    for half in range(2):
                        o = 2 * hk + mh
                        code = torch.zeros_like(word, dtype=torch.int64)
                        for b in range(4):
                            code |= ((word >> mod._ms_POS[o][half][b]) & 1) << b
                        rec[..., mh * 4 + hk * 2 + half] = code.to(torch.uint8)
            codes = rec.view(nrb, 64, 8, 4, 4, 2, 2, 2).permute(0, 5, 2, 1, 4, 6, 3, 7).reshape(R, K)
            original = torch.stack((wo & 0xF, wo >> 4), dim=-1).reshape(R, K)
            original = original * (so != 0).repeat_interleave(16, dim=1).to(torch.uint8)
            assert torch.equal(codes, original), (name, e, "codes")
            sf_rec = scales.view(nrb, 64, 8, 4, 2).permute(0, 4, 2, 1, 3).reshape(R, K // 16)
            assert torch.equal(sf_rec, so), (name, e, "scales")
            checked += 1
    print(f"REPACK OK: {checked} expert matrices; exact codes (zero-scale groups canonicalized) and scale bytes", flush=True)


class Boom(RuntimeError):
    pass


class CombineProxy:
    def __init__(self, ext):
        self.ext = ext

    def __getattr__(self, name):
        if name == "combine":
            def boom(*a, **k):
                raise Boom("injected combine failure")
            return boom
        return getattr(self.ext, name)


def fault_audits(mod, st):
    kw = st["kw"][256]
    assert mod._ms_dfl(kw[6]) and mod._ms_is_dfl(mod._ms_vid(*kw[2][1][:5], 1, 0, *kw[2][1][5:]))
    real_gemm2 = mod._ms_gemm2
    real_mkw_gemm = mod._mkw_gemm
    real_ext = mod._ms_EXT

    def boom_after():
        raise Boom("injected after cold K1")

    def cold_k2_failure(*a, **k):
        raise Boom("injected before cold K2")

    def hot_failure(which):
        count = [0]
        def wrapped(*a, **k):
            count[0] += 1
            if count[0] == which:
                raise Boom(f"injected before hot GEMM {which}")
            return real_mkw_gemm(*a, **k)
        return wrapped

    cases = ["after_k1", "cold_k2", "hot_k1", "hot_k2", "combine"]
    for trial, where in enumerate(cases):
        x, ids, tw = mod._mkw_synth(256, 6100 + trial, st["norm_w"].device)
        mod._ms_gemm2 = cold_k2_failure if where == "cold_k2" else real_gemm2
        mod._mkw_gemm = hot_failure(1 if where == "hot_k1" else 2) if where.startswith("hot_") else real_mkw_gemm
        mod._ms_EXT = CombineProxy(real_ext) if where == "combine" else real_ext
        fired = False
        try:
            mod._ms_kw_fused(x, ids, tw, st, kw, 0, mod.LOCAL_EXPERTS, boom_after if where == "after_k1" else None, False)
        except Boom:
            fired = True
        finally:
            mod._ms_gemm2 = real_gemm2
            mod._mkw_gemm = real_mkw_gemm
            mod._ms_EXT = real_ext
        assert fired, where
        left = rdy(st)
        assert left == 0, (where, left)
        ref = mod._ms_fused2(x, ids, tw, st, mod._ms_pick(st, 256), 0, mod.LOCAL_EXPERTS)
        got = mod._ms_kw_fused(x, ids, tw, st, kw, 0, mod.LOCAL_EXPERTS)
        torch.cuda.synchronize()
        err = mod._rel(got, ref)
        assert err < 1e-3 and rdy(st) == 0, (where, err)
        print(f"FAULT OK {where}: cleanup rdy=0; victim hybrid rel={err:.3e}", flush=True)

    x, ids, tw = mod._mkw_synth(256, 6299, st["norm_w"].device)
    st["rdy"].zero_()
    graph = torch.cuda.CUDAGraph()
    fired = False
    try:
        with torch.cuda.graph(graph):
            mod._ms_kw_fused(x, ids, tw, st, kw, 0, mod.LOCAL_EXPERTS, boom_after, False)
    except Boom:
        fired = True
    assert fired and rdy(st) == 0
    del graph
    got = mod._ms_kw_fused(x, ids, tw, st, kw, 0, mod.LOCAL_EXPERTS)
    torch.cuda.synchronize()
    assert rdy(st) == 0 and bool(torch.isfinite(got).all())
    print("FAULT OK graph-capture exception: no illegal reset during capture, counters remain zero, later eager call passes", flush=True)


def prepare_fallbacks(mod, state, weights):
    st = state["ms"]
    real_self = mod._mkw_selftest_bucket
    real_build = mod._mkw_build
    try:
        def fail_self(*a):
            raise Boom("injected self-test failure")
        mod._mkw_selftest_bucket = fail_self
        assert mod._mkw_prepare(st, weights) is True
        assert st["kw"] == {} and rdy(st) == 0
        x, ids, tw = mod._mkw_synth(256, 6401, st["norm_w"].device)
        got = mod._ms_moe_dispatch(x, ids, tw, st, None, mod._ms_pick(st, 256), False, {"mkw": 1})
        ref = mod._ms_fused2(x, ids, tw, st, mod._ms_pick(st, 256), 0, mod.LOCAL_EXPERTS)
        torch.cuda.synchronize()
        assert mod._rel(got, ref) == 0
        print("FALLBACK OK per-bucket self-test failure: board dispatch exact, rdy=0", flush=True)
    finally:
        mod._mkw_selftest_bucket = real_self
    assert mod._mkw_prepare(st, weights) is True and set(st["kw"]) == {256}

    try:
        def fail_build():
            raise Boom("injected build failure")
        mod._mkw_build = fail_build
        assert mod._mkw_prepare(st, weights) is None
        assert st["kw"] == {} and rdy(st) == 0
        print("FALLBACK OK global mkw build failure: mkw disabled, rdy=0", flush=True)
    finally:
        mod._mkw_build = real_build
    assert mod._mkw_prepare(st, weights) is True and set(st["kw"]) == {256}

    real_admit = mod._admit
    real_timed = mod._timed
    try:
        mod._admit = lambda name: False
        def forbidden(*a, **k):
            raise AssertionError("budget-skipped mkw ran")
        mod._timed = forbidden
        fake = {"ms": {"sf_fast": True, "rdy": st["rdy"], "w13_gs": st["w13_gs"]}}
        mod._mkw_maybe(fake, weights)
        assert "kw" not in fake["ms"]
        print("FALLBACK OK budget skip: no build/repack/self-test and no mkw plan state installed", flush=True)
    finally:
        mod._admit = real_admit
        mod._timed = real_timed


def ld_guards(mod):
    class N:
        def __init__(self, n): self.n = n
        def numel(self): return self.n
    small = {"k_cache": N(2**31 - 1), "v_cache": N(2**31 - 1)}
    large_k = {"k_cache": N(2**31), "v_cache": N(1)}
    large_v = {"k_cache": N(1), "v_cache": N(2**31)}
    assert mod._wv9_ld((128, 4, 2, 1, 15136), small) == (128, 4, 2, 1, 15136)
    for data in (large_k, large_v):
        assert mod._wv9_ld((128, 4, 2, 1, 15136), data) == (128, 4, 2, 1, 32)
        assert mod._wv9_ld((64, 6, 2, 1, 14848), data) == (64, 6, 2, 1, 0)
    cfg = {"page_size": 1, "window": 0, "q_len": 8, "batch": 32}
    wc = (132, (128, 4, 2, 1, 15136), "t")
    assert mod._wv9_usable({"wv9": mod._WV9["mod"]}, cfg, wc)
    print("WV9 LD GUARD OK: <2^31 retains LD; either cache >=2^31 selects compiled board TU/base config; plan-id check passes", flush=True)


def main():
    mod = lc.load_module(str(LAYER / "cand_o11a_frozen.py"))
    assert not mod.O11_LAB and not hasattr(mod, "_o11_lab")
    p = mod.DEFAULT_PLANS[256]
    assert p["mkw"] == 1 and p["a9_f"][1][1] == (128, 4, 2, 1, 15136)
    assert mod.DEFAULT_PLANS[128]["a9_f"][1][1] == (128, 4, 2, 1, 32)
    assert mod.DEFAULT_PLANS[8]["a9_f"][1][1] == (64, 6, 2, 1, 0)
    assert mod.DEFAULT_PLANS[256]["a9_s"][1][1] == (64, 6, 2, 1, 0)
    assert not mod.DEFAULT_PLANS[128].get("mkw")
    assert mod._board_route(p)["mkw"] == 0
    chain = mod._fallback_chain(p)
    assert chain[0].get("mkw") == 1 and chain[-3].get("mkw") == 0 and not chain[-1].get("mkw")
    print("BAKE/FALLBACK PLAN OK", flush=True)

    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    st = state["ms"]
    assert set(st["kw"]) == {256} and set(st["kw_min"]) == {256} and set(st["kw_mx"]) == {256}
    inverse_repack(mod, st, weights)
    ld_guards(mod)
    fault_audits(mod, st)
    prepare_fallbacks(mod, state, weights)
    print("FUNCTIONAL_AUDIT_OK", flush=True)


if __name__ == "__main__":
    main()
