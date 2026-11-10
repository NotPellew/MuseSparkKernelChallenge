#!/usr/bin/env python3
"""CPU fixtures for M0e (no GPU, no compiler, no weights): packing, statistics, mixed routes, norm known answer,
fault injection, weight lifecycle, EP checks and static patch properties.

  CUDA_VISIBLE_DEVICES= OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun .venv/bin/python -I -B \
      serving/m0e_rebase_297e54fd_20261110/tests/fixtures_cpu.py --tree <M0e tree from make_tree.sh> [--quick]

Prints one OK / FAIL line per fixture and a final count (capture it as tests/out/fixtures_cpu.log); writes
tests/out/fixtures_cpu.json. --quick skips the
two full-size (32-expert) bank fixtures.
REBASE-297: stock's finalize on 297e54fd runs its Triton kernel at every width when given slot ids (as stock Marlin
calls it), so the norm known answer runs that kernel in triton's CPU interpreter (TRITON_INTERPRET=1, set below).
"""
import os

os.environ["TRITON_INTERPRET"] = "1"  # REBASE-297: before triton is imported (the finalize imports it lazily)
import argparse
import ast
import io
import json
import logging
import re
import sys
import textwrap
import time
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import prove_device_code as P  # noqa: E402

GATE_LIB = REPO / "serving/m0_20261104_gate/box/gate_lib.py"
L59 = REPO / "h200/results/gate_20261104T190317Z/raw_results/03_measure/run/items/L59.r2.json"
RESULTS = []


def check(name: str, cond: bool, detail="") -> None:
    RESULTS.append((name, bool(cond), str(detail)))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def raises(fn, exc_type, *args, **kw):
    try:
        fn(*args, **kw)
    except exc_type as exc:
        return exc
    return None


# ------------------------------------------------------------------------------------------- stubs
class StubParallel:
    def __init__(self, size=8, rank=2):
        self.moe_ep_size, self.moe_ep_rank = size, rank


class StubNorm(torch.nn.Module):
    def __init__(self, eff_bf16: torch.Tensor, eps=1e-8):
        super().__init__()
        self.weight = torch.nn.Parameter((eff_bf16.float() - 1.0).to(torch.bfloat16), requires_grad=False)
        self.eps = eps

    def _get_effective_weight(self):
        return self.weight + 1.0


def install_stubs(tree: Path):
    root = tree / "python/sglang"
    for name, path in (("sglang", root), ("sglang.srt", root / "srt"), ("sglang.srt.layers", root / "srt/layers"),
                       ("sglang.srt.layers.moe", root / "srt/layers/moe"), ("sglang.kernels", root / "kernels"),
                       ("sglang.kernels.ops", root / "kernels/ops"),
                       ("sglang.kernels.ops.moe", root / "kernels/ops/moe"),  # REBASE-297: the finalize moved here
                       ("sglang.srt.layers.muse_spark", root / "srt/layers/muse_spark")):
        m = types.ModuleType(name)
        m.__path__ = [str(path)]
        sys.modules[name] = m
    rc = types.ModuleType("sglang.srt.runtime_context")
    rc.parallel = StubParallel()
    rc.get_parallel = lambda: rc.parallel
    overlap = types.SimpleNamespace(enable_two_batch_overlap=False, enable_single_batch_overlap=False)
    rc.get_exec = lambda: types.SimpleNamespace(overlap=overlap)
    rc.get_disagg = lambda: types.SimpleNamespace(enable_pdmux=False)
    sys.modules["sglang.srt.runtime_context"] = rc
    ml = types.ModuleType("sglang.srt.layers.muse_spark.muse_spark_layers")  # REBASE-297: moved into layers/muse_spark/
    ml.MuseSpark1xRMSNormWithInputScale = StubNorm
    sys.modules["sglang.srt.layers.muse_spark.muse_spark_layers"] = ml
    import sglang.srt.layers.moe.muse_spark_wgs.admission as admission  # noqa: E402
    return admission, rc


def load_m0d():
    text = P.m0d_module_text(P.M0D_PATCH.read_text())
    p = Path(TMP) / "m0d_module.py"
    p.write_text(text)
    return P.load_by_path("m0d_frozen_fix", p)


def load_gate_lib():
    return P.load_by_path("gate_lib_fix", GATE_LIB)


# --------------------------------------------------------------------------------------------- B: packing
def random_expert(rows: int, k: int, gen, sc6: bool):
    codes = torch.randint(0, 256, (rows, k // 2), generator=gen, dtype=torch.uint8)
    lo = 0x40 if sc6 else 0x08
    scales = torch.randint(lo, 0x7F, (rows, k // 16), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    return codes, scales


def fixtures_packing(pk, m0d, quick: bool):
    pos = pk._stored_pos()
    check("B1 inverse bit table equals the packer's (32 positions)",
          all(pk._CODE_BIT[r][u][b] == pos[(r, u, b)] for r in range(4) for u in range(2) for b in range(4)))
    check("B1 inverse K permutation equals KPERM3", torch.equal(pk._stage_columns(), pk._kperm_src()))
    check("B1 inverse gate/up row order equals the packer's", torch.equal(pk._gate_up_order("cpu"), pk._gate_up_rows("cpu")))
    check("B1 packer bit table equals M0d's _stored_pos", pos == m0d._stored_pos())
    gen = torch.Generator().manual_seed(5)
    rows_a, rows_b = pk._gate_up_rows("cpu"), torch.arange(4096)
    for sc6 in (False, True):
        c13, s13 = random_expert(8192, 4096, gen, sc6)
        c2, s2 = random_expert(4096, 4096, gen, sc6)
        new13, new2 = pk._wgs_copy(c13, s13, rows_a, sc6), pk._wgs_copy(c2, s2, rows_b, sc6)
        old_rows = m0d._kperm_rows(torch.stack((8 * torch.arange(512)[:, None] + torch.arange(8)[None, :],
                                                4096 + 8 * torch.arange(512)[:, None] + torch.arange(8)[None, :]), 1).reshape(-1))
        check(f"B2 bank bytes equal M0d's packer (sc6={sc6}, gate/up and down)",
              torch.equal(new13, m0d._wgs_copy(c13, s13, old_rows, sc6)) and torch.equal(new2, m0d._wgs_copy(c2, s2, rows_b, sc6)))
        g13, gs13 = pk._unpack_expert(new13, pk._gate_up_order("cpu"), sc6)
        g2, gs2 = pk._unpack_expert(new2, rows_b, sc6)
        check(f"B3 inverse(repack(x)) == x (sc6={sc6})", torch.equal(g13, c13) and torch.equal(gs13, s13.view(torch.uint8))
              and torch.equal(g2, c2) and torch.equal(gs2, s2.view(torch.uint8)))
    # single-expert mutants: every one must change the rebuilt bytes
    c13, s13 = random_expert(8192, 4096, gen, True)
    clean = pk._wgs_copy(c13, s13, rows_a, True)
    order = pk._gate_up_order("cpu")
    def detected(bank, sc6=True):
        g, gs = pk._unpack_expert(bank, order, sc6)
        return not (torch.equal(g, c13) and torch.equal(gs, s13.view(torch.uint8)))
    mut = clean.clone(); mut[12345] ^= 0x10
    check("B4 mutant: one code nibble flipped", detected(mut))
    mut = clean.clone(); mut[8192 + 100] ^= 0x04
    check("B4 mutant: one scale bit flipped (SC6 plane)", detected(mut))
    unit = 8192 + 768
    mut = clean.clone(); a, b = mut[0:unit].clone(), mut[unit:2 * unit].clone(); mut[0:unit], mut[unit:2 * unit] = b, a
    check("B4 mutant: two warpgroup units swapped", detected(mut))
    mut = clean.clone(); a = mut[16:32].clone(); mut[16:32] = mut[32:48]; mut[32:48] = a
    check("B4 mutant: two code words swapped inside a stage", detected(mut))
    check("B4 mutant: SC6 bank read as 1-KB scales", raises(lambda: detected(clean, sc6=False), Exception) is not None or detected(clean, sc6=False))
    if quick:
        return
    fixtures_full_bank(pk)


class FakeLayer(torch.nn.Module):
    num_marlin_layers = 0

    def __init__(self, gen, sc6=True, dev="cpu"):
        super().__init__()
        n = 32
        lo = 0x40 if sc6 else 0x08
        self.gate_up_proj = torch.nn.Parameter(torch.randint(0, 256, (n, 8192, 2048), generator=gen, dtype=torch.uint8), requires_grad=False)
        self.gate_up_proj_weight_scale = torch.nn.Parameter(torch.randint(lo, 0x7F, (n, 8192, 256), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn), requires_grad=False)
        self.down_proj = torch.nn.Parameter(torch.randint(0, 256, (n, 4096, 2048), generator=gen, dtype=torch.uint8), requires_grad=False)
        self.down_proj_weight_scale = torch.nn.Parameter(torch.randint(lo, 0x7F, (n, 4096, 256), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn), requires_grad=False)


def fixtures_full_bank(pk):
    gen = torch.Generator().manual_seed(9)
    t0 = time.time()
    for sc6 in (True, False):
        layer = FakeLayer(gen, sc6=sc6)
        banks = pk.build_banks(layer, sc6=sc6)
        t1 = time.time()
        check(f"B5 full 32-expert layer: verify_banks clean (sc6={sc6})", pk.verify_banks(layer, banks=banks, sc6=sc6) is None,
              f"repack+verify {time.time() - t0:.0f}s CPU")
        if not sc6:
            continue
        wa, wb = banks
        per_a = wa.numel() // 32
        cases = []
        x = wa.clone(); x[5 * per_a + 777] ^= 0x01; cases.append(("one bit in expert 5's gate/up codes", (x, wb)))
        x = wb.clone(); x[(wb.numel() // 32) * 31 - 1] ^= 0x40; cases.append(("one bit in expert 30's last down scale", (wa, x)))
        x = wa.clone(); x[:per_a], x[per_a:2 * per_a] = wa[per_a:2 * per_a].clone(), wa[:per_a].clone(); cases.append(("experts 0 and 1 swapped", (x, wb)))
        cases.append(("bank one byte short", (wa[:-1], wb)))
        for name, b in cases:
            got = pk.verify_banks(layer, banks=b, sc6=True)
            check(f"B6 full-layer mutant detected: {name}", got is not None, got)
        layer.down_proj.data[3, 10, 10] ^= 0x22
        got = pk.verify_banks(layer, banks=banks, sc6=True)
        check("B6 full-layer mutant detected: checkpoint byte changed after packing", got is not None, got)
        del layer, banks, x, wa, wb, cases


# ------------------------------------------------------------------------------------------ C: statistics
def to_bf16_bits(t):
    return t.to(torch.bfloat16)


def fixtures_stats(st, gl):
    gen = torch.Generator().manual_seed(3)
    ref = (torch.randn(64, 4096, generator=gen) * torch.rand(64, 1, generator=gen)).to(torch.bfloat16)
    o = gl.ordv(ref)
    noise = torch.randint(-1, 2, ref.shape, generator=gen) * (torch.rand(ref.shape, generator=gen) < 0.05)
    noise[3, 10] = 5
    noise[40:48, :50] += 2
    out = gl.from_ord(o + noise)
    bias, excess = st.block_stats(out, ref, blocks=2)
    g = gl.block_stats(out, ref, 2)
    check("C1 block_stats equals the sealed gate_lib definitions (bias, excess)",
          torch.allclose(bias, g["bias"], rtol=0, atol=1e-12) and torch.allclose(excess, g["excess"], rtol=0, atol=1e-15),
          f"{[round(float(v), 6) for v in bias]} {[f'{float(v):.3g}' for v in excess]}")
    d = json.loads(L59.read_text())["failing_dumps"][0]
    ref1 = torch.tensor(d["oracle"], dtype=torch.int16).view(torch.bfloat16)[None]
    m0d1 = torch.tensor(d["m0d"], dtype=torch.int16).view(torch.bfloat16)[None]
    b1, e1 = st.block_stats(m0d1, ref1, blocks=1)
    check("C2 replay: retained L59.r2 iso32 row 17 (M0d) gives the batch's own row excess / bias",
          abs(float(e1[0]) - 0.0017838) < 5e-8 and abs(float(b1[0]) - 0.165707) < 5e-7, f"excess {float(e1[0]):.7g} bias {float(b1[0]):.6g}")
    block = ref1.repeat(32, 1)
    rb = st.MAIN_BLOCK_BOUNDS
    ob = gl.ordv(block)
    sig = block.double().abs() >= 2**-8 * block.double().abs().max()
    alt = torch.zeros_like(ob)
    alt[sig] = torch.tensor([1 if i % 2 == 0 else -1 for i in range(int(sig.sum()))])
    bal = gl.from_ord(ob + torch.sign(ob) * alt)
    b, e = st.block_stats(bal, block, blocks=1)
    check("C3 KNOWN PASS (blind spot, Sol): balanced one-step errors on every significant element pass the block gate",
          float(b.abs()) < rb[0] and float(e) < rb[1], f"|bias| {float(b.abs()):.3g} excess {float(e):.3g}")
    four = ob.clone(); four[0, 401] += -4 * int(torch.sign(ob[0, 401]))
    b, e = st.block_stats(gl.from_ord(four), block, blocks=1)
    check("C3 KNOWN PASS (blind spot, Sol): four steps on one row's largest channel pass the block gate",
          float(b.abs()) < rb[0] and float(e) < rb[1], f"|bias| {float(b.abs()):.3g} excess {float(e):.3g}")
    nan_out = out.clone(); nan_out[0, 0] = float("nan")
    check("C4 nonfinite kernel output rejects", raises(st.block_stats, st.AdmissionRejected, nan_out, ref, blocks=2) is not None)
    inf_ref = ref.clone(); inf_ref[5, 5] = float("inf")
    check("C4 nonfinite reference rejects", raises(st.block_stats, st.AdmissionRejected, out, inf_ref, blocks=2) is not None)
    zero = torch.zeros(64, 4096, dtype=torch.bfloat16)
    check("C4 a block without reference energy rejects", raises(st.block_stats, st.AdmissionRejected, zero, zero, blocks=2) is not None)
    dense = gl.from_ord(o + torch.sign(o) * (torch.rand(o.shape, generator=gen) < 0.5).long())
    b, e = st.block_stats(dense, ref, blocks=2)
    check("C5 a dense half-step shift away from zero exceeds the bias bound", bool((b.abs() >= rb[0]).all()), f"{[round(float(v), 3) for v in b]}")
    flat = torch.randn(32, 4096, generator=gen).to(torch.bfloat16)  # equal row norms
    group = flat.clone(); group[7, 400:416] = (group[7, 400:416].float() * 2).to(torch.bfloat16)
    b, e = st.block_stats(group, flat, blocks=1)
    check("C5 one row's 16-wide group x2 in a block of equal-norm rows exceeds the excess bound (dilution sqrt(32))",
          float(e[0]) >= rb[1], f"excess {float(e[0]):.3g}")
    dense = flat.clone(); dense[:, 400:416] = (dense[:, 400:416].float() * 2).to(torch.bfloat16)
    b, e = st.block_stats(dense, flat, blocks=1)
    check("C5 the group x2 on every row of the block (a wrong block scale) exceeds the excess bound", float(e[0]) >= rb[1],
          f"excess {float(e[0]):.3g}")


# --------------------------------------------------------------------------------------- D: mixed routes
class RefLayer:
    """Synthetic 32-expert NVFP4 layer for the FP64 reference (random codes, scales near real magnitudes)."""

    def __init__(self, gen):
        self.gate_up_proj = torch.randint(0, 256, (32, 8192, 2048), generator=gen, dtype=torch.uint8)
        self.gate_up_proj_weight_scale = torch.randint(0x30, 0x48, (32, 8192, 256), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
        self.down_proj = torch.randint(0, 256, (32, 4096, 2048), generator=gen, dtype=torch.uint8)
        self.down_proj_weight_scale = torch.randint(0x30, 0x48, (32, 4096, 256), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)


def fp32_reference(st, *, layer, x, ids, tw, gs13, gs2, eff, lo):
    """A defect-free FP32-accumulation model: the reference's rounding points, FP32 GEMMs and norm."""
    out = torch.zeros((x.shape[0], 4096), dtype=torch.float32)
    for e in torch.unique(ids).tolist():
        if not lo <= e < lo + 32:
            continue
        le = e - lo
        tok, slot = (ids == e).nonzero(as_tuple=True)
        w13 = st._dequant(layer.gate_up_proj[le], layer.gate_up_proj_weight_scale[le]).float()
        acc = x[tok].float() @ w13.T
        h = st._bf16(st._stock_first(acc.double()) * gs13[le].double()).float()
        g, u = h[:, :4096], h[:, 4096:]
        a = (g / (1.0 + torch.exp(-g)) * u).to(torch.bfloat16).float()
        acc2 = a @ st._dequant(layer.down_proj[le], layer.down_proj_weight_scale[le]).float().T
        z = st._bf16(st._stock_first(acc2.double()) * gs2[le].double()).float() * eff.float()
        z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-8)
        out.index_add_(0, tok, z * tw[tok, slot].unsqueeze(1))
    return out.to(torch.bfloat16)


def fixtures_mixed(st):
    gen = torch.Generator().manual_seed(11)
    layer = RefLayer(gen)
    lo, n_glob = 64, 256
    gs13 = torch.full((32,), 2.0**-9).to(torch.bfloat16).float()
    gs2 = torch.full((32,), 2.0**-9).to(torch.bfloat16).float()
    eff = torch.ones(4096, dtype=torch.float64) * 0.8
    eff[1591] = 14.875  # a dominant gain channel, like layer 1 (worst case for expert-output correlation)
    eff = eff.to(torch.bfloat16).double()
    x, ids, tw, n_local = st.mixed_batch(48, n_glob, lo, st._MIXED_SEED, "cpu")
    args = {"layer": layer, "gs13": gs13, "gs2": gs2, "eff": eff, "lo": lo, "check_time": lambda s: None}
    ref = st._reference(x=x, ids=ids, tw=tw, **args)
    slots_used = sorted({int(s) for i in range(48) for s in range(8) if lo <= int(ids[i, s]) < lo + 32})
    check("D0 the mixed batch carries local routes in every slot and 0-3 local routes per token",
          slots_used == list(range(8)) and sorted(set(n_local.tolist())) == [0, 1, 2, 3])
    clean = fp32_reference(st, x=x, ids=ids, tw=tw, **{k: v for k, v in args.items() if k != "check_time"})
    stat = lambda out: st.mixed_statistic(out=out, ref=ref, ids=ids, tw=tw, lo=lo, n_local=n_local)  # noqa: E731
    s_clean = stat(clean)
    check("D1 clean FP32-accumulation model passes the mixed bound", s_clean < st.MIXED_BOUND, f"{s_clean:.3g} vs {st.MIXED_BOUND}")
    outside = lambda i, s: (lo + 32 + (i + 37 * s) % (n_glob - 32)) % n_glob  # noqa: E731
    mut_ids = ids.clone()
    for i in range(48):
        loc = [s for s in range(8) if lo <= int(ids[i, s]) < lo + 32]
        if len(loc) >= 2:
            j1 = sorted(loc, key=lambda s: -float(tw[i, s]))[1]
            mut_ids[i, j1] = outside(i, j1)
    s_drop = stat(st._reference(x=x, ids=mut_ids, tw=tw, **args))
    check("D2 REQUIRED negative control: missing second local route is caught", s_drop >= st.MIXED_BOUND, f"{s_drop:.3g}")
    mut_tw = tw.clone()
    for i in range(48):
        loc = [s for s in range(8) if lo <= int(ids[i, s]) < lo + 32]
        if len(loc) >= 2:
            vals = [tw[i, s].item() for s in loc]
            for s, v in zip(loc, vals[1:] + vals[:1]):
                mut_tw[i, s] = v
    s_pair = stat(st._reference(x=x, ids=ids, tw=mut_tw, **args))
    check("D3 negative control: wrong slot/weight pairing is caught", s_pair >= st.MIXED_BOUND, f"{s_pair:.3g}")
    mut_ids = ids.clone()
    for i in range(48):
        for s in range(8):
            if lo <= int(ids[i, s]) < lo + 32:
                mut_ids[i, s] = lo + (int(ids[i, s]) - lo + 16) % 32
                break
    s_swap = stat(st._reference(x=x, ids=mut_ids, tw=tw, **args))
    check("D4 negative control: non-neighbor expert swap (e -> e + 16) is caught", s_swap >= st.MIXED_BOUND, f"{s_swap:.3g}")
    leak = clean.clone(); leak[int((n_local == 0).nonzero()[0])] = 1.0
    check("D5 a row without a local route that is not exactly zero rejects", raises(stat, st.AdmissionRejected, leak) is not None)
    z = torch.zeros(3, 4096, dtype=torch.bfloat16)
    check("D7 an all-empty mixed batch returns 0 instead of failing a reduction",
          st.mixed_statistic(out=z, ref=z, ids=ids[:3] * 0 + 200, tw=tw[:3], lo=lo, n_local=torch.zeros(3)) == 0.0)
    nan = clean.clone(); nan[1, 1] = float("nan")
    check("D6 nonfinite mixed output rejects", raises(stat, st.AdmissionRejected, nan) is not None)
    MARGINS["mixed"] = {"clean": s_clean, "drop_second_route": s_drop, "weight_pairing": s_pair, "expert_swap": s_swap,
                        "bound": st.MIXED_BOUND}


# -------------------------------------------------------------------------------------- E: norm known answer
def fixtures_norm(st):
    eff = torch.full((4096,), 0.8125, dtype=torch.float64); eff[401] = 5.53125
    eff_b = eff.to(torch.bfloat16)
    norm = StubNorm(eff_b)
    # REBASE-297: count the stock finalize's Triton launches, so E1 provably ran stock's kernel (no torch path)
    import importlib
    fin = importlib.import_module("sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton")
    kern, grids = fin._post_expert_norm_weighted_sum_kernel, []
    class _Count:
        def __getitem__(self, grid):
            grids.append(tuple(grid))
            return kern[grid]
    fin._post_expert_norm_weighted_sum_kernel = _Count()
    try:
        e1 = raises(st._check_norm_semantics, st.AdmissionRejected, norm, eff=eff_b.double())
    finally:
        fin._post_expert_norm_weighted_sum_kernel = kern
    check("E0 the norm known answer ran stock's Triton finalize kernel once, on its 6 rows (CPU interpreter)",
          grids == [(6,)], grids)
    check("E1 norm known answer passes for the stock finalize (Triton kernel, as stock Marlin runs it) vs the FP64 reference",
          e1 is None, e1)
    old = st._POST_NORM_EPS
    st._POST_NORM_EPS = 1e-6
    check("E2 an eps mismatch between reference and stock rejects", raises(st._check_norm_semantics, st.AdmissionRejected, norm, eff=eff_b.double()) is not None)
    st._POST_NORM_EPS = old
    check("E3 a gain-centre mismatch (reference uses eff + 1) rejects",
          raises(st._check_norm_semantics, st.AdmissionRejected, norm, eff=eff_b.double() + 1.0) is not None)


# ------------------------------------------------------------------------------------ F: fault injection
class Rec:
    def __init__(self):
        self.calls = []


def fixtures_faults(adm, tree):
    st, pk, bd, rn = adm.selftest, adm.packing, adm.build, adm.runner
    log = io.StringIO()
    h = logging.StreamHandler(log); logging.getLogger(adm.__name__).addHandler(h); logging.getLogger(adm.__name__).setLevel(logging.INFO)

    class L(torch.nn.Module):
        num_marlin_layers = 0

        def __init__(self):
            super().__init__()
            self.local_expert_offset = 64
            self.global_num_experts = 256
            self.gate_up_proj = torch.zeros(1)
            self.gate_up_proj_weight_scale = torch.zeros(1)
            self.down_proj_weight_scale = torch.zeros(1)
            self.gate_up_proj_weight_scale_2 = torch.ones(32, 2)
            self.down_proj_weight_scale_2 = torch.ones(32)
            self._modules["post_expert_norm"] = StubNorm(torch.ones(4096, dtype=torch.bfloat16))

    calls = Rec()
    saved = {k: getattr(adm, k) for k in ("check_layer",)}
    saved_mod = {(pk, "build_banks"): pk.build_banks, (pk, "verify_banks"): pk.verify_banks, (pk, "scales_prmt_exact"): pk.scales_prmt_exact,
                 (bd, "load_kernel"): bd.load_kernel, (st, "run_selftest"): st.run_selftest, (st, "check_mixed"): st.check_mixed,
                 (rn, "shared_state"): rn.shared_state,
                 (torch.cuda, "synchronize"): torch.cuda.synchronize, (adm.threading, "Timer"): adm.threading.Timer}

    def reset(verify_results=(None, None), selftest_exc=None, build_exc=None, bank_exc=None, mixed_exc=None, keep_mixed=False):
        adm._GIVE_UP.clear(); calls.calls.clear()
        if not keep_mixed:
            adm._MIXED.clear()
        adm.check_layer = lambda layer, group_size: None
        pk.scales_prmt_exact = lambda *a: True
        vr = list(verify_results)
        def verify(layer, banks, sc6):
            calls.calls.append("verify"); return vr.pop(0) if vr else None
        pk.verify_banks = verify
        def banks_fn(layer, sc6, on_expert=None):
            calls.calls.append("banks")
            if bank_exc: raise bank_exc
            return (torch.zeros(64, dtype=torch.uint8), torch.zeros(64, dtype=torch.uint8))
        pk.build_banks = banks_fn
        def load(d, deadline):
            calls.calls.append("load")
            if build_exc: raise build_exc
            return object()
        bd.load_kernel = load
        def selftest_fn(fast, layer, check_time):
            calls.calls.append("selftest")
            if selftest_exc: raise selftest_exc
            return "stub"
        st.run_selftest = selftest_fn
        def mixed_fn(fast, layer, check_time):
            calls.calls.append("mixed")
            if mixed_exc: raise mixed_exc
            return "mixed:stub"
        st.check_mixed = mixed_fn
        rn.shared_state = lambda dev: {"no_lut": torch.empty(0, dtype=torch.int32)}
        torch.cuda.synchronize = lambda *a: calls.calls.append("sync")
        adm.threading.Timer = Timer

    class Timer:
        instances = []
        fail_init = fail_start = False
        def __init__(self, *a, **k):
            if Timer.fail_init: raise RuntimeError("injected: cannot create timer")
            self.cancelled = False; self.daemon = False; Timer.instances.append(self)
        def start(self):
            if Timer.fail_start: raise RuntimeError("injected: cannot start new thread")
        def cancel(self):
            self.cancelled = True

    try:
        reset(); Timer.fail_init = True
        check("F1 timer construction failure keeps stock and starts no device work",
              adm.prepare_layer(L(), group_size=16) is None and calls.calls == [])
        Timer.fail_init = False; Timer.fail_start = True; reset()
        check("F2 timer start failure keeps stock and starts no device work", adm.prepare_layer(L(), group_size=16) is None and calls.calls == [])
        Timer.fail_start = False
        reset(build_exc=FileNotFoundError("injected: nvcc not found"))
        r1 = adm.prepare_layer(L(), group_size=16); n1 = calls.calls.count("load")
        calls.calls.clear(); r2 = adm.prepare_layer(L(), group_size=16)
        check("F3 build failure keeps stock and latches: the next layer keeps stock without a build",
              r1 is None and r2 is None and n1 == 1 and "load" not in calls.calls and adm._GIVE_UP)
        reset(selftest_exc=st.AdmissionRejected("injected numeric rejection"))
        r = adm.prepare_layer(L(), group_size=16)
        check("F4 a numeric rejection keeps stock for that layer only, after the damage check ran",
              r is None and not adm._GIVE_UP and calls.calls.count("verify") == 2 and "sync" in calls.calls)
        reset(verify_results=(None, "injected: bank byte changed"))
        e = raises(adm.prepare_layer, adm.FastMoeIntegrityError, L(), group_size=16)
        check("F5 damage after the kernel ran fails loudly (FastMoeIntegrityError)", e is not None, e)
        reset(verify_results=(None, "injected: bank byte changed"), selftest_exc=st.AdmissionRejected("rejected too"))
        e = raises(adm.prepare_layer, adm.FastMoeIntegrityError, L(), group_size=16)
        check("F6 damage wins over a rejection: still fails loudly", e is not None)
        reset(selftest_exc=torch.AcceleratorError("injected: an illegal memory access was encountered"))
        e = raises(adm.prepare_layer, adm.FastMoeIntegrityError, L(), group_size=16)
        check("F7 a CUDA error (AcceleratorError) fails loudly", e is not None, e)
        reset(bank_exc=torch.OutOfMemoryError("injected OOM"))
        check("F8 CUDA out of memory while packing keeps stock (not damage)", adm.prepare_layer(L(), group_size=16) is None)
        reset(verify_results=("injected: repack not lossless", None))
        r = adm.prepare_layer(L(), group_size=16)
        check("F9 a lossy repack keeps stock before any kernel call", r is None and "selftest" not in calls.calls)
        reset(selftest_exc=bd.StartupDeadline("injected deadline"))
        r = adm.prepare_layer(L(), group_size=16)
        check("F10 the startup deadline keeps stock and latches", r is None and adm._GIVE_UP)
        Timer.instances.clear(); reset()
        lay = L()
        fast = adm.prepare_layer(lay, group_size=16)
        bufs = dict(lay.named_buffers())
        sd = lay.state_dict()
        check("F11 success returns the fast state; the watchdog was cancelled", fast is not None and all(t.cancelled for t in Timer.instances))
        check("G1 the layer owns its banks as non-persistent buffers (in named_buffers, not in state_dict, no copy)",
              "_fast_moe_w13_bank" in bufs and not any(k.startswith("_fast_moe") for k in sd)
              and bufs["_fast_moe_w13_bank"].data_ptr() == fast.weights[0].data_ptr()
              and bufs["_fast_moe_w2_bank"].data_ptr() == fast.weights[2].data_ptr())  # RESHAPE: 5-slot ABI, w2 bank is slot 2
        check("G1b admission no longer sets the update marker (the hook sets it rank-uniformly)",
              "_derived_weight_cache_error" not in vars(lay))
        lay.to("meta")
        x = torch.zeros(1, 4096, dtype=torch.bfloat16)
        e = raises(fast.forward, RuntimeError, hidden_states=x, topk_ids=torch.zeros(1, 8, dtype=torch.int32),
                   topk_weights=torch.zeros(1, 8), post_expert_norm=lay._modules["post_expert_norm"])
        check("G4 a device move after admission (layer.to) is refused at forward, not served stale",
              e is not None and "banks replaced" in str(e), e)
        # exact-once mixed-route latch per build pair and process
        reset(mixed_exc=st.AdmissionRejected("injected mixed failure", kind="check"))
        r1 = adm.prepare_layer(L(), group_size=16); first = list(calls.calls)
        reset(keep_mixed=True)
        r2 = adm.prepare_layer(L(), group_size=16)
        check("M1 a failed mixed check is not repeated: the next layer of the build pair keeps stock with its reason",
              r1 is None and first.count("mixed") == 1 and r2 is None and "mixed" not in calls.calls and "load" not in calls.calls
              and set(adm._MIXED.values()) == {"failed"}, (first, calls.calls, adm._MIXED))
        reset(selftest_exc=st.AdmissionRejected("injected block failure"))
        r1 = adm.prepare_layer(L(), group_size=16); first = list(calls.calls)
        reset(keep_mixed=True)
        r2 = adm.prepare_layer(L(), group_size=16); second = list(calls.calls)
        reset(keep_mixed=True)
        r3 = adm.prepare_layer(L(), group_size=16)
        check("M2 a per-layer failure before the mixed check is no attempt: the next passing layer runs it once",
              r1 is None and "mixed" not in first and r2 is not None and second.count("mixed") == 1 and r3 is not None
              and "mixed" not in calls.calls and set(adm._MIXED.values()) == {"passed"}, (first, second, calls.calls))
        reset(mixed_exc=bd.StartupDeadline("injected deadline inside the mixed check"))
        adm.prepare_layer(L(), group_size=16)
        check("M3 any exit from an attempted mixed check other than a pass records it as failed",
              set(adm._MIXED.values()) == {"failed"}, adm._MIXED)
        # per-rank summary
        log.truncate(0); log.seek(0)
        for k in list(adm._LEDGER["stock"]): del adm._LEDGER["stock"][k]
        adm._LEDGER["fast"] = 0
        L.num_marlin_layers = 3
        reset(); adm.prepare_layer(L(), group_size=16)
        reset(selftest_exc=st.AdmissionRejected("block gate", kind="check")); adm.prepare_layer(L(), group_size=16)
        lines_before = log.getvalue().count("experts layers prepared")
        reset(); adm.check_layer = lambda layer, group_size: "needs an SM90 device"; adm.prepare_layer(L(), group_size=16)
        summary = [ln for ln in log.getvalue().splitlines() if "experts layers prepared" in ln]
        check("F15 one per-rank summary line after the last layer, with counts and reasons",
              lines_before == 0 and len(summary) == 1 and "1 fast, 2 stock" in summary[0] and "precondition: 1" in summary[0]
              and "check: 1" in summary[0] and "EP rank 2 of 8" in summary[0], summary)
    finally:
        for k, v in saved.items():
            setattr(adm, k, v)
        for (mod, name), v in saved_mod.items():
            setattr(mod, name, v)
    # missing CUDA part: the parent's source check raises OSError, which prepare_layer turns into stock + latch
    d = tree / "python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_kernel.cuh"
    keep = d.read_bytes(); d.unlink()
    try:
        e = raises(bd.cuda_source, OSError)
        check("F16 a missing csrc file raises OSError at source assembly (inside the protected prepare)", e is not None, type(e).__name__)
    finally:
        d.write_bytes(keep)
    d.write_text(d.read_text().replace("// clang-format off\n", "", 1))
    try:
        check("F17 a csrc file without its header line is refused", raises(bd.cuda_source, RuntimeError) is not None)
    finally:
        d.write_bytes(keep)


# ------------------------------------------------------------------------------- K: hook and update guard
def load_hook(tree, *, switch=True, capability=(9, 0), cuda=True):
    """The quantization hook's own module functions and two methods, executed against stubbed bases."""
    src = (tree / "python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py").read_text()  # REBASE-297: moved
    t = ast.parse(src)
    want_fn = {"_fast_moe_may_run", "_prepare_fast_moe"}
    parts = [ast.get_source_segment(src, n) for n in t.body
             if (isinstance(n, ast.FunctionDef) and n.name in want_fn)
             or (isinstance(n, ast.Assign) and any(getattr(x, "id", "") == "_FAST_MOE_UPDATE_ERROR" for x in n.targets))]
    cls = next(n for n in t.body if isinstance(n, ast.ClassDef) and n.name == "MuseSparkNvFp4FusedMoEMethod")
    meths = [ast.get_source_segment(src, n) for n in cls.body
             if isinstance(n, ast.FunctionDef) and n.name in ("_process_weights_for_marlin", "restore_weights_before_loading")]
    aliases = next(ast.get_source_segment(src, n) for n in cls.body if isinstance(n, ast.Assign)
                   and getattr(n.targets[0], "id", "") == "_MARLIN_PARAM_ALIASES")
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: cuda, get_device_capability=lambda *a: capability))
    envs = types.SimpleNamespace(SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=types.SimpleNamespace(get=lambda: switch))
    ns = {"torch": fake_torch, "envs": envs, "logger": logging.getLogger("hook_fixture")}
    body = "\n\n".join(parts) + "\n\nclass _Base:\n    def process_weights_after_loading(self, layer):\n        layer.stock = True\n" \
           "    def restore_weights_before_loading(self, layer):\n        layer.restored = True\n\nclass Hook(_Base):\n" \
           "    quant_config = type('Q', (), {'group_size': 16})()\n" + textwrap.indent(aliases, "    ") + "\n" \
           + "\n".join(textwrap.indent(textwrap.dedent(m), "    ") for m in meths) + "\n"
    exec(compile(body, "hook_extract", "exec"), ns)
    return ns


def base_guard(tree):
    """SGLang's real _unsupported_derived_weight_cache_error (weight_updater.py), HPC GEMM optional backend off."""
    src = (tree / "python/sglang/srt/model_executor/model_runner_components/weight_updater.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_unsupported_derived_weight_cache_error")
    for name in ("sglang.kernels.ops.gemm", "sglang.kernels.ops.gemm.bf16_fp32"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["sglang.kernels.ops.gemm.bf16_fp32"].hpc_bf16xfp32_gemm_enabled = lambda: False
    ns = {"Optional": __import__("typing").Optional, "torch": torch}
    exec(compile(ast.get_source_segment(src, fn), "weight_updater_extract", "exec"), ns)
    return ns["_unsupported_derived_weight_cache_error"]


class HookLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        for name in ("gate_up_proj", "down_proj", "gate_up_proj_weight_scale", "down_proj_weight_scale",
                     "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2"):
            self.register_parameter(name, torch.nn.Parameter(torch.zeros(1), requires_grad=False))
        self.fast_moe = None


def rank_model(ns, outcomes):
    """One simulated rank: each experts layer through the real hook; outcomes per layer: fast / stock / import."""
    model = torch.nn.Sequential(*[HookLayer() for _ in outcomes])
    key = "sglang.srt.layers.moe.muse_spark_wgs.admission"
    pkg = sys.modules["sglang.srt.layers.moe.muse_spark_wgs"]
    saved_mod, saved_attr = sys.modules.get(key), getattr(pkg, "admission", None)
    try:
        for layer, outcome in zip(model, outcomes):
            if outcome == "import":
                if hasattr(pkg, "admission"):
                    delattr(pkg, "admission")
                sys.modules[key] = None
            else:
                fake = types.ModuleType("fake_admission")
                fake.FastMoeIntegrityError = type("FastMoeIntegrityError", (RuntimeError,), {})
                fake.prepare_layer = (lambda layer, group_size: object()) if outcome == "fast" else (lambda layer, group_size: None)
                sys.modules[key] = fake
                pkg.admission = fake
            ns["Hook"]()._process_weights_for_marlin(layer)
    finally:
        sys.modules[key] = saved_mod
        if saved_attr is not None:
            pkg.admission = saved_attr
    return model


def fixtures_hook(adm, tree):
    guard = base_guard(tree)
    ns = load_hook(tree, switch=True)
    ranks = {"all fast": ["fast"] * 4, "partial stock": ["fast", "stock", "fast", "stock"],
             "all stock (build failure)": ["stock"] * 4, "fast-module import failure": ["import"] * 4}
    got = {name: guard(rank_model(ns, outs)) for name, outs in ranks.items()}
    check("K1 SGLang's real update guard refuses identically on fast, partial-stock, all-stock and import-failure ranks",
          len(set(got.values())) == 1 and None not in got.values(), {k: (v or "")[:40] for k, v in got.items()})
    m = rank_model(ns, ["fast", "stock"])
    check("K1 fast layers freed their checkpoint layout, stock layers took the stock repack",
          "gate_up_proj" not in m[0]._parameters and getattr(m[1], "stock", False) and not getattr(m[0], "stock", False))
    for label, kw in (("the master switch off", {"switch": False}), ("a non-SM90 GPU", {"capability": (8, 0)}),
                      ("no CUDA", {"cuda": False})):
        ns_off = load_hook(tree, **kw)
        r = guard(rank_model(ns_off, ["stock"] * 2))
        lay = HookLayer()
        ns_off["Hook"]().restore_weights_before_loading(lay)
        check(f"K2 with {label} updates and restore stay allowed (no fast path is possible)",
              r is None and getattr(lay, "restored", False), r)
    lay = HookLayer()
    check("K3 restore_weights_before_loading refuses whenever the fast path may run (fast or stock layer)",
          raises(ns["Hook"]().restore_weights_before_loading, RuntimeError, lay) is not None)
    # caller-side protection: import failure, escape, integrity error
    key = "sglang.srt.layers.moe.muse_spark_wgs.admission"
    pkg = sys.modules["sglang.srt.layers.moe.muse_spark_wgs"]
    saved = sys.modules[key]
    try:
        delattr(pkg, "admission")
        sys.modules[key] = None
        check("F12 caller: a failing fast-module import keeps stock", ns["_prepare_fast_moe"](HookLayer(), group_size=16) is None)
        fake = types.ModuleType("fake_admission")
        fake.FastMoeIntegrityError = adm.FastMoeIntegrityError
        fake.prepare_layer = lambda layer, group_size: (_ for _ in ()).throw(ValueError("injected escape"))
        sys.modules[key] = fake
        pkg.admission = fake
        check("F13 caller: an exception escaping prepare_layer keeps stock", ns["_prepare_fast_moe"](HookLayer(), group_size=16) is None)
        fake.prepare_layer = lambda layer, group_size: (_ for _ in ()).throw(adm.FastMoeIntegrityError("injected damage"))
        check("F14 caller: FastMoeIntegrityError propagates (fails loudly)",
              raises(ns["_prepare_fast_moe"], adm.FastMoeIntegrityError, HookLayer(), group_size=16) is not None)
    finally:
        sys.modules[key] = saved
        pkg.admission = saved


# ------------------------------------------------------------------------------------------- H: EP checks
def fixtures_ep(adm, rc):
    class EL(torch.nn.Module):
        def __init__(self, n_glob=256, n_loc=32, lo=64, emap=True):
            super().__init__()
            self.global_num_experts, self.num_local_experts, self.local_expert_offset = n_glob, n_loc, lo
            m = None
            if emap:
                m = torch.full((n_glob,), -1, dtype=torch.int32); m[lo:lo + n_loc] = torch.arange(n_loc, dtype=torch.int32)
            self._expert_map = m
    rc.parallel = StubParallel(8, 2)
    check("H1 EP rank 2 of 8 owning experts 64..95 of 256 passes", adm._check_ep(EL()) is None)
    check("H2 offset not equal to rank x local experts is refused", adm._check_ep(EL(lo=96)) is not None)
    rc.parallel = StubParallel(8, 9)
    check("H3 an EP rank outside the group is refused", adm._check_ep(EL()) is not None)
    rc.parallel = StubParallel(4, 2)
    check("H4 local experts x EP size != global experts is refused", adm._check_ep(EL()) is not None)
    rc.parallel = StubParallel(8, 2)
    bad = EL(); bad._expert_map[70] = 3
    check("H5 a non-contiguous expert map is refused", adm._check_ep(bad) is not None)
    rc.get_parallel_saved = rc.get_parallel
    rc.get_parallel = lambda: (_ for _ in ()).throw(AssertionError("injected: no EP group"))
    r = adm._check_ep(EL())
    check("H6 an unreadable EP group is refused, not raised", r is not None and "unreadable" in r, r)
    rc.get_parallel = rc.get_parallel_saved
    rc.parallel = StubParallel(1, 0)
    check("H7 EP1 (all 32 experts local of 32) is refused: no experts outside the rank", adm._check_ep(EL(n_glob=32, lo=0)) is not None)
    rc.parallel = StubParallel(8, 2)


# ----------------------------------------------------------------------------------------- J: static
def fixtures_static(tree):
    patch = (REPO / "serving/m0e_rebase_297e54fd_20261110/patch.diff").read_text()  # REBASE-297: the rebased patch
    added = [ln[1:] for ln in patch.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    pkg = tree / "python/sglang/srt/layers/moe/muse_spark_wgs"
    files = sorted(p for p in pkg.rglob("*") if p.is_file())
    check("J1 no file in the package above 2,000 lines", all(len(p.read_text().splitlines()) <= 2000 for p in files),
          {p.name: len(p.read_text().splitlines()) for p in files})
    check("J2 no added line with trailing whitespace; none over 400 characters",
          not any(re.search(r"[ \t]$", ln) for ln in added) and max(len(ln) for ln in added) <= 400, f"longest {max(len(ln) for ln in added)}")
    src = "\n".join(p.read_text() for p in files if p.suffix == ".py") + "".join(
        ln[1:] for ln in patch.splitlines(keepends=True) if ln.startswith("+") and "environ.py" not in ln)
    gone = ["_pack_codes(", "_pack_scales", "_sc6_unit", "_fat_order", "_unit_order", "_main_defines", "_wgs_on", "TINY_DEFINES",
            "TINY2_DEFINES", "MID_DEFINES", "MAIN_FALLBACK_DEFINES", "ALT_SRCS", "_VARIANT", "SC6_SKINNY", "SC6_ATTRS", "N_EXPERTS_TOTAL",
            "EAGER_DONE_A", "make_port_m0", "judge", "board file", "cand_", "_MIXED_PASSED"]
    check("J3 dead helpers, overwritten variants, unused knobs and board history are gone", not [g for g in gone if g in src],
          [g for g in gone if g in src])
    check("J3 _ext is kept (the build child calls it by name)", "def _ext(" in (pkg / "build.py").read_text() and "m._ext(" in (pkg / "build.py").read_text())
    m0d = P.m0d_module_text(P.M0D_PATCH.read_text()).splitlines()
    stale = "# - Build and retain only WGS NVFP4 bank; per-layer scale suffix/module; no synthetic tests or tuning"
    notice = [ln.rstrip() for ln in m0d[4:62] + m0d[73:79] if ln.rstrip() != stale]  # that one bullet is corrected
    init = [ln for ln in (pkg / "__init__.py").read_text().splitlines()]
    # RESHAPE: four lines of the modification notice were reworded (jargon); each must be present in its new form
    reworded = {
        "# Apache-2.0; modified by team NotPellew. Full upstream NOTICE retained below.":
            "# Apache-2.0; modified for SGLang serving (the changes are listed below). Full upstream NOTICE retained below.",
        "# - Remove dedicated bs8 PS build and synthetic prepare self-check":
            "# - Remove the dedicated batch-8 build (ring-issuer warp) and the synthetic self-check at prepare time",
        "# - Timed path uses precompiled per-layer module for all M":
            "# - The forward path uses the per-layer build prepared at load for every token count",
        "# - No timeout escape into unready MFIN output": "# - No timeout escape into an unready final-pass output",
    }
    notice = [reworded.get(ln, ln) for ln in notice]
    check("J4 every M0d license, NOTICE and attribution line is retained verbatim (trailing spaces trimmed; 4 reworded notice lines in their new form)",
          all(ln in init for ln in notice) and len(reworded) == 4, [ln for ln in notice if ln not in init][:3])
    block = "\n".join(ln.rstrip() for ln in m0d[28:62])  # the upstream NOTICE, contiguous
    check("J4b the upstream NOTICE block is contiguous (no sentence split by inserted lines)", block in "\n".join(init))
    check("J4c no stale 'no synthetic tests' claim", "no synthetic tests" not in "\n".join(init))
    heads = {p.name: p.read_text().count("// clang-format off\n") for p in files if p.parent.name == "csrc"}
    check("J5 every csrc file has exactly one header end line", all(v == 1 for v in heads.values()), heads)
    check("J6 the master kill switch is kept with its default", "SGLANG_ENABLE_MUSE_SPARK_FAST_MOE = EnvBool(True)" in src)
    # RESHAPE-V2: one build (Yannic 2026-11-09, SMALL_T option b): the small build, its dispatch, bounds and switch are gone
    check("J7 one build: no SMALL_T, no SMALL_BLOCK_BOUNDS, no second define tuple, no deferred-release switch",
          not [g for g in ("SMALL_T", "SMALL_BLOCK_BOUNDS", "module_defines", "EAGER_RELEASE", "ext_small", "exts") if g in src],
          [g for g in ("SMALL_T", "SMALL_BLOCK_BOUNDS", "module_defines", "EAGER_RELEASE", "ext_small", "exts") if g in src])
    # RESHAPE-V3: the Apache-2.0 section 4(b) notice on every file derived from upstream, runner.py included
    # The files Opus's notice audit lists (REVIEW_final_opus.md section 5) plus runner.py, and (REBASE-297: the
    # follow-up v4's REPORT.md names) csrc/wgs_api.h, which carries the notice since v4.
    derived = ["build.py", "packing.py", "runner.py", "wgs_api.h", "wgs_common.cuh", "wgs_kernel.cuh", "wgs_launch.cu",
               "wgs_pipeline.cuh"]
    lacking = [n for n in derived if "Derived from https://github.com/keell0renz/muse-open-kernel-challenge (Apache-2.0)"
               not in next(p for p in files if p.name == n).read_text()]
    check("J10 every upstream-derived file carries the derivation notice (runner.py included)", not lacking, lacking)
    # RESHAPE-V3: the restored self-test launches (Yannic 2026-11-09): T8 and T40 empty routes, iso1024 as 32 calls of 32 rows
    st_src = (pkg / "selftest.py").read_text()
    check("J11 the self-test keeps its decode-width launches: _EMPTY_TOKENS = (8, 40) and the 32-row iso1024 calls",
          "_EMPTY_TOKENS = (8, 40)" in st_src and "rows = _ISO_TOKENS // runner.LOCAL_EXPERTS" in st_src
          and '("t32", "32-row calls", t32)' in st_src)
    # REBASE-297: no reference to a name 297e54fd removed or moved (the expert-TP attribute, the old module paths)
    stale = ["expert_tp", "muse_spark_v12", "layers.muse_spark_layers", "layers.quantization.muse_spark_nvfp4_moe",
             "layers.muse_spark_fp4_moe", "layers/muse_spark_fp4_moe", "layers/quantization/muse_spark_nvfp4_moe"]
    pkg_src = "\n".join(p.read_text() for p in files)
    check("J12 the package names no module or attribute 297e54fd removed or moved", not [s for s in stale if s in pkg_src],
          [s for s in stale if s in pkg_src])
    m = re.search(r"python/sglang/srt/model_loader", patch)
    check("J8 nothing under model_loader/, no rename or mode change, no binary hunk",
          m is None and "rename from" not in patch and "old mode" not in patch and "GIT binary patch" not in patch)
    sys.path.insert(0, str(REPO / "serving/tools"))
    import check_patch  # noqa: E402
    rep = check_patch.check(patch)
    check("J9 serving/tools/check_patch.py (409,600-byte limit) passes the patch", rep.ok and check_patch.MAX_BYTES == 409600,
          {"bytes": rep.size, "violations": rep.violations})


MARGINS = {}
TMP = None


def main() -> int:
    global TMP
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    tree = Path(a.tree)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        TMP = td
        t0 = time.time()
        adm, rc = install_stubs(tree)
        m0d = load_m0d()
        gl = load_gate_lib()
        fixtures_static(tree)
        fixtures_packing(adm.packing, m0d, a.quick)
        fixtures_stats(adm.selftest, gl)
        fixtures_norm(adm.selftest)
        fixtures_ep(adm, rc)
        fixtures_faults(adm, tree)
        fixtures_hook(adm, tree)
        fixtures_mixed(adm.selftest)
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"M0E_FIXTURES {n_ok}/{len(RESULTS)} OK in {time.time() - t0:.0f}s  margins {json.dumps(MARGINS)}")
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out/fixtures_cpu.json").write_text(json.dumps({"results": RESULTS, "margins": MARGINS}, indent=1) + "\n")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
