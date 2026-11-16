#!/usr/bin/env python3
"""V2F stage 1 tests on this PC's GPU (DECISION_fable.md 3.8): T1 the bank decoder, T3 the GEMM epilogue on exact
arithmetic, T4 the GEMMs on random inputs against the FP64 oracle, T7 the real Triton kernels inside run_regrouped.

  OKC_MEM=8G dev/gpurun .venv-judge/bin/python -I -B serving/m0e_v2f_20261115/tests/decode_gemm_gpu.py --tree <v2f tree> \
      [--out FILE] [--only T1,T3,T4,T7]

The tree's package is loaded by path (decode, gemm, runner, selftest, packing, finalize import only torch and triton).
- T1: decode.decode_experts against packing._unpack_expert + selftest._dequant (the reference dequant), bit for bit
  (BF16 bits, -0 included): full gate/up and down experts, random codes, every scale byte a prmt layer can hold
  (0x08..0x7E; with SC6 0x40..0x7E), both SC6 states, groups of 1 and 2, experts 0, 17 and 31 of a 32-expert bank.
- T3: inputs whose partial sums are exact in FP32 (sparse rows, NVFP4 weights of small scale), so the result cannot
  depend on summation order. The down output equals the oracle (selftest._oracle_gemm x the norm gain) bit for bit;
  the gate/up output's up half bit for bit (gate rows set so that 1 + exp(-g) == 1 in FP32: the SiLU is then g),
  and its gate half bit for bit at large values; cases: BF16 ties both ways and signed, values on both sides of
  2^-7, grid ties both ways and signed, a negative grid value rounding to -0. The SiLU of small gate values is
  compared with the FP64 oracle within one BF16 step (FP32 exp against FP64: not bit-exact by construction).
- T4: random experts (SC6 and plain), random BF16 activations, global scales in the real checkpoint's range: decode
  -> gate_up_silu -> down_gain against the FP64 oracle (selftest._oracle_gemm, SiLU in FP64) on v2d's per-expert block
  statistic and bounds (selftest.block_stats, MAIN_BLOCK_BOUNDS), clean, and failing for three planted defects (the
  down global scale used for gate/up, the tiles' expert swapped, gate and up halves swapped).
- T7: a full 32-expert layer; runner.run_regrouped with min_routes=1 (every routed expert decoded once, no kernel
  launch: the extension is tests/standin_wgs.py's and is never called) against selftest._reference (the FP64 oracle
  with stock's rounding points, the norm and the weighted sum): iso1024 on block_stats and MAIN_BLOCK_BOUNDS, the
  mixed batch on mixed_statistic and MIXED_BOUND, and the S-set: the v28 H200 run's S counts (tests/sset.py) at
  8,192 and 16,384 tokens (one expert with 5,530 or 11,059 routes, experts with 1 or 2), on mixed_statistic and
  MIXED_BOUND; selftest.check_decode passes on the layer (check_decode_once runs in the M4 replay).
This GPU (sm_120, about 100 KB of shared memory per block) cannot hold the H200 tile configurations of gemm.py, so the
tests set gemm.GATE_UP_CONFIG / DOWN_CONFIG to LOCAL_CONFIG (same kernel source, smaller tiles); T10 cross-compiles
the H200 configurations for sm_90a. Prints DECODE_GEMM_GPU <ok>/<n> OK; exit 0 only if all pass.
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sset  # noqa: E402
import standin_wgs as SW  # noqa: E402

RESULTS = []
LOCAL_CONFIG = {"BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8, "num_warps": 4, "num_stages": 2}


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), str(detail)[:600]))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:300]}]" if detail != "" else ""), flush=True)


def load(tree: Path):
    root = tree / "python/sglang"
    for name, path in (("sglang", root), ("sglang.srt", root / "srt"), ("sglang.srt.layers", root / "srt/layers"),
                       ("sglang.srt.layers.moe", root / "srt/layers/moe")):
        m = types.ModuleType(name)
        m.__path__ = [str(path)]
        sys.modules[name] = m
    from sglang.srt.layers.moe.muse_spark_wgs import decode, gemm, packing, runner, selftest  # noqa: E402
    return types.SimpleNamespace(decode=decode, gemm=gemm, packing=packing, runner=runner, selftest=selftest)


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def scale_bytes(gen, shape, sc6, dev):
    lo, hi = (0x40, 0x7F) if sc6 else (0x08, 0x7F)
    b = torch.randint(lo, hi, shape, generator=gen, device=dev, dtype=torch.int32).to(torch.uint8)
    b.view(-1)[: hi - lo] = torch.arange(lo, hi, device=dev, dtype=torch.int32).to(torch.uint8)  # every byte appears
    return b


def make_bank(M, gen, dev, *, gated, sc6, experts, fill=None):
    """A 32-expert bank whose experts `experts` pack the given (or random) checkpoint tensors; the other experts'
    bytes are random (the decoder never reads them). Returns (bank, {e: (codes, scale bytes)})."""
    pk = M.packing
    rows, cols = (2 * pk._INTER, pk._HIDDEN) if gated else (pk._HIDDEN, pk._INTER)
    rowmap = pk._gate_up_rows(dev) if gated else torch.arange(rows, device=dev)
    per = rows * cols // 2 + rows * cols // 16 * (768 if sc6 else 1024) // 1024
    bank = torch.randint(0, 256, (32 * per,), generator=gen, device=dev, dtype=torch.int32).to(torch.uint8)
    native = {}
    for e in experts:
        if fill is not None:
            codes, sb = fill(e)
        else:
            codes = torch.randint(0, 256, (rows, cols // 2), generator=gen, device=dev, dtype=torch.int32).to(torch.uint8)
            sb = scale_bytes(gen, (rows, cols // 16), sc6, dev)
        bank[e * per:(e + 1) * per] = pk._wgs_copy(codes, sb.view(torch.float8_e4m3fn), rowmap, sc6)
        native[e] = (codes, sb)
    return bank, native, per


def ref_dequant_bf16(M, codes, sb, chunk=1024):
    out = torch.empty((codes.shape[0], codes.shape[1] * 2), dtype=torch.bfloat16, device=codes.device)
    for r0 in range(0, codes.shape[0], chunk):
        out[r0:r0 + chunk] = M.selftest._dequant(codes[r0:r0 + chunk], sb[r0:r0 + chunk].view(torch.float8_e4m3fn)).to(torch.bfloat16)
    return out


# --------------------------------------------------------------------------------------------- T1
def t1(M, dev):
    gen = torch.Generator(device=dev).manual_seed(101)
    pk = M.packing
    for sc6 in (False, True):
        for gated in (True, False):
            name = f"{'gate/up' if gated else 'down'} sc6={int(sc6)}"
            bank, native, per = make_bank(M, gen, dev, gated=gated, sc6=sc6, experts=(0, 17, 31))
            rows = 2 * pk._INTER if gated else pk._HIDDEN
            rowmap = pk._gate_up_order(dev) if gated else torch.arange(rows, device=dev)
            out = torch.full((2, rows, 4096), float("nan"), dtype=torch.bfloat16, device=dev)
            ok_all, detail = True, {}
            for group in ((31,), (0, 17)):
                out.fill_(float("nan"))
                M.decode.decode_experts(bank, list(group), out, gated=gated, sc6=sc6)
                for i, e in enumerate(group):
                    codes, sb = pk._unpack_expert(bank[e * per:(e + 1) * per], rowmap, sc6)
                    inv_ok = torch.equal(codes, native[e][0]) and torch.equal(sb, native[e][1])
                    want = ref_dequant_bf16(M, codes, sb)
                    same = torch.equal(bits(out[i]), bits(want))
                    negz = int(((bits(want) == -32768) & (bits(out[i]) == -32768)).sum())
                    detail[f"{group}->{e}"] = {"bits_equal": same, "inverse_ok": inv_ok, "neg_zero": negz,
                                               "rows_off": int((bits(out[i]) != bits(want)).any(1).sum())}
                    ok_all &= same and inv_ok and negz > 0
            check(f"T1 decode_experts == _unpack_expert + the reference dequant bit for bit, {name}: experts 31 (alone) "
                  f"and 0, 17 (a group of 2), random codes, every scale byte of the range", ok_all, detail)
            del bank, out
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------------- T3
E2M1_ONE = 2  # code of 1.0
SCALE_ONE = 0x38  # e4m3 1.0
K1, K2, K3 = 7, 9, 13  # three columns of K block 0, which gets scale 1.0 for every row


def exact_weights(M, dev, gen, rows, *, gate_up_mode=None):
    """Checkpoint tensors whose rows have weight 1.0 at columns K1 and K2 (and, for gate rows in the gated cases, 1.0
    at K3 instead), zero codes elsewhere in K block 0 (scale 1.0), and random small codes elsewhere."""
    codes = torch.randint(0, 256, (rows, 2048), generator=gen, device=dev, dtype=torch.int32).to(torch.uint8)
    sb = torch.full((rows, 256), SCALE_ONE, dtype=torch.uint8, device=dev)
    nib = torch.stack((codes & 0xF, codes >> 4), -1).view(rows, 4096)
    nib[:, :16] = 0
    if gate_up_mode is None:
        nib[:, K1] = nib[:, K2] = E2M1_ONE
    else:
        half = rows // 2
        tested, other = (slice(half, rows), slice(0, half)) if gate_up_mode == "up" else (slice(0, half), slice(half, rows))
        nib[tested, K1] = nib[tested, K2] = E2M1_ONE
        nib[other, K3] = E2M1_ONE
    codes = (nib.view(rows, 2048, 2)[..., 0] | (nib.view(rows, 2048, 2)[..., 1] << 4)).contiguous()
    return codes, sb


# (A, B): the row's x at K1 and K2, so the accumulator is A + B exactly; with gs = 1 these cover the epilogue's cases
SMALL = [(1.0, 2**-8), (1.0, 3 * 2**-8), (-1.0, -2**-8), (1.0, 2**-9), (2**-7, 0.0), (2**-7, 2**-15), (2**-7, -2**-15),
         (2.5 * 2**-14, 0.0), (3.5 * 2**-14, 0.0), (-2.5 * 2**-14, 0.0), (-0.4 * 2**-14, 0.0), (127 * 2**-14, 0.0),
         (0.5 * 2**-14, 0.0), (1.5 * 2**-14, 0.0), (-1.5 * 2**-14, 0.0), (0.0, 0.0), (3.0, 2**-6), (-6.0, -2**-5),
         (2**-7, -2**-14), (2**-10, 2**-18)]
LARGE = [(32.0, 2**-3), (32.0, 3 * 2**-3), (64.0, 2**-2), (24.0, 2**-4), (20.0, 2**-5), (40.0, 0.125)]


def exact_rows(values, dev, *, k3=None):
    x = torch.zeros((128, 4096), dtype=torch.bfloat16, device=dev)
    for r, (a, b) in enumerate(values):
        x[r, K1], x[r, K2] = a, b
    if k3 is not None:
        x[:, K3] = k3
    return x


def tiles(n_tiles, dev, expert=0):
    return (torch.zeros(n_tiles, dtype=torch.int32, device=dev),
            torch.full((n_tiles,), expert, dtype=torch.int32, device=dev))


def t3(M, dev):
    gen = torch.Generator(device=dev).manual_seed(303)
    st, pk = M.selftest, M.packing
    gs_vec = torch.ones(32, dtype=torch.float32, device=dev)
    for gs_val in (1.0, float(torch.tensor(3.1e-5).to(torch.bfloat16))):
        gs_vec[0] = gs_val
        # down: y = bf16(sfr(A + B) x gs) x gain, FP32
        codes, sb = exact_weights(M, dev, gen, pk._HIDDEN)
        bank, _, _ = make_bank(M, gen, dev, gated=False, sc6=False, experts=(0,), fill=lambda e: (codes, sb))
        w2 = torch.empty((1, pk._HIDDEN, pk._INTER), dtype=torch.bfloat16, device=dev)
        M.decode.decode_experts(bank, [0], w2, gated=False, sc6=False)
        wprime = ((torch.randint(-64, 65, (4096,), generator=gen, device=dev).float()) * 2**-7).to(torch.bfloat16)
        gain = (1.0 + wprime.float()).to(torch.float64)
        a = exact_rows(SMALL + LARGE, dev)
        y = torch.empty((128, pk._HIDDEN), dtype=torch.float32, device=dev)
        slot, exp = tiles(1, dev)
        M.gemm.down_gain(a, w2, slot, exp, gs_vec, wprime, out=y, slot_base=0, block_m=128)
        want = (st._oracle_gemm(a.double(), codes, sb.view(torch.float8_e4m3fn), torch.tensor(gs_val, dtype=torch.float64, device=dev))
                * gain).to(torch.float32)
        n = len(SMALL + LARGE)
        same = torch.equal(bits(y[:n]), bits(want[:n]))
        negz = bool((bits(y[10]) == bits(torch.tensor(-0.0, device=dev))).all())  # (-0.4 x 2^-14): rint -> -0
        check(f"T3 down_gain == the oracle bit for bit on {n} exact cases (ties, both sides of 2^-7, grid ties, signed "
              f"zero), gs = {gs_val:.4g}", same and (negz or gs_val != 1.0),
              {"rows_off": int((bits(y[:n]) != bits(want[:n])).any(1).sum()), "neg_zero_case": negz})
        if gs_val != 1.0:
            continue  # the gated cases need g exactly 64 (gs = 1): then silu(g) = g and the products are exact
        # gate/up, the up half: gate rows give g = 64 at K3 (64 > 17: 1 + exp(-g) == 1 in FP32), up rows A + B
        for mode, values, k3 in (("up", SMALL + LARGE, 64.0), ("gate", LARGE, 64.0)):
            codes13, sb13 = exact_weights(M, dev, gen, 2 * pk._INTER, gate_up_mode=mode)
            bank13, _, _ = make_bank(M, gen, dev, gated=True, sc6=False, experts=(0,), fill=lambda e: (codes13, sb13))
            w13 = torch.empty((1, 2 * pk._INTER, pk._HIDDEN), dtype=torch.bfloat16, device=dev)
            M.decode.decode_experts(bank13, [0], w13, gated=True, sc6=False)
            x = exact_rows(values, dev, k3=k3)
            out = torch.empty((128, pk._INTER), dtype=torch.bfloat16, device=dev)
            M.gemm.gate_up_silu(x, torch.arange(128, device=dev), w13, slot, exp, gs_vec, out=out, slot_base=0, block_m=128)
            h = st._oracle_gemm(x.double(), codes13, sb13.view(torch.float8_e4m3fn), torch.tensor(gs_val, dtype=torch.float64, device=dev))
            g, u = h[:, :pk._INTER], h[:, pk._INTER:]
            want = st._bf16(g / (1.0 + torch.exp(-g)) * u).to(torch.bfloat16)
            n = len(values)
            same = torch.equal(bits(out[:n]), bits(want[:n]))
            check(f"T3 gate_up_silu == the oracle bit for bit, the {mode} half's {n} exact cases"
                  + (" (large gate values)" if mode == "gate" else "") + f", gs = {gs_val:.4g}", same,
                  {"rows_off": int((bits(out[:n]) != bits(want[:n])).any(1).sum())})
        # gate half, small values: SiLU in FP32 against FP64, within one BF16 step
        codes13, sb13 = exact_weights(M, dev, gen, 2 * pk._INTER, gate_up_mode="gate")
        bank13, _, _ = make_bank(M, gen, dev, gated=True, sc6=False, experts=(0,), fill=lambda e: (codes13, sb13))
        M.decode.decode_experts(bank13, [0], w13, gated=True, sc6=False)
        x = exact_rows(SMALL, dev, k3=64.0)
        M.gemm.gate_up_silu(x, torch.arange(128, device=dev), w13, slot, exp, gs_vec, out=out, slot_base=0, block_m=128)
        h = st._oracle_gemm(x.double(), codes13, sb13.view(torch.float8_e4m3fn), torch.tensor(gs_val, dtype=torch.float64, device=dev))
        g, u = h[:, :pk._INTER], h[:, pk._INTER:]
        want = st._bf16(g / (1.0 + torch.exp(-g)) * u).to(torch.bfloat16)
        n = len(SMALL)
        steps = (st._ordinal(out[:n]) - st._ordinal(want[:n])).abs()
        check(f"T3 gate_up_silu, the gate half's {n} small cases (SiLU not exact in FP32): within one BF16 step of the "
              f"FP64 oracle, gs = {gs_val:.4g}", int(steps.max()) <= 1,
              {"max_steps": int(steps.max()), "elements_off": int((steps > 0).sum())})


# --------------------------------------------------------------------------------------------- T4
def random_pipeline(M, dev, gen, *, sc6, defect=None):
    pk, st = M.packing, M.selftest
    experts = (3, 20)
    bank13, nat13, _ = make_bank(M, gen, dev, gated=True, sc6=sc6, experts=experts)
    bank2, nat2, _ = make_bank(M, gen, dev, gated=False, sc6=sc6, experts=experts)
    gs13 = torch.zeros(32, dtype=torch.float32, device=dev)
    gs2 = torch.zeros(32, dtype=torch.float32, device=dev)
    gs13[list(experts)] = (torch.rand(2, generator=gen, device=dev) * 7e-5 + 9e-6).to(torch.bfloat16).float()
    gs2[list(experts)] = (torch.rand(2, generator=gen, device=dev) * 7e-5 + 9e-6).to(torch.bfloat16).float()
    wprime = (torch.randn(4096, generator=gen, device=dev) * 0.05).to(torch.bfloat16)
    rows_e = 256
    x = torch.randn((2 * rows_e, 4096), generator=gen, device=dev).to(torch.bfloat16)
    w13 = torch.empty((2, 2 * pk._INTER, pk._HIDDEN), dtype=torch.bfloat16, device=dev)
    w2 = torch.empty((2, pk._HIDDEN, pk._INTER), dtype=torch.bfloat16, device=dev)
    M.decode.decode_experts(bank13, list(experts), w13, gated=True, sc6=sc6)
    M.decode.decode_experts(bank2, list(experts), w2, gated=False, sc6=sc6)
    slot = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=dev)
    exp = torch.tensor([experts[0]] * 2 + [experts[1]] * 2, dtype=torch.int32, device=dev)
    gsu = gs13
    if defect == "down scale for gate/up":
        gsu = gs2
    if defect == "tiles' expert swapped":
        slot = 1 - slot
    if defect == "gate and up halves swapped":
        w13 = torch.cat((w13[:, pk._INTER:], w13[:, :pk._INTER]), 1).contiguous()
    abuf = torch.empty((2 * rows_e, pk._INTER), dtype=torch.bfloat16, device=dev)
    y = torch.empty((2 * rows_e, pk._HIDDEN), dtype=torch.float32, device=dev)
    rows = torch.arange(2 * rows_e, device=dev)
    M.gemm.gate_up_silu(x, rows, w13, slot, exp, gsu, out=abuf, slot_base=0, block_m=128)
    M.gemm.down_gain(abuf, w2, slot, exp, gs2, wprime, out=y, slot_base=0, block_m=128)
    gain = (1.0 + wprime.float()).to(torch.bfloat16).float()
    ref = []
    for i, e in enumerate(experts):
        xe = x[i * rows_e:(i + 1) * rows_e].double()
        h = st._oracle_gemm(xe, nat13[e][0], nat13[e][1].view(torch.float8_e4m3fn), gs13[e].double())
        g, u = h[:, :pk._INTER], h[:, pk._INTER:]
        a = st._bf16(g / (1.0 + torch.exp(-g)) * u)
        ref.append(st._oracle_gemm(a, nat2[e][0], nat2[e][1].view(torch.float8_e4m3fn), gs2[e].double()))
    ref = torch.cat(ref).to(torch.bfloat16)
    got = (y / gain).to(torch.bfloat16)  # y = bf16 value x gain, exact: dividing back is exact
    bias, excess = st.block_stats(got, ref, blocks=2)
    b0, e0 = st.MAIN_BLOCK_BOUNDS
    inside = bool(((bias.abs() < b0) & (excess < e0)).all())
    return inside, {"bias": [round(float(v), 4) for v in bias], "excess": [float(f"{v:.3g}") for v in excess],
                    "gain_exact": bool(torch.equal(got.float() * gain, y))}


def t4(M, dev):
    gen = torch.Generator(device=dev).manual_seed(404)
    for sc6 in (True, False):
        ok, det = random_pipeline(M, dev, gen, sc6=sc6)
        check(f"T4 decode -> gate_up_silu -> down_gain against the FP64 oracle within v2d's block bounds "
              f"(|bias| < {M.selftest.MAIN_BLOCK_BOUNDS[0]}, excess < {M.selftest.MAIN_BLOCK_BOUNDS[1]}), "
              f"2 experts x 256 random rows, sc6={int(sc6)}", ok and det["gain_exact"], det)
    for defect in ("down scale for gate/up", "tiles' expert swapped", "gate and up halves swapped"):
        ok, det = random_pipeline(M, dev, gen, sc6=True, defect=defect)
        check(f"T4 planted defect '{defect}' exceeds the bounds", not ok, det)


# --------------------------------------------------------------------------------------------- T7
class Layer:
    pass


def make_layer(M, dev, gen):
    pk = M.packing
    lay = Layer()
    lay.gate_up_proj = torch.randint(0, 256, (32, 2 * pk._INTER, 2048), generator=gen, device=dev, dtype=torch.int32).to(torch.uint8)
    lay.down_proj = torch.randint(0, 256, (32, pk._HIDDEN, 2048), generator=gen, device=dev, dtype=torch.int32).to(torch.uint8)
    lay.gate_up_proj_weight_scale = scale_bytes(gen, (32, 2 * pk._INTER, 256), True, dev).view(torch.float8_e4m3fn)
    lay.down_proj_weight_scale = scale_bytes(gen, (32, pk._HIDDEN, 256), True, dev).view(torch.float8_e4m3fn)
    lay.global_num_experts = 256
    return lay


def t7(M, dev):
    gen = torch.Generator(device=dev).manual_seed(707)
    pk, st, rn = M.packing, M.selftest, M.runner
    lay = make_layer(M, dev, gen)
    sc6 = pk.scales_sc6_exact(lay.gate_up_proj_weight_scale, lay.down_proj_weight_scale)
    prmt = pk.scales_prmt_exact(lay.gate_up_proj_weight_scale, lay.down_proj_weight_scale)
    banks = pk.build_banks(lay, sc6=sc6)
    mism = pk.verify_banks(lay, banks=banks, sc6=sc6)
    gs13 = (torch.rand(32, generator=gen, device=dev) * 7e-5 + 9e-6).to(torch.bfloat16).float()
    gs2 = (torch.rand(32, generator=gen, device=dev) * 7e-5 + 9e-6).to(torch.bfloat16).float()
    wprime = ((torch.randint(-12, 13, (4096,), generator=gen, device=dev).float()) * 2**-7).to(torch.bfloat16)
    lo = 64

    class Norm:
        eps = 1e-8

    fast = rn.FastMoe(weights=[banks[0], gs13, banks[1], gs2, wprime], local_start=lo, defines=(),
                      ext=SW.StandInExt(SW.csrc_constants(TREE), lo=lo), post_expert_norm=Norm, device=dev,
                      prmt=prmt, sc6=sc6)
    check("T7 setup: a full random 32-expert SC6 layer, banks verified against the checkpoint", mism is None and prmt and sc6,
          {"mismatch": mism, "prmt": prmt, "sc6": sc6})
    eff = 1.0 + wprime.double()
    args = {"layer": lay, "gs13": gs13, "gs2": gs2, "eff": eff, "lo": lo, "check_time": lambda s: None}
    x, ids, tw = st._isolation(1024, 256, lo, 8024, dev)
    ref = st._reference(x=x, ids=ids, tw=tw, **args)
    out = torch.empty((1024, 4096), dtype=torch.bfloat16, device=dev)
    rn.run_regrouped(fast, x, ids, tw, out, min_routes=1)
    bias, excess = st.block_stats(out, ref, blocks=32)
    b0, e0 = st.MAIN_BLOCK_BOUNDS
    worst = int(torch.argmax(torch.maximum(bias.abs() / b0, excess / e0)))
    check(f"T7 run_regrouped(min_routes=1) on iso1024 (every expert decoded once, real decoder, GEMMs and finalize) "
          f"within v2d's block bounds against selftest._reference, all 32 experts; no kernel launch",
          bool(((bias.abs() < b0) & (excess < e0)).all()) and not fast.ext.launches,
          {"max_bias": float(bias.abs().max()), "max_excess": float(excess.max()), "worst_expert": worst,
           "launches": len(fast.ext.launches)})
    x, ids, tw, n_local = st.mixed_batch(784, 256, lo, 4646, dev)
    ref = st._reference(x=x, ids=ids, tw=tw, **args)
    out = torch.empty((784, 4096), dtype=torch.bfloat16, device=dev)
    rn.run_regrouped(fast, x, ids, tw, out, min_routes=1)
    stat = st.mixed_statistic(out=out, ref=ref, ids=ids, tw=tw, lo=lo, n_local=n_local)
    check(f"T7 run_regrouped(min_routes=1) on the mixed batch (0-3 local routes per token) against selftest._reference: "
          f"mixed_statistic below MIXED_BOUND ({st.MIXED_BOUND})", stat < st.MIXED_BOUND, {"statistic": stat})
    data = sset.load()
    for t, item in ((8192, "L59.r0"), (16384, "L38.r1")):
        counts = data["S"][str(t)][item]
        ids = sset.ids_from_counts(counts, t, lo, 900 + t).to(dev)
        g = torch.Generator(device=dev).manual_seed(910 + t)
        x = torch.randn((t, 4096), generator=g, device=dev).to(torch.bfloat16)
        tw = torch.rand((t, 8), generator=g, device=dev)
        tw = tw / tw.sum(1, keepdim=True)
        v = ids.to(torch.int64) - lo
        n_local = ((v >= 0) & (v < 32)).sum(1)
        t0 = time.time()
        ref = st._reference(x=x, ids=ids, tw=tw, **args)
        out = torch.empty((t, 4096), dtype=torch.bfloat16, device=dev)
        rn.run_regrouped(fast, x, ids, tw, out, min_routes=1)
        stat = st.mixed_statistic(out=out, ref=ref, ids=ids, tw=tw, lo=lo, n_local=n_local)
        check(f"T7 S-set: run_regrouped(min_routes=1) on S's counts at T = {t} ({item}'s expert order, largest "
              f"{max(counts)}, {sum(1 for c in counts if c)} experts routed; every one decoded once, real decoder, GEMMs "
              f"and finalize) against selftest._reference: mixed_statistic below MIXED_BOUND ({st.MIXED_BOUND}); no "
              f"kernel launch", stat < st.MIXED_BOUND and not fast.ext.launches,
              {"statistic": stat, "launches": len(fast.ext.launches), "seconds": round(time.time() - t0, 1)})
        del ref, out, x, ids, tw
        torch.cuda.empty_cache()
    text = st.check_decode(fast, lay, check_time=lambda s: None)
    check("T7 selftest.check_decode passes on the layer (experts 0 and 31, both banks, bit for bit)", text == "decode:exact", text)


TREE = None


def main() -> int:
    global TREE
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--out", default=str(HERE / "out/decode_gemm_gpu.json"))
    ap.add_argument("--only", default="T1,T3,T4,T7")
    a = ap.parse_args()
    TREE = Path(a.tree)
    M = load(TREE)
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    if torch.cuda.get_device_capability(dev) != (9, 0):
        M.gemm.GATE_UP_CONFIG = dict(LOCAL_CONFIG)
        M.gemm.DOWN_CONFIG = dict(LOCAL_CONFIG)
    t0 = time.time()
    for name, fn in (("T1", t1), ("T3", t3), ("T4", t4), ("T7", t7)):
        if name not in a.only.split(","):
            continue
        try:
            fn(M, dev)
        except Exception as exc:  # noqa: BLE001 - a group that raises is a failed check; the others still run
            import traceback

            traceback.print_exc()
            check(f"{name} ran to its end", False, f"{type(exc).__name__}: {exc}")
        torch.cuda.empty_cache()
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"DECODE_GEMM_GPU {n_ok}/{len(RESULTS)} OK in {time.time() - t0:.0f}s  {torch.cuda.get_device_name(dev)} "
          f"sm_{''.join(map(str, torch.cuda.get_device_capability(dev)))} torch {torch.__version__}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": RESULTS, "local_config": LOCAL_CONFIG}, indent=1) + "\n")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
