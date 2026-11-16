#!/usr/bin/env python3
# v26: the v2e packet's file (serving/m0e_v2e_20261114/tests/fixtures_cpu.py, md5 faa6c4d3ba1c579b0c14ef950a26913e); v26 changes only its usage path; its ../tests/README.md
# is that packet's.
"""CPU fixtures for M0e (no GPU, no compiler, no weights): packing, statistics, mixed routes, norm known answer,
fault injection, weight lifecycle, EP checks and static patch properties.

  CUDA_VISIBLE_DEVICES= OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun .venv/bin/python -I -B \
      serving/m0e_20261116_v28/tests/fixtures_cpu.py --tree <tree from make_tree.sh> [--patch <patch.diff>] [--quick]

Prints one OK / FAIL line per fixture and a final count (capture it as tests/out/fixtures_cpu.log); writes
tests/out/fixtures_cpu.json. --quick skips the
two full-size (32-expert) bank fixtures.
REBASE-297: stock's finalize on 297e54fd runs its Triton kernel at every width when given slot ids (as stock Marlin
calls it), so the norm known answer runs that kernel in triton's CPU interpreter (TRITON_INTERPRET=1, set below).
V2 (serving/m0e_v2_20261111, host-side changes C1-C4; every edit is marked V2): --patch (default: this packet's
patch.diff) for the static checks; J4/J4b check the shortened attribution block (C3) instead of the full NOTICE; K2
gains a ROCm case and K3 the per-layer restore rule (C1, C2); new sections U (online updates through the real hook and
the real admission) and R (ROCm refusal). Superseded expectations are listed in ../tests/README.md.
V2B (serving/m0e_v2b_20261111, Sol's stage 1 B1 on v2: the update policy must not depend on a rank-local result; every
edit is marked V2B): the hook's policy function _fast_moe_eligible is extracted too and the stub layers carry Muse's EP8
configuration; U1 and U4 test ineligible models by their configuration; U4b (which accepted the defect) now asserts
uniformity; S1-S4 are fail-first cases for Sol's four sites (they fail on v2's tree); U7, U8 and J13 are new.
V2C (serving/m0e_v2c_20261111, Sol's re-check of v2b: the policy read the rank's own GPU; T3's option (a)): the policy
reads no device or build fact, so K2's non-SM90 / no-CUDA / ROCm cases and R1 now expect the SM90 refusal (with no
admission attempt and every layer stock: the documented cost); X1 is the fail-first mixed-architecture case (it fails
on v2b's tree); J13 also bans device and build reads.
V2D (serving/m0e_v2d_20261113, the allocator fix of dev/research/memory_gap_v2c_20261113/DECISION_fable.md; every edit is
marked V2D): M1a (quick) build_banks allocates both banks first at the pinned sizes and _fill_bank keeps its size assert;
M1b (full, next to B5) the banks' bytes equal v2c's packer's (v2c's packing.py from its md5-pinned patch); M2 the
admission order load, empty_cache, scratch, banks, verify; M3 the hook's empty_cache after a fast layer's checkpoint
tensors are gone and before a rejected layer's stock repack, never without the fast path. M4 is the GPU replay
(tests/replay_alloc_gpu.py). load_hook's fake torch.cuda gains a no-op empty_cache (harness port).
"""
import os

os.environ["TRITON_INTERPRET"] = "1"  # REBASE-297: before triton is imported (the finalize imports it lazily)
import argparse
import ast
import hashlib  # V2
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
    fixtures_bank_order(pk)  # V2D: M1a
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


class _StopPacking(Exception):
    pass


BANK_SIZES = {True: (587_202_560, 293_601_280), False: (603_979_776, 301_989_888)}  # V2D: DECISION_fable.md 5.1
V2C_PATCH, V2C_PATCH_MD5 = REPO / "serving/m0e_v2c_20261111/patch.diff", "75f5bab8c5508f7b3e2645d2ce5fa42a"
PACKING = "python/sglang/srt/layers/moe/muse_spark_wgs/packing.py"


def patch_new_file(patch: str, rel: str) -> str:
    """V2D: a new file of a unified diff (as prove_device_code.m0d_module_text, for any path)."""
    start = patch.index(f"+++ b/{rel}\n")
    out = []
    for line in patch[start:].split("\n")[2:]:
        if line.startswith("diff --git"):
            break
        if line.startswith("+"):
            out.append(line[1:])
    return "\n".join(out) + "\n"


def fixtures_bank_order(pk):
    """V2D M1a: build_banks allocates both banks before its first packing call, at the pinned sizes (both scale formats);
    _fill_bank fills the given bank and asserts every expert's size, expert 0 included; on_expert runs before 1..31."""
    real_empty, real_copy = torch.empty, pk._wgs_copy
    got = {}
    for sc6 in (True, False):
        events = []

        def empty(*a, **k):
            t = real_empty(*a, **k)
            if t.numel() * t.element_size() >= (1 << 20):
                events.append(("empty", t.numel() * t.element_size()))
            return t

        def copy(*a, **k):
            events.append(("copy",))
            raise _StopPacking

        # untouched CPU tensors at the real shapes (lazily backed: packing stops at its first copy)
        layer = types.SimpleNamespace(gate_up_proj=torch.empty(32, 8192, 2048, dtype=torch.uint8),
                                      gate_up_proj_weight_scale=torch.empty(32, 8192, 256, dtype=torch.uint8).view(torch.float8_e4m3fn),
                                      down_proj=torch.empty(32, 4096, 2048, dtype=torch.uint8),
                                      down_proj_weight_scale=torch.empty(32, 4096, 256, dtype=torch.uint8).view(torch.float8_e4m3fn))
        torch.empty, pk._wgs_copy = empty, copy
        try:
            pk.build_banks(layer, sc6=sc6)
        except _StopPacking:
            pass
        finally:
            torch.empty, pk._wgs_copy = real_empty, real_copy
        got[sc6] = events[:3]
    want = {sc6: [("empty", a), ("empty", b), ("copy",)] for sc6, (a, b) in BANK_SIZES.items()}

    def fill(size_of):
        bank, calls = torch.zeros(32 * 16, dtype=torch.uint8), []
        try:
            pk._fill_bank(bank, lambda e: torch.full((size_of(e),), e, dtype=torch.uint8), lambda: calls.append(1))
            return "ok", bank, len(calls)
        except AssertionError:
            return "assert", bank, len(calls)
        except Exception as exc:  # noqa: BLE001  (another tree's _fill_bank signature)
            return type(exc).__name__, bank, len(calls)

    ok_fill, bank, n_calls = fill(lambda e: 16)
    bad0, bad7 = fill(lambda e: 15 if e == 0 else 16)[0], fill(lambda e: 15 if e == 7 else 16)[0]
    filled = ok_fill == "ok" and torch.equal(bank, torch.arange(32, dtype=torch.uint8).repeat_interleave(16))
    check("M1a (V2D) build_banks allocates both banks before its first packing call, at the pinned sizes (SC6 587,202,560 "
          "+ 293,601,280 B; without SC6 603,979,776 + 301,989,888 B); _fill_bank fills the given bank, calls on_expert 31 "
          "times and asserts every expert's size, expert 0 included",
          got == want and filled and n_calls == 31 and bad0 == "assert" and bad7 == "assert",
          (got, ok_fill, n_calls, bad0, bad7))


def fixtures_full_bank(pk):
    gen = torch.Generator().manual_seed(9)
    t0 = time.time()
    # V2D M1b: v2c's own packer, from v2c's md5-pinned patch, for the byte comparison
    v2c_text = V2C_PATCH.read_bytes()
    v2c_ok = hashlib.md5(v2c_text).hexdigest() == V2C_PATCH_MD5
    vp = Path(TMP) / "v2c_packing.py"
    vp.write_text(patch_new_file(v2c_text.decode(), PACKING))
    v2c_pk = P.load_by_path("v2c_packing_ref", vp)
    for sc6 in (True, False):
        layer = FakeLayer(gen, sc6=sc6)
        banks = pk.build_banks(layer, sc6=sc6)
        ref = v2c_pk.build_banks(layer, sc6=sc6)  # V2D M1b
        md5s = [hashlib.md5(b.numpy().tobytes()).hexdigest() for b in (*banks, *ref)]
        check(f"M1b (V2D) the banks' bytes equal v2c's packer's for the same layer (sc6={sc6}; v2c's packing.py from its "
              f"md5-pinned patch)", v2c_ok and all(torch.equal(a, b) for a, b in zip(banks, ref))
              and [b.numel() for b in banks] == list(BANK_SIZES[sc6]), {"md5": md5s[:2], "v2c_md5": md5s[2:]})
        del ref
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
                 (rn, "shared_state"): rn.shared_state, (torch.cuda, "empty_cache"): torch.cuda.empty_cache,  # V2D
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
        def shared(dev):  # V2D: recorded
            calls.calls.append("scratch")
            return {"no_lut": torch.empty(0, dtype=torch.int32)}

        rn.shared_state = shared
        torch.cuda.empty_cache = lambda: calls.calls.append("empty_cache")  # V2D: recorded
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
        check("M2 (V2D) on the all-pass path admission runs load, empty_cache, scratch, banks, verify in that order (what "
              "the layer keeps is allocated first, on an emptied cache), and empty_cache only once",
              calls.calls[:5] == ["load", "empty_cache", "scratch", "banks", "verify"] and calls.calls.count("empty_cache") == 1,
              calls.calls[:8])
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
def load_hook(tree, *, switch=True, capability=(9, 0), cuda=True, hip=None):  # V2: hip (torch.version.hip)
    """The quantization hook's own module functions and two methods, executed against stubbed bases."""
    src = (tree / "python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py").read_text()  # REBASE-297: moved
    t = ast.parse(src)
    want_fn = {"_fast_moe_may_run", "_prepare_fast_moe", "_fast_moe_eligible"}  # V2B: the policy function (absent in v2)
    parts = [ast.get_source_segment(src, n) for n in t.body
             if (isinstance(n, ast.FunctionDef) and n.name in want_fn)
             or (isinstance(n, ast.Assign) and any(getattr(x, "id", "").startswith("_FAST_MOE_") for x in n.targets))]  # V2B
    cls = next(n for n in t.body if isinstance(n, ast.ClassDef) and n.name == "MuseSparkNvFp4FusedMoEMethod")
    meths = [ast.get_source_segment(src, n) for n in cls.body
             if isinstance(n, ast.FunctionDef) and n.name in ("_process_weights_for_marlin", "restore_weights_before_loading")]
    aliases = next(ast.get_source_segment(src, n) for n in cls.body if isinstance(n, ast.Assign)
                   and getattr(n.targets[0], "id", "") == "_MARLIN_PARAM_ALIASES")
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: cuda, get_device_capability=lambda *a: capability,
                                                                  empty_cache=lambda: None),  # V2D: the hook calls it
                                       version=types.SimpleNamespace(hip=hip), bfloat16=torch.bfloat16)  # V2, V2B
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


# V2B: Muse Spark's experts configuration at EP8 (what MuseSpark1xFp4Experts.__init__ sets from the model config); the
# hook's update policy reads these, so the stub layers carry them; a model-level override makes an ineligible model
MUSE_EP8 = {"num_local_experts": 32, "hidden_size": 4096, "intermediate_size_per_partition": 4096, "top_k": 8,
            "global_num_experts": 256, "params_dtype": torch.bfloat16, "moe_runner_config": types.SimpleNamespace(is_gated=True)}


class HookLayer(torch.nn.Module):
    def __init__(self, **config):
        super().__init__()
        for name in ("gate_up_proj", "down_proj", "gate_up_proj_weight_scale", "down_proj_weight_scale",
                     "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2"):
            self.register_parameter(name, torch.nn.Parameter(torch.zeros(1), requires_grad=False))
        self.fast_moe = None
        for key, value in {**MUSE_EP8, **config}.items():  # V2B
            setattr(self, key, value)


def rank_model(ns, outcomes, calls=None):
    """One simulated rank: each experts layer through the real hook; outcomes per layer: fast / stock / import.
    V2C: calls, if given, records each admission attempt."""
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
                def prep(layer, group_size, _fast=(outcome == "fast")):
                    if calls is not None:
                        calls.append("prepare")
                    return object() if _fast else None

                fake.prepare_layer = prep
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
    # V2C (option (a)): the update policy reads no device or build fact. With the switch off, updates stay allowed; on a
    # non-SM90 GPU, without CUDA or on ROCm, admission is never attempted, every layer is stock, and the policy is the
    # same refusal as on SM90 (the documented cost; was: allowed)
    sm90 = guard(rank_model(ns, ["stock"] * 2))
    for label, kw, refuse in (("the master switch off", {"switch": False}, False),
                              ("a non-SM90 GPU (SM80)", {"capability": (8, 0)}, True), ("no CUDA", {"cuda": False}, True),
                              ("ROCm, whose gfx90a also reports 9.0 (V2, C2)", {"hip": "6.4.43482"}, True)):
        ns_x, calls = load_hook(tree, **kw), []
        m = rank_model(ns_x, ["fast"] * 2, calls=calls)
        r = guard(m)
        es = [raises(ns_x["Hook"]().restore_weights_before_loading, RuntimeError, lay) for lay in m]
        stock = all(getattr(lay, "stock", False) and lay.fast_moe is None for lay in m)
        if refuse:
            ok = sm90 is not None and r == sm90 and all(e is not None for e in es)
        else:
            ok = r is None and es == [None, None] and all(getattr(lay, "restored", False) for lay in m)
        check(f"K2 (V2C) with {label}: no admission attempt, every layer stock, and the update policy "
              + ("refuses exactly as on SM90 (no device or build fact in it)" if refuse else "allows updates and restore"),
              ok and stock and calls == [], ((r or "")[:30], [e is not None for e in es], stock, calls))
    # V2 (C1): restore refuses exactly on a layer that carries the update refusal (was: whenever the fast path may run,
    # on any layer; README.md, superseded expectations)
    marked = rank_model(ns, ["fast", "stock"])
    fresh, lifted = HookLayer(), HookLayer()
    lifted._derived_weight_cache_error = None
    hook = ns["Hook"]()
    refused = [raises(hook.restore_weights_before_loading, RuntimeError, lay) for lay in marked]
    allowed = [raises(hook.restore_weights_before_loading, RuntimeError, lay) for lay in (fresh, lifted)]
    check("K3 (V2) restore_weights_before_loading refuses on layers that carry the update refusal (fast and fallen back) "
          "with its message, and runs stock's restore on a layer without one or with a lifted one",
          all(e is not None and str(e) == ns["_FAST_MOE_UPDATE_ERROR"] for e in refused) and allowed == [None, None]
          and getattr(fresh, "restored", False) and getattr(lifted, "restored", False),
          [str(e)[:40] if e else None for e in refused])
    # V2D M3: the hook's empty_cache: once after a fast layer's checkpoint tensors are gone, once before a rejected
    # layer's stock repack, never when the fast path cannot run
    natives = sorted(n for _, n in ns["Hook"]._MARLIN_PARAM_ALIASES)

    def hook_once(kw, outcome):
        ns_x, lay, events = load_hook(tree, **kw), HookLayer(), []
        ns_x["torch"].cuda.empty_cache = lambda: events.append(
            {"natives": sorted(n for n in natives if n in lay._parameters), "stock": getattr(lay, "stock", False)})
        key, pkg = "sglang.srt.layers.moe.muse_spark_wgs.admission", sys.modules["sglang.srt.layers.moe.muse_spark_wgs"]
        saved_mod, saved_attr = sys.modules.get(key), getattr(pkg, "admission", None)
        fake = types.ModuleType("fake_admission")
        fake.FastMoeIntegrityError = adm.FastMoeIntegrityError
        fake.prepare_layer = (lambda layer, group_size: object()) if outcome == "fast" else (lambda layer, group_size: None)
        try:
            sys.modules[key] = fake
            pkg.admission = fake
            ns_x["Hook"]()._process_weights_for_marlin(lay)
        finally:
            sys.modules[key] = saved_mod
            if saved_attr is not None:
                pkg.admission = saved_attr
        return events, lay

    ev_fast, lay_fast = hook_once({}, "fast")
    ev_rej, lay_rej = hook_once({}, "stock")
    offs = {label: hook_once(kw, "fast")[0] for label, kw in
            (("switch off", {"switch": False}), ("not SM90", {"capability": (8, 0)}), ("no CUDA", {"cuda": False}),
             ("ROCm", {"hip": "6.4.43482"}))}
    check("M3 (V2D) the hook calls empty_cache once after a fast layer's six checkpoint tensors are gone, once on a "
          "rejected layer before the stock repack, and never with the switch off, without SM90, without CUDA or on ROCm",
          ev_fast == [{"natives": [], "stock": False}] and lay_fast.fast_moe is not None
          and ev_rej == [{"natives": natives, "stock": False}] and getattr(lay_rej, "stock", False)
          and all(v == [] for v in offs.values()), {"fast": ev_fast, "rejected": ev_rej, "off": offs})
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


# ---------------------------------------------------------- U: online weight updates (V2, C1) and R: ROCm (V2, C2)
ROCM = "6.4.43482"


class CudaParam(torch.nn.Parameter):
    """V2B: a parameter that reports is_cuda, so admission's real _check_shapes runs on CPU (meta tensors for the
    natives: their shape, dtype and layout are real, their bytes are never read)."""

    @property
    def is_cuda(self):
        return True


class UpdateLayer(HookLayer):
    """An experts layer the real hook and the real admission (all four check_layer sub-checks real, V2B) can take on
    CPU: Muse's EP8 configuration (overridable per model), the four native code/scale tensors on the meta device at
    their real shapes, real global scales (one zero with bad_scale: an EP-local value), rank 2 of 8's expert block
    without an expert map, the weight-first norm; noncontig makes gate_up_proj non-contiguous (local tensor metadata)."""
    num_marlin_layers = 10**6  # no per-rank summary line in these fixtures

    def __init__(self, bad_scale=False, noncontig=False, **config):
        super().__init__(**config)
        n, h, i = 32, 4096, 4096
        meta = {"gate_up_proj": ((n, 2 * i, h // 2), torch.uint8), "gate_up_proj_weight_scale": ((n, 2 * i, h // 16), torch.float8_e4m3fn),
                "down_proj": ((n, h, i // 2), torch.uint8), "down_proj_weight_scale": ((n, h, i // 16), torch.float8_e4m3fn)}
        for name, (shape, dtype) in meta.items():
            t = torch.empty(shape, dtype=dtype, device="meta")
            if noncontig and name == "gate_up_proj":
                t = torch.empty((n, h // 2, 2 * i), dtype=dtype, device="meta").transpose(1, 2)
            self._parameters[name] = CudaParam(t, requires_grad=False)
        self._parameters["gate_up_proj_weight_scale_2"] = CudaParam(torch.ones(32, 2), requires_grad=False)
        self._parameters["down_proj_weight_scale_2"] = CudaParam(torch.ones(32), requires_grad=False)
        if bad_scale:
            self.down_proj_weight_scale_2.data[5] = 0.0
        self.local_expert_offset, self._expert_map = 64, None
        self._modules["post_expert_norm"] = StubNorm(torch.ones(4096, dtype=torch.bfloat16))


class AdmissionRig:
    """The tree's real admission with its device facts faked as one SM90 CUDA device (132 SMs, CUDA, not HIP) and its
    rank-local steps stubbed. V2B: check_layer and all four of its sub-checks run for real: _check_shapes on the layer's
    meta natives and real global scales, _check_ep with rank 2 of 8 (outcome ep_context makes this rank's get_parallel
    raise), _check_norm on the weight-first stub norm, _check_serving_mode on the runtime context's overlap flags. The
    stubbed bank build, scale-format probes, kernel build, self-test and watchdog fail per layer to model the other
    rank-local outcomes."""

    def __init__(self, adm):
        self.adm, self.calls, self.outcome = adm, [], "fast"
        st, pk, bd, rn = adm.selftest, adm.packing, adm.build, adm.runner
        self.saved = [(adm, "_check_ep", adm._check_ep)]
        self.saved += [(pk, n, getattr(pk, n)) for n in ("build_banks", "verify_banks", "scales_prmt_exact", "scales_sc6_exact")]
        self.saved += [(bd, "load_kernel", bd.load_kernel), (st, "run_selftest", st.run_selftest),
                       (st, "check_mixed", st.check_mixed), (rn, "shared_state", rn.shared_state),
                       (adm.threading, "Timer", adm.threading.Timer), (torch.version, "hip", torch.version.hip)]
        self.saved += [(torch.cuda, n, getattr(torch.cuda, n)) for n in
                       ("is_available", "get_device_capability", "get_device_properties", "current_device", "synchronize")]
        rig, real_ep = self, adm._check_ep
        rc = sys.modules["sglang.srt.runtime_context"]
        self.overlap = rc.get_exec().overlap

        def ep_check(layer):  # the real _check_ep; ep_context: this rank cannot read its EP group
            if rig.outcome != "ep_context":
                return real_ep(layer)
            saved = rc.get_parallel
            rc.get_parallel = lambda: (_ for _ in ()).throw(RuntimeError("injected: EP group not readable on this rank"))
            try:
                return real_ep(layer)
            finally:
                rc.get_parallel = saved

        adm._check_ep = ep_check
        pk.scales_prmt_exact = lambda *a: True
        pk.scales_sc6_exact = lambda *a: True
        pk.verify_banks = lambda layer, banks, sc6: None
        pk.build_banks = lambda layer, sc6, on_expert=None: (torch.zeros(64, dtype=torch.uint8), torch.zeros(64, dtype=torch.uint8))

        def load(defines, deadline):
            rig.calls.append("load")
            if rig.outcome == "build":
                raise FileNotFoundError("injected: nvcc not found")
            return object()

        def selftest_fn(fast, layer, check_time):
            rig.calls.append("selftest")
            if rig.outcome == "selftest":
                raise st.AdmissionRejected("injected numeric rejection", kind="check")
            return "stub"

        class Timer:
            def __init__(self, *a, **k):
                self.daemon = False

            def start(self):
                if rig.outcome == "watchdog":
                    raise RuntimeError("injected: cannot start new thread")

            def cancel(self):
                pass

        bd.load_kernel, st.run_selftest = load, selftest_fn
        st.check_mixed = lambda fast, layer, check_time: "mixed:stub"
        rn.shared_state = lambda dev: {"no_lut": torch.empty(0, dtype=torch.int32)}
        adm.threading.Timer = Timer
        torch.version.hip = None
        torch.cuda.is_available = lambda: True
        torch.cuda.get_device_capability = lambda *a: (9, 0)
        torch.cuda.get_device_properties = lambda *a: types.SimpleNamespace(multi_processor_count=132)  # H200
        torch.cuda.current_device = lambda: 0
        torch.cuda.synchronize = lambda *a: rig.calls.append("sync")

    def restore(self):
        for mod, name, value in self.saved:
            setattr(mod, name, value)
        self.overlap.enable_two_batch_overlap = False


def update_rank(ns, guard, rig, outcomes, config=None, tbo=False):
    """One simulated rank through the tree's real hook and admission: per-layer outcomes fast / selftest / build /
    watchdog / values / import / ep_context / local_shape; V2B: config overrides the model's configuration and tbo sets
    the server's two-batch overlap (both the same on every rank). Returns (model, the real update guard's verdict,
    per-layer restore results)."""
    adm = rig.adm
    adm._GIVE_UP.clear()
    adm._MIXED.clear()
    rig.overlap.enable_two_batch_overlap = tbo
    key, pkg = adm.__name__, sys.modules["sglang.srt.layers.moe.muse_spark_wgs"]
    model = torch.nn.Sequential(*[UpdateLayer(bad_scale=(o == "values"), noncontig=(o == "local_shape"), **(config or {}))
                                  for o in outcomes])
    for layer, outcome in zip(model, outcomes):
        rig.outcome = outcome
        if outcome == "import":
            saved = sys.modules[key]
            delattr(pkg, "admission")
            sys.modules[key] = None
            try:
                ns["Hook"]()._process_weights_for_marlin(layer)
            finally:
                sys.modules[key] = saved
                pkg.admission = saved
        else:
            ns["Hook"]()._process_weights_for_marlin(layer)
    rig.outcome = "fast"
    rig.overlap.enable_two_batch_overlap = False
    restore = []
    for layer in model:
        e = raises(ns["Hook"]().restore_weights_before_loading, RuntimeError, layer)
        restore.append("refused" if e is not None else ("stock" if getattr(layer, "restored", False) else "?"))
    return model, guard(model), restore


EP1 = {"global_num_experts": 32}  # V2B: one EP rank holds every expert (the tiny model's case): no rank can take it
INELIGIBLE = {  # V2B: models no rank can take, by configuration (admission's real checks refuse them too)
    "EP1 (32 global experts)": EP1,
    "another model size (hidden 2048)": {"hidden_size": 2048},
    "not gated": {"moe_runner_config": types.SimpleNamespace(is_gated=False)},
}


def fixtures_updates(adm, tree):
    """V2 (C1), V2B (Sol's B1): online weight updates on stock-only, mixed and all-fast layer sets, through the real hook,
    the real admission and SGLang's real update guard (weight_updater.py); every rank of one model must decide alike,
    whatever its own local outcome."""
    guard = base_guard(tree)
    ns = load_hook(tree, switch=True)
    msg = ns["_FAST_MOE_UPDATE_ERROR"]
    rig = AdmissionRig(adm)
    try:
        res = {}
        for name, config in INELIGIBLE.items():
            rig.calls.clear()
            m, r, rs = update_rank(ns, guard, rig, ["fast"] * 3, config=config)
            res[name] = (r, rs, all(getattr(x, "stock", False) and x.fast_moe is None for x in m),
                         [getattr(x, "_derived_weight_cache_error", None) for x in m], list(rig.calls))
        check("U1 (V2B) stock-only layer set (a model no rank can take: EP1, another model size, not gated): no update "
              "refusal, stock's restore runs, every layer takes the stock repack",
              all(r is None and rs == ["stock"] * 3 and stock and marks == [None] * 3 and "load" not in calls
                  for r, rs, stock, marks, calls in res.values()), {k: (v[0] or "")[:30] for k, v in res.items()})
        m, r, rs = update_rank(ns, guard, rig, ["fast", "selftest", "fast", "values"])
        fast = [x.fast_moe is not None and "gate_up_proj" not in x._parameters for x in m]
        check("U2 (V2) mixed layer set (fast, self-test fallback, fast, EP-local scale fallback): the update guard "
              "refuses with the patch's message and restore refuses on every layer, fast or fallen back",
              r == msg and rs == ["refused"] * 4 and fast == [True, False, True, False]
              and getattr(m[1], "stock", False) and getattr(m[3], "stock", False), (r and r[:40], rs, fast))
        m, r, rs = update_rank(ns, guard, rig, ["fast"] * 4)
        check("U3 (V2) all-fast layer set: the update guard refuses, restore refuses on every layer, every layer freed "
              "its checkpoint layout and owns its banks",
              r == msg and rs == ["refused"] * 4
              and all(x.fast_moe is not None and "gate_up_proj" not in x._parameters and "_fast_moe_w13_bank" in x._buffers
                      for x in m), (r and r[:40], rs))
        eligible = {"all fast": ["fast"] * 4, "mixed": ["fast", "selftest", "fast", "values"],
                    "all stock (self-test)": ["selftest"] * 4, "all stock (build failure, latched)": ["build"] + ["fast"] * 3,
                    "hang guard did not start": ["watchdog"] * 4, "fast-module import failure": ["import"] * 4,
                    "EP-local global scale": ["values"] * 4, "EP group unreadable (real _check_ep)": ["ep_context"] * 4,
                    "local tensor metadata refusal": ["local_shape"] * 4}
        got_e = {k: update_rank(ns, guard, rig, v)[1:] for k, v in eligible.items()}
        ineligible = {"healthy": ["fast"] * 4, "self-test would fail": ["selftest"] * 4, "build would fail": ["build"] * 4,
                      "hang guard did not start": ["watchdog"] * 4, "fast-module import failure": ["import"] * 4}
        got_i = {k: update_rank(ns, guard, rig, v, config=EP1)[1:] for k, v in ineligible.items()}
        check("U4 (V2B) rank-uniform: on one model every rank decides alike whatever its local outcome: an eligible model "
              "refuses on all 9 rank kinds (fast, mixed, self-test or build fallback, no hang guard, import failure, "
              "EP-local scale, EP group unreadable, local tensor metadata), an ineligible one (EP1) allows on all 5",
              all(r == msg and rs == ["refused"] * 4 for r, rs in got_e.values())
              and all(r is None and rs == ["stock"] * 4 for r, rs in got_i.values()),
              {**{k: (r or "")[:12] for k, (r, rs) in got_e.items()}, **{"inel " + k: r for k, (r, rs) in got_i.items()}})
        u4b = [update_rank(ns, guard, rig, o, config=EP1)[1:] for o in (["fast"] * 4, ["watchdog"] * 4, ["import"] * 4)]
        check("U4b (V2B, was v2's KNOWN RESIDUAL) on an ineligible model a rank whose hang guard cannot start, or whose "
              "fast-module import fails, allows updates exactly like a healthy rank",
              all(x == (None, ["stock"] * 4) for x in u4b), [(r or "")[:30] for r, _ in u4b])
        # ---- fail-first cases for Sol's four sites (v2: patch.diff:121-128, :161-169, :343-348, :2996-3008); each pairs a
        # healthy rank with one local failure on the same model and must fail on v2's tree
        pairs = {
            "S1 (V2B) Sol site 1, hang guard: on an ineligible model (EP1) a rank whose hang guard cannot start allows "
            "updates like the healthy rank": (["fast"] * 3, ["watchdog"] * 3, EP1, None),
            "S2 (V2B) Sol site 2, a check_layer refusal: on an eligible model a rank whose check_layer refuses on its own "
            "tensor metadata still refuses updates like the healthy fast rank": (["fast"] * 3, ["local_shape"] * 3, None, msg),
            "S3 (V2B) Sol site 3, EP context: on an eligible model a rank whose real _check_ep cannot read its EP group "
            "still refuses updates like the healthy fast rank": (["fast"] * 3, ["ep_context"] * 3, None, msg),
            "S4 (V2B) Sol site 4, optional import: on an ineligible model (EP1) a rank whose fast-module import fails "
            "allows updates like the healthy rank": (["fast"] * 3, ["import"] * 3, EP1, None),
        }
        for name, (healthy, failing, config, want) in pairs.items():
            m_h, r_h, rs_h = update_rank(ns, guard, rig, healthy, config=config)
            m_f, r_f, rs_f = update_rank(ns, guard, rig, failing, config=config)
            stock_f = all(x.fast_moe is None and getattr(x, "stock", False) for x in m_f)
            check(name, r_h == r_f == want and rs_h == rs_f and stock_f, ((r_h or "")[:20], (r_f or "")[:20], rs_h, rs_f, stock_f))
        m, r, rs = update_rank(ns, guard, rig, ["values"] * 4)
        check("U5 (V2) the global-scale check reads EP-local values, so it does not lift the refusal: such a rank refuses "
              "like a fast rank and every layer keeps stock",
              r == msg and rs == ["refused"] * 4 and all(getattr(x, "stock", False) for x in m), (r and r[:40], rs))
        check("U6 (V2) the refusal message starts as the stage-3 scorer requires, names the switch and how to allow "
              "updates", msg.startswith("Online weight updates are not supported")
              and "SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=0 to allow online updates" in msg and "SM90" in msg, msg)
        m, r, rs = update_rank(ns, guard, rig, ["fast"] * 3, tbo=True)
        u7 = (m, r, rs)
        # V2C: X1, Sol's mixed-architecture reproduction: one Muse EP8 model, the same switch and config, ranks on
        # different GPUs; only the device differs. Fails on v2b, whose policy read the rank's own capability
        got = {}
        for name, kw in (("SM90", {"capability": (9, 0)}), ("SM80", {"capability": (8, 0)}), ("SM100", {"capability": (10, 0)}),
                         ("ROCm", {"hip": ROCM}), ("no CUDA", {"cuda": False})):
            ns_r = load_hook(tree, switch=True, **kw)
            rig.calls.clear()
            m_r, r_r, rs_r = update_rank(ns_r, guard, rig, ["fast"] * 3)
            got[name] = (r_r, rs_r, [x.fast_moe is not None for x in m_r])
        check("X1 (V2C) Sol's mixed-architecture case: one Muse EP8 model on SM90, SM80, SM100, ROCm and CUDA-less ranks: "
              "every rank refuses updates alike and restore refuses; only the SM90 rank runs fast",
              all(r_r == msg and rs_r == ["refused"] * 3 for r_r, rs_r, _ in got.values())
              and got["SM90"][2] == [True] * 3 and all(f == [False] * 3 for k, (_, _, f) in got.items() if k != "SM90"),
              {k: ((v[0] or "")[:12], v[2]) for k, v in got.items()})
        m, r, rs = u7
        check("U7 (V2B, conservative by design) Muse's EP8 configuration with two-batch overlap: admission keeps every "
              "layer on stock, and every rank still refuses updates (server modes are runtime context, which the policy "
              "does not read)", r == msg and rs == ["refused"] * 3 and all(getattr(x, "stock", False) for x in m),
              ((r or "")[:30], rs))
    finally:
        rig.restore()
        adm._GIVE_UP.clear()
        adm._MIXED.clear()
    # V2B: U8, the policy cannot be contradicted: a fast state for a layer it calls ineligible fails loading
    key, pkg = adm.__name__, sys.modules["sglang.srt.layers.moe.muse_spark_wgs"]
    saved = sys.modules[key]
    fake = types.ModuleType("fake_admission")
    fake.FastMoeIntegrityError = adm.FastMoeIntegrityError
    fake.prepare_layer = lambda layer, group_size: object()
    lay = HookLayer(**EP1)
    try:
        sys.modules[key] = fake
        pkg.admission = fake
        e = raises(ns["Hook"]()._process_weights_for_marlin, RuntimeError, lay)
    finally:
        sys.modules[key] = saved
        pkg.admission = saved
    check("U8 (V2B) a fast state for a layer the policy calls ineligible fails loading instead of serving it fast and "
          "unmarked (admission's preconditions imply eligibility)",
          e is not None and "ineligible" in str(e) and lay.fast_moe is None and "gate_up_proj" in lay._parameters
          and getattr(lay, "_derived_weight_cache_error", None) is None, e)
    # V2B: J13, what the policy reads
    src = (tree / "python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py").read_text()
    fn = next((n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_fast_moe_eligible"), None)
    names = set()
    calls = set()
    imports = 0
    if fn is not None:
        for node in ast.walk(fn):
            imports += isinstance(node, (ast.Import, ast.ImportFrom))
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
            if isinstance(node, ast.Call):
                f = node.func
                calls.add(f.id if isinstance(f, ast.Name) else getattr(f, "attr", "?"))
    banned = {"get_parallel", "get_exec", "get_disagg", "runtime_context", "_parameters", "_buffers", "_expert_map", "item",
              "cpu", "data", "admission", "check_layer", "prepare_layer", "_prepare_fast_moe", "device", "post_expert_norm",
              # V2C: no device or build fact either
              "cuda", "is_available", "get_device_capability", "get_device_properties", "current_device", "version", "hip",
              "_fast_moe_may_run"}
    geo = ns.get("_FAST_MOE_GEOMETRY")
    rn, pk = adm.runner, adm.packing
    check("J13 (V2C) the update policy reads only shared facts: _fast_moe_eligible has no import, no device, build, "
          "runtime-context, tensor, parameter or admission access, calls only getattr / bool / isinstance / all / items / "
          "the switch's get, and its geometry and group equal the kernel's constants",
          fn is not None and imports == 0 and not (names & banned)
          and calls <= {"getattr", "bool", "isinstance", "all", "items", "get"}
          and geo == {"num_local_experts": rn.LOCAL_EXPERTS, "hidden_size": rn.HIDDEN,
                      "intermediate_size_per_partition": pk._INTER, "top_k": rn.TOP_K}
          and ns.get("_FAST_MOE_GROUP_SIZE") == 16 and "group_size != 16" in (Path(adm.__file__).read_text()),
          (fn is not None, imports, sorted(names & banned), sorted(calls), geo))


def fixtures_rocm(adm, tree):
    """V2 (C2): ROCm reports gfx90a as compute capability 9.0; the fast path must never be attempted there."""
    guard = base_guard(tree)
    ns = load_hook(tree, switch=True, capability=(9, 0), cuda=True, hip=ROCM)
    rig = AdmissionRig(adm)
    try:
        rig.calls.clear()
        m, r, rs = update_rank(ns, guard, rig, ["fast"] * 3)
        msg = ns["_FAST_MOE_UPDATE_ERROR"]
        check("R1 (V2C) ROCm with capability (9, 0): the hook never attempts the fast path (no admission call), every "
              "layer takes the stock repack, and the update policy is the SM90 one (refuses: no build fact in it)",
              ns["_fast_moe_may_run"]() is False and rig.calls == [] and r == msg and rs == ["refused"] * 3
              and all(getattr(x, "stock", False) for x in m), (r and r[:30], rig.calls[:3], rs))
        torch.version.hip = ROCM
        r_rocm = adm.check_layer(UpdateLayer(), group_size=16)
        torch.version.hip = None
        r_cuda = adm.check_layer(UpdateLayer(), group_size=16)
        check("R2 (V2) admission's check_layer refuses ROCm itself (also when called without the hook) and still accepts "
              "the same layer on CUDA", r_rocm is not None and "ROCm" in r_rocm and r_cuda is None, (r_rocm, r_cuda))
    finally:
        rig.restore()
        adm._GIVE_UP.clear()
        adm._MIXED.clear()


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
def fixtures_static(tree, patch_path):
    patch = Path(patch_path).read_text()  # V2: --patch (default: this packet's patch.diff)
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
    # V2 (C3): the attribution block keeps the upstream NOTICE items that pertain to this code (Apache-2.0 section 4(d)
    # lets a derivative leave out the others), a statement of changes and the license. These checks replace v4-rebase's
    # J4/J4b (every M0d NOTICE line retained, the full NOTICE contiguous); ../tests/README.md lists them as superseded.
    keell = REPO / "problems/moe_w4a16/pubbase_20261102/keell"  # the retained upstream files (md5s in its MD5SUMS)
    up_notice, up_src = (keell / "NOTICE").read_bytes(), (keell / "cand_keell_orig.py").read_bytes()
    pins = (hashlib.md5(up_notice).hexdigest(), hashlib.md5(up_src).hexdigest())
    un, us = up_notice.decode().splitlines(), up_src.decode().splitlines()
    init_text = (pkg / "__init__.py").read_text()
    init = init_text.splitlines()
    head = init[:next(i for i, ln in enumerate(init) if not ln.startswith("#"))]
    vj = next(ln.strip() for ln in un if ln.strip().startswith('"Portions Copyright vjeux'))
    al = re.search(r'"Submitted by alygg77[^"]*"', "\n".join(un)).group(0)
    kept = [un[0], un[1], vj, al]
    stripped = [ln.lstrip("#").strip() for ln in head]
    check("J4 (V2) the pertaining upstream attribution notices are kept verbatim: the NOTICE's project and copyright lines "
          "and its vjeux and alygg77 sentences, which are also the upstream MoE source's own header lines 17-18",
          pins == ("96e8655d754f5e3fcd46cadb04ee0c96", "5eb2d6d7479458918e2132f1f90cb23c") and all(k in stripped for k in kept)
          and us[16] == "# " + vj.strip('"') and us[17] == "# " + al.strip('"'), [k for k in kept if k not in stripped])
    dropped = ["chenwainuo", "ZhimaoL", "Madhavan113", "Matsvei", "matvey", "kernarc", "NathenFernandes", "MIT License",
               "Permission is hereby granted", "routertail", "cuBLASLt", "ctypes", "bf16 projections", "every board"]
    pkg_all = "\n".join(p.read_text() for p in files)
    absent_code = ["ctypes", "cuCtx", "_bind_context", "cublas"]
    other_items = ["chenwainuo", "ZhimaoL", "Madhavan113", "NathenFernandes", "routertail"]
    check("J4b (V2) no notice of code this package lacks: the dropped NOTICE items name other upstream kernels (none in "
          "the upstream MoE source), and Matsvei's portion (the ctypes context-bind helper, cuBLASLt pins) is in that "
          "source but in no package file",
          not [w for w in dropped if w in init_text] and not [w for w in absent_code if w.lower() in pkg_all.lower()]
          and not [w for w in other_items if w in up_src.decode()] and "_bind_context" in up_src.decode()
          and "cuCtxSetCurrent" in up_src.decode(),
          ([w for w in dropped if w in init_text], [w for w in absent_code if w.lower() in pkg_all.lower()]))
    check("J4d (V2) the block names the upstream file and commit, the license and its file, and states the changes, in at "
          "most 20 lines",
          all(s in " ".join(head) for s in ("keell0renz/muse-open-kernel-challenge", "kernels/muse_moe_w4a16.py",
                                            "34352903efb5f394b6fb2fb0ba7848afc39162f0", "Apache License, Version 2.0",
                                            "LICENSE file", "Changed for SGLang", "admission.py and selftest.py"))
          and len(head) <= 20, len(head))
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
    ap.add_argument("--patch", default=str(HERE.parent / "patch.diff"))  # V2
    a = ap.parse_args()
    tree = Path(a.tree)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        TMP = td
        t0 = time.time()
        adm, rc = install_stubs(tree)
        m0d = load_m0d()
        gl = load_gate_lib()
        fixtures_static(tree, a.patch)
        fixtures_packing(adm.packing, m0d, a.quick)
        fixtures_stats(adm.selftest, gl)
        fixtures_norm(adm.selftest)
        fixtures_ep(adm, rc)
        fixtures_faults(adm, tree)
        fixtures_hook(adm, tree)
        fixtures_updates(adm, tree)  # V2 (C1)
        fixtures_rocm(adm, tree)  # V2 (C2)
        fixtures_mixed(adm.selftest)
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"M0E_FIXTURES {n_ok}/{len(RESULTS)} OK in {time.time() - t0:.0f}s  margins {json.dumps(MARGINS)}")
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out/fixtures_cpu.json").write_text(json.dumps({"results": RESULTS, "margins": MARGINS}, indent=1) + "\n")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
