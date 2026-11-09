"""Unit tests for the WGS bank repack and its independent inverse (CPU only, no server, no weights)."""

import sys

import pytest
import torch

from sglang.srt.layers.moe.muse_spark_wgs import packing as pk
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _expert(rows: int, k: int, gen, sc6: bool):
    codes = torch.randint(0, 256, (rows, k // 2), generator=gen, dtype=torch.uint8)
    lo = 0x40 if sc6 else 0x08
    scales = torch.randint(lo, 0x7F, (rows, k // 16), generator=gen, dtype=torch.uint8)
    return codes, scales.view(torch.float8_e4m3fn)


def test_inverse_tables_match_the_packer():
    pos = pk._stored_pos()
    assert all(
        pk._CODE_BIT[r][u][b] == pos[(r, u, b)]
        for r in range(4)
        for u in range(2)
        for b in range(4)
    )
    assert torch.equal(pk._stage_columns(), pk._kperm_src())
    assert torch.equal(pk._gate_up_order("cpu"), pk._gate_up_rows("cpu"))


@pytest.mark.parametrize("sc6", [False, True])
def test_one_expert_round_trip(sc6):
    gen = torch.Generator().manual_seed(5)
    rows_a, rows_b = pk._gate_up_rows("cpu"), torch.arange(4096)
    c13, s13 = _expert(8192, 4096, gen, sc6)
    c2, s2 = _expert(4096, 4096, gen, sc6)
    b13, b2 = pk._wgs_copy(c13, s13, rows_a, sc6), pk._wgs_copy(c2, s2, rows_b, sc6)
    scale_bytes = pk._UNIT_SCALE_BYTES_SC6 if sc6 else pk._UNIT_SCALE_BYTES
    per_stage = pk._UNIT_CODE_BYTES + scale_bytes
    assert b13.numel() == 8192 // 256 * 16 * 4 * per_stage
    g13, gs13 = pk._unpack_expert(b13, pk._gate_up_order("cpu"), sc6)
    g2, gs2 = pk._unpack_expert(b2, rows_b, sc6)
    assert torch.equal(g13, c13) and torch.equal(gs13, s13.view(torch.uint8))
    assert torch.equal(g2, c2) and torch.equal(gs2, s2.view(torch.uint8))


def test_inverse_sees_corrupted_banks():
    gen = torch.Generator().manual_seed(7)
    rows_a, order = pk._gate_up_rows("cpu"), pk._gate_up_order("cpu")
    c13, s13 = _expert(8192, 4096, gen, True)
    clean = pk._wgs_copy(c13, s13, rows_a, True)

    def intact(bank):
        g, gs = pk._unpack_expert(bank, order, True)
        return torch.equal(g, c13) and torch.equal(gs, s13.view(torch.uint8))

    assert intact(clean)
    unit = pk._UNIT_CODE_BYTES + pk._UNIT_SCALE_BYTES_SC6
    mutants = []
    # one code nibble
    m = clean.clone()
    m[12345] ^= 0x10
    mutants.append(m)
    # one SC6 scale bit
    m = clean.clone()
    m[pk._UNIT_CODE_BYTES + 100] ^= 0x04
    mutants.append(m)
    # two warpgroup pieces swapped
    m = clean.clone()
    a, b = m[:unit].clone(), m[unit : 2 * unit].clone()
    m[:unit], m[unit : 2 * unit] = b, a
    mutants.append(m)
    # two code words swapped
    m = clean.clone()
    a = m[16:32].clone()
    m[16:32] = m[32:48]
    m[32:48] = a
    mutants.append(m)
    for m in mutants:
        assert not intact(m)


def test_scale_format_predicates():
    def sf(*vals):
        return torch.tensor(vals, dtype=torch.uint8).view(torch.float8_e4m3fn)

    assert pk.scales_prmt_exact(sf(0x08, 0x7E))
    assert not pk.scales_prmt_exact(sf(0x07))
    assert not pk.scales_prmt_exact(sf(0x7F))
    assert pk.scales_sc6_exact(sf(0x40, 0x7F)) and not pk.scales_sc6_exact(sf(0x3F))
    # SC6 planes round-trip for every 6-bit value
    s = (torch.arange(1024) % 64 + 0x40).to(torch.uint8).view(1, 1, 1, 1024)
    assert torch.equal(pk._unpack_sc6(pk._sc6_wgs(s)), s)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
