"""Unit tests for the WGS load-time check statistics and batches (CPU only)."""

import sys

import pytest
import torch

from sglang.srt.layers.moe.muse_spark_wgs import runner
from sglang.srt.layers.moe.muse_spark_wgs import selftest as st
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _steps(ref: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
    """ref moved by the given number of BF16 grid steps away from zero (negative: toward zero)."""
    o = st._ordinal(ref)
    return st._from_ordinal(o + torch.sign(o) * steps)


def _ref(gen, rows=64):
    x = torch.randn(rows, 4096, generator=gen)  # drawn before the row scales, as before
    return (x * (0.5 + torch.rand(rows, 1, generator=gen))).to(torch.bfloat16)


def test_exact_output_has_zero_statistics():
    ref = _ref(torch.Generator().manual_seed(1))
    bias, excess = st.block_stats(ref.clone(), ref, blocks=2)
    zero = torch.zeros(2, dtype=torch.float64)
    assert torch.equal(bias, zero) and torch.equal(excess, zero)


def test_dense_shift_away_from_zero_exceeds_the_bias_bound():
    gen = torch.Generator().manual_seed(2)
    ref = _ref(gen)
    out = _steps(ref, (torch.rand(ref.shape, generator=gen) < 0.5).long())
    bias, _ = st.block_stats(out, ref, blocks=2)
    assert bool((bias.abs() >= st.MAIN_BLOCK_BOUNDS[0]).all())


def test_wrong_block_scale_on_every_row_exceeds_the_excess_bound():
    gen = torch.Generator().manual_seed(3)
    flat = torch.randn(32, 4096, generator=gen).to(torch.bfloat16)
    bad = flat.clone()
    bad[:, 400:416] = (bad[:, 400:416].float() * 2).to(torch.bfloat16)
    _, excess = st.block_stats(bad, flat, blocks=1)
    assert float(excess[0]) >= st.MAIN_BLOCK_BOUNDS[1]


def test_documented_blind_spot_balanced_one_step_errors_pass():
    """Documented in selftest.py: errors balanced between steps away from and toward zero are not seen."""
    ref = _ref(torch.Generator().manual_seed(4), rows=32)
    sig = ref.double().abs() >= 2.0**-8 * ref.double().abs().amax()
    alt = torch.zeros(ref.shape, dtype=torch.int64)
    alt[sig] = torch.tensor([1 if i % 2 == 0 else -1 for i in range(int(sig.sum()))])
    bias, excess = st.block_stats(_steps(ref, alt), ref, blocks=1)
    assert float(bias.abs()) < st.MAIN_BLOCK_BOUNDS[0]
    assert float(excess) < st.MAIN_BLOCK_BOUNDS[1]


@pytest.mark.parametrize("which", ["output", "reference"])
def test_nonfinite_values_reject(which):
    ref = _ref(torch.Generator().manual_seed(5))
    out = ref.clone()
    (out if which == "output" else ref)[0, 0] = float("nan")
    with pytest.raises(st.AdmissionRejected):
        st.block_stats(out, ref, blocks=2)


def test_zero_energy_block_rejects():
    zero = torch.zeros(64, 4096, dtype=torch.bfloat16)
    with pytest.raises(st.AdmissionRejected):
        st.block_stats(zero, zero, blocks=2)


def test_mixed_batch_carries_local_routes_in_every_slot():
    lo, n = 64, 256
    x, ids, tw, n_local = st.mixed_batch(64, n, lo, 4646, "cpu")
    local = (ids >= lo) & (ids < lo + runner.LOCAL_EXPERTS)
    assert torch.equal(local.sum(1), n_local)
    assert torch.equal(n_local, torch.arange(64) % 4)
    assert bool(local.any(0).all())  # every slot carries a local route somewhere
    assert torch.allclose(tw.double().sum(1), torch.ones(64, dtype=torch.float64))


def test_mixed_statistic_requires_exact_zeros_without_local_routes():
    lo, n = 64, 256
    _, ids, tw, n_local = st.mixed_batch(8, n, lo, 4646, "cpu")
    ref = torch.randn(8, 4096).to(torch.bfloat16)
    ref[n_local == 0] = 0
    stat = st.mixed_statistic(
        out=ref.clone(), ref=ref, ids=ids, tw=tw, lo=lo, n_local=n_local
    )
    assert stat == 0.0
    leak = ref.clone()
    leak[int(torch.nonzero(n_local == 0)[0]), 3] = 1e-3
    with pytest.raises(st.AdmissionRejected):
        st.mixed_statistic(out=leak, ref=ref, ids=ids, tw=tw, lo=lo, n_local=n_local)


def test_mixed_statistic_sees_a_missing_route():
    """Rows lose half their value (a dropped second route of equal weight): far above the mixed bound."""
    lo, n = 64, 256
    _, ids, tw, n_local = st.mixed_batch(16, n, lo, 4646, "cpu")
    ref = torch.randn(16, 4096).to(torch.bfloat16)
    ref[n_local == 0] = 0
    out = ref.clone()
    out[n_local >= 2] = (out[n_local >= 2].float() * 0.5).to(torch.bfloat16)
    stat = st.mixed_statistic(out=out, ref=ref, ids=ids, tw=tw, lo=lo, n_local=n_local)
    assert stat >= st.MIXED_BOUND


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
