"""Unit tests for the launch plan of the WGS load-time self-test (CPU only).

The kernel, the FP64 reference and the norm known-answer check are stubbed with one cheap model, so every launch is
exact unless a test plants a defect. Besides its 384-token chunks, the self-test must keep its decode-width launches:
the T8 empty-route launch, and iso1024 as 32 runner calls of one local expert's 32 rows. Those calls split stream-K
units into three or more shares, as decode widths do. These tests pin the plan, and check that a defect only those
launches can see is rejected.
"""

import sys
import types

import pytest
import torch

from sglang.srt.layers.moe.muse_spark_wgs import runner
from sglang.srt.layers.moe.muse_spark_wgs import selftest as st
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

LO, N_GLOBAL, EXPERT = 64, 256, 5


def _model(x, ids, tw, lo):
    """Stand-in for both the kernel and the reference: each row scaled by its local route weight."""
    local = (ids >= lo) & (ids < lo + runner.LOCAL_EXPERTS)
    weight = torch.where(local, tw.float(), torch.zeros_like(tw, dtype=torch.float32))
    return (x.float() * weight.sum(1, keepdim=True)).to(torch.bfloat16)


class _Ext:
    def __init__(self, launches, defect):
        self.launches, self.defect = launches, defect

    def wgs_moe_forward(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
        self.launches.append(x.shape[0])
        out.copy_(_model(x, ids, tw, lo))
        if self.defect is not None:
            self.defect(x, ids, out, lo)


@pytest.fixture
def selftest(monkeypatch):
    monkeypatch.setattr(
        runner, "shared_state", lambda dev: {"scratch": [], "grid": 132}
    )
    monkeypatch.setattr(st, "_check_norm_semantics", lambda norm, *, eff: "norm:0d")
    monkeypatch.setattr(
        st, "_reference", lambda *, x, ids, tw, lo, **kw: _model(x, ids, tw, lo)
    )

    def run(defect=None):
        launches = []
        scales = torch.ones(runner.LOCAL_EXPERTS)
        norm_w = torch.zeros(runner.HIDDEN, dtype=torch.bfloat16)
        fast = runner.FastMoe(
            weights=[torch.empty(0), scales, torch.empty(0), scales, norm_w],
            local_start=LO,
            defines=(),
            ext=_Ext(launches, defect),
            post_expert_norm=None,
            device=torch.device("cpu"),
        )
        layer = types.SimpleNamespace(
            global_num_experts=N_GLOBAL, _modules={"post_expert_norm": None}
        )
        return st.run_selftest(fast, layer, check_time=lambda step: None), launches

    return run


def _scale_expert_rows(out, ids, lo):
    rows = ids[:, 0] == lo + EXPERT  # iso1024: slot 0 holds each row's own local expert
    out[rows] = (out[rows].float() * (1.0 + 2.0**-6)).to(torch.bfloat16)


def test_the_self_test_keeps_its_decode_width_launches(selftest):
    summary, launches = selftest()
    # empty routes at T8 and T40; iso1024 as 32 calls of 32 rows, then as one call (chunks of 384)
    assert launches == [8, 40] + [32] * 32 + [384, 384, 256]
    assert summary == "norm:0d empty:0 t1024:b0/e0 t32:b0/e0"


def test_a_defect_only_the_32_row_calls_see_is_rejected(selftest):
    def defect(x, ids, out, lo):
        if x.shape[0] == 32:
            _scale_expert_rows(out, ids, lo)

    with pytest.raises(
        st.AdmissionRejected, match=f"32-row calls, local expert {EXPERT}:"
    ):
        selftest(defect)


def test_a_defect_only_the_one_call_sees_is_rejected(selftest):
    def defect(x, ids, out, lo):
        if x.shape[0] in (384, 256):
            _scale_expert_rows(out, ids, lo)

    with pytest.raises(st.AdmissionRejected, match=f"one call, local expert {EXPERT}:"):
        selftest(defect)


def test_a_nonzero_t8_empty_route_output_is_rejected(selftest):
    def defect(x, ids, out, lo):
        if x.shape[0] == 8:
            out[0, 0] = 1.0

    with pytest.raises(st.AdmissionRejected, match="T8 without local routes"):
        selftest(defect)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
