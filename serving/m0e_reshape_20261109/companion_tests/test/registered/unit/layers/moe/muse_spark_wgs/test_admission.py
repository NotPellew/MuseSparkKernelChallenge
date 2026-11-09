"""Unit tests for the WGS admission fault policy and preconditions (CPU only; build, packing and checks stubbed)."""

import contextlib
import types

import pytest
import torch

from sglang.srt.layers.moe.muse_spark_wgs import admission as adm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@contextlib.contextmanager
def _patched(*triples):
    saved = [(obj, name, getattr(obj, name)) for obj, name, _ in triples]
    try:
        for obj, name, value in triples:
            setattr(obj, name, value)
        yield
    finally:
        for obj, name, value in saved:
            setattr(obj, name, value)


class _Norm(torch.nn.Module):
    eps = 1e-8

    def _get_effective_weight(self):
        return torch.ones(4096, dtype=torch.bfloat16)


class _Layer(torch.nn.Module):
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
        self._modules["post_expert_norm"] = _Norm()


class _Timer:
    def __init__(self, *a, **k):
        self.daemon = False
        self.cancelled = False

    def start(self):
        pass

    def cancel(self):
        self.cancelled = True


def _stubs(calls, *, build_exc=None, selftest_exc=None, mixed_exc=None, verify=(None, None)):
    pending = list(verify)

    def verify_banks(layer, banks, sc6):
        calls.append("verify")
        return pending.pop(0) if pending else None

    def load_kernel(defines, deadline):
        calls.append("load")
        if build_exc:
            raise build_exc
        return object()

    def run_selftest(fast, layer, check_time):
        calls.append("selftest")
        if selftest_exc:
            raise selftest_exc
        return "ok"

    def check_mixed(fast, layer, check_time):
        calls.append("mixed")
        if mixed_exc:
            raise mixed_exc
        return "mixed:ok"

    return (
        (adm, "check_layer", lambda layer, group_size: None),
        (adm.packing, "scales_prmt_exact", lambda *a: True),
        (adm.packing, "scales_sc6_exact", lambda *a: True),
        (adm.packing, "build_banks", lambda layer, sc6, on_expert=None: (torch.zeros(64, dtype=torch.uint8), torch.zeros(64, dtype=torch.uint8))),
        (adm.packing, "verify_banks", verify_banks),
        (adm.build, "load_kernel", load_kernel),
        (adm.selftest, "run_selftest", run_selftest),
        (adm.selftest, "check_mixed", check_mixed),
        (adm.threading, "Timer", _Timer),
        (torch.cuda, "synchronize", lambda *a: calls.append("sync")),
    )


def _reset():
    adm._GIVE_UP.clear()
    adm._MIXED.clear()


def test_success_owns_banks_as_non_persistent_buffers():
    _reset()
    calls, layer = [], _Layer()
    with _patched(*_stubs(calls)):
        fast = adm.prepare_layer(layer, group_size=16)
    assert fast is not None and calls.count("mixed") == 1
    bufs = dict(layer.named_buffers())
    assert bufs["_fast_moe_w13_bank"].data_ptr() == fast.weights[0].data_ptr()
    assert bufs["_fast_moe_w2_bank"].data_ptr() == fast.weights[2].data_ptr()
    assert not any(k.startswith("_fast_moe") for k in layer.state_dict())


def test_build_failure_keeps_stock_and_latches():
    _reset()
    calls = []
    with _patched(*_stubs(calls, build_exc=FileNotFoundError("no nvcc"))):
        assert adm.prepare_layer(_Layer(), group_size=16) is None
        calls.clear()
        assert adm.prepare_layer(_Layer(), group_size=16) is None
    assert "load" not in calls and adm._GIVE_UP


def test_numeric_rejection_keeps_stock_for_that_layer_only():
    _reset()
    calls = []
    with _patched(*_stubs(calls, selftest_exc=adm.selftest.AdmissionRejected("injected"))):
        assert adm.prepare_layer(_Layer(), group_size=16) is None
    assert not adm._GIVE_UP and calls.count("verify") == 2 and "sync" in calls


@pytest.mark.parametrize("rejected_too", [False, True])
def test_bank_damage_after_the_kernel_ran_fails_loudly(rejected_too):
    _reset()
    exc = adm.selftest.AdmissionRejected("rejected") if rejected_too else None
    with _patched(*_stubs([], selftest_exc=exc, verify=(None, "byte changed"))):
        with pytest.raises(adm.FastMoeIntegrityError):
            adm.prepare_layer(_Layer(), group_size=16)


def test_cuda_error_during_preparation_fails_loudly():
    _reset()
    with _patched(*_stubs([], selftest_exc=torch.AcceleratorError("illegal memory access"))):
        with pytest.raises(adm.FastMoeIntegrityError):
            adm.prepare_layer(_Layer(), group_size=16)


def test_mixed_check_runs_once_per_build_pair_and_a_failure_sticks():
    _reset()
    calls = []
    with _patched(*_stubs(calls, mixed_exc=adm.selftest.AdmissionRejected("mixed"))):
        assert adm.prepare_layer(_Layer(), group_size=16) is None
    calls.clear()
    with _patched(*_stubs(calls)):
        assert adm.prepare_layer(_Layer(), group_size=16) is None
    assert "mixed" not in calls and "load" not in calls and set(adm._MIXED.values()) == {"failed"}


class _EPLayer:
    def __init__(self, n_glob=256, n_loc=32, lo=64, emap=True):
        self.global_num_experts, self.num_local_experts, self.local_expert_offset = n_glob, n_loc, lo
        ref = torch.full((n_glob,), -1, dtype=torch.int32)
        ref[lo:lo + n_loc] = torch.arange(n_loc, dtype=torch.int32)
        self._expert_map = ref if emap else None


def test_ep_precondition():
    rc = types.SimpleNamespace(moe_ep_size=8, moe_ep_rank=2)
    import sglang.srt.runtime_context as runtime_context

    with _patched((runtime_context, "get_parallel", lambda: rc)):
        assert adm._check_ep(_EPLayer()) is None
        assert adm._check_ep(_EPLayer(lo=96)) is not None  # not this rank's block
        assert adm._check_ep(_EPLayer(n_glob=32, lo=0)) is not None  # nothing outside the rank to test with
        bad = _EPLayer()
        bad._expert_map = bad._expert_map.flip(0)
        assert adm._check_ep(bad) is not None


def test_concurrent_moe_modes_are_refused():
    import sglang.srt.runtime_context as runtime_context

    overlap = types.SimpleNamespace(enable_two_batch_overlap=True, enable_single_batch_overlap=False)
    with _patched(
        (runtime_context, "get_exec", lambda: types.SimpleNamespace(overlap=overlap)),
        (runtime_context, "get_disagg", lambda: types.SimpleNamespace(enable_pdmux=False)),
    ):
        assert "--enable-two-batch-overlap" in adm._check_serving_mode()
