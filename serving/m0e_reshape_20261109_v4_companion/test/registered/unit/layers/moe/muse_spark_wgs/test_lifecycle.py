"""Unit tests for the WGS fast-MoE lifecycle across layers and model loads in one process (CPU only).

The fault policy, the loaded extensions and the device scratch are process-wide, while the banks
belong to each layer. These tests run the real admission, the real extension cache
(``build.load_kernel``) and the real scratch cache (``runner.shared_state``) over several layers and
two model loads. The compiler child, the bank repack, the kernel self-tests and the device queries
are stubbed.
"""

import collections
import contextlib
import gc
import logging
import sys
import types
import weakref
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.moe.muse_spark_wgs import admission as adm
from sglang.srt.layers.moe.muse_spark_wgs import build, runner
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_SC6 = build.kernel_defines(prmt=True, sc6=True)
_PRMT = build.kernel_defines(prmt=True, sc6=False)


class _Norm(torch.nn.Module):
    eps = 1e-8

    def _get_effective_weight(self):
        return torch.ones(runner.HIDDEN, dtype=torch.bfloat16)


class _Layer(torch.nn.Module):
    """One experts layer as admission reads it, counted like MuseSpark1xFp4Experts counts Marlin layers."""

    num_marlin_layers = 0

    def __init__(self, *, sc6=True, reject=None):
        super().__init__()
        type(self).num_marlin_layers += 1
        self.sc6, self.reject = sc6, reject
        self.local_expert_offset = 64
        self.global_num_experts = 256
        self.gate_up_proj = torch.zeros(1)
        self.gate_up_proj_weight_scale = torch.zeros(1)
        self.down_proj_weight_scale = torch.zeros(1)
        self.gate_up_proj_weight_scale_2 = torch.ones(32, 2)
        self.down_proj_weight_scale_2 = torch.ones(32)
        self._modules["post_expert_norm"] = _Norm()


class _Timer:
    made = []

    def __init__(self, *a, **k):
        self.daemon, self.started, self.cancelled = False, False, False
        _Timer.made.append(self)

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True


class _Ext:
    def wgs_moe_forward(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
        out.fill_(1.0)


@pytest.fixture(autouse=True)
def _fresh_process():
    """Start every test as a fresh process would, and restore the module state afterwards."""
    saved = (
        list(adm._GIVE_UP),
        dict(adm._MIXED),
        adm._LEDGER["fast"],
        collections.Counter(adm._LEDGER["stock"]),
        dict(build._LOADED),
        dict(runner._SHARED),
    )
    adm._GIVE_UP.clear()
    adm._MIXED.clear()
    adm._LEDGER["fast"] = 0
    adm._LEDGER["stock"].clear()
    build._LOADED.clear()
    runner._SHARED.clear()
    _Layer.num_marlin_layers = 0
    _Timer.made.clear()
    yield
    _current[0] = None
    adm._GIVE_UP[:] = saved[0]
    adm._MIXED.clear()
    adm._MIXED.update(saved[1])
    adm._LEDGER["fast"] = saved[2]
    adm._LEDGER["stock"].clear()
    adm._LEDGER["stock"].update(saved[3])
    build._LOADED.clear()
    build._LOADED.update(saved[4])
    runner._SHARED.clear()
    runner._SHARED.update(saved[5])


@contextlib.contextmanager
def _process(*, child_exc=None, mixed_exc=None, selftest_exc=None, damage=None):
    """Stub the device work; yield a record of compiler children, mixed checks and scratch sets."""
    rec = types.SimpleNamespace(children=[], mixed=[], scratch=0)

    def child_build(defines, timeout_s):
        rec.children.append(tuple(defines))
        if child_exc is not None:
            raise child_exc
        return "sgl_muse_wgs_moe_test", "/nonexistent/sgl_muse_wgs_moe_test.so"

    def check_mixed(fast, layer, check_time):
        rec.mixed.append(fast.defines)
        if mixed_exc is not None:
            raise mixed_exc
        return "mixed:ok"

    def run_selftest(fast, layer, check_time):
        if selftest_exc is not None:
            raise selftest_exc
        return "ok"

    def build_banks(layer, sc6, on_expert=None):
        return torch.zeros(64, dtype=torch.uint8), torch.zeros(64, dtype=torch.uint8)

    verify = iter([None, damage])

    def verify_banks(layer, banks, sc6):
        return next(verify, None) if damage is not None else None

    def make_scratch(dev):
        rec.scratch += 1
        return [torch.zeros(4, dtype=torch.int32)]

    props = types.SimpleNamespace(multi_processor_count=132)
    with contextlib.ExitStack() as stack:
        for obj, name, value in (
            (adm, "check_layer", lambda layer, group_size: layer.reject),
            (adm.packing, "scales_prmt_exact", lambda *a: True),
            (adm.packing, "scales_sc6_exact", lambda s13, s2: _current[0].sc6),
            (adm.packing, "build_banks", build_banks),
            (adm.packing, "verify_banks", verify_banks),
            (build, "_child_build", child_build),
            (build, "_import_built", lambda name, path: _Ext()),
            (adm.selftest, "run_selftest", run_selftest),
            (adm.selftest, "check_mixed", check_mixed),
            (adm.threading, "Timer", _Timer),
            (runner, "_make_scratch", make_scratch),
            (torch.cuda, "synchronize", lambda *a: None),
            (torch.cuda, "current_device", lambda: 0),
            (torch.cuda, "get_device_properties", lambda *a: props),
        ):
            stack.enter_context(patch.object(obj, name, value))
        yield rec


# The layer being prepared: the scale-predicate stub reads its format.
_current = [None]


def _load(layers):
    """Prepare every experts layer of one model, in order, as model loading does."""
    out = []
    for layer in layers:
        _current[0] = layer
        out.append(adm.prepare_layer(layer, group_size=16))
    _current[0] = None
    return out


def _forward(fast, t=3):
    x = torch.zeros(t, runner.HIDDEN, dtype=torch.bfloat16)
    ids = torch.zeros(t, runner.TOP_K, dtype=torch.int32)
    tw = torch.zeros(t, runner.TOP_K)
    norm = fast.post_expert_norm
    return fast.forward(
        hidden_states=x, topk_ids=ids, topk_weights=tw, post_expert_norm=norm
    )


def test_mixed_check_and_build_run_once_per_scale_format_per_process():
    with _process() as rec:
        first = _load([_Layer(sc6=True) for _ in range(3)] + [_Layer(sc6=False)])
        second = _load([_Layer(sc6=False), _Layer(sc6=True)])
    assert all(f is not None for f in first + second)
    assert rec.mixed == [_SC6, _PRMT]  # the first layer of each build, once
    assert rec.children == [_SC6, _PRMT]  # one compiler child per build
    assert adm._MIXED == {(None, _SC6): "passed", (None, _PRMT): "passed"}
    assert first[0].ext is first[1].ext is second[1].ext
    assert first[3].ext is second[0].ext and first[3].ext is not first[0].ext


def test_a_failed_mixed_check_keeps_its_build_on_stock_for_the_whole_process():
    no = adm.selftest.AdmissionRejected("mixed routes", kind="mixed")
    with _process(mixed_exc=no) as rec:
        first = _load([_Layer(sc6=True), _Layer(sc6=True)])
    assert first == [None, None] and rec.mixed == [_SC6]
    with _process() as rec:  # a reload in the same process: other builds still admit
        second = _load([_Layer(sc6=True), _Layer(sc6=False), _Layer(sc6=False)])
    assert second[0] is None and second[1] is not None and second[2] is not None
    assert rec.mixed == [_PRMT] and rec.children == [_PRMT]
    assert adm._MIXED == {(None, _SC6): "failed", (None, _PRMT): "passed"}
    assert adm._LEDGER["stock"] == {"mixed": 1, "mixed check failed earlier": 2}


@pytest.mark.parametrize("failure", ["build-error", "deadline"])
def test_a_build_failure_keeps_every_later_layer_on_stock_including_reloads(failure):
    if failure == "deadline":
        exc = build.StartupDeadline("extension build exceeded 1200s")
        want = {"startup deadline": 1, "build or load": 3}
    else:
        exc = RuntimeError("extension build failed (rc 1): nvcc not found")
        want = {"build or load": 4}
    with _process(child_exc=exc) as rec:
        first = _load([_Layer(), _Layer()])
    assert first == [None, None] and rec.children == [_SC6]
    with _process() as rec:  # the reload neither retries the build nor admits
        second = _load([_Layer(), _Layer(sc6=False)])
    assert second == [None, None] and rec.children == [] and rec.mixed == []
    assert len(adm._GIVE_UP) == 1 and build._LOADED == {}
    assert adm._LEDGER["stock"] == want and adm._LEDGER["fast"] == 0


def test_a_reload_reuses_build_and_scratch_and_frees_the_previous_model():
    with _process() as rec:
        model1 = [_Layer(), _Layer()]
        fast1 = _load(model1)
        assert bool((_forward(fast1[0]) == 1.0).all())
        banks = [weakref.ref(layer._buffers["_fast_moe_w13_bank"]) for layer in model1]
        states = [weakref.ref(f) for f in fast1]
        ext = fast1[0].ext
        scratch = runner._SHARED[0]["scratch"]
        del model1, fast1
        gc.collect()
        # Process-wide state survives the model; the model's banks and states do not.
        assert all(r() is None for r in banks + states)
        assert build._LOADED and adm._MIXED and runner._SHARED
        model2 = [_Layer(), _Layer()]
        fast2 = _load(model2)
        assert bool((_forward(fast2[1]) == 1.0).all())
    assert fast2[0].ext is ext and fast2[1].ext is ext
    assert runner._SHARED[0]["scratch"] is scratch and rec.scratch == 1
    assert rec.children == [_SC6] and rec.mixed == [_SC6]


class _Collect(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def test_the_rank_summary_is_logged_once_per_load_and_counts_every_load():
    """The summary fires when every Marlin experts layer built so far has an outcome. After a
    reload in the same process, both counts are cumulative, so it covers both loads."""
    handler, level = _Collect(), adm.logger.level
    adm.logger.addHandler(handler)
    adm.logger.setLevel(logging.INFO)
    try:
        with _process():
            _load([_Layer(), _Layer(reject="precondition (test)"), _Layer()])
            first = [s for s in handler.lines if "experts layers prepared" in s]
            _load([_Layer(), _Layer(), _Layer()])
            both = [s for s in handler.lines if "experts layers prepared" in s]
    finally:
        adm.logger.removeHandler(handler)
        adm.logger.setLevel(level)
    want1 = (
        "3 experts layers prepared: 2 fast, 1 stock Marlin (reasons: precondition: 1)"
    )
    want2 = (
        "6 experts layers prepared: 5 fast, 1 stock Marlin (reasons: precondition: 1)"
    )
    assert len(first) == 1 and first[0].endswith(want1)
    assert len(both) == 2 and both[1].endswith(want2)


@pytest.mark.parametrize(
    "outcome", ["fast", "precondition", "rejected", "build-failure", "damage"]
)
def test_the_watchdog_is_cancelled_after_every_outcome(outcome):
    """A watchdog left armed would end the process with exit code 70 later, for instance during a
    reload, so every outcome must cancel the one it started."""
    kwargs = {
        "fast": {},
        "precondition": {},
        "rejected": {"selftest_exc": adm.selftest.AdmissionRejected("x")},
        "build-failure": {"child_exc": RuntimeError("no nvcc")},
        "damage": {"damage": "byte changed"},
    }[outcome]
    layer = _Layer(reject="refused (test)" if outcome == "precondition" else None)
    with _process(**kwargs):
        if outcome == "damage":
            with pytest.raises(adm.FastMoeIntegrityError):
                _load([layer])
        else:
            assert (_load([layer])[0] is not None) == (outcome == "fast")
    assert len(_Timer.made) == 1
    assert _Timer.made[0].started and _Timer.made[0].cancelled


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
