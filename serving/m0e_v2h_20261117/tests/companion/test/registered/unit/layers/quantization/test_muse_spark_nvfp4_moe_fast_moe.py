"""Unit tests for the Muse Spark fast-MoE lifecycle in the NVFP4 quantization hook (CPU only).

At load, ``MuseSparkNvFp4FusedMoEMethod`` decides per experts layer between the WGS fast path and
stock Marlin, and refuses online weight updates on every rank while the fast path may run. These
tests drive the real hook, the real admission fault policy, the real experts forward branch and the
real weight-update guard. Only device work is stubbed: the extension build, the bank repack and its
verification, the kernel self-tests, the device query and the Marlin repack. The assertions check
layer state, outputs, update results and errors.
"""

import collections
import contextlib
import sys
import types
from unittest.mock import patch

import pytest
import torch

# Import modelopt_quant before anything that reaches flashinfer_trtllm (see
# test_modelopt_nvfp4_moe_scales.py for the circular-import reason).
# isort: off
from sglang.srt.layers.quantization import modelopt_quant
from sglang.srt.layers.muse_spark import muse_spark_nvfp4_moe as hook

# isort: on
from sglang.srt.layers.moe.muse_spark_wgs import admission as adm
from sglang.srt.layers.moe.muse_spark_wgs import runner
from sglang.srt.model_executor.model_runner_components import weight_updater
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_SWITCH = "SGLANG_ENABLE_MUSE_SPARK_FAST_MOE"
_NATIVES = [
    native for _, native in hook.MuseSparkNvFp4FusedMoEMethod._MARLIN_PARAM_ALIASES
]
_ALIASES = [
    alias for alias, _ in hook.MuseSparkNvFp4FusedMoEMethod._MARLIN_PARAM_ALIASES
]


@pytest.fixture(autouse=True)
def _fresh_admission_state():
    """The fault policy keeps process-wide state; every test starts and ends clean."""
    give_up, mixed = list(adm._GIVE_UP), dict(adm._MIXED)
    fast, stock = adm._LEDGER["fast"], collections.Counter(adm._LEDGER["stock"])
    adm._GIVE_UP.clear()
    adm._MIXED.clear()
    adm._LEDGER["fast"] = 0
    adm._LEDGER["stock"].clear()
    yield
    adm._GIVE_UP[:] = give_up
    adm._MIXED.clear()
    adm._MIXED.update(mixed)
    adm._LEDGER["fast"] = fast
    adm._LEDGER["stock"].clear()
    adm._LEDGER["stock"].update(stock)


@pytest.fixture
def sm90(monkeypatch):
    """Pretend to run on one SM90 device; every device call below is stubbed."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (9, 0))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)


class _Norm(torch.nn.Module):
    eps = 1e-8

    def _get_effective_weight(self):
        return torch.ones(runner.HIDDEN, dtype=torch.bfloat16)


class _Experts(torch.nn.Module):
    """The attributes the hook and admission read from ``MuseSpark1xFp4Experts``; the native
    parameters come from the real ``create_weights``."""

    num_marlin_layers = 0

    def __init__(self, method, *, reject=None):
        super().__init__()
        # Counted as MuseSpark1xFp4Experts.__init__ counts Marlin layers.
        type(self).num_marlin_layers += 1
        self.local_expert_offset = 64
        self.global_num_experts = 256
        # The model configuration the hook's online-update policy (_fast_moe_eligible) reads, as
        # MuseSpark1xFp4Experts sets it for Muse Spark at EP8; the tensors below stay small.
        self.num_local_experts, self.top_k = 32, 8
        self.hidden_size, self.intermediate_size_per_partition = 4096, 4096
        self.params_dtype = torch.bfloat16
        self.moe_runner_config = types.SimpleNamespace(is_gated=True)
        self.reject = reject  # the precondition result admission sees (None: admit)
        self.fast_moe = None  # as MuseSpark1xFp4Experts.__init__ sets it
        self._modules["post_expert_norm"] = _Norm()
        method.create_weights(
            layer=self,
            num_experts=4,
            hidden_size=64,
            intermediate_size_per_partition=64,
            params_dtype=torch.bfloat16,
        )
        for p in self.parameters():
            if p.dtype.is_floating_point and p.element_size() > 1:
                p.data.fill_(1.0)  # global and input scales
            else:
                p.data.view(torch.uint8).zero_()  # codes and FP8 block scales


class _Ext:
    """The compiled extension's entry point: every launch writes ones."""

    def __init__(self):
        self.launches = []

    def wgs_moe_forward(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
        self.launches.append(x.shape[0])
        out.fill_(1.0)


def _method():
    method = object.__new__(hook.MuseSparkNvFp4FusedMoEMethod)
    method.quant_config = types.SimpleNamespace(group_size=16)
    method._moe_runner_backend = types.SimpleNamespace(is_marlin=lambda: True)
    return method


@contextlib.contextmanager
def _device_work(ext=None):
    """Stub the device work of admission and of the stock Marlin repack.

    Yields a record: ``marlin`` lists the layers the stock repack ran on (it checks the aliases
    point at the checkpoint tensors, then rebinds them to fresh tensors, as Marlin does).
    """
    record = types.SimpleNamespace(marlin=[], restored=[])
    ext = ext or _Ext()

    def check_layer(layer, group_size):
        return layer.reject

    def build_banks(layer, sc6, on_expert=None):
        return torch.zeros(64, dtype=torch.uint8), torch.zeros(64, dtype=torch.uint8)

    def marlin(self, layer):
        for alias, native in hook.MuseSparkNvFp4FusedMoEMethod._MARLIN_PARAM_ALIASES:
            assert getattr(layer, alias) is layer._parameters[native]
            fresh = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
            setattr(layer, alias, fresh)
        record.marlin.append(layer)
        return "marlin"

    def restore(self, layer):
        record.restored.append(layer)

    base = modelopt_quant.ModelOptNvFp4FusedMoEMethod
    with contextlib.ExitStack() as stack:
        for obj, name, value in (
            (adm, "check_layer", check_layer),
            (adm.packing, "scales_prmt_exact", lambda *a: True),
            (adm.packing, "scales_sc6_exact", lambda *a: True),
            (adm.packing, "build_banks", build_banks),
            (adm.packing, "verify_banks", lambda *a, **k: None),
            (adm.build, "load_kernel", lambda defines, deadline: ext),
            (adm.selftest, "run_selftest", lambda *a, **k: "ok"),
            (adm.selftest, "check_mixed", lambda *a, **k: "mixed:ok"),
            (adm.threading, "Timer", _Timer),
            (base, "process_weights_after_loading", marlin),
            (base, "restore_weights_before_loading", restore),
            (runner, "shared_state", lambda dev: {"scratch": [], "grid": 132}),
        ):
            stack.enter_context(patch.object(obj, name, value))
        yield record


class _Timer:
    def __init__(self, *a, **k):
        self.daemon = False

    def start(self):
        pass

    def cancel(self):
        pass


def _update_result(model):
    """What an online update from tensors returns, and whether it wrote anything."""
    probe = model[0].down_proj_input_scale
    before = probe.detach().clone()
    updater = weight_updater.WeightUpdater(
        tp_rank=0,
        device="cpu",
        gpu_id=0,
        model_config=None,
        custom_weight_loaders={},
        get_model=lambda: model,
        update_model_fields=lambda *args, **kwargs: None,
        recapture_cuda_graph=lambda: None,
        get_model_runner=lambda: None,
    )
    with patch(
        "sglang.srt.model_executor.model_runner_components.weight_updater.get_model",
        return_value=types.SimpleNamespace(weight_cache_mode="off"),
    ):
        result = updater.update_weights_from_tensor(
            [("0.down_proj_input_scale", torch.zeros_like(before))],
            load_format="direct",
        )
    return result, torch.equal(probe, before)


@pytest.mark.parametrize(
    "switch, cuda, capability, want",
    [
        ("1", True, (9, 0), True),
        (None, True, (9, 0), True),  # on by default
        ("0", True, (9, 0), False),
        ("1", False, None, False),
        ("1", True, (8, 0), False),
        ("1", True, (10, 0), False),
    ],
    ids=["on", "default-on", "off", "no-cuda", "sm80", "sm100"],
)
def test_fast_path_may_run_only_with_the_switch_on_an_sm90_device(
    monkeypatch, switch, cuda, capability, want
):
    if switch is None:
        monkeypatch.delenv(_SWITCH, raising=False)
    else:
        monkeypatch.setenv(_SWITCH, switch)

    def capability_query(*a):
        assert cuda, "the device is queried only when CUDA is available"
        return capability

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability_query)
    assert hook._fast_moe_may_run() is want


def test_switch_off_keeps_stock_marlin_and_allows_online_updates(monkeypatch, sm90):
    monkeypatch.setenv(_SWITCH, "0")
    method = _method()
    layer = _Experts(method)
    model = torch.nn.Sequential(layer)
    with (
        _device_work() as record,
        patch.object(adm, "prepare_layer", side_effect=AssertionError("admission ran")),
        patch(
            "sglang.kernels.ops.gemm.bf16_fp32.hpc_bf16xfp32_gemm_enabled",
            return_value=False,
        ),
    ):
        assert method.process_weights_after_loading(layer) == "marlin"
        method.restore_weights_before_loading(layer)
        assert weight_updater._unsupported_derived_weight_cache_error(model) is None
    assert record.marlin == [layer] and record.restored == [layer]
    assert layer.fast_moe is None
    assert not hasattr(layer, "_derived_weight_cache_error")
    assert not any(n in layer._parameters or hasattr(layer, n) for n in _NATIVES)
    assert all(n in layer._parameters for n in _ALIASES)


def test_admitted_layer_takes_the_fast_path_and_frees_the_checkpoint_layout(
    monkeypatch, sm90
):
    monkeypatch.setenv(_SWITCH, "1")
    method = _method()
    layer = _Experts(method)
    natives = {n: layer._parameters[n] for n in _NATIVES}
    with _device_work() as record:
        assert method.process_weights_after_loading(layer) is None
    assert record.marlin == []
    assert isinstance(layer.fast_moe, runner.FastMoe)
    assert layer._derived_weight_cache_error == hook._FAST_MOE_UPDATE_ERROR
    # The six checkpoint-layout tensors are gone, and no Marlin alias was made.
    assert not any(n in layer._parameters for n in natives)
    assert not any(a in layer._parameters for a in _ALIASES)
    assert set(layer.state_dict()) == {
        "gate_up_proj_input_scale",
        "down_proj_input_scale",
    }
    # The layer owns the banks the kernel reads, as non-persistent buffers.
    bufs = dict(layer.named_buffers())
    assert bufs["_fast_moe_w13_bank"] is layer.fast_moe.weights[0]
    assert bufs["_fast_moe_w2_bank"] is layer.fast_moe.weights[2]
    assert adm._LEDGER["fast"] == 1


def test_rejected_layer_keeps_stock_marlin_and_still_refuses_updates(monkeypatch, sm90):
    monkeypatch.setenv(_SWITCH, "1")
    method = _method()
    layer = _Experts(method, reject="needs an SM90 device (test)")
    with _device_work() as record:
        assert method.process_weights_after_loading(layer) == "marlin"
        with pytest.raises(RuntimeError, match=_SWITCH):
            method.restore_weights_before_loading(layer)
    assert record.marlin == [layer] and record.restored == []
    assert layer.fast_moe is None
    assert not any(n in layer._parameters for n in _NATIVES)
    assert layer._derived_weight_cache_error == hook._FAST_MOE_UPDATE_ERROR
    assert adm._LEDGER["stock"] == {"precondition": 1}


def test_ranks_with_mixed_admissions_refuse_online_updates_alike(monkeypatch, sm90):
    """EP ranks admit different layers; every rank must still reject an update, and identically."""
    monkeypatch.setenv(_SWITCH, "1")
    no = "precondition refused (test)"
    ranks = {"all fast": (None, None), "mixed": (None, no), "all stock": (no, no)}
    results = {}
    for name, rejects in ranks.items():
        method = _method()
        layers = [_Experts(method, reject=r) for r in rejects]
        with _device_work():
            for layer in layers:
                method.process_weights_after_loading(layer)
            for layer in layers:
                with pytest.raises(RuntimeError) as err:
                    method.restore_weights_before_loading(layer)
                assert str(err.value) == hook._FAST_MOE_UPDATE_ERROR
        fast = [layer.fast_moe is not None for layer in layers]
        assert fast == [r is None for r in rejects]
        results[name] = _update_result(torch.nn.Sequential(*layers))
    want = ((False, hook._FAST_MOE_UPDATE_ERROR), True)  # refused, nothing written
    assert results == {name: want for name in ranks}


@pytest.mark.parametrize("error", ["unexpected", "integrity"])
def test_preparation_errors(monkeypatch, sm90, error):
    """An unexpected admission error keeps stock; detected damage stops model loading."""
    monkeypatch.setenv(_SWITCH, "1")
    method = _method()
    layer = _Experts(method)
    exc = (
        ValueError("boom") if error == "unexpected" else adm.FastMoeIntegrityError("x")
    )
    with _device_work() as record, patch.object(adm, "prepare_layer", side_effect=exc):
        if error == "unexpected":
            assert method.process_weights_after_loading(layer) == "marlin"
            assert record.marlin == [layer]
        else:
            with pytest.raises(adm.FastMoeIntegrityError):
                method.process_weights_after_loading(layer)
            assert record.marlin == []
            assert all(n in layer._parameters for n in _NATIVES)
    assert layer.fast_moe is None
    assert layer._derived_weight_cache_error == hook._FAST_MOE_UPDATE_ERROR


class _StockPath(Exception):
    pass


@pytest.mark.parametrize("admitted", [True, False])
def test_forward_takes_the_fast_path_only_for_an_admitted_layer(
    monkeypatch, sm90, admitted
):
    from sglang.srt.layers.muse_spark import muse_spark_fp4_moe

    monkeypatch.setenv(_SWITCH, "1")
    method = _method()
    layer = _Experts(method, reject=None if admitted else "refused (test)")
    ext = _Ext()
    with _device_work(ext):
        method.process_weights_after_loading(layer)
        stock = []

        def marlin_outputs(hidden_states, topk_scores, topk_ids):
            stock.append(hidden_states)
            raise _StockPath

        experts = types.SimpleNamespace(
            fast_moe=layer.fast_moe, _marlin_expert_outputs=marlin_outputs
        )
        # The dispatch's large-call check and stock tail are methods now: bind the real ones to the stand-in, with
        # the configuration they read (5 tokens stay below the large-call threshold)
        cls = muse_spark_fp4_moe.MuseSpark1xFp4Experts
        experts._fast_moe_eligible = layer._fast_moe_eligible
        experts.top_k, experts.global_num_experts = layer.top_k, layer.global_num_experts
        experts._takes_large_call_node = types.MethodType(cls._takes_large_call_node, experts)
        experts._marlin_finalized = types.MethodType(cls._marlin_finalized, experts)
        t = 5
        x = torch.randn(t, runner.HIDDEN).to(torch.bfloat16)
        ids = torch.arange(t * runner.TOP_K, dtype=torch.int32).view(t, runner.TOP_K)
        tw = torch.full((t, runner.TOP_K), 1.0 / runner.TOP_K)
        norm = layer._modules["post_expert_norm"]
        forward = muse_spark_fp4_moe.MuseSpark1xFp4Experts._forward_marlin
        with pytest.raises(ValueError):
            forward(experts, x, tw, ids, None)  # Marlin needs the post-expert norm
        if admitted:
            out = forward(experts, x, tw, ids, norm)
            assert out.shape == (t, runner.HIDDEN) and bool((out == 1.0).all())
            assert ext.launches == [t] and stock == []
        else:
            with pytest.raises(_StockPath):
                forward(experts, x, tw, ids, norm)
            assert stock == [x] and ext.launches == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
