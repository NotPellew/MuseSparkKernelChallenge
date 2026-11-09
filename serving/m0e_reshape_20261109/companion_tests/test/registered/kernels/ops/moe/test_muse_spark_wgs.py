"""GPU tests of the Muse Spark WGS NVFP4 routed-expert kernel (SM90 only) against the FP64 reference with stock's
rounding points. DRAFT: written for the companion PR, never run (no SM90 GPU was available when it was written).

Builds the main and small extensions once (about 65 s each, cold), packs one synthetic 32-expert layer and checks:
- block statistics within the load-time bounds at widths that cover every chunk shape the runner produces;
- exact zeros for tokens without a local route;
- bit-repeatable outputs across CUDA-graph replays, including the chunked tails (the scratch is reused);
- a negative control: one corrupted bank byte must move the statistics beyond the bounds.
"""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=300, stage="base-b", runner_config="1-gpu-large")

SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
pytestmark = pytest.mark.skipif(not SM90, reason="the WGS kernel is sm_90a only")

WIDTHS = [1, 3, 4, 8, 16, 31, 32, 33, 64, 127, 128, 129, 256, 383, 384, 385, 768, 1024]


class _Norm(torch.nn.Module):
    eps = 1e-8

    def __init__(self, w):
        super().__init__()
        self.w = w

    def _get_effective_weight(self):
        return self.w


class _Layer(torch.nn.Module):
    """One synthetic NVFP4 experts layer of EP rank 2 of 8 (experts 64..95 of 256), scales SC6-exact."""

    def __init__(self, gen):
        super().__init__()
        dev = "cuda"
        n = 32
        r = lambda *shape, lo=0, hi=256: torch.randint(lo, hi, shape, generator=gen, dtype=torch.uint8).to(dev)  # noqa: E731
        self.gate_up_proj = torch.nn.Parameter(r(n, 8192, 2048), requires_grad=False)
        self.gate_up_proj_weight_scale = torch.nn.Parameter(r(n, 8192, 256, lo=0x40, hi=0x48).view(torch.float8_e4m3fn), requires_grad=False)
        self.down_proj = torch.nn.Parameter(r(n, 4096, 2048), requires_grad=False)
        self.down_proj_weight_scale = torch.nn.Parameter(r(n, 4096, 256, lo=0x40, hi=0x48).view(torch.float8_e4m3fn), requires_grad=False)
        self.gate_up_proj_weight_scale_2 = torch.full((n, 2), 2.0**-9, device=dev)
        self.down_proj_weight_scale_2 = torch.full((n,), 2.0**-9, device=dev)
        self.local_expert_offset, self.global_num_experts = 64, 256
        eff = torch.full((4096,), 0.8125, dtype=torch.bfloat16, device=dev)
        self._modules["post_expert_norm"] = _Norm(eff)


@pytest.fixture(scope="module")
def fast_and_layer():
    import time

    from sglang.srt.layers.moe.muse_spark_wgs import admission as adm
    from sglang.srt.layers.moe.muse_spark_wgs import build, packing, runner

    gen = torch.Generator().manual_seed(17)
    layer = _Layer(gen)
    defines = build.kernel_defines(prmt=True, sc6=True)
    exts = tuple(build.load_kernel(d, deadline=time.monotonic() + build.BUILD_TIMEOUT_S) for d in defines)
    banks = packing.build_banks(layer, sc6=True)
    assert packing.verify_banks(layer, banks=banks, sc6=True) is None
    norm = layer._modules["post_expert_norm"]
    fast = runner.FastMoe(weights=adm._weight_slots(layer, banks=banks, norm_w=adm._kernel_norm_weight(norm)),
                          local_start=64, defines=defines, exts=exts, post_expert_norm=norm, device=torch.device("cuda"))
    return fast, layer, banks


def _reference(fast, layer, x, ids, tw):
    from sglang.srt.layers.moe.muse_spark_wgs import selftest as st

    return st._reference(layer=layer, x=x, ids=ids, tw=tw, gs13=fast.w13_global_scale, gs2=fast.w2_global_scale,
                         eff=1.0 + fast.norm_weight.double(), lo=64, check_time=lambda s: None)


@pytest.mark.parametrize("t", WIDTHS)
def test_kernel_matches_the_reference(fast_and_layer, t):
    from sglang.srt.layers.moe.muse_spark_wgs import runner
    from sglang.srt.layers.moe.muse_spark_wgs import selftest as st

    fast, layer, _ = fast_and_layer
    x, ids, tw, n_local = st.mixed_batch(max(t, 32), 256, 64, 1000 + t, "cuda")
    x, ids, tw, n_local = x[:t], ids[:t], tw[:t], n_local[:t]
    out = runner.run(fast, x=x, ids=ids, tw=tw)
    ref = _reference(fast, layer, x, ids, tw)
    assert bool((out[n_local == 0].float() == 0).all())
    if bool((n_local > 0).any()):
        assert st.mixed_statistic(out=out, ref=ref, ids=ids, tw=tw, lo=64, n_local=n_local) < st.MIXED_BOUND


@pytest.mark.parametrize("t", [8, 32, 128, 256, 385, 1024])
def test_graph_replays_are_bit_repeatable(fast_and_layer, t):
    from sglang.srt.layers.moe.muse_spark_wgs import runner
    from sglang.srt.layers.moe.muse_spark_wgs import selftest as st

    fast, _, _ = fast_and_layer
    x, ids, tw, _ = st.mixed_batch(t, 256, 64, 7 + t, "cuda")
    first = runner.run(fast, x=x, ids=ids, tw=tw)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = runner.run(fast, x=x, ids=ids, tw=tw)
    for _ in range(200):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, first)


def test_negative_control_corrupted_bank(fast_and_layer):
    from sglang.srt.layers.moe.muse_spark_wgs import runner
    from sglang.srt.layers.moe.muse_spark_wgs import selftest as st

    fast, layer, banks = fast_and_layer
    x, ids, tw = st._isolation(1024, 256, 64, 8024, "cuda")
    ref = _reference(fast, layer, x, ids, tw)
    wa = banks[0]
    keep = wa[: 1 << 16].clone()
    try:
        wa[: 1 << 16] ^= 0x11  # first stages of expert 0's first gate/up unit (codes and scales)
        out = runner.run(fast, x=x, ids=ids, tw=tw)
        try:
            bias, excess = st.block_stats(out, ref, blocks=32)
        except st.AdmissionRejected:  # nonfinite output: rejected, which is what the control wants
            return
        assert float(excess[0]) >= st.MAIN_BLOCK_BOUNDS[1] or float(bias[0].abs()) >= st.MAIN_BLOCK_BOUNDS[0]
    finally:
        wa[: 1 << 16] = keep
