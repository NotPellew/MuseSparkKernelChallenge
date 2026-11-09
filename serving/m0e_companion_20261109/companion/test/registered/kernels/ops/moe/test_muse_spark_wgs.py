"""GPU tests of the Muse Spark WGS NVFP4 routed-expert kernel (SM90 only).

Each block-scale format the loader can pick (LUT, PRMT, SC6) gets its own build and one synthetic
32-expert layer of EP rank 2 of 8 (experts 64..95 of 256). The kernel is checked against the FP64
reference with stock's rounding points:
- widths covering every chunk shape of the one build (1..1024 tokens, tails after full chunks),
  with exact zeros for tokens without a local route;
- decode widths (1..8 tokens) where every token has 1, 3 or 8 live local routes;
- CUDA-graph replays equal to eager at every checked replay, also with new inputs written into the
  static buffers between replays (every launch reuses one scratch set);
- a negative control: corrupted bank bytes must move a clean block beyond the load-time bounds;
- after all launches, the banks and the checkpoint tensors are unchanged.

This is a regression test. It is not the 2,000-replay qualification soak.
"""

import sys
import time

import pytest
import torch

from sglang.srt.layers.moe.muse_spark_wgs import admission, build, packing, runner
from sglang.srt.layers.moe.muse_spark_wgs import selftest as st
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=360, stage="base-b-kernel-unit", runner_config="1-gpu-large")

SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
pytestmark = pytest.mark.skipif(not SM90, reason="the WGS kernel is sm_90a only")

N_GLOBAL, LO = 256, 64
FORMATS = {
    "lut": {"prmt": False, "sc6": False},
    "prmt": {"prmt": True, "sc6": False},
    "sc6": {"prmt": True, "sc6": True},
}
WIDTHS = [1, 3, 4, 8, 16, 31, 32, 33, 64, 127, 128, 129, 256, 383, 384, 385, 768, 1024]
REPLAYS = 200


def _scales(gen, shape, fmt):
    """e4m3 block-scale bytes. SC6: 0x40..0x47. PRMT adds normal bytes below 0x40 (0x38..0x3F).
    LUT adds subnormal bytes (0x05), which only the LUT decode handles exactly."""
    lo = 0x40 if fmt == "sc6" else 0x38
    b = torch.randint(lo, 0x48, shape, generator=gen, dtype=torch.uint8, device="cuda")
    if fmt == "lut":
        b.view(-1)[::97] = 0x05
    return b.view(torch.float8_e4m3fn)


class _Norm(torch.nn.Module):
    eps = 1e-8

    def __init__(self, w):
        super().__init__()
        self.w = w

    def _get_effective_weight(self):
        return self.w


class _Layer(torch.nn.Module):
    """One synthetic NVFP4 experts layer of EP rank 2 of 8 (experts 64..95 of 256)."""

    def __init__(self, gen, fmt):
        super().__init__()
        n, dev = runner.LOCAL_EXPERTS, "cuda"

        def codes(*shape):
            return torch.randint(
                0, 256, shape, generator=gen, dtype=torch.uint8, device=dev
            )

        def param(t):
            return torch.nn.Parameter(t, requires_grad=False)

        self.gate_up_proj = param(codes(n, 8192, 2048))
        self.gate_up_proj_weight_scale = param(_scales(gen, (n, 8192, 256), fmt))
        self.down_proj = param(codes(n, 4096, 2048))
        self.down_proj_weight_scale = param(_scales(gen, (n, 4096, 256), fmt))
        self.gate_up_proj_weight_scale_2 = torch.full((n, 2), 2.0**-9, device=dev)
        self.down_proj_weight_scale_2 = torch.full((n,), 2.0**-9, device=dev)
        self.local_expert_offset, self.global_num_experts = LO, N_GLOBAL
        eff = torch.full((runner.HIDDEN,), 0.8125, dtype=torch.bfloat16, device=dev)
        self._modules["post_expert_norm"] = _Norm(eff)


@pytest.fixture(scope="module", params=sorted(FORMATS))
def fast_and_layer(request):
    fmt = request.param
    gen = torch.Generator(device="cuda").manual_seed(17)
    layer = _Layer(gen, fmt)
    s13, s2 = layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale
    prmt = packing.scales_prmt_exact(s13, s2)
    sc6 = prmt and packing.scales_sc6_exact(s13, s2)
    # The loader picks this format's build from the same predicates.
    assert {"prmt": prmt, "sc6": sc6} == FORMATS[fmt]
    defines = build.kernel_defines(prmt=prmt, sc6=sc6)
    deadline = time.monotonic() + build.BUILD_TIMEOUT_S
    ext = build.load_kernel(defines, deadline=deadline)
    banks = packing.build_banks(layer, sc6=sc6)
    assert packing.verify_banks(layer, banks=banks, sc6=sc6) is None
    norm = layer._modules["post_expert_norm"]
    norm_w = admission._kernel_norm_weight(norm)
    fast = runner.FastMoe(
        weights=admission._weight_slots(layer, banks=banks, norm_w=norm_w),
        local_start=LO,
        defines=defines,
        ext=ext,
        post_expert_norm=norm,
        device=layer.gate_up_proj.device,
    )
    yield fast, layer, banks
    torch.cuda.synchronize()
    # No launch above may have written to the banks or to the checkpoint tensors.
    assert packing.verify_banks(layer, banks=banks, sc6=sc6) is None
    del fast, banks, layer
    torch.cuda.empty_cache()


def _forward(fast, layer, x, ids, tw):
    return fast.forward(
        hidden_states=x,
        topk_ids=ids,
        topk_weights=tw,
        post_expert_norm=layer._modules["post_expert_norm"],
    )


def _reference(fast, layer, x, ids, tw):
    return st._reference(
        layer=layer,
        x=x,
        ids=ids,
        tw=tw,
        gs13=fast.w13_global_scale,
        gs2=fast.w2_global_scale,
        eff=1.0 + fast.norm_weight.double(),
        lo=LO,
        check_time=lambda step: None,
    )


def _decode_batch(t, k, seed):
    """t tokens, each with exactly k live local routes (distinct experts, rotating slots) and 8 - k
    routes outside the rank."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((t, runner.HIDDEN), generator=gen, device="cuda")
    ids = torch.empty((t, runner.TOP_K), dtype=torch.int32)
    outside = N_GLOBAL - runner.LOCAL_EXPERTS
    for i in range(t):
        for s in range(runner.TOP_K):
            if s < k:
                e = LO + (5 * i + 11 * s) % runner.LOCAL_EXPERTS
            else:
                e = (LO + runner.LOCAL_EXPERTS + (3 * i + 29 * s) % outside) % N_GLOBAL
            ids[i, (s + i) % runner.TOP_K] = e
    w = torch.rand((t, runner.TOP_K), generator=gen, device="cuda") + 0.1
    return x.to(torch.bfloat16), ids.cuda(), (w / w.sum(-1, keepdim=True)).float()


def _batch(t, seed):
    """Decode widths: three live local routes per token. Wider: mixed_batch's 0..3 local routes."""
    if t < 32:
        return _decode_batch(t, 3, seed)
    x, ids, tw, _ = st.mixed_batch(t, N_GLOBAL, LO, seed, "cuda")
    return x, ids, tw


@pytest.mark.parametrize("t", WIDTHS)
def test_kernel_matches_the_reference(fast_and_layer, t):
    fast, layer, _ = fast_and_layer
    x, ids, tw, n_local = st.mixed_batch(max(t, 32), N_GLOBAL, LO, 1000 + t, "cuda")
    x, ids, tw, n_local = x[:t], ids[:t], tw[:t], n_local[:t]
    out = _forward(fast, layer, x, ids, tw)
    ref = _reference(fast, layer, x, ids, tw)
    # Exact zeros without a local route (at T=1 the one token has none).
    assert bool((out[n_local == 0].float() == 0).all())
    if bool((n_local > 0).any()):
        stat = st.mixed_statistic(
            out=out, ref=ref, ids=ids, tw=tw, lo=LO, n_local=n_local
        )
        assert stat < st.MIXED_BOUND


@pytest.mark.parametrize("k", [1, 3, 8])
@pytest.mark.parametrize("t", [1, 2, 3, 4, 8])
def test_decode_widths_with_live_local_routes(fast_and_layer, t, k):
    fast, layer, _ = fast_and_layer
    x, ids, tw = _decode_batch(t, k, 300 + 10 * t + k)
    local = (ids >= LO) & (ids < LO + runner.LOCAL_EXPERTS)
    n_local = local.sum(1)
    assert bool((n_local == k).all())
    out = _forward(fast, layer, x, ids, tw)
    ref = _reference(fast, layer, x, ids, tw)
    assert bool((out.float().abs().amax(1) > 0).all())  # every token got expert output
    stat = st.mixed_statistic(out=out, ref=ref, ids=ids, tw=tw, lo=LO, n_local=n_local)
    assert stat < st.MIXED_BOUND


@pytest.mark.parametrize("t", [1, 8, 32, 128, 256, 385, 1024])
def test_graph_replays_equal_eager_at_every_checked_replay(fast_and_layer, t):
    fast, layer, _ = fast_and_layer
    x, ids, tw = _batch(t, 7 + t)
    first = _forward(fast, layer, x, ids, tw)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _forward(fast, layer, x, ids, tw)
    for i in range(REPLAYS):
        graph.replay()
        if i % 25 == 0 or i == REPLAYS - 1:
            torch.cuda.synchronize()
            assert torch.equal(out, first), f"replay {i}"
    # Eager launches after the replays still agree (the scratch is left ready).
    assert torch.equal(_forward(fast, layer, x, ids, tw), first)


@pytest.mark.parametrize("t", [1, 4, 8, 32, 128, 385])
def test_graph_replays_with_new_inputs_equal_eager(fast_and_layer, t):
    fast, layer, _ = fast_and_layer
    static = tuple(v.clone() for v in _batch(t, 50 + t))
    _forward(fast, layer, *static)  # warm-up before capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _forward(fast, layer, *static)
    for step in range(20):
        new = _batch(t, 1000 * (step + 1) + t)
        for dst, src in zip(static, new):
            dst.copy_(src)
        graph.replay()
        want = _forward(fast, layer, *new)  # eager, same values in other buffers
        torch.cuda.synchronize()
        assert torch.equal(out, want), f"step {step}"


def test_negative_control_corrupted_bank(fast_and_layer):
    fast, layer, banks = fast_and_layer
    x, ids, tw = st._isolation(1024, N_GLOBAL, LO, 8024, "cuda")
    ref = _reference(fast, layer, x, ids, tw)
    bias, excess = st.block_stats(runner.run(fast, x=x, ids=ids, tw=tw), ref, blocks=32)
    # The control flips a clean block: without corruption block 0 is within the bounds.
    assert float(bias[0].abs()) < st.MAIN_BLOCK_BOUNDS[0]
    assert float(excess[0]) < st.MAIN_BLOCK_BOUNDS[1]
    wa = banks[0]
    keep = wa[: 1 << 16].clone()
    try:
        # The first stages of expert 0's first gate/up unit (codes and scales).
        wa[: 1 << 16] ^= 0x11
        out = runner.run(fast, x=x, ids=ids, tw=tw)
        try:
            bias, excess = st.block_stats(out, ref, blocks=32)
        except st.AdmissionRejected:  # nonfinite output: rejected, as the control wants
            return
        assert (
            float(excess[0]) >= st.MAIN_BLOCK_BOUNDS[1]
            or float(bias[0].abs()) >= st.MAIN_BLOCK_BOUNDS[0]
        )
    finally:
        wa[: 1 << 16] = keep


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
