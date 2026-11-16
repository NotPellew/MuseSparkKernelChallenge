"""Stand-ins for tests/v2e_dryrun_local.py: the v26 extension probe (box/v2e_probe.py) run inside the judge image on this
PC's GPU (sm_120) on the real v2e tree. NEVER on the box: the probe loads this module only through --config, which the
launcher never passes. What this GPU cannot do, and only that, is replaced:
  - FakeExt: the WGS launch ABI (build._FUNCTIONS' wgs_moe_forward) with an exact, cheap stand-in arithmetic, capture
    safe (no host read): for every local route (t, k) of expert e, y = bf16(x_t * 2^-(e % 4)); out_t = bf16(sum_k tw_tk *
    y_tk * rsqrt(mean(y_tk^2) + 1e-8)) in FP32, slot order (+0 without local routes); ybuf holds the launch's entries in
    the kernel's order (local ones by expert, stable in entry order; the non-local ones after them) as FP32;
  - the hook's device gate (_fast_moe_may_run), check_layer's device facts (SM90, fewer than WGS_SLOTS SMs), and
    admission's FP64 self-test and mixed check (stand-in summaries; the patch's own regroup check runs, on FakeExt);
  - route_R: x @ W^T, sigmoid, + bias, top-8, renormalised (the dry run's routers are synthetic either way).
"""
H, TOP_K, NL, CHUNK = 4096, 8, 32, 384
LOCAL_CONFIG = {"BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8, "num_warps": 4, "num_stages": 2}   # v2f's tests/decode_gemm_gpu.py
EPS = 1e-8


class FakeExt:
    def __init__(self, name):
        self.__name__ = name

    def wgs_moe_forward(self, weights, scratch, x, ids, tw, out, lo, nloc, grid):
        import torch

        n = x.shape[0]
        loc = ids.long() - lo
        ok = (loc >= 0) & (loc < nloc)
        scale = torch.where(ok, torch.pow(2.0, -(loc.clamp(min=0) % 4).float()), torch.zeros_like(tw))
        y = (x.float()[:, None, :] * scale[:, :, None]).to(torch.bfloat16).float()          # [n, 8, H]
        yn = y * torch.rsqrt((y * y).sum(-1, keepdim=True) / H + EPS)
        acc = torch.zeros((n, H), dtype=torch.float32, device=x.device)
        for k in range(TOP_K):
            acc += torch.where(ok[:, k:k + 1], tw[:, k:k + 1] * yn[:, k], torch.zeros_like(acc))
        out.copy_(acc.to(torch.bfloat16))
        entry = torch.arange(n * TOP_K, device=x.device)
        key = torch.where(ok.view(-1), loc.view(-1) * (n * TOP_K) + entry, NL * n * TOP_K + entry)
        emax = CHUNK * TOP_K
        scratch[1][emax: emax + n * TOP_K * H].view(-1, H).copy_(y.view(-1, H)[key.argsort()])


def install(cfg):
    import importlib.util

    if importlib.util.find_spec("sglang.srt.layers.moe.muse_spark_wgs") is None:
        return   # the stock tree: only route_R's stand-in applies
    import sglang.srt.layers.moe.muse_spark_wgs.admission as adm
    import sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe as nv

    nv._fast_moe_may_run = lambda: True
    adm.build.load_kernel = lambda defines, deadline: FakeExt(adm.build.extension_name(tuple(defines), adm.build.cuda_source(), "90a"))
    adm.selftest.run_selftest = lambda fast, layer, check_time: "norm:standin empty:0 t1024:standin t32:standin"
    adm.selftest.check_mixed = lambda fast, layer, check_time: "mixed:standin"
    adm.check_layer = lambda layer, *, group_size: (adm._check_shapes(layer, group_size=group_size) or adm._check_ep(layer)
                                                    or adm._check_norm(layer) or adm._check_serving_mode())
    # v29 (v2f): this GPU cannot hold the H200 GEMM tiles (the v2f packet's tests use the same LOCAL_CONFIG); the
    # decode-once statistic runs for real but its value means nothing against FakeExt (v2f's tests/replay_alloc_gpu.py)
    try:
        import sglang.srt.layers.moe.muse_spark_wgs.gemm as gemm
    except ImportError:
        return
    gemm.GATE_UP_CONFIG = dict(LOCAL_CONFIG)
    gemm.DOWN_CONFIG = dict(LOCAL_CONFIG)
    real_once = adm.selftest.decode_once_statistic

    def decode_once_statistic(fast, layer):
        real_once(fast, layer)
        return 0.0

    adm.selftest.decode_once_statistic = decode_once_statistic


def route_R(T, L, S):
    import torch

    w = S.load(f"L{L}.gate.weight").cuda()
    b = S.load(f"L{L}.gate.e_score_correction_bias").cuda()
    g = torch.Generator().manual_seed(5000 + T + L)
    xr = torch.randn((T, 8192), generator=g).cuda()
    s = torch.sigmoid(xr @ w.t())
    ids = (s + b).topk(TOP_K, dim=1).indices
    tw = torch.gather(s, 1, ids)
    tw = tw / tw.sum(1, keepdim=True)
    return ids.to(torch.int32).cpu().contiguous(), tw.float().cpu().contiguous(), False
