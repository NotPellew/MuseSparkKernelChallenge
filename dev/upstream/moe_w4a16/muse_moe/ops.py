"""MuseMoE: the routed-experts layer step (K1 -> K2 -> K3) on one EP rank, behind one entry point.

    from muse_moe import MoeWeights, MuseMoE
    w = MoeWeights.from_nvfp4(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w, local_start=0)   # repack once, at load time
    moe = MuseMoE(w, fallback=sglang_path)            # builds csrc/ (load_inline) once; owns a counter workspace
    out = moe(hidden_states, topk_ids, topk_weights)  # bf16 [bs, 4096]; CUDA-graph capturable

What it replaces in SGLang (see README section 9): moe_align_block_size, the two moe_wna16_marlin_gemm calls, silu_and_mul and
fused_post_expert_norm_weighted_sum of MuseSpark1xFp4Experts._forward_marlin, i.e. everything after the pre-expert norm up to the
(not included) expert all-reduce.

Deviations from the board file (problems/moe_w4a16/cand_r18_fb.py), both recommended by the pre-submit reviews:
  L1  an aborted chain (an exception between K1 and K3) synchronises and zeroes the release counters before re-raising
      (board: `_validate_table`'s except branch left them dirty). See `MuseMoE._chain` and `Workspace.reset`.
  L2  the release counters live in a `Workspace`, not in the module state: one Workspace per stream (all layers that run on the same
      stream share it; chains running concurrently on different streams need different ones). Board: one buffer per state.
"""
from __future__ import annotations

import torch

from . import build, dispatch
from . import repack as rp

HD = rp.HD
N_LOCAL_MAX = 32          # the kernels' routing assumes at most 32 local experts (one warp lane per expert)
TOP_K = 8


class MoeWeights:
    """The repacked weights of one layer's local experts (lossless NVFP4 re-layout, see repack.py) + the post-expert norm weight."""

    def __init__(self, bank: dict, post_norm_w: torch.Tensor, local_start: int, local_count: int):
        self.bank = bank
        self.w13_q, self.w13_s, self.w13_gs = bank["w13_q"], bank["w13_s"], bank["w13_gs"]
        self.w2_q, self.w2_s, self.w2_gs = bank["w2_q"], bank["w2_s"], bank["w2_gs"]
        self.w13_nrb, self.w2_nrb = bank["w13_nrb"], bank["w2_nrb"]
        self.sf_fast = bank["sf_fast"]
        # BF16 as given (BF16 weights stay BF16); K3 forms 1 + w in FP32
        self.norm_w = post_norm_w.to(torch.bfloat16).contiguous()
        self.device = self.norm_w.device
        self.zrow = torch.zeros(HD, dtype=torch.bfloat16, device=self.device)
        self.local_start, self.local_count = int(local_start), int(local_count)

    @classmethod
    def from_nvfp4(cls, w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w, local_start: int = 0):
        """Tensors of the LOCAL experts only (leading dim = local count <= 32), checkpoint layout: w13 uint8 [E, 2I, H/2] (gate rows
        then up rows), w13_sf e4m3 [E, 2I, H/16], w13_gs fp32 [E], w2 uint8 [E, H, I/2], w2_sf e4m3 [E, H, I/16], w2_gs fp32 [E],
        post_norm_w bf16 [H]. local_start = global id of the first local expert (ids outside [start, start + E) are skipped)."""
        e = w13.shape[0]
        if not 0 < e <= N_LOCAL_MAX:
            raise ValueError(f"1..{N_LOCAL_MAX} local experts supported, got {e}")
        if w13.shape[1:] != (2 * HD, HD // 2) or w2.shape[1:] != (HD, HD // 2):
            raise ValueError(f"only H = I = {HD} supported, got w13 {tuple(w13.shape)}, w2 {tuple(w2.shape)}")
        bank = rp.repack_bank(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs)
        return cls(bank, post_norm_w, local_start, e)


class Workspace:
    """The 32 per-expert release counters of the DFL chain (int32, zero between calls: K3 zeroes them).
    DEVIATION FROM THE BOARD FILE (review L2): the board kept one counter buffer in its module state. Here one Workspace serves ONE stream of
    calls - create one per stream, share it between the layers of that stream: two chains in flight on the same Workspace mix their counters."""

    def __init__(self, device):
        self.rdy = torch.zeros(32, dtype=torch.int32, device=device)

    def reset(self):
        """Zero the counters after an aborted chain (review L1). Synchronises: never call it while capturing a graph."""
        torch.cuda.synchronize(self.rdy.device)
        self.rdy.zero_()


class _Device:
    """Per-device, per-extension state: SM count, shared-memory limit, variant indices, occupancy cache."""
    _cache = {}

    @classmethod
    def get(cls, ext, device):
        key = (id(ext), torch.device(device).index)
        if key not in cls._cache:
            cls._cache[key] = cls(ext, device)
        return cls._cache[key]

    def __init__(self, ext, device):
        self.ext = ext
        props = torch.cuda.get_device_properties(device)
        self.nsm = props.multi_processor_count
        self.smem_max = int(getattr(props, "shared_memory_per_block_optin", 227 * 1024))
        self.names = list(ext.variant_names())
        self.index = {n: i for i, n in enumerate(self.names)}
        self.info = {}
        with torch.cuda.device(device):
            for i, n in enumerate(self.names):
                f = ext.variant_info(i)
                self.info[n] = dict(zip(("ks", "rb", "nt8", "dss", "gated", "minb", "sfgen", "adapt", "xr", "pw", "dfl",
                                         "regs", "local_bytes", "max_threads"), f))
                sm = ext.variant_smem(i, dispatch.BS_CHUNK)
                if sm > 48 * 1024:   # opt in to the shared memory the largest chunk needs (capped at the device limit)
                    ext.set_max_smem(i, min(sm, self.smem_max))
        self._occ = {}

    def smem_ok(self, name, bs):
        return self.ext.variant_smem(self.index[name], bs) <= self.smem_max

    def grid(self, name, bs, ctas_per_sm):
        """NSM x min(requested, occupancy). Host query, cached per (variant, bs); MuseMoE.warm() fills the cache for every bs."""
        k = (name, bs)
        if k not in self._occ:
            self._occ[k] = max(1, self.ext.max_blocks_per_sm(self.index[name], bs))
        return self.nsm * max(1, min(ctas_per_sm, self._occ[k]))


class MuseMoE:
    def __init__(self, weights: MoeWeights, *, fallback=None, workspace: Workspace | None = None, dataflow: bool = True):
        """fallback: callable (hidden_states, topk_ids, topk_weights) -> bf16 [bs, H]; runs for everything the kernels do not cover
        (see `supports`) and when the extension did not build. Inside SGLang this is simply the existing Marlin path.
        dataflow=False: kill switch for the DFL dataflow. The same kernel binaries run with the run-time flag off: K1 releases nothing,
        K2 executes griddepcontrol.wait (plain PDL), K3 does not touch the counters. Not the board's DF-off table (those entries used
        other, earlier-tuned kernels, dropped here); its speed is unmeasured on the H200."""
        self.w = weights
        self.fallback = fallback
        self.dataflow = dataflow
        self.ws = workspace if workspace is not None else Workspace(weights.device)
        self.ext = build.extension()
        self.dev = _Device.get(self.ext, weights.device) if self.ext is not None else None
        if self.dev is not None:
            self.warm()

    # ------------------------------------------------------------------------------------------------ planning
    def warm(self):
        """Pre-compute every host-side query kernel_fn needs for bs 1..1024, so a CUDA-graph capture issues none."""
        used = set()
        for bs in range(1, dispatch.BS_CHUNK + 1):
            e = self.plan(bs)
            for name, c in ((e.k1, e.ctas1), (e.k2, e.ctas2)):
                self.dev.grid(name, bs, c)
                used.add(name)
        return sorted(used)

    def plan(self, bs: int) -> dispatch.Entry:
        e = dispatch.choose(bs, smem_ok=self.dev.smem_ok, scales_fast=self.w.sf_fast)
        return e if self.dataflow or not e.dfl else dispatch.Entry(e.k1, e.k2, e.ctas1, e.ctas2, 0)

    def supports(self, hidden_states, topk_ids, topk_weights) -> bool:
        w = self.w
        return (self.ext is not None and hidden_states.dim() == 2 and hidden_states.shape[-1] == HD
                and hidden_states.dtype == torch.bfloat16 and hidden_states.device == w.device
                and topk_ids.shape == (hidden_states.shape[0], TOP_K) and topk_weights.shape == topk_ids.shape
                and 0 < w.local_count <= N_LOCAL_MAX)

    # ------------------------------------------------------------------------------------------------ the entry point
    def __call__(self, hidden_states, topk_ids, topk_weights):
        """hidden_states bf16 [bs, 4096]; topk_ids int [bs, 8] GLOBAL expert ids; topk_weights fp32 [bs, 8] (summing to 1 per
        token). Returns bf16 [bs, 4096]: sum over the token's local experts of weight * rmsnorm((1 + w) * expert_out); tokens
        without a local expert get zeros. Graph-capturable: shape-only branching, no host sync, allocations by shape."""
        if not self.supports(hidden_states, topk_ids, topk_weights):
            if self.fallback is None:
                raise ValueError("MuseMoE: unsupported input (need bf16 [bs, 4096], ids/weights [bs, 8], <= 32 local experts) and no fallback")
            return self.fallback(hidden_states, topk_ids, topk_weights)
        bs = hidden_states.shape[0]
        if bs == 0:
            return torch.empty((0, HD), dtype=torch.bfloat16, device=hidden_states.device)
        x = hidden_states.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        topw = topk_weights.to(torch.float32).contiguous()
        if bs <= dispatch.BS_CHUNK:
            return self._chain(x, ids, topw)
        outs = []   # larger batches: independent chunks, each with its own table entry (same as the board file)
        for i in range(0, bs, dispatch.BS_CHUNK):
            j = min(bs, i + dispatch.BS_CHUNK)
            outs.append(self._chain(x[i:j], ids[i:j], topw[i:j]))
        return torch.cat(outs, 0)

    # ------------------------------------------------------------------------------------------------ one chunk: K1, K2, K3
    def _launch_k1(self, e, x, ids, inter):
        w, dev = self.w, self.dev
        bs = x.shape[0]
        self.ext.k1(dev.index[e.k1], dev.grid(e.k1, bs, e.ctas1), ids, w.w13_q, w.w13_s, w.w13_gs, x, inter, w.zrow,
                    w.local_start, w.local_count, w.w13_nrb, self.ws.rdy, 1 if e.dfl else 0, e.dfl)

    def _launch_k2(self, e, ids, inter, y):
        w, dev = self.w, self.dev
        bs = ids.shape[0]
        v1 = dev.info[e.k1]
        k1nrbg = w.w13_nrb // ((8 // v1["ks"]) * v1["rb"])     # releases per (expert, K1 tile): its row-block groups
        self.ext.k2(dev.index[e.k2], dev.grid(e.k2, bs, e.ctas2), ids, w.w2_q, w.w2_s, w.w2_gs, inter, y, w.zrow,
                    w.local_start, w.local_count, w.w2_nrb, True, self.ws.rdy, 1 if e.dfl else 0, v1["nt8"], v1["adapt"], k1nrbg, 0)

    def _launch_k3(self, e, ids, topw, y, out):
        w = self.w
        self.ext.k3(ids, topw, y, w.norm_w, out, w.local_start, w.local_count, self.ws.rdy if e.dfl else None)

    def _chain(self, x, ids, topw):
        bs = x.shape[0]
        e = self.plan(bs)
        inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=x.device)
        y = torch.empty((bs * 8, HD), dtype=torch.float32, device=x.device)
        out = torch.empty((bs, HD), dtype=torch.bfloat16, device=x.device)
        try:
            self._launch_k1(e, x, ids, inter)
            self._launch_k2(e, ids, inter, y)
            self._launch_k3(e, ids, topw, y, out)
        except BaseException:
            # L1 (deviation from the board file): K1 may have released counters that K3 will now never reset. Zero them so the
            # next call cannot pass an acquire early. Not possible (and not needed: nothing ran) while a graph is being captured.
            if not torch.cuda.is_current_stream_capturing():
                self.ws.reset()
            raise
        return out
