# ==== PORT TAIL: SGLang integration (serving/rehearsal_2026-10-30/port_tail.py) ====
# Load time: prepare_layer(layer) runs INSTEAD of the Marlin repack in
# MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin. It returns None (the layer keeps the
# untouched stock Marlin path) whenever a precondition fails; the decision is final per layer, so
# a layer never mixes two weight layouts. Forward: FastMoe.forward replaces
# _marlin_expert_outputs + fused_post_expert_norm_weighted_sum (it folds the post-expert norm).

_LOCAL_EXPERTS = 32
_HIDDEN = 4096
_INTER = 4096
_TOP_K = 8
_POST_NORM_EPS = 1e-8
_SELFTEST_TOL = 1e-2  # rel L2 vs the FP32 reference; c1b sits at ~4e-4 on the board

# okc_run's w[] slots: 0/1/3/4 packed copies (no reader in these builds), 8/9 fat-unit copies (the
# TINY / MID builds are skinny-only and the WGS build has no fat queue), 10/11 the skinny ring's
# unit copies, 12/13 the WGS copies. Slots a layout does not read get a 16-byte placeholder.
_UNIT_SLOTS = (10, 11)
_WGS_SLOTS = (12, 13)
# wgs (default): every batch on the WGS build; one permuted copy = stock's 864 MiB per layer.
# split (opt-in): c1b's own dispatch (TINY / TINY2 / MID up to 16 tokens, WGS above); two copies,
# 2x stock, which does not fit next to the KV cache on the real model. full: all c1b copies (debug).
LAYOUTS = ("wgs", "split", "full")
DEFAULT_LAYOUT = "wgs"
# Arbitrary bound on the out-of-process extension build; the 4 split builds take ~90 s cold in the
# judge image (MEASURED 2026-10-29). Exists because torch's build lock has no dead-owner check.
_BUILD_TIMEOUT_S = 1200

_SHARED: dict = {}             # device index -> scratch, LUT and SM count, shared by every layer
_BUILD_ERROR: list = []        # first extension build failure; later layers fall back at once
_BUILT: set = set()            # layouts whose extensions built in the bounded child process
_FULL_TEST_PASSED: set = set()  # devices whose first layer passed the full self-test


def _shared(dev: torch.device) -> dict:
    """One scratch set per device. Safe because every MoE call runs on the model's one forward
    stream, and the kernels leave the counters zeroed for the next call."""
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if idx not in _SHARED:
        lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
               * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
        _SHARED[idx] = {
            "scratch": _make_scratch(dev),
            "lut": (lut | (lut << 16)).to(torch.int32).contiguous(),
            "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
        }
    return _SHARED[idx]


def _modules_for(layout: str, sfx: tuple) -> list:
    mods = [tuple(_main_defines(sfx)) + sfx]
    if layout != "wgs":
        mods += [tuple(d) + sfx for d in (TINY_DEFINES, TINY2_DEFINES, MID_DEFINES) if d]
    return mods


def _build_modules(layout: str, sfx: tuple) -> None:
    """Build in a child process under a deadline, then load in this one (a cache hit). A compiler hang
    or a stale torch build lock then costs _BUILD_TIMEOUT_S and a fallback, not a hung server."""
    if layout not in _BUILT:
        code = ("import importlib.util, sys\n"
                "spec = importlib.util.spec_from_file_location('msfm_build_child', sys.argv[1])\n"
                "m = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(m)\n"
                "for d in m._modules_for(sys.argv[2], tuple(sys.argv[3:])):\n"
                "    m._ext(d)\n")
        child = subprocess.Popen([sys.executable, "-c", code, __file__, layout, *sfx], stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            out, _ = child.communicate(timeout=_BUILD_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise RuntimeError(f"extension build exceeded {_BUILD_TIMEOUT_S}s (child killed)") from None
        if child.returncode != 0:
            tail = out.decode(errors="replace").strip().splitlines()[-3:]
            raise RuntimeError(f"extension build failed (rc {child.returncode}): {' | '.join(tail)}")
        _BUILT.add(layout)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_ext, _modules_for(layout, sfx)))


def _copy_gib(weights: list) -> float:
    return sum(t.numel() * t.element_size() for t in weights if t.numel() > 16) / 2**30


def _pick_ext(m: int, sfx: tuple, layout: str):
    if layout != "wgs":
        if TINY_DEFINES and m <= TINY_MAX_M:
            return _ext(tuple(TINY_DEFINES) + sfx)
        if TINY2_DEFINES and m <= TINY2_MAX_M:
            return _ext(tuple(TINY2_DEFINES) + sfx)
        if MID_DEFINES and m <= MID_MAX_M:
            return _ext(tuple(MID_DEFINES) + sfx)
    return _ext(tuple(_main_defines(sfx)) + sfx)


class FastMoe:
    """The prepared state of one MoE layer: c1b's weight copies plus the bound post-expert norm."""

    def __init__(self, *, weights: list, local_start: int, sfx: tuple, layout: str, post_expert_norm, device):
        self.weights = weights
        self.local_start = local_start
        self.sfx = sfx
        self.layout = layout
        self.device = device
        # not registered as a submodule: the norm already belongs to the experts module
        object.__setattr__(self, "post_expert_norm", post_expert_norm)

    def forward(self, *, hidden_states: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor,
                post_expert_norm) -> torch.Tensor:
        # Host-side metadata checks only (graph-safe). The stock weights are gone, so a mismatch
        # cannot fall back: fail loudly instead of computing something else.
        if post_expert_norm is not self.post_expert_norm:
            raise RuntimeError("fast MoE: post_expert_norm differs from the module bound at load")
        if hidden_states.dtype != torch.bfloat16 or hidden_states.shape[-1] != _HIDDEN:
            raise RuntimeError(f"fast MoE: want bf16 [T, {_HIDDEN}], got {hidden_states.dtype} {tuple(hidden_states.shape)}")
        if topk_ids.shape[-1] != _TOP_K or topk_weights.shape != topk_ids.shape:
            raise RuntimeError(f"fast MoE: want top-{_TOP_K} ids/weights, got {tuple(topk_ids.shape)} / {tuple(topk_weights.shape)}")
        return _run(self, hidden_states, topk_ids, topk_weights)


def _run(fast: FastMoe, x: torch.Tensor, ids: torch.Tensor, tw: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    m = x.shape[0]
    ids = ids.to(torch.int32).contiguous()
    if ids.data_ptr() & 15:  # the WGS routing loads topk_ids 16 B at a time
        ids = ids.clone()
    tw = tw.to(torch.float32).contiguous()
    out = torch.empty((m, _HIDDEN), dtype=torch.bfloat16, device=x.device)
    if m == 0:
        return out
    sh = _shared(x.device)
    ext = _pick_ext(m, fast.sfx, fast.layout)
    for m0 in range(0, m, MMAX):
        m1 = min(m, m0 + MMAX)
        ext.okc_run(fast.weights, sh["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
                    fast.local_start, _LOCAL_EXPERTS, sh["grid"])
    return out


# ---------------------------------------------------------------------------------------------- load time
def _stock_gate_global_scale(scale_2: torch.Tensor) -> torch.Tensor:
    """The global scale stock Marlin dequantizes w13 with: the gate column of [E, 2] (modelopt's
    Marlin branch collapses w1/w3 to w1), rounded to BF16 (prepare_moe_nvfp4_layer_for_marlin
    casts it to params_dtype). This matches stock's collapsed-scale math, not separate-scale model
    math; the up column instead would rescale the gate before SiLU (real late layers: up to 7x)."""
    col = scale_2[:, 0] if scale_2.dim() == 2 else scale_2
    return col.to(torch.bfloat16).float().contiguous()


def _check_layer(layer, group_size: int) -> Optional[str]:
    """None if c1b can run this layer bit-for-bit on its contract, else the reason it cannot."""
    from sglang.srt.layers.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return "needs an SM90 device (the WGS build is sm_90a wgmma)"
    if group_size != 16:
        return f"group_size {group_size} != 16"
    if not layer.moe_runner_config.is_gated or layer.expert_tp:
        return "needs gated SwiGLU experts without expert TP"
    if (layer.num_local_experts, layer.hidden_size, layer.intermediate_size_per_partition, layer.top_k) != (
            _LOCAL_EXPERTS, _HIDDEN, _INTER, _TOP_K):
        return (f"shape (local experts, hidden, inter, top_k) = ({layer.num_local_experts}, {layer.hidden_size}, "
                f"{layer.intermediate_size_per_partition}, {layer.top_k}) != (32, 4096, 4096, 8)")
    if layer.params_dtype != torch.bfloat16:
        return f"params_dtype {layer.params_dtype} != bf16"
    want = {
        "gate_up_proj": ((32, 2 * _INTER, _HIDDEN // 2), torch.uint8),
        "gate_up_proj_weight_scale": ((32, 2 * _INTER, _HIDDEN // 16), torch.float8_e4m3fn),
        "down_proj": ((32, _HIDDEN, _INTER // 2), torch.uint8),
        "down_proj_weight_scale": ((32, _HIDDEN, _INTER // 16), torch.float8_e4m3fn),
        "down_proj_weight_scale_2": ((32,), torch.float32),
    }
    for name, (shape, dtype) in want.items():
        t = layer._parameters.get(name)
        if t is None or tuple(t.shape) != shape or t.dtype != dtype or not t.is_cuda or not t.is_contiguous():
            return f"{name}: want {dtype} {shape} contiguous on CUDA"
    s13 = layer._parameters.get("gate_up_proj_weight_scale_2")
    if s13 is None or s13.dtype != torch.float32 or tuple(s13.shape) not in ((32, 2), (32,)):
        return "gate_up_proj_weight_scale_2: want float32 [32, 2] or [32]"
    for t in (s13, layer.down_proj_weight_scale_2):
        if not bool(torch.isfinite(t).all()) or not bool((t > 0).all()):
            return "global scales must be finite and positive"
    lo = int(layer.local_expert_offset)
    if lo < 0 or lo + _LOCAL_EXPERTS > layer.global_num_experts:
        return f"local expert range [{lo}, {lo + 32}) outside {layer.global_num_experts} experts"
    emap = layer._expert_map
    if emap is not None:
        ref = torch.full((layer.global_num_experts,), -1, dtype=torch.int32)
        ref[lo:lo + _LOCAL_EXPERTS] = torch.arange(_LOCAL_EXPERTS, dtype=torch.int32)
        if not torch.equal(emap.cpu(), ref):
            return "expert map is not one contiguous block of 32"
    if not _scales_prmt_exact(layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale):
        return "a block-scale byte is not a positive normal e4m3 (the WGS build's PRMT decode needs it)"
    norm = layer._modules.get("post_expert_norm")
    if not isinstance(norm, MuseSpark1xRMSNormWithInputScale):
        return f"post_expert_norm is {type(norm).__name__}, not the weight-first MuseSpark1xRMSNormWithInputScale"
    if float(norm.eps) != _POST_NORM_EPS:
        return f"post_expert_norm eps {norm.eps} != 1e-8 (compiled into the kernel)"
    eff = norm._get_effective_weight()
    if eff is None or tuple(eff.shape) != (_HIDDEN,):
        return "post_expert_norm has no [4096] weight"
    return None


def _kernel_norm_weight(norm) -> Optional[torch.Tensor]:
    """The kernel forms 1 + w in FP32. Stock multiplies by bf16(effective weight). Hand the kernel
    w' = bf16(eff - 1) and require 1 + w' == eff exactly, so both use the same gain."""
    eff = norm._get_effective_weight().detach().to(torch.bfloat16).float()
    w = (eff - 1.0).to(torch.bfloat16)
    if not torch.equal(1.0 + w.float(), eff):
        return None
    return w.contiguous()


def _fill(n_bytes: int, dev, parts) -> torch.Tensor:
    """Concatenate per-expert byte blocks into one preallocated buffer (no 2x transient)."""
    out = torch.empty(n_bytes, dtype=torch.uint8, device=dev)
    off = 0
    for p in parts:
        b = p.contiguous().view(torch.uint8).view(-1)
        out[off:off + b.numel()] = b
        off += b.numel()
        del b
    assert off == n_bytes, (off, n_bytes)
    return out


def _build_weights(layer, layout: str, norm_w: torch.Tensor) -> list:
    dev = layer.gate_up_proj.device
    w13, s13 = layer.gate_up_proj, layer.gate_up_proj_weight_scale
    w2, s2 = layer.down_proj, layer.down_proj_weight_scale
    I, H = _INTER, _HIDDEN
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rows_a = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rows_b = torch.arange(H, device=dev)
    sh = _shared(dev)
    ph = torch.zeros(16, dtype=torch.uint8, device=dev)
    w = [ph] * 14
    w[2] = _stock_gate_global_scale(layer.gate_up_proj_weight_scale_2)
    w[5] = layer.down_proj_weight_scale_2.to(torch.bfloat16).float().contiguous()
    w[6] = sh["lut"]
    w[7] = norm_w
    E = _LOCAL_EXPERTS
    bytes_a = E * (2 * I) * (H // 2 + H // 16)
    bytes_b = E * H * (I // 2 + I // 16)
    if layout in ("split", "full"):
        w[10] = _fill(bytes_a, dev, (_unit_order(_pack_codes(w13[e], rows_a), _pack_scales(s13[e], rows_a)) for e in range(E)))
        w[11] = _fill(bytes_b, dev, (_unit_order(_pack_codes(w2[e], rows_b), _pack_scales(s2[e], rows_b)) for e in range(E)))
    if layout == "full":
        pa = [(_pack_codes(w13[e], rows_a), _pack_scales(s13[e], rows_a)) for e in range(E)]
        pb = [(_pack_codes(w2[e], rows_b), _pack_scales(s2[e], rows_b)) for e in range(E)]
        w[0], w[1] = torch.cat([a for a, _ in pa]), torch.cat([b for _, b in pa])
        w[3], w[4] = torch.cat([a for a, _ in pb]), torch.cat([b for _, b in pb])
        w[8] = torch.cat([_fat_order(a, b) for a, b in pa])
        w[9] = torch.cat([_fat_order(a, b) for a, b in pb])
        del pa, pb
    w[12] = _fill(bytes_a, dev, (_wgs_copy(w13[e], s13[e], rows_a) for e in range(E)))
    w[13] = _fill(bytes_b, dev, (_wgs_copy(w2[e], s2[e], rows_b) for e in range(E)))
    return w


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _dequant(codes: torch.Tensor, sf: torch.Tensor, gs: torch.Tensor) -> torch.Tensor:
    """codes uint8 [R, K/2] (low nibble first), sf e4m3 [R, K/16], gs scalar -> FP32 [R, K]."""
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=codes.device)
    c = codes.long()
    vals = torch.stack((lut[c & 15], lut[c >> 4]), -1).reshape(codes.shape[0], -1)
    return vals * sf.float().repeat_interleave(16, dim=1) * gs


def _reference(layer, x, ids, tw, gs13, gs2, eff, lo) -> torch.Tensor:
    """FP32 reference of the stock math: experts with stock's global scales, SwiGLU, then
    rms_norm(eff * y) (weight-first, eps 1e-8) and the top-k weighted sum."""
    out = torch.zeros((x.shape[0], _HIDDEN), dtype=torch.float32, device=x.device)
    xf = x.float()
    for e in torch.unique(ids).tolist():
        if not lo <= e < lo + _LOCAL_EXPERTS:
            continue
        le = e - lo
        tok, slot = (ids == e).nonzero(as_tuple=True)
        h = xf[tok] @ _dequant(layer.gate_up_proj[le], layer.gate_up_proj_weight_scale[le], gs13[le]).T
        inter = torch.nn.functional.silu(h[:, :_INTER]) * h[:, _INTER:]
        y = inter @ _dequant(layer.down_proj[le], layer.down_proj_weight_scale[le], gs2[le]).T
        y = y * eff
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + _POST_NORM_EPS)
        out.index_add_(0, tok, y * tw[tok, slot].unsqueeze(1))
    return out


def _synthetic(t: int, n_experts: int, lo: int, seed: int, dev):
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((t, _HIDDEN), generator=gen, device=dev).to(torch.bfloat16)
    scores = torch.rand((t, n_experts), generator=gen, device=dev)
    scores[:, lo:lo + _LOCAL_EXPERTS] += 0.35  # most tokens keep a few local routes under EP
    top = scores.topk(_TOP_K, dim=-1)
    return x, top.indices.to(torch.int32), (top.values / top.values.sum(-1, keepdim=True)).float()


def _per_layer_sizes(layout: str) -> tuple:
    """After the device's first layer passed the full sweep (kernel code is shared by every layer), a
    later layer only has to prove ITS repacked weights: T=128 touches all 32 local experts (checked in
    _self_test). split / full also run T=8 for the skinny builds' own copy."""
    return (128,) if layout == "wgs" else (8, 128)


def _self_test(fast: FastMoe, layer, full: bool) -> str:
    """Kernel vs FP32 reference on this layer's real weights. full: every build and the 384-token
    chunk tail; else _per_layer_sizes. Raises on any miss (prepare_layer then falls back)."""
    sizes = (1, 4, 8, 16, 17, 32, 128, 256, 385) if full else _per_layer_sizes(fast.layout)
    gs13, gs2 = fast.weights[2], fast.weights[5]
    eff = 1.0 + fast.weights[7].float()
    worst = []
    for t in sizes:
        x, ids, tw = _synthetic(t, layer.global_num_experts, fast.local_start, 4242 + t, fast.device)
        if t == 128:
            local = ids - fast.local_start
            touched = int(torch.unique(local[(local >= 0) & (local < _LOCAL_EXPERTS)]).numel())
            if touched != _LOCAL_EXPERTS:
                raise RuntimeError(f"self-test T=128 routing touched {touched} of {_LOCAL_EXPERTS} local experts")
        out = _run(fast, x, ids, tw).float()
        ref = _reference(layer, x, ids, tw, gs13, gs2, eff, fast.local_start)
        den = float(ref.norm())
        rel = float((out - ref).norm()) / den if den > 0 else float((out - ref).norm())
        if not (rel < _SELFTEST_TOL) or not bool(torch.isfinite(out).all()):
            raise RuntimeError(f"self-test T={t}: rel L2 {rel:.3e} (tol {_SELFTEST_TOL})")
        worst.append(f"T{t}:{rel:.1e}")
    return " ".join(worst)


def prepare_layer(layer, *, group_size: int, layout: str = DEFAULT_LAYOUT) -> Optional[FastMoe]:
    """Build c1b's state for one experts layer from its checkpoint-layout tensors, or None.

    None means a precondition failed; the caller then runs the stock Marlin repack, untouched.
    On success the caller frees the checkpoint-layout parameters (FastMoe owns the permuted copies).
    Never raises."""
    t0 = time.perf_counter()
    where = f"[fast-moe] experts@{getattr(layer, 'local_expert_offset', '?')}"
    try:
        if layout not in LAYOUTS:
            raise ValueError(f"layout {layout!r} not in {LAYOUTS}")
        if _BUILD_ERROR:
            raise RuntimeError(f"extension build failed earlier: {_BUILD_ERROR[0]}")
        reason = _check_layer(layer, group_size)
        if reason is None:
            norm_w = _kernel_norm_weight(layer._modules["post_expert_norm"])
            if norm_w is None:
                reason = "post_expert_norm gain is not exactly 1 + bf16(w')"
        if reason is not None:
            logger.warning("%s: stock Marlin (%s)", where, reason)
            return None
        sfx = ("-DOKC_PRMTSC=1",)
        try:
            _build_modules(layout, sfx)
        except Exception as exc:  # noqa: BLE001
            _BUILD_ERROR.append(f"{type(exc).__name__}: {exc}")
            raise
        t_build = time.perf_counter() - t0
        dev = layer.gate_up_proj.device
        fast = FastMoe(weights=_build_weights(layer, layout, norm_w), local_start=int(layer.local_expert_offset),
                       sfx=sfx, layout=layout, post_expert_norm=layer._modules["post_expert_norm"], device=dev)
        torch.cuda.synchronize(dev)
        t_repack = time.perf_counter() - t0 - t_build
        full = dev.index not in _FULL_TEST_PASSED
        summary = _self_test(fast, layer, full)
        if full:
            _FULL_TEST_PASSED.add(dev.index)
        torch.cuda.synchronize(dev)
        t_total = time.perf_counter() - t0
        logger.info("%s: fast path, layout=%s, build %.1fs, total %.1fs, copies %.4f GiB, repack %.2fs, test %.2fs, self-test %s",
                    where, layout, t_build, t_total, _copy_gib(fast.weights), t_repack, t_total - t_build - t_repack, summary)
        return fast
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s: stock Marlin (%s: %s)", where, type(exc).__name__, exc)
        return None
