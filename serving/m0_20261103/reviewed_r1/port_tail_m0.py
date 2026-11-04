# ==== PORT TAIL: SGLang integration, M0 (serving/m0_20261103/port_tail_m0.py) ====
# Load time: prepare_layer(layer, group_size=...) runs instead of the Marlin repack in
# MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin. It returns None, and the layer keeps the
# untouched stock Marlin path, whenever a precondition, the build or the self-test fails; the choice is
# final per layer, so a layer never holds two weight layouts. Forward: FastMoe.forward replaces
# _marlin_expert_outputs + fused_post_expert_norm_weighted_sum and returns this rank's local weighted
# sum; the caller's all-reduce (MuseSpark1xMoE._reduce_and_unpool) still runs on it.

_LOCAL_EXPERTS = 32
_HIDDEN = 4096
_INTER = 4096
_TOP_K = 8
_POST_NORM_EPS = 1e-8
# M0b (the generator sets True): the kernel is built with -DOKC_MRND=1 and rounds every completed GEMM output like
# stock Marlin's write(): bf16(acc) first, then x the BF16 global scale -> bf16. The oracle follows the same choice.
_STOCK_DOUBLE_ROUNDING = False
# Self-test bound on rel L2 vs the oracle with the kernel's own rounding. Basis (MEASURED, judge image sm_120): the
# double-rounding model sits 2.2e-4..6.0e-4 from stock Marlin, an FP32 oracle 2.7e-4..3.1e-4 from the FP64 one.
_SELFTEST_TOL = 6e-4 if _STOCK_DOUBLE_ROUNDING else 1e-3
# Arbitrary bound on the out-of-process extension build; torch's build lock has no dead-owner check.
_BUILD_TIMEOUT_S = 1200
# First layer per (device, build): every chunking regime incl. the 384-token chunk tail; later layers
# only prove their own repacked weights at T=128 (all 32 local experts touched).
_FULL_SIZES = (1, 4, 8, 16, 17, 32, 128, 256, 385)
_LAYER_SIZES = (128,)

_SHARED: dict = {}             # device index -> scratch, SM count, empty LUT slot; shared by every layer
_BUILD_ERROR: list = []        # first extension build failure; later layers fall back at once
_BUILT: set = set()            # define tuples built in the bounded child process
_FULL_TEST_PASSED: set = set()  # (device index, defines) whose first layer passed the full sweep


def _shared(dev: torch.device) -> dict:
    """One scratch set per device: every MoE call on a device runs on the model's one forward stream
    and the kernel leaves its counters ready for the next launch. Two concurrent forwards (two-batch
    overlap) would need their own scratch."""
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if idx not in _SHARED:
        _SHARED[idx] = {
            "scratch": _make_scratch(dev),
            "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
            # okc_run's LUT slot: the WGS build decodes scales with PRMT or its own in-kernel LUT.
            "no_lut": torch.empty(0, dtype=torch.int32, device=dev),
        }
    return _SHARED[idx]


_EAGER_DONE_A: list = []      # Arm A switch, read once per process (all layers use the same build)


def _eager_done_a() -> bool:
    """WGS Arm A (a whole phase-A unit publishes its doneA at its segment end), on by default; the env switch off
    builds the deferred base protocol (-DOKC_WGSDAI=0). Default pending the decode A/B (README)."""
    if not _EAGER_DONE_A:
        from sglang.srt.environ import envs

        _EAGER_DONE_A.append(bool(envs.SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A.get()))
    return _EAGER_DONE_A[0]


def _module_defines(*, prmt: bool, sc6: bool) -> tuple:
    """The board file's prepare(): MAIN (WGS) for every batch size, plus the weights' scale suffix, plus the
    Arm A state and (M0b) stock Marlin's output rounding."""
    return (tuple(MAIN_DEFINES) + (("-DOKC_PRMTSC=1",) if prmt else ()) + (("-DOKC_SC6W=1",) if sc6 else ())
            + (() if _eager_done_a() else ("-DOKC_WGSDAI=0",)) + (("-DOKC_MRND=1",) if _STOCK_DOUBLE_ROUNDING else ()))


def _build_module(defines: tuple):
    """Build in a child process under a deadline, then load in this one (a cache hit). A compiler hang
    or a stale torch build lock then costs _BUILD_TIMEOUT_S and a fallback, not a hung server."""
    if defines not in _BUILT:
        code = ("import importlib.util, sys\n"
                "spec = importlib.util.spec_from_file_location('msfm_m0_build_child', sys.argv[1])\n"
                "m = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(m)\n"
                "m._ext(tuple(sys.argv[2:]))\n")
        child = subprocess.Popen([sys.executable, "-c", code, __file__, *defines], stdout=subprocess.PIPE,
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
        _BUILT.add(defines)
    return _ext(defines)


def _copy_gib(weights: list) -> float:
    """Distinct device bytes held by a layer (the ABI slots alias one bank)."""
    seen, total = set(), 0
    for t in weights:
        if t.numel() and t.data_ptr() not in seen:
            seen.add(t.data_ptr())
            total += t.numel() * t.element_size()
    return total / 2**30


class FastMoe:
    """The prepared state of one MoE layer: its one WGS bank plus the bound post-expert norm."""

    def __init__(self, *, weights: list, local_start: int, defines: tuple, post_expert_norm, device):
        self.weights = weights
        self.local_start = local_start
        self.defines = defines
        self.device = device
        # not registered as a submodule: the norm already belongs to the experts module
        object.__setattr__(self, "post_expert_norm", post_expert_norm)

    def forward(self, *, hidden_states: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor,
                post_expert_norm) -> torch.Tensor:
        # Host-side metadata checks only (graph-safe). The checkpoint weights are gone, so a mismatch
        # cannot fall back: fail loudly instead of computing something else.
        if post_expert_norm is not self.post_expert_norm:
            raise RuntimeError("fast MoE: post_expert_norm differs from the module bound at load")
        if hidden_states.dtype != torch.bfloat16 or hidden_states.shape[-1] != _HIDDEN:
            raise RuntimeError(f"fast MoE: want bf16 [T, {_HIDDEN}], got {hidden_states.dtype} {tuple(hidden_states.shape)}")
        if topk_ids.shape[-1] != _TOP_K or topk_weights.shape != topk_ids.shape:
            raise RuntimeError(f"fast MoE: want top-{_TOP_K} ids/weights, got {tuple(topk_ids.shape)} / {tuple(topk_weights.shape)}")
        return _run(self, hidden_states, topk_ids, topk_weights)


def _run(fast: FastMoe, x: torch.Tensor, ids: torch.Tensor, tw: torch.Tensor) -> torch.Tensor:
    """The board file's kernel_fn: global expert ids in, this rank's normalized top-k sum out (bf16)."""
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
    ext = _ext(fast.defines)
    for m0 in range(0, m, CHUNK_TOKENS):
        m1 = min(m, m0 + CHUNK_TOKENS)
        ext.okc_run(fast.weights, sh["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
                    fast.local_start, _LOCAL_EXPERTS, sh["grid"])
    return out


# ---------------------------------------------------------------------------------------------- load time
def _stock_gate_global_scale(scale_2: torch.Tensor) -> torch.Tensor:
    """The global scale stock Marlin dequantizes w13 with: the gate column of [E, 2] (the Marlin branch
    collapses w1/w3 to w1), rounded to BF16 (prepare_moe_nvfp4_layer_for_marlin casts it to params_dtype)."""
    col = scale_2[:, 0] if scale_2.dim() == 2 else scale_2
    return col.to(torch.bfloat16).float().contiguous()


def _stock_down_global_scale(scale_2: torch.Tensor) -> torch.Tensor:
    """Stock casts the w2 global scale to params_dtype (BF16) as well."""
    return scale_2.to(torch.bfloat16).float().contiguous()


def _check_shapes(layer, group_size: int) -> Optional[str]:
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
    return None


def _check_ep(layer) -> Optional[str]:
    """Runtime ids stay global; the kernel masks them to [offset, offset + 32), so the expert map must be
    exactly that contiguous block (it is never applied a second time)."""
    lo = int(layer.local_expert_offset)
    if lo < 0 or lo + _LOCAL_EXPERTS > layer.global_num_experts:
        return f"local expert range [{lo}, {lo + 32}) outside {layer.global_num_experts} experts"
    emap = layer._expert_map
    if emap is not None:
        ref = torch.full((layer.global_num_experts,), -1, dtype=torch.int32)
        ref[lo:lo + _LOCAL_EXPERTS] = torch.arange(_LOCAL_EXPERTS, dtype=torch.int32)
        if not torch.equal(emap.cpu().to(torch.int32), ref):
            return "expert map is not one contiguous block of 32"
    return None


def _check_norm(layer) -> Optional[str]:
    from sglang.srt.layers.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    norm = layer._modules.get("post_expert_norm")
    if not isinstance(norm, MuseSpark1xRMSNormWithInputScale):
        return f"post_expert_norm is {type(norm).__name__}, not the weight-first MuseSpark1xRMSNormWithInputScale"
    if float(norm.eps) != _POST_NORM_EPS:
        return f"post_expert_norm eps {norm.eps} != 1e-8 (compiled into the kernel)"
    eff = norm._get_effective_weight()
    if eff is None or tuple(eff.shape) != (_HIDDEN,):
        return "post_expert_norm has no [4096] weight"
    return None


def _check_layer(layer, group_size: int) -> Optional[str]:
    """None if the WGS kernel can run this layer on its contract, else the reason it cannot."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return "needs an SM90 device (the WGS build is sm_90a wgmma)"
    return _check_shapes(layer, group_size) or _check_ep(layer) or _check_norm(layer)


def _kernel_norm_weight(norm) -> Optional[torch.Tensor]:
    """The kernel multiplies by bf16(1 + w) in FP32; stock multiplies by bf16(effective weight). Hand the
    kernel w' = bf16(eff - 1) and require 1 + w' == eff exactly, so both apply the same gain."""
    eff = norm._get_effective_weight().detach().to(torch.bfloat16).float()
    w = (eff - 1.0).to(torch.bfloat16)
    if not torch.equal(1.0 + w.float(), eff):
        return None
    return w.contiguous()


def _fill_bank(dev, n_experts: int, pack) -> torch.Tensor:
    """Pack expert e = 0..n-1 (LOCAL tensor index) into one preallocated bank: no list + cat transient."""
    first = pack(0)
    per = first.numel()
    bank = torch.empty(per * n_experts, dtype=torch.uint8, device=dev)
    bank[:per] = first
    del first
    for e in range(1, n_experts):
        part = pack(e)
        assert part.numel() == per, (part.numel(), per)
        bank[e * per:(e + 1) * per] = part
        del part
    return bank


def _build_weights(layer, *, sc6: bool, norm_w: torch.Tensor, sh: dict) -> list:
    """One WGS bank per layer, packed exactly as the board file's prepare(); every ABI slot that is not a
    scale or the norm aliases that bank (no second copy)."""
    dev = layer.gate_up_proj.device
    w13, s13 = layer.gate_up_proj, layer.gate_up_proj_weight_scale
    w2, s2 = layer.down_proj, layer.down_proj_weight_scale
    rb, g = torch.arange(_INTER // 8, device=dev), torch.arange(8, device=dev)
    rows_a = _kperm_rows(torch.stack((8 * rb[:, None] + g[None, :], _INTER + 8 * rb[:, None] + g[None, :]), 1).reshape(-1))
    rows_b = torch.arange(_HIDDEN, device=dev)
    wa = _fill_bank(dev, _LOCAL_EXPERTS, lambda e: _wgs_copy(w13[e], s13[e], rows_a, sc6))
    wb = _fill_bank(dev, _LOCAL_EXPERTS, lambda e: _wgs_copy(w2[e], s2[e], rows_b, sc6))
    gs13 = _stock_gate_global_scale(layer.gate_up_proj_weight_scale_2)
    gs2 = _stock_down_global_scale(layer.down_proj_weight_scale_2)
    return [wa, wa, gs13, wb, wb, gs2, sh["no_lut"], norm_w, wa, wb, wa, wb, wa, wb]


# ------------------------------------------------------------------------------- stock-boundary oracle
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
# Oracle working precision between the BF16 rounding points; FP32 (TF32 off) is enough for a local fixture whose
# card has slow FP64.
_ORACLE_DTYPE = torch.float64


def _dequant(codes: torch.Tensor, sf: torch.Tensor, gs: torch.Tensor) -> torch.Tensor:
    """codes uint8 [R, K/2] (low nibble first), sf e4m3 [R, K/16], gs scalar -> [R, K] in _ORACLE_DTYPE."""
    lut = torch.tensor(_E2M1, dtype=_ORACLE_DTYPE, device=codes.device)
    c = codes.long()
    vals = torch.stack((lut[c & 15], lut[c >> 4]), -1).reshape(codes.shape[0], -1)
    return vals * sf.to(_ORACLE_DTYPE).repeat_interleave(16, dim=1) * gs.to(_ORACLE_DTYPE)


def _bf16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.float32).to(torch.bfloat16).to(_ORACLE_DTYPE)


def _oracle_gemm(a, codes, sf, gs) -> torch.Tensor:
    """A completed expert GEMM output on the BF16 grid. Stock Marlin (marlin_template.h write()) rounds the
    accumulator (block scales applied) to BF16 and then multiplies by the BF16 global scale in BF16; the portable
    body rounds acc * g once. gs is a BF16 value, so both products below are exact before their rounding."""
    if _STOCK_DOUBLE_ROUNDING:
        acc = a @ _dequant(codes, sf, torch.ones((), device=codes.device)).T
        return _bf16(_bf16(acc) * gs.to(_ORACLE_DTYPE))
    return _bf16(a @ _dequant(codes, sf, gs).T)


def _oracle_expert(xe, w13, s13, w2, s2, gs13, gs2, eff) -> torch.Tensor:
    """One expert's normalized output rows with stock's BF16 points: Marlin GEMM1 -> bf16, silu_and_mul
    -> bf16, Marlin GEMM2 -> bf16, then the FP32 weight-first post-expert norm."""
    h = _oracle_gemm(xe, w13, s13, gs13)
    gate, up = h[:, :_INTER], h[:, _INTER:]
    a = _bf16(gate / (1.0 + torch.exp(-gate)) * up)
    y = _oracle_gemm(a, w2, s2, gs2)
    z = y * eff
    return z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + _POST_NORM_EPS)


def _reference(layer, x, ids, tw, gs13, gs2, eff, lo) -> torch.Tensor:
    """Stock semantics on this layer's checkpoint tensors: per local route the oracle expert output,
    weighted by its top-k score and summed in high precision, then the stock bf16 output."""
    out = torch.zeros((x.shape[0], _HIDDEN), dtype=_ORACLE_DTYPE, device=x.device)
    xd, effd = x.to(_ORACLE_DTYPE), eff.to(_ORACLE_DTYPE)
    for e in torch.unique(ids).tolist():
        if not lo <= e < lo + _LOCAL_EXPERTS:
            continue
        le = e - lo
        tok, slot = (ids == e).nonzero(as_tuple=True)
        z = _oracle_expert(xd[tok], layer.gate_up_proj[le], layer.gate_up_proj_weight_scale[le],
                           layer.down_proj[le], layer.down_proj_weight_scale[le], gs13[le], gs2[le], effd)
        out.index_add_(0, tok, z * tw[tok, slot].to(_ORACLE_DTYPE).unsqueeze(1))
    return out.to(torch.float32).to(torch.bfloat16)


def _synthetic(t: int, n_experts: int, lo: int, seed: int, dev):
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((t, _HIDDEN), generator=gen, device=dev).to(torch.bfloat16)
    scores = torch.rand((t, n_experts), generator=gen, device=dev)
    scores[:, lo:lo + _LOCAL_EXPERTS] += 0.35  # most tokens keep a few local routes under EP
    top = scores.topk(_TOP_K, dim=-1)
    return x, top.indices.to(torch.int32), (top.values / top.values.sum(-1, keepdim=True)).float()


def _rel_l2(out: torch.Tensor, ref: torch.Tensor) -> float:
    d = float((out.double() - ref.double()).norm())
    den = float(ref.double().norm())
    return d / den if den > 0 else d


def _self_test(fast: FastMoe, layer, full: bool) -> str:
    """Kernel vs the stock-boundary oracle on this layer's real weights; raises on any miss (the caller
    then keeps stock). Also: a batch with no local route must return exact zeros."""
    gs13, gs2 = fast.weights[2], fast.weights[5]
    eff = 1.0 + fast.weights[7].float()
    lo, n_glob = fast.local_start, layer.global_num_experts
    worst = []
    for t in (_FULL_SIZES if full else _LAYER_SIZES):
        x, ids, tw = _synthetic(t, n_glob, lo, 4242 + t, fast.device)
        if t == 128:
            local = ids - lo
            touched = int(torch.unique(local[(local >= 0) & (local < _LOCAL_EXPERTS)]).numel())
            if touched != _LOCAL_EXPERTS:
                raise RuntimeError(f"self-test T=128 routing touched {touched} of {_LOCAL_EXPERTS} local experts")
        out = _run(fast, x, ids, tw)
        rel = _rel_l2(out, _reference(layer, x, ids, tw, gs13, gs2, eff, lo))
        if not (rel < _SELFTEST_TOL) or not bool(torch.isfinite(out.float()).all()):
            raise RuntimeError(f"self-test T={t}: rel L2 {rel:.3e} vs the stock-boundary oracle (tol {_SELFTEST_TOL})")
        worst.append(f"T{t}:{rel:.1e}")
    if n_glob >= 2 * _LOCAL_EXPERTS:  # with EP: shift every local route out of [lo, lo + 32)
        x, ids, tw = _synthetic(8, n_glob, lo, 999, fast.device)
        local = (ids >= lo) & (ids < lo + _LOCAL_EXPERTS)
        ids = torch.where(local, (ids + _LOCAL_EXPERTS) % n_glob, ids)
        if bool(((ids >= lo) & (ids < lo + _LOCAL_EXPERTS)).any()) or bool(_run(fast, x, ids, tw).float().abs().amax() != 0):
            raise RuntimeError("self-test: a batch without local routes did not return zeros")
        worst.append("empty:0")
    return " ".join(worst)


def prepare_layer(layer, *, group_size: int) -> Optional[FastMoe]:
    """Build the WGS state for one experts layer from its checkpoint-layout tensors, or None.

    None means a precondition, the build or the self-test failed; the caller then runs the stock Marlin
    repack on the untouched tensors. On success the caller frees the checkpoint-layout parameters
    (FastMoe owns the one permuted bank). Never raises."""
    t0 = time.perf_counter()
    where = f"[fast-moe m0] experts@{int(layer.local_expert_offset)}"
    try:
        if _BUILD_ERROR:
            raise RuntimeError(f"extension build failed earlier: {_BUILD_ERROR[0]}")
        reason = _check_layer(layer, group_size)
        norm_w = None if reason else _kernel_norm_weight(layer._modules["post_expert_norm"])
        if reason is None and norm_w is None:
            reason = "post_expert_norm gain is not exactly 1 + bf16(w')"
        if reason is not None:
            logger.warning("%s: stock Marlin (%s)", where, reason)
            return None
        s13, s2 = layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale
        prmt = bool(PRMT_SCALES and _scales_prmt_exact(s13, s2))
        sc6 = bool(prmt and SC6_WGS and _sc6_ok(s13, s2))
        defines = _module_defines(prmt=prmt, sc6=sc6)
        try:
            _build_module(defines)
        except Exception as exc:  # noqa: BLE001
            _BUILD_ERROR.append(f"{type(exc).__name__}: {exc}")
            raise
        t_build = time.perf_counter() - t0
        dev = layer.gate_up_proj.device
        sh = _shared(dev)
        fast = FastMoe(weights=_build_weights(layer, sc6=sc6, norm_w=norm_w, sh=sh),
                       local_start=int(layer.local_expert_offset), defines=defines,
                       post_expert_norm=layer._modules["post_expert_norm"], device=dev)
        torch.cuda.synchronize(dev)
        t_repack = time.perf_counter() - t0 - t_build
        key = (dev.index, defines)
        full = key not in _FULL_TEST_PASSED
        summary = _self_test(fast, layer, full)
        if full:
            _FULL_TEST_PASSED.add(key)
        torch.cuda.synchronize(dev)
        t_total = time.perf_counter() - t0
        logger.info("%s: fast path, prmt=%d sc6=%d eager_done_a=%d stock_rounding=%d, build %.1fs, repack %.2fs, "
                    "test %.2fs, bank %.4f GiB, self-test %s", where, prmt, sc6, _eager_done_a(), _STOCK_DOUBLE_ROUNDING,
                    t_build, t_repack, t_total - t_build - t_repack, _copy_gib(fast.weights), summary)
        return fast
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s: stock Marlin (%s: %s)", where, type(exc).__name__, exc)
        return None
