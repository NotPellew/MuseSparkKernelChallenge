# ==== PORT TAIL: SGLang integration, M0 (serving/m0_20261103/port_tail_m0.py) ====
# Load time: prepare_layer(layer, group_size=...) runs instead of the Marlin repack in
# MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin. It returns None, and the layer keeps the
# untouched stock Marlin path, whenever a precondition, the build, the self-test or the layer's startup
# deadline fails; the choice is final per layer, so a layer never holds two weight layouts. Forward:
# FastMoe.forward replaces _marlin_expert_outputs + fused_post_expert_norm_weighted_sum and returns this
# rank's local weighted sum; the caller's all-reduce (MuseSpark1xMoE._reduce_and_unpool) still runs on it.

_LOCAL_EXPERTS = 32
_HIDDEN = 4096
_INTER = 4096
_TOP_K = 8
_POST_NORM_EPS = 1e-8
# M0b (the generator sets True): the kernel is built with -DOKC_MRND=1 and rounds every completed GEMM output like
# stock Marlin's write(): bf16(acc) first, then x the BF16 global scale -> bf16. The oracle follows the same choice.
_STOCK_DOUBLE_ROUNDING = False
_VARIANT = "m0b" if _STOCK_DOUBLE_ROUNDING else "m0"
# Self-test bounds (rel L2 vs the oracle with the kernel's own rounding) for a batch, one output row and one local
# expert's isolated rows, so a single bad row or expert cannot hide in the batch norm. Basis (MEASURED, judge image
# sm_120, serving/m0_20261103/tests/out/image_check_m0b.json): stock Marlin itself sits up to 5.96e-4 (batch),
# 2.55e-3 (row) and 1.37e-3 (expert) from the M0b oracle; each bound is 2x that, rounded up. Bugs move >= 1e-2.
_SELFTEST_TOL = 1.2e-3
_ROW_TOL = 5.2e-3
_EXPERT_TOL = 2.8e-3
# Round 8: below _SMALL_T_ROWS a batch is a few rows (T = 1: ONE row), so its "batch" rel L2 is no aggregate. Those
# batches are gated per row (_ROW_TOL, as every row at every T), and ALL their rows (T = 1..7: 28 rows) are pooled into
# one aggregate gated at _POOLED_SMALL_TOL, tighter than _SELFTEST_TOL. Basis (MEASURED, the H200 numerics per-row
# data of 2026-11-03, 82,719 normal-scale rows): one row exceeds 1.2e-3 with probability 0.062 (late weights 0.086),
# so a T = 1 batch gate failed correct kernels that often; bootstrap batches of T rows: T = 4 0.010, T = 8 0.0010,
# T = 16 0.00002; 28 pooled rows exceed 1.0e-3 with probability 0.0001. No row exceeded 2.97e-3.
_SMALL_T_ROWS = 8
_POOLED_SMALL_TOL = 1.0e-3
# Arbitrary bound on the out-of-process extension build: a compiler hang, or another process holding torch's build
# lock (torch 2.14 in the judge image: an fcntl flock on <build dir>/lock, released when its holder dies).
_BUILD_TIMEOUT_S = 1200
# Arbitrary: the whole startup of one layer (build wait, repack, self-test) is the build bound plus 300 s.
_LAYER_DEADLINE_S = _BUILD_TIMEOUT_S + 300
# A startup call still blocked this long after the layer deadline is a device hang, which cannot fall back to
# stock: the watchdog exits the process so the launcher fails fast instead of hanging.
_HANG_GRACE_S = 300
_HANG_EXIT_CODE = 70
# The decode file's b4 range (cand_keell_p3_sow6_v6.py _moe(): 4 <= M <= 32). Here it only selects which Arm A
# build runs a chunk; both builds are the same source and read the same bank.
_SMALL_T = (4, 32)
# First layer per (device, builds): every chunking regime incl. the 384-token chunk tail and 384 + 16 (both builds
# in one forward on one scratch set); later layers prove their own repacked weights once per build.
_FULL_SIZES = (1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 32, 128, 256, 385, 400)   # round 8: T = 1..7 pooled (28 rows)
_LAYER_SIZES = (16, 128)
# Isolation batches, one per build range: T / 32 tokens per local expert, each routed to that expert alone.
_ISOLATION_SIZES = (32, 128)

_SHARED: dict = {}             # device index -> scratch, SM count, empty LUT slot; shared by every layer
_GIVE_UP: list = []            # first build/load failure or deadline miss; later layers keep stock at once
_LOADED: dict = {}             # define tuple -> extension module imported from the bounded child's library
_FULL_TEST_PASSED: set = set()  # (device index, main defines, small defines) whose first layer passed the full sweep
_ARM_A: list = []              # (outside _SMALL_T, inside _SMALL_T), read once per process


class _StartupDeadline(RuntimeError):
    """The per-layer startup deadline passed; the layer, and every later layer of this process, keeps stock."""


def _check_time(deadline: float, step: str) -> None:
    if time.monotonic() > deadline:
        raise _StartupDeadline(f"{step}: the {_LAYER_DEADLINE_S}s per-layer startup deadline passed")


def _shared(dev: torch.device) -> dict:
    """One scratch set per device: every MoE call on a device runs on the model's one forward stream
    and the kernel leaves its counters ready for the next launch (either Arm A build). Modes that can
    run two MoE forwards at once are refused at load (_check_serving_mode)."""
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if idx not in _SHARED:
        _SHARED[idx] = {
            "scratch": _make_scratch(dev),
            "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
            # okc_run's LUT slot: the WGS build decodes scales with PRMT or its own in-kernel LUT.
            "no_lut": torch.empty(0, dtype=torch.int32, device=dev),
        }
    return _SHARED[idx]


def _arm_a() -> tuple:
    """WGS Arm A (a whole phase-A unit publishes its doneA at its segment end) per chunk size: (outside _SMALL_T,
    inside _SMALL_T). Defaults on / off, the decode A/B's main / b4 split (README); off builds -DOKC_WGSDAI=0."""
    if not _ARM_A:
        from sglang.srt.environ import envs

        _ARM_A.append((bool(envs.SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A.get()),
                       bool(envs.SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A_SMALL_T.get())))
    return _ARM_A[0]


def _module_defines(*, prmt: bool, sc6: bool, eager_done_a: bool) -> tuple:
    """The board file's MAIN (WGS) build plus the weights' scale suffix, the Arm A state and (M0b) stock Marlin's
    output rounding."""
    return (tuple(MAIN_DEFINES) + (("-DOKC_PRMTSC=1",) if prmt else ()) + (("-DOKC_SC6W=1",) if sc6 else ())
            + (() if eager_done_a else ("-DOKC_WGSDAI=0",)) + (("-DOKC_MRND=1",) if _STOCK_DOUBLE_ROUNDING else ()))


def _kernel_defines(*, prmt: bool, sc6: bool) -> tuple:
    """(main, small) define tuples; chunks of _SMALL_T[0].._SMALL_T[1] tokens run the small one. Equal tuples are
    one build."""
    main_on, small_on = _arm_a()
    return (_module_defines(prmt=prmt, sc6=sc6, eager_done_a=main_on),
            _module_defines(prmt=prmt, sc6=sc6, eager_done_a=small_on))


def _check_serving_mode() -> Optional[str]:
    """Every layer on a device shares one scratch set, so server modes that can run two MoE forwards at once are
    refused (host-side, at load only). An unreadable server config refuses too: one forward lane is not shown."""
    try:
        from sglang.srt.runtime_context import get_disagg, get_exec

        overlap, disagg = get_exec().overlap, get_disagg()
        modes = {"--enable-two-batch-overlap": overlap.enable_two_batch_overlap,
                 "--enable-single-batch-overlap": overlap.enable_single_batch_overlap,
                 "--enable-pdmux": disagg.enable_pdmux}
    except (ImportError, ValueError, AttributeError) as exc:
        return f"server config unreadable ({type(exc).__name__}: {exc}); one forward lane per device not shown"
    on = [flag for flag, value in modes.items() if value]
    return f"{', '.join(on)} can run MoE forwards concurrently on one scratch set" if on else None


# Run by the build child: compile through the board's _ext (load_inline) and report the library it imported.
_CHILD_SRC = ("import importlib.util, json, sys\n"
              "spec = importlib.util.spec_from_file_location('msfm_build_child', sys.argv[1])\n"
              "m = importlib.util.module_from_spec(spec)\n"
              "spec.loader.exec_module(m)\n"
              "ext = m._ext(tuple(sys.argv[2:]))\n"
              "print('MSFM_BUILT ' + json.dumps({'name': ext.__name__, 'file': ext.__file__}), flush=True)\n")


def _child_build(defines: tuple, timeout_s: float) -> tuple:
    """Compile in a child process (its own session) under a deadline; return (module name, library path). A
    compiler hang or a stale torch build lock then costs the timeout and a fallback, not a hung server."""
    if timeout_s <= 0:
        raise _StartupDeadline("no time left for the extension build")
    child = subprocess.Popen([sys.executable, "-c", _CHILD_SRC, __file__, *defines], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, start_new_session=True)
    try:
        out, _ = child.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()
        raise _StartupDeadline(f"extension build exceeded {timeout_s:.0f}s (child process group killed)") from None
    text = out.decode(errors="replace")
    if child.returncode != 0:
        tail = text.strip().splitlines()[-3:]
        raise RuntimeError(f"extension build failed (rc {child.returncode}): {' | '.join(tail)}")
    reports = [ln[len("MSFM_BUILT "):] for ln in text.splitlines() if ln.startswith("MSFM_BUILT ")]
    if len(reports) != 1:
        raise RuntimeError(f"extension build child reported {len(reports)} libraries")
    rec = json.loads(reports[0])
    return rec["name"], rec["file"]


def _import_built(name: str, path: str):
    """Import-only load of the library the child built: no load_inline, ninja or build lock in this process."""
    src_tag = hashlib.sha1(CUDA_SRC.encode()).hexdigest()[:8]
    if not name.startswith(f"sgl_msfm_{_VARIANT}_{src_tag}_") or os.path.basename(path).split(".")[0] != name:
        raise RuntimeError(f"build child reported {name} at {path}, not this source's library")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or not isinstance(spec.loader, importlib.machinery.ExtensionFileLoader):
        raise RuntimeError(f"{path} is not an extension library")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.okc_set_pdl(1 if PDL else 0)
    return mod


def _ext_key(defines: tuple) -> tuple:
    """_ext's cache key for a define tuple (it appends the DQ7 define)."""
    key = tuple(defines)
    if DQ7 and "-DOKC_DQ7=1" not in key:
        key = key + ("-DOKC_DQ7=1",)
    return key


def _load_kernel(defines: tuple, deadline: float):
    """The extension for one define tuple: built once per process by the bounded child, then imported by path."""
    if defines not in _LOADED:
        name, path = _child_build(defines, timeout_s=min(_BUILD_TIMEOUT_S, deadline - time.monotonic()))
        mod = _import_built(name, path)
        _LOADED[defines] = mod
        _EXTS[_ext_key(defines)] = mod  # an _ext() call now finds it instead of building again
    return _LOADED[defines]


def _hang_exit(where: str) -> None:
    """Watchdog thread: the main thread is stuck in one startup call past the deadline (device hang)."""
    logger.critical("%s: a startup call is still blocked %ds after the %ds layer deadline (device hang?); exiting "
                    "with code %d. Relaunch with SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=0.", where, _HANG_GRACE_S,
                    _LAYER_DEADLINE_S, _HANG_EXIT_CODE)
    logging.shutdown()
    os._exit(_HANG_EXIT_CODE)


def _copy_gib(weights: list) -> float:
    """Distinct device bytes held by a layer (the ABI slots alias one bank)."""
    seen, total = set(), 0
    for t in weights:
        if t.numel() and t.data_ptr() not in seen:
            seen.add(t.data_ptr())
            total += t.numel() * t.element_size()
    return total / 2**30


class FastMoe:
    """The prepared state of one MoE layer: its one WGS bank, the (main, small) Arm A builds that read it (often
    one build twice) and the bound post-expert norm."""

    def __init__(self, *, weights: list, local_start: int, defines: tuple, exts: tuple, post_expert_norm, device):
        self.weights = weights
        self.local_start = local_start
        self.defines = defines
        self.exts = exts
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
    ext_main, ext_small = fast.exts
    for m0 in range(0, m, CHUNK_TOKENS):
        m1 = min(m, m0 + CHUNK_TOKENS)
        ext = ext_small if _SMALL_T[0] <= m1 - m0 <= _SMALL_T[1] else ext_main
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
    exactly that contiguous block (it is never applied a second time). The self-test routes around the
    rank, so it needs experts outside it (Muse Spark: 256)."""
    lo = int(layer.local_expert_offset)
    if layer.global_num_experts < 2 * _LOCAL_EXPERTS:
        return f"{layer.global_num_experts} global experts: the self-test needs at least 64"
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


def _fill_bank(dev, n_experts: int, pack, deadline: Optional[float] = None) -> torch.Tensor:
    """Pack expert e = 0..n-1 (LOCAL tensor index) into one preallocated bank: no list + cat transient."""
    first = pack(0)
    per = first.numel()
    bank = torch.empty(per * n_experts, dtype=torch.uint8, device=dev)
    bank[:per] = first
    del first
    for e in range(1, n_experts):
        if deadline is not None:
            _check_time(deadline, "repack")
        part = pack(e)
        assert part.numel() == per, (part.numel(), per)
        bank[e * per:(e + 1) * per] = part
        del part
    return bank


def _build_weights(layer, *, sc6: bool, norm_w: torch.Tensor, sh: dict, deadline: Optional[float] = None) -> list:
    """One WGS bank per layer, packed exactly as the board file's prepare(); every ABI slot that is not a
    scale or the norm aliases that bank (no second copy)."""
    dev = layer.gate_up_proj.device
    w13, s13 = layer.gate_up_proj, layer.gate_up_proj_weight_scale
    w2, s2 = layer.down_proj, layer.down_proj_weight_scale
    rb, g = torch.arange(_INTER // 8, device=dev), torch.arange(8, device=dev)
    rows_a = _kperm_rows(torch.stack((8 * rb[:, None] + g[None, :], _INTER + 8 * rb[:, None] + g[None, :]), 1).reshape(-1))
    rows_b = torch.arange(_HIDDEN, device=dev)
    wa = _fill_bank(dev, _LOCAL_EXPERTS, lambda e: _wgs_copy(w13[e], s13[e], rows_a, sc6), deadline)
    wb = _fill_bank(dev, _LOCAL_EXPERTS, lambda e: _wgs_copy(w2[e], s2[e], rows_b, sc6), deadline)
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


def _reference(layer, x, ids, tw, gs13, gs2, eff, lo, *, deadline: Optional[float] = None) -> torch.Tensor:
    """Stock semantics on this layer's checkpoint tensors: per local route the oracle expert output,
    weighted by its top-k score and summed in high precision, then the stock bf16 output."""
    out = torch.zeros((x.shape[0], _HIDDEN), dtype=_ORACLE_DTYPE, device=x.device)
    xd, effd = x.to(_ORACLE_DTYPE), eff.to(_ORACLE_DTYPE)
    for e in torch.unique(ids).tolist():
        if not lo <= e < lo + _LOCAL_EXPERTS:
            continue
        if deadline is not None:
            _check_time(deadline, "self-test oracle")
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


def _isolation(t: int, n_experts: int, lo: int, seed: int, dev):
    """t tokens in 32 equal blocks: block e routes slot 0 to local expert e and slots 1..7 to distinct experts
    outside [lo, lo + 32), so each block's rows are that expert's normalized output times its slot-0 weight."""
    x, _, tw = _synthetic(t, n_experts, lo, seed, dev)
    gen = torch.Generator(device=dev).manual_seed(seed + 1)
    others = torch.cat((torch.arange(0, lo, device=dev), torch.arange(lo + _LOCAL_EXPERTS, n_experts, device=dev)))
    pick = torch.rand((t, others.numel()), generator=gen, device=dev).argsort(dim=1)[:, :_TOP_K - 1]
    own = lo + torch.arange(t, device=dev) // (t // _LOCAL_EXPERTS)
    return x, torch.cat((own[:, None], others[pick]), 1).to(torch.int32).contiguous(), tw


def _rel_l2(out: torch.Tensor, ref: torch.Tensor) -> float:
    d = float((out.double() - ref.double()).norm())
    den = float(ref.double().norm())
    return d / den if den > 0 else d


def _row_rel(out: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Rel L2 per row; a row whose reference is zero must be exactly zero (inf otherwise)."""
    d = (out.double() - ref.double()).norm(dim=1)
    n = ref.double().norm(dim=1)
    return torch.where(n > 0, d / n.clamp_min(1e-300), torch.where(d > 0, torch.full_like(d, float("inf")), d))


def _gate(label: str, out: torch.Tensor, ref: torch.Tensor, *, blocks: int = 0) -> str:
    """Raises unless out is finite and within the batch and row bounds (blocks > 0: and every expert block's)."""
    if not bool(torch.isfinite(out.float()).all()):
        raise RuntimeError(f"self-test {label}: non-finite output")
    rel = _rel_l2(out, ref)
    row = float(_row_rel(out, ref).max())
    if not (rel < _SELFTEST_TOL and row < _ROW_TOL):
        raise RuntimeError(f"self-test {label}: rel L2 {rel:.3e} (tol {_SELFTEST_TOL}), worst row {row:.3e} "
                           f"(tol {_ROW_TOL}) vs the stock-boundary oracle")
    summary = f"{label}:{rel:.1e}/r{row:.1e}"
    if blocks:
        r = out.shape[0] // blocks
        per = [_rel_l2(out[e * r:(e + 1) * r], ref[e * r:(e + 1) * r]) for e in range(blocks)]
        worst = max(range(blocks), key=per.__getitem__)
        if not per[worst] < _EXPERT_TOL:
            raise RuntimeError(f"self-test {label}: local expert {worst} rel L2 {per[worst]:.3e} (tol {_EXPERT_TOL})")
        summary += f"/e{per[worst]:.1e}"
    return summary


def _gate_rows(label: str, out: torch.Tensor, ref: torch.Tensor) -> str:
    """A small batch (T < _SMALL_T_ROWS): finite and every row within _ROW_TOL; its aggregate is gated pooled."""
    if not bool(torch.isfinite(out.float()).all()):
        raise RuntimeError(f"self-test {label}: non-finite output")
    row = float(_row_rel(out, ref).max())
    if not row < _ROW_TOL:
        raise RuntimeError(f"self-test {label}: worst row {row:.3e} (tol {_ROW_TOL}) vs the stock-boundary oracle")
    return f"{label}:r{row:.1e}"


def _gate_pooled(outs: list, refs: list) -> str:
    """Round 8: the rows of every small batch pooled into one aggregate, gated at _POOLED_SMALL_TOL."""
    out, ref = torch.cat(outs), torch.cat(refs)
    rel = _rel_l2(out, ref)
    if not rel < _POOLED_SMALL_TOL:
        raise RuntimeError(f"self-test T<{_SMALL_T_ROWS} pooled ({out.shape[0]} rows): rel L2 {rel:.3e} (tol "
                           f"{_POOLED_SMALL_TOL}) vs the stock-boundary oracle")
    return f"T<{_SMALL_T_ROWS}x{out.shape[0]}:{rel:.1e}"


def _self_test(fast: FastMoe, layer, *, full: bool, deadline: Optional[float] = None) -> str:
    """Kernel vs the stock-boundary oracle on this layer's real weights; raises on any miss (the caller then
    keeps stock): mixed batches (batch and row bounds; below _SMALL_T_ROWS rows only, their rows pooled into one
    tighter aggregate), isolation batches (also per expert) and a batch without a local route (exact zeros)."""
    gs13, gs2 = fast.weights[2], fast.weights[5]
    eff = 1.0 + fast.weights[7].float()
    lo, n_glob, dev = fast.local_start, layer.global_num_experts, fast.device
    done, small_out, small_ref = [], [], []
    for t in (_FULL_SIZES if full else _LAYER_SIZES):
        x, ids, tw = _synthetic(t, n_glob, lo, 4242 + t, dev)
        if t == 128:
            local = ids - lo
            touched = int(torch.unique(local[(local >= 0) & (local < _LOCAL_EXPERTS)]).numel())
            if touched != _LOCAL_EXPERTS:
                raise RuntimeError(f"self-test T=128 routing touched {touched} of {_LOCAL_EXPERTS} local experts")
        ref = _reference(layer, x, ids, tw, gs13, gs2, eff, lo, deadline=deadline)
        out = _run(fast, x, ids, tw)
        if t < _SMALL_T_ROWS:
            done.append(_gate_rows(f"T{t}", out, ref))
            small_out.append(out)
            small_ref.append(ref)
        else:
            done.append(_gate(f"T{t}", out, ref))
    if small_out:
        done.append(_gate_pooled(small_out, small_ref))
    for t in _ISOLATION_SIZES:
        x, ids, tw = _isolation(t, n_glob, lo, 7000 + t, dev)
        ref = _reference(layer, x, ids, tw, gs13, gs2, eff, lo, deadline=deadline)
        done.append(_gate(f"iso{t}", _run(fast, x, ids, tw), ref, blocks=_LOCAL_EXPERTS))
    x, ids, tw = _synthetic(8, n_glob, lo, 999, dev)
    local = (ids >= lo) & (ids < lo + _LOCAL_EXPERTS)
    ids = torch.where(local, (ids + _LOCAL_EXPERTS) % n_glob, ids)
    if bool(((ids >= lo) & (ids < lo + _LOCAL_EXPERTS)).any()) or bool(_run(fast, x, ids, tw).float().abs().amax() != 0):
        raise RuntimeError("self-test: a batch without local routes did not return zeros")
    done.append("empty:0")
    if deadline is not None:
        _check_time(deadline, "self-test")
    return " ".join(done)


def _prepare(layer, *, group_size: int, deadline: float, where: str) -> Optional[FastMoe]:
    t0 = time.monotonic()
    if _GIVE_UP:
        raise RuntimeError(f"fast path disabled earlier in this process: {_GIVE_UP[0]}")
    reason = _check_layer(layer, group_size) or _check_serving_mode()
    norm_w = None if reason else _kernel_norm_weight(layer._modules["post_expert_norm"])
    if reason is None and norm_w is None:
        reason = "post_expert_norm gain is not exactly 1 + bf16(w')"
    if reason is not None:
        logger.warning("%s: stock Marlin (%s)", where, reason)
        return None
    s13, s2 = layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale
    prmt = bool(PRMT_SCALES and _scales_prmt_exact(s13, s2))
    sc6 = bool(prmt and SC6_WGS and _sc6_ok(s13, s2))
    defines = _kernel_defines(prmt=prmt, sc6=sc6)
    try:
        exts = tuple(_load_kernel(d, deadline) for d in defines)
    except Exception as exc:  # noqa: BLE001
        _GIVE_UP.append(f"extension build/load: {type(exc).__name__}: {exc}")
        raise
    t_build = time.monotonic() - t0
    dev = layer.gate_up_proj.device
    fast = FastMoe(weights=_build_weights(layer, sc6=sc6, norm_w=norm_w, sh=_shared(dev), deadline=deadline),
                   local_start=int(layer.local_expert_offset), defines=defines, exts=exts,
                   post_expert_norm=layer._modules["post_expert_norm"], device=dev)
    torch.cuda.synchronize(dev)
    _check_time(deadline, "repack")
    t_repack = time.monotonic() - t0 - t_build
    key = (dev.index, *defines)
    full = key not in _FULL_TEST_PASSED
    summary = _self_test(fast, layer, full=full, deadline=deadline)
    if full:
        _FULL_TEST_PASSED.add(key)
    torch.cuda.synchronize(dev)
    t_total = time.monotonic() - t0
    logger.info("%s: fast path, prmt=%d sc6=%d eager_done_a=%d/%d (chunks outside/inside %d..%d tokens) "
                "stock_rounding=%d, build %.1fs, repack %.2fs, test %.2fs, bank %.4f GiB, self-test %s", where, prmt,
                sc6, *_arm_a(), *_SMALL_T, _STOCK_DOUBLE_ROUNDING, t_build, t_repack, t_total - t_build - t_repack,
                _copy_gib(fast.weights), summary)
    return fast


def prepare_layer(layer, *, group_size: int) -> Optional[FastMoe]:
    """Build the WGS state for one experts layer from its checkpoint-layout tensors, or None.

    None means a precondition, the build, the self-test or the per-layer startup deadline failed; the caller
    then runs the stock Marlin repack on the untouched tensors. On success the caller frees the checkpoint-layout
    parameters (FastMoe owns the one permuted bank). Never raises; a call still blocked _HANG_GRACE_S after the
    deadline (a device hang) exits the process instead (_hang_exit)."""
    t0 = time.monotonic()
    try:
        where = f"[fast-moe {_VARIANT}] experts@{int(layer.local_expert_offset)}"
    except Exception:  # noqa: BLE001
        where = f"[fast-moe {_VARIANT}] experts@?"
    watchdog = threading.Timer(_LAYER_DEADLINE_S + _HANG_GRACE_S, _hang_exit, args=(where,))
    watchdog.daemon = True
    watchdog.start()
    try:
        return _prepare(layer, group_size=group_size, deadline=t0 + _LAYER_DEADLINE_S, where=where)
    except Exception as exc:  # noqa: BLE001
        if isinstance(exc, _StartupDeadline) and not _GIVE_UP:
            _GIVE_UP.append(f"{type(exc).__name__}: {exc}")
        logger.warning("%s: stock Marlin (%s: %s)", where, type(exc).__name__, exc)
        return None
    finally:
        watchdog.cancel()
