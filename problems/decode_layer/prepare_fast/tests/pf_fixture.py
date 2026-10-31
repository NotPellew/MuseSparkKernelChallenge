"""CPU fixtures for the prepare_fast tests: the candidate's REAL prepare / build / consumer source (extracted with
`ast`, never imported as a module) running against a fake torch, a fake `load_inline` and recording stubs for every
GPU step. No GPU module, no CUDA, no nvcc, no torch import.

What is real: prepare()/_prepare_body, _PrepBudget, _prep_receipt, the v18 prepare chain, bfp_prepare's caller, the
cuBLASLt / gld / qbig / olayer / rl consumers and builders, _att7, the moe build selection (_moe_get / _ma_ext) and
bfp__get_ext, plus the scheduler block of the patched files. What is a recorder: every other step (weight packing,
sweeps, checks, warm-ups, the Marlin bank).
"""
import ast
import hashlib
import os
import sys
import threading
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PF = os.path.dirname(HERE)
sys.path.insert(0, PF)
from pf_extract import Src, closure, md5  # noqa: E402
import pf_patch  # noqa: E402

REPO = os.environ.get("PF_REPO") or os.path.abspath(os.path.join(PF, "..", "..", ".."))
RNX2 = os.path.join(REPO, "problems/decode_layer/stack/stack10r/cand_stack10rnx2.py")
RNX2W = os.path.join(REPO, "problems/decode_layer/stack/stack10r/cand_stack10rnx2w.py")

STDLIB_OK = {"os", "sys", "re", "math", "json", "hashlib", "time", "threading", "itertools", "functools", "collections",
             "contextlib", "dataclasses", "typing", "struct", "zlib", "base64", "inspect", "ast", "textwrap"}


# ------------------------------------------------------------------------------------------------ fake objects
class Fake:
    """Absorbs any attribute / call / operator and returns another Fake (a stand-in for a tensor or module)."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Fake()

    def __call__(self, *a, **k):
        return Fake()

    def __getitem__(self, i):
        return Fake()

    def __setitem__(self, i, v):
        pass

    def __iter__(self):
        return iter(())

    def __len__(self):
        return 0

    def __bool__(self):
        return True

    def __float__(self):
        return 0.0

    def __int__(self):
        return 0

    def __index__(self):
        return 0

    def __lt__(self, o):
        return True

    __le__ = __gt__ = __ge__ = __lt__

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


for _op in ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "matmul", "and", "or", "xor", "lshift", "rshift"):
    for _pre in ("", "r"):
        setattr(Fake, f"__{_pre}{_op}__", lambda self, o: Fake())
Fake.__neg__ = Fake.__invert__ = Fake.__abs__ = lambda self: Fake()


class FakeDevice:
    def __init__(self, index):
        self.type, self.index = "cuda", index

    def __repr__(self):
        return f"cuda:{self.index}"


class FakeTensor(Fake):
    """Carries only what the gates read: shape, dtype, device, is_cuda."""

    def __init__(self, shape, dtype, device, is_cuda=True):
        self.shape, self.dtype, self.device, self.is_cuda = tuple(shape), dtype, device, is_cuda

    def _same(self, *a, **k):
        return FakeTensor(self.shape, self.dtype, self.device, self.is_cuda)

    clone = detach = contiguous = _same

    def float(self):
        return FakeTensor(self.shape, "float32", self.device, self.is_cuda)

    def to(self, *a, **k):
        return FakeTensor(self.shape, "bfloat16", self.device, self.is_cuda)


class FakeCuda:
    def __init__(self, caps, default_dev=0):
        self._tls = threading.local()
        self.caps = caps   # {device index: (major, minor)}
        self.default_dev = default_dev
        self.names = {}
        self.synchronizes = 0

    def current_device(self):
        st = getattr(self._tls, "stack", None)
        return st[-1] if st else self.default_dev

    def device(self, dev):
        cuda = self
        idx = dev.index if isinstance(dev, FakeDevice) else int(dev)

        class _Ctx:
            def __enter__(s):
                if not hasattr(cuda._tls, "stack"):
                    cuda._tls.stack = []
                cuda._tls.stack.append(idx)

            def __exit__(s, *a):
                cuda._tls.stack.pop()
        return _Ctx()

    def _idx(self, dev):
        if dev is None:
            return self.current_device()
        return dev.index if isinstance(dev, FakeDevice) else int(dev)

    def get_device_capability(self, dev=None):
        return self.caps.get(self._idx(dev), (12, 0))

    def get_device_properties(self, dev=None):
        cap = self.get_device_capability(dev)
        return types.SimpleNamespace(major=cap[0], minor=cap[1], multi_processor_count=132)

    def get_device_name(self, dev=None):
        i = self._idx(dev)
        if i in self.names:
            return self.names[i]
        return "NVIDIA H200" if self.get_device_capability(dev) == (9, 0) else "NVIDIA GeForce RTX 5070 Ti"

    def synchronize(self, *a, **k):
        self.synchronizes += 1

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Fake()


class FakeTorch(Fake):
    bfloat16, float32, float16, float64, int32, int64, int16, uint8 = ("bfloat16", "float32", "float16", "float64",
                                                                    "int32", "int64", "int16", "uint8")

    def __init__(self, cuda):
        self.cuda = cuda


class Hub:
    """Shared by one scenario run: orders events, gates / fails individual loads, records identities."""

    def __init__(self):
        self.lock = threading.Lock()
        self.seq = 0
        self.events = []        # (seq, kind, info dict)
        self.gates = {}         # tag -> Event: a load blocks until it is set
        self.started = {}       # tag -> Event set when the load begins
        self.fail = {}          # tag -> Exception raised by that load
        self.tagger = lambda name: name
        self.cur = 0
        self.peak = 0
        self.loads = []         # identity records, in call order
        self.hooks = {}         # step name -> callable run when the recorder step is called
        self.on_load = {}       # tag -> callable run when that load begins (before its gate)
        self.step_results = {}  # step name -> value / callable(args) for the recorder
        self.safety_s = 60.0    # a gate nobody opens fails the test instead of hanging it

    def log(self, kind, **info):
        with self.lock:
            self.seq += 1
            self.events.append((self.seq, kind, info))
            return self.seq

    def event(self, tag, table):
        with self.lock:
            return table.setdefault(tag, threading.Event())


def _src_md5(s):
    if s is None:
        return None
    if isinstance(s, (list, tuple)):
        return [md5(x) for x in s]
    return md5(s)


def make_load_inline(hub, cuda, env):
    def load_inline(*args, **kw):
        names = ["name", "cpp_sources", "cuda_sources", "functions", "extra_cflags", "extra_cuda_cflags", "extra_ldflags"]
        kw = dict(zip(names, args), **kw)
        name = kw["name"]
        tag = hub.tagger(name)
        rec = {"name": name, "tag": tag, "cpp_md5": _src_md5(kw.get("cpp_sources")), "cuda_md5": _src_md5(kw.get("cuda_sources")),
               "functions": kw.get("functions"), "extra_cflags": kw.get("extra_cflags"),
               "extra_cuda_cflags": kw.get("extra_cuda_cflags"), "extra_ldflags": kw.get("extra_ldflags"),
               "other": {k: v for k, v in kw.items() if k not in names},
               "env_arch": env.get("TORCH_CUDA_ARCH_LIST"), "thread": threading.current_thread().name,
               "cur_dev": cuda.current_device()}
        with hub.lock:
            hub.cur += 1
            hub.peak = max(hub.peak, hub.cur)
        rec["start_seq"] = hub.log("load_start", tag=tag, thread=rec["thread"])
        hub.event(tag, hub.started).set()
        if tag in hub.on_load:
            hub.on_load[tag]()
        gate = hub.event(tag, hub.gates) if tag in hub.gates else None
        try:
            if gate is not None and not gate.wait(hub.safety_s):
                raise TimeoutError(f"gate {tag} never opened")
            if tag in hub.fail:
                raise hub.fail[tag]
            rec["env_arch_end"] = env.get("TORCH_CUDA_ARCH_LIST")
            return FakeExt(name)
        finally:
            with hub.lock:
                hub.cur -= 1
            rec["end_seq"] = hub.log("load_end", tag=tag, thread=rec["thread"])
            with hub.lock:
                hub.loads.append(rec)
    return load_inline


class FakeExt(Fake):
    def __init__(self, name):
        self.__dict__["_name"] = name

    def version(self):
        return 130101


# ------------------------------------------------------------------------------------------------ namespace
FAKE_STEPS = (   # every GPU step prepare calls that is not under test: recorders
    "_ma_prepare", "_np_moe_sweep", "_marlin_bank", "_tune", "_np_pr_check", "_np_moe_check", "_np_rr_check",
    "_np_o1_check", "_np_o1_static", "_np_warm", "_np_attn_selftest", "_check_guards", "_sgl_jit_probe",
    "_ma_scales_prmt_exact", "bfp_prepare", "_np2_v18_run", "run_olayer_candidate", "tt_v14_qkv_run_qbig_candidate",
    "tt_v14_qkv_qbig_pack", "tt_v10_tune_pack_weight", "pack_olayer", "bfp_kernel_fn", "_bfp_gemm", "bfp_fused_pooler_router")
REAL_ROOTS = ("prepare", "_prepare_body", "_PrepBudget", "_prep_receipt", "_np2_v18_prepare", "_np2b_v18_prepare",
              "_np2_v18_load", "_gld_lt_prepare", "_gld_lt_build", "_bfp_prepare", "tt_lt_prepare_cublaslt",
              "tt_lt__lt_state", "tt_lt__lt_plan", "prepare_olayer", "prepare_olayer_candidates", "prepare_v10_tune",
              "tt_v14_qkv_prepare_qkvbig", "tt_v14_qkv_prepare_qbig_candidates", "_att7", "_moe", "_moe_tiny",
              "_moe_tiny2", "_moe_mid", "bfp__get_ext", "tt_lt__lt_build", "build_olayer", "tt_v14_qkv_build_qkv",
              "tt_v10_tune_build_rl", "GLD_LT_PR", "GLD_LT_VERSION", "GLD_LT_S", "NP2_V18_TOL", "_NP2_V18_LAYERS",
              "NP2_V18_S", "tt_lt__LT_WORKSPACE_BYTES", "tt_lt__LT_LAYERS", "OLAYER_NEARBY_CONFIGS", "_pf_wait")


class Variant:
    """One candidate text (base or patched) plus the machinery to build a fresh fake namespace from it."""

    def __init__(self, label, text, workers=None):
        self.label = label
        self.src = Src(text, label)

    def namespace(self, hub, caps, *, overrides=None, env=None, sfx=(), step_behaviour=None):
        src = self.src
        env = os.environ if env is None else env
        cuda = FakeCuda(caps)
        ns = {"__name__": "pf_fixture_cand", "torch": FakeTorch(cuda), "load_inline": make_load_inline(hub, cuda, env),
              "Weights": dict}
        for n in src.tree.body:   # stdlib imports exactly as the file writes them
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                root = (n.names[0].name if isinstance(n, ast.Import) else (n.module or "")).split(".")[0]
                if root in STDLIB_OK:
                    exec(compile(ast.Module([n], []), "<imp>", "exec"), ns)
        roots = [r for r in REAL_ROOTS if src.tops(r)]
        nodes, _ = closure(src, roots, stubs=set(FAKE_STEPS) | {"torch", "load_inline", "Weights", "triton", "tl"}, stop=())
        patched_block = any(src.tops("_PfSched"))
        for nd in nodes:
            if isinstance(nd, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(nd, ast.Assign):   # constants whose value needs a GPU module become fakes
                try:
                    exec(compile(ast.Module([nd], []), "<c>", "exec"), ns)
                except Exception:   # noqa: BLE001
                    for t in nd.targets:
                        if isinstance(t, ast.Name):
                            ns[t.id] = Fake()
                continue
            exec(compile(ast.Module([nd], []), "<node>", "exec"), ns)
        # the scheduler block's own top-level statements (assignments / defs) come with its names, via the closure of
        # prepare; make sure the whole block is present
        if patched_block:
            for nd in src.tree.body:
                names = src.node_names(nd)
                if names and (names[0].startswith("_Pf") or names[0].startswith("_pf") or names[0].startswith("PF_")
                              or names[0].startswith("_PF")):
                    exec(compile(ast.Module([nd], []), "<pfblock>", "exec"), ns)
        for k, v in (overrides or {}).items():
            ns[k] = v
        # recorders
        sb = dict(step_behaviour or {})
        sb.setdefault("_sgl_jit_probe", {"state": "warm", "detail": {}, "s": 0.0})   # the base's healthy judge state
        sb.setdefault("_np_o1_static", False)
        sb.setdefault("bfp_prepare", lambda w5: (ns["bfp__get_ext"](), {"fake_bfp_state": True})[1])   # the real call order: bfp_prepare builds first
        for nm in FAKE_STEPS:
            ns[nm] = _recorder(nm, hub, ns, sb)
        ns["_ma_scales_prmt_exact"] = lambda a, b: bool(sfx)
        ns["_MA_SFX_IF_PRMT"] = tuple(sfx) if sfx else ns.get("_MA_SFX_IF_PRMT", ())
        # unresolved free globals of the real functions become recorders (reported, never silent)
        unresolved = set()
        import builtins
        for fn in [v for v in ns.values() if isinstance(v, types.FunctionType) and v.__globals__ is ns]:
            for nm in global_loads(fn.__code__):
                if nm not in ns and not hasattr(builtins, nm):
                    unresolved.add(nm)
        for nm in sorted(unresolved):
            ns[nm] = _recorder(nm, hub, ns, sb)
        ns["__unresolved__"] = sorted(unresolved)
        ns["__cuda__"] = cuda
        return ns


def global_loads(code):
    import dis
    out = set()
    for ins in dis.get_instructions(code):
        if ins.opname in ("LOAD_GLOBAL", "LOAD_NAME"):
            out.add(ins.argval)
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            out |= global_loads(c)
    return out


class FakeModules:
    """sys.modules entries for the function-local imports (torch.utils.cpp_extension.load_inline, sglang, sgl_kernel)."""
    NAMES = ("torch", "torch.utils", "torch.utils.cpp_extension", "sglang", "sglang.srt", "sglang.srt.layers",
             "sglang.srt.layers.quantization", "sglang.srt.layers.quantization.unquant", "sgl_kernel", "sgl_kernel.flash_attn")

    class _Mod(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return Fake()

    def __init__(self, ns):
        self.ns, self.saved = ns, {}

    def __enter__(self):
        for n in self.NAMES:
            self.saved[n] = sys.modules.get(n)
            m = self._Mod(n)
            m.__path__ = []
            sys.modules[n] = m
        sys.modules["torch.utils.cpp_extension"].load_inline = self.ns["load_inline"]
        sys.modules["torch"].cuda = self.ns["torch"].cuda
        return self

    def __exit__(self, *a):
        for n, old in self.saved.items():
            if old is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = old
        return False


def _recorder(name, hub, ns, behaviour):
    def rec(*args, **kw):
        hub.log("step", step=name, thread=threading.current_thread().name)
        hook = hub.hooks.get(name)
        if hook is not None:
            hook(*args, **kw)
        b = behaviour.get(name)
        if b is not None:
            return b(*args, **kw) if callable(b) else b
        return Fake()
    rec.__name__ = name
    return rec


def make_weights(dev_index=3, cap_ok=True):
    dev = FakeDevice(dev_index)
    bf = "bfloat16"
    shapes = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096),
              "router": (256, 8192)}
    w = {k: FakeTensor(s, bf, dev) for k, s in shapes.items()}
    for k in ("attn_residual_gate", "ffn_residual_gate", "pre_ffn_norm", "pre_expert_norm", "post_expert_norm",
              "post_ffn_norm", "next_pre_attn_norm", "router_bias", "w13", "w2", "w13_sf", "w2_sf", "w13_gs", "w2_gs"):
        w[k] = FakeTensor((8,), bf, dev)
    return w


class Run:
    """prepare() on its own thread so a test can steer gates from outside, deterministically."""

    def __init__(self, ns, weights):
        self.ns, self.weights = ns, weights
        self.result, self.exc = None, None
        self.done = threading.Event()
        self.end_seq = None
        self.thread = threading.Thread(target=self._go, name="pf-test-prepare")

    def _go(self):
        hub = self.ns["__hub__"]
        try:
            with FakeModules(self.ns):
                self.result = self.ns["prepare"](self.weights)
        except BaseException as ex:  # noqa: BLE001
            self.exc = ex
        finally:
            self.end_seq = hub.log("prepare_returned")
            self.done.set()

    def start(self):
        self.thread.start()
        return self

    def join(self, timeout=60.0):
        if not self.done.wait(timeout):
            raise TimeoutError("prepare did not finish")
        self.thread.join(5.0)
        return self


def tagger_for(variant, sfx=()):
    """name -> short tag (att7 / moe kinds / bfp / lt / gld / qbig / olayer / rl), from the real name generation."""
    hub = Hub()
    ns = variant.namespace(hub, {0: (9, 0)}, env={}, sfx=sfx)
    ns["_MA_SFX"] = tuple(sfx)
    kinds = {}
    with FakeModules(ns):
        for kind, fn in (("moe_main", "_moe"), ("moe_tiny", "_moe_tiny"), ("moe_tiny2", "_moe_tiny2"), ("moe_mid", "_moe_mid")):
            n0 = len(hub.loads)
            try:
                ns[fn]()
            except Exception:   # noqa: BLE001
                pass
            if len(hub.loads) > n0:
                kinds[hub.loads[-1]["name"]] = kind

    def tag(name):
        if "muse_att" in name:
            return "att7"
        if name in kinds:
            return kinds[name]
        for key, t in (("bf16proj", "bfp"), ("muse_cublaslt", "lt"), ("gld_cublaslt", "gld"), ("qbig_", "qbig"),
                       ("olayer_", "olayer"), ("rl_", "rl")):
            if key in name:
                return t
        return name
    return tag


FIRST_BATCH_TAGS = ("att7", "moe_main", "moe_tiny", "moe_tiny2", "moe_mid")
ALL_TAGS = FIRST_BATCH_TAGS + ("bfp", "lt", "gld", "qbig", "olayer", "rl")


def run_prepare(variant, *, hub=None, caps=None, dev_index=3, overrides=None, env=None, sfx=(), step_behaviour=None,
                start=True, weights_mod=None, tag=True, names=None):
    hub = hub or Hub()
    caps = {dev_index: (9, 0)} if caps is None else caps
    env = os.environ if env is None else env
    ns = variant.namespace(hub, caps, overrides=overrides, env=env, sfx=sfx, step_behaviour=step_behaviour)
    ns["__hub__"] = hub
    ns["__env__"] = env
    if tag:
        hub.tagger = tagger_for(variant, sfx)
    w = make_weights(dev_index)
    if weights_mod:
        weights_mod(w)
    if names:
        ns["__cuda__"].names.update(names)
    run = Run(ns, w)
    run.hub, run.env, run.cuda = hub, env, ns["__cuda__"]
    return run.start() if start else run
