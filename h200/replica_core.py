"""Shared core of the H200 judge replica (judge_replica.py, profile_one.py, probe_gpu.py).

Mirrors the okc judge as far as it is documented (TASK.md "How a run is timed") and as far as it can be
reverse-engineered from okc profile JSONs (problems/*/profiles/*.json), verified on 2026-10-23:

  * one CUDA graph per shape, replayed on fresh inputs copied into its static input buffers
    (reference.generate_input keeps shapes fixed across seeds for exactly this reason);
  * every timed replay starts with a cold L2 (we read a buffer larger than L2 right before it) and is
    event-timed; a long spin kernel ("gate", the judge's replay_overhead.gate_ns ~ 300 us) runs first so the
    host has queued flush + events + graph launch before the GPU reaches them;
  * per repetition r: ratio_r = (sglang_r - ov) / (ours_r - ov); repetitions are paired (2i, 2i+1) with the
    order swapped (r even: ours first; r odd: SGLang first); a shape's speedup = median over pairs of
    sqrt(ratio_2i * ratio_2i+1)  [matches okc's paired_ratio exactly];
  * ov = 2 * one - two, where one/two are the same cold-L2 event timings of a graph holding 1 / 2 tiny
    kernels  [matches okc's replay_overhead.overhead_ns exactly];
  * shape time (ours) = (median(sglang runs) - ov) / speedup; a load's time is the weighted sum of its shapes;
    the problem speedup is the geometric mean over loads of SGLang load time / ours  [matches okc exactly];
  * repetitions per shape: the case's `repeats`, else reference.MAX_REPEATS, else 60 (as seen in okc JSONs).

Nothing here is imported by a submission. The reference may be imported here (tooling), never by a submission.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import re
import shutil
import statistics
import sys
import tempfile
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True  # importing problems/*/reference.py must not write .pyc into other tracks' dirs
H200_DIR = Path(__file__).resolve().parent
REPO = H200_DIR.parent

TRACKS = {
    "bf16": "",
    "attention": "problems/attention_decode",
    "moe": "problems/moe_w4a16",
    "decode": "problems/decode_layer",
    "prefill": "problems/prefill_layer",
}
PROBLEM_TO_TRACK = {
    "muse_bf16_proj": "bf16",
    "muse_attention_decode": "attention",
    "muse_moe_w4a16": "moe",
    "muse_decode_layer": "decode",
    "muse_prefill_layer": "prefill",
}
JUDGE_HW = {"hbm_bytes_per_s": 4.8e12, "bf16_dense_flops_per_s": 989e12}
# Measured on the judge (okc profile JSONs, 2026-10-23): medians over shapes.
JUDGE_FACTS = {
    "gpu": "NVIDIA H200", "sms": 132, "l2_mb": 60, "sm_clock_mhz": 1980, "mem_clock_mhz": 3201,
    "driver": "580.159.03", "one_ns": 5180.0, "two_ns": 6300.0, "overhead_ns": 4060.0, "gate_ns": 298800.0,
    "flush_512mb_us": 126.0, "copy_tbps": 4.33,
}
META_KEYS = ("load", "weight", "repeats", "seed")
DEFAULT_REPEATS = 60
# okc JSON `case` fields not shown in TASK.md: per-load repetition counts.
REPEATS_OVERRIDE = {"muse_decode_layer": {"decode 1": 60}, "muse_prefill_layer": {"*": 6}}

# Nearby shapes (robustness timing; the final review reruns "nearby" shapes). Taken from the tracks' harnesses.
NEARBY = {
    "muse_bf16_proj": [f"m {m}, layer {layer}" for m in (2, 4, 12, 24, 48, 64, 96, 192)
                       for layer in ("qkv_gate", "o", "pooler", "unpooler", "router")],
    "muse_attention_decode": [
        "batch 8, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, dist soft",
        "batch 8, ctx 80000, heads tp8, layer full, page 1, spread agentic, dist coherent",
        "batch 24, ctx 60000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist soft",
        "batch 48, ctx 40000, heads tp8, layer full, page 1, spread agentic, dist soft",
        "batch 2, ctx 120000, heads tp8, layer full, page 1, q_len 4, dist soft",
        "batch 16, ctx 80000, heads tp8, layer sliding, page 16, spread agentic, q_len 8, dist soft",
        "batch 16, ctx 30000, heads tp8, layer full, page 64, spread agentic, dist soft, kv_scale 0.015625",
        "batch 3, ctx 70000, heads dp, layer full, page 1, dist soft",
    ],
    "muse_moe_w4a16": [f"bs {bs}, sharding ep8" for bs in (2, 3, 12, 24, 64, 96, 192, 300, 512)]
                      + [f"bs {bs}, sharding ep8, dist skewed" for bs in (1, 16, 256)],
    "muse_decode_layer": [
        "batch 2, ctx 80000, layer sliding, page 1, dist soft",
        "batch 7, ctx 30000, layer full, page 1, spread agentic, dist soft",
        "batch 24, ctx 40000, layer sliding, page 1, spread agentic, dist soft",
        "batch 2, ctx 50000, layer full, page 1, q_len 8, dist soft",
        "batch 12, ctx 9000, layer sliding, page 64, q_len 8, spread agentic",
        "batch 40, ctx 4000, layer full, page 1, spread agentic, kv_scale 0.015625",
    ],
    "muse_prefill_layer": [
        "batch 1, ctx 2100, layer sliding, q_len 257, page 1, dist soft",
        "batch 2, ctx 3000, layer full, q_len 511, page 1, dist soft, spread agentic",
        "batch 1, ctx 1000, layer full, q_len 1000, page 64, kv_scale 0.015625",
        "batch 1, ctx 0, layer full, q_len 2048, page 1",
        "batch 1, ctx 40000, layer sliding, q_len 4096, page 1, dist soft",
        "batch 2, ctx 80000, layer full, q_len 753, page 1, dist soft",
    ],
}


# ------------------------------------------------------------------------------------------------ shapes / tasks
def _value(v: str):
    v = v.strip()
    for conv in (int, float):
        try:
            return conv(v)
        except ValueError:
            pass
    return v


def parse_shape(text: str) -> dict:
    """'batch 16, ctx 80000, heads tp8, layer full' -> {'batch': 16, 'ctx': 80000, 'heads': 'tp8', ...}."""
    case = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        key, _, val = part.partition(" ")
        case[key] = _value(val)
    return case


def case_label(case: dict) -> str:
    """okc's case label: sorted key=value, without seed / weight / repeats (load stays)."""
    return " ".join(f"{k}={case[k]}" for k in sorted(case)
                    if k not in ("seed", "weight", "repeats") and not k.startswith("_"))


def stable_seed(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16) % (2 ** 31 - 1)


def file_sha256(path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


class FieldsCache:
    """On-disk cache of reference.case_fields(case, weights) per (shape, input seed): decode/prefill compute the
    busiest 32-expert range of every input with the reference's front half, which costs a reference forward per
    repetition. The value only depends on the input (seed), the weights (fixed seed + router) and reference.py, so
    every later replica run in the session (tournaments, duels, nearby) reuses it and still gets the judge's
    per-input local_start. Keyed by problem, reference.py hash and router."""

    def __init__(self, problem: "Problem", router_key: str):
        d = Path(os.environ.get("OKC_FIELDS_CACHE", H200_DIR / "results" / "fields_cache"))
        ref_sha = (file_sha256(problem.pdir / "reference.py") or "noref")[:10]
        self.path = d / f"{problem.name}__{ref_sha}__{router_key}.json"
        self.data: dict = {}
        self.hits = self.misses = 0
        with contextlib.suppress(Exception):
            self.data = json.loads(self.path.read_text())

    @staticmethod
    def key(case: dict, seed: int) -> str:
        return f"{case_label(case)}#{int(seed)}"

    def get(self, case: dict, seed: int):
        v = self.data.get(self.key(case, seed))
        if v is None:
            self.misses += 1
        else:
            self.hits += 1
        return v

    def put(self, case: dict, seed: int, fields: dict):
        try:
            json.dumps(fields)
        except (TypeError, ValueError):
            return  # not JSON-able (tensors): do not cache
        self.data[self.key(case, seed)] = fields
        with contextlib.suppress(Exception):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            import fcntl
            with open(str(self.path) + ".lock", "w") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                cur = {}
                with contextlib.suppress(Exception):
                    cur = json.loads(self.path.read_text())
                cur.update(self.data)
                self.data = cur
                tmp = self.path.with_suffix(f".tmp{os.getpid()}")
                tmp.write_text(json.dumps(cur))
                tmp.replace(self.path)


def resolve_problem(arg: str) -> tuple[Path, str, str]:
    """Track name ('bf16', 'moe', ...), problem name ('muse_moe_w4a16') or a directory -> (dir, track, name)."""
    if arg in TRACKS:
        pdir = REPO / TRACKS[arg]
    elif arg in PROBLEM_TO_TRACK:
        pdir = REPO / TRACKS[PROBLEM_TO_TRACK[arg]]
    else:
        pdir = Path(arg).resolve()
        if pdir.is_file():
            pdir = pdir.parent
    task = pdir / "TASK.md"
    if not task.exists():
        raise SystemExit(f"no TASK.md in {pdir}")
    m = re.search(r"\(`(muse_\w+)`\)", task.read_text().splitlines()[0])
    name = m.group(1) if m else None
    if name is None:
        first = (pdir / "submission.py").read_text().splitlines()[0]
        name = first.split("problem=")[-1].strip()
    return pdir, PROBLEM_TO_TRACK.get(name, name), name


def parse_task(pdir: Path) -> dict:
    """Scored shapes (load, shape, weight) and the pre-timing tests from TASK.md."""
    text = (pdir / "TASK.md").read_text()
    scored = []
    row = re.compile(r"^\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*([\d.,]+)\s*µs\s*\|\s*$")
    for line in text.splitlines():
        m = row.match(line)
        if m:
            case = parse_shape(m.group(2))
            case["load"] = m.group(1)
            case["weight"] = int(m.group(3))
            case["_floor_us"] = float(m.group(4).replace(",", ""))
            scored.append(case)
    tests = []
    m = re.search(r"must pass these \d+ tests[^\n]*\n+```\n(.*?)\n```", text, re.S)
    if m:
        tests = [parse_shape(t) for t in m.group(1).splitlines() if t.strip()]
    return {"scored": scored, "tests": tests}


# ------------------------------------------------------------------------------------------------ data helpers
def clone_data(data):
    import torch
    if isinstance(data, torch.Tensor):
        return data.clone()
    if isinstance(data, dict):
        return {k: clone_data(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return type(data)(clone_data(v) for v in data)
    return data


def copy_inplace(dst, src):
    """Copy fresh inputs into a graph's static input buffers (same structure and shapes)."""
    import torch
    if isinstance(dst, torch.Tensor):
        if dst.shape != src.shape or dst.dtype != src.dtype:
            raise RuntimeError(f"fresh input changed shape/dtype: {tuple(dst.shape)} {dst.dtype} vs "
                               f"{tuple(src.shape)} {src.dtype}")
        dst.copy_(src)
    elif isinstance(dst, dict):
        for k in dst:
            copy_inplace(dst[k], src[k])
    elif isinstance(dst, (list, tuple)):
        for d, s in zip(dst, src):
            copy_inplace(d, s)


def nbytes(data) -> int:
    import torch
    if isinstance(data, torch.Tensor):
        return data.numel() * data.element_size()
    if isinstance(data, dict):
        return sum(nbytes(v) for v in data.values())
    if isinstance(data, (list, tuple)):
        return sum(nbytes(v) for v in data)
    return 0


# ------------------------------------------------------------------------------------------------ modules
def load_reference(pdir: Path):
    """Import the problem's reference.py (+ checks.py / nvfp4.py) under their own names."""
    for m in ("reference", "checks", "nvfp4"):
        sys.modules.pop(m, None)
    sys.path.insert(0, str(pdir))
    try:
        return importlib.import_module("reference")
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(str(pdir))


SUSPICIOUS = [
    (re.compile(r"^\s*(import|from)\s+reference\b", re.M), "imports reference (judge rejects)"),
    (re.compile(r"\bsubprocess\b|\bos\.system\(|\bPopen\("), "starts processes (judge rejects)"),
    # code, not prose: an import of a network module or a call into one (the English word "requests" in a docstring
    # of the judge-passed r2c files used to trip this)
    (re.compile(r"^\s*(import|from)\s+(requests|urllib\d?|socket|http\.client)\b|\b(socket\.socket|urllib\.request"
                r"|requests\.(get|post|put|Session))\(", re.M), "network access (judge rejects)"),
]


def lint_candidate(path: Path) -> list[str]:
    src = path.read_text(errors="replace")
    out = [msg for rx, msg in SUSPICIOUS if rx.search(src)]
    first = src.splitlines()[0] if src else ""
    if not first.startswith("# okc: problem="):
        out.append("first line is not '# okc: problem=...'")
    return out


def load_module(path: Path, modname: str, sandbox: Path | None):
    """Fresh import, as the judge does: the file is copied alone into a sandbox dir and imported as `modname`."""
    path = Path(path).resolve()
    src = path
    if sandbox is not None:
        sandbox.mkdir(parents=True, exist_ok=True)
        src = sandbox / f"{modname}.py"
        shutil.copyfile(path, src)
    sys.modules.pop(modname, None)
    spec = importlib.util.spec_from_file_location(modname, src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ problem adapter
class Problem:
    """Uniform access to one problem's reference: weights, inputs, checks, speed of light, shapes."""

    def __init__(self, arg: str, small_weights: bool = False, router_seed: int | None = None):
        self.pdir, self.track, self.name = resolve_problem(arg)
        self.ref = load_reference(self.pdir)
        self.task = parse_task(self.pdir)
        self.small_weights = small_weights
        self.router_seed = router_seed
        self.has_weights = hasattr(self.ref, "generate_weights")
        self.collect = getattr(self.ref, "collect", None)
        self.check_nargs = len(inspect.signature(self.ref.check_implementation).parameters)
        self.case_fields = getattr(self.ref, "case_fields", None)
        self.weights_fields = getattr(self.ref, "weights_fields", None)
        self.max_repeats = getattr(self.ref, "MAX_REPEATS", DEFAULT_REPEATS)
        self.use_fields_cache = True
        self.fields_cache: FieldsCache | None = None
        self.router_key = "default" if router_seed is None else f"rs{router_seed}"

    # shapes
    def repeats(self, case: dict) -> int:
        if "repeats" in case:
            return int(case["repeats"])
        ov = REPEATS_OVERRIDE.get(self.name, {})
        if case.get("load") in ov:
            return ov[case["load"]]
        if "*" in ov and not str(case.get("load", "")).startswith(("nearby", "adhoc")):
            return ov["*"]
        return int(self.max_repeats)

    def scored(self) -> list[dict]:
        return [dict(c) for c in self.task["scored"]]

    def tests(self) -> list[dict]:
        return [dict(c) for c in self.task["tests"]]

    def nearby(self) -> list[dict]:
        out = []
        for i, s in enumerate(NEARBY.get(self.name, [])):
            c = parse_shape(s) if isinstance(s, str) else dict(s)
            c["load"] = f"nearby {i}"
            c["weight"] = 1
            out.append(c)
        return out

    @staticmethod
    def kwargs(case: dict) -> dict:
        return {k: v for k, v in case.items() if k not in META_KEYS and not k.startswith("_")}

    def sol_ns(self, case: dict) -> float | None:
        if case.get("_floor_us"):  # TASK.md's floor column = the judge's bound (incl. hidden router_load fields)
            return float(case["_floor_us"]) * 1e3
        f = getattr(self.ref, "speed_of_light_ns", None)
        if f is None:
            return None
        try:
            return float(f(**self.kwargs(case), hw=JUDGE_HW))
        except Exception:  # noqa: BLE001
            return None

    # weights / inputs / checks
    def make_weights(self, cases: list[dict]):
        if not self.has_weights:
            return None
        ref = self.ref
        seed = ref.WEIGHTS_SEED
        saved = getattr(ref, "N_EXPERTS", None)
        if self.small_weights and self.name == "muse_moe_w4a16":
            ref.N_EXPERTS = 32  # only experts 0-31 are ever read under ep8 / busiest (see harness_local.py)
        try:
            sig = inspect.signature(ref.generate_weights).parameters
            if "router_seed" in sig:
                rs = self.router_seed
                w = ref.generate_weights(seed, router_seed=rs)
                if rs is None and self.weights_fields is not None:
                    fields = self.weights_fields(w, [dict(c) for c in cases], seed) or {}
                    if fields:
                        w = ref.generate_weights(seed, **fields)
                        self.router_key = "wf" + "_".join(f"{k}{v}" for k, v in sorted(fields.items()))
                return w
            return ref.generate_weights(seed)
        finally:
            if saved is not None:
                ref.N_EXPERTS = saved

    def _fields(self, case: dict, seed: int, weights) -> dict:
        """case_fields for this input, through the on-disk cache (identical values, computed once per session)."""
        kw = self.kwargs(case)
        kw["seed"] = int(seed)
        if not self.use_fields_cache:
            return self.case_fields(dict(kw), weights)
        if self.fields_cache is None:
            self.fields_cache = FieldsCache(self, self.router_key)
        v = self.fields_cache.get(case, seed)
        if v is None:
            v = self.case_fields(dict(kw), weights)
            self.fields_cache.put(case, seed, v)
        return dict(v)

    def make_input(self, case: dict, seed: int, weights=None, fields: dict | None = None):
        kw = self.kwargs(case)
        kw["seed"] = int(seed)
        if self.case_fields is not None:
            if fields is None:
                fields = self._fields(case, seed, weights)
            kw.update(fields)
        return self.ref.generate_input(**kw)

    def input_fields(self, case: dict, seed: int, weights) -> dict | None:
        if self.case_fields is None:
            return None
        kw = self.kwargs(case)
        kw["seed"] = int(seed)
        return self.case_fields(kw, weights)

    def check(self, pristine, out, static, weights):
        """pristine: the fresh input as generated (never run on); static: the buffers the kernel ran on."""
        if self.collect is not None:
            out = self.collect(static, out)
        args = (pristine, out) + ((weights,) if self.check_nargs >= 3 else ())
        ok, msg = self.ref.check_implementation(*args)
        return bool(ok), str(msg)


# ------------------------------------------------------------------------------------------------ implementation side
class Side:
    """One implementation under test (candidate, SGLang baseline or an incumbent), imported fresh."""

    def __init__(self, role: str, path: Path, modname: str, problem: Problem, weights, sandbox: Path | None,
                 clone_weights: bool = True):
        import torch
        self.role, self.path, self.problem = role, Path(path), problem
        t0 = time.time()
        self.mod = load_module(self.path, modname, sandbox)
        self.import_s = time.time() - t0
        self.state = None
        self.prepare_s = 0.0
        self.uses_state = problem.has_weights and hasattr(self.mod, "prepare")
        if self.uses_state:
            w = {k: v.clone() for k, v in weights.items()} if clone_weights else weights
            t0 = time.time()
            self.state = self.mod.prepare(w)
            torch.cuda.synchronize()
            self.prepare_s = time.time() - t0

    def call(self, data):
        if self.uses_state:
            return self.mod.kernel_fn(data, self.state)
        return self.mod.kernel_fn(data)


def capture(fn, warmup: int = 2):
    """Warm up on a side stream (JIT, autotune, workspace allocs), then capture one call as a CUDA graph."""
    import torch
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    torch.cuda.synchronize()
    return g, out


# ------------------------------------------------------------------------------------------------ timing
_FLUSH_KERNEL = None


def _flush_kernel():
    global _FLUSH_KERNEL
    if _FLUSH_KERNEL is None:
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def _replica_flush(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
                pid = tl.program_id(0)
                npg = tl.num_programs(0)
                acc = tl.zeros([BLOCK], dtype=tl.int32)
                for start in range(pid * BLOCK, n, npg * BLOCK):
                    offs = start + tl.arange(0, BLOCK)
                    acc += tl.load(x_ptr + offs, mask=offs < n, other=0)
                tl.store(out_ptr + pid, tl.sum(acc, axis=0))

            _FLUSH_KERNEL = _replica_flush
        except Exception:  # noqa: BLE001
            _FLUSH_KERNEL = False
    return _FLUSH_KERNEL


class Timer:
    """Judge-like replay timing: gate (spin) -> L2 flush (read a buffer > L2) -> event -> replay -> event."""

    def __init__(self, flush_mb: int = 512, gate_us: float = 300.0, order: str = "gate_flush", kind: str = "read"):
        import torch
        self.torch = torch
        props = torch.cuda.get_device_properties(0)
        self.sms = props.multi_processor_count
        n = flush_mb * (1 << 20) // 4
        self.buf = torch.ones(n, dtype=torch.int32, device="cuda")
        self.grid = self.sms * 4
        self.sink = torch.zeros(self.grid, dtype=torch.int32, device="cuda")
        self.kern = _flush_kernel()
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.flush()
        torch.cuda.synchronize()
        self.cycles_per_us = self._calibrate_sleep()
        self.gate_us = gate_us
        self.gate_cycles = int(gate_us * self.cycles_per_us)
        self.order = order  # "gate_flush" (flush right before the replay) or "flush_gate"
        self.kind = kind  # "read" (the judge: reads a buffer larger than L2) or "write" (GPU MODE eval.py: fill_)
        self._tiny = None

    def _calibrate_sleep(self) -> float:
        torch = self.torch
        torch.cuda._sleep(1000)
        torch.cuda.synchronize()
        best = None
        for _ in range(3):
            self.start.record()
            torch.cuda._sleep(1_000_000)
            self.end.record()
            self.end.synchronize()
            us = self.start.elapsed_time(self.end) * 1e3
            best = us if best is None else min(best, us)
        return 1_000_000 / max(best, 1e-3)

    def flush(self):
        if getattr(self, "kind", "read") == "write":
            self.buf.fill_(1)  # leaves dirty lines in L2 (write-back during the next kernel): sensitivity test only
            return
        if self.kern:
            self.kern[(self.grid,)](self.buf, self.sink, self.buf.numel(), BLOCK=2048, num_warps=8)
        else:
            self.torch.sum(self.buf, dtype=self.torch.int64)

    def time_graph(self, g, flush: bool = True, gate: bool = True) -> float:
        """One cold-L2 replay, event-timed (ns), as the judge's runs_ns."""
        torch = self.torch
        if flush and self.order == "flush_gate":
            self.flush()
        if gate and self.gate_cycles > 0:
            torch.cuda._sleep(self.gate_cycles)
        if flush and self.order != "flush_gate":
            self.flush()
        self.start.record()
        g.replay()
        self.end.record()
        self.end.synchronize()
        return self.start.elapsed_time(self.end) * 1e6

    def tiny_graphs(self):
        if self._tiny is None:
            torch = self.torch
            buf = torch.zeros(1, device="cuda")
            g1, _ = capture(lambda: buf.add_(1.0), warmup=1)

            def two():
                buf.add_(1.0)
                buf.add_(1.0)

            g2, _ = capture(two, warmup=1)
            self._tiny = (buf, g1, g2)
        return self._tiny

    def overhead(self, reps: int = 30, gate: bool = True) -> dict:
        """The judge's replay_overhead: one / two tiny-kernel graphs, overhead = 2 * one - two."""
        _, g1, g2 = self.tiny_graphs()
        for _ in range(2):
            self.time_graph(g1, gate=gate)
            self.time_graph(g2, gate=gate)
        a, b = [], []
        for i in range(reps):
            if i % 2 == 0:
                a.append(self.time_graph(g1, gate=gate))
                b.append(self.time_graph(g2, gate=gate))
            else:
                b.append(self.time_graph(g2, gate=gate))
                a.append(self.time_graph(g1, gate=gate))
        one, two = statistics.median(a), statistics.median(b)
        return {"one_ns": one, "two_ns": two, "overhead_ns": 2 * one - two}


# ------------------------------------------------------------------------------------------------ statistics
def pair_values(ratios: list[float]) -> list[float]:
    return [math.sqrt(ratios[2 * i] * ratios[2 * i + 1]) for i in range(len(ratios) // 2)
            if ratios[2 * i] > 0 and ratios[2 * i + 1] > 0]


def shape_stats(ours: list[float], base: list[float] | None, ov: float, paired: bool) -> dict:
    """Per-shape numbers in okc's vocabulary (all ns)."""
    o_med = statistics.median(ours)
    st = {"runs": len(ours), "median_raw_ns": o_med, "mean_ns": statistics.fmean(ours),
          "std_ns": statistics.stdev(ours) if len(ours) > 1 else 0.0, "best_ns": min(ours), "worst_ns": max(ours),
          "ours_net_ns": o_med - ov}
    if base:
        b_med = statistics.median(base)
        st["baseline_raw_ns"] = b_med
        st["baseline_ns"] = b_med - ov
        if paired and len(base) == len(ours):
            ratios = [(b - ov) / (o - ov) if (o - ov) > 0 else float("nan") for o, b in zip(ours, base)]
            pv = pair_values(ratios)
            st["ratios"] = ratios
            st["pairs"] = pv
            st["paired_ratio"] = statistics.median(pv) if pv else float("nan")
        else:
            st["paired_ratio"] = None
        st["speedup_of_medians"] = (b_med - ov) / (o_med - ov) if o_med - ov > 0 else float("nan")
        sp = st["paired_ratio"] if st.get("paired_ratio") else st["speedup_of_medians"]
        st["speedup"] = sp
        st["median_ns"] = st["baseline_ns"] / sp if sp and sp > 0 else float("nan")
    return st


def aggregate(shapes: list[dict], boot: int = 2000, seed: int = 0) -> dict:
    """Problem speedup = geo-mean over loads of (sum_w SGLang) / (sum_w ours); 95% bootstrap CI, >= +-1.5% (judge),
    plus the unfloored bootstrap CI (speedup_ci_raw) for paired duels."""
    usable = [s for s in shapes if s.get("baseline_ns") and s.get("median_ns") and s["median_ns"] == s["median_ns"]]
    if not usable or len(usable) != len(shapes):
        return {"speedup": None, "speedup_ci": None, "loads": {}, "note": "incomplete (missing baseline or failed shape)"}
    loads: dict[str, list[dict]] = {}
    for s in usable:
        loads.setdefault(s["case"].get("load", "?"), []).append(s)

    def total(shape_speedups):
        logs, base_tot = [], []
        for name, members in loads.items():
            b = sum(m["case"].get("weight", 1) * m["baseline_ns"] for m in members)
            o = sum(m["case"].get("weight", 1) * m["baseline_ns"] / shape_speedups[id(m)] for m in members)
            logs.append(math.log(b / o))
            base_tot.append(b)
        return math.exp(sum(logs) / len(logs)), base_tot

    point, base_tot = total({id(s): s["speedup"] for s in usable})
    per_load = {}
    for name, members in loads.items():
        b = sum(m["case"].get("weight", 1) * m["baseline_ns"] for m in members)
        o = sum(m["case"].get("weight", 1) * m["median_ns"] for m in members)
        per_load[name] = {"sglang_us": b / 1e3, "ours_us": o / 1e3, "speedup": b / o}
    lo = hi = None
    try:
        import random
        rng = random.Random(seed)
        vals = []
        for _ in range(boot):
            sp = {}
            for s in usable:
                pv = s.get("pairs")
                if pv:
                    sp[id(s)] = statistics.median(rng.choices(pv, k=len(pv)))
                else:  # unpaired (cached / stand-in baseline): resample our runs (and cached baseline runs)
                    o = statistics.median(rng.choices(s["_ours_runs"], k=len(s["_ours_runs"]))) - s["_ov"]
                    br = s.get("_base_runs")
                    b = (statistics.median(rng.choices(br, k=len(br))) - s["_base_ov"]) if br else s["baseline_ns"]
                    sp[id(s)] = b / o if o > 0 else s["speedup"]
            vals.append(total(sp)[0])
        vals.sort()
        lo, hi = vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]
        raw = [lo, hi]
        lo, hi = min(lo, point * 0.985), max(hi, point * 1.015)
    except Exception:  # noqa: BLE001
        lo, hi = point * 0.985, point * 1.015
        raw = None
    geo_base = math.exp(sum(math.log(b) for b in base_tot) / len(base_tot))
    # speedup_ci = the judge's CI (bootstrap, floored at +-1.5%: what okc prints). speedup_ci_raw = the same bootstrap
    # without the floor: the within-session noise of a paired --vs duel. Duel rules ("CI low > 1.000") read the raw CI,
    # otherwise any real gain below ~+1.5% could never be confirmed.
    return {"speedup": point, "speedup_ci": [lo, hi], "speedup_ci_raw": raw, "loads": per_load,
            "score_us_approx": geo_base / point / 1e3}


# ------------------------------------------------------------------------------------------------ okc profiles
def load_okc_profile(path: Path) -> dict:
    """label -> {sglang_ns, yours_ns, speedup, case?} from an okc profile .json (preferred) or .txt."""
    path = Path(path)
    out = {"path": str(path), "shapes": {}, "summary": {}}
    if path.suffix == ".json":
        d = json.loads(path.read_text())
        out["summary"] = d.get("summary", {})
        out["submission"] = d.get("submission")
        out["job_id"] = d.get("job_id")
        for b in d.get("benchmarks", []):
            lab = case_label(b["case"])
            ov = (b.get("replay_overhead") or {}).get("overhead_ns") or 0.0
            out["shapes"][lab] = {"sglang_ns": b.get("baseline_ns"), "yours_ns": b.get("median_ns"),
                                  # like-for-like with the replica's ours_net_ns: median of our raw runs - overhead
                                  "yours_net_ns": (b["median_raw_ns"] - ov) if b.get("median_raw_ns") else None,
                                  "speedup": b.get("speedup"), "case": b["case"], "runs": b.get("runs"),
                                  "overhead_ns": (b.get("replay_overhead") or {}).get("overhead_ns"),
                                  "one_ns": (b.get("replay_overhead") or {}).get("one_ns"),
                                  "two_ns": (b.get("replay_overhead") or {}).get("two_ns")}
        return out
    txt = path.read_text()
    m = re.search(r"^speedup\s+([\d.]+)", txt, re.M)
    if m:
        out["summary"]["speedup"] = float(m.group(1))
    rx = re.compile(r"^(?P<case>\S.*?)\s+(?P<sgl>[\d,.]+)\s+(?P<yours>[\d,.]+)\s+(?P<sp>[\d.]+)x\s+(?P<sol>[\d,.]+)\s*$")
    in_table = False
    for line in txt.splitlines():
        if line.startswith("case "):
            in_table = True
            continue
        if in_table:
            if not line.strip():
                break
            mm = rx.match(line)
            if mm:
                f = lambda s: float(s.replace(",", ""))  # noqa: E731
                out["shapes"][mm.group("case").strip()] = {"sglang_ns": f(mm.group("sgl")) * 1e3,
                                                           "yours_ns": f(mm.group("yours")) * 1e3,
                                                           "speedup": float(mm.group("sp"))}
    return out


def find_profile(spec: str | None, candidate: Path, pdir: Path) -> Path | None:
    """--compare: an explicit path, a ';'-separated list of globs (first match, newest), or 'auto':
    <cand dir>/profiles/<stem>.*.json, then <problem dir>/profiles/<stem>.*.json."""
    if not spec:
        return None
    pats = []
    if spec == "auto":
        stem = Path(candidate).stem
        pats = [str(Path(candidate).parent / "profiles" / f"{stem}.*.json"), str(pdir / "profiles" / f"{stem}.*.json")]
    else:
        pats = [p.strip() for p in spec.split(";") if p.strip()]
    import glob
    for p in pats:
        p = p if os.path.isabs(p) else str(REPO / p)
        hits = sorted(glob.glob(p), key=os.path.getmtime, reverse=True)
        if hits:
            return Path(hits[0])
    return None


# ------------------------------------------------------------------------------------------------ env
def gpu_env() -> dict:
    import torch
    p = torch.cuda.get_device_properties(0)
    env = {"gpu": p.name, "sms": p.multi_processor_count, "mem_gb": round(p.total_memory / 2 ** 30, 1),
           "cc": f"{p.major}.{p.minor}", "torch": torch.__version__, "cuda": torch.version.cuda}
    l2 = getattr(p, "L2_cache_size", None)
    if l2:
        env["l2_mb"] = round(l2 / 2 ** 20, 1)
    with contextlib.suppress(Exception):
        import triton
        env["triton"] = triton.__version__
    env["is_h200_nvl"] = "H200" in p.name and "NVL" in p.name
    env["is_h200"] = "H200" in p.name and not env["is_h200_nvl"]  # the judge is an H200 SXM; NVL clocks/power differ
    env["is_hopper"] = p.major == 9
    return env


def fmt_exc(e: BaseException, limit: int = 600) -> str:
    tb = "".join(traceback.format_exception_only(type(e), e)).strip()
    return tb[:limit]


def sandbox_dir(prefix: str) -> Path:
    """Fresh temp dir for the candidate copy (and --cold-cache compile caches); removed at interpreter exit."""
    import atexit
    d = Path(tempfile.mkdtemp(prefix=prefix))
    atexit.register(shutil.rmtree, d, True)
    return d
