#!/usr/bin/env python3
"""v26 stage 3 extension (PREREG_m0e.md section 0.X; serving/m0e_v2e_20261114/DECISION_fable.md section 4): one stage per
fresh process, inside the judge image, in the stage 3 container, after Part B (box/run_m0e.sh ext_part).

  python3 -u v2e_probe.py STAGE --out DIR --budget-s S [--order L,G,L2] [--config dryrun.json]

  stock   (the 297e54fd stock tree) writes every input once (x per T; ids / tw per item, T and routing set), the stock
          Marlin outputs M of the numerics cases, and times M as CUDA-graph replays (arm M, report only)
  num     (this job's patched tree) numerics N1-N5, the dispatch record of S3, the breakable-graph checks B1 / B2, the
          soak K1, the all-local call K2 and the memory rule M1, against the stock stage's M outputs
  time    (patched) one timing block, arms in the given order: L (v2d's chunk loop, CUDA-graph replay), L2 (L of a second
          load of the same item: the A/A arm), G (regrouping: a replay of a real BreakableCUDAGraphCapture of
          [captured copy -> the eager node -> captured copy]) and Ge (G called eagerly, a sync on each side; report only)
  nsys    (patched, run under nsys) L and G interleaved at T = 8,192 and 16,384 on U and S, in NVTX ranges; report only

Records are RAW: launch row counts, per-route counts, FP64 sums of squares of differences and of the reference, per
token maxima, bit-mismatch counts, CUDA-event milliseconds, memory counters, md5s of every input as written and as
read. box/v2e_score.py derives every value from them. Positions and statistics only: no weight value.
The v2e entry points are reached only through the class V2E below (DECISION_fable.md section 3 names).
Exit: 0 the JSON was written (whatever happened), 4 crash (JSON with the error).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import logging
import os
import sys
import time
import traceback
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
M0E = HERE.parent
REPO = M0E.parents[1]
MAN = M0E / "manifest"
RP_PATH, RP_MD5 = HERE / "realprobe_297e54fd.py", "7fc77198f37dc4e05bfd56ea1f7cc99b"
DEV = os.environ.get("M0E_DEVICE", "cuda")
H, TOP_K, N_LOCAL, N_GLOBAL = 4096, 8, 32, 256
CHUNK, JOB = 384, 64
# ---- the sealed configuration (PREREG section 0.X); tests/v2e_dryrun_local.py may shrink it through --config only
CFG = {
    "shapes": [753, 3012, 4096, 6144, 8192, 8704, 12288, 16384],
    "sets": ["U", "S", "R"],
    "num_shapes": [8192, 16384], "num_sets": ["U", "S"],
    "dispatch_shapes": [753, 3012, 4096, 6144, 8192, 8704, 12288, 16384],
    "warm": 2, "reps": 7, "b_replays": 200, "b_shapes": [8192, 16384],
    "k1": [[8192, 2000], [16384, 300]], "k2_T": 16384, "m1_T": 16384,
    "nsys_shapes": [8192, 16384], "nsys_sets": ["U", "S"], "nsys_reps": 5,
    "items": None,          # None: manifest/items_ext.json
    "standin": None,        # the local dry run's stand-in module (tests/standin_v2e.py); never set on the box
}
# Set S: the prefill board's judge-like per-expert route counts at T = 16,384 (problems/prefill_layer/NOTES.md:322-325),
# scaled to T, on 16 of the rank's 32 local experts (a seeded permutation picks which)
S_COUNTS_16384 = [11059, 3799, 3496, 1748, 1004, 727, 268, 216, 83, 50, 25, 24, 19, 12, 2, 1]
SEED = 20261114


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(p: Path, v):
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(v, default=str))
    t.replace(p)


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def load_rp():
    if md5b(RP_PATH.read_bytes()) != RP_MD5:
        raise SystemExit(f"PIN MISMATCH {RP_PATH}")
    spec = importlib.util.spec_from_file_location("realprobe", RP_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["realprobe"] = mod
    spec.loader.exec_module(mod)
    return mod


def items():
    return CFG["items"] or json.loads((MAN / "items_ext.json").read_text())["items"]


def special():
    d = json.loads((MAN / "items_ext.json").read_text())
    return d["k_item"], d["nsys_item"]


def work() -> Path:
    w = Path(os.environ.get("V2E_WORK", "/tmp/v2e_work"))
    w.mkdir(parents=True, exist_ok=True)
    return w


class Scratch:
    """Two fetcher outputs: stage 3's (RP_SCRATCH, manifest/fetch_plan.json) and the extension's (RP_EXT_SCRATCH,
    manifest/fetch_plan_ext.json). An id is read from the plan that lists it."""

    def __init__(self):
        self.where = {}
        for env, plan in (("RP_SCRATCH", "fetch_plan.json"), ("RP_EXT_SCRATCH", "fetch_plan_ext.json")):
            d = Path(os.environ.get(env, "/nonexistent"))
            for it in json.loads((MAN / plan).read_text())["items"]:
                self.where[it["id"]] = (d, it)

    def load(self, iid: str, device=None):
        import torch

        d, it = self.where[iid]
        p, n = d / f"{iid}.bin", it["end"] - it["start"]
        if p.stat().st_size != n:
            raise RuntimeError(f"{iid}: {p.stat().st_size} B on disk != planned {n}")
        dt = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32, "BF16": torch.bfloat16}[it["dtype"]]
        t = torch.from_file(str(p), shared=False, size=n, dtype=torch.uint8).view(dt).reshape(it["shape"])
        return t.to(device) if device is not None else t


@contextlib.contextmanager
def ep_rank(rank: int, size: int = 8):
    """One GPU stands for one EP8 rank (box/m0e_probe.py's ep_rank)."""
    import sglang.srt.runtime_context as rc

    orig = rc.get_parallel
    rc.get_parallel = lambda: types.SimpleNamespace(moe_ep_size=size, moe_ep_rank=rank)
    try:
        yield
    finally:
        rc.get_parallel = orig


def tree_files() -> dict:
    """md5 of each patch-touched file (manifest/tree_m0e.md5's paths) as this process imports sglang (null if absent)."""
    import sglang

    root = Path(sglang.__file__).resolve().parents[2]
    out = {}
    for ln in (MAN / "tree_m0e.md5").read_text().splitlines():
        rel = ln.split("  ", 1)[1]
        p = root / rel
        out[rel] = md5b(p.read_bytes()) if p.is_file() else None
    return out


# --------------------------------------------------------------------------------------------- inputs
def gen(*k):
    import torch

    s = SEED
    for v in k:
        s = (s * 1000003 + int(v)) % (2**62)
    return torch.Generator().manual_seed(s)


def x_input(T):
    """The experts' input (after pre_expert_norm in the model): N(0, 1), BF16, [T, 4096]; the same for every item."""
    import torch

    return torch.randn((T, H), generator=gen(1, T), dtype=torch.float32).to(torch.bfloat16)


def weights_for(T, g):
    import torch

    w = torch.rand((T, TOP_K), generator=g, dtype=torch.float32) + 0.05
    return (w / w.sum(1, keepdim=True)).contiguous()


def fill_nonlocal(ids_local, lo, g):
    """ids_local [T, 8] local indices or -1; every -1 slot gets a distinct expert outside the rank; slots shuffled."""
    import torch

    T = ids_local.shape[0]
    outside = torch.tensor([e for e in range(N_GLOBAL) if not lo <= e < lo + N_LOCAL], dtype=torch.int64)
    pick = outside[torch.rand((T, outside.numel()), generator=g).argsort(1)[:, :TOP_K]]
    ids = torch.where(ids_local >= 0, ids_local.long() + lo, pick)
    perm = torch.rand((T, TOP_K), generator=g).argsort(1)
    return torch.gather(ids, 1, perm).to(torch.int32).contiguous()


def route_U(T):
    """Uniform top-8 over the 256 global experts (about one local route per token on any rank)."""
    import torch

    g = gen(2, T)
    ids = torch.rand((T, N_GLOBAL), generator=g).argsort(1)[:, :TOP_K].to(torch.int32).contiguous()
    return ids, weights_for(T, g)


def s_counts(T):
    return [int(round(c * T / 16384)) for c in S_COUNTS_16384]


def route_S(T, lo):
    """The skewed set: expert perm[j] of the rank takes s_counts(T)[j] distinct tokens (largest first, each token at most
    8 local routes); every other slot a distinct expert outside the rank."""
    import torch

    g = gen(3, T, lo)
    perm = torch.randperm(N_LOCAL, generator=g).tolist()
    local = torch.full((T, TOP_K), -1, dtype=torch.int64)
    used = torch.zeros(T, dtype=torch.int64)
    for j, c in sorted(enumerate(s_counts(T)), key=lambda jc: -jc[1]):
        free = torch.nonzero(used < TOP_K).flatten()
        tok = free[torch.randperm(free.numel(), generator=g)[:c]]
        local[tok, used[tok]] = perm[j]
        used[tok] += 1
    return fill_nonlocal(local, lo, g), weights_for(T, g)


def route_A(T, lo):
    """All-local: 8 distinct local experts per token (the split path of run_regrouped)."""
    import torch

    g = gen(4, T, lo)
    ids = (torch.rand((T, N_LOCAL), generator=g).argsort(1)[:, :TOP_K] + lo).to(torch.int32).contiguous()
    return ids, weights_for(T, g)


def route_R(T, L, S):
    """The real router of layer L on proxy activations (N(0, 1) BF16, [T, 8192]), as MuseSpark1xMoE._forward_experts
    routes: the split-BF16 router when _use_split_bf16_router(T), else F.linear on FP32 input, then the model's
    FusedMuseSparkRouting (sigmoid, biased top-k, renormalise, scale). Report-only proxy: not real activations."""
    import torch

    st = CFG.get("standin_mod")
    if st is not None:
        return st.route_R(T, L, S)
    from sglang.kernels.ops.moe.muse_spark_routing import FusedMuseSparkRouting
    from sglang.srt.models.muse_spark import MuseSpark1xRouter, _use_split_bf16_router

    cfg = json.loads((REPO / "serving/m0_20261104_realprobe/manifest/official/config.json").read_text())
    tc = cfg.get("text_config", cfg)
    router = MuseSpark1xRouter(8192, N_GLOBAL, torch.float32).to(DEV)
    router.weight.data.copy_(S.load(f"L{L}.gate.weight"))
    router.e_score_correction_bias.copy_(S.load(f"L{L}.gate.e_score_correction_bias"))
    xr = torch.randn((T, 8192), generator=gen(5, T, L), dtype=torch.float32).to(torch.bfloat16).to(DEV)
    split = bool(_use_split_bf16_router(T))
    logits = router.forward_split2(xr) if split else router(xr.float())
    op = FusedMuseSparkRouting(expert_bias=router.e_score_correction_bias, route_scale=tc["routed_scaling_factor"],
                               router_output_multiplier=tc["output_multiplier"], router_score_division_eps=1e-15)
    tw, ids = op(None, logits, TOP_K, True)[:2]
    return ids.to(torch.int32).cpu().contiguous(), tw.to(torch.float32).cpu().contiguous(), split


def save(t, p: Path) -> str:
    """The tensor's raw bytes (CPU, contiguous) to p; their md5."""
    import torch

    b = t.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes()
    p.write_bytes(b)
    return md5b(b)


def guard(rec: dict, key: str, fn):
    """rec[key] = fn(), or {'error': ...} if it raises: one failed sub-record never loses the others (the scorer reads an
    error as INCOMPLETE for that rule, never as a pass)."""
    try:
        rec[key] = fn()
    except Exception as exc:  # noqa: BLE001
        rec[key] = {"error": f"{type(exc).__name__}: {exc}"[:400], "traceback": traceback.format_exc()[-2000:]}
    return rec[key]


def load_t(p: Path, dtype, shape, dev):
    import torch

    b = p.read_bytes()
    t = torch.frombuffer(bytearray(b), dtype=torch.uint8).view(dtype).reshape(shape)
    return t.to(dev), md5b(b)


def inp_name(item, T, rs):
    return f"{item}_{T}_{rs}"


def case_sets(T):
    sets = list(CFG["sets"])
    return sets + (["A"] if T in (CFG["k2_T"], CFG["m1_T"]) else [])


# --------------------------------------------------------------------------------------------- measurement helpers
def pair_stats(a, b) -> dict:
    """RAW: a against the reference b (both bf16 [T, H]): FP64 sum of squared differences, of b squared, per token the
    largest ratio and where, tokens where b is zero (and how many of those a breaks), nonfinite counts, bit identity."""
    import torch

    da, db = a.double(), b.double()
    rn = ((da - db) ** 2).sum(1)
    rd = (db ** 2).sum(1)
    pos = rd > 0
    ratio = torch.where(pos, torch.sqrt(rn / torch.where(pos, rd, torch.ones_like(rd))), torch.zeros_like(rn))
    j = int(ratio.argmax())
    return {"num": float(rn.sum()), "den": float(rd.sum()), "rowmax": float(ratio[j]), "rowmax_token": j,
            "rows": int(a.shape[0]), "b_zero_rows": int((~pos).sum()), "b_zero_rows_a_nonzero": int(((~pos) & (rn > 0)).sum()),
            "nonfinite_a": int((~torch.isfinite(da)).sum()), "nonfinite_b": int((~torch.isfinite(db)).sum()),
            "bits_equal": bool(torch.equal(a.view(torch.int16), b.view(torch.int16)))}


def zero_route_record(out, ids, lo) -> dict:
    """N4: tokens without a local route must be exactly +0 (every bf16 bit pattern 0x0000)."""
    import torch

    local = ((ids >= lo) & (ids < lo + N_LOCAL)).any(1)
    rows = out[~local].view(torch.int16)
    return {"tokens_no_local": int((~local).sum()), "rows_not_plus_zero": int((rows != 0).any(1).sum()) if rows.numel() else 0,
            "nonfinite": int((~torch.isfinite(out.float())).sum())}


def local_counts(ids, lo) -> list:
    import torch

    loc = ids.long() - lo
    ok = (loc >= 0) & (loc < N_LOCAL)
    return torch.bincount(torch.where(ok, loc, torch.full_like(loc, N_LOCAL)).view(-1), minlength=N_LOCAL + 1)[:N_LOCAL].tolist()


class CountingExt:
    """Records the row count of every WGS launch (the per-side path record); optional hook after each launch."""

    def __init__(self, ext, seq, after=None):
        self.ext, self.seq, self.after, self.__name__ = ext, seq, after, getattr(ext, "__name__", "ext")

    def wgs_moe_forward(self, *args):
        r = self.ext.wgs_moe_forward(*args)
        self.seq.append(int(args[2].shape[0]))
        if self.after is not None:
            self.after(len(self.seq) - 1, args)
        return r


@contextlib.contextmanager
def counting(fast, seq, after=None):
    orig = fast.ext
    fast.ext = CountingExt(orig, seq, after)
    try:
        yield
    finally:
        fast.ext = orig


def sync():
    import torch

    torch.cuda.synchronize()


class Timer:
    """CUDA-event milliseconds of one call on the current stream (a sync before and after), and its wall seconds."""

    def __init__(self):
        import torch

        self.a, self.b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def __call__(self, fn):
        sync()
        w0 = time.perf_counter()
        self.a.record()
        fn()
        self.b.record()
        sync()
        return round(self.a.elapsed_time(self.b), 5), round((time.perf_counter() - w0) * 1e3, 4)


# --------------------------------------------------------------------------------------------- the v2e interface
class V2E:
    """The patched tree's v2e entry points (DECISION_fable.md section 3), in one place. Every probe call goes through here.
    The frozen patch's names are checked by tests/v2e_dryrun_local.py against the real tree."""

    def __init__(self):
        import sglang.srt.layers.moe.muse_spark_wgs.admission as adm
        import sglang.srt.layers.moe.muse_spark_wgs.runner as runner

        self.adm, self.runner, self.selftest = adm, runner, adm.selftest
        try:
            import sglang.srt.layers.moe.muse_spark_wgs.finalize as fin
        except ImportError:
            fin = None
        self.finalize = fin

    def node(self, layer, x, tw, ids, norm, out):
        """The eager node itself (eager_on_graph: inline outside a capture, a break inside one)."""
        layer._large_call_node(x, tw, ids, norm, out)
        return out

    def takes_node(self, layer, T) -> bool:
        return bool(layer._takes_large_call_node(T))

    def regroup_check(self, fast, layer) -> dict:
        """N5: the load-time regroup check's statistic on this item (selftest.regroup_statistic, against
        selftest.REGROUP_BOUND = 2^-4). A rejection (a nonfinite value or a nonzero row without a local route) is
        recorded as such: the scorer FAILS it."""
        st = self.selftest
        try:
            stat = st.regroup_statistic(fast, layer)
        except st.AdmissionRejected as exc:
            return {"rejected": f"AdmissionRejected: {exc}"[:400], "bound": float(st.REGROUP_BOUND)}
        return {"stat": float(stat), "bound": float(st.REGROUP_BOUND)}

    def regroup_failed(self) -> list:
        return [str(x) for x in self.runner.REGROUP_FAILED]

    @contextlib.contextmanager
    def plant(self, kind, fast, info: dict):
        """N3: one planted plumbing defect inside run_regrouped, through the module-global names it calls at run time
        (the patch's harness interface: runner.plan_routes returns a RoutePlan; runner.copy_route_rows copies one
        launch's ybuf rows). info['applied'] counts what was changed."""
        info["applied"] = 0
        rn = self.runner
        if kind in ("pos_shift", "slot_swap"):
            orig = rn.plan_routes

            def planted(*a, **k):
                plan = orig(*a, **k)
                if kind == "pos_shift":   # every local (token, slot) points one row further (mod the pass's rows)
                    pos = plan.pos.clone()
                    m = pos >= 0
                    pos[m] = (pos[m] + 1) % int(plan.rows)
                    info["applied"] += int(m.sum())
                    return plan._replace(pos=pos)
                row_ids = plan.row_ids.clone()   # the first 64-row slot runs the next local expert
                e0 = int(row_ids[0, 0])
                lo = fast.local_start
                row_ids[0:JOB, 0] = lo + (e0 - lo + 1) % N_LOCAL
                info["applied"] += JOB
                return plan._replace(row_ids=row_ids)

            rn.plan_routes = planted
            try:
                yield
            finally:
                rn.plan_routes = orig
        elif kind == "ybuf_skip":
            orig = rn.copy_route_rows
            calls = []

            def skipping(y, ybuf, a, b, *rest, **k):   # the second launch's copy is skipped
                calls.append(1)
                if len(calls) == 2:
                    info["applied"] += int(b - a)
                    return None
                return orig(y, ybuf, a, b, *rest, **k)

            rn.copy_route_rows = skipping
            try:
                yield
            finally:
                rn.copy_route_rows = orig
        else:
            raise ValueError(kind)

    def finalize_site(self):
        """Where run_regrouped looks up the finalize at run time (a module attribute of finalize.py)."""
        return self.finalize, "route_norm_weighted_sum"


def build_layer(rp, S, tc, qc, it, *, force_stock=False, adm=None):
    """The REAL MuseSpark1xFp4Experts of the item, loaded from the fetched slices, then the real quantization hook under
    EP8 (as the server after load_model). force_stock: admission refuses (as on a rank that kept stock Marlin)."""
    L, r = it["layer"], it["rank"]
    small = {s: S.load(f"L{L}.{s}") for s in rp.SMALL}
    t = rp.rank_tensors(S, L, r, small)
    norm = rp.real_post_norm(small["post_expert_norm.weight"], float(tc["post_norm_eps"]), L)
    layer = rp.real_layer(qc, 32 * r, t, norm)
    del t, small
    t0 = time.time()
    with ep_rank(r), (_forced_refusal(adm) if force_stock else contextlib.nullcontext()):
        layer.quant_method.process_weights_after_loading(layer)
    sync()
    return layer, norm, round(time.time() - t0, 3)


@contextlib.contextmanager
def _forced_refusal(adm):
    orig = adm.prepare_layer

    def refuse(layer, **kw):
        adm._keep_stock(layer, where="v26 B2", reason="forced stock for B2 (probe)", kind="precondition")
        return None

    adm.prepare_layer = refuse
    try:
        yield
    finally:
        adm.prepare_layer = orig


def fast_of(layer):
    return getattr(layer, "fast_moe", None)


def layer_record(layer, seconds) -> dict:
    fm = fast_of(layer)
    return {"hook_s": seconds, "fast": fm is not None, "eligible": getattr(layer, "_fast_moe_eligible", None),
            "defines": [str(d) for d in fm.defines] if fm is not None else None,
            "local_start": int(fm.local_start) if fm is not None else None}


# --------------------------------------------------------------------------------------------- stages
def common(res):
    import torch

    torch.set_grad_enabled(False)
    rp = load_rp()
    res["server"] = rp.publish_judge()
    tc, q = rp.official_configs()
    res.update(torch_version=torch.__version__, device=torch.cuda.get_device_name(), tree_files=tree_files(),
               cfg={k: v for k, v in CFG.items() if k != "standin_mod"})
    return rp, tc, rp.quant_config(q)


def stage_stock(a, out: Path, res: dict) -> dict:
    """Arm M and every input. The stock tree has no fast path: the record shows the WGS package absent."""
    import torch

    rp, tc, qc = common(res)
    res["wgs_package_present"] = importlib.util.find_spec("sglang.srt.layers.moe.muse_spark_wgs") is not None
    S, W = Scratch(), work()
    (W / "inputs").mkdir(exist_ok=True)
    (W / "m_out").mkdir(exist_ok=True)
    deadline = time.time() + a.budget_s
    res.update(inputs={}, items={}, stopped=None)
    xs = {}
    t0 = time.time()
    for T in CFG["shapes"]:
        xs[T] = x_input(T)
        res["inputs"][f"x_{T}"] = save(xs[T], W / "inputs" / f"x_{T}.bin")
    res["x_seconds"] = round(time.time() - t0, 2)
    write_json(out / "stage_stock.json", res)
    pool = torch.cuda.graph_pool_handle()
    for it in items():
        if time.time() > deadline:
            res["stopped"] = f"budget passed before {it['tag']}"
            break
        tag, lo = it["tag"], 32 * it["rank"]
        rec = {"cases": {}, "timing": {}, "routes": {}, "phase_s": {"routes": 0.0, "m_cases": 0.0, "timing": 0.0}}
        res["items"][tag] = rec
        t_item = time.time()
        layer, norm, hs = build_layer(rp, S, tc, qc, it)
        rec["layer"] = layer_record(layer, hs)
        for T in CFG["shapes"]:
            for rs in case_sets(T):
                if rs == "A" and T not in (CFG["k2_T"], CFG["m1_T"]):
                    continue
                t_ph = time.time()
                if rs == "U":
                    ids, tw = route_U(T)
                elif rs == "S":
                    ids, tw = route_S(T, lo)
                elif rs == "A":
                    ids, tw = route_A(T, lo)
                else:
                    ids, tw, split = route_R(T, it["layer"], S)
                    rec["routes"][f"R_split2_{T}"] = split
                n = inp_name(tag, T, rs)
                res["inputs"][f"ids_{n}"] = save(ids, W / "inputs" / f"ids_{n}.bin")
                res["inputs"][f"tw_{n}"] = save(tw, W / "inputs" / f"tw_{n}.bin")
                rec["routes"][n] = local_counts(ids, lo)
                rec["phase_s"]["routes"] += time.time() - t_ph
                t_ph = time.time()
                x, idd, twd = xs[T].to(DEV), ids.to(DEV), tw.to(DEV)
                fwd = lambda: layer.forward(x, twd, idd, norm)  # noqa: E731
                if (T in CFG["num_shapes"] and rs in CFG["num_sets"]) or rs == "A":
                    m = fwd()
                    sync()
                    rec["cases"][n] = {"md5": save(m.cpu(), W / "m_out" / f"{n}.bin"), "nonfinite": int((~torch.isfinite(m.float())).sum())}
                    if not rec.get("aa"):
                        rec["aa"] = {"case": n, **pair_stats(fwd(), m)}   # stock's own A/A, report only
                    del m
                rec["phase_s"]["m_cases"] += time.time() - t_ph
                t_ph = time.time()
                if rs in CFG["sets"]:
                    rec["timing"][f"{T}_{rs}"] = time_graph(fwd, pool)
                rec["phase_s"]["timing"] += time.time() - t_ph
                x = idd = twd = fwd = None
        rec["seconds"] = round(time.time() - t_item, 2)
        layer = None
        torch.cuda.empty_cache()
        write_json(out / "stage_stock.json", res)
    return res


def time_graph(fn, pool) -> dict:
    """CUDA-graph replays of fn: one eager call, capture, CFG warm replays, CFG reps timed replays (CUDA events)."""
    import torch

    fn()
    sync()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=pool):
        fn()
    sync()
    tm = Timer()
    for _ in range(CFG["warm"]):
        g.replay()
    ms = [tm(g.replay) for _ in range(CFG["reps"])]
    del g
    return {"ms": [m for m, _ in ms], "wall_ms": [w for _, w in ms]}


def stage_num(a, out: Path, res: dict) -> dict:
    import torch

    rp, tc, qc = common(res)
    api = V2E()
    S, W = Scratch(), work()
    k_item = special()[0]
    deadline = time.time() + a.budget_s
    res.update(items={}, loaded={}, stopped=None)
    stock = json.loads(Path(a.stock_record).read_text()) if a.stock_record else {}
    xs = {}
    for T in sorted(set(CFG["num_shapes"]) | set(CFG["dispatch_shapes"]) | set(CFG["b_shapes"]) | {T for T, _ in CFG["k1"]}):
        xs[T], res["loaded"][f"x_{T}"] = load_t(W / "inputs" / f"x_{T}.bin", torch.bfloat16, (T, H), DEV)

    def inputs(tag, T, rs):
        n = inp_name(tag, T, rs)
        ids, res["loaded"][f"ids_{n}"] = load_t(W / "inputs" / f"ids_{n}.bin", torch.int32, (T, TOP_K), DEV)
        tw, res["loaded"][f"tw_{n}"] = load_t(W / "inputs" / f"tw_{n}.bin", torch.float32, (T, TOP_K), DEV)
        return ids, tw

    for it in items():
        if time.time() > deadline:
            res["stopped"] = f"budget passed before {it['tag']}"
            break
        tag, lo = it["tag"], 32 * it["rank"]
        rec = {"cases": {}, "dispatch": {}}
        res["items"][tag] = rec
        t_item = time.time()
        layer, norm, hs = build_layer(rp, S, tc, qc, it)
        rec["layer"] = layer_record(layer, hs)
        fast = fast_of(layer)
        write_json(out / "stage_num.json", res)
        if fast is None:
            continue
        guard(rec, "n5", lambda: api.regroup_check(fast, layer))
        rec["regroup_failed"] = api.regroup_failed()
        for T in CFG["dispatch_shapes"]:   # S3: what the module itself takes in a plain eager forward
            guard(rec["dispatch"], str(T), lambda: dispatch_record(api, layer, fast, norm, xs[T], *inputs(tag, T, "U"), lo))
        for T in CFG["num_shapes"]:
            for rs in CFG["num_sets"]:
                guard(rec["cases"], f"{T}_{rs}", lambda: num_case(api, layer, fast, norm, tag, lo, T, rs, xs[T], *inputs(tag, T, rs), W, res, defects=True))
                write_json(out / "stage_num.json", res)
        T = CFG["k2_T"]
        guard(rec, "k2", lambda: num_case(api, layer, fast, norm, tag, lo, T, "A", xs[T], *inputs(tag, T, "A"), W, res, defects=False))
        rec["m1"] = {}
        for rs in ("U", "A"):
            guard(rec["m1"], rs, lambda: m1_record(api, layer, norm, xs[CFG["m1_T"]], *inputs(tag, CFG["m1_T"], rs)))
        if tag == k_item:
            res["b1"], res["k1"] = {}, {}
            for T in CFG["b_shapes"]:
                guard(res["b1"], str(T), lambda: b_record(api, layer, norm, xs[T], *inputs(tag, T, "U"), T))
            for T, n in CFG["k1"]:
                guard(res["k1"], str(T), lambda: k1_record(api, layer, norm, xs[T], *inputs(tag, T, "U"), n))
            del layer, fast
            torch.cuda.empty_cache()
            sl, snorm, shs = build_layer(rp, S, tc, qc, it, force_stock=True, adm=api.adm)
            res["b2_layer"] = layer_record(sl, shs)
            res["b2"] = {}
            for T in CFG["b_shapes"]:
                n = inp_name(tag, T, "U")
                m, md5m = load_t(W / "m_out" / f"{n}.bin", torch.bfloat16, (T, H), DEV)
                res["loaded"][f"m_{n}"] = md5m
                guard(res["b2"], str(T), lambda: b_record(api, sl, snorm, xs[T], *inputs(tag, T, "U"), T, stock_m=m))
                del m
            del sl
        else:
            del layer, fast
        rec["seconds"] = round(time.time() - t_item, 2)
        torch.cuda.empty_cache()
        write_json(out / "stage_num.json", res)
    res["stock_record_items"] = sorted(stock.get("items", {}))
    return res


def dispatch_record(api, layer, fast, norm, x, ids, tw, lo) -> dict:
    """S3: the launches the module takes in a plain eager forward (its own dispatch), and the routes per local expert."""
    import torch

    seq = []
    with counting(fast, seq):
        o = layer.forward(x, tw, ids, norm)
    sync()
    return {"launch_rows": seq, "counts": local_counts(ids, lo), "takes_node": api.takes_node(layer, int(x.shape[0])),
            "nonfinite": int((~torch.isfinite(o.float())).sum())}


def num_case(api, layer, fast, norm, tag, lo, T, rs, x, ids, tw, W, res, *, defects) -> dict:
    import torch

    n = inp_name(tag, T, rs)
    m, res["loaded"][f"m_{n}"] = load_t(W / "m_out" / f"{n}.bin", torch.bfloat16, (T, H), DEV)
    seq_l, seq_g = [], []
    with counting(fast, seq_l):
        lo_out = fast.forward(hidden_states=x, topk_ids=ids, topk_weights=tw, post_expert_norm=norm)
    g = torch.empty((T, H), dtype=torch.bfloat16, device=x.device)
    plans = []
    orig_plan = api.runner.plan_routes

    def counted_plan(*a, **k):
        plan = orig_plan(*a, **k)
        plans.append(int(plan.rows))   # RoutePlan.rows: this pass's rows
        return plan

    api.runner.plan_routes = counted_plan
    try:
        with counting(fast, seq_g):
            api.node(layer, x, tw, ids, norm, g)
        sync()
    except Exception as exc:  # noqa: BLE001 - the patched node raised on a valid input: the scorer FAILS this case
        del m, lo_out, g
        return {"patch_error": f"{type(exc).__name__}: {exc}"[:400], "traceback": traceback.format_exc()[-2000:], "counts": local_counts(ids, lo)}
    finally:
        api.runner.plan_routes = orig_plan
    rec = {"counts": local_counts(ids, lo), "launch_rows_L": seq_l, "launch_rows_G": seq_g, "plan_calls": len(plans), "plan_rows": plans,
           "GM": pair_stats(g, m), "LM": pair_stats(lo_out, m), "GL": pair_stats(g, lo_out),
           "LL": pair_stats(lo_out, lo_out),   # v27 B1: a second reading of L's own statistics (K2 has no defect pairs)
           "zero_G": zero_route_record(g, ids, lo), "zero_L": zero_route_record(lo_out, ids, lo)}
    if defects:
        rec["defects"] = {}
        for kind in ("pos_shift", "ybuf_skip", "slot_swap"):
            info = {}
            gd = torch.empty_like(g)
            with api.plant(kind, fast, info):
                api.node(layer, x, tw, ids, norm, gd)
            sync()
            rec["defects"][kind] = {"applied": info["applied"], "DL": pair_stats(gd, lo_out)}
            del gd
    del m, lo_out, g
    return rec


def m1_record(api, layer, norm, x, ids, tw) -> dict:
    """M1: the allocator's peak growth over one regrouped call (max_memory_allocated, reset just before)."""
    import torch

    g = torch.empty((x.shape[0], H), dtype=torch.bfloat16, device=x.device)
    api.node(layer, x, tw, ids, norm, g)
    sync()
    torch.cuda.empty_cache()
    a0 = int(torch.cuda.memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    api.node(layer, x, tw, ids, norm, g)
    sync()
    return {"allocated_before": a0, "max_allocated": int(torch.cuda.max_memory_allocated()), "allocated_after": int(torch.cuda.memory_allocated())}


def bcg_capture(layer, norm, x_s, tw_s, ids_s, res_s, pool, api):
    """[captured copy -> the module's forward (its dispatch takes the eager node) -> captured copy] in SGLang's real
    BreakableCUDAGraphCapture, inside enable_breakable_cuda_graph(), on one shared pool and a capture stream, after two
    eager warm-ups (as breakable_cuda_graph_backend.capture_one)."""
    import torch
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
        BreakableCUDAGraph, BreakableCUDAGraphCapture)
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import enable_breakable_cuda_graph

    def fwd():
        xin = x_s * 1                               # captured op (segment 1)
        o = layer.forward(xin, tw_s, ids_s, norm)  # the dispatch takes the node here: the break
        res_s.copy_(o)                              # captured op (segment 2)

    g = BreakableCUDAGraph()
    stream = torch.cuda.Stream()
    with enable_breakable_cuda_graph():
        for _ in range(2):
            sync()
            fwd()
        sync()
        with BreakableCUDAGraphCapture(cuda_graph=g, pool=pool, stream=stream):
            fwd()
    sync()
    return g, enable_breakable_cuda_graph


def b_record(api, layer, norm, x, ids, tw, T, stock_m=None) -> dict:
    """B1 (B2 with the forced-stock layer): capture once, then CFG b_replays replays over 3 alternating inputs (U and two
    reseeded copies), each compared bit for bit with the module's eager forward on the same input."""
    import torch

    ins = [(x, ids, tw)] + [(x.roll(k, 0), ids.roll(k, 0), tw.roll(k, 0)) for k in (1, 2)]
    refs = []
    for xi, ii, ti in ins:
        refs.append(layer.forward(xi.clone(), ti.clone(), ii.clone(), norm).clone())
    sync()
    x_s, ids_s, tw_s = x.clone(), ids.clone(), tw.clone()
    res_s = torch.empty((T, H), dtype=torch.bfloat16, device=x.device)
    pool = torch.cuda.graph_pool_handle()
    g, flag = bcg_capture(layer, norm, x_s, tw_s, ids_s, res_s, pool, api)
    rec = {"segments": len(g._segments), "breaks": len(g._break_fns), "replays": 0, "mismatch_replays": [0, 0, 0],
           "ref_den": [float((r.double() ** 2).sum(1).sum()) for r in refs]}   # v27 B1: summed as pair_stats sums (row sums,
    # then their sum), so it equals each eager A/A pair's den bit for bit
    bad = torch.zeros(3, dtype=torch.int64, device=x.device)
    nums = torch.zeros(CFG["b_replays"], dtype=torch.float64, device=x.device)
    rowmax = torch.zeros(CFG["b_replays"], dtype=torch.float64, device=x.device)
    ref_rd = [(r.double() ** 2).sum(1) for r in refs]
    with flag():
        for i in range(CFG["b_replays"]):
            k = i % 3
            x_s.copy_(ins[k][0])
            ids_s.copy_(ins[k][1])
            tw_s.copy_(ins[k][2])
            g.replay()
            bad[k] += (res_s.view(torch.int16) != refs[k].view(torch.int16)).any().long()
            rn = ((res_s.double() - refs[k].double()) ** 2).sum(1)
            nums[i] = rn.sum()   # RAW: every replay's distance to its eager result
            pos = ref_rd[k] > 0  # report only: the replay's largest per-token relative distance
            rowmax[i] = torch.sqrt(torch.where(pos, rn / torch.where(pos, ref_rd[k], torch.ones_like(rn)), torch.zeros_like(rn)).max())
            rec["replays"] += 1
    sync()
    rec["mismatch_replays"] = [int(v) for v in bad.tolist()]
    rec["replay_num"] = [float(v) for v in nums.tolist()]
    rec["replay_rowmax"] = [float(v) for v in rowmax.tolist()]
    # the layer's own eager repeatability: a second eager forward on each input, against the first (RAW)
    rec["eager_aa"] = [pair_stats(layer.forward(xi.clone(), ti.clone(), ii.clone(), norm), refs[k]) for k, (xi, ii, ti) in enumerate(ins)]
    if stock_m is not None:   # report only: the forced-stock eager forward against the stock tree's eager M
        rec["eager_vs_stock_tree"] = pair_stats(refs[0], stock_m)
    del g
    return rec


def k1_record(api, layer, norm, x, ids, tw, n) -> dict:
    """K1: n regrouped calls back to back (no sync between them beyond the node's own count read), each output compared on
    the device bit for bit with the first, synced, call."""
    import torch

    ref = torch.empty((x.shape[0], H), dtype=torch.bfloat16, device=x.device)
    api.node(layer, x, tw, ids, norm, ref)
    sync()
    o = torch.empty_like(ref)
    bad = torch.zeros((), dtype=torch.int64, device=x.device)
    t0 = time.time()
    for _ in range(n):
        api.node(layer, x, tw, ids, norm, o)
        bad += (o.view(torch.int16) != ref.view(torch.int16)).any().long()
    sync()
    return {"calls": n, "mismatch_calls": int(bad), "seconds": round(time.time() - t0, 2),
            "nonfinite_ref": int((~torch.isfinite(ref.float())).sum())}


def stage_time(a, out: Path, res: dict) -> dict:
    """One timing block: per (item, set, T) cell the arms in this block's order, reps interleaved arm by arm."""
    import torch
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
        BreakableCUDAGraph, BreakableCUDAGraphCapture)
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import enable_breakable_cuda_graph

    rp, tc, qc = common(res)
    api = V2E()
    S, W = Scratch(), work()
    order = a.order.split(",")
    assert sorted(order) == ["G", "L", "L2"], order
    res.update(order=order, cells={}, layers={}, loaded={}, stopped=None)
    deadline = time.time() + a.budget_s
    xs = {}
    for T in CFG["shapes"]:
        xs[T], res["loaded"][f"x_{T}"] = load_t(W / "inputs" / f"x_{T}.bin", torch.bfloat16, (T, H), DEV)
    pool = torch.cuda.graph_pool_handle()
    for it in items():
        if time.time() > deadline:
            res["stopped"] = f"budget passed before {it['tag']}"
            break
        tag, lo = it["tag"], 32 * it["rank"]
        t_item = time.time()
        la, norm_a, ha = build_layer(rp, S, tc, qc, it)
        lb, norm_b, hb = build_layer(rp, S, tc, qc, it)   # the A/A arm's own load: its own banks
        res["layers"][tag] = {"L": layer_record(la, ha), "L2": layer_record(lb, hb)}
        fa, fb = fast_of(la), fast_of(lb)
        if fa is None or fb is None:
            continue
        for rs in CFG["sets"]:
            for T in CFG["shapes"]:
                if time.time() > deadline:
                    res["stopped"] = f"budget passed in {tag}"
                    break
                n = inp_name(tag, T, rs)
                ids, res["loaded"][f"ids_{n}"] = load_t(W / "inputs" / f"ids_{n}.bin", torch.int32, (T, TOP_K), DEV)
                tw, res["loaded"][f"tw_{n}"] = load_t(W / "inputs" / f"tw_{n}.bin", torch.float32, (T, TOP_K), DEV)
                x = xs[T]
                cell = {"paths": {}, "counts": local_counts(ids, lo), "ms": {k: [] for k in order + ["Ge"]},
                        "wall_ms": {k: [] for k in order + ["Ge"]}}
                arms = {}
                for arm, (lay, fast, nrm) in (("L", (la, fa, norm_a)), ("L2", (lb, fb, norm_b))):
                    seq = []
                    with counting(fast, seq):
                        fast.forward(hidden_states=x, topk_ids=ids, topk_weights=tw, post_expert_norm=nrm)
                    sync()
                    cell["paths"][arm] = seq
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool):
                        fast.forward(hidden_states=x, topk_ids=ids, topk_weights=tw, post_expert_norm=nrm)
                    arms[arm] = (g.replay, g)
                out_g = torch.empty((T, H), dtype=torch.bfloat16, device=x.device)
                seq = []
                with counting(fa, seq):
                    api.node(la, x, tw, ids, norm_a, out_g)
                sync()
                cell["paths"]["G"] = seq
                bg = BreakableCUDAGraph()
                res_g = torch.empty_like(out_g)

                def gfwd():
                    xin = x * 1
                    api.node(la, xin, tw, ids, norm_a, out_g)
                    res_g.copy_(out_g)

                with enable_breakable_cuda_graph():
                    gfwd()
                    gfwd()
                    sync()
                    with BreakableCUDAGraphCapture(cuda_graph=bg, pool=pool, stream=torch.cuda.Stream()):
                        gfwd()
                sync()
                cell["bcg"] = {"segments": len(bg._segments), "breaks": len(bg._break_fns)}

                def g_replay():
                    with enable_breakable_cuda_graph():
                        bg.replay()

                arms["G"] = (g_replay, bg)
                ge = lambda: api.node(la, x, tw, ids, norm_a, out_g)  # noqa: E731
                tm = Timer()
                for _ in range(CFG["warm"]):
                    for arm in order:
                        arms[arm][0]()
                    ge()
                for _ in range(CFG["reps"]):
                    for arm in order:
                        ms, wall = tm(arms[arm][0])
                        cell["ms"][arm].append(ms)
                        cell["wall_ms"][arm].append(wall)
                    ms, wall = tm(ge)
                    cell["ms"]["Ge"].append(ms)
                    cell["wall_ms"]["Ge"].append(wall)
                res["cells"][f"{tag}|{rs}|{T}"] = cell
                arms.clear()
                bg = out_g = res_g = ids = tw = ge = None
        la = lb = fa = fb = None
        res["layers"][tag]["seconds"] = round(time.time() - t_item, 2)
        torch.cuda.empty_cache()
        write_json(out / "stage_time.json", res)
    return res


def stage_nsys(a, out: Path, res: dict) -> dict:
    """Report only: L and G of one item, interleaved, inside cudaProfilerStart / Stop, every call and every regrouping
    step in an NVTX range (plan, launch, finalize), for the per-operation table."""
    import torch

    rp, tc, qc = common(res)
    api = V2E()
    S, W = Scratch(), work()
    tag = special()[1]
    it = next(i for i in items() if i["tag"] == tag)
    layer, norm, hs = build_layer(rp, S, tc, qc, it)
    fast = fast_of(layer)
    res.update(item=tag, layer=layer_record(layer, hs), ranges=[])
    if fast is None:
        return res
    nv = torch.cuda.nvtx
    orig_plan = api.runner.plan_routes
    fin_mod, fin_name = api.finalize_site()
    orig_fin = getattr(fin_mod, fin_name)

    def wrap(fn, label):
        def w(*a, **k):
            nv.range_push(label)
            try:
                return fn(*a, **k)
            finally:
                nv.range_pop()
        return w

    class NvtxExt:
        def __init__(self, ext):
            self.ext, self.__name__ = ext, getattr(ext, "__name__", "ext")

        def wgs_moe_forward(self, *args):
            nv.range_push(f"launch {int(args[2].shape[0])}")
            try:
                return self.ext.wgs_moe_forward(*args)
            finally:
                nv.range_pop()

    orig_copy = api.runner.copy_route_rows
    api.runner.plan_routes = wrap(orig_plan, "plan")
    api.runner.copy_route_rows = wrap(orig_copy, "copy")
    setattr(fin_mod, fin_name, wrap(orig_fin, "finalize"))
    ext0 = fast.ext
    fast.ext = NvtxExt(ext0)
    try:
        cases = []
        for T in CFG["nsys_shapes"]:
            for rs in CFG["nsys_sets"]:
                n = inp_name(tag, T, rs)
                ids, _ = load_t(W / "inputs" / f"ids_{n}.bin", torch.int32, (T, TOP_K), DEV)
                tw, _ = load_t(W / "inputs" / f"tw_{n}.bin", torch.float32, (T, TOP_K), DEV)
                x, _ = load_t(W / "inputs" / f"x_{T}.bin", torch.bfloat16, (T, H), DEV)
                cases.append((T, rs, x, ids, tw, torch.empty((T, H), dtype=torch.bfloat16, device=DEV)))
        for T, rs, x, ids, tw, g in cases:   # warm, outside the profiled range
            fast.forward(hidden_states=x, topk_ids=ids, topk_weights=tw, post_expert_norm=norm)
            api.node(layer, x, tw, ids, norm, g)
        sync()
        torch.cuda.cudart().cudaProfilerStart()
        for i in range(CFG["nsys_reps"]):
            for T, rs, x, ids, tw, g in cases:
                for arm in ("L", "G") if i % 2 == 0 else ("G", "L"):
                    label = f"{arm} {T} {rs} {i}"
                    nv.range_push(label)
                    if arm == "L":
                        fast.forward(hidden_states=x, topk_ids=ids, topk_weights=tw, post_expert_norm=norm)
                    else:
                        api.node(layer, x, tw, ids, norm, g)
                    sync()
                    nv.range_pop()
                    res["ranges"].append(label)
        torch.cuda.cudart().cudaProfilerStop()
    finally:
        api.runner.plan_routes = orig_plan
        api.runner.copy_route_rows = orig_copy
        setattr(fin_mod, fin_name, orig_fin)
        fast.ext = ext0
    return res


def stage_jit(a, out: Path, res: dict) -> dict:
    """v28 (PREREG section 0): the stock path's one-time JIT builds (sglang.kernels.jit: the Marlin MoE GEMM and its
    helpers, built with nvcc on first use) in a process and cap of their own, BEFORE the stock stage. In v27's run they
    took the stock stage's whole 240 s (0 % GPU, memory flat). The builds land in the extension's shared JIT cache
    (SGLANG_JIT_CACHE_DIR, set by the launcher for every extension stage), where the later stages find them.
    --kind stock: the K / B item's real layer on the stock tree, forwarded once per routing path the stock stage uses (U at
    the smallest shape; the real router's routes at the smallest and largest); --kind forced: the same item forced to stock
    on the patched tree (B2's path in num), forwarded at B2's first shape. Every load_jit call is recorded with its seconds.
    REPORT ONLY: no verdict reads this record; a stage that finds the cache empty builds under its own cap."""
    import torch

    rp, tc, qc = common(res)
    S = Scratch()
    tag = special()[0]
    it = next(i for i in items() if i["tag"] == tag)
    res.update(item=tag, kind=a.kind, jit_cache_dir=os.environ.get("SGLANG_JIT_CACHE_DIR"), jit=[], calls=[], timed_load_jit=False)
    try:   # diagnostics only: time every JIT build or cache load (the ops modules bind load_jit when first imported)
        import sglang.kernels.jit.utils as jit_utils

        orig = jit_utils.load_jit

        def timed(*args, **kw):
            t0 = time.time()
            try:
                return orig(*args, **kw)
            finally:
                res["jit"].append({"args": [str(x) for x in args], "cuda_files": [str(x) for x in (kw.get("cuda_files") or [])],
                                   "seconds": round(time.time() - t0, 2),
                                   "kwargs": {k: (v if isinstance(v, (bool, type(None))) else [list(map(str, x)) if isinstance(x, (tuple, list)) else str(x) for x in v])
                                              for k, v in kw.items()}})

        jit_utils.load_jit = timed
        res["timed_load_jit"] = True
    except Exception as exc:  # noqa: BLE001
        res["timed_load_jit"] = f"{type(exc).__name__}: {exc}"
    forced = a.kind == "forced"
    layer, norm, hs = build_layer(rp, S, tc, qc, it, force_stock=forced, adm=V2E().adm if forced else None)
    res["layer"] = layer_record(layer, hs)
    T0 = CFG["b_shapes"][0] if forced else CFG["shapes"][0]
    plan = [("U", T0)] if forced else [("U", T0), ("R", CFG["shapes"][0]), ("R", CFG["shapes"][-1])]
    for rs, T in plan:
        t0 = time.time()
        ids, tw = route_U(T) if rs == "U" else route_R(T, it["layer"], S)[:2]
        x, ids, tw = x_input(T).to(DEV), ids.to(DEV), tw.to(DEV)
        t1 = time.time()
        layer.forward(x, tw, ids, norm)
        sync()
        t2 = time.time()
        layer.forward(x, tw, ids, norm)   # the second call: everything built
        sync()
        res["calls"].append({"routes": rs, "T": T, "route_s": round(t1 - t0, 2), "first_forward_s": round(t2 - t1, 2),
                             "second_forward_s": round(time.time() - t2, 3)})
        write_json(out / "stage_jit.json", res)
        x = ids = tw = None
    del layer
    torch.cuda.empty_cache()
    return res


STAGES = {"stock": stage_stock, "num": stage_num, "time": stage_time, "nsys": stage_nsys, "jit": stage_jit}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-s", type=float, required=True)
    ap.add_argument("--order", default="L,G,L2")
    ap.add_argument("--stock-record", default="")
    ap.add_argument("--kind", choices=("stock", "forced"), default="stock")   # v28: the jit stage's tree
    ap.add_argument("--config", default="")
    a = ap.parse_args()
    if a.config:   # the local dry run only (tests/v2e_dryrun_local.py): a smaller configuration and the stand-in module
        CFG.update(json.loads(Path(a.config).read_text()))
        if CFG.get("standin"):
            spec = importlib.util.spec_from_file_location("standin_v2e", CFG["standin"])
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            CFG["standin_mod"] = mod
            mod.install(CFG)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"stage": a.stage, "started_utc": now(), "argv": sys.argv[1:], "config_file": a.config or None}
    logging.getLogger("sglang.srt.layers.moe.muse_spark_wgs.admission").setLevel(logging.INFO)
    try:
        res = STAGES[a.stage](a, out, res)
        res["ended_utc"] = now()
        res["verdict"] = "DONE"
        write_json(out / f"stage_{a.stage}.json", res)
        print(f"V2E_PROBE {a.stage} done", flush=True)
        return 0
    except BaseException as exc:  # noqa: BLE001
        res.update(verdict="CRASH", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-6000:], ended_utc=now())
        write_json(out / f"stage_{a.stage}.json", res)
        traceback.print_exc()
        return 4


if __name__ == "__main__":
    sys.exit(main())
