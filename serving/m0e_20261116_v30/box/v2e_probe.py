#!/usr/bin/env python3
"""v29 stage 3 extension for v2f (PREREG_m0e.md section 0; serving/m0e_v2f_20261115/DECISION_fable.md section 4 and
serving/m0e_v2e_20261114/DECISION_fable_stoprule.md sections 5-6): one stage per fresh process, inside the judge image, in
the stage 3 container, after Part B (box/run_m0e.sh ext_part).

  python3 -u v2e_probe.py STAGE --out DIR --budget-s S [--order L,G,H,G2,D] [--kind stock|forced|fast] [--config dryrun.json]

  jit     report only: the one-time builds before the stages that need them (stock: the stock path's JIT GEMM; forced:
          B2's forced-stock layer; fast: v2f's Triton decoder and GEMMs through admission's checks, then H and D)
  stock   (the 297e54fd stock tree) writes every input once (x per T; ids / tw per item, T and set U, S, Z, R, and A at
          K2 / M1's shape), the stock Marlin outputs M of the numerics cases, and times M (report only)
  num     (this job's patched tree) Q-N0 (the decoder against the checkpoint's dequant), Q-N5 (the load-time checks), the
          cases (arms L, G, H, D by set; each clean call primed by a call on another input, H8; the plants, H1-H3), K2
          (set A), M1, and for the K / B item B1 / B2 (set S) and K1 (H on S, G on U, alternating inputs, H7)
  time    (patched) one timing block, the five arms in the given order, rep by rep: L (CUDA-graph replay of the chunk
          loop), G, H, D, G2 (real BreakableCUDAGraphCapture replays of [copy -> the node -> copy] with the arm's
          min_routes; G2 is G of a second load, the A/A arm)
  nsys    report only: the crossover (G against min_routes = n on set Z with one expert at n routes), then L, G, H and D
          under nsys in NVTX ranges

Records are RAW: launch row counts, decode-once call counts and hot experts, per-route counts, FP64 sums of squares of
differences and of the reference, per token maxima, bit-mismatch counts, CUDA-event milliseconds, memory counters, md5s
of every input as written and as read, each plant's changed rows. box/v2e_score.py derives every value from them.
The patch's entry points are reached only through the class V2E below (the v2f packet's REPORT.md section 3 names).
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
# ---- the sealed configuration (PREREG section 0, v29: the v2f job, DECISION_fable.md section 4 of the v2f packet);
# tests/v2e_dryrun_local.py may shrink it through --config only
CFG = {
    "shapes": [4096, 8192, 12288, 16384],          # inputs and timing; the rules use rule_shapes, the others are report only
    "rule_shapes": [8192, 16384],
    "sets": ["U", "S", "Z", "R"],                  # timing sets (R report only); A only at K2 / M1's shape
    "num_sets": ["U", "S", "Z"],                   # numerics cases at every rule shape
    "warm": 2, "reps": 7, "b_replays": 200, "b_shapes": [8192, 16384], "b_set": "S",
    "k1": [[8192, 2000], [16384, 300]], "k2_T": 16384, "m1_T": 16384,
    "z_routes": 2048,                              # set Z: uniform plus one local expert at exactly this many routes
    "crossover_T": 16384, "crossover_routes": [512, 1024, 2048, 4096],   # report only (the nsys stage)
    "nsys_shapes": [8192, 16384], "nsys_sets": ["S", "U"], "nsys_reps": 3,
    "items": None,          # None: manifest/items_ext.json
    "standin": None,        # the local dry run's stand-in module (tests/standin_v2e.py); never set on the box
}
ARMS = ("L", "G", "H", "G2", "D")
# kshuffle's column order: position [grp, j, q', t, e] of a 256-column stage holds native column 64 t + 16 j + 4 grp + 2 q' + e
# (v2f DECISION 3.4); the planted block takes its columns in position order, as if the decoder forgot the shuffle


def _kshuffle_drop():
    import torch

    return torch.tensor([64 * t + 16 * j + 4 * grp + 2 * q + e for grp in range(4) for j in range(4) for q in range(2)
                         for t in range(4) for e in range(2)], dtype=torch.long)   # the timed arms: v2d's loop, regrouping only, the patch's default, G of a 2nd load, decode all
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


def route_Z(T, lo, n):
    """Set Z (v2f's threshold case): uniform top-8, then one local expert (seeded) given exactly n routes: tokens that do
    not route to it get it in place of one of their slots that is outside the rank, until it has n (n <= T)."""
    import torch

    g = gen(6, T, lo, n)
    ids, tw = route_U(T)
    ids = ids.clone().long()
    e = lo + int(torch.randint(N_LOCAL, (1,), generator=g))
    has = (ids == e).any(1)
    need = n - int(has.sum())
    if need < 0:
        raise ValueError(f"set Z: expert {e} already has {int(has.sum())} > {n} routes")
    outside = (ids < lo) | (ids >= lo + N_LOCAL)
    cand = torch.nonzero(~has & outside.any(1)).flatten()
    cand = cand[torch.randperm(cand.numel(), generator=g)[:need]]
    if cand.numel() != need:
        raise ValueError(f"set Z: {cand.numel()} tokens can take expert {e}, want {need}")
    slot = outside[cand].float().argmax(1)   # the first slot outside the rank
    ids[cand, slot] = e
    return ids.to(torch.int32).contiguous(), tw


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

        import sglang.srt.layers.moe.muse_spark_wgs.decode as dec
        import sglang.srt.layers.moe.muse_spark_wgs.gemm as gm

        self.adm, self.runner, self.selftest = adm, runner, adm.selftest
        self.decode, self.gemm = dec, gm   # v29: v2f's decoder and expert GEMM (REPORT section 3 of the v2f packet)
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

    # v29 (Fable's stop-rule call section 6, H1-H3; the v2f decision 4.4): every plant writes wrong content (none skips a
    # write and relies on what the memory held) and records where it acted how many rows / entries it changed
    PLANTS_G = ("pos_shift", "ybuf_zero", "slot_swap")             # v2e's three, on arm G (H6)
    PLANTS_H = ("wscratch", "pos_hot", "gs2_gate_up", "kshuffle")  # v2f's Q-N3, on arm H (sets S and Z)
    PLANT_MIN = 64                                                 # each plant's declared minimum effect (rows / entries)

    @contextlib.contextmanager
    def arm(self, name):
        """The arm of a regrouped call: G and G2 regrouping only (min_routes None, v2e's pass), D decode once for every
        routed expert (min_routes 1), H the patch's default (unchanged). run_regrouped is looked up by name at call time
        by FastMoe.forward_regrouped, so the node runs the arm, also when a breakable graph replays it."""
        if name == "H":
            yield
            return
        mr = {"G": None, "G2": None, "D": 1}[name] if isinstance(name, str) else int(name)
        rn = self.runner
        orig = rn.run_regrouped

        def wrapped(*a, **k):
            k["min_routes"] = mr
            return orig(*a, **k)

        rn.run_regrouped = wrapped
        try:
            yield
        finally:
            rn.run_regrouped = orig

    @contextlib.contextmanager
    def hot_calls(self, rec: dict):
        """Counts the host calls of the decode-once kernels (decode_experts, gate_up_silu, down_gain: module attributes
        _hot_group looks up at call time) and the hot experts decode_once_experts picks."""
        rec.update(decode=0, gate_up=0, down=0, hot=[])
        d, g, rn = self.decode, self.gemm, self.runner
        o = (d.decode_experts, g.gate_up_silu, g.down_gain, rn.decode_once_experts)

        def wd(*a, **k):
            rec["decode"] += 1
            return o[0](*a, **k)

        def wg(*a, **k):
            rec["gate_up"] += 1
            return o[1](*a, **k)

        def wn(*a, **k):
            rec["down"] += 1
            return o[2](*a, **k)

        def wh(*a, **k):
            hot = o[3](*a, **k)
            rec["hot"].append([int(e) for e in hot])
            return hot

        d.decode_experts, g.gate_up_silu, g.down_gain, rn.decode_once_experts = wd, wg, wn, wh
        try:
            yield
        finally:
            d.decode_experts, g.gate_up_silu, g.down_gain, rn.decode_once_experts = o

    @contextlib.contextmanager
    def plant(self, kind, fast, info: dict):
        """One planted defect through the patch's call-time names (H1: it writes wrong content). info['changed'] = the rows
        or entries whose value the plant changed, counted where it acts (H2); info['calls'] = the calls it saw."""
        import torch

        info.update(changed=0, calls=0)
        rn, d, g = self.runner, self.decode, self.gemm
        if kind in ("pos_shift", "slot_swap"):
            orig = rn.plan_routes

            def planted(*a, **k):
                plan = orig(*a, **k)
                info["calls"] += 1
                if kind == "pos_shift":   # every local (token, slot) one row further (mod the pass's rows)
                    pos = plan.pos.clone()
                    m = pos >= 0
                    pos[m] = (pos[m] + 1) % int(plan.rows)
                    info["changed"] += int((pos != plan.pos).sum())
                    return plan._replace(pos=pos)
                row_ids = plan.row_ids.clone()   # the first 64-row slot runs the next local expert
                e0 = int(row_ids[0, 0])
                lo = fast.local_start
                row_ids[0:JOB, 0] = lo + (e0 - lo + 1) % N_LOCAL
                info["changed"] += int((row_ids[0:JOB, 0] != plan.row_ids[0:JOB, 0]).sum())
                return plan._replace(row_ids=row_ids)

            target, name = rn, "plan_routes"
        elif kind == "ybuf_zero":
            orig = rn.copy_route_rows

            def planted(y, ybuf, a, b, *rest, **k):   # the second launch: zeros into y[a:b] instead of its rows
                info["calls"] += 1
                if info["calls"] == 2:
                    info["changed"] += int((ybuf[: b - a] != 0).any(1).sum())
                    y[a:b].zero_()
                    return None
                return orig(y, ybuf, a, b, *rest, **k)

            target, name = rn, "copy_route_rows"
        elif kind in ("wscratch", "kshuffle"):
            orig = d.decode_experts

            def planted(bank, experts, out, *, gated, sc6):
                orig(bank, experts, out, gated=gated, sc6=sc6)
                if not gated or info["calls"]:
                    return   # the first gate/up decode of the call only
                info["calls"] += 1
                good = out[0].clone()
                if kind == "wscratch":   # slot 0 holds the next local expert's gate/up weights
                    orig(bank, [(int(experts[0]) + 1) % N_LOCAL], out[0:1], gated=True, sc6=sc6)
                else:                    # one 64-row x 256-column block keeps the bank's column order (the K shuffle dropped)
                    out[0, 0:64, 0:256] = good[0:64, 0:256][:, _kshuffle_drop().to(out.device)]
                info["changed"] += int((out[0] != good).any(1).sum())

            target, name = d, "decode_experts"
        elif kind == "pos_hot":
            orig = rn.plan_hot_rows

            def planted(*a, **k):   # every hot (token, slot) one hot row further (mod the hot rows)
                hp = orig(*a, **k)
                info["calls"] += 1
                pos = hp.pos.clone()
                m = pos >= 0
                pos[m] = hp.base + (pos[m] - hp.base + 1) % int(hp.rows)
                info["changed"] += int((pos != hp.pos).sum())
                return hp._replace(pos=pos)

            target, name = rn, "plan_hot_rows"
        elif kind == "gs2_gate_up":
            orig = g.gate_up_silu

            def planted(x, rows, w, tile_slot, tile_expert, gs, *, out, slot_base, block_m):   # down's global scale for gate/up
                info["calls"] += 1
                gs2 = fast.w2_global_scale
                te = tile_expert.long()
                info["changed"] += int((gs.view(torch.int32)[te] != gs2.view(torch.int32)[te]).sum()) * int(block_m)
                return orig(x, rows, w, tile_slot, tile_expert, gs2, out=out, slot_base=slot_base, block_m=block_m)

            target, name = g, "gate_up_silu"
        else:
            raise ValueError(kind)
        setattr(target, name, planted)
        try:
            yield
        finally:
            setattr(target, name, orig)

    def decoder_vs_checkpoint(self, fast, t) -> dict:
        """Q-N0: decode_experts of all 32 local experts, gate/up and down banks, against the patch's reference dequant
        (selftest._dequant) of the checkpoint's own codes and scale bytes, bit for bit (the products are exact in BF16)."""
        import torch

        st, out = self.selftest, {"experts": N_LOCAL, "prmt": bool(getattr(fast, "prmt", False)), "sc6": bool(getattr(fast, "sc6", False))}
        for bank, gated, kc, ks in ((0, True, "gate_up_proj", "gate_up_proj_weight_scale"), (2, False, "down_proj", "down_proj_weight_scale")):
            codes, sf = t[kc], t[ks]
            buf = torch.empty((1, codes.shape[1], 2 * codes.shape[2]), dtype=torch.bfloat16, device=DEV)
            bad = []
            for e in range(N_LOCAL):
                self.decode.decode_experts(fast.weights[bank], [e], buf, gated=gated, sc6=out["sc6"])
                want = st._dequant(codes[e].to(DEV), sf[e].to(DEV).view(torch.float8_e4m3fn)).to(torch.bfloat16)
                if not torch.equal(buf[0].view(torch.int16), want.view(torch.int16)):
                    bad.append(e)
                want = None
            out["gate_up" if gated else "down"] = {"mismatch_experts": bad, "rows": int(codes.shape[1]), "cols": int(2 * codes.shape[2])}
            buf = None
        return out

    def qn5(self, fast, layer, t) -> dict:
        """Q-N5: the load-time checks on this item: check_decode, decode_once_statistic and regroup_statistic (each at most
        half its bound in the scorer), and the process's failure lists. check_decode reads the checkpoint tensors, which the
        loaded layer no longer holds (admission repacks and frees them), so it gets the item's own (t, as Q-N0)."""
        import types

        import torch

        st = self.selftest
        out = {"regroup_bound": float(st.REGROUP_BOUND), "decode_once_bound": float(st.DECODE_ONCE_BOUND)}
        for k, fn in (("regroup", st.regroup_statistic), ("decode_once", st.decode_once_statistic)):
            try:
                out[k] = float(fn(fast, layer))
            except st.AdmissionRejected as exc:
                out[k], out[k + "_rejected"] = None, f"AdmissionRejected: {exc}"[:300]
        try:
            ck = types.SimpleNamespace(gate_up_proj=t["gate_up_proj"].to(DEV), down_proj=t["down_proj"].to(DEV),
                                       gate_up_proj_weight_scale=t["gate_up_proj_weight_scale"].to(DEV).view(torch.float8_e4m3fn),
                                       down_proj_weight_scale=t["down_proj_weight_scale"].to(DEV).view(torch.float8_e4m3fn))
            out["check_decode"] = str(st.check_decode(fast, ck, check_time=lambda *_: None))
            ck = None
        except Exception as exc:  # noqa: BLE001 - recorded; the scorer FAILS anything but "decode:exact"
            out["check_decode"] = f"{type(exc).__name__}: {exc}"[:300]
        out["regroup_failed"] = [str(x) for x in self.runner.REGROUP_FAILED]
        out["decode_once_failed"] = [str(x) for x in self.runner.DECODE_ONCE_FAILED]
        return out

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
                elif rs == "Z":
                    ids, tw = route_Z(T, lo, CFG["z_routes"])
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
                if (T in CFG["rule_shapes"] and rs in CFG["num_sets"]) or rs == "A":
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


ARMS_BY_SET = {"U": ("L", "G", "D"), "S": ("L", "G", "H"), "Z": ("G", "H"), "A": ("G", "H")}


def stage_num(a, out: Path, res: dict) -> dict:
    """v29 numerics (v2f DECISION 4.4-4.5, Fable's stop-rule call H1-H8): per item Q-N0 and Q-N5, the cases (sets U, S,
    Z at every rule shape; A at K2's shape), M1; for the K / B item B1, K1 and B2."""
    import torch

    rp, tc, qc = common(res)
    api = V2E()
    S, W = Scratch(), work()
    k_item = special()[0]
    deadline = time.time() + a.budget_s
    res.update(items={}, loaded={}, stopped=None)
    xs = {}
    for T in sorted(set(CFG["rule_shapes"]) | set(CFG["b_shapes"]) | {T for T, _ in CFG["k1"]} | {CFG["k2_T"], CFG["m1_T"]}):
        xs[T], res["loaded"][f"x_{T}"] = load_t(W / "inputs" / f"x_{T}.bin", torch.bfloat16, (T, H), DEV)

    def inputs(tag, T, rs):
        n = inp_name(tag, T, rs)
        ids, res["loaded"][f"ids_{n}"] = load_t(W / "inputs" / f"ids_{n}.bin", torch.int32, (T, TOP_K), DEV)
        tw, res["loaded"][f"tw_{n}"] = load_t(W / "inputs" / f"tw_{n}.bin", torch.float32, (T, TOP_K), DEV)
        return ids, tw

    def stock_m(tag, T, rs):
        n = inp_name(tag, T, rs)
        m, res["loaded"][f"m_{n}"] = load_t(W / "m_out" / f"{n}.bin", torch.bfloat16, (T, H), DEV)
        return m

    for it in items():
        if time.time() > deadline:
            res["stopped"] = f"budget passed before {it['tag']}"
            break
        tag, lo = it["tag"], 32 * it["rank"]
        rec = {"cases": {}}
        res["items"][tag] = rec
        t_item = time.time()
        layer, norm, hs = build_layer(rp, S, tc, qc, it)
        rec["layer"] = layer_record(layer, hs)
        fast = fast_of(layer)
        write_json(out / "stage_num.json", res)
        if fast is None:
            continue
        tck = rp.rank_tensors(S, it["layer"], it["rank"], {s_: S.load(f"L{it['layer']}.{s_}") for s_ in rp.SMALL})
        guard(rec, "qn5", lambda: api.qn5(fast, layer, tck))
        guard(rec, "qn0", lambda: api.decoder_vs_checkpoint(fast, tck))
        tck = None
        for T in CFG["rule_shapes"]:
            for rs in CFG["num_sets"]:
                guard(rec["cases"], f"{T}_{rs}", lambda: num_case(api, layer, fast, norm, lo, T, rs, xs[T], *inputs(tag, T, rs),
                                                                     stock_m(tag, T, rs)))
                write_json(out / "stage_num.json", res)
        T = CFG["k2_T"]
        guard(rec, "k2", lambda: num_case(api, layer, fast, norm, lo, T, "A", xs[T], *inputs(tag, T, "A"), stock_m(tag, T, "A")))
        rec["m1"] = {}
        for rs in ("S", "A", "U"):
            guard(rec["m1"], rs, lambda: m1_record(api, layer, norm, xs[CFG["m1_T"]], *inputs(tag, CFG["m1_T"], rs)))
        if tag == k_item:
            res["b1"], res["k1"] = {}, {"H": {}, "G": {}}
            for T in CFG["b_shapes"]:
                guard(res["b1"], str(T), lambda: b_record(api, layer, norm, xs[T], *inputs(tag, T, CFG["b_set"]), T))
            for T, n in CFG["k1"]:
                guard(res["k1"]["H"], str(T), lambda: k1_record(api, layer, norm, xs[T], *inputs(tag, T, "S"), n, arm="H"))
                guard(res["k1"]["G"], str(T), lambda: k1_record(api, layer, norm, xs[T], *inputs(tag, T, "U"), n, arm="G"))
            del layer, fast
            torch.cuda.empty_cache()
            sl, snorm, shs = build_layer(rp, S, tc, qc, it, force_stock=True, adm=api.adm)
            res["b2_layer"] = layer_record(sl, shs)
            res["b2"] = {}
            for T in CFG["b_shapes"]:
                guard(res["b2"], str(T), lambda: b_record(api, sl, snorm, xs[T], *inputs(tag, T, CFG["b_set"]), T,
                                                          stock_m=stock_m(tag, T, CFG["b_set"])))
            del sl
        else:
            del layer, fast
        rec["seconds"] = round(time.time() - t_item, 2)
        torch.cuda.empty_cache()
        write_json(out / "stage_num.json", res)
    return res


def arm_call(api, layer, fast, norm, arm, x, ids, tw, out, seq, hot):
    """One call of an arm into out: L v2d's chunk loop (FastMoe.forward); G / G2 / H / D the eager node with the arm's
    min_routes. seq gets the WGS launches' rows, hot the decode-once kernels' calls."""
    if arm == "L":
        with counting(fast, seq):
            out.copy_(fast.forward(hidden_states=x, topk_ids=ids, topk_weights=tw, post_expert_norm=norm))
        return
    with api.arm(arm), counting(fast, seq), api.hot_calls(hot):
        api.node(layer, x, tw, ids, norm, out)


def num_case(api, layer, fast, norm, lo, T, rs, x, ids, tw, m) -> dict:
    """One numerics case: the set's arms (ARMS_BY_SET), each clean call after one call on another input of the same shape
    (H8: x, ids and tw rotated by one row, so reused scratch holds another input's data); the pairs (RAW, pair_stats);
    the planted defects (v2e's on G for U and S; v2f's on H for S and Z)."""
    import torch

    rec = {"counts": local_counts(ids, lo), "arms": {}, "pairs": {}, "plants": {}}
    outs, plans = {}, []
    orig_plan = api.runner.plan_routes

    def counted_plan(*a, **k):
        plan = orig_plan(*a, **k)
        plans.append(int(plan.rows))
        return plan

    for arm in ARMS_BY_SET[rs]:
        o = torch.empty((T, H), dtype=torch.bfloat16, device=x.device)
        arm_call(api, layer, fast, norm, arm, x.roll(1, 0), ids.roll(1, 0), tw.roll(1, 0), torch.empty_like(o), [], {})   # H8
        sync()
        seq, hot = [], {}
        plans.clear()
        api.runner.plan_routes = counted_plan
        try:
            arm_call(api, layer, fast, norm, arm, x, ids, tw, o, seq, hot)
            sync()
        except Exception as exc:  # noqa: BLE001 - the patched node raised on a valid input: the scorer FAILS this case
            return {"patch_error": f"{arm}: {type(exc).__name__}: {exc}"[:400], "traceback": traceback.format_exc()[-2000:],
                    "counts": rec["counts"]}
        finally:
            api.runner.plan_routes = orig_plan
        rec["arms"][arm] = {"launch_rows": seq, "plan_rows": list(plans), "plan_calls": len(plans), "hot": hot}
        outs[arm] = o
    P = rec["pairs"]
    P["GM"], P["GG"] = pair_stats(outs["G"], m), pair_stats(outs["G"], outs["G"])
    if "H" in outs:
        P["HM"], P["HG"], P["HH"] = pair_stats(outs["H"], m), pair_stats(outs["H"], outs["G"]), pair_stats(outs["H"], outs["H"])
    if "L" in outs:
        P["LM"], P["GL"], P["LL"] = pair_stats(outs["L"], m), pair_stats(outs["G"], outs["L"]), pair_stats(outs["L"], outs["L"])
    if "D" in outs:
        P["DG"] = pair_stats(outs["D"], outs["G"])
    rec["zero"] = {a: zero_route_record(outs[a], ids, lo) for a in outs if a != "L"}
    for kind in (api.PLANTS_G if rs in ("U", "S") else ()) + (api.PLANTS_H if rs in ("S", "Z") else ()):
        rec["plants"][kind] = plant_case(api, layer, fast, norm, kind, "G" if kind in api.PLANTS_G else "H", x, ids, tw, outs, T)
    outs.clear()
    return rec


def plant_case(api, layer, fast, norm, kind, arm, x, ids, tw, outs, T) -> dict:
    """One plant (H1, H2) on its arm; H3: its output against the clean output of the same arm and case, and against the
    rule's reference (v2e's: L; v2f's: G)."""
    import torch

    info = {}
    gd = torch.empty((T, H), dtype=torch.bfloat16, device=x.device)
    with api.plant(kind, fast, info):
        arm_call(api, layer, fast, norm, arm, x, ids, tw, gd, [], {})
    sync()
    r = {"arm": arm, "changed": int(info["changed"]), "calls": int(info["calls"]), "min": api.PLANT_MIN, "vs" + arm: pair_stats(gd, outs[arm])}
    r["vsL" if arm == "G" else "vsG"] = pair_stats(gd, outs["L" if arm == "G" else "G"])
    return r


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


def k1_record(api, layer, norm, x, ids, tw, n, *, arm) -> dict:
    """K1 (H7): n calls of the arm back to back into one output buffer, alternating two inputs (the case's and a copy
    rotated by one row), each output compared on the device bit for bit with its own input's synced reference."""
    import torch

    fast = fast_of(layer)
    ins = [(x, ids, tw), (x.roll(1, 0), ids.roll(1, 0), tw.roll(1, 0))]
    refs = []
    for xi, ii, ti in ins:
        r = torch.empty((x.shape[0], H), dtype=torch.bfloat16, device=x.device)
        arm_call(api, layer, fast, norm, arm, xi, ii, ti, r, [], {})
        sync()
        refs.append(r)
    o = torch.empty_like(refs[0])
    bad = torch.zeros(2, dtype=torch.int64, device=x.device)
    t0 = time.time()
    with api.arm(arm):
        for i in range(n):
            k = i % 2
            api.node(layer, ins[k][0], ins[k][2], ins[k][1], norm, o)
            bad[k] += (o.view(torch.int16) != refs[k].view(torch.int16)).any().long()
    sync()
    return {"arm": arm, "calls": n, "inputs": 2, "mismatch_calls": [int(v) for v in bad.tolist()],
            "refs_differ": not torch.equal(refs[0].view(torch.int16), refs[1].view(torch.int16)), "seconds": round(time.time() - t0, 2),
            "nonfinite_ref": int(sum(int((~torch.isfinite(r.float())).sum()) for r in refs))}


def stage_time(a, out: Path, res: dict) -> dict:
    """One timing block (v2f DECISION 4.3; Fable's stop-rule call 6.3): per (item, set, T) cell the five arms in this
    block's order, rep by rep: L a CUDA graph of the chunk loop; G, H, D and G2 (G of the A/A arm's own load) real
    BreakableCUDAGraphCapture replays of [copy -> the node -> copy], the arm's min_routes active at capture and replay.
    Every arm's eager path (WGS launch rows, decode-once calls) is recorded first. The scorer pairs arms within a rep."""
    import torch
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
        BreakableCUDAGraph, BreakableCUDAGraphCapture)
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import enable_breakable_cuda_graph

    rp, tc, qc = common(res)
    api = V2E()
    S, W = Scratch(), work()
    order = a.order.split(",")
    assert sorted(order) == sorted(ARMS), order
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
        res["layers"][tag] = {"L": layer_record(la, ha), "G2": layer_record(lb, hb)}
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
                cell = {"paths": {}, "counts": local_counts(ids, lo), "ms": {k: [] for k in order}, "wall_ms": {k: [] for k in order},
                        "bcg": {}}
                runs = {}
                seq = []
                with counting(fa, seq):
                    fa.forward(hidden_states=x, topk_ids=ids, topk_weights=tw, post_expert_norm=norm_a)
                sync()
                cell["paths"]["L"] = {"launch_rows": seq}
                gl = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gl, pool=pool):
                    fa.forward(hidden_states=x, topk_ids=ids, topk_weights=tw, post_expert_norm=norm_a)
                runs["L"] = (gl.replay, gl)
                for arm, lay, nrm, fst in (("G", la, norm_a, fa), ("H", la, norm_a, fa), ("D", la, norm_a, fa), ("G2", lb, norm_b, fb)):
                    o = torch.empty((T, H), dtype=torch.bfloat16, device=x.device)
                    seq, hot = [], {}
                    with api.arm(arm), counting(fst, seq), api.hot_calls(hot):
                        api.node(lay, x, tw, ids, nrm, o)
                    sync()
                    cell["paths"][arm] = {"launch_rows": seq, "hot": hot}
                    bg, res_g = BreakableCUDAGraph(), torch.empty_like(o)

                    def gfwd(lay=lay, nrm=nrm, o=o, res_g=res_g):
                        xin = x * 1
                        api.node(lay, xin, tw, ids, nrm, o)
                        res_g.copy_(o)

                    with api.arm(arm), enable_breakable_cuda_graph():
                        gfwd()
                        gfwd()
                        sync()
                        with BreakableCUDAGraphCapture(cuda_graph=bg, pool=pool, stream=torch.cuda.Stream()):
                            gfwd()
                    sync()
                    cell["bcg"][arm] = {"segments": len(bg._segments), "breaks": len(bg._break_fns)}

                    def replay(bg=bg, arm=arm):
                        with api.arm(arm), enable_breakable_cuda_graph():
                            bg.replay()

                    runs[arm] = (replay, bg, o, res_g)
                tm = Timer()
                for _ in range(CFG["warm"]):
                    for arm in order:
                        runs[arm][0]()
                for _ in range(CFG["reps"]):
                    for arm in order:
                        ms, wall = tm(runs[arm][0])
                        cell["ms"][arm].append(ms)
                        cell["wall_ms"][arm].append(wall)
                res["cells"][f"{tag}|{rs}|{T}"] = cell
                runs.clear()
                ids = tw = None
        la = lb = fa = fb = None
        res["layers"][tag]["seconds"] = round(time.time() - t_item, 2)
        torch.cuda.empty_cache()
        write_json(out / "stage_time.json", res)
    return res


def stage_nsys(a, out: Path, res: dict) -> dict:
    """Report only: (1) the crossover (v2f DECISION 4.3): eager CUDA-event times of G and of min_routes = n on set Z with
    one expert at exactly n routes, for every n of crossover_routes; (2) L, G, H and D of one item under the profiler,
    interleaved, every call and every step in an NVTX range (plan, launch, copy, finalize, decode, gate_up, down)."""
    import torch

    rp, tc, qc = common(res)
    api = V2E()
    S, W = Scratch(), work()
    tag = special()[1]
    it = next(i for i in items() if i["tag"] == tag)
    lo = 32 * it["rank"]
    layer, norm, hs = build_layer(rp, S, tc, qc, it)
    fast = fast_of(layer)
    res.update(item=tag, layer=layer_record(layer, hs), ranges=[], crossover={})
    if fast is None:
        return res
    T = CFG["crossover_T"]
    x = x_input(T).to(DEV)
    o = torch.empty((T, H), dtype=torch.bfloat16, device=DEV)
    tm = Timer()
    for n in CFG["crossover_routes"]:
        ids, tw = route_Z(T, lo, n)
        ids, tw = ids.to(DEV), tw.to(DEV)
        row = {}
        for arm in ("G", n):
            hot = {}
            with api.arm(arm), api.hot_calls(hot):
                api.node(layer, x, tw, ids, norm, o)
            sync()
            ms = []
            with api.arm(arm):
                for _ in range(5):
                    ms.append(tm(lambda: api.node(layer, x, tw, ids, norm, o))[0])
            row["G" if arm == "G" else "min_routes_n"] = {"ms": ms, "hot": hot["hot"], "decode_calls": hot["decode"]}
        res["crossover"][str(n)] = row
    nv = torch.cuda.nvtx

    def wrap(fn, label):
        def w(*a_, **k):
            nv.range_push(label)
            try:
                return fn(*a_, **k)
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

    fin_mod, fin_name = api.finalize_site()
    sites = [(api.runner, "plan_routes", "plan"), (api.runner, "copy_route_rows", "copy"), (fin_mod, fin_name, "finalize"),
             (api.runner, "plan_hot_rows", "plan_hot"), (api.decode, "decode_experts", "decode"), (api.gemm, "gate_up_silu", "gate_up"),
             (api.gemm, "down_gain", "down")]
    origs = [getattr(m_, n_) for m_, n_, _ in sites]
    for (m_, n_, label), f in zip(sites, origs):
        setattr(m_, n_, wrap(f, label))
    ext0 = fast.ext
    fast.ext = NvtxExt(ext0)
    try:
        cases = []
        for T in CFG["nsys_shapes"]:
            for rs in CFG["nsys_sets"]:
                n = inp_name(tag, T, rs)
                ids, _ = load_t(W / "inputs" / f"ids_{n}.bin", torch.int32, (T, TOP_K), DEV)
                tw, _ = load_t(W / "inputs" / f"tw_{n}.bin", torch.float32, (T, TOP_K), DEV)
                xx, _ = load_t(W / "inputs" / f"x_{T}.bin", torch.bfloat16, (T, H), DEV)
                cases.append((T, rs, xx, ids, tw, torch.empty((T, H), dtype=torch.bfloat16, device=DEV)))
        for T, rs, xx, ids, tw, g in cases:   # warm, outside the profiled range
            for arm in ("L", "G", "H", "D"):
                arm_call(api, layer, fast, norm, arm, xx, ids, tw, g, [], {})
        sync()
        torch.cuda.cudart().cudaProfilerStart()
        for i in range(CFG["nsys_reps"]):
            for T, rs, xx, ids, tw, g in cases:
                for arm in ("L", "G", "H", "D") if i % 2 == 0 else ("D", "H", "G", "L"):
                    label = f"{arm} {T} {rs} {i}"
                    nv.range_push(label)
                    arm_call(api, layer, fast, norm, arm, xx, ids, tw, g, [], {})
                    sync()
                    nv.range_pop()
                    res["ranges"].append(label)
        torch.cuda.cudart().cudaProfilerStop()
    finally:
        for (m_, n_, _), f in zip(sites, origs):
            setattr(m_, n_, f)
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
    forced, fastk = a.kind == "forced", a.kind == "fast"
    api = V2E() if (forced or fastk) else None
    t0 = time.time()
    layer, norm, hs = build_layer(rp, S, tc, qc, it, force_stock=forced, adm=api.adm if forced else None)
    res["layer"] = layer_record(layer, hs)   # fast: admission ran the decode-once checks (v2f's Triton kernels) in the hook
    lo = 32 * it["rank"]
    if fastk:
        plan = [("S", T, "H") for T in CFG["rule_shapes"]] + [("U", CFG["rule_shapes"][0], "D")]
    elif forced:
        plan = [("U", CFG["b_shapes"][0], None)]
    else:
        plan = [("U", CFG["shapes"][0], None), ("R", CFG["shapes"][0], None), ("R", CFG["shapes"][-1], None)]
    for rs, T, arm in plan:
        t0 = time.time()
        ids, tw = route_U(T) if rs == "U" else (route_S(T, lo) if rs == "S" else route_R(T, it["layer"], S)[:2])
        x, ids, tw = x_input(T).to(DEV), ids.to(DEV), tw.to(DEV)
        o = torch.empty((T, H), dtype=torch.bfloat16, device=DEV)

        def fwd():
            if arm is None:
                layer.forward(x, tw, ids, norm)
            else:
                with api.arm(arm):
                    api.node(layer, x, tw, ids, norm, o)

        t1 = time.time()
        fwd()
        sync()
        t2 = time.time()
        fwd()   # the second call: everything built
        sync()
        res["calls"].append({"routes": rs, "T": T, "arm": arm, "route_s": round(t1 - t0, 2), "first_forward_s": round(t2 - t1, 2),
                             "second_forward_s": round(time.time() - t2, 3)})
        write_json(out / "stage_jit.json", res)
        x = ids = tw = o = None
    layer = None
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
    ap.add_argument("--kind", choices=("stock", "forced", "fast"), default="stock")   # the jit stage's kind (v28; fast: v29)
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
