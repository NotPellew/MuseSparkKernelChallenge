#!/usr/bin/env python3
"""M0e box measurement (PREREG_m0e.md), inside the judge image; one stage per process (run_m0e.sh). v13/v14: the one-build
patch (serving/m0e_reshape_20261109_v3/BOXJOB_HANDOFF.md): one library per scale family, no small build, no
SMALL_BLOCK_BOUNDS, so no Part A and no bounds for Part B. v14: the self-test's 32-row iso1024 calls are back, on the one
build and under MAIN_BLOCK_BOUNDS, so every item records two block runs, t32 (32 runner calls of 32 rows) and main (one
runner call), and plants its defects through both.

  warm    build the SC6 library; then, on SYNTHETIC layers, full production admission and the real quantization hook
          with the main and mixed gates opened to warm-up-only infinity; both are restored and recorded before and after
  part_b  held-out items: production admission, then the clean records in production order (32 x 32 rows, then one
          call of 384/384/256), the planted defects through both runs, the mixed-route mutants, and once the real hook
          and forward
  decode  REPORT ONLY (v14 addition, Yannic 2026-11-09; v15: its own process): after Part B's process has exited and its
          records and exit code are saved, the decode-width rows (decode_rows below) of every item Part B admitted. It
          reads Part B's item records read-only (--part-b) and writes only under --out; never a verdict input

Every record carries its launch sequence, torch allocated / reserved peaks and inverse / reference phase times;
the scorer recomputes every expectation itself. Positions and statistics only: no weight or scale value.
Reuses by pinned md5: realprobe.py (real layer and norm construction, server publish, configs) and gate_lib.py
(the defect planters and dose). The M0e package comes from the tree.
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
PINS = {REPO / "serving/m0_20261104_realprobe/box/realprobe.py": "29f0846e1981e24db25d4bfebb650044",
        REPO / "serving/m0_20261104_gate/box/gate_lib.py": "610a74c0301c2bfc4a8379bdb484892e"}
MAN = M0E / "manifest"
DEV = os.environ.get("M0E_DEVICE", "cuda")
EXPERT_P, ROW_P = 5, 7  # planted expert block, its planted row
Q_EXPERT_SHARE, K_EPS = 0.465, 3.8e-3
REQUIRED = {"Q-expert": "bias", "K-expert": "bias", "K-expert-neg": "bias", "K-scale16": "excess", "O-group16": "excess"}
MIXED_MUTANTS = ("drop_second_route", "weight_pairing", "expert_swap")
HOOK_WIDTHS = (1, 8, 33, 400)
NATIVES = ("gate_up_proj", "gate_up_proj_weight_scale", "down_proj", "down_proj_weight_scale")
# v14 REPORT ONLY (Yannic, 2026-11-09; Opus's re-check of 8c74d628, note N2): decode-width rows, never a verdict input.
# v15 (Sol's re-check of v14, finding 1): they run only in the separate `decode` stage, after Part B is saved.
DECODE_WIDTHS = (1, 8)       # tokens per launch: one n-tile (wgs_seg<PB, 1>), the instance decode uses at 1-8 tokens
# Warm-up process only: the block gates admit any finite statistic. Never a calibration, never scored as one.
WARMUP_ONLY_BOUNDS = (float("inf"), float("inf"))  # warm-up only: synthetic weights, plumbing, never a calibration
WARMUP_ONLY_MIXED = float("inf")


def load_pinned(name, path):
    if hashlib.md5(Path(path).read_bytes()).hexdigest() != PINS[path]:
        raise SystemExit(f"PIN MISMATCH {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(p: Path, v):
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(v, default=str))
    t.replace(p)


def progress(out: Path, s: str):
    t = out / "progress.tmp"
    t.write_text(f"{s}\n{now()}\n")
    t.replace(out / "progress.txt")


# --------------------------------------------------------------------------------------------- inputs
class Scratch:
    """The fetcher's output (<scratch>/<id>.bin, written atomically when complete), for this plan's ids."""

    def __init__(self):
        self.dir = Path(os.environ.get("RP_SCRATCH", "/nonexistent"))
        self.fetch = Path(os.environ.get("RP_FETCH_DIR", "/nonexistent"))
        self.items = {it["id"]: it for it in json.loads((MAN / "fetch_plan.json").read_text())["items"]}

    def finished(self) -> bool:
        if (self.fetch / "FETCH_ABORT.json").exists() or (self.fetch / "fetcher.exitcode").exists():
            return True
        try:
            return json.loads((self.fetch / "fetch_state.json").read_text()).get("status") in ("complete", "stopped", "aborted", "refused")
        except Exception:  # noqa: BLE001
            return False

    def wait(self, ids, deadline: float, out: Path, label: str) -> bool:
        while not all((self.dir / f"{i}.bin").exists() for i in ids):
            if self.finished() or time.time() > deadline:
                return all((self.dir / f"{i}.bin").exists() for i in ids)
            progress(out, f"wait:{label}")
            time.sleep(0.5)
        return True

    def load(self, iid: str, device=None):
        import torch

        it = self.items[iid]
        p, n = self.dir / f"{iid}.bin", it["end"] - it["start"]
        if p.stat().st_size != n:
            raise RuntimeError(f"{iid}: {p.stat().st_size} B on disk != planned {n}")
        dt = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32, "BF16": torch.bfloat16}[it["dtype"]]
        t = torch.from_file(str(p), shared=False, size=n, dtype=torch.uint8).view(dt).reshape(it["shape"])
        return t.to(device) if device is not None else t


PHASES: dict = {"inverse_s": [], "reference_s": []}


def _timed(fn, key):
    def wrapper(*args, **kw):
        import torch

        t0 = time.perf_counter()
        try:
            return fn(*args, **kw)
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            PHASES[key].append(round(time.perf_counter() - t0, 4))

    return wrapper


def modules():
    rp = load_pinned("realprobe", next(p for p in PINS if p.name == "realprobe.py"))
    gl = load_pinned("gate_lib", next(p for p in PINS if p.name == "gate_lib.py"))
    import sglang.srt.layers.moe.muse_spark_wgs.admission as adm

    # Instrumentation only: the same functions, timed (admission and selftest look them up at call time).
    adm.packing.verify_banks = _timed(adm.packing.verify_banks, "inverse_s")
    adm.selftest._reference = _timed(adm.selftest._reference, "reference_s")
    cap = []

    class Cap(logging.Handler):
        def emit(self, record):
            cap.append(record.getMessage())

    adm.logger.addHandler(Cap())
    adm.logger.setLevel(logging.INFO)
    return rp, gl, adm, cap


@contextlib.contextmanager
def ep_rank(rank: int, size: int = 8):
    """One GPU stands for one EP8 rank: get_parallel() reports EP `size`, rank `rank` (nothing else is read)."""
    import sglang.srt.runtime_context as rc

    orig = rc.get_parallel
    rc.get_parallel = lambda: types.SimpleNamespace(moe_ep_size=size, moe_ep_rank=rank)
    try:
        yield
    finally:
        rc.get_parallel = orig


@contextlib.contextmanager
def item_meter(rec: dict):
    """Per item: torch allocated / reserved peaks and the inverse / reference phase times."""
    import torch

    for v in PHASES.values():
        v.clear()
    torch.cuda.reset_peak_memory_stats()
    try:
        yield
    finally:
        torch.cuda.synchronize()
        rec["memory"] = {"max_allocated": int(torch.cuda.max_memory_allocated()), "max_reserved": int(torch.cuda.max_memory_reserved()),
                         "allocated_end": int(torch.cuda.memory_allocated())}
        rec["phases"] = {k: list(v) for k, v in PHASES.items()}


class CountingExt:
    """Appends (build, tokens) of every launch to one shared sequence, for the hard path check."""

    def __init__(self, ext, build, seq):
        self.ext, self.build, self.seq, self.__name__ = ext, build, seq, ext.__name__

    def wgs_moe_forward(self, *args):  # v13: the one-build patch's entry point (build._FUNCTIONS)
        self.seq.append([self.build, int(args[2].shape[0])])
        return self.ext.wgs_moe_forward(*args)


def build_of(defines) -> str:
    """v13: the scale family of ONE build's define tuple. The pinned realprobe.build_of matches the old -DOKC_* flags and
    would call every one-build library LUT (BOXJOB_HANDOFF.md section 2), so this local mapping replaces it."""
    d = set(defines)
    if "-DWGS_PRMT_SCALES=1" in d and "-DWGS_SC6_SCALES=1" in d:
        return "SC6"
    if "-DWGS_PRMT_SCALES=1" in d:
        return "PRMT"
    return "LUT"


# --------------------------------------------------------------------------------------------- pieces
def build_fast(adm, layer):
    """The FastMoe admission build, without its checks (defects): same defines, bank and slots (v13: one build)."""
    s13, s2 = layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale
    prmt = adm.packing.scales_prmt_exact(s13, s2)
    sc6 = prmt and adm.packing.scales_sc6_exact(s13, s2)
    defines = adm.build.kernel_defines(prmt=prmt, sc6=sc6)
    ext = adm.build.load_kernel(defines, deadline=time.monotonic() + adm.build.BUILD_TIMEOUT_S)
    banks = adm.packing.build_banks(layer, sc6=sc6)
    norm = layer._modules["post_expert_norm"]
    fast = adm.runner.FastMoe(weights=adm._weight_slots(layer, banks=banks, norm_w=adm._kernel_norm_weight(norm)),
                              local_start=int(layer.local_expert_offset), defines=defines, ext=ext, post_expert_norm=norm,
                              device=layer.gate_up_proj.device)
    return fast, sc6


def run_build(adm, fast, build, x, ids, tw):
    """iso1024 through the one build: main = one runner call (chunks 384/384/256); t32 = 32 runner calls of one block of
    32 rows each (selftest._check_blocks, v14). There is no other build."""
    import torch

    if build == "main":
        return adm.runner.run(fast, x=x, ids=ids, tw=tw)
    if build != "t32":
        raise ValueError(f"no {build} run in the one-build patch")
    rows = x.shape[0] // 32
    return torch.cat([adm.runner.run(fast, x=x[i:i + rows], ids=ids[i:i + rows], tw=tw[i:i + rows]) for i in range(0, x.shape[0], rows)])


def path_record(adm, fast, x, ids, tw) -> tuple:
    """The clean iso1024 runs in production order (selftest._check_blocks: 32 calls of 32 rows, then one call of
    384/384/256), recorded with the define list, the loaded library name and the exact launch sequence; the scorer
    recomputes the expectation. One build: every launch is labelled `main` (the one extension); the record keeps its
    list-of-builds shape with one entry."""
    seq = []
    main = fast.ext
    fast.ext = CountingExt(main, "main", seq)
    try:
        outs = {b: run_build(adm, fast, b, x, ids, tw) for b in ("t32", "main")}   # v14: production order
    finally:
        fast.ext = main
    rec = {"defines": [list(fast.defines)], "names": [main.__name__], "sequence": seq,
           "cuda_sha256": hashlib.sha256(adm.build.cuda_source().encode()).hexdigest()}
    return rec, outs


def block_rec(adm, out, ref) -> dict:
    bias, excess = adm.selftest.block_stats(out, ref, blocks=32)
    return {"bias": [float(v) for v in bias], "excess": [float(v) for v in excess]}


def decode_rows(adm, fast, x, ids, tw, ref) -> dict:
    """REPORT ONLY (v14; Yannic, 2026-11-09; Opus's re-check of 8c74d628, note N2). The load-time self-test runs the
    per-segment code at 4 n-tiles (the 32-row calls) and wider; decode at 1-8 tokens runs its 1-n-tile instance,
    wgs_seg<PB, 1>, which no load-time launch reaches. Here, per width T in DECODE_WIDTHS, 32 runner calls, one per local
    expert e, each of iso1024 block e's first T rows (one local route per row, so T tokens of one expert: one n-tile),
    compared with the item's own FP64 reference rows by selftest.block_stats, the block check's statistics: per expert
    (blocks = 32: one row per block at T = 1, eight at T = 8) and pooled over all experts (blocks = 1). Recorded: finiteness,
    the statistics, or the error text. v15: called only by stage_decode, a separate process that starts after Part B's
    process has exited and its records are saved (run_m0e.sh decode_report_only); any exception is recorded here."""
    import torch

    out = {}
    for t in DECODE_WIDTHS:
        rec = {"T": t, "calls": 32, "finite": None, "per_expert": None, "pooled": None, "error": None}
        out[f"t{t}"] = rec
        try:
            per = x.shape[0] // 32
            idx = torch.cat([torch.arange(e * per, e * per + t, device=ref.device) for e in range(32)])
            got = torch.cat([adm.runner.run(fast, x=x[e * per:e * per + t], ids=ids[e * per:e * per + t], tw=tw[e * per:e * per + t])
                             for e in range(32)])
            rec["finite"] = bool(torch.isfinite(got.float()).all())
            r = ref[idx]
            bias, excess = adm.selftest.block_stats(got, r, blocks=32)
            rec["per_expert"] = {"bias": [float(v) for v in bias], "excess": [float(v) for v in excess]}
            pb, pe = adm.selftest.block_stats(got, r, blocks=1)
            rec["pooled"] = {"bias": float(pb[0]), "excess": float(pe[0])}
        except Exception as exc:  # noqa: BLE001  (report only: recorded, never raised)
            rec["error"] = f"{type(exc).__name__}: {exc}"[:400]
    return out


def reference(adm, layer, fast, x, ids, tw, lo):
    # v13: the one-build FastMoe has 5 weight slots and named accessors (runner.FastMoe)
    return adm.selftest._reference(layer=layer, x=x, ids=ids, tw=tw, gs13=fast.w13_global_scale, gs2=fast.w2_global_scale,
                                   eff=1.0 + fast.norm_weight.double(), lo=lo, check_time=lambda s: None)


def plant(adm, gl, layer, fast, build, x, ids, tw, ref, clean) -> list:
    """The required block defects on local expert EXPERT_P through one build, each with its achieved dose."""
    import torch

    blk = slice(32 * EXPERT_P, 32 * EXPERT_P + 32)
    mask = torch.zeros(ref.shape[0], dtype=torch.bool, device=ref.device)
    mask[blk] = True
    eff = layer._modules["post_expert_norm"]._get_effective_weight().detach().to(torch.bfloat16).float()
    jstar = int(eff.argmax())

    def rec(name, o, **kw):
        bias, excess = adm.selftest.block_stats(o, ref, blocks=32)
        return {"defect": name, "build": build, "stat": REQUIRED[name], "bias": float(bias[EXPERT_P]), "excess": float(excess[EXPERT_P]),
                "dose": gl.dose(o, clean, blk), **kw}

    out = [rec("Q-expert", gl.bump(clean, mask, Q_EXPERT_SHARE, 1), share=Q_EXPERT_SHARE)]
    for name, fac in (("K-expert", 1.0 + K_EPS), ("K-expert-neg", 1.0 - K_EPS)):
        tw2 = tw.clone()
        tw2[blk, 0] *= fac
        out.append(rec(name, run_build(adm, fast, build, x, ids, tw2), factor=fac))
    sf, change = gl.scale_bytes_defect(layer.down_proj_weight_scale, EXPERT_P, jstar, 16)
    shim = types.SimpleNamespace(gate_up_proj=layer.gate_up_proj, gate_up_proj_weight_scale=layer.gate_up_proj_weight_scale,
                                 down_proj=layer.down_proj, down_proj_weight_scale=sf, local_expert_offset=layer.local_expert_offset,
                                 gate_up_proj_weight_scale_2=layer.gate_up_proj_weight_scale_2,
                                 down_proj_weight_scale_2=layer.down_proj_weight_scale_2, _modules=layer._modules)
    f2, _ = build_fast(adm, shim)
    out.append(rec("K-scale16", run_build(adm, f2, build, x, ids, tw), scale_change=change, same_build=f2.defines == fast.defines))
    del f2, shim, sf
    o = clean.clone()
    j0 = 16 * (jstar // 16)
    r = 32 * EXPERT_P + ROW_P
    o[r, j0:j0 + 16] = (o[r, j0:j0 + 16].double() * 2).float().to(torch.bfloat16)
    out.append(rec("O-group16", o, group_start=j0, row=r))
    return out


def mixed_rec(adm, fast, layer, lo, n_glob) -> dict:
    """The loose mixed-route statistic on the clean batch and on the three kernel-input mutants (T784). A
    mutant the statistic rejects (nonzero empty row, nonfinite output) records None and the rejection text."""
    import torch

    st = adm.selftest
    x, ids, tw, n_local = st.mixed_batch(st._MIXED_TOKENS, n_glob, lo, st._MIXED_SEED, fast.device)
    ref = reference(adm, layer, fast, x, ids, tw, lo)
    stat = lambda o: st.mixed_statistic(out=o, ref=ref, ids=ids, tw=tw, lo=lo, n_local=n_local)  # noqa: E731
    local = (ids >= lo) & (ids < lo + 32)
    tok, slot = torch.arange(ids.shape[0], device=ids.device)[:, None], torch.arange(8, device=ids.device)[None, :]
    outside = (lo + 32 + (tok + 37 * slot) % (n_glob - 32)) % n_glob  # the id mixed_batch gives a non-local slot
    order = torch.where(local, tw, torch.full_like(tw, -1.0)).argsort(dim=1, descending=True)
    rows2, rows1 = torch.nonzero(n_local >= 2).flatten(), torch.nonzero(n_local >= 1).flatten()
    drop = ids.clone()
    drop[rows2, order[rows2, 1]] = outside[rows2, order[rows2, 1]].to(drop.dtype)
    pair = tw.clone()
    for i in rows2.tolist():
        s = [int(v) for v in torch.nonzero(local[i]).flatten()]
        vals = [float(tw[i, k]) for k in s]
        for k, v in zip(s, vals[1:] + vals[:1]):
            pair[i, k] = v
    swap = ids.clone()
    swap[rows1, order[rows1, 0]] = (lo + (ids[rows1, order[rows1, 0]] - lo + 16) % 32).to(swap.dtype)
    rec = {"clean": stat(adm.runner.run(fast, x=x, ids=ids, tw=tw)), "bound": st.MIXED_BOUND}
    for name, (i2, t2) in {"drop_second_route": (drop, tw), "weight_pairing": (ids, pair), "expert_swap": (swap, tw)}.items():
        try:
            rec[name] = stat(adm.runner.run(fast, x=x, ids=i2, tw=t2))
        except st.AdmissionRejected as exc:
            rec[name] = None
            rec[name + "_witness"] = f"AdmissionRejected: {exc}"
    return rec


def item_tensors(rp, S, L, r, tc):
    small = {s: S.load(f"L{L}.{s}") for s in rp.SMALL}
    t = rp.rank_tensors(S, L, r, small)
    norm = rp.real_post_norm(small["post_expert_norm.weight"], float(tc["post_norm_eps"]), L)
    return t, norm


def iso_inputs(adm, lo, dev):
    st = adm.selftest
    return st._isolation(st._ISO_TOKENS, 256, lo, st._ISO_SEED, dev)


def hook_rec(rp, adm, qc, t, norm, lo, rank) -> dict:
    """The real quantization hook on a fresh layer (fast path expected), then the experts forward vs runner.run."""
    import torch

    layer = rp.real_layer(qc, lo, t, norm)
    with ep_rank(rank):
        layer.quant_method.process_weights_after_loading(layer)
    fast = layer.fast_moe
    rec = {"fast": fast is not None, "natives_freed": [n for n in NATIVES if n not in layer._parameters],
           "buffers": sorted(k for k, _ in layer.named_buffers() if k.startswith("_fast_moe")),
           "update_refusal": layer.__dict__.get("_derived_weight_cache_error"), "forwards": []}
    if fast is None:
        return rec
    st = adm.selftest
    for T in HOOK_WIDTHS:
        x, ids, tw = st._synthetic(T, 256, lo, 500 + T, fast.device)
        y = layer._forward_marlin(x, tw, ids, layer.post_expert_norm)
        z = adm.runner.run(fast, x=x, ids=ids, tw=tw)
        rec["forwards"].append({"T": T, "finite": bool(torch.isfinite(y.float()).all()),
                                "equal_to_runner": bool(torch.equal(y.view(torch.int16), z.view(torch.int16)))})
    del layer, fast
    return rec


def admit(adm, cap, layer, rank) -> tuple:
    n0, t0 = len(cap), time.time()
    try:
        with ep_rank(rank):
            fast = adm.prepare_layer(layer, group_size=16)
        outcome = "fast" if fast is not None else "stock"
    except adm.FastMoeIntegrityError as exc:
        fast, outcome = None, f"integrity: {exc}"
    return fast, {"outcome": outcome, "seconds": round(time.time() - t0, 2), "log": cap[n0:][-4:]}


# --------------------------------------------------------------------------------------------- stages
def synthetic_tensors(gen, dev):
    import torch

    u8 = lambda *s: torch.randint(0, 256, s, generator=gen, dtype=torch.uint8).to(dev)  # noqa: E731
    sc = lambda *s: torch.randint(0x40, 0x48, s, generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn).to(dev)  # noqa: E731
    return {"gate_up_proj": u8(32, 8192, 2048), "gate_up_proj_weight_scale": sc(32, 8192, 256), "down_proj": u8(32, 4096, 2048),
            "down_proj_weight_scale": sc(32, 4096, 256), "gate_up_proj_weight_scale_2": torch.full((32, 2), 2.0**-9, device=dev),
            "down_proj_weight_scale_2": torch.full((32,), 2.0**-9, device=dev),
            "gate_up_proj_input_scale": torch.ones((32, 2), device=dev), "down_proj_input_scale": torch.ones((32,), device=dev)}


def stage_warm(a, out: Path, res: dict) -> dict:
    import torch

    rp, gl, adm, cap = modules()
    st = adm.selftest
    res["server"] = rp.publish_judge()
    tc, q = rp.official_configs()
    qc = rp.quant_config(q)
    torch.set_grad_enabled(False)
    t0 = time.time()
    defines = adm.build.kernel_defines(prmt=True, sc6=True)   # v13: one define tuple, one library
    progress(out, "cpu:warm:build:0")
    adm.build.load_kernel(defines, deadline=time.monotonic() + adm.build.BUILD_TIMEOUT_S)
    res["built"] = [round(time.time() - t0, 1)]
    gen = torch.Generator(device="cpu").manual_seed(1)
    norm = rp.real_post_norm(torch.zeros(4096, dtype=torch.bfloat16), 1e-8, 1)
    sealed = {"main": st.MAIN_BLOCK_BOUNDS, "mixed": st.MIXED_BOUND}
    as_rec = lambda: {"main": list(st.MAIN_BLOCK_BOUNDS), "mixed": st.MIXED_BOUND}  # noqa: E731
    res["bounds_before"] = as_rec()
    # The real-weight thresholds would judge synthetic numerics: the warm-up checks plumbing only, so both gates are
    # opened for this throwaway process and restored before it ends (scored: before == after == sealed). v13: the
    # small-build gate no longer exists.
    st.MAIN_BLOCK_BOUNDS, st.MIXED_BOUND = WARMUP_ONLY_BOUNDS, WARMUP_ONLY_MIXED
    rec = {"bounds_used": "WARMUP_ONLY (inf) for the main and mixed gates: synthetic weights, not a calibration"}
    try:
        with item_meter(rec):
            progress(out, "gpu:warm:admission")
            t = synthetic_tensors(gen, DEV)
            layer = rp.real_layer(qc, 64, t, norm)
            fast, rec["admission"] = admit(adm, cap, layer, 2)
            if fast is not None:
                x, ids, tw = iso_inputs(adm, 64, fast.device)
                ref = reference(adm, layer, fast, x, ids, tw, 64)
                rec["path"], outs = path_record(adm, fast, x, ids, tw)
                rec["clean"] = {b: block_rec(adm, o, ref) for b, o in outs.items()}
                progress(out, "gpu:warm:hook")
                rec["hook"] = hook_rec(rp, adm, qc, t, norm, 64, 2)
            del layer, fast
    finally:
        st.MAIN_BLOCK_BOUNDS, st.MIXED_BOUND = sealed["main"], sealed["mixed"]
    res["throwaway"] = rec
    res["bounds_after"] = as_rec()
    res["bounds_restored"] = st.MAIN_BLOCK_BOUNDS == sealed["main"] and st.MIXED_BOUND == sealed["mixed"]
    res["seconds"] = round(time.time() - t0, 1)
    res["verdict"] = "DONE"
    return res


def run_items(a, out: Path, res: dict, part: str, per_item) -> dict:
    import torch

    rp, gl, adm, cap = modules()
    res["server"] = rp.publish_judge()
    tc, q = rp.official_configs()
    qc = rp.quant_config(q)
    torch.set_grad_enabled(False)
    S = Scratch()
    items = [it for it in json.loads((MAN / "items.json").read_text())["items"] if it["part"] == part]
    deadline = time.time() + a.budget_s
    res.update(items_planned=[it["tag"] for it in items], items_done=[], items_failed=[], started_epoch=time.time())
    (out / "items").mkdir(exist_ok=True)
    for it in items:
        L, r, tag = it["layer"], it["rank"], it["tag"]
        ids = [f"L{L}.{s}" for s in rp.SMALL] + [f"L{L}.r{r}.{s}" for s in rp.BIG]
        if time.time() > deadline or not S.wait(ids, deadline, out, tag):
            res["items_failed"].append({"item": tag, "why": "NO TIME" if time.time() > deadline else "NO DATA"})
            write_json(out / f"stage_{a.stage}.json", res)
            continue
        progress(out, f"gpu:{a.stage}:{tag}")
        t0 = time.time()
        rec = {}
        try:
            with item_meter(rec):
                per_item(rp, gl, adm, cap, S, tc, qc, it, rec)
            rec.update(item=tag, part=part, seconds=round(time.time() - t0, 1), utc=now())
            write_json(out / "items" / f"{tag}.json", rec)
            res["items_done"].append(tag)
            print(f"{tag}: done {rec['seconds']}s", flush=True)
        except Exception as exc:  # noqa: BLE001  (recorded; the next item still runs)
            res["items_failed"].append({"item": tag, "why": f"ERROR {type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-3000:]})
            print(f"{tag}: ERROR {type(exc).__name__}: {exc}", flush=True)
        torch.cuda.empty_cache()
        write_json(out / f"stage_{a.stage}.json", res)
    res["verdict"] = "DONE"
    return res


def part_b_item(rp, gl, adm, cap, S, tc, qc, it, rec) -> None:
    t, norm = item_tensors(rp, S, it["layer"], it["rank"], tc)
    lo = 32 * it["rank"]
    layer = rp.real_layer(qc, lo, t, norm)
    fast, rec["admission"] = admit(adm, cap, layer, it["rank"])
    if fast is None:
        return
    rec["build"] = build_of(fast.defines)   # v13: the local mapping of the one define tuple
    x, ids, tw = iso_inputs(adm, lo, fast.device)
    ref = reference(adm, layer, fast, x, ids, tw, lo)
    rec["path"], outs = path_record(adm, fast, x, ids, tw)
    rec["clean"] = {b: block_rec(adm, o, ref) for b, o in outs.items()}
    rec["defects"] = [d for b in ("main", "t32") for d in plant(adm, gl, layer, fast, b, x, ids, tw, ref, outs[b])]   # v14
    rec["mixed"] = mixed_rec(adm, fast, layer, lo, 256)
    if not HOOK_DONE:
        rec["hook"] = hook_rec(rp, adm, qc, t, norm, lo, it["rank"])
        HOOK_DONE.append(it["tag"])


HOOK_DONE: list = []


def stage_part_b(a, out, res):
    """v13: Part B takes no bounds (no Part A, no SMALL_BLOCK_BOUNDS); the gates are the patch's own sealed constants."""
    return run_items(a, out, res, "B", part_b_item)


def stage_decode(a, out, res):
    """REPORT ONLY (v14 addition; v15: Sol's re-check of v14, finding 1). Its own process, started by run_m0e.sh's
    decode_report_only only after Part B's process has exited and its records and exit code are saved, under a deadline
    that leaves the mandatory cleanup and scoring reserve. For each item Part B admitted (its saved record, read only from
    --part-b), in plan order: the real layer from the fetched scratch, the FastMoe without checks (build_fast, as for the
    defects; the library comes from the container's build cache), the item's iso1024 inputs and FP64 reference, then
    decode_rows. One record per item in out/items/<tag>.json, written as soon as it is done; an item's error is recorded
    and the next item runs. Writes nothing outside --out. No verdict reads anything it writes."""
    import torch

    rp, gl, adm, cap = modules()
    tc, q = rp.official_configs()
    qc = rp.quant_config(q)
    torch.set_grad_enabled(False)
    S = Scratch()
    part_b = Path(a.part_b) / "items"
    plan = [it for it in json.loads((MAN / "items.json").read_text())["items"] if it["part"] == "B"]
    deadline = time.time() + a.budget_s
    res.update(items_planned=[], items_done=[], items_failed=[], items_skipped=[], started_epoch=time.time())
    (out / "items").mkdir(exist_ok=True)
    for it in plan:
        tag = it["tag"]
        try:
            admitted = json.loads((part_b / f"{tag}.json").read_text())["admission"]["outcome"] == "fast"
        except Exception as exc:  # noqa: BLE001  (no saved, readable admitted record: nothing to observe)
            res["items_skipped"].append({"item": tag, "why": f"no readable Part B record ({type(exc).__name__})"})
            continue
        if not admitted:
            res["items_skipped"].append({"item": tag, "why": "not admitted by Part B"})
            continue
        res["items_planned"].append(tag)
        if time.time() > deadline:
            res["items_failed"].append({"item": tag, "why": "NO TIME"})
            continue
        t0, rec = time.time(), {"item": tag}
        try:
            L, r = it["layer"], it["rank"]
            ids = [f"L{L}.{s}" for s in rp.SMALL] + [f"L{L}.r{r}.{s}" for s in rp.BIG]
            if not S.wait(ids, deadline, out, tag):
                raise RuntimeError("the item's fetched data is not on the scratch")
            t, norm = item_tensors(rp, S, L, r, tc)
            lo = 32 * r
            layer = rp.real_layer(qc, lo, t, norm)
            fast, _ = build_fast(adm, layer)
            x, ids_, tw = iso_inputs(adm, lo, fast.device)
            ref = reference(adm, layer, fast, x, ids_, tw, lo)
            rec["decode_rows"] = decode_rows(adm, fast, x, ids_, tw, ref)
            rec.update(seconds=round(time.time() - t0, 1), utc=now())
            write_json(out / "items" / f"{tag}.json", rec)
            res["items_done"].append(tag)
            del fast, layer, x, ids_, tw, ref, t
        except Exception as exc:  # noqa: BLE001  (report only: recorded; the next item still runs)
            res["items_failed"].append({"item": tag, "why": f"ERROR {type(exc).__name__}: {exc}"[:400]})
        write_json(out / f"stage_{a.stage}.json", res)
    res["verdict"] = "DONE"
    return res


STAGES = {"warm": stage_warm, "part_b": stage_part_b, "decode": stage_decode}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-s", type=float, default=300.0)
    ap.add_argument("--part-b", help="decode only: Part B's saved run directory (read only)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"stage": a.stage, "started_utc": now()}
    try:
        res = STAGES[a.stage](a, out, res)
        res["ended_utc"] = now()
        write_json(out / f"stage_{a.stage}.json", res)
        progress(out, f"done:{a.stage}")
        return 0
    except BaseException as exc:  # noqa: BLE001
        res.update(verdict="CRASH", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-6000:], ended_utc=now())
        write_json(out / f"stage_{a.stage}.json", res)
        traceback.print_exc()
        return 4


if __name__ == "__main__":
    sys.exit(main())
